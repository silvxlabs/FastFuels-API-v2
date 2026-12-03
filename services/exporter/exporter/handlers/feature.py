"""
Feature export handlers.

Reads a feature's stored GeoParquet and writes it as zipped GeoParquet,
GeoPackage, a zipped file geodatabase, or a zipped Shapefile.
"""

import json
import os
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import fsspec
import geopandas as gpd
import pyarrow as pa
import pyarrow.parquet as pq

from exporter.filename import sanitize_filename
from exporter.storage import feature_blob_path, open_upload, upload_file
from lib.config import EXPORTS_BUCKET

LAYER = "export"


class _GeoArrowWkb(pa.ExtensionType):
    """GeoArrow WKB. Parquet writes it as the native GEOMETRY type, with its CRS."""

    def __init__(self, metadata: bytes):
        self._metadata = metadata
        super().__init__(pa.binary(), "geoarrow.wkb")

    def __arrow_ext_serialize__(self) -> bytes:
        return self._metadata

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        return cls(serialized)


def _native_geometry_schema(schema: pa.Schema) -> pa.Schema:
    """Type each GeoParquet geometry column as Parquet's native GEOMETRY."""
    geo = json.loads(schema.metadata[b"geo"])
    for name, column in geo["columns"].items():
        crs = column.get("crs")
        metadata = json.dumps({"crs": crs} if crs is not None else {}).encode()
        field = pa.field(name, _GeoArrowWkb(metadata))
        schema = schema.set(schema.get_field_index(name), field)
    return schema


def _source_path(export: dict, source: dict) -> str:
    return feature_blob_path(export["domain_id"], source["feature_id"])


def _export_path(export: dict, extension: str) -> str:
    filename = sanitize_filename(export.get("name", ""), extension)
    return f"gs://{EXPORTS_BUCKET}/{export['id']}/{filename}"


def _write_file(export: dict, source: dict, path: str, driver: str, **kwargs) -> None:
    """Read the feature and write it with GDAL to a local path."""
    gdf = gpd.read_parquet(_source_path(export, source))
    # An empty feature has no geometry type to infer, and Shapefile and file
    # geodatabase layers need one. Every feature type stores polygons.
    geometry_type = "MultiPolygon" if gdf.empty else None
    gdf.to_file(
        path,
        driver=driver,
        layer=LAYER,
        index=False,
        geometry_type=geometry_type,
        **kwargs,
    )


def _upload_zip(directory: str, gcs_path: str) -> None:
    """Upload every file under ``directory`` as one zip, paths kept."""
    with (
        open_upload(gcs_path) as f,
        zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as zf,
    ):
        for path in sorted(Path(directory).rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(directory).as_posix())


def export_parquet(
    export: dict,
    source: dict,
    progress: Callable[[str, int | None], None],
) -> str:
    """Export a feature's GeoParquet in a zip.

    The geometry has both the GeoParquet metadata and Parquet's native
    GEOMETRY type, each with the CRS. GDAL 3.12 ignores the GeoParquet CRS
    of a geopandas-written file, so QGIS needs the native type. The file is
    zstd-compressed, so the zip stores it as is.

    Returns:
        GCS path to the exported ZIP file
    """
    gcs_path = _export_path(export, ".zip")
    # Same member metadata ZipFile.writestr() sets; open() defaults to 1980.
    member_info = zipfile.ZipInfo(
        sanitize_filename(export.get("name", ""), ".parquet"),
        date_time=time.localtime()[:6],
    )
    member_info.compress_type = zipfile.ZIP_STORED
    member_info.external_attr = 0o600 << 16

    progress("Writing GeoParquet...", 30)
    with (
        fsspec.open(_source_path(export, source), "rb") as reader,
        open_upload(gcs_path) as f,
        zipfile.ZipFile(f, "w") as zf,
        zf.open(member_info, "w", force_zip64=True) as member,
    ):
        parquet = pq.ParquetFile(reader)
        schema = _native_geometry_schema(parquet.schema_arrow)
        with pq.ParquetWriter(member, schema, compression="zstd") as writer:
            for i in range(parquet.num_row_groups):
                writer.write_table(parquet.read_row_group(i).cast(schema))

    return gcs_path


def export_geopackage(
    export: dict,
    source: dict,
    progress: Callable[[str, int | None], None],
) -> str:
    """Export a feature to GeoPackage.

    Returns:
        GCS path to the exported GeoPackage file
    """
    gcs_path = _export_path(export, ".gpkg")

    progress("Writing GeoPackage...", 30)
    # GDAL writes to a local path; on Cloud Run that is tmpfs.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, "export.gpkg")
        _write_file(export, source, tmp_path, "GPKG")
        progress("Uploading...", 70)
        upload_file(tmp_path, gcs_path)

    return gcs_path


def export_geodatabase(
    export: dict,
    source: dict,
    progress: Callable[[str, int | None], None],
) -> str:
    """Export a feature to a zipped Esri file geodatabase.

    Integer columns stay 64-bit, which needs ArcGIS Pro 3.2 or later.

    Returns:
        GCS path to the exported ZIP file
    """
    gcs_path = _export_path(export, ".zip")
    gdb_name = sanitize_filename(export.get("name", ""), ".gdb")

    progress("Writing file geodatabase...", 30)
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_file(
            export,
            source,
            os.path.join(tmpdir, gdb_name),
            "OpenFileGDB",
            # A layer holds one geometry type: Polygon becomes MultiPolygon.
            promote_to_multi=True,
            layer_options={"TARGET_ARCGIS_VERSION": "ARCGIS_PRO_3_2_OR_LATER"},
        )
        progress("Uploading...", 70)
        _upload_zip(tmpdir, gcs_path)

    return gcs_path


def export_shapefile(
    export: dict,
    source: dict,
    progress: Callable[[str, int | None], None],
) -> str:
    """Export a feature to a zipped Shapefile.

    GDAL shortens column names to the format's 10 characters.

    Returns:
        GCS path to the exported ZIP file
    """
    gcs_path = _export_path(export, ".zip")
    shp_name = sanitize_filename(export.get("name", ""), ".shp")

    progress("Writing Shapefile...", 30)
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_file(export, source, os.path.join(tmpdir, shp_name), "ESRI Shapefile")
        progress("Uploading...", 70)
        _upload_zip(tmpdir, gcs_path)

    return gcs_path
