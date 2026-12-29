"""
Integration tests for feature export processing.

Runs the exporter on a copy of the static roads GeoParquet (created by
services/api/tests/e2e/) and reads each export back.
"""

import io
import warnings
import zipfile

import gcsfs
import geopandas as gpd
import pyarrow.parquet as pq
import pyogrio
import pytest
from exporter.filename import sanitize_filename

from lib.config import EXPORTS_BUCKET, FEATURES_BUCKET

STATIC_ROADS = "static-test-blue-mtn-osm-roads"


@pytest.fixture(scope="module")
def static_roads():
    return gpd.read_parquet(f"gs://{FEATURES_BUCKET}/{STATIC_ROADS}.parquet")


def download(export: dict, extension: str) -> bytes:
    filename = sanitize_filename(export["name"], extension)
    with gcsfs.GCSFileSystem().open(
        f"gs://{EXPORTS_BUCKET}/{export['id']}/{filename}", "rb"
    ) as f:
        return f.read()


def read_layer(path) -> gpd.GeoDataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pyogrio.read_dataframe(path)


@pytest.mark.parametrize("source_feature", [STATIC_ROADS], indirect=True)
def test_parquet_has_native_geometry(
    feature_exporter_runner, source_feature, static_roads
):
    export = feature_exporter_runner(source_feature, "parquet")

    with zipfile.ZipFile(io.BytesIO(download(export, ".zip"))) as zf:
        (name,) = zf.namelist()
        assert name.endswith(".parquet")
        data = zf.read(name)
    parquet = pq.ParquetFile(io.BytesIO(data))
    column = parquet.schema.column(parquet.schema_arrow.get_field_index("geometry"))
    assert str(column.logical_type).startswith("Geometry(crs=")
    result = gpd.read_parquet(io.BytesIO(data))
    assert result.crs == static_roads.crs
    assert result.geometry.equals(static_roads.geometry)


@pytest.mark.parametrize("source_feature", [STATIC_ROADS], indirect=True)
@pytest.mark.parametrize(
    "fmt,extension,layer_path",
    [
        ("geopackage", ".gpkg", "{stem}.gpkg"),
        ("geodatabase", ".zip", "{stem}.gdb"),
        ("shapefile", ".zip", "{stem}.shp"),
    ],
)
def test_ogr_formats_read_back(
    feature_exporter_runner,
    source_feature,
    static_roads,
    tmp_path,
    fmt,
    extension,
    layer_path,
):
    export = feature_exporter_runner(source_feature, fmt)

    data = download(export, extension)
    stem = sanitize_filename(export["name"], "")
    if extension == ".zip":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extractall(tmp_path)
    else:
        (tmp_path / f"{stem}.gpkg").write_bytes(data)

    actual = read_layer(tmp_path / layer_path.format(stem=stem))
    assert len(actual) == len(static_roads)
    assert actual.crs == static_roads.crs
