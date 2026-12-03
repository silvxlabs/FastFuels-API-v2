"""
Unit tests for exporter feature handlers.

The source blob is a local GeoParquet file written like the stored ones (zstd,
small row groups), and uploads go to the in-memory fake GCS.
"""

import io
import warnings
import zipfile
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import pyogrio
import pytest
import shapely
from exporter.handlers.feature import (
    export_geodatabase,
    export_geopackage,
    export_parquet,
    export_shapefile,
)

from tests.fake_gcs import UPLOADS, FakeBlob

MOCK_UPLOAD = patch("exporter.storage._blob", side_effect=FakeBlob)
CRS = "EPSG:32611"


def noop_progress(message: str, percent: int | None = None):
    pass


def make_features(n_rows: int = 7) -> gpd.GeoDataFrame:
    """Polygons and MultiPolygons with long names, nulls, int64 and a pandas
    index that is stored as a column."""
    rng = np.random.default_rng(0)
    polygons = shapely.buffer(
        shapely.points(rng.uniform(0, 100, n_rows), rng.uniform(0, 100, n_rows)), 2
    )
    polygons[::3] = [
        shapely.multipolygons([p, shapely.transform(p, lambda c: c + 10)])
        for p in polygons[::3]
    ]
    return gpd.GeoDataFrame(
        {
            "tree_id": np.arange(n_rows, dtype=np.int64) + 2**40,
            "height_source": [None if i % 2 else "lidar" for i in range(n_rows)],
            "live_fuel_moisture": [
                np.nan if i % 4 == 0 else 90.0 for i in range(n_rows)
            ],
        },
        geometry=polygons,
        crs=CRS,
        index=rng.permutation(n_rows) + 100,
    )


@pytest.fixture
def blob(tmp_path):
    """Write a feature blob and point the handlers at it."""

    def _write(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        path = tmp_path / "blob.parquet"
        gdf.to_parquet(path, compression="zstd", row_group_size=3)
        target = "exporter.handlers.feature.feature_blob_path"
        patcher = patch(target, return_value=str(path))
        patcher.start()
        request_patchers.append(patcher)
        return gdf

    request_patchers = []
    yield _write
    for patcher in request_patchers:
        patcher.stop()


EXPORT = {"id": "test-export", "domain_id": "d", "name": "Tree crowns"}
SOURCE = {"feature_id": "f"}


def read_layer(path) -> gpd.GeoDataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pyogrio.read_dataframe(path)


def unzip(gcs_path: str, directory) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(UPLOADS[gcs_path])) as zf:
        zf.extractall(directory)
        return sorted(zf.namelist())


def assert_same_features(
    actual: gpd.GeoDataFrame, expected: gpd.GeoDataFrame, tolerance: float = 0.0
):
    expected = expected.reset_index(drop=True)
    assert len(actual) == len(expected)
    assert actual.crs == expected.crs
    assert actual["tree_id"].tolist() == expected["tree_id"].tolist()
    shift = shapely.hausdorff_distance(actual.geometry.values, expected.geometry.values)
    assert shift.max() <= tolerance


def read_zipped_parquet(gcs_path: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(UPLOADS[gcs_path])) as zf:
        (info,) = zf.infolist()
        assert info.filename == "Tree_crowns.parquet"
        assert info.compress_type == zipfile.ZIP_STORED
        return zf.read(info)


class TestExportParquet:
    @MOCK_UPLOAD
    def test_round_trips(self, _mock, blob):
        gdf = blob(make_features())
        gcs_path = export_parquet(EXPORT, SOURCE, noop_progress)

        assert gcs_path.endswith("/test-export/Tree_crowns.zip")
        data = read_zipped_parquet(gcs_path)
        assert pq.ParquetFile(io.BytesIO(data)).num_row_groups == 3
        result = gpd.read_parquet(io.BytesIO(data))
        assert result.crs == CRS
        assert result.index.tolist() == gdf.index.tolist()
        assert_same_features(result, gdf)

    @MOCK_UPLOAD
    def test_geometry_has_native_type_with_crs(self, _mock, blob):
        blob(make_features())
        data = read_zipped_parquet(export_parquet(EXPORT, SOURCE, noop_progress))
        parquet = pq.ParquetFile(io.BytesIO(data))

        column = parquet.schema.column(parquet.schema_arrow.get_field_index("geometry"))
        logical_type = str(column.logical_type)
        assert logical_type.startswith("Geometry(crs=")
        assert '"code":32611' in logical_type
        assert b"geo" in parquet.schema_arrow.metadata

    @MOCK_UPLOAD
    def test_missing_blob_raises_and_uploads_nothing(self, _mock, tmp_path):
        with patch(
            "exporter.handlers.feature.feature_blob_path",
            return_value=str(tmp_path / "missing.parquet"),
        ):
            with pytest.raises(FileNotFoundError):
                export_parquet(EXPORT, SOURCE, noop_progress)
        assert UPLOADS == {}


class TestExportGeopackage:
    @MOCK_UPLOAD
    def test_round_trips(self, _mock, blob, tmp_path):
        gdf = blob(make_features())
        gcs_path = export_geopackage(EXPORT, SOURCE, noop_progress)

        assert gcs_path.endswith("/test-export/Tree_crowns.gpkg")
        out = tmp_path / "out.gpkg"
        out.write_bytes(UPLOADS[gcs_path])
        actual = read_layer(out)
        assert list(actual.columns) == [
            "tree_id",
            "height_source",
            "live_fuel_moisture",
            "geometry",
        ]
        assert_same_features(actual, gdf)
        assert set(actual.geom_type) == {"MultiPolygon"}
        assert actual["height_source"].isna().sum() == gdf["height_source"].isna().sum()

    @MOCK_UPLOAD
    def test_missing_blob_raises_and_uploads_nothing(self, _mock, tmp_path):
        with patch(
            "exporter.handlers.feature.feature_blob_path",
            return_value=str(tmp_path / "missing.parquet"),
        ):
            with pytest.raises(FileNotFoundError):
                export_geopackage(EXPORT, SOURCE, noop_progress)
        assert UPLOADS == {}


class TestExportGeodatabase:
    @MOCK_UPLOAD
    def test_round_trips_with_int64(self, _mock, blob, tmp_path):
        gdf = blob(make_features())
        gcs_path = export_geodatabase(EXPORT, SOURCE, noop_progress)

        names = unzip(gcs_path, tmp_path / "out")
        assert all(name.startswith("Tree_crowns.gdb/") for name in names)
        actual = read_layer(tmp_path / "out" / "Tree_crowns.gdb")
        assert actual["tree_id"].dtype == "int64"
        assert "height_source" in actual.columns
        assert set(actual.geom_type) == {"MultiPolygon"}
        # FileGDB stores coordinates on a 0.1 mm grid.
        assert_same_features(actual, gdf, tolerance=1e-4)


class TestExportShapefile:
    @MOCK_UPLOAD
    def test_round_trips_with_short_names(self, _mock, blob, tmp_path):
        gdf = blob(make_features())
        gcs_path = export_shapefile(EXPORT, SOURCE, noop_progress)

        names = unzip(gcs_path, tmp_path / "out")
        assert names == [
            f"Tree_crowns.{ext}" for ext in ["cpg", "dbf", "prj", "shp", "shx"]
        ]
        actual = read_layer(tmp_path / "out" / "Tree_crowns.shp")
        assert list(actual.columns) == [
            "tree_id",
            "height_sou",
            "live_fuel_",
            "geometry",
        ]
        assert_same_features(actual, gdf)


class TestEmptyFeature:
    @MOCK_UPLOAD
    @pytest.mark.parametrize(
        "handler",
        [export_parquet, export_geopackage, export_geodatabase, export_shapefile],
    )
    def test_writes_empty_layer(self, _mock, handler, blob):
        blob(make_features().iloc[:0])
        gcs_path = handler(EXPORT, SOURCE, noop_progress)
        assert len(UPLOADS[gcs_path]) > 0
