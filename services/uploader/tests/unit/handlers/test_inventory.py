"""
Unit tests for uploader/handlers/inventory.py

Tests parsing and validation logic in isolation using temporary files.
No GCP I/O — all file operations use local paths.
"""

import math
import tempfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely.geometry import MultiPoint, Point, box
from uploader.handlers import inventory
from uploader.handlers.inventory import (
    ROW_GROUP_SIZE,
    _column_summary,
    _write_parquet,
)

from lib.errors import CancelledException, ProcessingError

# Domain CRS used across tests (UTM zone 10N — matches typical California domains)
DOMAIN_CRS = "EPSG:32610"

# Bounds that keep every tree, for tests of reading and validation alone.
WORLD = (-1e12, -1e12, 1e12, 1e12)


def _read(fmt: str, path, col_map: dict | None = None, bounds=WORLD) -> pd.DataFrame:
    """The upload's validated, domain-filtered trees, in file order."""
    table = inventory._read_table(fmt, str(path), col_map or {}, DOMAIN_CRS, bounds)
    return table.to_pandas()


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    """Validate ``df`` by reading it back as an uploaded CSV."""
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/trees.csv"
        df.to_csv(path, index=False)
        return _read("csv", path)


def _write_csv(data: dict, path: str) -> None:
    pd.DataFrame(data).to_csv(path, index=False)


def _write_geojson(
    points: list[tuple], attrs: dict, path: str, crs: str = "EPSG:4326"
) -> None:
    """Write a GeoJSON file with Point features."""
    gdf = gpd.GeoDataFrame(
        attrs,
        geometry=[Point(x, y) for x, y in points],
        crs=crs,
    )
    gdf.to_file(path, driver="GeoJSON")


def _write_geopackage(
    points: list[tuple], attrs: dict, path: str, crs: str = DOMAIN_CRS
) -> None:
    """Write a GeoPackage file with Point features."""
    gdf = gpd.GeoDataFrame(
        attrs,
        geometry=[Point(x, y) for x, y in points],
        crs=crs,
    )
    gdf.to_file(path, driver="GPKG")


# Sample coordinates in domain CRS (UTM zone 10N)
SAMPLE_POINTS = [(500000.0, 4200000.0), (500100.0, 4200100.0), (500200.0, 4200200.0)]
SAMPLE_X = [p[0] for p in SAMPLE_POINTS]
SAMPLE_Y = [p[1] for p in SAMPLE_POINTS]
SAMPLE_HEIGHT = [10.0, 15.0, 20.0]


class TestParseCsv:
    def test_v2_column_names_no_mapping(self, tmp_path):
        """CSV already using v2 column names requires no mapping."""
        path = str(tmp_path / "trees.csv")
        _write_csv({"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT}, path)

        df = _read("csv", path)
        assert list(df["x"]) == SAMPLE_X
        assert list(df["height"]) == SAMPLE_HEIGHT

    def test_column_mapping_renames_columns(self, tmp_path):
        """Column mapping renames user columns to v2 names."""
        path = str(tmp_path / "trees.csv")
        _write_csv(
            {"easting": SAMPLE_X, "northing": SAMPLE_Y, "HT": SAMPLE_HEIGHT}, path
        )

        col_map = {"x": "easting", "y": "northing", "height": "HT"}
        df = _read("csv", path, col_map)
        assert "x" in df.columns
        assert "y" in df.columns
        assert "height" in df.columns
        assert "easting" not in df.columns

    def test_non_v2_columns_dropped(self, tmp_path):
        """Columns that are neither v2 names nor in the mapping are dropped."""
        path = str(tmp_path / "trees.csv")
        _write_csv(
            {
                "x": SAMPLE_X,
                "y": SAMPLE_Y,
                "height": SAMPLE_HEIGHT,
                "plot_id": [1, 2, 3],
                "surveyor": ["a", "b", "c"],
            },
            path,
        )

        df = _read("csv", path)
        assert "plot_id" not in df.columns
        assert "surveyor" not in df.columns

    def test_optional_columns_preserved_when_present(self, tmp_path):
        """Optional v2 columns present in the file are kept."""
        path = str(tmp_path / "trees.csv")
        _write_csv(
            {
                "x": SAMPLE_X,
                "y": SAMPLE_Y,
                "height": SAMPLE_HEIGHT,
                "fia_species_code": [122, 202, 15],
                "dbh": [10.0, 20.0, 30.0],
            },
            path,
        )

        df = _read("csv", path)
        assert "fia_species_code" in df.columns
        assert "dbh" in df.columns

    def test_alias_mapping_for_optional_columns(self, tmp_path):
        """Mapping works for optional columns like SPCD→fia_species_code."""
        path = str(tmp_path / "trees.csv")
        _write_csv(
            {
                "x": SAMPLE_X,
                "y": SAMPLE_Y,
                "height": SAMPLE_HEIGHT,
                "SPCD": [122, 202, 15],
            },
            path,
        )

        col_map = {"fia_species_code": "SPCD"}
        df = _read("csv", path, col_map)
        assert "fia_species_code" in df.columns
        assert list(df["fia_species_code"]) == [122, 202, 15]


class TestParseGeoJson:
    def test_point_geometry_extracts_xy(self, tmp_path):
        """GeoJSON Point features: x/y extracted from geometry."""
        # GeoJSON coordinates are always lon/lat (EPSG:4326)
        # Use small lon/lat values near California
        lon_lat_points = [(-120.0, 37.0), (-120.1, 37.1)]
        path = str(tmp_path / "trees.geojson")
        _write_geojson(lon_lat_points, {"height": [10.0, 15.0]}, path)

        df = _read("geojson", path)
        assert "x" in df.columns
        assert "y" in df.columns
        assert "height" in df.columns
        assert len(df) == 2

    def test_multipoint_exploded_to_points(self, tmp_path):
        """MultiPoint features are exploded into individual Point rows."""
        gdf = gpd.GeoDataFrame(
            {"height": [10.0]},
            geometry=[MultiPoint([(-120.0, 37.0), (-120.1, 37.1)])],
            crs="EPSG:4326",
        )
        path = str(tmp_path / "trees.geojson")
        gdf.to_file(path, driver="GeoJSON")

        df = _read("geojson", path)
        assert len(df) == 2

    def test_column_mapping_applied_to_attributes(self, tmp_path):
        """Column mapping renames attribute columns."""
        lon_lat_points = [(-120.0, 37.0), (-120.1, 37.1)]
        path = str(tmp_path / "trees.geojson")
        _write_geojson(lon_lat_points, {"HT": [10.0, 15.0]}, path)

        col_map = {"height": "HT"}
        df = _read("geojson", path, col_map)
        assert "height" in df.columns
        assert "HT" not in df.columns

    def test_crs_reprojected_to_domain(self, tmp_path):
        """GeoJSON coordinates are reprojected from EPSG:4326 to domain CRS."""
        lon_lat_points = [(-120.0, 37.0)]
        path = str(tmp_path / "trees.geojson")
        _write_geojson(lon_lat_points, {"height": [10.0]}, path)

        df = _read("geojson", path)
        # After reprojection to UTM zone 10N, x should be ~500k meters
        assert df["x"].iloc[0] > 100_000

    def test_empty_file_raises(self, tmp_path):
        """Empty GeoJSON raises EMPTY_FILE error."""
        gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
        path = str(tmp_path / "empty.geojson")
        gdf.to_file(path, driver="GeoJSON")

        with pytest.raises(ProcessingError) as exc_info:
            _read("geojson", path)
        assert exc_info.value.code == "EMPTY_FILE"

    def test_polygon_geometry_raises(self, tmp_path):
        """Non-point geometry type raises INVALID_GEOMETRY_TYPE error."""
        from shapely.geometry import Polygon

        gdf = gpd.GeoDataFrame(
            {"height": [10.0]},
            geometry=[Polygon([(-120, 37), (-120.1, 37), (-120.1, 37.1), (-120, 37)])],
            crs="EPSG:4326",
        )
        path = str(tmp_path / "polygon.geojson")
        gdf.to_file(path, driver="GeoJSON")

        with pytest.raises(ProcessingError) as exc_info:
            _read("geojson", path)
        assert exc_info.value.code == "INVALID_GEOMETRY_TYPE"


class TestParseGeoPackage:
    def test_geopackage_extracts_xy(self, tmp_path):
        """GeoPackage with domain CRS extracts x/y without reprojection."""
        path = str(tmp_path / "trees.gpkg")
        _write_geopackage(
            SAMPLE_POINTS, {"height": SAMPLE_HEIGHT}, path, crs=DOMAIN_CRS
        )

        df = _read("geopackage", path)
        assert "x" in df.columns
        assert len(df) == len(SAMPLE_POINTS)

    def test_geopackage_different_crs_reprojected(self, tmp_path):
        """GeoPackage with different CRS is reprojected to domain CRS."""
        path = str(tmp_path / "trees.gpkg")
        # Write in geographic CRS
        lon_lat_points = [(-120.0, 37.0), (-120.1, 37.1)]
        _write_geopackage(
            lon_lat_points, {"height": [10.0, 15.0]}, path, crs="EPSG:4326"
        )

        df = _read("geopackage", path)
        # After reprojection to UTM zone 10N, x should be in meters
        assert df["x"].iloc[0] > 100_000


class TestValidate:
    def _make_df(self, **kwargs):
        defaults = {
            "x": SAMPLE_X,
            "y": SAMPLE_Y,
            "height": SAMPLE_HEIGHT,
        }
        defaults.update(kwargs)
        return pd.DataFrame(defaults)

    def test_valid_minimal_df_passes(self):
        """DataFrame with only required columns passes validation."""
        df = self._make_df()
        result = _validate(df)
        assert list(result["x"]) == SAMPLE_X

    def test_missing_height_raises(self):
        """Missing required height column raises SCHEMA_VALIDATION_ERROR."""
        df = pd.DataFrame({"x": SAMPLE_X, "y": SAMPLE_Y})
        with pytest.raises(ProcessingError) as exc_info:
            _validate(df)
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"

    def test_missing_x_raises(self):
        """Missing required x column raises SCHEMA_VALIDATION_ERROR."""
        df = pd.DataFrame({"y": SAMPLE_Y, "height": SAMPLE_HEIGHT})
        with pytest.raises(ProcessingError) as exc_info:
            _validate(df)
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"

    def test_missing_optional_columns_left_out(self):
        """Missing optional columns pass validation and are not added."""
        df = self._make_df()
        result = _validate(df)
        assert list(result.columns) == ["tree_id", "x", "y", "height"]

    def test_optional_columns_preserved_when_present(self):
        """Optional columns with valid values pass validation."""
        df = self._make_df(
            fia_species_code=[122, 202, 15],
            fia_status_code=[1, 1, 2],
            dbh=[10.0, 20.0, 30.0],
            crown_ratio=[0.5, 0.6, 0.7],
        )
        result = _validate(df)
        assert list(result["fia_species_code"]) == [122, 202, 15]

    def test_fia_status_code_out_of_range_raises(self):
        """fia_status_code value not in [0,1,2,3] raises SCHEMA_VALIDATION_ERROR."""
        df = self._make_df(fia_status_code=[1, 1, 5])
        with pytest.raises(ProcessingError) as exc_info:
            _validate(df)
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"

    def test_negative_height_raises(self):
        """height < 0 raises SCHEMA_VALIDATION_ERROR."""
        df = self._make_df(height=[-1.0, 10.0, 15.0])
        with pytest.raises(ProcessingError) as exc_info:
            _validate(df)
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"

    def test_height_above_max_raises(self):
        """height > 116 raises SCHEMA_VALIDATION_ERROR."""
        df = self._make_df(height=[10.0, 120.0, 15.0])
        with pytest.raises(ProcessingError) as exc_info:
            _validate(df)
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"

    def test_crown_ratio_out_of_range_raises(self):
        """crown_ratio > 1 raises SCHEMA_VALIDATION_ERROR."""
        df = self._make_df(crown_ratio=[0.5, 1.5, 0.7])
        with pytest.raises(ProcessingError) as exc_info:
            _validate(df)
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"

    def test_string_height_coerced(self):
        """String height values are coerced to float (Config: coerce=True)."""
        df = self._make_df(height=["10.0", "15.0", "20.0"])
        result = _validate(df)
        assert result["height"].dtype == float

    def test_null_optional_values_allowed(self):
        """NaN in optional columns does not raise."""

        df = self._make_df(fia_species_code=[122, None, 15])
        result = _validate(df)
        assert pd.isna(result["fia_species_code"].iloc[1])


def _summary(values, col_type, key="v", type=None):
    return _column_summary(pa.chunked_array([values], type=type), key, col_type)


class TestColumnSummary:
    """Per-column summaries must match the API's ColumnSummary schema shape and
    never carry a non-finite float — the API serves inventories with a
    JSONResponse (allow_nan=False), so a NaN stat would 500 the GET."""

    def test_continuous_summary_fields(self):
        summary = _summary([2.0, 4.0, 6.0, None], "continuous")
        assert summary["type"] == "continuous"
        assert summary["count"] == 3
        assert summary["null_count"] == 1
        assert summary["min"] == 2.0
        assert summary["max"] == 6.0
        assert summary["mean"] == 4.0
        assert summary["std"] == pytest.approx(2.0)

    def test_continuous_summary_shape(self):
        summary = _summary([1.0, 2.0], "continuous")
        assert set(summary) == {
            "type",
            "count",
            "null_count",
            "min",
            "max",
            "mean",
            "std",
        }

    def test_single_value_continuous_std_is_none(self):
        """Sample std (ddof=1) of a lone value is NaN — a single-row upload.
        It must be sanitized to None while the finite stats stay."""
        summary = _summary([5.0], "continuous")
        assert summary["count"] == 1
        assert summary["std"] is None
        assert summary["min"] == 5.0
        assert summary["mean"] == 5.0

    def test_all_null_continuous_stats_are_none(self):
        summary = _summary([None, None], "continuous", type=pa.float64())
        assert summary["count"] == 0
        assert summary["null_count"] == 2
        assert summary["min"] is None
        assert summary["max"] is None
        assert summary["mean"] is None
        assert summary["std"] is None

    def test_categorical_summary(self):
        summary = _summary([122, 202, 122, None], "categorical")
        assert summary["type"] == "categorical"
        assert summary["count"] == 3
        assert summary["null_count"] == 1
        assert summary["unique_count"] == 2
        assert set(summary) == {"type", "count", "null_count", "unique_count"}

    def test_no_stat_is_non_finite(self):
        summary = _summary([5.0], "continuous")
        for value in summary.values():
            assert not (isinstance(value, float) and not math.isfinite(value))


# Domain bounds covering the sample trees, for _write_parquet's tile order.
SAMPLE_BOUNDS = (499_950.0, 4_199_950.0, 500_250.0, 4_200_250.0)


class TestWriteParquet:
    def _table(self, **columns):
        n = len(next(iter(columns.values())))
        tree_id = pa.array(np.arange(1, n + 1), pa.int32())
        return pa.table({"tree_id": tree_id} | columns)

    def test_writes_only_the_table_columns_in_canonical_order(self, tmp_path):
        """A column the upload lacks is absent, not all null (#320), and no
        synthetic index column leaks in (#335)."""
        table = self._table(
            height=SAMPLE_HEIGHT, dbh=[1.0, 2.0, 3.0], y=SAMPLE_Y, x=SAMPLE_X
        )
        _write_parquet(table, SAMPLE_BOUNDS, str(tmp_path))

        expected = ["tree_id", "x", "y", "dbh", "height"]
        for name in ("_metadata", "_common_metadata", "part.0.parquet"):
            assert pq.read_schema(tmp_path / name).names == expected
        assert list(pd.read_parquet(tmp_path).columns) == expected

    def test_codes_with_nulls_are_read_back_as_integers(self, tmp_path):
        table = self._table(
            x=SAMPLE_X,
            y=SAMPLE_Y,
            height=SAMPLE_HEIGHT,
            fia_species_code=pa.array([122, None, 15], pa.int64()),
        )
        _write_parquet(table, SAMPLE_BOUNDS, str(tmp_path))

        species = pd.read_parquet(tmp_path).sort_values("tree_id")["fia_species_code"]
        assert species.dtype == "Int64"
        assert species.tolist() == [122, pd.NA, 15]

    def test_round_trip_preserves_data(self, tmp_path):
        table = self._table(x=SAMPLE_X, y=SAMPLE_Y, height=SAMPLE_HEIGHT)
        _write_parquet(table, SAMPLE_BOUNDS, str(tmp_path))

        result = pd.read_parquet(tmp_path).sort_values("tree_id")
        assert list(result["tree_id"]) == [1, 2, 3]
        assert list(result["x"]) == SAMPLE_X
        assert list(result["height"]) == SAMPLE_HEIGHT

    def test_caps_row_groups_and_lists_them_in_metadata(self, tmp_path):
        """An upload over ROW_GROUP_SIZE rows splits into several row groups,
        and ``_metadata`` lists every one with its file path (#763)."""
        n = 2 * ROW_GROUP_SIZE + 1
        x = np.linspace(SAMPLE_BOUNDS[0], SAMPLE_BOUNDS[2], n)
        y = np.full(n, SAMPLE_BOUNDS[1])
        _write_parquet(
            self._table(x=x, y=y, height=np.ones(n)), SAMPLE_BOUNDS, str(tmp_path)
        )

        files = [p.name for p in tmp_path.glob("*.parquet")]
        assert len(files) == 1
        metadata = pq.read_metadata(tmp_path / "_metadata")
        assert [
            metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)
        ] == [ROW_GROUP_SIZE, ROW_GROUP_SIZE, 1]
        assert {
            metadata.row_group(i).column(0).file_path
            for i in range(metadata.num_row_groups)
        } == set(files)
        assert pq.read_metadata(tmp_path / files[0]).num_row_groups == 3
        tree_ids = pd.read_parquet(tmp_path)["tree_id"].sort_values()
        assert tree_ids.tolist() == list(range(1, n + 1))


class TestTreeIdValidation:
    """A user-supplied tree_id is cast to int32 and kept; bad values fail
    schema validation (#611)."""

    def _df(self, tree_id):
        return pd.DataFrame(
            {"tree_id": tree_id, "x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT}
        )

    def _error(self, tree_id) -> ProcessingError:
        with pytest.raises(ProcessingError) as exc_info:
            _validate(self._df(tree_id))
        return exc_info.value

    def test_valid_ids_preserved_exactly_as_int32(self):
        result = _validate(self._df([7, 2_147_483_647, 1]))
        assert list(result["tree_id"]) == [7, 2_147_483_647, 1]
        assert result["tree_id"].dtype == np.int32

    def test_floats_cast_to_int(self):
        result = _validate(self._df([7.0, 8.9, 9.0]))
        assert list(result["tree_id"]) == [7, 8, 9]
        assert result["tree_id"].dtype == np.int32

    def test_duplicates_after_cast_rejected(self):
        err = self._error([2.0, 2.5, 3.0])
        assert err.code == "SCHEMA_VALIDATION_ERROR"
        assert "field_uniqueness" in err.suggestion

    @pytest.mark.parametrize(
        "tree_id",
        [
            [1, None, 3],
            [1, "abc", 3],
            [1, 0, 3],
            [1, -1, 3],
            [1, 2_147_483_648, 3],
        ],
        ids=["null", "string", "zero", "negative", "over_int32"],
    )
    def test_invalid_ids_rejected(self, tree_id):
        err = self._error(tree_id)
        assert err.code == "SCHEMA_VALIDATION_ERROR"
        assert "'column': 'tree_id'" in err.suggestion
        assert "'index': 1" in err.suggestion

    def test_duplicates_rejected(self):
        err = self._error([5, 9, 5])
        assert err.code == "SCHEMA_VALIDATION_ERROR"
        assert "field_uniqueness" in err.suggestion

    def test_absent_tree_id_generated(self):
        """Without a tree_id column, IDs 1 … N are generated in file order."""
        result = _validate(
            pd.DataFrame({"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT})
        )
        assert list(result["tree_id"]) == [1, 2, 3]
        assert result["tree_id"].dtype == np.int32

    def test_tree_id_mapping_from_csv(self, tmp_path):
        path = str(tmp_path / "trees.csv")
        _write_csv(
            {
                "TreeNum": [40, 10, 30],
                "x": SAMPLE_X,
                "y": SAMPLE_Y,
                "height": SAMPLE_HEIGHT,
            },
            path,
        )
        df = _validate(_read("csv", path, {"tree_id": "TreeNum"}))
        assert list(df["tree_id"]) == [40, 10, 30]

    def test_tree_id_summary_skips_distinct_count(self):
        summary = _summary([3, 1, 2], "categorical", key="tree_id", type=pa.int32())
        assert summary["unique_count"] == summary["count"] == 3


class TestHandleInventoryTreeIds:
    """tree_id end to end through handle_inventory, with GCS/Firestore stubbed."""

    def _run(self, tmp_path, monkeypatch, data: dict, col_map: dict | None = None):
        csv_path = tmp_path / "upload.csv"
        pd.DataFrame(data).to_csv(csv_path, index=False)
        out = tmp_path / "inv"
        out.mkdir()
        updates = {}

        class _Snap:
            def to_dict(self):
                return {"crs": DOMAIN_CRS}

        # Covers the first two sample trees; the third lies outside.
        domain_gdf = gpd.GeoDataFrame(
            geometry=[box(499_950.0, 4_199_950.0, 500_150.0, 4_200_150.0)],
            crs=DOMAIN_CRS,
        )
        read_table = inventory._read_table
        monkeypatch.setattr(
            inventory,
            "_read_table",
            lambda fmt, src, *args: read_table(fmt, str(csv_path), *args),
        )
        monkeypatch.setattr(inventory, "get_document", lambda c, i: (None, _Snap()))
        monkeypatch.setattr(inventory, "parse_domain_gdf", lambda d: domain_gdf)
        monkeypatch.setattr(
            inventory,
            "_write_parquet",
            lambda t, b, p, *a: _write_parquet(t, b, out, *a),
        )
        monkeypatch.setattr(inventory, "storage_size", lambda p: 0)
        monkeypatch.setattr(inventory, "delete_file", lambda p: None)
        monkeypatch.setattr(
            inventory, "update_resource", lambda c, i, u: updates.update(u)
        )

        doc = {"domain_id": "d", "source": {"format": "csv", "columns": col_map or {}}}
        inventory.handle_inventory(
            f"inv-{tmp_path.name}", "bucket", f"inventories/{tmp_path.name}.csv", doc
        )
        # Rows are stored in spatial order; the sample trees' file order is by x.
        df = pd.read_parquet(out).sort_values("x").reset_index(drop=True)
        return df, updates

    def test_unmapped_upload_generates_contiguous_ids(self, tmp_path, monkeypatch):
        """IDs are 1 … N over the trees kept in the domain, in file order."""
        df, updates = self._run(
            tmp_path,
            monkeypatch,
            {"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT},
        )
        assert list(df["tree_id"]) == [1, 2]
        assert df["tree_id"].dtype == np.int32
        assert list(df["height"]) == SAMPLE_HEIGHT[:2]
        [tree_id_col] = [c for c in updates["columns"] if c["key"] == "tree_id"]
        assert tree_id_col["type"] == "categorical"
        assert tree_id_col["summary"]["null_count"] == 0

    def test_mapped_upload_preserves_ids(self, tmp_path, monkeypatch):
        df, updates = self._run(
            tmp_path,
            monkeypatch,
            {
                "TreeNum": [900, 17, 5],
                "x": SAMPLE_X,
                "y": SAMPLE_Y,
                "height": SAMPLE_HEIGHT,
            },
            {"tree_id": "TreeNum"},
        )
        assert list(df["tree_id"]) == [900, 17]
        assert "tree_id" in [c["key"] for c in updates["columns"]]

    def test_duplicate_mapped_ids_fail(self, tmp_path, monkeypatch):
        with pytest.raises(ProcessingError) as exc_info:
            self._run(
                tmp_path,
                monkeypatch,
                {
                    "TreeNum": [1, 1, 2],
                    "x": SAMPLE_X,
                    "y": SAMPLE_Y,
                    "height": SAMPLE_HEIGHT,
                },
                {"tree_id": "TreeNum"},
            )
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"
        assert "field_uniqueness" in exc_info.value.suggestion


class TestCrownRadius:
    def _run(self, tmp_path, monkeypatch, radii, col_map=None, key="crown_radius"):
        data = {"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT, key: radii}
        return TestHandleInventoryTreeIds()._run(tmp_path, monkeypatch, data, col_map)

    def test_mapped_values_preserved(self, tmp_path, monkeypatch):
        df, updates = self._run(
            tmp_path,
            monkeypatch,
            [1.2345678901, 3.0, 2.5],
            {"crown_radius": "CrownRad_m"},
            key="CrownRad_m",
        )
        assert list(df["crown_radius"]) == pytest.approx([1.2345678901, 3.0], rel=1e-12)
        [col] = [c for c in updates["columns"] if c["key"] == "crown_radius"]
        assert col["type"] == "continuous"
        assert col["unit"] == "m"
        assert col["summary"]["count"] == 2

    def test_csv_floats_not_rounded(self, tmp_path):
        """CSV floats parse back to the values written, without rounding."""
        radii = np.random.default_rng(0).uniform(0.1, 15.0, 10_000)
        path = tmp_path / "trees.csv"
        pd.DataFrame(
            {"x": 0.0, "y": 0.0, "height": 10.0, "crown_radius": radii}
        ).to_csv(path, index=False)
        df = _read("csv", str(path))
        np.testing.assert_allclose(df["crown_radius"].to_numpy(), radii, rtol=1e-12)

    def test_nulls_allowed(self, tmp_path, monkeypatch):
        df, updates = self._run(tmp_path, monkeypatch, [None, 3.0, 2.5])
        assert np.isnan(df["crown_radius"].iloc[0])
        assert df["crown_radius"].iloc[1] == 3.0
        [col] = [c for c in updates["columns"] if c["key"] == "crown_radius"]
        assert col["summary"]["null_count"] == 1

    @pytest.mark.parametrize("bad", [0.0, -1.0, 20.5, np.inf])
    def test_out_of_range_rejected(self, bad):
        df = pd.DataFrame(
            {"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT}
        ).assign(crown_radius=[2.0, bad, 3.0])
        with pytest.raises(ProcessingError) as exc_info:
            _validate(df)
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"

    def test_absent_column_not_stored_or_recorded(self, tmp_path, monkeypatch):
        """The Parquet and the document list the same columns (#320)."""
        data = {"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT}
        df, updates = TestHandleInventoryTreeIds()._run(tmp_path, monkeypatch, data)
        assert list(df.columns) == ["tree_id", "x", "y", "height"]
        assert [c["key"] for c in updates["columns"]] == list(df.columns)


class TestLiveFuelMoisture:
    def _run(self, tmp_path, monkeypatch, values, col_map=None, key=None):
        data = {
            "x": SAMPLE_X,
            "y": SAMPLE_Y,
            "height": SAMPLE_HEIGHT,
            key or "live_fuel_moisture": values,
        }
        return TestHandleInventoryTreeIds()._run(tmp_path, monkeypatch, data, col_map)

    def test_mapped_values_preserved(self, tmp_path, monkeypatch):
        """Live foliage can hold more water than dry mass, so 250 % is kept."""
        df, updates = self._run(
            tmp_path,
            monkeypatch,
            [87.654321, 250.0, 90.0],
            {"live_fuel_moisture": "LFMC_pct"},
            key="LFMC_pct",
        )
        assert list(df["live_fuel_moisture"]) == [87.654321, 250.0]
        assert df["live_fuel_moisture"].dtype == np.float64
        [col] = [c for c in updates["columns"] if c["key"] == "live_fuel_moisture"]
        assert col["type"] == "continuous"
        assert col["unit"] == "%"
        assert col["summary"]["count"] == 2

    def test_nulls_allowed(self, tmp_path, monkeypatch):
        df, updates = self._run(tmp_path, monkeypatch, [None, 95.0, 90.0])
        assert np.isnan(df["live_fuel_moisture"].iloc[0])
        assert df["live_fuel_moisture"].iloc[1] == 95.0
        [col] = [c for c in updates["columns"] if c["key"] == "live_fuel_moisture"]
        assert col["summary"]["null_count"] == 1

    def test_range_limits_accepted(self):
        df = pd.DataFrame(
            {"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT}
        ).assign(live_fuel_moisture=[10.0, None, 1000.0])
        _validate(df)

    @pytest.mark.parametrize("bad", [-1.0, 0.0, 0.9, 9.99, 1000.1, 1e39, np.inf])
    def test_out_of_range_rejected(self, bad):
        """0.9 is a fraction, not a percent."""
        df = pd.DataFrame(
            {"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT}
        ).assign(live_fuel_moisture=[90.0, bad, 100.0])
        with pytest.raises(ProcessingError) as exc_info:
            _validate(df)
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"
        assert "live_fuel_moisture" in exc_info.value.suggestion

    def test_absent_live_fuel_moisture_not_stored_or_recorded(
        self, tmp_path, monkeypatch
    ):
        df, updates = TestHandleInventoryTreeIds()._run(
            tmp_path,
            monkeypatch,
            {"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT},
        )
        assert "live_fuel_moisture" not in df.columns
        assert "live_fuel_moisture" not in [c["key"] for c in updates["columns"]]


class TestCrownBaseHeight:
    def _df(self, cbh):
        return pd.DataFrame(
            {"x": SAMPLE_X, "y": SAMPLE_Y, "height": SAMPLE_HEIGHT}
        ).assign(crown_base_height=cbh)

    def _error(self, cbh) -> ProcessingError:
        with pytest.raises(ProcessingError) as exc_info:
            _validate(self._df(cbh))
        assert exc_info.value.code == "SCHEMA_VALIDATION_ERROR"
        return exc_info.value

    def test_valid_values_preserved(self):
        """0 and a value equal to height (no live crown) are both valid."""
        result = _validate(self._df([0.0, 15.0, 8.5]))
        assert list(result["crown_base_height"]) == [0.0, 15.0, 8.5]

    def test_nulls_allowed(self):
        result = _validate(self._df([None, 4.0, None]))
        assert result["crown_base_height"].isna().tolist() == [True, False, True]

    def test_negative_rejected(self):
        err = self._error([2.0, -0.5, 3.0])
        assert "'column': 'crown_base_height'" in err.suggestion

    def test_above_height_rejected(self):
        err = self._error([2.0, 15.5, 3.0])
        assert "crown_base_height must not exceed height" in err.suggestion
        assert "'index': 1" in err.suggestion

    def test_upload_records_column_after_crown_ratio(self, tmp_path, monkeypatch):
        data = {
            "x": SAMPLE_X,
            "y": SAMPLE_Y,
            "height": SAMPLE_HEIGHT,
            "CR": [0.5, 0.4, 0.3],
            "CBH": [5.0, None, 12.0],
        }
        df, updates = TestHandleInventoryTreeIds()._run(
            tmp_path,
            monkeypatch,
            data,
            {"crown_ratio": "CR", "crown_base_height": "CBH"},
        )
        assert df["crown_base_height"].iloc[0] == 5.0
        assert np.isnan(df["crown_base_height"].iloc[1])
        keys = [c["key"] for c in updates["columns"]]
        assert keys.index("crown_base_height") == keys.index("crown_ratio") + 1
        [col] = [c for c in updates["columns"] if c["key"] == "crown_base_height"]
        assert col["type"] == "continuous"
        assert col["unit"] == "m"
        assert col["summary"]["null_count"] == 1

    def test_crown_ratio_only_stores_no_crown_base(self, tmp_path, monkeypatch):
        data = {
            "x": SAMPLE_X,
            "y": SAMPLE_Y,
            "height": SAMPLE_HEIGHT,
            "crown_ratio": [0.5, 0.4, 0.3],
        }
        df, updates = TestHandleInventoryTreeIds()._run(tmp_path, monkeypatch, data)
        assert "crown_base_height" not in df.columns
        keys = [c["key"] for c in updates["columns"]]
        assert "crown_ratio" in keys
        assert "crown_base_height" not in keys


@pytest.mark.parametrize(
    "error, deleted",
    [
        (ProcessingError(code="X", message="x"), True),
        (CancelledException(), True),
        (FileNotFoundError(), True),
        (RuntimeError("transient"), False),
    ],
)
def test_staged_upload_kept_only_for_retry(monkeypatch, error, deleted):
    """main.py re-raises unexpected errors for an Eventarc retry, which re-reads the upload."""
    deletes = []

    def fail(*args):
        raise error

    monkeypatch.setattr(inventory, "get_document", fail)
    monkeypatch.setattr(inventory, "delete_file", deletes.append)
    doc = {"domain_id": "d", "source": {"format": "csv"}}

    with pytest.raises(type(error)):
        inventory.handle_inventory("inv", "bucket", "inventories/inv/up.csv", doc)

    assert deletes == (["gs://bucket/inventories/inv/up.csv"] if deleted else [])
