"""
Unit tests for api/v2/resources/features/cache.py

Pure unit tests with no live server or GCS access. They pin the storage
access pattern that keeps the feature data endpoints off the grpcio poller
race (#265): Parquet must be opened via pyarrow's native ``gs://`` resolution,
never a synchronous ``gcsfs``/``fsspec`` filesystem whose daemon-thread event
loop floods the logs with ``BlockingIOError`` on every subsequent Firestore
RPC. They also check that the partition GeoJSON body parses to the same
document as ``GeoDataFrame.to_json`` (#851).
"""

import datetime
import inspect
import io
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from api.resources.features import cache as features_cache
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
)


def test_open_parquet_file_uses_native_gcs_uri_without_fsspec(monkeypatch):
    """Regression for #265.

    ``_open_parquet_file`` must hand pyarrow a ``gs://`` URI and no
    ``filesystem`` kwarg, so pyarrow resolves its native (Arrow C++) GCS
    filesystem. Passing a sync ``gcsfs.GCSFileSystem`` here is what
    reintroduced the poller flood.
    """
    captured = {}

    class _FakeParquetFile:
        def __init__(self, source, *args, **kwargs):
            captured["source"] = source
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr(features_cache.pq, "ParquetFile", _FakeParquetFile)

    features_cache._open_parquet_file.cache_clear()
    try:
        features_cache._open_parquet_file("test-domain", "test-feature")
    finally:
        features_cache._open_parquet_file.cache_clear()

    assert captured["source"].startswith("gs://")
    assert captured["args"] == ()
    assert "filesystem" not in captured["kwargs"]


def test_cache_module_does_not_reference_sync_fsspec_client():
    """The feature data path must not import or construct the sync fsspec
    GCS client (``lib.gcs.get_gcsfs_client`` / ``gcsfs.GCSFileSystem``)."""
    source = inspect.getsource(features_cache)
    assert "get_gcsfs_client" not in source
    assert "GCSFileSystem" not in source


# GeoJSON body (#851)


def _row_groups(gdf: gpd.GeoDataFrame) -> pq.ParquetFile:
    """``gdf`` written as feature blobs are: zstd, row groups of 1000."""
    buffer = io.BytesIO()
    gdf.to_parquet(buffer, compression="zstd", row_group_size=1000)
    buffer.seek(0)
    return pq.ParquetFile(buffer)


def _to_json(table: pa.Table, start_offset: int) -> bytes:
    """The body as it was built before #851."""
    gdf = gpd.GeoDataFrame.from_arrow(table)
    gdf.index = range(start_offset, start_offset + len(gdf))
    return gdf.to_json().encode("utf-8")


def _strict(body: bytes):
    """Parsed JSON in which 1, 1.0 and true stay different."""
    return json.loads(
        body,
        parse_int=lambda s: ("int", int(s)),
        parse_float=lambda s: ("float", float(s)),
    )


def _assert_body_matches(gdf: gpd.GeoDataFrame, fast: bool = True) -> None:
    """Every partition parses to the ``to_json`` document.

    ``fast`` says whether the shapely + orjson path writes the partition
    (compact separators) or it falls back to ``to_json`` (same bytes).
    """
    pf = _row_groups(gdf)
    start_offset = 0
    for i in range(pf.num_row_groups):
        table = pf.read_row_group(i)
        body = features_cache._partition_geojson(table, start_offset)
        expected = _to_json(table, start_offset)
        if fast:
            assert body.startswith(b'{"type":"FeatureCollection"')
            assert _strict(body) == _strict(expected)
        else:
            assert body == expected
        start_offset += table.num_rows


def _polygon(x: float, y: float, size: float = 3.0) -> Polygon:
    return box(x, y, x + size, y + size)


def test_crowns_match_to_json():
    """Etcher crowns: int32 ``tree_id``, polygons in a projected CRS. 2500
    rows make three partitions, so ids continue across partitions."""
    rng = np.random.default_rng(0)
    xy = rng.uniform([500_000, 4_000_000], [501_000, 4_001_000], (2500, 2))
    crowns = gpd.GeoDataFrame(
        {"tree_id": np.arange(2500, dtype=np.int32)},
        geometry=[Point(x, y).buffer(rng.uniform(1, 5)) for x, y in xy],
        crs="EPSG:32612",
    )
    _assert_body_matches(crowns)


def test_roads_match_to_json():
    """OSM roads: string ``type`` and nullable ``name``; Polygon and
    MultiPolygon."""
    roads = gpd.GeoDataFrame(
        {
            "type": ["primary", "track", "residential"],
            "name": ["Main St", None, "Côte-des-Neiges"],
        },
        geometry=[
            _polygon(0, 0),
            MultiPolygon([_polygon(10, 10), _polygon(20, 20)]),
            None,
        ],
        crs="EPSG:32612",
    )
    _assert_body_matches(roads)


def test_water_matches_to_json():
    """OSM water: all-null ``name``; unbuffered lines and points, multi
    geometries and a collection left by clipping."""
    water = gpd.GeoDataFrame(
        {"name": [None] * 7},
        geometry=[
            _polygon(0, 0),
            LineString([(0, 0), (1, 1), (2, 0.5)]),
            Point(5, 5),
            MultiLineString([[(0, 0), (1, 1)], [(2, 2), (3, 3)]]),
            MultiPoint([(1, 2), (3, 4)]),
            GeometryCollection([_polygon(0, 0), LineString([(5, 5), (6, 6)])]),
            Polygon(
                [(0, 0), (10, 0), (10, 10), (0, 10)],
                holes=[[(2, 2), (4, 2), (4, 4), (2, 4)]],
            ),
        ],
        crs="EPSG:4326",
    )
    _assert_body_matches(water)


def test_buildings_match_to_json():
    """Overture buildings: float ``height`` with NaN and string sources with
    nulls."""
    buildings = gpd.GeoDataFrame(
        {
            "height": [7.25, np.nan, 12.0],
            "height_source": ["OpenStreetMap", None, "Microsoft ML Buildings"],
            "source_dataset": ["OpenStreetMap", "Esri Community Maps", None],
        },
        geometry=[_polygon(0, 0), _polygon(5, 5), _polygon(10, 10)],
        crs="EPSG:5070",
    )
    _assert_body_matches(buildings)


def test_uploaded_properties_match_to_json():
    """GeoJSON, layerset and disturbance uploads: properties of any JSON
    type, built with ``from_features`` as the API does."""
    features = [
        {
            "type": "Feature",
            "geometry": _polygon(0, 0).__geo_interface__,
            "properties": {
                "fdist": 111,
                "fraction": 0.1,
                "big": 2**53 + 1,
                "flag": True,
                "maybe_flag": None,
                "maybe_int": 3,
                "label": 'a "quoted" \\ label\n',
                "unicode": "ñandú 🔥",
            },
        },
        {
            "type": "Feature",
            "geometry": MultiPolygon(
                [_polygon(5, 5), _polygon(9, 9)]
            ).__geo_interface__,
            "properties": {
                "fdist": 233,
                "fraction": 1e-7,
                "big": -(2**62),
                "flag": False,
                "maybe_flag": False,
                "maybe_int": None,
                "label": "",
                "unicode": None,
            },
        },
    ]
    gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:32612")
    _assert_body_matches(gdf)


def test_concatenated_features_match_to_json():
    """Concatenation appends features with different columns, leaving NaN
    and None where a source lacks a column."""
    roads = gpd.GeoDataFrame(
        {"type": ["primary"], "name": ["Main St"]},
        geometry=[_polygon(0, 0)],
        crs="EPSG:32612",
    )
    buildings = gpd.GeoDataFrame(
        {"height": [7.5]}, geometry=[_polygon(5, 5)], crs="EPSG:32612"
    )
    roads["source_feature_id"] = "a"
    buildings["source_feature_id"] = "b"
    rows = gpd.GeoDataFrame(
        pd.concat([roads, buildings], ignore_index=True), crs="EPSG:32612"
    )
    _assert_body_matches(rows)


def test_geometry_edge_cases_match_to_json():
    """Null and empty geometries, 3D coordinates and coordinates that need
    every digit of a double."""
    rng = np.random.default_rng(1)
    gdf = gpd.GeoDataFrame(
        {"n": range(9)},
        geometry=[
            None,
            Polygon(),
            Point(),
            Point(1, 2, 3),
            LineString([(0, 0, 1), (1, 1, 2)]),
            Polygon([(0, 0, 5), (1, 0, 5), (1, 1, 6), (0, 0, 5)]),
            MultiPolygon([_polygon(0, 0), _polygon(1e-9, 1e16)]),
            MultiPoint(rng.standard_normal((50, 2)) * 1e5).convex_hull,
            LineString(rng.uniform(-180, 180, (20, 2))),
        ],
        crs="EPSG:4326",
    )
    _assert_body_matches(gdf)


def test_no_property_columns_match_to_json():
    gdf = gpd.GeoDataFrame(geometry=[_polygon(0, 0), None], crs="EPSG:32612")
    _assert_body_matches(gdf)


def test_crs_without_ogc_urn_matches_to_json():
    """A CRS with no authority: ``to_json`` warns and writes no ``crs``."""
    gdf = gpd.GeoDataFrame(
        {"n": [1]},
        geometry=[_polygon(0, 0)],
        crs="+proj=tmerc +lat_0=0 +lon_0=-111.5 +k=0.9996 +x_0=0 +y_0=0 +ellps=GRS80",
    )
    with pytest.warns(UserWarning, match="not representable"):
        _assert_body_matches(gdf)


def test_infinite_property_falls_back_to_to_json():
    """json.dumps writes ``Infinity``, orjson ``null``."""
    gdf = gpd.GeoDataFrame(
        {"v": [1.0, np.inf]},
        geometry=[_polygon(0, 0), _polygon(5, 5)],
        crs="EPSG:32612",
    )
    _assert_body_matches(gdf, fast=False)


def test_infinite_dictionary_property_falls_back_to_to_json():
    """A dictionary-encoded float column reads back as a categorical."""
    gdf = gpd.GeoDataFrame(
        {"v": pd.Categorical([1.0, np.inf])},
        geometry=[_polygon(0, 0), _polygon(5, 5)],
        crs="EPSG:32612",
    )
    _assert_body_matches(gdf, fast=False)


def test_nested_property_falls_back_to_to_json():
    """Struct properties may hold NaN, which json.dumps writes as ``NaN``."""
    gdf = gpd.GeoDataFrame(
        {"meta": [{"a": 1.0}, {"a": np.nan}]},
        geometry=[_polygon(0, 0), _polygon(5, 5)],
        crs="EPSG:32612",
    )
    _assert_body_matches(gdf, fast=False)


def test_non_finite_coordinate_falls_back_to_to_json():
    """GEOS writes NaN coordinates as ``null``, json.dumps as ``NaN``."""
    gdf = gpd.GeoDataFrame(
        {"n": [1, 2]},
        geometry=[LineString([(0, 0), (np.nan, 1)]), Point(1, 2, np.nan)],
        crs="EPSG:32612",
    )
    _assert_body_matches(gdf, fast=False)


def test_m_coordinates_fall_back_to_to_json():
    """GEOS drops M coordinates; ``mapping`` writes them."""
    gdf = gpd.GeoDataFrame(
        {"n": [1]},
        geometry=[shapely.from_wkt("LINESTRING M (0 0 1, 1 1 2)")],
        crs="EPSG:32612",
    )
    _assert_body_matches(gdf, fast=False)


@pytest.mark.parametrize(
    "column",
    [
        pd.to_datetime(["2024-01-01"]),
        pa.array([datetime.date(2024, 1, 1)], pa.date32()),
        pa.array([datetime.time(12, 30)], pa.time64("us")),
    ],
    ids=["timestamp", "date", "time"],
)
def test_temporal_property_raises_as_to_json_does(column):
    """json.dumps rejects dates and times, and orjson writes some of them;
    the fallback keeps ``to_json``'s error."""
    gdf = gpd.GeoDataFrame(
        {
            "when": pd.Series(
                column,
                dtype=None
                if isinstance(column, pd.Index)
                else pd.ArrowDtype(column.type),
            )
        },
        geometry=[_polygon(0, 0)],
        crs="EPSG:32612",
    )
    table = _row_groups(gdf).read_row_group(0)
    with pytest.raises(TypeError):
        features_cache._partition_geojson(table, 0)


def test_mixed_float_dtypes_match_to_json():
    """A nullable float column next to a numpy one."""
    gdf = gpd.GeoDataFrame(
        {"a": pd.array([1.5, None], dtype="Float64"), "b": [1.0, 2.0]},
        geometry=[_polygon(0, 0), _polygon(5, 5)],
        crs="EPSG:32612",
    )
    _assert_body_matches(gdf)


@pytest.mark.parametrize(
    "wkt",
    [
        "GEOMETRYCOLLECTION (POLYGON EMPTY, LINESTRING (0 0, 1 1))",
        "GEOMETRYCOLLECTION (GEOMETRYCOLLECTION (POLYGON EMPTY), POINT (1 2))",
    ],
    ids=["empty-member", "nested"],
)
def test_geometry_collection_with_empty_member_falls_back_to_to_json(wkt):
    """GEOS and ``mapping`` write an empty member polygon differently."""
    gdf = gpd.GeoDataFrame(
        {"n": [1]},
        geometry=[shapely.from_wkt(wkt)],
        crs="EPSG:32612",
    )
    _assert_body_matches(gdf, fast=False)


def test_read_partition_ids_and_size_cap(monkeypatch):
    """``_read_partition_sync`` offsets ids by the preceding row groups and
    raises PartitionTooLarge over ``MAX_RESPONSE_BYTES``."""
    gdf = gpd.GeoDataFrame(
        {"tree_id": np.arange(1500)},
        geometry=[_polygon(i, i) for i in range(1500)],
        crs="EPSG:32612",
    )
    pf = _row_groups(gdf)
    monkeypatch.setattr(features_cache, "_open_parquet_file", lambda *_: pf)

    payload, count, total = features_cache._read_partition_sync("d", "f", 1)
    ids = [feature["id"] for feature in json.loads(payload)["features"]]
    assert (count, total) == (500, 1500)
    assert ids == [str(i) for i in range(1000, 1500)]

    monkeypatch.setattr(features_cache, "MAX_RESPONSE_BYTES", len(payload) - 1)
    with pytest.raises(features_cache.PartitionTooLarge):
        features_cache._read_partition_sync("d", "f", 1)
