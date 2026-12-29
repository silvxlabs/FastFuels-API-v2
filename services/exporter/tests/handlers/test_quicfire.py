"""
Unit tests for the QUIC-Fire export handler.

These tests build synthetic xarray Datasets in memory, patch the GCS-loading
and Firestore lookups, capture the zip the handler builds, and verify the
output file contents byte-for-byte (Fortran record dtype/shape, surface +
canopy stitching math, Y-flip, NaN handling, optional file presence).

End-to-end tests against real GCS live in tests/integration/test_quicfire.py.
"""

import io
import json
import os
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import pytest
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
from exporter.handlers.quicfire import export_quicfire
from rasterio.transform import from_bounds
from scipy.io import FortranFile

_NX = 4
_NY = 3
_NZ = 5
_DX = 30.0
_DZ = 1.0
_WEST = 500000.0
_NORTH = 5200000.0 + _NY * _DX  # 5200090
_TRANSFORM = list(
    from_bounds(_WEST, _NORTH - _NY * _DX, _WEST + _NX * _DX, _NORTH, _NX, _NY)
)


def noop_progress(message: str, percent: int | None = None):
    pass


def _xy_coords(nx: int, ny: int, west: float = _WEST, north: float = _NORTH):
    """Cell-center UTM coords for the canonical fire grid lattice."""
    return {
        "y": north - _DX * (np.arange(ny) + 0.5),
        "x": west + _DX * (np.arange(nx) + 0.5),
    }


def _make_3d_dataset(
    bands: dict[str, np.ndarray],
    *,
    west: float = _WEST,
    north: float = _NORTH,
) -> xr.Dataset:
    """Build a tree-voxel-shaped Dataset with (z, y, x) dims on the fire-grid lattice."""
    sample = next(iter(bands.values()))
    nz, ny, nx = sample.shape
    ds = xr.Dataset(
        data_vars={name: (("z", "y", "x"), arr) for name, arr in bands.items()},
        coords={
            "z": np.arange(nz, dtype=np.float64),
            **_xy_coords(nx, ny, west=west, north=north),
        },
    )
    ds = ds.rio.write_crs("EPSG:32611")
    return ds


def _make_2d_dataset(
    bands: dict[str, np.ndarray],
    *,
    west: float = _WEST,
    north: float = _NORTH,
) -> xr.Dataset:
    sample = next(iter(bands.values()))
    ny, nx = sample.shape
    ds = xr.Dataset(
        data_vars={name: (("y", "x"), arr) for name, arr in bands.items()},
        coords=_xy_coords(nx, ny, west=west, north=north),
    )
    ds = ds.rio.write_crs("EPSG:32611")
    return ds


def _fake_domain_doc() -> dict:
    """Minimal valid domain doc with one Polygon feature."""
    return {
        "id": "test-domain",
        "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
        "features": [
            {
                "type": "Feature",
                "properties": {"role": "domain"},
                "geometry": {
                    "type": "Polygon",
                    # JSON-stringified per the Firestore convention.
                    "coordinates": json.dumps(
                        [
                            [
                                [-114.0, 46.8],
                                [-113.99, 46.8],
                                [-113.99, 46.81],
                                [-114.0, 46.81],
                                [-114.0, 46.8],
                            ]
                        ]
                    ),
                },
            }
        ],
    }


def _build_source(
    *,
    canopy_grid_id: str = "tree",
    surface_grid_id: str = "uniform",
    topo_grid_id: str | None = None,
    canopy_savr_grid_id: str | None = None,
    surface_savr_grid_id: str | None = None,
) -> dict:
    source: dict = {
        "name": "quicfire",
        "domain_id": "test-domain",
        "canopy_bulk_density": {
            "grid_id": canopy_grid_id,
            "band": "bulk_density.foliage.live",
        },
        "canopy_moisture": {"grid_id": canopy_grid_id, "band": "fuel_moisture.live"},
        "surface_fuel_load": {"grid_id": surface_grid_id, "band": "fuel_load.1hr"},
        "surface_fuel_depth": {"grid_id": surface_grid_id, "band": "fuel_depth"},
        "surface_moisture": {"grid_id": surface_grid_id, "band": "fuel_moisture.1hr"},
        "rhof_merge": "sum",
        "moist_merge": "weighted_avg",
        "savr_merge": "weighted_avg",
        "georeference": {
            "crs": "EPSG:32611",
            "transform": _TRANSFORM,
            "shape": [_NZ, _NY, _NX],
            "z_resolution": _DZ,
            "z_origin": 0.0,
        },
    }
    if topo_grid_id:
        source["topography"] = {"grid_id": topo_grid_id, "band": "elevation"}
    if canopy_savr_grid_id and surface_savr_grid_id:
        source["canopy_savr"] = {"grid_id": canopy_savr_grid_id, "band": "savr.foliage"}
        source["surface_savr"] = {"grid_id": surface_savr_grid_id, "band": "savr.1hr"}
    return source


class _UnseekableWriter(io.RawIOBase):
    """Write-only, unseekable stream, like the GCS blob writer."""

    def __init__(self, f):
        self._f = f

    def writable(self):
        return True

    def write(self, b):
        return self._f.write(b)

    def tell(self):
        return self._f.tell()


@pytest.fixture
def captured_zip(tmp_path) -> Iterator[dict]:
    """Patch GCS upload + domain Firestore read; capture the streamed zip locally.

    Yields a mutable dict whose ``zip_path`` key the handler populates with
    the local path of the zip it would have uploaded. Tests inspect the zip
    directly after calling ``export_quicfire``.
    """
    captured = {"zip_path": None, "gcs_path": None}

    @contextmanager
    def fake_open_upload(export):
        path = tmp_path / "captured.zip"
        captured["zip_path"] = str(path)
        captured["gcs_path"] = f"gs://exports/{export['id']}/captured.zip"
        with open(path, "wb") as f:
            yield captured["gcs_path"], _UnseekableWriter(f)

    class _FakeSnapshot:
        def to_dict(self):
            return _fake_domain_doc()

    def fake_get_document(_collection, _doc_id, **_kwargs):
        return None, _FakeSnapshot()

    with (
        patch("exporter.handlers.quicfire._open_upload", fake_open_upload),
        patch("exporter.handlers.quicfire.get_document", side_effect=fake_get_document),
    ):
        yield captured


@pytest.fixture
def patch_load_grid():
    """Return a context manager that patches load_grid_zarr with a dict-of-Datasets."""

    def _patch(grids: dict[str, xr.Dataset]):
        return patch(
            "exporter.handlers.quicfire.load_grid_zarr",
            side_effect=lambda gid: grids[gid],
        )

    return _patch


def _read_3d(zip_path: str, member: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as f:
            data = f.read()
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        with FortranFile(tmp_path, "r") as ff:
            arr = ff.read_record(dtype=np.float32)
    finally:
        os.unlink(tmp_path)
    return arr.reshape(_NZ, _NY, _NX)


def _read_2d(zip_path: str, member: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as f:
            data = f.read()
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        with FortranFile(tmp_path, "r") as ff:
            arr = ff.read_record(dtype=np.float32)
    finally:
        os.unlink(tmp_path)
    return arr.reshape(_NY, _NX)


class TestExportQuicfireMinimal:
    def test_minimal_zip_contents(self, captured_zip, patch_load_grid):
        canopy_rhof = np.full((_NZ, _NY, _NX), 0.2, dtype=np.float32)
        canopy_rhof[0] = 0.0  # no canopy at the bottom slab
        canopy_moist = np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32)
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": canopy_rhof,
                "fuel_moisture.live": canopy_moist,
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.5, dtype=np.float32),
                "fuel_depth": np.full((_NY, _NX), 0.1, dtype=np.float32),
                "fuel_moisture.1hr": np.full((_NY, _NX), 6.0, dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            gcs_path = export_quicfire(
                {"id": "exp-1", "name": ""},
                _build_source(),
                noop_progress,
            )

        assert gcs_path == captured_zip["gcs_path"]
        with zipfile.ZipFile(captured_zip["zip_path"]) as zf:
            assert set(zf.namelist()) == {
                "treesrhof.dat",
                "treesmoist.dat",
                "treesfueldepth.dat",
                "metadata.json",
                "domain.geojson",
            }

    def test_treesrhof_surface_at_k0_canopy_above(self, captured_zip, patch_load_grid):
        canopy_rhof = np.full((_NZ, _NY, _NX), 0.2, dtype=np.float32)
        canopy_rhof[0] = 0.0
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": canopy_rhof,
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.5, dtype=np.float32),
                "fuel_depth": np.full((_NY, _NX), 0.1, dtype=np.float32),
                "fuel_moisture.1hr": np.full((_NY, _NX), 6.0, dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire({"id": "exp-2", "name": ""}, _build_source(), noop_progress)

        rhof = _read_3d(captured_zip["zip_path"], "treesrhof.dat")
        # Surface contribution at k=0: load/dz = 0.5/1.0 = 0.5.
        assert np.allclose(rhof[0], 0.5)
        # Canopy at k>0 unchanged (Y-flip is a permutation, all values still 0.2).
        assert np.allclose(rhof[1:], 0.2)

    def test_treesmoist_mass_weighted(self, captured_zip, patch_load_grid):
        # Canopy bulk density at k=0 = 0.3, surface_load/dz = 0.7 → total = 1.0.
        # canopy_moist = 0.5 (50%), surf_moist = 0.1 (10%)
        # weighted_avg = (0.3*0.5 + 0.7*0.1) / 1.0 = 0.22
        canopy_rhof = np.full((_NZ, _NY, _NX), 0.3, dtype=np.float32)
        canopy_moist = np.full((_NZ, _NY, _NX), 50.0, dtype=np.float32)
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": canopy_rhof,
                "fuel_moisture.live": canopy_moist,
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.7, dtype=np.float32),
                "fuel_depth": np.full((_NY, _NX), 0.1, dtype=np.float32),
                "fuel_moisture.1hr": np.full((_NY, _NX), 10.0, dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire({"id": "exp-3", "name": ""}, _build_source(), noop_progress)

        moist = _read_3d(captured_zip["zip_path"], "treesmoist.dat")
        # eps in the divide makes the result 0.22 - tiny correction; tolerance accommodates.
        assert np.allclose(moist[0], 0.22, atol=1e-5)
        # Above k=0, moist = canopy_moist / 100 = 0.5
        assert np.allclose(moist[1:], 0.5)

    def test_treesfueldepth_surface_only_at_k0(self, captured_zip, patch_load_grid):
        canopy_rhof = np.zeros((_NZ, _NY, _NX), dtype=np.float32)
        canopy_rhof[2] = 0.4
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": canopy_rhof,
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.5, dtype=np.float32),
                "fuel_depth": np.full((_NY, _NX), 0.13, dtype=np.float32),
                "fuel_moisture.1hr": np.full((_NY, _NX), 6.0, dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire({"id": "exp-4", "name": ""}, _build_source(), noop_progress)

        depth = _read_3d(captured_zip["zip_path"], "treesfueldepth.dat")
        assert np.allclose(depth[0], 0.13)
        assert np.allclose(depth[1:], 0.0)

    def test_dtype_is_float32(self, captured_zip, patch_load_grid):
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": np.zeros(
                    (_NZ, _NY, _NX), dtype=np.float64
                ),
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float64),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.5, dtype=np.float64),
                "fuel_depth": np.full((_NY, _NX), 0.1, dtype=np.float64),
                "fuel_moisture.1hr": np.full((_NY, _NX), 6.0, dtype=np.float64),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire({"id": "exp-5", "name": ""}, _build_source(), noop_progress)

        rhof = _read_3d(captured_zip["zip_path"], "treesrhof.dat")
        assert rhof.dtype == np.float32

    def test_nan_replaced_with_zero(self, captured_zip, patch_load_grid):
        canopy_rhof = np.full((_NZ, _NY, _NX), 0.2, dtype=np.float32)
        canopy_rhof[0, 0, 0] = (
            np.nan
        )  # NaN at k=0 corner; gets stitched then NaN-cleaned
        canopy_rhof[3, 1, 1] = np.nan  # NaN at k>0
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": canopy_rhof,
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.5, dtype=np.float32),
                "fuel_depth": np.full((_NY, _NX), 0.1, dtype=np.float32),
                "fuel_moisture.1hr": np.full((_NY, _NX), 6.0, dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire({"id": "exp-6", "name": ""}, _build_source(), noop_progress)

        rhof = _read_3d(captured_zip["zip_path"], "treesrhof.dat")
        assert not np.any(np.isnan(rhof))


class TestYFlip:
    def test_y_flip_applied_to_3d(self, captured_zip, patch_load_grid):
        # Mark each y row with a unique value so Y-flip is detectable.
        canopy_rhof = np.zeros((_NZ, _NY, _NX), dtype=np.float32)
        canopy_rhof[2, :, :] = (
            np.arange(_NY).reshape(_NY, 1) + 1
        )  # row j gets value j+1 at k=2

        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": canopy_rhof,
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_depth": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_moisture.1hr": np.zeros((_NY, _NX), dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire({"id": "exp-7", "name": ""}, _build_source(), noop_progress)

        rhof = _read_3d(captured_zip["zip_path"], "treesrhof.dat")
        # Original row j had value j+1; after Y-flip, row j holds (NY-j) at k=2.
        for j in range(_NY):
            assert np.allclose(rhof[2, j, :], _NY - j)

    def test_y_flip_applied_to_topo(self, captured_zip, patch_load_grid):
        elevation = (
            np.arange(_NY).reshape(_NY, 1).repeat(_NX, axis=1).astype(np.float32) + 1
        )
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": np.zeros(
                    (_NZ, _NY, _NX), dtype=np.float32
                ),
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_depth": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_moisture.1hr": np.zeros((_NY, _NX), dtype=np.float32),
            }
        )
        topo_ds = _make_2d_dataset({"elevation": elevation})

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds, "topo": topo_ds}):
            export_quicfire(
                {"id": "exp-8", "name": ""},
                _build_source(topo_grid_id="topo"),
                noop_progress,
            )

        topo = _read_2d(captured_zip["zip_path"], "topo.dat")
        for j in range(_NY):
            assert np.allclose(topo[j, :], _NY - j)


class TestOptionalLayers:
    def test_topography_present_when_role_set(self, captured_zip, patch_load_grid):
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": np.zeros(
                    (_NZ, _NY, _NX), dtype=np.float32
                ),
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_depth": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_moisture.1hr": np.zeros((_NY, _NX), dtype=np.float32),
            }
        )
        topo_ds = _make_2d_dataset(
            {"elevation": np.full((_NY, _NX), 1500.0, dtype=np.float32)}
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds, "topo": topo_ds}):
            export_quicfire(
                {"id": "exp-9", "name": ""},
                _build_source(topo_grid_id="topo"),
                noop_progress,
            )

        with zipfile.ZipFile(captured_zip["zip_path"]) as zf:
            assert "topo.dat" in zf.namelist()
        topo = _read_2d(captured_zip["zip_path"], "topo.dat")
        assert np.allclose(topo, 1500.0)

    def test_treesss_present_when_savr_pair_set(self, captured_zip, patch_load_grid):
        canopy_rhof = np.full((_NZ, _NY, _NX), 0.5, dtype=np.float32)
        canopy_rhof[0] = 0.0  # surface-only at bottom slab
        canopy_savr = np.full((_NZ, _NY, _NX), 1000.0, dtype=np.float32)
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": canopy_rhof,
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
                "savr.foliage": canopy_savr,
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.5, dtype=np.float32),
                "fuel_depth": np.full((_NY, _NX), 0.1, dtype=np.float32),
                "fuel_moisture.1hr": np.full((_NY, _NX), 6.0, dtype=np.float32),
                "savr.1hr": np.full((_NY, _NX), 2000.0, dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire(
                {"id": "exp-10", "name": ""},
                _build_source(
                    canopy_savr_grid_id="tree", surface_savr_grid_id="uniform"
                ),
                noop_progress,
            )

        with zipfile.ZipFile(captured_zip["zip_path"]) as zf:
            assert "treesss.dat" in zf.namelist()

        ss = _read_3d(captured_zip["zip_path"], "treesss.dat")
        # Surface-only k=0: SAVR = 2000, particle size = 2/2000 = 0.001 m
        assert np.allclose(ss[0], 0.001)
        # Canopy above k=0: SAVR = 1000, particle size = 2/1000 = 0.002 m
        assert np.allclose(ss[1:], 0.002)

    def test_treesss_absent_when_savr_not_set(self, captured_zip, patch_load_grid):
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": np.zeros(
                    (_NZ, _NY, _NX), dtype=np.float32
                ),
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_depth": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_moisture.1hr": np.zeros((_NY, _NX), dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire(
                {"id": "exp-11", "name": ""}, _build_source(), noop_progress
            )

        with zipfile.ZipFile(captured_zip["zip_path"]) as zf:
            assert "treesss.dat" not in zf.namelist()


class TestMetadata:
    def test_metadata_contents(self, captured_zip, patch_load_grid):
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": np.zeros(
                    (_NZ, _NY, _NX), dtype=np.float32
                ),
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_depth": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_moisture.1hr": np.zeros((_NY, _NX), dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire(
                {"id": "exp-meta", "name": "blue mountain run"},
                _build_source(),
                noop_progress,
            )

        with zipfile.ZipFile(captured_zip["zip_path"]) as zf:
            with zf.open("metadata.json") as f:
                meta = json.loads(f.read())

        assert meta["format"] == "quicfire"
        assert meta["export_id"] == "exp-meta"
        assert meta["export_name"] == "blue mountain run"
        # The sidecar keeps its explicit cell-count / cell-size shape even
        # though the source now stores an equivalent Georeference3D.
        fg = meta["fire_grid"]
        assert fg["nx"] == _NX
        assert fg["ny"] == _NY
        assert fg["nz"] == _NZ
        assert fg["dx"] == _DX
        assert fg["dy"] == _DX
        assert fg["dz"] == _DZ
        assert fg["transform"] == _TRANSFORM
        assert fg["z_origin"] == 0.0
        assert fg["crs"] == "EPSG:32611"
        assert "completed_on" in meta
        assert meta["source"]["name"] == "quicfire"


class TestDomainGeojson:
    def test_domain_geojson_parsed_and_written(self, captured_zip, patch_load_grid):
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": np.zeros(
                    (_NZ, _NY, _NX), dtype=np.float32
                ),
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_depth": np.zeros((_NY, _NX), dtype=np.float32),
                "fuel_moisture.1hr": np.zeros((_NY, _NX), dtype=np.float32),
            }
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire(
                {"id": "exp-dom", "name": ""}, _build_source(), noop_progress
            )

        with zipfile.ZipFile(captured_zip["zip_path"]) as zf:
            with zf.open("domain.geojson") as f:
                gj = json.loads(f.read())

        assert gj["type"] == "FeatureCollection"
        feature = gj["features"][0]
        # Coordinates were JSON-stringified in the fake doc; the handler must parse them.
        coords = feature["geometry"]["coordinates"]
        assert isinstance(coords, list)
        assert isinstance(coords[0], list)  # outer ring
        assert isinstance(coords[0][0], list)  # first vertex
        assert len(coords[0]) == 5  # closed polygon


class TestMaxMerge:
    """Default `moist_merge="max"` matches v1 behavior at k=0."""

    def test_max_merge_used_when_unset(self, captured_zip, patch_load_grid):
        canopy_moist = np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32)  # 100%
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": np.full(
                    (_NZ, _NY, _NX), 0.2, dtype=np.float32
                ),
                "fuel_moisture.live": canopy_moist,
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.5, dtype=np.float32),
                "fuel_depth": np.full((_NY, _NX), 0.1, dtype=np.float32),
                "fuel_moisture.1hr": np.full((_NY, _NX), 6.0, dtype=np.float32),  # 6%
            }
        )

        source = _build_source()
        source.pop("moist_merge", None)  # exercise the default

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire({"id": "exp-max", "name": ""}, source, noop_progress)

        moist = _read_3d(captured_zip["zip_path"], "treesmoist.dat")
        # max(1.0, 0.06) = 1.0 at k=0; canopy 1.0 elsewhere.
        assert np.allclose(moist[0], 1.0)
        assert np.allclose(moist[1:], 1.0)

    def test_max_merge_takes_surface_when_higher(self, captured_zip, patch_load_grid):
        canopy_moist = np.full((_NZ, _NY, _NX), 5.0, dtype=np.float32)  # 5%
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": np.full(
                    (_NZ, _NY, _NX), 0.1, dtype=np.float32
                ),
                "fuel_moisture.live": canopy_moist,
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.5, dtype=np.float32),
                "fuel_depth": np.full((_NY, _NX), 0.1, dtype=np.float32),
                "fuel_moisture.1hr": np.full((_NY, _NX), 80.0, dtype=np.float32),
            }
        )

        source = _build_source()
        source["moist_merge"] = "max"

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire({"id": "exp-max2", "name": ""}, source, noop_progress)

        moist = _read_3d(captured_zip["zip_path"], "treesmoist.dat")
        # max(0.05, 0.80) = 0.80 at k=0; 0.05 above.
        assert np.allclose(moist[0], 0.80, atol=1e-5)
        assert np.allclose(moist[1:], 0.05, atol=1e-5)


class TestCropOversizedRole:
    """Role grids that extend beyond the fire-grid extent are cropped by
    integer slicing — never resampled."""

    def test_oversized_surface_grid_is_cropped(self, captured_zip, patch_load_grid):
        # Build a surface dataset one full cell larger than the fire grid in
        # every direction. The grid's UTM origin shifts west and north by one
        # cell, so the fire-grid window starts at (i0=1, j0=1).
        big_nx = _NX + 2
        big_ny = _NY + 2
        canopy_rhof = np.zeros((_NZ, _NY, _NX), dtype=np.float32)
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": canopy_rhof,
                "fuel_moisture.live": np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32),
            }
        )
        # Fill the surface grid with a sentinel everywhere and place a unique
        # marker (42.0) at the cell that should end up at fire-grid (0, 0).
        # That cell is at outer-array index (j=1, i=1) — one row down from top,
        # one col in from left — when the surface grid is offset one cell
        # west / one cell north of the fire grid.
        big_load = np.full((big_ny, big_nx), 99.0, dtype=np.float32)
        big_load[1 : 1 + _NY, 1 : 1 + _NX] = 0.5
        big_load[1, 1] = 42.0
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": big_load,
                "fuel_depth": np.full((big_ny, big_nx), 0.1, dtype=np.float32),
                "fuel_moisture.1hr": np.full((big_ny, big_nx), 6.0, dtype=np.float32),
            },
            west=_WEST - _DX,
            north=_NORTH + _DX,
        )

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire(
                {"id": "exp-crop", "name": ""}, _build_source(), noop_progress
            )

        rhof = _read_3d(captured_zip["zip_path"], "treesrhof.dat")
        # The export is Y-flipped, so what was fire-grid (j=0, i=0) lands at
        # rhof[0, -1, 0]. Marker value 42.0/dz = 42.0 (dz=1).
        assert rhof[0, -1, 0] == pytest.approx(42.0)
        # Everywhere else at k=0 is the cropped inner sentinel 0.5.
        inner = rhof[0].copy()
        inner[-1, 0] = 0.5  # mask the marker we just checked
        assert np.allclose(inner, 0.5)
        # The surrounding 99.0 sentinels are nowhere in the output — the crop
        # was correct.
        assert not np.any(rhof == 99.0)


class TestMissingCanopy:
    """Canopy nodata (NaN or the band's sentinel) contributes nothing."""

    @pytest.mark.parametrize("missing", [np.nan, -9999.0])
    def test_missing_canopy_keeps_surface(self, captured_zip, patch_load_grid, missing):
        canopy_rhof = np.full((_NZ, _NY, _NX), 0.2, dtype=np.float32)
        canopy_moist = np.full((_NZ, _NY, _NX), 100.0, dtype=np.float32)
        canopy_rhof[0, 0, 0] = missing
        canopy_moist[0, 0, 0] = missing
        canopy_rhof[3, 0, 0] = missing
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": canopy_rhof,
                "fuel_moisture.live": canopy_moist,
            }
        )
        for band in tree_ds.data_vars:
            tree_ds[band].rio.write_nodata(-9999.0, inplace=True)
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": np.full((_NY, _NX), 0.5, dtype=np.float32),
                "fuel_depth": np.full((_NY, _NX), 0.1, dtype=np.float32),
                "fuel_moisture.1hr": np.full((_NY, _NX), 6.0, dtype=np.float32),
            }
        )
        source = _build_source()
        source.pop("moist_merge")  # default max merge

        with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
            export_quicfire({"id": "exp-nd", "name": ""}, source, noop_progress)

        rhof = _read_3d(captured_zip["zip_path"], "treesrhof.dat")
        moist = _read_3d(captured_zip["zip_path"], "treesmoist.dat")
        # Output is Y-flipped: input row 0 is output row _NY - 1.
        assert rhof[0, _NY - 1, 0] == pytest.approx(0.5)
        assert moist[0, _NY - 1, 0] == pytest.approx(0.06)
        assert rhof[3, _NY - 1, 0] == 0.0
        assert rhof[0, 0, 0] == pytest.approx(0.7)


class TestZSlabs:
    """Canopy bands are read in z-slabs; output must not depend on slab size."""

    @pytest.mark.parametrize("moist_merge", ["max", "weighted_avg"])
    def test_slabbed_output_matches_single_slab(
        self, captured_zip, patch_load_grid, moist_merge
    ):
        rng = np.random.default_rng(0)
        tree_ds = _make_3d_dataset(
            {
                "bulk_density.foliage.live": rng.random((_NZ, _NY, _NX), np.float32),
                "fuel_moisture.live": rng.random((_NZ, _NY, _NX), np.float32) * 200,
                "savr.foliage": rng.random((_NZ, _NY, _NX), np.float32) * 5000,
            }
        )
        surf_ds = _make_2d_dataset(
            {
                "fuel_load.1hr": rng.random((_NY, _NX), np.float32),
                "fuel_depth": rng.random((_NY, _NX), np.float32),
                "fuel_moisture.1hr": rng.random((_NY, _NX), np.float32) * 30,
                "savr.1hr": rng.random((_NY, _NX), np.float32) * 5000,
            }
        )
        source = _build_source(
            canopy_savr_grid_id="tree", surface_savr_grid_id="uniform"
        )
        source["moist_merge"] = moist_merge
        members = [
            "treesrhof.dat",
            "treesmoist.dat",
            "treesfueldepth.dat",
            "treesss.dat",
        ]

        def run(export_id: str) -> dict[str, bytes]:
            with patch_load_grid({"tree": tree_ds, "uniform": surf_ds}):
                export_quicfire({"id": export_id, "name": ""}, source, noop_progress)
            with zipfile.ZipFile(captured_zip["zip_path"]) as zf:
                return {m: zf.read(m) for m in members}

        single = run("exp-one-slab")
        # Two layers per slab over _NZ=5 layers: slabs of 2, 2, 1.
        with patch("exporter.handlers.quicfire._SLAB_CELLS", 2 * _NY * _NX):
            slabbed = run("exp-slabs")

        assert slabbed == single


# Surface-only mode: no canopy roles, one-layer fire grid.

_SURF_DZ = 0.5


def _surface_only_source(
    *, surface_savr: bool = False, topography: bool = False
) -> dict:
    source: dict = {
        "name": "quicfire",
        "domain_id": "test-domain",
        "canopy_bulk_density": None,
        "canopy_moisture": None,
        "canopy_savr": None,
        "surface_fuel_load": {"grid_id": "surface", "band": "fuel_load.1hr"},
        "surface_fuel_depth": {"grid_id": "surface", "band": "fuel_depth"},
        "surface_moisture": {"grid_id": "surface", "band": "fuel_moisture.1hr"},
        "surface_savr": None,
        "topography": None,
        "rhof_merge": "sum",
        "moist_merge": "max",
        "savr_merge": "weighted_avg",
        "georeference": {
            "crs": "EPSG:32611",
            "transform": _TRANSFORM,
            "shape": [1, _NY, _NX],
            "z_resolution": _SURF_DZ,
            "z_origin": 0.0,
        },
    }
    if surface_savr:
        source["surface_savr"] = {"grid_id": "surface", "band": "savr.1hr"}
    if topography:
        source["topography"] = {"grid_id": "topo", "band": "elevation"}
    return source


def _ramp(start: float, step: float) -> np.ndarray:
    """A (ny, nx) float32 array with a distinct value in every cell."""
    return (start + step * np.arange(_NY * _NX)).reshape(_NY, _NX).astype(np.float32)


def _surface_only_grids() -> dict[str, xr.Dataset]:
    savr = _ramp(1000.0, 500.0)
    savr[0, 0] = 0.0  # a cell with no resolvable fuel geometry
    return {
        "surface": _make_2d_dataset(
            {
                "fuel_load.1hr": _ramp(0.1, 0.05),
                "fuel_depth": _ramp(0.2, 0.01),
                "fuel_moisture.1hr": _ramp(5.0, 1.0),
                "savr.1hr": savr,
            }
        ),
        "topo": _make_2d_dataset({"elevation": _ramp(1500.0, 2.0)}),
    }


def _member_bytes(zip_path: str, member: str) -> bytes:
    with zipfile.ZipFile(zip_path) as zf:
        return zf.read(member)


def _v1_record_bytes(surface_2d: np.ndarray, tmp_path) -> bytes:
    """Bytes v1 writes for a surface-only `.dat` file.

    v1 (`FastFuels-v1/services/exporter/exporter/quicfire.py`) adds a z axis to
    the 2D surface array, flips it on axis 1 (Y), casts to float32, and writes
    one record with `scipy.io.FortranFile`.
    """
    arr = np.flip(np.expand_dims(surface_2d, axis=0), axis=1).astype(np.float32)
    path = tmp_path / "v1.dat"
    with FortranFile(path, "w") as f:
        f.write_record(arr)
    return path.read_bytes()


class TestSurfaceOnly:
    def _run(self, patch_load_grid, source: dict) -> list[str]:
        """Run the handler; return the grid ids it loaded."""
        with patch_load_grid(_surface_only_grids()) as load:
            export_quicfire({"id": "exp-surf", "name": ""}, source, noop_progress)
        return [c.args[0] for c in load.call_args_list]

    def test_zip_contents(self, captured_zip, patch_load_grid):
        self._run(patch_load_grid, _surface_only_source())
        with zipfile.ZipFile(captured_zip["zip_path"]) as zf:
            assert set(zf.namelist()) == {
                "treesrhof.dat",
                "treesmoist.dat",
                "treesfueldepth.dat",
                "metadata.json",
                "domain.geojson",
            }

    def test_optional_files(self, captured_zip, patch_load_grid):
        self._run(
            patch_load_grid, _surface_only_source(surface_savr=True, topography=True)
        )
        with zipfile.ZipFile(captured_zip["zip_path"]) as zf:
            assert {"treesss.dat", "topo.dat"} <= set(zf.namelist())

    def test_no_canopy_grid_loaded(self, captured_zip, patch_load_grid):
        loaded = self._run(patch_load_grid, _surface_only_source(topography=True))
        assert set(loaded) == {"surface", "topo"}

    def test_each_record_is_one_layer(self, captured_zip, patch_load_grid):
        self._run(patch_load_grid, _surface_only_source(surface_savr=True))
        for member in (
            "treesrhof.dat",
            "treesmoist.dat",
            "treesfueldepth.dat",
            "treesss.dat",
        ):
            data = _member_bytes(captured_zip["zip_path"], member)
            # uint32 marker + ny*nx float32 values + uint32 marker
            assert len(data) == 4 + _NY * _NX * 4 + 4, member

    def test_treesrhof_is_load_over_dz(self, captured_zip, patch_load_grid):
        self._run(patch_load_grid, _surface_only_source())
        rhof = _read_2d(captured_zip["zip_path"], "treesrhof.dat")
        expected = np.flipud(_ramp(0.1, 0.05) / np.float32(_SURF_DZ))
        np.testing.assert_array_equal(rhof, expected)

    def test_treesmoist_is_fraction(self, captured_zip, patch_load_grid):
        self._run(patch_load_grid, _surface_only_source())
        moist = _read_2d(captured_zip["zip_path"], "treesmoist.dat")
        np.testing.assert_array_equal(moist, np.flipud(_ramp(5.0, 1.0) / 100.0))

    def test_treesfueldepth_is_surface_depth(self, captured_zip, patch_load_grid):
        self._run(patch_load_grid, _surface_only_source())
        depth = _read_2d(captured_zip["zip_path"], "treesfueldepth.dat")
        np.testing.assert_array_equal(depth, np.flipud(_ramp(0.2, 0.01)))

    def test_treesss_is_two_over_surface_savr(self, captured_zip, patch_load_grid):
        self._run(patch_load_grid, _surface_only_source(surface_savr=True))
        ss = _read_2d(captured_zip["zip_path"], "treesss.dat")
        savr = _surface_only_grids()["surface"]["savr.1hr"].values
        safe = np.where(savr > 0, savr, 1.0)
        expected = np.flipud(np.where(savr > 0, 2.0 / safe, 0.0)).astype(np.float32)
        np.testing.assert_allclose(ss, expected, rtol=1e-6)
        # SAVR 0 at the north-west cell gives 0; Y-flipped to the last row.
        assert ss[-1, 0] == 0.0

    def test_metadata_records_one_layer(self, captured_zip, patch_load_grid):
        self._run(patch_load_grid, _surface_only_source())
        meta = json.loads(_member_bytes(captured_zip["zip_path"], "metadata.json"))
        assert meta["fire_grid"]["nz"] == 1
        assert meta["fire_grid"]["dz"] == _SURF_DZ
        assert meta["source"]["canopy_bulk_density"] is None

    @pytest.mark.parametrize(
        "member,v1_surface",
        [
            ("treesrhof.dat", lambda g: g["fuel_load.1hr"].values / _SURF_DZ),
            ("treesmoist.dat", lambda g: g["fuel_moisture.1hr"].values / 100),
            ("treesfueldepth.dat", lambda g: g["fuel_depth"].values),
        ],
    )
    def test_bytes_match_v1(
        self, captured_zip, patch_load_grid, tmp_path, member, v1_surface
    ):
        self._run(patch_load_grid, _surface_only_source())
        expected = _v1_record_bytes(
            v1_surface(_surface_only_grids()["surface"]), tmp_path
        )
        assert _member_bytes(captured_zip["zip_path"], member) == expected
