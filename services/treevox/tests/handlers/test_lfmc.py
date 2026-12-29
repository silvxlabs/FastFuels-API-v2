"""Unit tests for treevox.handlers.lfmc.

The canopy grid is a real zarr store in a temporary directory. Only the
Firestore document and the inventory read are faked.
"""

from __future__ import annotations

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr
from treevox import storage
from treevox.errors import ProcessingError
from treevox.handlers import lfmc

from lib.firestore import DocumentNotFoundError
from lib.zarr_utils import load_zarr, save_zarr

FOLIAGE = "bulk_density.foliage.live"
MOISTURE = "fuel_moisture.live"
CRS = "EPSG:32611"
SHAPE = (2, 4, 6)
CHUNKS = (2, 3, 3)
GEOREFERENCE = {
    "crs": CRS,
    "transform": [2.0, 0.0, 720000.0, 0.0, -2.0, 5190000.0],
    "shape": list(SHAPE),
    "z_resolution": 1.0,
    "z_origin": 100.0,
}
COORDS = {
    "z": 100.5 + np.arange(2),
    "y": 5189999.0 - 2.0 * np.arange(4),
    "x": 720001.0 + 2.0 * np.arange(6),
}

# (z, y, x) of each voxel of the canopy. The chunk at y >= 3, x >= 3 is empty.
PINE = (0, 0, 0)
FIR = (1, 1, 4)
SHARED = (0, 2, 2)  # both crowns; labeled with the fir
UNLABELED = (1, 2, 3)  # foliage with label 0
DEAD = (0, 1, 1)  # labeled, no live foliage
NAN = (0, 3, 1)  # labeled, foliage is NaN
EMPTY = (1, 3, 5)

PINE_TREE, FIR_TREE, DEAD_TREE = 7, 3, 9


def _canopy_bands() -> dict[str, np.ndarray]:
    foliage = np.zeros(SHAPE, "float32")
    spcd = np.zeros(SHAPE, "uint16")
    tree_id = np.zeros(SHAPE, "int32")
    for voxel, mass, species, tree in (
        (PINE, 0.2, 122, PINE_TREE),
        (FIR, 0.4, 202, FIR_TREE),
        (SHARED, 0.6, 202, FIR_TREE),
        (UNLABELED, 0.1, 0, 0),
        (DEAD, 0.0, 122, DEAD_TREE),
        (NAN, np.nan, 122, PINE_TREE),
    ):
        foliage[voxel], spcd[voxel], tree_id[voxel] = mass, species, tree
    return {FOLIAGE: foliage, "spcd": spcd, "tree_id": tree_id}


@pytest.fixture
def canopy(tmp_path, monkeypatch):
    """A voxelized canopy grid; returns its Firestore document."""
    monkeypatch.setattr(storage, "gcs_path", lambda grid_id: str(tmp_path / grid_id))
    document = {
        "id": "canopy",
        "georeference": dict(GEOREFERENCE),
        "chunks": {"shape": list(CHUNKS)},
    }
    monkeypatch.setattr(lfmc, "load_grid", lambda grid_id: document)
    path = storage.gcs_path("canopy")
    bands = _canopy_bands()
    storage.init_store(
        path,
        x_coords=COORDS["x"],
        y_coords=COORDS["y"],
        z_coords=COORDS["z"],
        hr=2.0,
        vr=1.0,
        crs=CRS,
        z_origin=100.0,
        requested_keys=list(bands),
        chunk_shape=CHUNKS,
    )
    group = zarr.open_group(path, mode="r+")
    for key, values in bands.items():
        group[key][:] = values
    return document


@pytest.fixture
def inventory(monkeypatch):
    """Fake `read_inventory`: the pine has a value, the fir's is null."""
    calls = []

    def read_inventory(*args, **kwargs):
        calls.append((args, kwargs))
        return pd.DataFrame(
            {
                "live_fuel_moisture": [np.nan, 80.0],
                "tree_id": np.array([FIR_TREE, PINE_TREE], "int32"),
            }
        )

    monkeypatch.setattr(lfmc, "read_inventory", read_inventory)
    return calls


def _run(method: dict, **source) -> tuple[lfmc.LfmcResult, xr.Dataset]:
    grid = {
        "id": "lfmc",
        "domain_id": "domain",
        "source": {
            "operation": "lfmc",
            "input": "grid",
            "entity": "canopy",
            "source_canopy_grid_id": "canopy",
            "lfmc": method,
            **source,
        },
    }
    result = lfmc.compute_lfmc(grid, None, lambda *a, **k: None)
    return result, load_zarr(result.gcs_path)


def _expected(values: dict[tuple, float]) -> np.ndarray:
    out = np.zeros(SHAPE, "float32")
    for voxel, value in values.items():
        out[voxel] = value
    return out


class TestMethods:
    def test_uniform(self, canopy):
        _, out = _run({"method": "uniform", "value": 90})
        np.testing.assert_array_equal(
            out[MOISTURE],
            _expected({PINE: 90, FIR: 90, SHARED: 90, UNLABELED: 90}),
        )

    def test_species(self, canopy):
        _, out = _run(
            {
                "method": "species",
                "values": [
                    {"fia_species_code": 202, "value": 110.5},
                    {"fia_species_code": 122, "value": 95},
                ],
                "default": 70,
            }
        )
        # The unlabeled voxel holds foliage, so it gets the default, not 0.
        np.testing.assert_array_equal(
            out[MOISTURE],
            _expected({PINE: 95, FIR: 110.5, SHARED: 110.5, UNLABELED: 70}),
        )

    def test_species_without_default_uses_100(self, canopy):
        _, out = _run(
            {"method": "species", "values": [{"fia_species_code": 122, "value": 95}]}
        )
        np.testing.assert_array_equal(
            out[MOISTURE], _expected({PINE: 95, FIR: 100, SHARED: 100, UNLABELED: 100})
        )

    def test_inventory_column_null_value_uses_100(self, canopy, inventory):
        _, out = _run(
            {"method": "inventory_column", "column": "live_fuel_moisture"},
            source_inventory_id="inventory",
        )
        np.testing.assert_array_equal(
            out[MOISTURE], _expected({PINE: 80, FIR: 100, SHARED: 100, UNLABELED: 100})
        )
        assert inventory == [
            (
                ("inventory",),
                {
                    "required_columns": ["live_fuel_moisture"],
                    "include_tree_id": True,
                    "domain_id": "domain",
                },
            )
        ]

    def test_inventory_column_removed_tree_uses_100(self, canopy, monkeypatch):
        monkeypatch.setattr(
            lfmc,
            "read_inventory",
            lambda *a, **k: pd.DataFrame(
                {"live_fuel_moisture": [60.0], "tree_id": np.array([FIR_TREE], "int32")}
            ),
        )
        _, out = _run(
            {"method": "inventory_column", "column": "live_fuel_moisture"},
            source_inventory_id="inventory",
        )
        np.testing.assert_array_equal(
            out[MOISTURE], _expected({PINE: 100, FIR: 60, SHARED: 60, UNLABELED: 100})
        )

    def test_unknown_method(self, canopy):
        with pytest.raises(ProcessingError) as exc:
            _run({"method": "grid"})
        assert exc.value.code == "UNKNOWN_LFMC_METHOD"


class TestStore:
    UNIFORM = {"method": "uniform", "value": 90}

    def test_lattice_matches_the_canopy_grid(self, canopy):
        result, out = _run(self.UNIFORM)
        source = load_zarr(storage.gcs_path("canopy"))

        assert result.georeference == GEOREFERENCE
        assert out.attrs == source.attrs
        assert out.rio.crs == source.rio.crs
        assert out.rio.transform() == source.rio.transform()
        for axis in ("z", "y", "x"):
            np.testing.assert_array_equal(out[axis], source[axis])
        assert out.spatial_ref.attrs == source.spatial_ref.attrs

    def test_band_is_stored_like_a_voxelized_band(self, canopy):
        result, out = _run(self.UNIFORM)
        assert list(out.data_vars) == [MOISTURE]
        band = zarr.open_group(result.gcs_path, mode="r")[MOISTURE]
        foliage = zarr.open_group(storage.gcs_path("canopy"), mode="r")[FOLIAGE]
        assert band.dtype == foliage.dtype == np.float32
        assert band.fill_value == foliage.fill_value == 0.0
        assert band.chunks == foliage.chunks == CHUNKS
        assert dict(band.attrs) == dict(foliage.attrs)
        assert result.chunk_shape == list(CHUNKS)

    def test_canopy_grid_does_not_change(self, canopy):
        _run(self.UNIFORM)
        source = load_zarr(storage.gcs_path("canopy"))
        for key, values in _canopy_bands().items():
            np.testing.assert_array_equal(source[key], values)

    def test_grid_stays_lazy_until_the_write(self, canopy, monkeypatch):
        saved = {}

        def fake_save(path, ds, chunk_shape):
            saved["data"] = ds[MOISTURE].data

        monkeypatch.setattr(lfmc, "save_zarr", fake_save)
        grid = {
            "id": "lfmc",
            "domain_id": "domain",
            "source": {
                "source_canopy_grid_id": "canopy",
                "lfmc": {"method": "species", "values": [], "default": 100},
            },
        }
        lfmc.compute_lfmc(grid, None, lambda *a, **k: None)
        assert isinstance(saved["data"], da.Array)
        assert saved["data"].chunks == ((2,), (3, 1), (3, 3))


def test_uploaded_grid(canopy, tmp_path):
    """An uploaded grid has no lattice attributes, and its nodata voxels hold a
    large positive fill value in the raw store."""
    foliage = _canopy_bands()[FOLIAGE]
    uploaded = xr.Dataset({FOLIAGE: (("z", "y", "x"), foliage)}, coords=COORDS)
    uploaded = uploaded.rio.write_crs(CRS)
    uploaded[FOLIAGE].attrs["units"] = "kg/m**3"
    uploaded[FOLIAGE].encoding["_FillValue"] = np.float32(9.96921e36)
    save_zarr(storage.gcs_path("canopy"), uploaded, CHUNKS)
    raw = load_zarr(storage.gcs_path("canopy"))
    assert raw.attrs == {}
    assert raw[FOLIAGE].values[NAN] > 1e36

    result, out = _run({"method": "uniform", "value": 90})

    np.testing.assert_array_equal(
        out[MOISTURE], _expected({PINE: 90, FIR: 90, SHARED: 90, UNLABELED: 90})
    )
    assert result.georeference == GEOREFERENCE
    assert out.attrs["transform"] == GEOREFERENCE["transform"]
    assert out.attrs["z_origin"] == 100.0
    assert out.attrs["z_resolution"] == 1.0
    assert "units" not in out[MOISTURE].attrs


class TestFailures:
    @pytest.mark.parametrize(
        "method, band",
        [
            ({"method": "uniform", "value": 90}, FOLIAGE),
            ({"method": "species", "values": [], "default": 100}, "spcd"),
            (
                {"method": "inventory_column", "column": "live_fuel_moisture"},
                "tree_id",
            ),
        ],
    )
    def test_missing_band(self, canopy, inventory, method, band):
        path = storage.gcs_path("canopy")
        ds = load_zarr(path).load().drop_vars(band)
        save_zarr(path, ds, CHUNKS)
        with pytest.raises(ProcessingError) as exc:
            _run(method, source_inventory_id="inventory")
        assert exc.value.code == "SOURCE_GRID_MISSING_BANDS"
        assert band in exc.value.message

    @pytest.mark.parametrize("georeference", [None, {"crs": CRS, "shape": [4, 6]}])
    def test_missing_georeference(self, canopy, georeference):
        canopy["georeference"] = georeference
        with pytest.raises(ProcessingError) as exc:
            _run({"method": "uniform", "value": 90})
        assert exc.value.code == "MISSING_GEOREFERENCE"
        assert "z_origin" in exc.value.message

    def test_deleted_canopy_grid(self, canopy, monkeypatch):
        def load_grid(grid_id):
            raise DocumentNotFoundError(grid_id)

        monkeypatch.setattr(lfmc, "load_grid", load_grid)
        with pytest.raises(ProcessingError) as exc:
            _run({"method": "uniform", "value": 90})
        assert exc.value.code == "SOURCE_NOT_FOUND"
