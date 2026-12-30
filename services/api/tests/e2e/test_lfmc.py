"""
End-to-end tests for live fuel moisture on a canopy grid.

They voxelize the Blue Mountain inventory once, then set live fuel moisture on
that canopy grid with each method and export one result to QUIC-Fire. They need
the resources that ``test_create_fixtures.py`` creates in the same session, and
publish nothing.
"""

import io
import zipfile

import httpx
import numpy as np
import pytest
import zarr

from lib.config import GRIDS_BUCKET
from tests.e2e.conftest import (
    E2E_CREATE_TIMEOUT_SECONDS,
    _delete_with_retry,
    _poll_for_completion,
    _resolve_dependencies,
)

FOLIAGE = "bulk_density.foliage.live"
MOISTURE = "fuel_moisture.live"

INVENTORY = "static-test-blue-mtn-pim-inventory"
SURFACE_FUEL = "static-test-blue-mtn-lookup-fbfm40"
SURFACE_MOISTURE = "static-test-blue-mtn-uniform-moisture"


def _read_band(grid_id: str, band: str) -> np.ndarray:
    return zarr.open_group(f"gs://{GRIDS_BUCKET}/{grid_id}", mode="r")[band][:]


@pytest.fixture(scope="module")
def source_ids(run_resources):
    """IDs of the resources from ``test_create_fixtures.py``, by static name."""
    return _resolve_dependencies(
        {"inventories": [INVENTORY], "grids": [SURFACE_FUEL, SURFACE_MOISTURE]},
        run_resources,
    )


@pytest.fixture(scope="module")
def create(client, blue_mountain_domain):
    """Create a grid in the Blue Mountain domain and wait until it completes."""
    domain_id = blue_mountain_domain["id"]

    def _create(endpoint: str, body: dict) -> dict:
        response = client.post(
            f"/domains/{domain_id}{endpoint}",
            json=body,
            timeout=E2E_CREATE_TIMEOUT_SECONDS,
        )
        assert response.status_code == 201, response.text
        return _poll_for_completion(
            client, f"/domains/{domain_id}/grids/{response.json()['id']}"
        )

    return _create


@pytest.fixture(scope="module")
def canopy_grid(create, source_ids):
    """A canopy grid with foliage and both label bands."""
    return create(
        "/grids/voxelize/inventory/tree",
        {
            "source_inventory_id": source_ids[INVENTORY],
            "resolution": {"horizontal": 2, "vertical": 1},
            "bands": [FOLIAGE, "spcd", "tree_id"],
            "seed": 42,
        },
    )


@pytest.fixture(scope="module")
def canopy(canopy_grid):
    """The canopy grid's bands, read before any moisture grid is made from it."""
    bands = {
        band: _read_band(canopy_grid["id"], band)
        for band in (FOLIAGE, "spcd", "tree_id")
    }
    assert (bands[FOLIAGE] > 0).any()
    return bands


@pytest.fixture(scope="module")
def species(canopy):
    """The most common species in the foliage. Other species are present too."""
    codes, counts = np.unique(canopy["spcd"][canopy[FOLIAGE] > 0], return_counts=True)
    assert len(codes) > 1
    return int(codes[counts.argmax()])


@pytest.fixture(scope="module")
def create_lfmc(create, canopy_grid, canopy):
    """Set live fuel moisture on the canopy grid."""

    def _create_lfmc(lfmc: dict) -> dict:
        grid = create(
            "/grids/fuel-condition/canopy/lfmc",
            {"source_canopy_grid_id": canopy_grid["id"], "lfmc": lfmc},
        )
        assert [b["key"] for b in grid["bands"]] == [MOISTURE]
        assert grid["georeference"] == canopy_grid["georeference"]
        return grid

    return _create_lfmc


@pytest.fixture(scope="module")
def uniform_grid(create_lfmc):
    return create_lfmc({"method": "uniform", "value": 90})


def test_uniform(uniform_grid, canopy):
    np.testing.assert_array_equal(
        _read_band(uniform_grid["id"], MOISTURE),
        np.where(canopy[FOLIAGE] > 0, 90, 0),
    )


def test_species(create_lfmc, canopy, species):
    grid = create_lfmc(
        {
            "method": "species",
            "values": [{"fia_species_code": species, "value": 95}],
            "default": 110,
        }
    )
    expected = np.where(canopy["spcd"] == species, 95, 110)
    np.testing.assert_array_equal(
        _read_band(grid["id"], MOISTURE),
        np.where(canopy[FOLIAGE] > 0, expected, 0),
    )


def test_inventory_edited_after_voxelization(
    client, blue_mountain_domain, source_ids, canopy, species, create_lfmc
):
    """New moisture values reach the voxels without voxelizing again."""
    domain_id = blue_mountain_domain["id"]
    inventory_id = source_ids[INVENTORY]
    response = client.post(
        f"/domains/{domain_id}/inventories/{inventory_id}/modifications",
        json={
            "modifications": [
                {
                    "conditions": [
                        {
                            "attribute": "fia_species_code",
                            "operator": "eq",
                            "value": species,
                        }
                    ],
                    "actions": [
                        {
                            "attribute": "live_fuel_moisture",
                            "modifier": "replace",
                            "value": 80,
                        }
                    ],
                }
            ]
        },
        timeout=E2E_CREATE_TIMEOUT_SECONDS,
    )
    assert response.status_code == 200, response.text
    _poll_for_completion(client, f"/domains/{domain_id}/inventories/{inventory_id}")

    grid = create_lfmc({"method": "inventory_column", "column": "live_fuel_moisture"})
    # Trees of the other species have no value, so they get 100.
    expected = np.where(canopy["spcd"] == species, 80, 100)
    np.testing.assert_array_equal(
        _read_band(grid["id"], MOISTURE),
        np.where(canopy[FOLIAGE] > 0, expected, 0),
    )


def test_quicfire_export(
    client,
    blue_mountain_domain,
    canopy_grid,
    canopy,
    uniform_grid,
    source_ids,
):
    """Bulk density from the canopy grid, moisture from the grid made from it."""
    surface_id = source_ids[SURFACE_FUEL]
    response = client.post(
        f"/domains/{blue_mountain_domain['id']}/grids/exports/quicfire",
        json={
            "canopy_bulk_density": {"grid_id": canopy_grid["id"], "band": FOLIAGE},
            "canopy_moisture": {"grid_id": uniform_grid["id"], "band": MOISTURE},
            "surface_fuel_load": {
                "grid_id": surface_id,
                "band": "fuel_load.fine_dead",
            },
            "surface_fuel_depth": {"grid_id": surface_id, "band": "fuel_depth"},
            "surface_moisture": {
                "grid_id": source_ids[SURFACE_MOISTURE],
                "band": "fuel_moisture.1hr",
            },
        },
        timeout=E2E_CREATE_TIMEOUT_SECONDS,
    )
    assert response.status_code == 201, response.text
    export_id = response.json()["id"]
    try:
        export = _poll_for_completion(client, f"/exports/{export_id}")
        archive = httpx.get(export["signed_url"], timeout=E2E_CREATE_TIMEOUT_SECONDS)
        archive.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
            record = zf.read("treesmoist.dat")
    finally:
        # A domain delete does not delete its exports.
        _delete_with_retry(client, f"/exports/{export_id}")

    # One Fortran record: the data between two 4-byte length markers.
    moisture = np.frombuffer(record[4:-4], dtype=np.float32).reshape(
        export["source"]["georeference"]["shape"]
    )
    # Row 0 is the south edge in QUIC-Fire and the north edge in a grid. The
    # bottom layer also holds the surface fuel, so it is not compared.
    foliage = np.flip(canopy[FOLIAGE], axis=1)[1:] > 0
    np.testing.assert_allclose(moisture[1:], np.where(foliage, 0.9, 0), rtol=1e-6)


def test_canopy_grid_did_not_change(client, blue_mountain_domain, canopy_grid, canopy):
    """Runs last: every test above used the same canopy grid."""
    response = client.get(
        f"/domains/{blue_mountain_domain['id']}/grids/{canopy_grid['id']}"
    )
    assert response.status_code == 200, response.text
    assert response.json() == canopy_grid
    for band, before in canopy.items():
        np.testing.assert_array_equal(_read_band(canopy_grid["id"], band), before)
