"""Integration tests for the tree-inventory voxelization flow.

Deliberately thin. Most behavior is covered by fast unit tests; these
tests exist to exercise the pieces unit tests can't fake cheaply:

  - The full GCS parquet → multiprocessing pool → GCS zarr round-trip
    against a real domain large enough to span multiple chunks/batches.
  - The GCS 404 path for a missing source inventory, which is hard to
    simulate meaningfully with mocks.
  - Loading an alignment target grid from Firestore.

Each test takes ~30s, so we keep the list short.
"""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pytest

from lib.config import GRIDS_COLLECTION
from lib.firestore.documents import delete_document, set_document
from lib.testing import SHARED_TEST_DOMAINS_DIR, load_json

pytestmark = pytest.mark.integration


def _domain_lower_left() -> tuple[float, float]:
    """Lower-left corner of the Blue Mountain domain's bounding box."""
    domain = load_json(SHARED_TEST_DOMAINS_DIR / "blue_mtn.json")
    ring = np.array(domain["features"][0]["geometry"]["coordinates"][0])
    left, bottom = ring.min(axis=0)
    return float(left), float(bottom)


def _grid_lower_left(georeference: dict) -> tuple[float, float]:
    _, _, left, _, cell_y, top = georeference["transform"]
    return left, top + georeference["shape"][-2] * cell_y


def test_voxelize_pim_inventory_all_bands(treevox_runner):
    """Full happy-path voxelization of the Blue Mountain PIM inventory.

    Exercises GCS parquet read, the persistent multiprocessing pool across
    multiple chunks/batches, per-band zarr writes, consolidated metadata,
    and the Firestore georeference/chunks persistence. One
    end-to-end test is sufficient — the output shape/semantics of each
    band are covered by unit tests.
    """
    result = treevox_runner(
        static_inventory="static-test-blue-mtn-pim-inventory",
        bands=[
            "volume_fraction",
            "bulk_density.foliage.live",
            "savr.foliage",
            "fuel_moisture.live",
            "spcd",
            "tree_id",
        ],
        moisture_model={"live": {"method": "uniform", "value": 100.0}},
    )

    ds = result.ds
    for key in (
        "volume_fraction",
        "bulk_density.foliage.live",
        "savr.foliage",
        "fuel_moisture.live",
        "spcd",
        "tree_id",
    ):
        assert key in ds.data_vars, f"{key} missing from zarr"

    assert ds["volume_fraction"].dtype == np.float32
    assert ds["bulk_density.foliage.live"].dtype == np.float32
    assert ds["spcd"].dtype == np.uint16
    assert ds["tree_id"].dtype == np.int32

    assert ds["volume_fraction"].values.sum() > 0
    assert ds["bulk_density.foliage.live"].values.sum() > 0

    # Check that all the nonzero live fuel moisture values are 100 (the uniform value we specified).
    live_moisture = ds["fuel_moisture.live"].values
    assert np.all(live_moisture[live_moisture > 0] == 100.0)

    tree_ids = np.unique(ds["tree_id"].values)
    tree_ids = tree_ids[tree_ids != -1]
    assert len(tree_ids) > 10, f"expected many trees, got {len(tree_ids)}"

    spcd_vals = np.unique(ds["spcd"].values)
    spcd_vals = spcd_vals[spcd_vals > 0]
    assert len(spcd_vals) >= 1

    # Firestore persistence — 3D georeference and chunks layout.
    geo = result.grid["georeference"]
    assert len(geo["shape"]) == 3
    assert len(geo["transform"]) == 6
    # Voxels start at the domain's lower-left corner by default.
    assert _grid_lower_left(geo) == pytest.approx(_domain_lower_left(), abs=1e-6)
    chunks = result.grid["chunks"]
    assert chunks is not None
    assert len(chunks["shape"]) == 3
    assert chunks["count"] >= 1
    assert set(chunks["count_by_axis"].keys()) == {"z", "y", "x"}
    assert chunks["count"] == (
        chunks["count_by_axis"]["z"]
        * chunks["count_by_axis"]["y"]
        * chunks["count_by_axis"]["x"]
    )


def test_voxels_align_to_target_grid(treevox_runner):
    """Voxels take a 30 m target grid's corner and extent but stay at 2 m."""
    domain_left, domain_bottom = _domain_lower_left()
    left, bottom = domain_left - 7.0, domain_bottom - 5.0
    rows, cols = 31, 45  # covers the domain
    target_id = f"test-{uuid4().hex}"
    set_document(
        GRIDS_COLLECTION,
        target_id,
        {
            "id": target_id,
            "status": "completed",
            "georeference": {
                "crs": "EPSG:32611",
                "transform": [30.0, 0.0, left, 0.0, -30.0, bottom + rows * 30.0],
                "shape": [rows, cols],
            },
        },
    )
    try:
        result = treevox_runner(
            static_inventory="static-test-blue-mtn-pim-inventory",
            alignment={"target": "grid", "grid_id": target_id},
        )
    finally:
        delete_document(GRIDS_COLLECTION, target_id)

    geo = result.grid["georeference"]
    assert _grid_lower_left(geo) == pytest.approx((left, bottom), abs=1e-6)
    assert geo["transform"][0] == 2.0
    assert geo["shape"][1:] == [rows * 15, cols * 15]

    volume_fraction = result.ds["volume_fraction"]
    assert list(volume_fraction.shape) == geo["shape"]
    assert volume_fraction.values.sum() > 0


def test_inventory_not_found_fails_gracefully(treevox_runner):
    """Bad source_inventory_id → grid status 'failed' with INVENTORY_NOT_FOUND.

    Exercises the GCS 404 code path end-to-end. Hard to fake realistically
    at the unit level since gcsfs + lib.gcs both paper over the underlying
    googleapiclient NotFound; easier to just let the real stack raise.
    """
    result = treevox_runner(
        inventory_id_override="definitely-not-a-real-inventory-id",
        expect_failed=True,
    )
    assert result.grid["status"] == "failed"
    error = result.grid.get("error", {})
    assert error.get("code") == "INVENTORY_NOT_FOUND"
