"""Integration test for the live fuel moisture handler.

Voxelizes the Blue Mountain inventory once, then runs each method on that
canopy grid through the real entry point, Firestore and GCS.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lib.config import GRIDS_BUCKET, GRIDS_COLLECTION, INVENTORIES_BUCKET
from lib.firestore.documents import get_document
from lib.zarr_utils import load_zarr

pytestmark = pytest.mark.integration

FOLIAGE = "bulk_density.foliage.live"
MOISTURE = "fuel_moisture.live"
BANDS = [FOLIAGE, "spcd", "tree_id"]


def test_lfmc_methods_on_a_voxelized_grid(treevox_runner, lfmc_runner):
    canopy = treevox_runner(
        static_inventory="static-test-blue-mtn-pim-inventory", bands=BANDS
    )
    before = canopy.ds.load().copy(deep=True)
    foliage = before[FOLIAGE].values > 0
    spcd, tree_id = before["spcd"].values, before["tree_id"].values
    assert foliage.any() and not foliage.all()

    # uniform
    result = lfmc_runner(canopy, {"method": "uniform", "value": 90})
    np.testing.assert_array_equal(result.ds[MOISTURE], np.where(foliage, 90, 0))
    assert result.grid["georeference"] == canopy.grid["georeference"]
    assert result.grid["chunks"] == canopy.grid["chunks"]
    assert result.ds.attrs == before.attrs
    for axis in ("z", "y", "x"):
        np.testing.assert_array_equal(result.ds[axis], before[axis])

    # species: one listed species, the others get the default
    species = int(spcd[foliage][0])
    result = lfmc_runner(
        canopy,
        {
            "method": "species",
            "values": [{"fia_species_code": species, "value": 95}],
            "default": 110,
        },
    )
    np.testing.assert_array_equal(
        result.ds[MOISTURE],
        np.where(foliage, np.where(spcd == species, 95, 110), 0),
    )

    # inventory_column: one value for each tree, with a null and a removed tree
    inventory_id = canopy.grid["source"]["source_inventory_id"]
    trees = pd.read_parquet(f"gs://{INVENTORIES_BUCKET}/{inventory_id}")
    null_tree, removed_tree = np.unique(tree_id[foliage])[:2]
    trees["live_fuel_moisture"] = 60.0 + trees["tree_id"] % 50
    trees.loc[trees["tree_id"] == null_tree, "live_fuel_moisture"] = np.nan
    trees = trees[trees["tree_id"] != removed_tree]
    result = lfmc_runner(
        canopy,
        {"method": "inventory_column", "column": "live_fuel_moisture"},
        trees=trees,
    )
    no_value = np.isin(tree_id, [null_tree, removed_tree])
    np.testing.assert_array_equal(
        result.ds[MOISTURE],
        np.where(foliage, np.where(no_value, 100, 60 + tree_id % 50), 0),
    )

    # inventory_column on an inventory that lacks the column
    result = lfmc_runner(
        canopy,
        {"method": "inventory_column", "column": "live_fuel_moisture"},
        source_inventory_id=inventory_id,
        expect_failed=True,
    )
    assert result.grid["error"]["code"] == "INVENTORY_MISSING_MORPHOLOGY"
    assert "live_fuel_moisture" in result.grid["error"]["message"]

    # The canopy grid is only read.
    _, snapshot = get_document(GRIDS_COLLECTION, canopy.grid_id)
    assert snapshot.to_dict() == canopy.grid
    after = load_zarr(f"gs://{GRIDS_BUCKET}/{canopy.grid_id}")
    for key in BANDS:
        np.testing.assert_array_equal(after[key], before[key])
