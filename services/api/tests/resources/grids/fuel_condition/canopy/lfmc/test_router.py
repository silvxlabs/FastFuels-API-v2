"""
Integration tests for api/resources/grids/fuel_condition/canopy/lfmc/router.py.

Tests the POST /domains/{domain_id}/grids/fuel-condition/canopy/lfmc endpoint.
These tests make real HTTP requests to the API and interact with Firestore.
"""

import uuid

import pytest
from api.resources.grids.fuel_condition.canopy.lfmc.examples import (
    ALL_CANOPY_LFMC_EXAMPLE_VALUES,
)

from lib.config import GRIDS_COLLECTION, INVENTORIES_COLLECTION
from tests.fixtures import make_grid_data, make_inventory_data

FOLIAGE = "bulk_density.foliage.live"
MOISTURE = "fuel_moisture.live"
ALL_BANDS = (FOLIAGE, "spcd", "tree_id")

UNIFORM = {"method": "uniform", "value": 90}
SPECIES = {
    "method": "species",
    "values": [
        {"fia_species_code": 122, "value": 95},
        {"fia_species_code": 202, "value": 110},
    ],
}
INVENTORY_COLUMN = {"method": "inventory_column", "column": "live_fuel_moisture"}

UPLOAD_SOURCE = {"name": "upload", "format": "netcdf"}


@pytest.fixture
def seed(firestore_client):
    """Store a document in Firestore; delete it on teardown."""
    refs = []

    def _seed(collection, data):
        ref = firestore_client.collection(collection).document(data["id"])
        ref.set(data)
        refs.append(ref)
        return data

    yield _seed
    for ref in refs:
        ref.delete()


@pytest.fixture
def inventory_factory(seed, domain_for_testing):
    """Create inventories, by default completed and with `live_fuel_moisture`."""

    def _make(status="completed", with_moisture=True):
        data = make_inventory_data(domain_id=domain_for_testing["id"], status=status)
        if with_moisture:
            data["columns"].append(
                {
                    "key": "live_fuel_moisture",
                    "type": "continuous",
                    "unit": "%",
                    # Trees may have no value.
                    "summary": {
                        "type": "continuous",
                        "count": 10,
                        "null_count": 4,
                        "min": 80.0,
                        "max": 120.0,
                        "mean": 100.0,
                        "std": 5.0,
                    },
                }
            )
        data["checksum"] = uuid.uuid4().hex
        return seed(INVENTORIES_COLLECTION, data)

    return _make


@pytest.fixture
def canopy_factory(seed, domain_for_testing):
    """Create 3D canopy grids, by default from a completed voxelization."""

    def _make(
        inventory_id="test-inventory",
        *,
        domain_id=None,
        status="completed",
        bands=ALL_BANDS,
        shape=(6, 40, 40),
        source=None,
    ):
        data = make_grid_data(
            domain_id=domain_id or domain_for_testing["id"],
            status=status,
            source=source
            or {
                "operation": "voxelize",
                "input": "inventory",
                "entity": "tree",
                "source_inventory_id": inventory_id,
                "source_inventory_checksum": "checksum-at-voxelization",
            },
            bands=[
                {"key": key, "type": "continuous", "index": i}
                for i, key in enumerate(bands)
            ],
            georeference={
                "crs": "EPSG:32611",
                "transform": [2.0, 0.0, 500000.0, 0.0, -2.0, 5201000.0],
                "shape": list(shape),
                "z_resolution": 1.0,
                "z_origin": 0.0,
            },
        )
        data["checksum"] = uuid.uuid4().hex
        return seed(GRIDS_COLLECTION, data)

    return _make


@pytest.fixture
def canopy(canopy_factory, inventory_factory):
    """A canopy grid with every band, from an inventory with moisture values."""
    return canopy_factory(inventory_factory()["id"])


@pytest.fixture
def post(client, firestore_client, domain_for_testing):
    """POST a request; delete the grid that it makes on teardown."""
    created = []

    def _post(canopy_id, lfmc, domain_id=None, **fields):
        response = client.post(
            f"/domains/{domain_id or domain_for_testing['id']}"
            "/grids/fuel-condition/canopy/lfmc",
            json={"source_canopy_grid_id": canopy_id, "lfmc": lfmc, **fields},
        )
        if response.status_code == 201:
            created.append(response.json()["id"])
        return response

    yield _post
    for grid_id in created:
        firestore_client.collection(GRIDS_COLLECTION).document(grid_id).delete()


@pytest.fixture
def stored(firestore_client):
    """Read a document as Treevox does."""

    def _stored(collection, document_id):
        return (
            firestore_client.collection(collection)
            .document(document_id)
            .get()
            .to_dict()
        )

    return _stored


def _assert_rejected(response, *fragments):
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    for fragment in fragments:
        assert fragment in detail


class TestCreate:
    def test_pending_grid_with_one_band(self, post, domain_for_testing, canopy):
        response = post(
            canopy["id"], UNIFORM, name="Late August", description="Dry", tags=["lfmc"]
        )
        assert response.status_code == 201, response.text

        data = response.json()
        assert data["domain_id"] == domain_for_testing["id"]
        assert data["status"] == "pending"
        assert data["name"] == "Late August"
        assert data["description"] == "Dry"
        assert data["tags"] == ["lfmc"]
        assert data["modifications"] == []
        assert data["georeference"] is None
        assert data["chunks"] is None
        assert "owner_id" not in data
        (band,) = data["bands"]
        assert band["key"] == MOISTURE
        assert band["type"] == "continuous"
        assert band["unit"] == "%"
        assert band["index"] == 0

    @pytest.mark.parametrize(
        "lfmc, stored_lfmc",
        [
            (UNIFORM, UNIFORM),
            (SPECIES, {**SPECIES, "default": 100}),
            ({**SPECIES, "default": 80}, {**SPECIES, "default": 80}),
        ],
        ids=["uniform", "species", "species_with_default"],
    )
    def test_stored_source(self, post, stored, canopy, lfmc, stored_lfmc):
        response = post(canopy["id"], lfmc, date="2026-08-28")
        assert response.status_code == 201, response.text

        source = stored(GRIDS_COLLECTION, response.json()["id"])["source"]
        assert source == {
            "operation": "lfmc",
            "input": "grid",
            "entity": "canopy",
            "source_canopy_grid_id": canopy["id"],
            "source_canopy_grid_checksum": canopy["checksum"],
            "date": "2026-08-28",
            "lfmc": stored_lfmc,
        }
        assert response.json()["source"] == source

    def test_stored_source_of_inventory_column(
        self, post, stored, canopy_factory, inventory_factory
    ):
        """The inventory changed after the voxelization, which is allowed. The
        source records its checksum of now."""
        inventory = inventory_factory()
        canopy = canopy_factory(inventory["id"])
        assert canopy["source"]["source_inventory_checksum"] != inventory["checksum"]

        response = post(canopy["id"], INVENTORY_COLUMN)
        assert response.status_code == 201, response.text
        assert stored(GRIDS_COLLECTION, response.json()["id"])["source"] == {
            "operation": "lfmc",
            "input": "grid",
            "entity": "canopy",
            "source_canopy_grid_id": canopy["id"],
            "source_canopy_grid_checksum": canopy["checksum"],
            "source_inventory_id": inventory["id"],
            "source_inventory_checksum": inventory["checksum"],
            "lfmc": INVENTORY_COLUMN,
        }

    @pytest.mark.parametrize("fields", [{}, {"date": None}], ids=["omitted", "null"])
    def test_without_date(self, post, canopy, fields):
        response = post(canopy["id"], UNIFORM, **fields)
        assert response.status_code == 201, response.text
        assert "date" not in response.json()["source"]

    def test_canopy_grid_does_not_change(self, post, stored, canopy):
        before = stored(GRIDS_COLLECTION, canopy["id"])
        assert post(canopy["id"], INVENTORY_COLUMN).status_code == 201
        assert stored(GRIDS_COLLECTION, canopy["id"]) == before

    @pytest.mark.parametrize(
        "lfmc, bands",
        [(UNIFORM, (FOLIAGE,)), (SPECIES, (FOLIAGE, "spcd"))],
        ids=["uniform", "species"],
    )
    def test_uploaded_canopy_grid(self, post, canopy_factory, lfmc, bands):
        upload = canopy_factory(source=UPLOAD_SOURCE, bands=bands)
        response = post(upload["id"], lfmc)
        assert response.status_code == 201, response.text

    @pytest.mark.parametrize(
        "example_name, example_value", ALL_CANOPY_LFMC_EXAMPLE_VALUES
    )
    def test_documented_example(self, post, canopy, example_name, example_value):
        fields = {
            k: v for k, v in example_value.items() if k != "source_canopy_grid_id"
        }
        response = post(canopy["id"], **fields)
        assert response.status_code == 201, f"{example_name}: {response.text}"


class TestCanopyGrid:
    @pytest.mark.parametrize(
        "lfmc, missing",
        [
            (UNIFORM, FOLIAGE),
            (SPECIES, FOLIAGE),
            (SPECIES, "spcd"),
            (INVENTORY_COLUMN, FOLIAGE),
            (INVENTORY_COLUMN, "tree_id"),
        ],
    )
    def test_missing_band_is_named(self, post, canopy_factory, lfmc, missing):
        canopy = canopy_factory(bands=[b for b in ALL_BANDS if b != missing])
        _assert_rejected(
            post(canopy["id"], lfmc), f"missing required bands: ['{missing}']"
        )

    def test_live_fuel_moisture_grid_rejected(self, post, canopy_factory):
        lfmc_grid = canopy_factory(
            bands=[MOISTURE],
            source={
                "operation": "lfmc",
                "input": "grid",
                "entity": "canopy",
                "source_canopy_grid_id": "test-canopy",
                "lfmc": UNIFORM,
            },
        )
        _assert_rejected(post(lfmc_grid["id"], UNIFORM), FOLIAGE)

    def test_2d_grid_rejected(self, post, canopy_factory):
        grid = canopy_factory(shape=(40, 40))
        _assert_rejected(post(grid["id"], UNIFORM), "expected 3D")

    def test_unfinished_grid_rejected(self, post, canopy_factory):
        grid = canopy_factory(status="running")
        _assert_rejected(post(grid["id"], UNIFORM), "expected 'completed'")

    def test_unknown_grid_returns_404(self, post):
        assert post("test-no-such-grid", UNIFORM).status_code == 404

    def test_grid_in_another_domain_returns_404(
        self, post, canopy_factory, second_domain
    ):
        grid = canopy_factory(domain_id=second_domain["id"])
        assert post(grid["id"], UNIFORM).status_code == 404

    def test_domain_of_another_owner_returns_404(
        self, post, canopy, domain_with_different_owner
    ):
        response = post(
            canopy["id"], UNIFORM, domain_id=domain_with_different_owner["id"]
        )
        assert response.status_code == 404


class TestInventory:
    """`inventory_column` reads the inventory that the canopy was made from."""

    def test_missing_column_is_named(self, post, canopy_factory, inventory_factory):
        inventory = inventory_factory(with_moisture=False)
        canopy = canopy_factory(inventory["id"])
        _assert_rejected(
            post(canopy["id"], INVENTORY_COLUMN),
            inventory["id"],
            "`live_fuel_moisture`",
        )

    def test_uploaded_grid_has_no_inventory(self, post, canopy_factory):
        upload = canopy_factory(source=UPLOAD_SOURCE)
        _assert_rejected(post(upload["id"], INVENTORY_COLUMN), "no tree inventory")

    def test_deleted_inventory(self, post, canopy_factory):
        """The request names the canopy grid, not the inventory, so not a 404."""
        canopy = canopy_factory("test-deleted-inventory")
        _assert_rejected(
            post(canopy["id"], INVENTORY_COLUMN),
            "test-deleted-inventory",
            "no longer exists",
        )

    def test_unfinished_inventory(self, post, canopy_factory, inventory_factory):
        canopy = canopy_factory(inventory_factory(status="pending")["id"])
        _assert_rejected(post(canopy["id"], INVENTORY_COLUMN), "expected 'completed'")

    @pytest.mark.parametrize("lfmc", [UNIFORM, SPECIES], ids=["uniform", "species"])
    def test_other_methods_need_no_inventory(self, post, canopy_factory, lfmc):
        canopy = canopy_factory("test-deleted-inventory")
        assert post(canopy["id"], lfmc).status_code == 201


class TestRequestBody:
    @pytest.mark.parametrize(
        "lfmc",
        [
            {"method": "uniform", "value": 0},
            {"method": "uniform", "value": 1e39},
            {**SPECIES, "default": None},
            {**SPECIES, "values": SPECIES["values"] * 2},
            {"method": "inventory_column", "column": "dbh"},
        ],
        ids=["zero", "over_float32", "null_default", "repeated_species", "column"],
    )
    def test_invalid_lfmc_returns_422(self, post, canopy, lfmc):
        assert post(canopy["id"], lfmc).status_code == 422
