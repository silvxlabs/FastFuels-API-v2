"""
Integration tests for api/resources/grids/voxelize/inventory/tree/router.py.

Tests the POST /domains/{domain_id}/grids/voxelize/inventory/tree endpoint.
These tests make real HTTP requests to the API and interact with Firestore
and Cloud Tasks.
"""

import pytest
from api.resources.grids.voxelize.inventory.tree.examples import (
    ALL_TREE_INVENTORY_EXAMPLE_VALUES,
)

from lib.config import (
    DOMAINS_COLLECTION,
    FEATURES_COLLECTION,
    GRIDS_COLLECTION,
    INVENTORIES_COLLECTION,
)
from tests.fixtures import (
    make_domain_data,
    make_feature_data,
    make_grid_data,
    make_inventory_data,
)

# --- Fixtures ---


def _chm_grid_data(domain_id: str, status: str = "completed") -> dict:
    grid = make_grid_data(
        domain_id=domain_id,
        status=status,
        source={"product": "chm"},
        bands=[{"key": "chm", "type": "continuous", "unit": "m", "index": 0}],
    )
    grid["checksum"] = "chm-checksum-" + grid["id"]
    return grid


def _crown_feature_data(
    domain_id: str, chm_grid_id: str, status: str = "completed", type: str = "crown"
) -> dict:
    feature = make_feature_data(
        domain_id=domain_id, type=type, product="chm", status=status
    )
    feature["source"] = {
        "product": "chm",
        "source_inventory_id": "inv",
        "source_chm_grid_id": chm_grid_id,
        "crown_segmentation": {},
    }
    return feature


@pytest.fixture(scope="session")
def chm_grid_for_crowns(firestore_client, domain_for_testing):
    """A completed CHM grid in domain_for_testing."""
    grid = _chm_grid_data(domain_for_testing["id"])
    doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(grid["id"])
    doc_ref.set(grid)
    yield grid
    doc_ref.delete()


@pytest.fixture(scope="session")
def crown_feature_for_voxelization(
    firestore_client, domain_for_testing, chm_grid_for_crowns
):
    """A completed crown Feature built from `chm_grid_for_crowns`."""
    feature = _crown_feature_data(domain_for_testing["id"], chm_grid_for_crowns["id"])
    doc_ref = firestore_client.collection(FEATURES_COLLECTION).document(feature["id"])
    doc_ref.set(feature)
    yield feature
    doc_ref.delete()


@pytest.fixture(scope="session")
def tree_inventory_for_voxelization(firestore_client, domain_for_testing):
    """A completed tree inventory in domain_for_testing."""
    inventory_data = make_inventory_data(
        domain_id=domain_for_testing["id"],
        name="Tree inventory for voxelization tests",
        status="completed",
        inventory_type="tree",
    )
    # Columns the documented examples and tests read.
    inventory_data["columns"] += [
        {"key": "tree_id", "type": "categorical", "unit": None},
        {"key": "crown_radius", "type": "continuous", "unit": "m"},
        *(
            {"key": key, "type": "continuous", "unit": "kg"}
            for key in ("foliage_biomass", "my_fuel_load_col")
        ),
    ]
    doc_ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
        inventory_data["id"]
    )
    doc_ref.set(inventory_data)
    yield inventory_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def second_domain_for_tree_voxelization(firestore_client):
    """A second domain owned by test-owner, for cross-domain tests."""
    domain_data = make_domain_data(name="Second Domain for Tree Voxelization")
    doc_ref = firestore_client.collection(DOMAINS_COLLECTION).document(
        domain_data["id"]
    )
    doc_ref.set(domain_data)
    yield domain_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def tree_inventory_in_different_domain(
    firestore_client, second_domain_for_tree_voxelization
):
    """A completed tree inventory in a different domain than domain_for_testing."""
    inventory_data = make_inventory_data(
        domain_id=second_domain_for_tree_voxelization["id"],
        name="Tree inventory in second domain",
        status="completed",
        inventory_type="tree",
    )
    doc_ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
        inventory_data["id"]
    )
    doc_ref.set(inventory_data)
    yield inventory_data
    doc_ref.delete()


# --- Tests ---


class TestCreateTreeInventoryGrid:
    """POST /domains/{domain_id}/grids/voxelize/inventory/tree."""

    def route(self, domain_id):
        return f"/domains/{domain_id}/grids/voxelize/inventory/tree"

    def test_minimal_request_creates_grid(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        """Minimal request creates a pending grid with resolved defaults."""
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)

        assert response.status_code == 201

        data = response.json()
        assert "id" in data
        assert len(data["id"]) == 32
        assert data["domain_id"] == domain_for_testing["id"]
        assert data["status"] == "pending"
        assert data["name"] == ""
        assert data["description"] == ""
        assert data["tags"] == []
        assert data["modifications"] == []

        # Source metadata captures every resolved default.
        source = data["source"]
        assert source["operation"] == "voxelize"
        assert source["input"] == "inventory"
        assert source["entity"] == "tree"
        assert source["source_inventory_id"] == tree_inventory_for_voxelization["id"]
        assert source["resolution"] == {"horizontal": 2.0, "vertical": 1.0}
        assert source["bands"] == ["bulk_density.foliage.live"]
        assert source["crown_profile_model"] == "purves"
        assert source["biomass_source"] == {
            "type": "allometry",
            "equations": "nsvb",
            "components": ["foliage"],
            "component_states": {"foliage": {"live": 1.0, "dead": 0.0}},
        }
        assert "moisture_model" not in source

        # Single continuous band with index 0.
        assert len(data["bands"]) == 1
        assert data["bands"][0]["key"] == "bulk_density.foliage.live"
        assert data["bands"][0]["type"] == "continuous"
        assert data["bands"][0]["unit"] == "kg/m**3"
        assert data["bands"][0]["index"] == 0

    def test_all_bands_request_creates_grid(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        """Request with all six TreeBand values succeeds."""
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": [
                "bulk_density.foliage.live",
                "fuel_moisture.live",
                "savr.foliage",
                "spcd",
                "tree_id",
                "volume_fraction",
            ],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201

        data = response.json()
        assert len(data["bands"]) == 6
        assert [b["index"] for b in data["bands"]] == [0, 1, 2, 3, 4, 5]
        # fuel_moisture.live in bands triggers default uniform moisture model.
        assert data["source"]["moisture_model"] == {
            "live": {"method": "uniform", "value": 100.0},
        }

    def test_request_with_metadata(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        """Name, description, tags round-trip through the endpoint."""
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 1.5, "vertical": 0.75},
            "bands": ["bulk_density.foliage.live"],
            "name": "Named tree grid",
            "description": "A tree grid with metadata",
            "tags": ["tree", "test"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201

        data = response.json()
        assert data["name"] == "Named tree grid"
        assert data["description"] == "A tree grid with metadata"
        assert data["tags"] == ["tree", "test"]

    def test_georeference_is_null_on_creation(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        """Georeference is null until Treevox completes voxelization."""
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        assert response.json()["georeference"] is None

    def test_chunks_is_null_on_creation(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        """chunks is null until Treevox computes the 3D chunk layout."""
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        assert response.json()["chunks"] is None

    def test_response_excludes_owner_id(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        assert "owner_id" not in response.json()

    # --- Domain validation ---

    def test_invalid_domain_returns_404(self, client, tree_inventory_for_voxelization):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(
            self.route("00000000000000000000000000000000"), json=body
        )
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_wrong_owner_domain_returns_404(
        self,
        client,
        domain_with_different_owner,
        tree_inventory_for_voxelization,
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_with_different_owner["id"]), json=body)
        assert response.status_code == 404

    # --- Source inventory validation ---

    def test_nonexistent_source_inventory_returns_404(self, client, domain_for_testing):
        body = {
            "source_inventory_id": "00000000000000000000000000000000",
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 404

    def test_source_inventory_in_different_domain_returns_404(
        self,
        client,
        domain_for_testing,
        tree_inventory_in_different_domain,
    ):
        body = {
            "source_inventory_id": tree_inventory_in_different_domain["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 404

    def test_source_inventory_not_completed_returns_422(
        self, client, firestore_client, domain_for_testing
    ):
        """A pending source inventory cannot be voxelized."""
        pending_inv = make_inventory_data(
            domain_id=domain_for_testing["id"],
            name="Pending inventory",
            status="pending",
            inventory_type="tree",
        )
        doc_ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
            pending_inv["id"]
        )
        doc_ref.set(pending_inv)
        try:
            body = {
                "source_inventory_id": pending_inv["id"],
                "resolution": {"horizontal": 2.0, "vertical": 1.0},
                "bands": ["bulk_density.foliage.live"],
            }
            response = client.post(self.route(domain_for_testing["id"]), json=body)
            assert response.status_code == 422
        finally:
            doc_ref.delete()

    def test_inventory_missing_morphology_returns_422_pointing_to_allometry(
        self, client, firestore_client, domain_for_testing
    ):
        """An inventory with only position + height (a CHM inventory, or an
        upload that omitted morphology) can't be voxelized; the 422 names the
        missing columns and the allometry endpoint — without assuming CHM."""
        inv = make_inventory_data(
            domain_id=domain_for_testing["id"],
            name="Inventory without morphology",
            status="completed",
            inventory_type="tree",
        )
        inv["columns"] = [
            {"key": "x", "type": "continuous", "unit": "m"},
            {"key": "y", "type": "continuous", "unit": "m"},
            {"key": "height", "type": "continuous", "unit": "m"},
        ]
        doc_ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
            inv["id"]
        )
        doc_ref.set(inv)
        try:
            body = {
                "source_inventory_id": inv["id"],
                "resolution": {"horizontal": 2.0, "vertical": 1.0},
                "bands": ["bulk_density.foliage.live"],
            }
            response = client.post(self.route(domain_for_testing["id"]), json=body)
            assert response.status_code == 422
            detail = response.json()["detail"]
            assert "dbh" in detail
            # One GDAM request fills the morphology and the crown base, including
            # the crown ratio the crown base model needs.
            domain_id = domain_for_testing["id"]
            assert f"POST /domains/{domain_id}/inventories/tree/allometry/gdam" in (
                detail
            )
            assert (
                '"impute_columns": ["dbh", "crown_ratio", "fia_species_code", '
                '"crown_base_height"]'
            ) in detail
            # Message must not assume the source was CHM.
            assert "CHM" not in detail
        finally:
            doc_ref.delete()

    def _post_for_inventory(self, client, firestore_client, domain_id, inv, **body):
        doc_ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
            inv["id"]
        )
        doc_ref.set(inv)
        try:
            return client.post(
                self.route(domain_id),
                json={
                    "source_inventory_id": inv["id"],
                    "resolution": {"horizontal": 2.0, "vertical": 1.0},
                    "bands": ["bulk_density.foliage.live"],
                    **body,
                },
            )
        finally:
            doc_ref.delete()

    RADIUS_SOURCE = {
        "max_crown_radius_source": {
            "type": "inventory_column",
            "column": "crown_radius",
            "unit": "m",
        }
    }

    def test_inventory_missing_radius_column_returns_422(
        self, client, firestore_client, domain_for_testing
    ):
        """A radius column the inventory doesn't list is rejected up front."""
        inv = make_inventory_data(
            domain_id=domain_for_testing["id"],
            name="Inventory without crown_radius",
            status="completed",
            inventory_type="tree",
        )
        response = self._post_for_inventory(
            client,
            firestore_client,
            domain_for_testing["id"],
            inv,
            **self.RADIUS_SOURCE,
        )
        assert response.status_code == 422
        assert "crown_radius" in response.json()["detail"]

    def test_null_radius_values_are_accepted(
        self, client, firestore_client, domain_for_testing
    ):
        """A listed radius column with nulls is accepted: nulls use allometry."""
        inv = make_inventory_data(
            domain_id=domain_for_testing["id"],
            name="Inventory with partial crown_radius",
            status="completed",
            inventory_type="tree",
        )
        inv["columns"].append(
            {
                "key": "crown_radius",
                "type": "continuous",
                "unit": "m",
                "summary": {"null_count": 5},
            }
        )
        response = self._post_for_inventory(
            client,
            firestore_client,
            domain_for_testing["id"],
            inv,
            **self.RADIUS_SOURCE,
        )
        assert response.status_code == 201, response.json()

    def test_inventory_with_null_morphology_returns_422(
        self, client, firestore_client, domain_for_testing
    ):
        inv = make_inventory_data(
            domain_id=domain_for_testing["id"],
            name="Inventory with null crown_base_height",
            status="completed",
            inventory_type="tree",
        )
        for column in inv["columns"]:
            column["summary"] = {
                "null_count": 2 if column["key"] == "crown_base_height" else 0
            }
        response = self._post_for_inventory(
            client, firestore_client, domain_for_testing["id"], inv
        )
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert "null" in detail
        assert "'crown_base_height'" in detail
        domain_id = domain_for_testing["id"]
        assert (
            f"POST /domains/{domain_id}/inventories/tree/allometry/crown_base_height "
            f'with body {{"source_tree_inventory_id": "{inv["id"]}"}}'
        ) in detail
        assert "allometry/gdam" not in detail

    # --- Request body validation ---

    def test_missing_source_inventory_id_returns_422(self, client, domain_for_testing):
        body = {
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422

    def test_missing_resolution_uses_default(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        assert response.json()["source"]["resolution"] == {
            "horizontal": 2.0,
            "vertical": 1.0,
        }

    def test_missing_bands_uses_default(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        assert response.json()["source"]["bands"] == ["bulk_density.foliage.live"]

    def test_empty_bands_returns_422(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": [],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422

    def test_duplicate_bands_returns_422(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live", "bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422

    def test_invalid_band_name_returns_422(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["not_a_real_band"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422

    @pytest.mark.parametrize(
        "resolution",
        [
            {"horizontal": 0.0, "vertical": 1.0},
            {"horizontal": -1.0, "vertical": 1.0},
            {"horizontal": 2.0, "vertical": 0.0},
        ],
    )
    def test_non_positive_resolution_returns_422(
        self,
        client,
        domain_for_testing,
        tree_inventory_for_voxelization,
        resolution,
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": resolution,
            "bands": ["bulk_density.foliage.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422

    def test_invalid_crown_profile_returns_422(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
            "crown_profile_model": "watershed",
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422

    @pytest.mark.parametrize(
        "profile",
        [
            "cone",
            "cylinder",
            "single_ellipsoid",
            "dual_ellipsoid",
            "single_paraboloid",
            "dual_paraboloid",
        ],
    )
    def test_geometric_crown_profile_creates_grid(
        self, client, domain_for_testing, tree_inventory_for_voxelization, profile
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "crown_profile_model": profile,
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201, response.json()
        source = response.json()["source"]
        assert source["crown_profile_model"] == profile
        assert source["max_crown_radius_source"] == {"type": "allometry"}

    @pytest.mark.parametrize("profile", ["ellipsoid", "paraboloid"])
    def test_core_only_crown_profile_name_returns_422(
        self, client, domain_for_testing, tree_inventory_for_voxelization, profile
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "crown_profile_model": profile,
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422

    def test_invalid_biomass_source_returns_422(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
            "biomass_source": {
                "type": "allometry",
                "equations": "allometric",
                "components": ["foliage"],
            },
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422

    def test_invalid_moisture_method_returns_422(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live", "fuel_moisture.live"],
            "moisture_model": {"live": {"method": "fosberg", "value": 100.0}},
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422

    def test_band_component_mismatch_returns_422(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        """API rejects bulk_density bands whose component isn't configured."""
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
            "biomass_source": {
                "type": "allometry",
                "equations": "nsvb",
                "components": ["branchwood"],
            },
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 422
        assert "biomass_source.components" in str(response.json()["detail"]).lower()

    # --- Default-resolution behavior ---

    def test_fuel_moisture_live_auto_populates_default_moisture_model(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live", "fuel_moisture.live"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        assert response.json()["source"]["moisture_model"] == {
            "live": {"method": "uniform", "value": 100.0},
        }

    def test_fuel_moisture_dead_auto_populates_default_moisture_model(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.dead", "fuel_moisture.dead"],
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        assert response.json()["source"]["moisture_model"] == {
            "dead": {"method": "uniform", "value": 10.0},
        }

    def test_moisture_model_stripped_when_fuel_moisture_band_absent(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        """moisture_model should be stripped when fuel_moisture.live is not requested."""
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
            "moisture_model": {"live": {"method": "uniform", "value": 50.0}},
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        assert "moisture_model" not in response.json()["source"]

    def test_nested_biomass_source_is_stored(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.fine.live"],
            "biomass_source": {
                "type": "allometry",
                "equations": "jenkins",
                "components": ["fine"],
                "fine": {
                    "recipe": "foliage_plus_branchwood_fraction",
                    "branchwood_fraction": 0.1,
                },
            },
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        expected = {
            **body["biomass_source"],
            "component_states": {"fine": {"live": 1.0, "dead": 0.0}},
        }
        assert response.json()["source"]["biomass_source"] == expected

    def test_inventory_column_biomass_source_is_stored(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.foliage.live"],
            "biomass_source": {
                "type": "inventory_columns",
                "columns": {
                    "foliage": {
                        "column": "my_fuel_load_col",
                        "unit": "kg",
                    }
                },
                "components": ["foliage"],
            },
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        expected = {
            **body["biomass_source"],
            "component_states": {"foliage": {"live": 1.0, "dead": 0.0}},
        }
        assert response.json()["source"]["biomass_source"] == expected

    def test_non_foliage_output_bands_are_accepted_for_async_failure(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        body = {
            "source_inventory_id": tree_inventory_for_voxelization["id"],
            "resolution": {"horizontal": 2.0, "vertical": 1.0},
            "bands": ["bulk_density.fine.live"],
            "biomass_source": {
                "type": "allometry",
                "equations": "nsvb",
                "components": ["fine"],
                "fine": {
                    "recipe": "foliage_plus_branchwood_fraction",
                    "branchwood_fraction": 0.1,
                },
            },
        }
        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201
        data = response.json()
        assert data["source"]["bands"] == ["bulk_density.fine.live"]
        assert data["bands"][0]["key"] == "bulk_density.fine.live"

    @pytest.mark.parametrize(
        "example_name,example_value", ALL_TREE_INVENTORY_EXAMPLE_VALUES
    )
    def test_documented_example_creates_grid(
        self,
        client,
        domain_for_testing,
        tree_inventory_for_voxelization,
        crown_feature_for_voxelization,
        chm_grid_for_crowns,
        example_name,
        example_value,
    ):
        """Every documented example must produce a successful request."""
        body = {**example_value}
        if body.get("source_inventory_id") == "PLACEHOLDER_INVENTORY_ID":
            body["source_inventory_id"] = tree_inventory_for_voxelization["id"]
        crown_source = body.get("crown_geometry_source", {})
        if crown_source.get("feature_id") == "PLACEHOLDER_CROWN_FEATURE_ID":
            body["crown_geometry_source"] = {
                **crown_source,
                "feature_id": crown_feature_for_voxelization["id"],
            }
        alignment = body.get("alignment", {})
        if alignment.get("grid_id") == "PLACEHOLDER_GRID_ID":
            body["alignment"] = {**alignment, "grid_id": chm_grid_for_crowns["id"]}

        response = client.post(self.route(domain_for_testing["id"]), json=body)
        assert response.status_code == 201, (
            f"Example '{example_name}' failed with status "
            f"{response.status_code}: {response.json()}"
        )
        data = response.json()
        assert data["source"]["operation"] == "voxelize"
        assert data["source"]["input"] == "inventory"
        assert data["source"]["entity"] == "tree"
        assert data["status"] == "pending"


class TestCrownGeometrySource:
    """`crown_geometry_source` on POST .../grids/voxelize/inventory/tree."""

    def route(self, domain_id):
        return f"/domains/{domain_id}/grids/voxelize/inventory/tree"

    def body(self, inventory_id, feature_id):
        return {
            "source_inventory_id": inventory_id,
            "crown_profile_model": "dual_ellipsoid",
            "crown_geometry_source": {
                "type": "crown_feature",
                "feature_id": feature_id,
            },
        }

    def test_default_records_parametric(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={"source_inventory_id": tree_inventory_for_voxelization["id"]},
        )
        assert response.status_code == 201
        source = response.json()["source"]
        assert source["crown_geometry_source"] == {"type": "parametric"}
        assert "source_chm_grid_id" not in source
        assert "source_chm_grid_checksum" not in source

    def test_crown_feature_records_source_and_chm_checksum(
        self,
        client,
        domain_for_testing,
        tree_inventory_for_voxelization,
        crown_feature_for_voxelization,
        chm_grid_for_crowns,
    ):
        response = client.post(
            self.route(domain_for_testing["id"]),
            json=self.body(
                tree_inventory_for_voxelization["id"],
                crown_feature_for_voxelization["id"],
            ),
        )
        assert response.status_code == 201, response.json()
        source = response.json()["source"]
        assert source["crown_geometry_source"] == {
            "type": "crown_feature",
            "feature_id": crown_feature_for_voxelization["id"],
        }
        assert source["source_chm_grid_id"] == chm_grid_for_crowns["id"]
        assert source["source_chm_grid_checksum"] == chm_grid_for_crowns["checksum"]

    def test_inventory_without_tree_id_returns_422(
        self,
        client,
        firestore_client,
        domain_for_testing,
        crown_feature_for_voxelization,
    ):
        inventory = make_inventory_data(
            domain_id=domain_for_testing["id"], status="completed"
        )
        doc_ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
            inventory["id"]
        )
        doc_ref.set(inventory)
        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json=self.body(inventory["id"], crown_feature_for_voxelization["id"]),
            )
        finally:
            doc_ref.delete()
        assert response.status_code == 422
        assert "tree_id" in response.json()["detail"]

    def test_missing_feature_returns_404(
        self, client, domain_for_testing, tree_inventory_for_voxelization
    ):
        response = client.post(
            self.route(domain_for_testing["id"]),
            json=self.body(tree_inventory_for_voxelization["id"], "no-such-feature"),
        )
        assert response.status_code == 404

    def test_feature_in_other_domain_returns_404(
        self,
        client,
        firestore_client,
        domain_for_testing,
        second_domain_for_tree_voxelization,
        tree_inventory_for_voxelization,
        chm_grid_for_crowns,
    ):
        feature = _crown_feature_data(
            second_domain_for_tree_voxelization["id"], chm_grid_for_crowns["id"]
        )
        doc_ref = firestore_client.collection(FEATURES_COLLECTION).document(
            feature["id"]
        )
        doc_ref.set(feature)
        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json=self.body(tree_inventory_for_voxelization["id"], feature["id"]),
            )
        finally:
            doc_ref.delete()
        assert response.status_code == 404

    @pytest.mark.parametrize(
        "status,type,match",
        [("running", "crown", "status"), ("completed", "road", "crown Feature")],
    )
    def test_incomplete_or_non_crown_feature_returns_422(
        self,
        client,
        firestore_client,
        domain_for_testing,
        tree_inventory_for_voxelization,
        chm_grid_for_crowns,
        status,
        type,
        match,
    ):
        feature = _crown_feature_data(
            domain_for_testing["id"], chm_grid_for_crowns["id"], status, type
        )
        doc_ref = firestore_client.collection(FEATURES_COLLECTION).document(
            feature["id"]
        )
        doc_ref.set(feature)
        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json=self.body(tree_inventory_for_voxelization["id"], feature["id"]),
            )
        finally:
            doc_ref.delete()
        assert response.status_code == 422
        assert match in response.json()["detail"]

    def test_deleted_chm_grid_returns_422(
        self,
        client,
        firestore_client,
        domain_for_testing,
        tree_inventory_for_voxelization,
    ):
        feature = _crown_feature_data(domain_for_testing["id"], "test-deleted-chm")
        doc_ref = firestore_client.collection(FEATURES_COLLECTION).document(
            feature["id"]
        )
        doc_ref.set(feature)
        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json=self.body(tree_inventory_for_voxelization["id"], feature["id"]),
            )
        finally:
            doc_ref.delete()
        assert response.status_code == 422
        assert "no longer exists" in response.json()["detail"]


class TestAlignment:
    """`alignment` is saved for Treevox, and a grid target is checked first."""

    @pytest.fixture
    def post(
        self,
        client,
        firestore_client,
        domain_for_testing,
        tree_inventory_for_voxelization,
    ):
        """Return a function that posts a request, first storing any target grid."""
        doc_refs = []

        def _post(alignment=None, target_grid=None):
            body = {"source_inventory_id": tree_inventory_for_voxelization["id"]}
            if target_grid is not None:
                doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(
                    target_grid["id"]
                )
                doc_ref.set(target_grid)
                doc_refs.append(doc_ref)
                alignment = {"target": "grid", "grid_id": target_grid["id"]}
            if alignment is not None:
                body["alignment"] = alignment
            return client.post(
                f"/domains/{domain_for_testing['id']}/grids/voxelize/inventory/tree",
                json=body,
            )

        yield _post
        for doc_ref in doc_refs:
            doc_ref.delete()

    def _target_grid(self, domain, status="completed", crs=None):
        grid = make_grid_data(domain_id=domain["id"], status=status)
        grid["georeference"]["crs"] = crs or domain["crs"]["properties"]["name"]
        return grid

    def test_default_records_domain(self, post):
        response = post()
        assert response.status_code == 201
        assert response.json()["source"]["alignment"] == {"target": "domain"}

    def test_grid_target_is_recorded(self, post, domain_for_testing):
        """The 30 m target is saved, and the voxels stay at 2 m."""
        target = self._target_grid(domain_for_testing)
        response = post(target_grid=target)
        assert response.status_code == 201
        source = response.json()["source"]
        assert source["alignment"] == {"target": "grid", "grid_id": target["id"]}
        assert source["resolution"] == {"horizontal": 2.0, "vertical": 1.0}

    def test_alignment_resolution_sets_horizontal(self, post):
        response = post(alignment={"target": "domain", "resolution": 5.0})
        assert response.status_code == 201
        assert response.json()["source"]["resolution"] == {
            "horizontal": 5.0,
            "vertical": 1.0,
        }

    def test_missing_target_grid_returns_404(self, post):
        response = post(alignment={"target": "grid", "grid_id": "test-missing-grid"})
        assert response.status_code == 404

    def test_target_grid_in_other_domain_returns_404(
        self, post, second_domain_for_tree_voxelization
    ):
        target = self._target_grid(second_domain_for_tree_voxelization)
        assert post(target_grid=target).status_code == 404

    def test_incomplete_target_grid_returns_422(self, post, domain_for_testing):
        target = self._target_grid(domain_for_testing, status="running")
        response = post(target_grid=target)
        assert response.status_code == 422
        assert "status" in response.json()["detail"]

    def test_target_grid_in_other_crs_returns_422(self, post, domain_for_testing):
        target = self._target_grid(domain_for_testing, crs="EPSG:4326")
        response = post(target_grid=target)
        assert response.status_code == 422
        assert "domain's CRS" in response.json()["detail"]
