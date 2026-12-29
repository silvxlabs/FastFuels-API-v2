"""
Integration tests for api/v2/resources/inventories/tree/chm/router.py

Tests the CHM extraction inventory creation endpoint.
These tests make real HTTP requests to the API and interact with Firestore and Cloud Tasks.
"""

import pytest
from api.resources.inventories.tree.chm.examples import ALL_CHM_EXAMPLE_VALUES

from lib.config import DOMAINS_COLLECTION, GRIDS_COLLECTION
from tests.fixtures import make_domain_data, make_grid_data

# --- Fixtures ---


@pytest.fixture(scope="session")
def chm_grid_for_inventory(firestore_client, domain_for_testing):
    """Create a completed CHM grid with 'chm' band for inventory creation tests."""
    grid_data = make_grid_data(
        domain_id=domain_for_testing["id"],
        name="CHM Grid for Inventory Tests",
        status="completed",
        source={
            "name": "canopy",
            "product": "naip",
            "description": "NAIP high-resolution canopy height model",
        },
        bands=[
            {"key": "chm", "type": "continuous", "unit": "m", "index": 0},
        ],
        georeference={
            "crs": "EPSG:32611",
            "transform": (1.0, 0.0, 500000.0, 0.0, -1.0, 5201000.0),
            "shape": (1020, 1020),
        },
    )
    doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(grid_data["id"])
    doc_ref.set(grid_data)
    yield grid_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def chm_grid_in_different_domain(firestore_client, second_domain_for_inventory):
    """A completed CHM grid in a different domain than domain_for_testing."""
    grid_data = make_grid_data(
        domain_id=second_domain_for_inventory["id"],
        name="CHM grid in second domain",
        status="completed",
        source={
            "name": "canopy",
            "product": "meta",
            "description": "Meta CHM",
        },
        bands=[
            {"key": "chm", "type": "continuous", "unit": "m", "index": 0},
        ],
    )
    doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(grid_data["id"])
    doc_ref.set(grid_data)
    yield grid_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def second_domain_for_inventory(firestore_client):
    """A second domain owned by test-owner, used for cross-domain tests."""
    domain_data = make_domain_data(name="Second Domain for Inventory Tests")
    doc_ref = firestore_client.collection(DOMAINS_COLLECTION).document(
        domain_data["id"]
    )
    doc_ref.set(domain_data)
    yield domain_data
    doc_ref.delete()


# --- Tests ---


class TestCreateChmInventory:
    """Test the POST /domains/{domain_id}/inventories/tree/chm endpoint."""

    def route(self, domain_id):
        return f"/domains/{domain_id}/inventories/tree/chm"

    def test_minimal_request_creates_inventory(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """Minimal request creates an inventory with default LMF parameters."""
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={"source_chm_grid_id": chm_grid_for_inventory["id"]},
        )

        assert response.status_code == 201

        data = response.json()
        assert "id" in data
        assert len(data["id"]) == 32
        assert data["domain_id"] == domain_for_testing["id"]
        assert data["status"] == "pending"
        assert data["type"] == "tree"
        assert data["name"] == ""
        assert data["description"] == ""
        assert data["tags"] == []

        # Check source and default algorithm parameters
        assert data["source"]["name"] == "chm"
        assert data["source"]["source_chm_grid_id"] == chm_grid_for_inventory["id"]
        assert data["source"]["algorithm"]["name"] == "lmf"
        assert data["source"]["algorithm"]["min_height"] == 2.0
        assert data["source"]["algorithm"]["footprint_size"] == 3

        # CHM stem isolation produces height and position only — the document
        # must not claim a dbh column (the treatments endpoint keys on it).
        assert [c["key"] for c in data["columns"]] == ["tree_id", "x", "y", "height"]

    def test_request_with_metadata(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """Request with custom algorithm params, name, description, and tags."""
        request_body = {
            "source_chm_grid_id": chm_grid_for_inventory["id"],
            "algorithm": {
                "name": "lmf",
                "min_height": 5.5,
                "footprint_size": 7,
            },
            "name": "Custom CHM Inventory",
            "description": "Testing custom LMF extraction",
            "tags": ["test", "lidar"],
        }

        response = client.post(self.route(domain_for_testing["id"]), json=request_body)

        assert response.status_code == 201

        data = response.json()
        assert data["name"] == "Custom CHM Inventory"
        assert data["description"] == "Testing custom LMF extraction"
        assert data["tags"] == ["test", "lidar"]
        assert data["source"]["algorithm"]["min_height"] == 5.5
        assert data["source"]["algorithm"]["footprint_size"] == 7

    def test_georeference_is_null_on_creation(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """Georeference is null until backend populates it."""
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={"source_chm_grid_id": chm_grid_for_inventory["id"]},
        )
        assert response.status_code == 201

        data = response.json()
        assert data["georeference"] is None

    def test_invalid_domain_returns_404(self, client, chm_grid_for_inventory):
        """Non-existent domain_id returns 404."""
        response = client.post(
            self.route("00000000000000000000000000000000"),
            json={"source_chm_grid_id": chm_grid_for_inventory["id"]},
        )

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_wrong_owner_domain_returns_404(
        self, client, domain_with_different_owner, chm_grid_for_inventory
    ):
        """Domain owned by another user returns 404."""
        response = client.post(
            self.route(domain_with_different_owner["id"]),
            json={"source_chm_grid_id": chm_grid_for_inventory["id"]},
        )

        assert response.status_code == 404

    def test_response_excludes_owner_id(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """Response should not expose the owner_id field."""
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={"source_chm_grid_id": chm_grid_for_inventory["id"]},
        )
        assert response.status_code == 201

        data = response.json()
        assert "owner_id" not in data

    @pytest.mark.parametrize("example_name,example_value", ALL_CHM_EXAMPLE_VALUES)
    def test_documented_example_creates_inventory(
        self,
        client,
        domain_for_testing,
        chm_grid_for_inventory,
        example_name,
        example_value,
    ):
        """Each documented CHM example should successfully create an inventory."""
        body = {**example_value}
        # Inject the valid grid ID for tests
        if body.get("source_chm_grid_id") == "PLACEHOLDER_GRID_ID":
            body["source_chm_grid_id"] = chm_grid_for_inventory["id"]

        response = client.post(self.route(domain_for_testing["id"]), json=body)

        assert response.status_code == 201, (
            f"Example '{example_name}' failed with status {response.status_code}: "
            f"{response.json()}"
        )

        data = response.json()
        assert data["source"]["name"] == "chm"
        assert data["status"] == "pending"

    # --- CHM Specific Validation Tests ---

    def test_nonexistent_source_grid_returns_404(self, client, domain_for_testing):
        """Referencing a non-existent source grid returns 404."""
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={"source_chm_grid_id": "00000000000000000000000000000000"},
        )
        assert response.status_code == 404

    def test_source_grid_in_different_domain_returns_404(
        self, client, domain_for_testing, chm_grid_in_different_domain
    ):
        """Source grid belonging to a different domain returns 404."""
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={"source_chm_grid_id": chm_grid_in_different_domain["id"]},
        )
        assert response.status_code == 404

    def test_source_grid_not_completed_returns_422(
        self, client, firestore_client, domain_for_testing
    ):
        """Source grid that is still pending returns 422."""
        grid_data = make_grid_data(
            domain_id=domain_for_testing["id"],
            name="Pending CHM Grid",
            status="pending",
            source={"name": "canopy", "product": "naip"},
            bands=[{"key": "chm", "type": "continuous", "unit": "m", "index": 0}],
            georeference=None,
        )
        doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(
            grid_data["id"]
        )
        doc_ref.set(grid_data)

        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json={"source_chm_grid_id": grid_data["id"]},
            )
            assert response.status_code == 422
        finally:
            doc_ref.delete()

    def test_grid_without_chm_band_returns_422(
        self, client, firestore_client, domain_for_testing
    ):
        """Source grid that lacks a 'chm' band returns 422."""
        grid_data = make_grid_data(
            domain_id=domain_for_testing["id"],
            name="PIM Grid (no chm band)",
            status="completed",
            source={"name": "pim", "product": "treemap"},
            bands=[{"key": "tm_id", "type": "categorical"}],
        )
        doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(
            grid_data["id"]
        )
        doc_ref.set(grid_data)

        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json={"source_chm_grid_id": grid_data["id"]},
            )
            assert response.status_code == 422
            assert "missing required bands" in response.json()["detail"].lower()
        finally:
            doc_ref.delete()

    def test_chm_grid_with_non_meter_unit_returns_422(
        self, client, firestore_client, domain_for_testing
    ):
        """A 'chm' band in a non-meter unit is rejected — the stem-isolation
        algorithm assumes meters and never converts."""
        grid_data = make_grid_data(
            domain_id=domain_for_testing["id"],
            name="CHM in feet",
            status="completed",
            source={"name": "upload", "format": "geotiff"},
            bands=[{"key": "chm", "type": "continuous", "unit": "ft", "index": 0}],
        )
        doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(
            grid_data["id"]
        )
        doc_ref.set(grid_data)

        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json={"source_chm_grid_id": grid_data["id"]},
            )
            assert response.status_code == 422
            detail = response.json()["detail"].lower()
            assert "'ft'" in detail and "'m'" in detail
        finally:
            doc_ref.delete()

    def test_uploaded_chm_grid_is_accepted(
        self, client, firestore_client, domain_for_testing
    ):
        """A user-uploaded grid (source.name != 'canopy') with a 'chm' band is
        accepted — the endpoint validates band content, not provenance."""
        grid_data = make_grid_data(
            domain_id=domain_for_testing["id"],
            name="Uploaded ALS CHM",
            status="completed",
            source={"name": "upload", "format": "geotiff"},
            bands=[{"key": "chm", "type": "continuous", "unit": "m", "index": 0}],
        )
        doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(
            grid_data["id"]
        )
        doc_ref.set(grid_data)

        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json={"source_chm_grid_id": grid_data["id"]},
            )
            assert response.status_code == 201
            data = response.json()
            assert data["source"]["name"] == "chm"
            assert data["source"]["source_chm_grid_id"] == grid_data["id"]
        finally:
            doc_ref.delete()

    def test_modification_on_missing_column_returns_422(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """CHM extraction produces no dbh for a condition to test (#320)."""
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={
                "source_chm_grid_id": chm_grid_for_inventory["id"],
                "modifications": [
                    {
                        "conditions": {
                            "attribute": "dbh",
                            "operator": "ne",
                            "value": 90,
                        },
                        "actions": {"modifier": "remove"},
                    }
                ],
            },
        )
        assert response.status_code == 422
        assert "`dbh`" in response.json()["detail"]

    def test_invalid_lmf_footprint_returns_422(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """An even footprint_size for the LMF algorithm returns 422."""
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={
                "source_chm_grid_id": chm_grid_for_inventory["id"],
                "algorithm": {
                    "name": "lmf",
                    "footprint_size": 4,  # Invalid: must be odd
                },
            },
        )
        assert response.status_code == 422
        assert "must be an odd integer" in str(response.json()["detail"]).lower()

    def test_request_creates_inventory_with_vwf_algorithm(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """Request with VWF algorithm payload correctly parses and stores parameters."""
        request_body = {
            "source_chm_grid_id": chm_grid_for_inventory["id"],
            "algorithm": {
                "name": "vwf",
                "min_height": 5.0,
                "crown_ratio": 0.15,
            },
        }

        response = client.post(self.route(domain_for_testing["id"]), json=request_body)
        assert response.status_code == 201

        data = response.json()
        assert data["source"]["algorithm"]["name"] == "vwf"
        assert data["source"]["algorithm"]["min_height"] == 5.0
        assert data["source"]["algorithm"]["crown_ratio"] == 0.15
        assert (
            data["source"]["algorithm"]["crown_offset"] == 3.0
        )  # Proves default was set

    def test_invalid_algorithm_name_returns_422(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """Using an unsupported algorithm name triggers Pydantic discriminator 422 error."""
        request_body = {
            "source_chm_grid_id": chm_grid_for_inventory["id"],
            "algorithm": {
                "name": "watershed",  # Does not exist in the Annotated Union
                "min_height": 2.0,
            },
        }

        response = client.post(self.route(domain_for_testing["id"]), json=request_body)
        assert response.status_code == 422

        # FastAPI/Pydantic returns a validation error detailing the discriminator failure
        detail = response.json()["detail"]
        assert any(
            "discriminator" in str(error).lower() or "tag" in str(error).lower()
            for error in detail
        )


class TestCreateChmInventoryCrownSegmentation:
    """crown_segmentation on POST /domains/{domain_id}/inventories/tree/chm."""

    def route(self, domain_id):
        return f"/domains/{domain_id}/inventories/tree/chm"

    def test_records_resolved_settings_and_crown_radius_column(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={
                "source_chm_grid_id": chm_grid_for_inventory["id"],
                "crown_segmentation": {"max_crown_radius": 8.0},
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["source"]["crown_segmentation"] == {
            "method": "dalponte2016",
            "min_relative_height": 0.45,
            "min_relative_crown_height": 0.55,
            "max_crown_radius": 8.0,
            "radius_estimator": "area_equivalent",
        }
        assert [c["key"] for c in data["columns"]] == [
            "tree_id",
            "x",
            "y",
            "height",
            "crown_radius",
        ]
        assert data["columns"][-1]["unit"] == "m"

    def test_crown_spacing_treatment_on_segmented_crowns(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """A height-ranked crown-spacing treatment reading crown_radius is
        accepted with crown segmentation and stored."""
        treatment = {
            "metric": "crown_spacing",
            "value": 3.0,
            "rank_by": "height",
            "max_crown_radius_source": {
                "type": "inventory_column",
                "column": "crown_radius",
            },
        }
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={
                "source_chm_grid_id": chm_grid_for_inventory["id"],
                "crown_segmentation": {},
                "treatments": [treatment],
            },
        )
        assert response.status_code == 201, response.json()
        stored = response.json()["treatments"]
        assert len(stored) == 1
        assert stored[0]["metric"] == "crown_spacing"
        assert stored[0]["rank_by"] == "height"

    def test_crown_spacing_without_segmentation_returns_422(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        """Without crown segmentation there is no crown_radius column to read."""
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={
                "source_chm_grid_id": chm_grid_for_inventory["id"],
                "treatments": [
                    {
                        "metric": "crown_spacing",
                        "value": 3.0,
                        "rank_by": "height",
                        "max_crown_radius_source": {
                            "type": "inventory_column",
                            "column": "crown_radius",
                        },
                    }
                ],
            },
        )
        assert response.status_code == 422
        assert "`crown_radius`" in response.json()["detail"]

    def test_diameter_treatment_returns_422(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={
                "source_chm_grid_id": chm_grid_for_inventory["id"],
                "crown_segmentation": {},
                "treatments": [
                    {"metric": "diameter", "method": "from_below", "value": 10.0}
                ],
            },
        )
        assert response.status_code == 422
        assert "`dbh`" in response.json()["detail"]

    def test_omitted_records_null(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={"source_chm_grid_id": chm_grid_for_inventory["id"]},
        )
        assert response.status_code == 201
        assert response.json()["source"]["crown_segmentation"] is None

    def test_coarse_chm_returns_422(self, client, firestore_client, domain_for_testing):
        grid_data = make_grid_data(
            domain_id=domain_for_testing["id"],
            name="3 m CHM",
            status="completed",
            source={"name": "upload", "format": "geotiff"},
            bands=[{"key": "chm", "type": "continuous", "unit": "m", "index": 0}],
            georeference={
                "crs": "EPSG:32611",
                "transform": (3.0, 0.0, 500000.0, 0.0, -3.0, 5201000.0),
                "shape": (340, 340),
            },
        )
        doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(
            grid_data["id"]
        )
        doc_ref.set(grid_data)
        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json={
                    "source_chm_grid_id": grid_data["id"],
                    "crown_segmentation": {},
                },
            )
            assert response.status_code == 422
            assert "2 m" in response.json()["detail"]

            # Without segmentation the same grid is accepted.
            response = client.post(
                self.route(domain_for_testing["id"]),
                json={"source_chm_grid_id": grid_data["id"]},
            )
            assert response.status_code == 201
        finally:
            doc_ref.delete()

    def test_nominal_2m_chm_with_float_noise_accepted(
        self, client, firestore_client, domain_for_testing
    ):
        grid_data = make_grid_data(
            domain_id=domain_for_testing["id"],
            name="2 m CHM",
            status="completed",
            source={"name": "upload", "format": "geotiff"},
            bands=[{"key": "chm", "type": "continuous", "unit": "m", "index": 0}],
            georeference={
                "crs": "EPSG:32611",
                "transform": (
                    2.0000000000001,
                    0.0,
                    500000.0,
                    0.0,
                    -2.0000000000001,
                    5201000.0,
                ),
                "shape": (510, 510),
            },
        )
        doc_ref = firestore_client.collection(GRIDS_COLLECTION).document(
            grid_data["id"]
        )
        doc_ref.set(grid_data)
        try:
            response = client.post(
                self.route(domain_for_testing["id"]),
                json={
                    "source_chm_grid_id": grid_data["id"],
                    "crown_segmentation": {},
                },
            )
            assert response.status_code == 201
        finally:
            doc_ref.delete()

    def test_out_of_range_parameter_returns_422(
        self, client, domain_for_testing, chm_grid_for_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"]),
            json={
                "source_chm_grid_id": chm_grid_for_inventory["id"],
                "crown_segmentation": {"max_crown_radius": 50.0},
            },
        )
        assert response.status_code == 422
