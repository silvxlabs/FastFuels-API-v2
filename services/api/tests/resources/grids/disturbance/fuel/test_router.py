"""
Integration tests for api/v2/resources/grids/disturbance/fuel/router.py

Tests the LANDFIRE Fuel Disturbance endpoint.
These tests make real HTTP requests to the API and interact with Firestore.
"""

import pytest
from api.resources.grids.disturbance.fuel.examples import (
    LFPS_FUEL_DISTURBANCE_EXAMPLE_VALUES,
)

from lib.landfire import LANDFIRE_VERSIONS


class TestCreateLandfireFuelDisturbance:
    """Test the POST /domains/{domain_id}/grids/disturbance/fuel/landfire
    endpoint.

    fdist has no staged national release -- every request goes through a real
    LFPS coverage check.
    """

    def route(self, domain_id):
        return f"/domains/{domain_id}/grids/disturbance/fuel/landfire"

    def test_minimal_request_creates_grid(self, client, domain_for_testing):
        response = client.post(self.route(domain_for_testing["id"]), json={})

        assert response.status_code == 201

        data = response.json()
        assert len(data["id"]) == 32
        assert data["domain_id"] == domain_for_testing["id"]
        assert data["status"] == "pending"
        assert data["georeference"] is None
        assert "owner_id" not in data

        assert data["source"]["name"] == "landfire"
        assert data["source"]["product"] == "fdist"
        assert data["source"]["version"] == LANDFIRE_VERSIONS["fdist"]["default"]
        assert data["source"]["extent_buffer_cells"] == 0
        assert data["source"]["alignment"]["target"] == "domain"

        assert len(data["bands"]) == 1
        assert data["bands"][0]["key"] == "fdist"
        assert data["bands"][0]["type"] == "categorical"
        assert data["bands"][0]["unit"] is None

    def test_invalid_domain_returns_404(self, client):
        response = client.post(self.route("00000000000000000000000000000000"), json={})
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_wrong_owner_domain_returns_404(self, client, domain_with_different_owner):
        response = client.post(self.route(domain_with_different_owner["id"]), json={})
        assert response.status_code == 404

    @pytest.mark.parametrize(
        "example_name,example_value", LFPS_FUEL_DISTURBANCE_EXAMPLE_VALUES
    )
    def test_documented_example_creates_grid(
        self, client, domain_for_testing, example_name, example_value
    ):
        """Each documented example creates a grid against real LFPS coverage."""
        response = client.post(self.route(domain_for_testing["id"]), json=example_value)

        assert response.status_code == 201, (
            f"Example '{example_name}' failed with status {response.status_code}: "
            f"{response.json()}"
        )
        assert response.json()["source"]["product"] == "fdist"

    def test_invalid_version_rejected(self, client, domain_for_testing):
        response = client.post(
            self.route(domain_for_testing["id"]), json={"version": "2019"}
        )
        assert response.status_code == 422
