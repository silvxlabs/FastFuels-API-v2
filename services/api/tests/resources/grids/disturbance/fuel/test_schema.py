"""
Unit tests for api/v2/resources/grids/disturbance/fuel/schema.py

Tests the Fuel Disturbance schema models and constants. These are pure unit
tests with no external dependencies.
"""

import pytest
from api.resources.grids.disturbance.fuel.schema import (
    FUEL_DISTURBANCE_BAND,
    CreateLandfireFuelDisturbanceRequest,
    LandfireFuelDisturbanceSource,
)
from api.resources.grids.schema import BandType
from pydantic import ValidationError

from lib.landfire import LANDFIRE_VERSIONS


class TestLandfireFuelDisturbanceSource:
    """Tests for LandfireFuelDisturbanceSource model."""

    def test_product_is_always_fdist(self):
        source = LandfireFuelDisturbanceSource(version="2025")
        assert source.product == "fdist"

    def test_product_cannot_be_overridden(self):
        with pytest.raises(ValidationError):
            LandfireFuelDisturbanceSource(product="other", version="2025")

    def test_version_is_required(self):
        with pytest.raises(ValidationError):
            LandfireFuelDisturbanceSource()

    def test_model_dump(self):
        data = LandfireFuelDisturbanceSource(version="2025").model_dump()
        assert data["name"] == "landfire"
        assert data["product"] == "fdist"
        assert data["version"] == "2025"
        assert "Disturbance" in data["description"]


class TestCreateLandfireFuelDisturbanceRequest:
    """domain_id comes from the URL path parameter, not the request body."""

    def test_minimal_valid_request(self):
        request = CreateLandfireFuelDisturbanceRequest()
        assert request.version == LANDFIRE_VERSIONS["fdist"]["default"]
        assert request.name == ""
        assert request.description == ""
        assert request.tags == []
        assert request.modifications == []
        assert request.alignment.target == "domain"
        assert request.extent_buffer_cells == 0

    @pytest.mark.parametrize("version", LANDFIRE_VERSIONS["fdist"]["lfps_available"])
    def test_version_can_be_overridden(self, version):
        request = CreateLandfireFuelDisturbanceRequest(version=version)
        assert request.version == version

    def test_invalid_version_rejected(self):
        with pytest.raises(ValidationError):
            CreateLandfireFuelDisturbanceRequest(version="2019")

    @pytest.mark.parametrize("buffer", [-1, 11])
    def test_extent_buffer_cells_out_of_range_rejected(self, buffer):
        with pytest.raises(ValidationError):
            CreateLandfireFuelDisturbanceRequest(extent_buffer_cells=buffer)


class TestFuelDisturbanceBand:
    def test_key_is_fdist(self):
        """Must match the dataset variable name griddle's fetch_fdist() writes."""
        assert FUEL_DISTURBANCE_BAND.key == "fdist"

    def test_is_unitless_categorical_at_index_zero(self):
        assert FUEL_DISTURBANCE_BAND.type == BandType.categorical
        assert FUEL_DISTURBANCE_BAND.unit is None
        assert FUEL_DISTURBANCE_BAND.index == 0
