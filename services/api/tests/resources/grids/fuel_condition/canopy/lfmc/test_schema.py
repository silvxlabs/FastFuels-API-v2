"""
Unit tests for api/resources/grids/fuel_condition/canopy/lfmc/schema.py.

Pure schema tests with no external dependencies.
"""

import pytest
from api.resources.grids.fuel_condition.canopy.lfmc.examples import (
    ALL_CANOPY_LFMC_EXAMPLE_VALUES,
)
from api.resources.grids.fuel_condition.canopy.lfmc.schema import (
    CanopyLfmcSource,
    CreateCanopyLfmcRequest,
)
from api.resources.input_requirements import requirements_for
from pydantic import ValidationError

UNIFORM = {"method": "uniform", "value": 90}
SPECIES = {
    "method": "species",
    "values": [
        {"fia_species_code": 122, "value": 95},
        {"fia_species_code": 202, "value": 110},
    ],
}
INVENTORY_COLUMN = {"method": "inventory_column", "column": "live_fuel_moisture"}

BAD_VALUES = pytest.mark.parametrize(
    "value",
    [0.9, 9.99, 1000.1, float("inf"), float("nan"), None, "wet"],
    ids=["fraction", "too_low", "too_high", "infinity", "nan", "null", "text"],
)


def _request(lfmc, **fields) -> CreateCanopyLfmcRequest:
    return CreateCanopyLfmcRequest(source_canopy_grid_id="canopy", lfmc=lfmc, **fields)


class TestMethods:
    @pytest.mark.parametrize("value", [10, 90, 87.5, 1000])
    def test_uniform(self, value):
        lfmc = _request({"method": "uniform", "value": value}).lfmc
        assert lfmc.model_dump() == {"method": "uniform", "value": value}

    def test_species(self):
        lfmc = _request({**SPECIES, "default": 80}).lfmc
        assert lfmc.model_dump() == {**SPECIES, "default": 80}

    def test_species_default_is_100(self):
        assert _request(SPECIES).lfmc.default == 100

    def test_inventory_column(self):
        assert _request(INVENTORY_COLUMN).lfmc.model_dump() == INVENTORY_COLUMN

    @pytest.mark.parametrize(
        "lfmc",
        [
            {**UNIFORM, "default": 100},
            {**UNIFORM, "values": SPECIES["values"]},
            {**SPECIES, "value": 90},
            {**SPECIES, "column": "live_fuel_moisture"},
            {**INVENTORY_COLUMN, "value": 90},
            {**INVENTORY_COLUMN, "default": 90},
        ],
    )
    def test_field_of_another_method_rejected(self, lfmc):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            _request(lfmc)

    @pytest.mark.parametrize(
        "lfmc",
        [
            {"value": 90},
            {"method": "grid", "value": 90},
            {"method": "uniform"},
            {"method": "species"},
            {"method": "inventory_column"},
        ],
        ids=["no_method", "unknown_method", "no_value", "no_values", "no_column"],
    )
    def test_missing_or_unknown_input_rejected(self, lfmc):
        with pytest.raises(ValidationError):
            _request(lfmc)

    def test_other_inventory_column_rejected(self):
        """`dbh` must not be read as moisture."""
        with pytest.raises(ValidationError, match="live_fuel_moisture"):
            _request({"method": "inventory_column", "column": "dbh"})


class TestValues:
    @BAD_VALUES
    def test_uniform_value(self, value):
        with pytest.raises(ValidationError):
            _request({"method": "uniform", "value": value})

    @BAD_VALUES
    def test_species_value(self, value):
        with pytest.raises(ValidationError):
            _request(
                {
                    "method": "species",
                    "values": [{"fia_species_code": 122, "value": value}],
                }
            )

    @BAD_VALUES
    def test_species_default(self, value):
        """A null default is rejected, not stored."""
        with pytest.raises(ValidationError):
            _request({**SPECIES, "default": value})


class TestSpeciesList:
    def test_empty_list_rejected(self):
        with pytest.raises(ValidationError, match="at least 1 item"):
            _request({"method": "species", "values": []})

    def test_list_is_limited_to_5000_species(self):
        values = [{"fia_species_code": i, "value": 95} for i in range(1, 5002)]
        assert _request({"method": "species", "values": values[:5000]})
        with pytest.raises(ValidationError, match="at most 5000 items"):
            _request({"method": "species", "values": values})

    def test_repeated_species_rejected(self):
        values = [
            {"fia_species_code": 122, "value": 95},
            {"fia_species_code": 202, "value": 110},
            {"fia_species_code": 122, "value": 80},
        ]
        with pytest.raises(ValidationError, match=r"more than once: \[122\]"):
            _request({"method": "species", "values": values})

    @pytest.mark.parametrize("code", [0, -1, 122.5, "PIPO", 2**63])
    def test_invalid_species_code_rejected(self, code):
        with pytest.raises(ValidationError):
            _request(
                {
                    "method": "species",
                    "values": [{"fia_species_code": code, "value": 95}],
                }
            )


class TestRequest:
    def test_date_is_optional(self):
        assert _request(UNIFORM).date is None

    def test_date(self):
        assert _request(UNIFORM, date="2026-08-28").date.isoformat() == "2026-08-28"

    @pytest.mark.parametrize("date", ["August", "2026-13-01", "2026-08-28T14:00:00Z"])
    def test_invalid_date_rejected(self, date):
        with pytest.raises(ValidationError):
            _request(UNIFORM, date=date)

    @pytest.mark.parametrize("missing", ["source_canopy_grid_id", "lfmc"])
    def test_required_fields(self, missing):
        body = {"source_canopy_grid_id": "canopy", "lfmc": UNIFORM}
        del body[missing]
        with pytest.raises(ValidationError, match=missing):
            CreateCanopyLfmcRequest(**body)

    @pytest.mark.parametrize("field", ["modifications", "bands", "resolution"])
    def test_unknown_field_rejected(self, field):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            _request(UNIFORM, **{field: []})

    @pytest.mark.parametrize(
        "lfmc, bands",
        [
            (UNIFORM, {"bulk_density.foliage.live"}),
            (SPECIES, {"bulk_density.foliage.live", "spcd"}),
            (INVENTORY_COLUMN, {"bulk_density.foliage.live", "tree_id"}),
        ],
        ids=["uniform", "species", "inventory_column"],
    )
    def test_each_method_requires_its_bands(self, lfmc, bands):
        requirements = requirements_for(_request(lfmc), "source_canopy_grid_id")
        assert {b for r in requirements for b in r.get("bands", [])} == bands
        assert requirements[0]["dims"] == 3

    @pytest.mark.parametrize("name, value", ALL_CANOPY_LFMC_EXAMPLE_VALUES)
    def test_documented_example_validates(self, name, value):
        CreateCanopyLfmcRequest(**value)


class TestSource:
    def test_stored_form(self):
        """What Treevox reads: only the fields that have a value."""
        request = _request(SPECIES, date="2026-08-28")
        source = CanopyLfmcSource(
            source_canopy_grid_id="canopy",
            source_canopy_grid_checksum="abc",
            date=request.date,
            lfmc=request.lfmc,
        )
        assert source.model_dump(mode="json", exclude_none=True) == {
            "name": "lfmc",
            "source_canopy_grid_id": "canopy",
            "source_canopy_grid_checksum": "abc",
            "date": "2026-08-28",
            "lfmc": {**SPECIES, "default": 100},
        }
