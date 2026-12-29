"""
Unit tests for the request-time modification column check
(``validate_modification_columns``).
"""

import pytest
from api.resources.inventories.modification_models import (
    InventoryAttribute,
    InventoryModification,
)
from api.resources.inventories.schema import (
    BASE_INVENTORY_COLUMNS,
    CHM_INVENTORY_COLUMNS,
    LIVE_FUEL_MOISTURE_COLUMN,
)
from api.resources.inventories.utils import validate_modification_columns
from fastapi import HTTPException

PIM_COLUMNS = {c.key for c in BASE_INVENTORY_COLUMNS}
CHM_COLUMNS = {c.key for c in CHM_INVENTORY_COLUMNS}

REMOVE = {"modifier": "remove"}
SET_DBH = {"attribute": "dbh", "modifier": "replace", "value": 20.0}
DBH_OVER_30 = {"attribute": "dbh", "operator": "gt", "value": 30}
HEIGHT_UNDER_5 = {"attribute": "height", "operator": "lt", "value": 5}
SET_MOISTURE = {"attribute": "live_fuel_moisture", "modifier": "replace", "value": 90}


def _rule(conditions, actions) -> InventoryModification:
    return InventoryModification(conditions=conditions, actions=actions)


def _rejection(rules, columns=CHM_COLUMNS) -> str:
    with pytest.raises(HTTPException) as exc:
        validate_modification_columns(rules, columns)
    assert exc.value.status_code == 422
    return exc.value.detail


class TestColumnsTheInventoryHas:
    def test_no_modifications_ok(self):
        validate_modification_columns([], CHM_COLUMNS)

    @pytest.mark.parametrize("attribute", list(InventoryAttribute))
    def test_pim_columns_satisfy_every_attribute(self, attribute):
        """All but `live_fuel_moisture`, which only the user can fill."""
        condition = {"attribute": attribute, "operator": "eq", "value": 1}
        columns = PIM_COLUMNS | {LIVE_FUEL_MOISTURE_COLUMN.key}
        validate_modification_columns([_rule(condition, REMOVE)], columns)

    def test_height_rules_on_chm_ok(self):
        validate_modification_columns(
            [
                _rule(HEIGHT_UNDER_5, REMOVE),
                _rule({"expression": "height > 40"}, REMOVE),
                _rule([], {"attribute": "height", "modifier": "multiply", "value": 2}),
            ],
            CHM_COLUMNS,
        )

    def test_spatial_condition_reads_no_listed_column(self):
        condition = {"source": "feature", "operator": "within", "feature_id": "f"}
        validate_modification_columns([_rule(condition, REMOVE)], CHM_COLUMNS)


class TestMissingColumnRejected:
    @pytest.mark.parametrize("operator", ["gt", "ne", "eq"])
    def test_attribute_condition(self, operator):
        """`ne` is the destructive one: a null is not equal to any value, so on
        an all-null column it selected every tree."""
        condition = {"attribute": "dbh", "operator": operator, "value": 90}
        assert "`dbh`" in _rejection([_rule(condition, REMOVE)])

    def test_expression_condition_names_every_missing_column(self):
        condition = {"expression": "dbh < 5 and height - crown_base_height < 1"}
        detail = _rejection([_rule(condition, REMOVE)])
        assert "`crown_base_height`, `dbh`" in detail
        assert "`height`" not in detail

    def test_one_missing_column_among_several_conditions(self):
        assert "`dbh`" in _rejection([_rule([HEIGHT_UNDER_5, DBH_OVER_30], REMOVE)])

    @pytest.mark.parametrize("modifier", ["multiply", "divide", "add", "subtract"])
    def test_arithmetic_action(self, modifier):
        action = {"attribute": "dbh", "modifier": modifier, "value": 2}
        assert "`dbh`" in _rejection([_rule(HEIGHT_UNDER_5, action)])

    def test_suggests_a_replace_only_where_it_is_possible(self):
        """`replace` can set `dbh`, but nothing can set `tree_id`."""
        by_id = {"attribute": "tree_id", "operator": "eq", "value": 1}
        assert "`replace`" in _rejection([_rule(DBH_OVER_30, REMOVE)], {"x"})
        assert "`replace`" not in _rejection([_rule(by_id, REMOVE)], {"x"})

    @pytest.mark.parametrize("operator", ["lt", "ne"])
    def test_live_fuel_moisture_condition(self, operator):
        """No inventory has the column until the user fills it (#870)."""
        condition = {
            "attribute": "live_fuel_moisture",
            "operator": operator,
            "value": 90,
        }
        detail = _rejection([_rule(condition, REMOVE)], PIM_COLUMNS)
        assert "`live_fuel_moisture`" in detail
        assert "`replace`" in detail

    def test_names_the_failing_rule(self):
        rules = [_rule(HEIGHT_UNDER_5, REMOVE), _rule(DBH_OVER_30, REMOVE)]
        assert "modifications[1]" in _rejection(rules)


class TestColumnSetByAReplaceAction:
    def test_replace_can_set_a_missing_column(self):
        validate_modification_columns([_rule([], SET_DBH)], CHM_COLUMNS)

    def test_later_rule_can_read_it(self):
        rules = [_rule([], SET_DBH), _rule(DBH_OVER_30, REMOVE)]
        validate_modification_columns(rules, CHM_COLUMNS)

    def test_later_rule_can_read_live_fuel_moisture(self):
        condition = {"attribute": "live_fuel_moisture", "operator": "lt", "value": 100}
        rules = [_rule(HEIGHT_UNDER_5, SET_MOISTURE), _rule(condition, REMOVE)]
        validate_modification_columns(rules, PIM_COLUMNS)

    def test_earlier_rule_cannot_read_it(self):
        rules = [_rule(DBH_OVER_30, REMOVE), _rule([], SET_DBH)]
        assert "modifications[0]" in _rejection(rules)

    def test_condition_of_the_same_rule_cannot_read_it(self):
        """A rule tests its conditions before it applies its actions."""
        assert "`dbh`" in _rejection([_rule(DBH_OVER_30, SET_DBH)])

    def test_later_action_of_the_same_rule_can_read_it(self):
        double = {"attribute": "dbh", "modifier": "multiply", "value": 2}
        validate_modification_columns([_rule([], [SET_DBH, double])], CHM_COLUMNS)
        assert "`dbh`" in _rejection([_rule([], [double, SET_DBH])])

    def test_the_inventory_columns_are_not_changed(self):
        columns = set(CHM_COLUMNS)
        validate_modification_columns([_rule([], SET_DBH)], columns)
        assert columns == CHM_COLUMNS
