"""
Unit tests for inventory modification schemas.

Tests InventoryModificationCondition, InventoryExpressionCondition,
InventoryModificationAction, RemoveAction, and InventoryModification.
"""

import pytest
from api.resources.inventories.modification_models import (
    ATTRIBUTE_UNITS,
    MAX_LIVE_FUEL_MOISTURE,
    InventoryAttribute,
    InventoryExpressionCondition,
    InventoryFeatureSpatialCondition,
    InventoryGeometrySpatialCondition,
    InventoryModification,
    InventoryModificationAction,
    InventoryModificationCondition,
    RemoveAction,
)
from api.resources.inventories.modifications.schema import ApplyModificationsRequest
from api.resources.inventories.tree.chm.schema import CreateChmInventoryRequest
from api.resources.inventories.tree.pim.fusion.chm.schema import (
    CreatePimChmFusionInventoryRequest,
)
from api.resources.inventories.tree.pim.schema import CreatePimInventoryRequest
from pydantic import ValidationError


class TestInventoryAttribute:
    def test_all_values(self):
        assert InventoryAttribute.dbh == "dbh"
        assert InventoryAttribute.height == "height"
        assert InventoryAttribute.crown_base_height == "crown_base_height"
        assert "crown_ratio" not in set(InventoryAttribute)
        assert InventoryAttribute.fia_species_code == "fia_species_code"
        assert InventoryAttribute.live_fuel_moisture == "live_fuel_moisture"

    def test_attribute_units_keys_match(self):
        for attr in InventoryAttribute:
            assert attr.value in ATTRIBUTE_UNITS


class TestInventoryModificationCondition:
    def test_basic_condition(self):
        cond = InventoryModificationCondition(attribute="dbh", operator="lt", value=5.0)
        assert cond.attribute == "dbh"
        assert cond.operator == "lt"
        assert cond.value == 5.0
        assert cond.unit is None

    def test_condition_with_unit(self):
        cond = InventoryModificationCondition(
            attribute="dbh", operator="lt", value=1.0, unit="in"
        )
        assert cond.unit == "in"

    def test_condition_with_list_value(self):
        cond = InventoryModificationCondition(
            attribute="fia_species_code", operator="eq", value=[93, 15]
        )
        assert cond.value == [93, 15]

    def test_species_only_eq_ne(self):
        # eq should work
        InventoryModificationCondition(
            attribute="fia_species_code", operator="eq", value=93
        )
        # ne should work
        InventoryModificationCondition(
            attribute="fia_species_code", operator="ne", value=93
        )
        # gt should fail
        with pytest.raises(ValidationError, match="fia_species_code"):
            InventoryModificationCondition(
                attribute="fia_species_code", operator="gt", value=93
            )

    def test_species_lt_rejected(self):
        with pytest.raises(ValidationError):
            InventoryModificationCondition(
                attribute="fia_species_code", operator="lt", value=93
            )

    def test_incompatible_unit_rejected(self):
        with pytest.raises(ValidationError, match="not compatible"):
            InventoryModificationCondition(
                attribute="dbh", operator="lt", value=5.0, unit="kg"
            )

    def test_unknown_unit_rejected(self):
        with pytest.raises(ValidationError, match="Unknown unit"):
            InventoryModificationCondition(
                attribute="dbh", operator="lt", value=5.0, unit="fathoms_of_nonsense"
            )

    def test_unit_on_species_rejected(self):
        with pytest.raises(ValidationError, match="not supported"):
            InventoryModificationCondition(
                attribute="fia_species_code", operator="eq", value=93, unit="cm"
            )

    def test_height_with_feet(self):
        cond = InventoryModificationCondition(
            attribute="height", operator="gt", value=65, unit="ft"
        )
        assert cond.unit == "ft"

    def test_list_value_with_gt_rejected(self):
        with pytest.raises(ValidationError, match="List values"):
            InventoryModificationCondition(
                attribute="dbh", operator="gt", value=[5.0, 10.0]
            )

    def test_list_value_with_lt_rejected(self):
        with pytest.raises(ValidationError, match="List values"):
            InventoryModificationCondition(
                attribute="dbh", operator="lt", value=[5.0, 10.0]
            )

    def test_list_value_with_eq_allowed(self):
        cond = InventoryModificationCondition(
            attribute="dbh", operator="eq", value=[5.0, 10.0]
        )
        assert cond.value == [5.0, 10.0]

    def test_list_value_with_ne_allowed(self):
        cond = InventoryModificationCondition(
            attribute="dbh", operator="ne", value=[5.0, 10.0]
        )
        assert cond.value == [5.0, 10.0]

    @pytest.mark.parametrize("attribute", InventoryAttribute)
    @pytest.mark.parametrize(
        "value",
        ["122", ["122"], [122, "202"], True],
        ids=["text", "text_in_list", "text_after_number", "boolean"],
    )
    def test_value_that_is_not_a_number_rejected(self, attribute, value):
        """Every attribute is a number. Text is an error: it is not stored as
        text and not converted to a number (#882)."""
        with pytest.raises(ValidationError, match="valid number"):
            InventoryModificationCondition(
                attribute=attribute, operator="ne", value=value
            )

    @pytest.mark.parametrize("value", [122, 122.0, 20.5, [122, 202], [5, 10.5]])
    def test_number_value_kept_as_sent(self, value):
        """An integer stays an integer and a float stays a float."""
        cond = InventoryModificationCondition(
            attribute="dbh", operator="eq", value=value
        )
        assert repr(cond.value) == repr(value)


class TestInventoryExpressionCondition:
    def test_valid_expression(self):
        cond = InventoryExpressionCondition(expression="dbh < 5 and height < 2")
        assert cond.expression == "dbh < 5 and height < 2"

    def test_expression_with_math(self):
        InventoryExpressionCondition(expression="height - crown_base_height < 1.0")

    def test_crown_ratio_rejected_listing_crown_base_height(self):
        with pytest.raises(ValidationError) as exc:
            InventoryExpressionCondition(expression="height * crown_ratio < 1.0")
        assert "disallowed name 'crown_ratio'" in str(exc.value)
        assert "crown_base_height" in str(exc.value)

    def test_expression_with_division(self):
        InventoryExpressionCondition(expression="height / dbh > 100")

    def test_disallowed_name(self):
        with pytest.raises(ValidationError, match="disallowed name"):
            InventoryExpressionCondition(expression="fia_species_code == 93")

    def test_function_call_rejected(self):
        with pytest.raises(ValidationError, match="Function calls"):
            InventoryExpressionCondition(expression="abs(dbh) < 5")

    def test_invalid_syntax(self):
        with pytest.raises(ValidationError, match="Invalid expression"):
            InventoryExpressionCondition(expression="dbh <><> 5")

    def test_x_y_not_allowed(self):
        with pytest.raises(ValidationError, match="disallowed name"):
            InventoryExpressionCondition(expression="x > 0")

    def test_attribute_access_rejected(self):
        with pytest.raises(ValidationError, match="Attribute access"):
            InventoryExpressionCondition(expression="dbh.__class__")

    @pytest.mark.parametrize(
        "expression",
        [
            'dbh != "20"',
            'dbh != ["20"]',
            'dbh not in [20, "30"]',
            'dbh > 5 and height < "2"',
            '"a" != "b"',
            "dbh != True",
            "dbh != None",
        ],
    )
    def test_value_that_is_not_a_number_rejected(self, expression):
        """A number is never equal to text, so `!=` would match every tree (#882)."""
        with pytest.raises(ValidationError, match="must be numbers"):
            InventoryExpressionCondition(expression=expression)

    @pytest.mark.parametrize(
        "expression", ["dbh != -20", "dbh in [5, 10.5]", "dbh > 1e1", "2 < dbh < 5"]
    )
    def test_number_values_accepted(self, expression):
        cond = InventoryExpressionCondition(expression=expression)
        assert cond.expression == expression


class TestInventoryModificationAction:
    def test_basic_action(self):
        action = InventoryModificationAction(
            attribute="height", modifier="multiply", value=0.9
        )
        assert action.attribute == "height"
        assert action.modifier == "multiply"
        assert action.value == 0.9
        assert action.unit is None

    def test_action_with_unit(self):
        action = InventoryModificationAction(
            attribute="dbh", modifier="add", value=1.0, unit="in"
        )
        assert action.unit == "in"

    def test_all_modifiers(self):
        for modifier in ["multiply", "divide", "add", "subtract", "replace"]:
            InventoryModificationAction(
                attribute="height", modifier=modifier, value=1.0
            )

    def test_incompatible_unit_rejected(self):
        with pytest.raises(ValidationError, match="not compatible"):
            InventoryModificationAction(
                attribute="height", modifier="replace", value=5.0, unit="kg"
            )

    def test_divide_by_zero_rejected(self):
        with pytest.raises(ValidationError, match="divide by zero"):
            InventoryModificationAction(attribute="height", modifier="divide", value=0)

    def test_divide_by_nonzero_allowed(self):
        action = InventoryModificationAction(
            attribute="height", modifier="divide", value=2.0
        )
        assert action.value == 2.0

    @pytest.mark.parametrize("attribute", ["dbh", "height", "fia_species_code"])
    @pytest.mark.parametrize("value", ["122", "PSME"])
    def test_text_value_rejected(self, attribute, value):
        """Every attribute is a number, so the job could not store the text."""
        with pytest.raises(ValidationError, match="must be a number"):
            InventoryModificationAction(
                attribute=attribute, modifier="replace", value=value
            )

    def test_fractional_species_code_rejected(self):
        with pytest.raises(ValidationError, match="whole number"):
            InventoryModificationAction(
                attribute="fia_species_code", modifier="replace", value=122.5
            )

    @pytest.mark.parametrize("value", [2**63, 1e19, -1e19, 10**400])
    def test_species_code_too_large_to_store_rejected(self, value):
        """The column stores 64-bit integers."""
        with pytest.raises(ValidationError, match="too large"):
            InventoryModificationAction(
                attribute="fia_species_code", modifier="replace", value=value
            )

    @pytest.mark.parametrize("value", [122, 122.0])
    def test_whole_species_code_accepted(self, value):
        action = InventoryModificationAction(
            attribute="fia_species_code", modifier="replace", value=value
        )
        assert action.value == 122


class TestRemoveAction:
    def test_default_modifier(self):
        action = RemoveAction()
        assert action.modifier == "remove"

    def test_serialization(self):
        action = RemoveAction()
        assert action.model_dump() == {"modifier": "remove"}


class TestInventoryModification:
    def test_basic_remove(self):
        mod = InventoryModification(
            conditions={"attribute": "dbh", "operator": "lt", "value": 2.54},
            actions={"modifier": "remove"},
        )
        assert len(mod.conditions) == 1
        assert len(mod.actions) == 1

    def test_single_condition_wrapped(self):
        """Single condition dict should be auto-wrapped in a list."""
        mod = InventoryModification(
            conditions={"attribute": "dbh", "operator": "lt", "value": 5.0},
            actions={"modifier": "remove"},
        )
        assert isinstance(mod.conditions, list)
        assert len(mod.conditions) == 1

    def test_single_action_wrapped(self):
        """Single action dict should be auto-wrapped in a list."""
        mod = InventoryModification(
            conditions=[{"attribute": "dbh", "operator": "gt", "value": 50}],
            actions={"attribute": "height", "modifier": "multiply", "value": 0.9},
        )
        assert isinstance(mod.actions, list)
        assert len(mod.actions) == 1

    def test_multiple_conditions(self):
        mod = InventoryModification(
            conditions=[
                {"attribute": "fia_species_code", "operator": "eq", "value": 202},
                {"attribute": "dbh", "operator": "lt", "value": 5.0},
            ],
            actions={"modifier": "remove"},
        )
        assert len(mod.conditions) == 2

    def test_expression_condition(self):
        mod = InventoryModification(
            conditions={"expression": "dbh < 5 and height < 2"},
            actions={"modifier": "remove"},
        )
        assert isinstance(mod.conditions[0], InventoryExpressionCondition)

    def test_mixed_conditions(self):
        mod = InventoryModification(
            conditions=[
                {"attribute": "dbh", "operator": "gt", "value": 10},
                {"expression": "height / dbh > 50"},
            ],
            actions={"modifier": "remove"},
        )
        assert isinstance(mod.conditions[0], InventoryModificationCondition)
        assert isinstance(mod.conditions[1], InventoryExpressionCondition)

    def test_remove_must_be_sole_action(self):
        with pytest.raises(ValidationError, match="sole action"):
            InventoryModification(
                conditions={"attribute": "dbh", "operator": "lt", "value": 5.0},
                actions=[
                    {"modifier": "remove"},
                    {"attribute": "height", "modifier": "multiply", "value": 0.9},
                ],
            )

    def test_empty_conditions_accepted_whole_inventory(self):
        """No conditions is valid — the actions apply to the whole inventory."""
        mod = InventoryModification(
            conditions=[],
            actions={"modifier": "remove"},
        )
        assert mod.conditions == []

    def test_conditions_default_to_empty(self):
        """conditions may be omitted entirely and default to an empty list."""
        mod = InventoryModification(
            actions={"attribute": "height", "modifier": "multiply", "value": 0.9},
        )
        assert mod.conditions == []

    def test_empty_actions_rejected(self):
        with pytest.raises(ValidationError):
            InventoryModification(
                conditions={"attribute": "dbh", "operator": "lt", "value": 5.0},
                actions=[],
            )

    def test_model_dump_roundtrip(self):
        mod = InventoryModification(
            conditions={"attribute": "dbh", "operator": "lt", "value": 2.54},
            actions={"modifier": "remove"},
        )
        data = mod.model_dump()
        assert data["conditions"][0]["attribute"] == "dbh"
        assert data["actions"][0]["modifier"] == "remove"
        # Can reconstruct from dump
        InventoryModification(**data)


class TestApplyModificationsRequest:
    def test_basic_request(self):
        req = ApplyModificationsRequest(
            modifications=[
                {
                    "conditions": {"attribute": "dbh", "operator": "lt", "value": 5.0},
                    "actions": {"modifier": "remove"},
                }
            ]
        )
        assert len(req.modifications) == 1

    def test_empty_modifications_rejected(self):
        with pytest.raises(ValidationError):
            ApplyModificationsRequest(modifications=[])

    def test_metadata_fields_not_part_of_schema(self):
        """The in-place request carries only modifications — metadata edits go
        through PATCH, so name/description/tags are not request fields."""
        req = ApplyModificationsRequest(
            name="Modified trees",
            description="Removed small trees",
            tags=["modified"],
            modifications=[
                {
                    "conditions": {"attribute": "dbh", "operator": "lt", "value": 5.0},
                    "actions": {"modifier": "remove"},
                }
            ],
        )
        assert not hasattr(req, "name")
        assert not hasattr(req, "tags")


# =============================================================================
# InventoryGeometrySpatialCondition Tests
# =============================================================================


SAMPLE_POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [[-120.0, 38.0], [-119.0, 38.0], [-119.0, 39.0], [-120.0, 39.0], [-120.0, 38.0]]
    ],
}


class TestInventoryGeometrySpatialCondition:
    def test_minimal_valid(self):
        cond = InventoryGeometrySpatialCondition(
            source="geometry", operator="within", geometry=SAMPLE_POLYGON
        )
        assert cond.source == "geometry"
        assert cond.operator == "within"
        assert cond.geometry == SAMPLE_POLYGON
        assert cond.crs is None
        assert cond.buffer_m is None

    def test_source_required(self):
        with pytest.raises(ValidationError):
            InventoryGeometrySpatialCondition(
                operator="within", geometry=SAMPLE_POLYGON
            )

    def test_geometry_required(self):
        with pytest.raises(ValidationError):
            InventoryGeometrySpatialCondition(source="geometry", operator="within")

    def test_operator_required(self):
        with pytest.raises(ValidationError):
            InventoryGeometrySpatialCondition(
                source="geometry", geometry=SAMPLE_POLYGON
            )

    def test_buffer_m_accepts_zero(self):
        cond = InventoryGeometrySpatialCondition(
            source="geometry",
            operator="within",
            geometry=SAMPLE_POLYGON,
            buffer_m=0,
        )
        assert cond.buffer_m == 0

    def test_buffer_m_rejects_negative(self):
        with pytest.raises(ValidationError):
            InventoryGeometrySpatialCondition(
                source="geometry",
                operator="within",
                geometry=SAMPLE_POLYGON,
                buffer_m=-1.0,
            )


# =============================================================================
# InventoryFeatureSpatialCondition Tests
# =============================================================================


class TestInventoryFeatureSpatialCondition:
    def test_minimal_valid(self):
        cond = InventoryFeatureSpatialCondition(
            source="feature", operator="within", feature_id="feat_road_abc"
        )
        assert cond.source == "feature"
        assert cond.operator == "within"
        assert cond.feature_id == "feat_road_abc"
        assert cond.buffer_m is None

    def test_source_required(self):
        with pytest.raises(ValidationError):
            InventoryFeatureSpatialCondition(
                operator="within", feature_id="feat_road_abc"
            )

    def test_feature_id_required(self):
        with pytest.raises(ValidationError):
            InventoryFeatureSpatialCondition(source="feature", operator="within")

    def test_operator_required(self):
        with pytest.raises(ValidationError):
            InventoryFeatureSpatialCondition(
                source="feature", feature_id="feat_road_abc"
            )

    def test_buffer_m_accepts_positive(self):
        cond = InventoryFeatureSpatialCondition(
            source="feature",
            operator="within",
            feature_id="feat_water_xyz",
            buffer_m=5.0,
        )
        assert cond.buffer_m == 5.0

    def test_buffer_m_rejects_negative(self):
        with pytest.raises(ValidationError):
            InventoryFeatureSpatialCondition(
                source="feature",
                operator="within",
                feature_id="feat_road_abc",
                buffer_m=-2.5,
            )

    def test_no_target_field(self):
        """Inventory spatial conditions have no `target` field since trees are
        points."""
        cond = InventoryFeatureSpatialCondition(
            source="feature", operator="within", feature_id="feat_road_abc"
        )
        assert not hasattr(cond, "target")


# =============================================================================
# Spatial condition dispatch via InventoryModification
# =============================================================================


class TestInventorySpatialConditionDispatch:
    def test_feature_variant_via_source(self):
        mod = InventoryModification(
            conditions=[
                {
                    "source": "feature",
                    "operator": "within",
                    "feature_id": "feat_water_xyz",
                    "buffer_m": 5,
                }
            ],
            actions=[{"modifier": "remove"}],
        )
        cond = mod.conditions[0]
        assert isinstance(cond, InventoryFeatureSpatialCondition)
        assert cond.feature_id == "feat_water_xyz"
        assert cond.buffer_m == 5

    def test_geometry_variant_via_source(self):
        mod = InventoryModification(
            conditions=[
                {
                    "source": "geometry",
                    "operator": "within",
                    "geometry": SAMPLE_POLYGON,
                }
            ],
            actions=[{"modifier": "remove"}],
        )
        assert isinstance(mod.conditions[0], InventoryGeometrySpatialCondition)

    def test_spatial_with_attribute_condition_compound(self):
        """A spatial condition + an attribute condition can coexist in the
        same modification (AND semantics)."""
        mod = InventoryModification(
            conditions=[
                {
                    "source": "feature",
                    "operator": "within",
                    "feature_id": "feat_road_abc",
                    "buffer_m": 4,
                },
                {"attribute": "dbh", "operator": "gt", "value": 30},
            ],
            actions=[{"modifier": "remove"}],
        )
        assert len(mod.conditions) == 2
        assert isinstance(mod.conditions[0], InventoryFeatureSpatialCondition)
        assert isinstance(mod.conditions[1], InventoryModificationCondition)

    def test_spatial_with_remove_action(self):
        """RemoveAction can pair with a spatial condition."""
        mod = InventoryModification(
            conditions=[
                {
                    "source": "feature",
                    "operator": "within",
                    "feature_id": "feat_water_xyz",
                    "buffer_m": 5,
                }
            ],
            actions=[{"modifier": "remove"}],
        )
        assert isinstance(mod.actions[0], RemoveAction)

    def test_round_trip_via_model_dump(self):
        mod = InventoryModification(
            conditions=[
                {
                    "source": "feature",
                    "operator": "within",
                    "feature_id": "feat_road_abc",
                    "buffer_m": 3,
                }
            ],
            actions=[{"modifier": "remove"}],
        )
        data = mod.model_dump()
        assert data["conditions"][0]["source"] == "feature"
        assert data["conditions"][0]["feature_id"] == "feat_road_abc"
        reparsed = InventoryModification.model_validate(data)
        assert isinstance(reparsed.conditions[0], InventoryFeatureSpatialCondition)


class TestTreeIdAttribute:
    """tree_id selects trees by ID in conditions only (#611)."""

    def test_list_eq_condition(self):
        cond = InventoryModificationCondition(
            attribute="tree_id", operator="eq", value=[12, 57, 301]
        )
        assert cond.attribute == InventoryAttribute.tree_id
        assert cond.value == [12, 57, 301]

    @pytest.mark.parametrize("operator", ["eq", "ne"])
    def test_eq_ne_accepted(self, operator):
        InventoryModificationCondition(attribute="tree_id", operator=operator, value=7)

    @pytest.mark.parametrize("operator", ["gt", "lt", "ge", "le"])
    def test_ordering_operators_rejected(self, operator):
        with pytest.raises(ValidationError, match="only supports 'eq' and 'ne'"):
            InventoryModificationCondition(
                attribute="tree_id", operator=operator, value=7
            )

    @pytest.mark.parametrize(
        "value",
        [1.5, [1, 2.5], -1, 0, [1, 2_147_483_648]],
        ids=["float", "list_float", "negative", "zero", "over_int32"],
    )
    def test_out_of_range_values_rejected(self, value):
        with pytest.raises(ValidationError, match="tree_id values"):
            InventoryModificationCondition(
                attribute="tree_id", operator="eq", value=value
            )

    def test_bounds_accepted(self):
        InventoryModificationCondition(
            attribute="tree_id", operator="eq", value=[1, 2_147_483_647]
        )

    def test_unit_rejected(self):
        with pytest.raises(ValidationError, match="not supported"):
            InventoryModificationCondition(
                attribute="tree_id", operator="eq", value=1, unit="m"
            )

    def test_not_allowed_in_expressions(self):
        with pytest.raises(ValidationError, match="disallowed name 'tree_id'"):
            InventoryExpressionCondition(expression="tree_id == 3")

    @pytest.mark.parametrize("modifier", ["replace", "add", "multiply"])
    def test_actions_cannot_change_tree_id(self, modifier):
        with pytest.raises(ValidationError, match="tree_id cannot be modified"):
            InventoryModificationAction(attribute="tree_id", modifier=modifier, value=1)

    def test_remove_by_tree_id_rule(self):
        mod = InventoryModification(
            conditions={"attribute": "tree_id", "operator": "eq", "value": [1, 2]},
            actions={"modifier": "remove"},
        )
        assert isinstance(mod.actions[0], RemoveAction)


class TestCrownBaseHeight:
    def test_condition_with_length_unit(self):
        cond = InventoryModificationCondition(
            attribute="crown_base_height", operator="lt", value=6, unit="ft"
        )
        assert cond.attribute == InventoryAttribute.crown_base_height
        assert ATTRIBUTE_UNITS["crown_base_height"] == "m"

    def test_action(self):
        action = InventoryModificationAction(
            attribute="crown_base_height", modifier="add", value=1.5
        )
        assert action.attribute == InventoryAttribute.crown_base_height

    def test_dimensionless_unit_rejected(self):
        with pytest.raises(ValidationError, match="not compatible"):
            InventoryModificationCondition(
                attribute="crown_base_height",
                operator="lt",
                value=0.5,
                unit="dimensionless",
            )

    def test_request_accepts_crown_base_height(self):
        req = ApplyModificationsRequest(
            modifications=[
                {
                    "conditions": [
                        {
                            "attribute": "crown_base_height",
                            "operator": "lt",
                            "value": 2,
                        },
                        {"expression": "height - crown_base_height < 1.0"},
                    ],
                    "actions": {
                        "attribute": "crown_base_height",
                        "modifier": "replace",
                        "value": 2,
                    },
                }
            ]
        )
        assert len(req.modifications) == 1


CROWN_RATIO_MODIFICATIONS = {
    "attribute_condition": {
        "conditions": {"attribute": "crown_ratio", "operator": "lt", "value": 0.2},
        "actions": {"modifier": "remove"},
    },
    "action": {
        "actions": {"attribute": "crown_ratio", "modifier": "multiply", "value": 0.9},
    },
    "expression": {
        "conditions": {"expression": "height * crown_ratio < 1.0"},
        "actions": {"modifier": "remove"},
    },
}

REQUEST_BUILDERS = {
    "apply": lambda mods: ApplyModificationsRequest(modifications=mods),
    "pim": lambda mods: CreatePimInventoryRequest(
        source_pim_grid_id="pim123", modifications=mods
    ),
    "chm": lambda mods: CreateChmInventoryRequest(
        source_chm_grid_id="chm123", modifications=mods
    ),
    "pim_chm_fusion": lambda mods: CreatePimChmFusionInventoryRequest(
        source_pim_grid_id="pim123", source_chm_grid_id="chm123", modifications=mods
    ),
}


class TestCrownRatioNotAnAttribute:
    @pytest.mark.parametrize("request_name", REQUEST_BUILDERS)
    @pytest.mark.parametrize("case", CROWN_RATIO_MODIFICATIONS)
    def test_requests_reject_crown_ratio(self, request_name, case):
        """The error names crown_ratio's input and lists crown_base_height."""
        mods = [CROWN_RATIO_MODIFICATIONS[case]]
        with pytest.raises(ValidationError) as exc:
            REQUEST_BUILDERS[request_name](mods)
        message = str(exc.value)
        assert "crown_ratio" in message
        assert "crown_base_height" in message


class TestTextConditionValue:
    @pytest.mark.parametrize("request_name", REQUEST_BUILDERS)
    @pytest.mark.parametrize("value", ["122", ["122"]], ids=["text", "text_in_list"])
    def test_requests_reject_text(self, request_name, value):
        """Every request that takes modifications rejects text (#882)."""
        mods = [
            {
                "conditions": {
                    "attribute": "fia_species_code",
                    "operator": "ne",
                    "value": value,
                },
                "actions": {"modifier": "remove"},
            }
        ]
        with pytest.raises(ValidationError, match="valid number"):
            REQUEST_BUILDERS[request_name](mods)

    @pytest.mark.parametrize("request_name", REQUEST_BUILDERS)
    def test_requests_reject_text_in_an_expression(self, request_name):
        mods = [
            {
                "conditions": {"expression": 'dbh != "20"'},
                "actions": {"modifier": "remove"},
            }
        ]
        with pytest.raises(ValidationError, match="must be numbers"):
            REQUEST_BUILDERS[request_name](mods)


class TestSpeciesCodeActions:
    """A species code is a label, so `replace` is the only change allowed (#883)."""

    @pytest.mark.parametrize("request_name", REQUEST_BUILDERS)
    @pytest.mark.parametrize("modifier", ["add", "subtract", "multiply", "divide"])
    def test_requests_reject_math(self, request_name, modifier):
        """The error says what to do instead."""
        action = {"attribute": "fia_species_code", "modifier": modifier, "value": 2}
        with pytest.raises(ValidationError, match="Use 'replace' to set a new code"):
            REQUEST_BUILDERS[request_name]([{"actions": action}])

    def test_replace_accepted(self):
        action = InventoryModificationAction(
            attribute="fia_species_code", modifier="replace", value=202
        )
        assert action.modifier == "replace"
        assert action.value == 202


class TestLiveFuelMoisture:
    """Edits set `live_fuel_moisture` to a value above 0, and nothing else (#870)."""

    @pytest.mark.parametrize("request_name", REQUEST_BUILDERS)
    @pytest.mark.parametrize("value", [90, 87.5, 250, MAX_LIVE_FUEL_MOISTURE])
    def test_replace_accepted(self, request_name, value):
        action = {
            "attribute": "live_fuel_moisture",
            "modifier": "replace",
            "value": value,
        }
        request = REQUEST_BUILDERS[request_name]([{"actions": action}])
        assert request.modifications[0].actions[0].value == value

    @pytest.mark.parametrize("request_name", REQUEST_BUILDERS)
    @pytest.mark.parametrize("modifier", ["add", "subtract", "multiply", "divide"])
    def test_other_modifiers_rejected(self, request_name, modifier):
        action = {"attribute": "live_fuel_moisture", "modifier": modifier, "value": 2}
        with pytest.raises(ValidationError, match="supports only 'replace'"):
            REQUEST_BUILDERS[request_name]([{"actions": action}])

    @pytest.mark.parametrize(
        "value",
        [0, -5, 1e39, 10**400, float("inf"), float("nan")],
        ids=["zero", "negative", "over_float32", "huge_integer", "infinity", "nan"],
    )
    def test_value_out_of_range_rejected(self, value):
        """Grids store moisture as 32-bit floats, where 1e39 is infinity."""
        with pytest.raises(ValidationError, match="live_fuel_moisture must be above 0"):
            InventoryModificationAction(
                attribute="live_fuel_moisture", modifier="replace", value=value
            )

    def test_text_rejected(self):
        with pytest.raises(ValidationError, match="must be a number"):
            InventoryModificationAction(
                attribute="live_fuel_moisture", modifier="replace", value="90"
            )

    def test_unit_rejected(self):
        """The value is always in percent."""
        with pytest.raises(ValidationError, match="not supported"):
            InventoryModificationAction(
                attribute="live_fuel_moisture", modifier="replace", value=90, unit="%"
            )
        with pytest.raises(ValidationError, match="not supported"):
            InventoryModificationCondition(
                attribute="live_fuel_moisture", operator="lt", value=90, unit="%"
            )

    @pytest.mark.parametrize("operator", ["eq", "ne", "gt", "lt", "ge", "le"])
    def test_condition_accepted(self, operator):
        condition = InventoryModificationCondition(
            attribute="live_fuel_moisture", operator=operator, value=90
        )
        assert condition.value == 90

    def test_not_allowed_in_expressions(self):
        with pytest.raises(ValidationError, match="disallowed name"):
            InventoryExpressionCondition(expression="live_fuel_moisture < 90")
