"""
api/v2/resources/inventories/modifications.py

Modification schemas for tree inventories.

Provides condition/action models for filtering and modifying tree attributes
(dbh, height, crown_base_height, fia_species_code, live_fuel_moisture; tree_id in
conditions only).
Supports optional unit conversion via pint for conditions and actions.
"""

import ast
from enum import StrEnum
from typing import Annotated, Literal

import pint
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)

from api.resources.input_requirements import feature, input_requirements
from api.resources.modifications import Modifier, Operator, SpatialOperator

ureg = pint.UnitRegistry()


class InventoryAttribute(StrEnum):
    """Attributes available for inventory modifications."""

    dbh = "dbh"
    height = "height"
    crown_base_height = "crown_base_height"
    fia_species_code = "fia_species_code"
    tree_id = "tree_id"
    live_fuel_moisture = "live_fuel_moisture"


# Native units for each attribute (used for pint dimensional compatibility checks)
ATTRIBUTE_UNITS = {
    "dbh": "cm",
    "height": "m",
    "crown_base_height": "m",
    "fia_species_code": None,
    "tree_id": None,
    "live_fuel_moisture": None,
}

# Attributes allowed in expressions (excludes categorical fia_species_code, tree_id)
EXPRESSION_ALLOWED_NAMES = {"dbh", "height", "crown_base_height"}

# Categorical attributes: conditions support only eq/ne.
EQUALITY_ONLY_ATTRIBUTES = {
    InventoryAttribute.fia_species_code,
    InventoryAttribute.tree_id,
}

# tree_id range: 1 … the int32 maximum (the voxel `tree_id` band uses 0 as nodata).
MAX_TREE_ID = 2_147_483_647

# Species codes are stored as 64-bit integers.
MAX_SPECIES_CODE = 2**63 - 1

# In percent. The minimum rejects a fraction such as 0.9, meant as 90 %.
MIN_LIVE_FUEL_MOISTURE = 10
MAX_LIVE_FUEL_MOISTURE = 1000


class InventoryModificationCondition(BaseModel):
    """Condition that checks a tree attribute against a value.

    Optionally specify a unit (e.g., "in", "ft") to convert the value
    to the attribute's native unit before comparison.
    """

    attribute: InventoryAttribute = Field(
        ...,
        description=(
            "The tree attribute to test. `fia_species_code` and `tree_id` support "
            "only `eq`/`ne`. `tree_id` selects individual trees by their "
            "inventory ID."
        ),
    )
    operator: Operator = Field(
        ...,
        description=(
            "The comparison operator that tests the attribute against `value` "
            "(e.g. `le` selects trees where attribute ≤ value). A tree with no "
            "value for the attribute never matches, also with `ne`. Conditions "
            "only select trees; they do not change data."
        ),
    )
    value: StrictInt | StrictFloat | list[StrictInt | StrictFloat] = Field(
        ...,
        description=(
            "The value(s) to compare against. A list with `eq` matches any of "
            "its values; with `ne`, none of them."
        ),
    )
    unit: str | None = Field(
        default=None,
        description="Optional pint-compatible unit for the value (e.g., 'in', 'ft', 'mm'). "
        "Converted to the attribute's native unit before comparison.",
    )

    @field_validator("operator")
    @classmethod
    def validate_species_operator(cls, v, info):
        """fia_species_code and tree_id only support eq/ne operators."""
        attribute = info.data.get("attribute")
        if attribute in EQUALITY_ONLY_ATTRIBUTES and v not in (
            Operator.eq,
            Operator.ne,
        ):
            raise ValueError(
                f"{attribute} only supports 'eq' and 'ne' operators, got '{v}'"
            )
        return v

    @model_validator(mode="after")
    def validate_tree_id_value(self):
        """tree_id values are integers in 1 … 2,147,483,647."""
        if self.attribute != InventoryAttribute.tree_id:
            return self
        values = self.value if isinstance(self.value, list) else [self.value]
        for v in values:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"tree_id values must be integers, got {v!r}")
            if not 1 <= v <= MAX_TREE_ID:
                raise ValueError(
                    f"tree_id values must be in 1 … {MAX_TREE_ID}, got {v}"
                )
        return self

    @model_validator(mode="after")
    def validate_list_value_operators(self):
        """List values are only allowed with eq/ne operators."""
        if isinstance(self.value, list) and self.operator not in (
            Operator.eq,
            Operator.ne,
        ):
            raise ValueError(
                f"List values are only supported with 'eq' and 'ne' operators, "
                f"got '{self.operator}'"
            )
        return self

    @model_validator(mode="after")
    def validate_unit_compatibility(self):
        """If unit is provided, verify pint can parse it and it's dimensionally
        compatible with the attribute's native unit."""
        if self.unit is None:
            return self

        native = ATTRIBUTE_UNITS.get(self.attribute)
        if native is None:
            raise ValueError(f"Unit conversion is not supported for '{self.attribute}'")

        try:
            user_unit = ureg.parse_expression(self.unit)
        except pint.UndefinedUnitError:
            raise ValueError(f"Unknown unit: '{self.unit}'")

        if native == "dimensionless":
            if not user_unit.dimensionless:
                raise ValueError(
                    f"Unit '{self.unit}' is not dimensionless, "
                    f"but '{self.attribute}' is dimensionless"
                )
        else:
            native_unit = ureg.parse_expression(native)
            if not user_unit.is_compatible_with(native_unit):
                raise ValueError(
                    f"Unit '{self.unit}' is not compatible with "
                    f"native unit '{native}' for attribute '{self.attribute}'"
                )

        return self


class InventoryExpressionCondition(BaseModel):
    """Boolean expression condition evaluated against tree attributes.

    Expressions use native units (cm, m). No unit field
    is provided — convert values in the expression yourself. A tree with no
    value for an attribute that the expression uses never matches.

    Example: "dbh < 5 and height < 2"
    """

    expression: str = Field(
        ..., description="Boolean expression using dbh, height, crown_base_height"
    )

    @field_validator("expression")
    @classmethod
    def validate_expression_ast(cls, v):
        """Validate expression only uses allowed names and numbers, no function
        calls, and no attribute access."""
        try:
            tree = ast.parse(v, mode="eval")
        except SyntaxError:
            raise ValueError(f"Invalid expression syntax: '{v}'")

        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id not in EXPRESSION_ALLOWED_NAMES:
                    raise ValueError(
                        f"Expression contains disallowed name '{node.id}'. "
                        f"Allowed: {sorted(EXPRESSION_ALLOWED_NAMES)}"
                    )
            if isinstance(node, ast.Call):
                raise ValueError("Function calls are not allowed in expressions")
            if isinstance(node, ast.Attribute):
                raise ValueError("Attribute access is not allowed in expressions")
            # bool is a subclass of int, so compare the exact type.
            if isinstance(node, ast.Constant) and type(node.value) not in (int, float):
                raise ValueError(
                    f"Expression values must be numbers, got {node.value!r}"
                )

        return v


class InventoryModificationAction(BaseModel):
    """Action that modifies a tree attribute value.

    Optionally specify a unit to convert the value to the attribute's
    native unit before applying the modifier.
    """

    attribute: InventoryAttribute = Field(
        ...,
        description=(
            "The tree attribute to change. `fia_species_code` and "
            "`live_fuel_moisture` support only `replace`. `tree_id` cannot be "
            "changed."
        ),
    )
    modifier: Modifier = Field(
        ...,
        description=(
            "How the action changes the selected attribute: `add`, `subtract`, "
            "`multiply`, `divide` (arithmetic against `value`), or `replace` "
            "(overwrite with `value`). To drop matching trees entirely, use a "
            "remove action instead."
        ),
    )
    value: int | float | str = Field(
        ...,
        description=(
            "The value to use with the modifier. Must be a number: a whole "
            "number for `fia_species_code`, and a percent from 10 to 1000 for "
            "`live_fuel_moisture`."
        ),
    )
    unit: str | None = Field(
        default=None,
        description="Optional pint-compatible unit for the value.",
    )

    @field_validator("modifier")
    @classmethod
    def validate_species_modifier(cls, v, info):
        """fia_species_code is a label, so it only supports replace."""
        if (
            info.data.get("attribute") == InventoryAttribute.fia_species_code
            and v != Modifier.replace
        ):
            raise ValueError(
                f"fia_species_code is a label, so '{v}' has no meaning. "
                f"Use 'replace' to set a new code"
            )
        return v

    @field_validator("attribute")
    @classmethod
    def validate_not_tree_id(cls, v):
        """tree_id never changes after creation, so actions cannot target it."""
        if v == InventoryAttribute.tree_id:
            raise ValueError(
                "tree_id cannot be modified; it only selects trees in conditions"
            )
        return v

    @model_validator(mode="after")
    def validate_value_is_a_number(self):
        """Every attribute is a number, and a species code is a whole number
        that fits its column."""
        if isinstance(self.value, str):
            raise ValueError(f"value must be a number, got {self.value!r}")
        if self.attribute == InventoryAttribute.fia_species_code:
            if isinstance(self.value, float) and not self.value.is_integer():
                raise ValueError(
                    f"fia_species_code needs a whole number, got {self.value}"
                )
            if abs(self.value) > MAX_SPECIES_CODE:
                raise ValueError("fia_species_code is too large to store")
        return self

    @model_validator(mode="after")
    def validate_live_fuel_moisture(self):
        """live_fuel_moisture can only be set, to a value in its range."""
        if self.attribute != InventoryAttribute.live_fuel_moisture:
            return self
        if self.modifier != Modifier.replace:
            raise ValueError(
                f"live_fuel_moisture supports only 'replace', got '{self.modifier}'"
            )
        if not MIN_LIVE_FUEL_MOISTURE <= self.value <= MAX_LIVE_FUEL_MOISTURE:
            raise ValueError(
                f"live_fuel_moisture is a percent and must be from "
                f"{MIN_LIVE_FUEL_MOISTURE} to {MAX_LIVE_FUEL_MOISTURE}, "
                f"got {self.value}"
            )
        return self

    @model_validator(mode="after")
    def validate_divide_by_zero(self):
        """Divide modifier cannot have a value of zero."""
        if self.modifier == Modifier.divide and self.value == 0:
            raise ValueError("Cannot divide by zero")
        return self

    @model_validator(mode="after")
    def validate_unit_compatibility(self):
        """If unit is provided, verify pint compatibility."""
        if self.unit is None:
            return self

        native = ATTRIBUTE_UNITS.get(self.attribute)
        if native is None:
            raise ValueError(f"Unit conversion is not supported for '{self.attribute}'")

        try:
            user_unit = ureg.parse_expression(self.unit)
        except pint.UndefinedUnitError:
            raise ValueError(f"Unknown unit: '{self.unit}'")

        if native == "dimensionless":
            if not user_unit.dimensionless:
                raise ValueError(
                    f"Unit '{self.unit}' is not dimensionless, "
                    f"but '{self.attribute}' is dimensionless"
                )
        else:
            native_unit = ureg.parse_expression(native)
            if not user_unit.is_compatible_with(native_unit):
                raise ValueError(
                    f"Unit '{self.unit}' is not compatible with "
                    f"native unit '{native}' for attribute '{self.attribute}'"
                )

        return self


class RemoveAction(BaseModel):
    """Action that removes matching trees from the inventory."""

    modifier: Literal["remove"] = "remove"


class InventoryGeometrySpatialCondition(BaseModel):
    """Spatial condition that tests tree locations against an inline GeoJSON
    geometry.

    Trees are points, so the test is always point-in-(optionally-buffered)-geometry.
    Use this variant when the geometry is supplied directly in the request; for a
    persisted geometry hosted as a Feature resource, use
    ``InventoryFeatureSpatialCondition``.
    """

    source: Literal["geometry"] = Field(
        ...,
        description=(
            "Discriminator selecting this variant. Must be the literal "
            'string `"geometry"`. Use `"feature"` instead to reference '
            "a persisted Feature resource by id."
        ),
    )
    operator: SpatialOperator = Field(
        ...,
        description=(
            "The spatial relationship to test between each tree's point "
            "and the geometry: `within` (tree is inside the geometry), "
            "`outside` (tree is not inside the geometry), or `intersects`."
        ),
    )
    geometry: dict = Field(
        ...,
        description=(
            "Inline GeoJSON geometry. Polygon and MultiPolygon are the "
            "common shapes; LineString geometries should typically be "
            "paired with a non-zero `buffer_m` since a tree point almost "
            "never lies exactly on a line."
        ),
    )
    crs: dict | None = Field(
        default=None,
        description=(
            "CRS of `geometry`, expressed as a GeoJSON CRS object "
            '(`{"type": "name", "properties": {"name": "EPSG:..."}}`). '
            "Defaults to the domain CRS when null."
        ),
    )
    buffer_m: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional buffer distance in meters applied to the geometry "
            "(in the domain's projected CRS) before testing. Use a non-zero "
            "buffer to widen the masked region beyond the literal geometry."
        ),
    )


class InventoryFeatureSpatialCondition(BaseModel):
    """Spatial condition that tests tree locations against a persisted Feature
    resource.

    The referenced Feature must belong to the same domain as the inventory.
    The processing service loads the feature's geometry, reprojects it into
    the domain CRS, optionally buffers it, and then evaluates the spatial
    operator against each tree's point coordinate.

    A Feature with no geometry (e.g. OSM water over a domain with none)
    matches no trees with ``within`` or ``intersects`` and every tree with
    ``outside``.
    """

    model_config = ConfigDict(
        json_schema_extra=input_requirements(feature("feature_id"))
    )

    source: Literal["feature"] = Field(
        ...,
        description=(
            "Discriminator selecting this variant. Must be the literal "
            'string `"feature"`. Use `"geometry"` instead to supply '
            "inline GeoJSON."
        ),
    )
    operator: SpatialOperator = Field(
        ...,
        description=(
            "The spatial relationship to test between each tree's point "
            "and the feature's geometry: `within`, `outside`, or `intersects`."
        ),
    )
    feature_id: str = Field(
        ...,
        description=(
            "ID of a Feature resource (road, water, building, or layerset) hosted in "
            "the same domain as the inventory. Cross-domain references are "
            "rejected; the feature must be in `completed` status. A Feature "
            "with no geometry matches no trees with `within` or `intersects` "
            "and every tree with `outside`."
        ),
    )
    buffer_m: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Optional buffer distance in meters applied to the feature "
            "geometry (in the domain's projected CRS) before testing. Use "
            "it to widen the selection beyond the feature, e.g. a corridor "
            "around road polygons. Road features are already polygons (OSM "
            "roads are buffered to road-class widths), so no buffer is "
            "needed to select trees on the road surface itself."
        ),
    )


InventorySpatialCondition = Annotated[
    InventoryGeometrySpatialCondition | InventoryFeatureSpatialCondition,
    Field(discriminator="source"),
]


class InventoryModification(BaseModel):
    """A modification rule: when all conditions match, apply actions.

    An empty ``conditions`` list applies the actions to the whole inventory —
    every tree. Combined with a RemoveAction this clears the inventory.

    If a RemoveAction is present, it must be the only action.
    """

    conditions: list[
        InventoryModificationCondition
        | InventoryExpressionCondition
        | InventorySpatialCondition
    ] = Field(
        default_factory=list,
        description=(
            "Conditions that must all be true (ANDed) for the actions to "
            "apply. An empty list applies the actions to the entire "
            "inventory — every tree."
        ),
    )
    actions: list[InventoryModificationAction | RemoveAction] = Field(..., min_length=1)

    @field_validator("conditions", "actions", mode="before")
    @classmethod
    def convert_to_list(cls, value):
        """Convert single condition/action to list for convenience."""
        if not isinstance(value, list):
            return [value]
        return value

    @model_validator(mode="after")
    def validate_remove_is_sole_action(self):
        """RemoveAction must be the only action if present."""
        has_remove = any(isinstance(a, RemoveAction) for a in self.actions)
        if has_remove and len(self.actions) > 1:
            raise ValueError("RemoveAction must be the sole action if present")
        return self

    def replaced_columns(self) -> set[str]:
        """Inventory columns this rule sets with `replace`."""
        return {
            action.attribute
            for action in self.actions
            if action.modifier == Modifier.replace
        }

    def required_columns(self) -> set[str]:
        """Inventory columns this rule reads: those its conditions test and
        those its arithmetic actions change. Spatial conditions read only the
        position, which every inventory has."""
        required = set()
        for condition in self.conditions:
            if isinstance(condition, InventoryModificationCondition):
                required.add(condition.attribute)
            elif isinstance(condition, InventoryExpressionCondition):
                tree = ast.parse(condition.expression, mode="eval")
                required |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}

        # Actions run in order, so one can read a column an earlier one set.
        replaced = set()
        for action in self.actions:
            if isinstance(action, RemoveAction):
                continue
            if action.modifier == Modifier.replace:
                replaced.add(action.attribute)
            elif action.attribute not in replaced:
                required.add(action.attribute)
        return required
