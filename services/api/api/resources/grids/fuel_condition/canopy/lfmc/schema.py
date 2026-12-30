"""
api/v2/resources/grids/fuel_condition/canopy/lfmc/schema.py

Schema models for the live fuel moisture content (LFMC) of a canopy grid.

A grid -> grid derivation: it reads a finished 3D canopy grid and produces one
`fuel_moisture.live` band on the same voxels.
"""

import datetime
from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from api.resources.input_requirements import grid, input_requirements
from api.resources.inventories.modification_models import (
    MAX_LIVE_FUEL_MOISTURE,
    MAX_SPECIES_CODE,
    MIN_LIVE_FUEL_MOISTURE,
)

LfmcValue = Annotated[
    float, Field(ge=MIN_LIVE_FUEL_MOISTURE, le=MAX_LIVE_FUEL_MOISTURE)
]


class UniformLfmc(BaseModel):
    """One live fuel moisture value for all live foliage."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["uniform"]
    value: LfmcValue = Field(
        description="Live fuel moisture content (%), from 10 to 1000."
    )


class SpeciesLfmcValue(BaseModel):
    """The live fuel moisture of one species."""

    model_config = ConfigDict(extra="forbid")

    fia_species_code: int = Field(
        ge=1, le=MAX_SPECIES_CODE, description="FIA species code (SPCD)."
    )
    value: LfmcValue = Field(
        description="Live fuel moisture content (%), from 10 to 1000."
    )


class SpeciesLfmc(BaseModel):
    """One live fuel moisture value for each species."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["species"]
    values: list[SpeciesLfmcValue] = Field(
        min_length=1,
        max_length=5000,
        description="The value of each species. List each species once.",
    )
    default: LfmcValue = Field(
        default=100.0,
        description=(
            "Live fuel moisture content (%), from 10 to 1000, of the species that "
            "are not in `values`."
        ),
    )

    @field_validator("values")
    @classmethod
    def no_repeated_species(cls, v: list[SpeciesLfmcValue]) -> list[SpeciesLfmcValue]:
        counts = Counter(entry.fia_species_code for entry in v)
        repeated = [code for code, count in counts.items() if count > 1]
        if repeated:
            raise ValueError(f"Species codes listed more than once: {repeated}")
        return v


class InventoryColumnLfmc(BaseModel):
    """One live fuel moisture value for each tree, from the tree inventory."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["inventory_column"]
    column: Literal["live_fuel_moisture"] = Field(
        description=(
            "The inventory column that holds the values (%). A tree with no value "
            "gets 100."
        ),
    )


Lfmc = Annotated[
    UniformLfmc | SpeciesLfmc | InventoryColumnLfmc,
    Field(discriminator="method"),
]


class CanopyLfmcSource(BaseModel):
    """Source metadata stored on the Grid document for reproducibility."""

    model_config = ConfigDict(extra="forbid")

    name: Literal["lfmc"] = "lfmc"

    source_canopy_grid_id: str
    source_canopy_grid_checksum: str | None = Field(
        default=None,
        description=(
            "The canopy grid's `checksum` at the time this grid was created from "
            "it. Compare it against the canopy grid's current `checksum` to tell "
            "whether the canopy grid has changed since."
        ),
    )
    source_inventory_id: str | None = Field(
        default=None,
        description=(
            "For the `inventory_column` method, the inventory that the canopy grid "
            "was made from, whose values this grid holds."
        ),
    )
    source_inventory_checksum: str | None = Field(
        default=None,
        description="The inventory's `checksum` at the time this grid was created.",
    )
    date: datetime.date | None = None
    lfmc: Lfmc


# Does not extend CreateGridRequestBase: 3D grids do not support modifications.
class CreateCanopyLfmcRequest(BaseModel):
    """Request body for creating a live fuel moisture grid from a canopy grid."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra=input_requirements(
            grid("source_canopy_grid_id", bands=["bulk_density.foliage.live"], dims=3),
            grid(
                "source_canopy_grid_id",
                bands=["spcd"],
                when={"lfmc.method": "species"},
            ),
            grid(
                "source_canopy_grid_id",
                bands=["tree_id"],
                when={"lfmc.method": "inventory_column"},
            ),
        ),
    )

    name: str = Field("", max_length=255)
    description: str = Field("", max_length=2000)
    tags: list[str] = Field(default_factory=list, max_length=50)

    source_canopy_grid_id: str = Field(
        description=(
            "ID of a completed 3D canopy grid with a `bulk_density.foliage.live` "
            "band. The `species` method also needs `spcd`, and `inventory_column` "
            "needs `tree_id`."
        ),
    )
    lfmc: Lfmc = Field(
        description=(
            "How to set the live fuel moisture content. `uniform`: one value for "
            "all live foliage. `species`: one value for each species. "
            "`inventory_column`: one value for each tree, from the inventory that "
            "the canopy grid was made from."
        ),
    )
    date: datetime.date | None = Field(
        default=None,
        description=(
            "The day that the values describe, e.g. `2026-08-28`. Saved with the "
            "grid as a record. It does not change the values."
        ),
    )
