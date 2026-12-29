"""
api/v2/resources/grids/fbfm40/schema.py

Schema models for the FBFM40 grid product.

FBFM40 returns categorical Scott-Burgan 40 fuel model codes at 30m
resolution from LANDFIRE. To convert codes to fuel parameters (fuel loads,
SAV, depth), use the /grids/lookup/fbfm40 endpoint.
"""

from enum import StrEnum
from typing import Literal

from pydantic import Field, field_validator, model_validator

from api.resources.grids.providers.landfire import (
    LANDFIRE_DISTURBANCE_RELEASES,
    BoundaryScatter,
    DisturbancePlan,
    DisturbanceRequest,
    LandfireSource,
    NonBurnableFuelModel,
    check_no_duplicate_non_burnable,
)
from api.resources.grids.schema import (
    Band,
    BandType,
    CreateSourceGridRequestBase,
)
from lib.landfire import LANDFIRE_VERSIONS, SEASON_CODES

# Build the version enum class from LANDFIRE_VERSIONS, combining both
# "available" (staged annual) and "lfps_available" (on-demand LFPS)
# versions. Both are accepted here; CreateLandfireFbfm40Request's
# model_validator below then requires `season` for an LFPS-only version,
# and forbids it for a staged-annual-only version.
_FBFM40_ALL_VERSIONS = list(
    dict.fromkeys(
        LANDFIRE_VERSIONS["fbfm40"]["available"]
        + LANDFIRE_VERSIONS["fbfm40"]["lfps_available"]
    )
)
LandfireFbfm40Version = StrEnum(
    "LandfireFbfm40Version",
    {f"v{version}": version for version in _FBFM40_ALL_VERSIONS},
)

# LANDFIRE Seasonal Fuels windows: early spring (ES), spring (SP), summer
# (SU), fall (FA). Mirrors LandfireFbfm40Version's dynamic-enum pattern.
LandfireSeason = StrEnum(
    "LandfireSeason",
    {season: season for season in SEASON_CODES},
)

_RELEASES = LANDFIRE_DISTURBANCE_RELEASES["fbfm40"]


class LandfireFbfm40Source(LandfireSource):
    """Source for LANDFIRE FBFM40 (Fire Behavior Fuel Model 40).

    Returns categorical fuel model codes at 30m resolution. The codes
    correspond to Scott-Burgan 40 fuel model classifications.
    """

    product: Literal["fbfm40"] = "fbfm40"
    description: Literal[
        "LANDFIRE FBFM40 fuel model codes (Scott-Burgan 40 classification)"
    ] = "LANDFIRE FBFM40 fuel model codes (Scott-Burgan 40 classification)"
    disturbance: DisturbancePlan | None = None
    remove_non_burnable: list[str] | None = None
    boundary_scatter: BoundaryScatter | None = None
    season: str | None = Field(
        default=None,
        description=(
            "LANDFIRE Seasonal Fuels window: ES (early spring), SP (spring), "
            "SU (summer), FA (fall). Null for the annual product."
        ),
    )
    year: int | None = Field(
        default=None,
        description=(
            "Calendar year the fuel data represents. Annual: the landscape "
            "vintage (same as `version`). Seasonal: the projected season year "
            "(e.g. version 2025 + SP is spring 2026), read from the LANDFIRE "
            "Product Service catalog. Set by the server; not a request field."
        ),
    )


class CreateLandfireFbfm40Request(CreateSourceGridRequestBase):
    """Request to create a grid from LANDFIRE FBFM40.

    Returns a single-band grid with categorical fuel model codes.
    To convert codes to fuel parameters, use /grids/lookup/fbfm40.
    """

    version: LandfireFbfm40Version = Field(
        default=LandfireFbfm40Version(LANDFIRE_VERSIONS["fbfm40"]["default"]),
        description=(
            "LANDFIRE landscape vintage year (e.g. '2024'). Most years are "
            "served from staged LANDFIRE data; version "
            f"{', '.join(LANDFIRE_VERSIONS['fbfm40']['lfps_available'])} "
            "is instead fetched on demand from LANDFIRE Product Service. "
            "With `season` set, this is the base vintage for LANDFIRE "
            "Seasonal Fuels; the calendar year the data represents is "
            "reported back as `year`."
        ),
    )
    disturbance: DisturbanceRequest | None = Field(
        default=None,
        description=(
            "Update the fuel model for disturbance from LANDFIRE, a "
            "user-supplied grid, or a disturbance feature. LANDFIRE's disturbance updates "
            f"version {_RELEASES['baseline']} where the {_RELEASES['newest']} "
            "release doesn't fully cover the domain yet; user-supplied FDist grids "
            f"or polygons can be applied to {_RELEASES['baseline']} or {_RELEASES['newest']}. Can't "
            "be used with `season`."
        ),
    )
    remove_non_burnable: list[NonBurnableFuelModel] | None = None
    boundary_scatter: BoundaryScatter | None = Field(
        default=None,
        description=(
            "Stochastic scattering of fuel model boundaries. Creates "
            "ragged, natural-looking transitions between fuel model types "
            "instead of the staircase edges that nearest-neighbor "
            "resampling produces at sub-30m resolutions. Non-burnable "
            "fuel model codes are protected from scattering. "
            "Modifications are applied before the scatter, so modified "
            "areas get ragged edges too."
        ),
    )
    season: LandfireSeason | None = Field(
        default=None,
        description=(
            "LANDFIRE Seasonal Fuels window: ES (early spring), SP (spring), "
            "SU (summer), FA (fall). When set, fetches seasonal fuels from the "
            "LANDFIRE Product Service for the given season instead of the "
            "staged annual release."
        ),
    )

    @field_validator("remove_non_burnable")
    @classmethod
    def check_no_duplicates(cls, v):
        return check_no_duplicate_non_burnable(v)

    @model_validator(mode="after")
    def check_version_matches_season(self):
        """Restrict `version` to the correct list depending on `season`.

        Annual and seasonal FBFM40 draw from different LANDFIRE_VERSIONS
        lists (see lib/landfire/config.py) -- this keeps a seasonal
        request from silently defaulting to an annual-only version (and
        vice versa) rather than failing downstream in griddle.
        """

        versions = LANDFIRE_VERSIONS["fbfm40"]
        if self.season is not None and self.version not in versions["lfps_available"]:
            raise ValueError(
                f"LANDFIRE Seasonal Fuels are only available for version "
                f"{', '.join(versions['lfps_available'])}, not for version "
                f"{self.version}."
            )

        return self

    @model_validator(mode="after")
    def check_no_disturbance_with_season(self):
        if self.season is not None and self.disturbance is not None:
            raise ValueError("`disturbance` can't be used with `season`.")
        return self


FBFM40_BAND = Band(
    key="fbfm",
    name="Scott & Burgan 40 Fuel Model",
    description=(
        "Scott & Burgan 40 fire behavior fuel model code (e.g. GR1, TL3, SH5). "
        "Convert to fuel parameters via /grids/lookup/fbfm40."
    ),
    type=BandType.categorical,
    unit=None,
    index=0,
)
