"""
api/v2/resources/grids/fbfm13/schema.py

Schema models for the FBFM13 grid product.

FBFM13 returns categorical Anderson 13 fuel model codes at 30m
resolution from LANDFIRE. To convert codes to fuel parameters (fuel
loads, SAV, depth, moisture of extinction), use the
/grids/lookup/fbfm13 endpoint.
"""

from enum import StrEnum
from typing import Literal

from pydantic import Field, field_validator

from api.resources.grids.providers.landfire import (
    LANDFIRE_DISTURBANCE_RELEASES,
    BoundaryScatter,
    DisturbancePlan,
    DisturbanceRequest,
    LandfireSource,
    NonBurnableFuelModel,
    check_no_duplicate_non_burnable,
)
from api.resources.grids.schema import Band, BandType, CreateSourceGridRequestBase
from lib.landfire import LANDFIRE_VERSIONS

# Build the version enum class from LANDFIRE_VERSIONS, combining both
# "available" (staged annual) and "lfps_available" (current-year, fetched
# on demand from LANDFIRE Product Service) versions.
_FBFM13_ALL_VERSIONS = list(
    dict.fromkeys(
        LANDFIRE_VERSIONS["fbfm13"]["available"]
        + LANDFIRE_VERSIONS["fbfm13"]["lfps_available"]
    )
)
LandfireFbfm13Version = StrEnum(
    "LandfireFbfm13Version",
    {f"v{version}": version for version in _FBFM13_ALL_VERSIONS},
)

_RELEASES = LANDFIRE_DISTURBANCE_RELEASES["fbfm13"]


class LandfireFbfm13Source(LandfireSource):
    """Source for LANDFIRE FBFM13 (Anderson 13 Fire Behavior Fuel Model).

    Returns categorical fuel model codes at 30m resolution. The codes
    correspond to Anderson 13 fuel model classifications.
    """

    product: Literal["fbfm13"] = "fbfm13"
    description: Literal[
        "LANDFIRE FBFM13 fuel model codes (Anderson 13 classification)"
    ] = "LANDFIRE FBFM13 fuel model codes (Anderson 13 classification)"
    disturbance: DisturbancePlan | None = None
    remove_non_burnable: list[str] | None = None
    boundary_scatter: BoundaryScatter | None = None


class CreateLandfireFbfm13Request(CreateSourceGridRequestBase):
    """Request to create a grid from LANDFIRE FBFM13.

    Returns a single-band grid with categorical fuel model codes.
    To convert codes to fuel parameters, use /grids/lookup/fbfm13.
    """

    version: LandfireFbfm13Version = Field(
        default=LandfireFbfm13Version(LANDFIRE_VERSIONS["fbfm13"]["default"]),
        description=(
            "LANDFIRE version. Most years are served from staged LANDFIRE data; "
            f"{', '.join(LANDFIRE_VERSIONS['fbfm13']['lfps_available'])} "
            "is instead fetched on demand from LANDFIRE Product Service."
        ),
    )
    disturbance: DisturbanceRequest | None = Field(
        default=None,
        description=(
            "Update the fuel model for disturbance from LANDFIRE, a "
            "user-supplied grid, or a disturbance feature. LANDFIRE's "
            f"disturbance updates version {_RELEASES['baseline']} where the "
            f"{_RELEASES['newest']} release doesn't fully cover the domain yet; "
            "user-supplied FDist grids or polygons can be applied to "
            f"{_RELEASES['baseline']} or {_RELEASES['newest']}."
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

    @field_validator("remove_non_burnable")
    @classmethod
    def check_no_duplicates(cls, v):
        return check_no_duplicate_non_burnable(v)


FBFM13_BAND = Band(
    key="fbfm13",
    name="Anderson 13 Fuel Model",
    description=(
        "Anderson 13 fire behavior fuel model code (1-13). "
        "Convert to fuel parameters via /grids/lookup/fbfm13."
    ),
    type=BandType.categorical,
    unit=None,
    index=0,
)
