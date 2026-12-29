"""
api/v2/resources/grids/disturbance/fuel/schema.py

Schema models for the LANDFIRE Fuel Disturbance grid product.

Fuel Disturbance (FDist) returns categorical codes describing the type,
severity and time since disturbance at 30m resolution. Always fetched on
demand from LANDFIRE Product Service.
"""

from enum import StrEnum
from typing import Literal

from pydantic import Field

from api.resources.grids.providers.landfire import LandfireSource
from api.resources.grids.schema import Band, BandType, CreateSourceGridRequestBase
from lib.landfire import LANDFIRE_VERSIONS

LandfireFuelDisturbanceVersion = StrEnum(
    "LandfireFuelDisturbanceVersion",
    {
        f"v{version}": version
        for version in LANDFIRE_VERSIONS["fdist"]["lfps_available"]
    },
)


class LandfireFuelDisturbanceSource(LandfireSource):
    """Source for LANDFIRE Fuel Disturbance (FDist).

    Returns categorical disturbance codes at 30m resolution, always fetched
    on demand from LANDFIRE Product Service.
    """

    product: Literal["fdist"] = "fdist"
    description: Literal["LANDFIRE Fuel Disturbance codes"] = (
        "LANDFIRE Fuel Disturbance codes"
    )


class CreateLandfireFuelDisturbanceRequest(CreateSourceGridRequestBase):
    """Request to create a grid from LANDFIRE Fuel Disturbance.

    Returns a single-band grid with categorical disturbance codes. Always
    fetched on demand from LANDFIRE Product Service.
    """

    version: LandfireFuelDisturbanceVersion = Field(
        default=LandfireFuelDisturbanceVersion(LANDFIRE_VERSIONS["fdist"]["default"]),
        description=(
            "LANDFIRE version, fetched on demand from LANDFIRE Product "
            "Service -- this product has no staged national release."
        ),
    )


FUEL_DISTURBANCE_BAND = Band(
    key="fdist",
    name="Fuel Disturbance Code",
    description=(
        "LANDFIRE Fuel Disturbance (FDist) code, combining the type, severity "
        "and time since a vegetation disturbance."
    ),
    type=BandType.categorical,
    unit=None,
    index=0,
)
