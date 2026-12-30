"""
api/v2/resources/grids/fuel_condition/router.py

Router for fuel condition endpoints -- operations that consume a fuel grid and
produce a grid of a property that changes over time, such as moisture. Splits by
fuel stratum, e.g. /fuel-condition/canopy.
"""

from fastapi import APIRouter

from api.resources.grids.fuel_condition.canopy.router import router as canopy_router

router = APIRouter()

router.include_router(canopy_router, prefix="/canopy")
