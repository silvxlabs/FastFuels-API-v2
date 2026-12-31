"""
api/v2/resources/grids/fuel_condition/canopy/router.py

Router for the condition of canopy fuel. The last path segment says what the
endpoint changes, e.g. /fuel-condition/canopy/lfmc.
"""

from fastapi import APIRouter

from api.resources.grids.fuel_condition.canopy.lfmc.router import router as lfmc_router

router = APIRouter()

router.include_router(lfmc_router, prefix="/lfmc")
