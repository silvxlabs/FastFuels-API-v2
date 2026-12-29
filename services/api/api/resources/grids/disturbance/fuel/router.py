"""
api/v2/resources/grids/disturbance/fuel/router.py

Router for the LANDFIRE Fuel Disturbance grid product.
"""

import asyncio
import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Body, Request, Response, status

from api.db.documents import set_document_async
from api.dependencies import VerifiedDomain
from api.quota import (
    QUOTA_429_RESPONSE,
    SOURCE_503_RESPONSE,
    enforce_create_quotas,
    register_dispatch,
)
from api.resources.grids.disturbance.fuel.examples import (
    CREATE_LANDFIRE_FUEL_DISTURBANCE_OPENAPI_EXAMPLES,
)
from api.resources.grids.disturbance.fuel.schema import (
    FUEL_DISTURBANCE_BAND,
    CreateLandfireFuelDisturbanceRequest,
    LandfireFuelDisturbanceSource,
)
from api.resources.grids.schema import CHUNK_SHAPE, Grid
from api.resources.grids.utils import (
    dump_modifications_for_firestore,
    validate_feature_modifications,
    validate_lfps_coverage,
    validate_target_grid_alignment,
)
from api.schema import JobStatus
from api.tasks import create_http_task_async
from lib.config import GRIDDLE_QUEUE, GRIDDLE_SERVICE, GRIDS_COLLECTION

router = APIRouter()

COLLECTION = GRIDS_COLLECTION


@router.post(
    "/landfire",
    response_model=Grid,
    status_code=status.HTTP_201_CREATED,
    summary="Create a grid from LANDFIRE Fuel Disturbance",
    responses={**QUOTA_429_RESPONSE, **SOURCE_503_RESPONSE},
)
async def create_landfire_fuel_disturbance(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    domain: VerifiedDomain,
    body: Annotated[
        CreateLandfireFuelDisturbanceRequest,
        Body(openapi_examples=CREATE_LANDFIRE_FUEL_DISTURBANCE_OPENAPI_EXAMPLES),
    ],
):
    """
    # Create LANDFIRE Fuel Disturbance Grid

    Creates a grid with LANDFIRE Fuel Disturbance (FDist) codes, always
    fetched on demand from LANDFIRE Product Service at 30m resolution.

    The grid contains a single categorical band (`fdist`) with raw FDist
    codes. A code is `100 * type + 10 * severity + time since disturbance`,
    and LANDFIRE uses these codes to update its fuel models. See
    https://landfire.gov/fuel/fdist for more information.

    ## Request Body

    - **name**: (optional) Name for the grid.
    - **description**: (optional) Description.
    - **tags**: (optional) Tags for organizing grids.
    - **version**: (optional) LANDFIRE version. Default: "2025".

    ## Response

    Returns the created Grid resource with status "pending". The backend will
    fetch the data and update status to "completed" when ready.
    """
    owner_id = request.state.id
    domain_id = domain["id"]

    await enforce_create_quotas(COLLECTION, request)

    await validate_target_grid_alignment(body.alignment, owner_id, domain_id)
    await validate_feature_modifications(body.modifications, owner_id, domain_id)

    await asyncio.to_thread(validate_lfps_coverage, "fdist", body.version, domain)

    grid_id = uuid.uuid4().hex
    request_time = datetime.now()
    source = LandfireFuelDisturbanceSource(
        version=body.version,
        extent_buffer_cells=body.extent_buffer_cells,
        alignment=body.alignment,
    )

    grid_data = {
        "id": grid_id,
        "checksum": uuid.uuid4().hex,
        "domain_id": domain_id,
        "name": body.name,
        "description": body.description,
        "status": JobStatus.pending.value,
        "created_on": request_time,
        "modified_on": request_time,
        "source": source.model_dump(),
        "modifications": dump_modifications_for_firestore(body.modifications),
        "bands": [FUEL_DISTURBANCE_BAND.model_dump()],
        "georeference": None,
        "tags": body.tags,
        "chunks": {"shape": CHUNK_SHAPE, "count": None, "count_by_axis": None},
        "owner_id": owner_id,
    }

    await set_document_async(COLLECTION, grid_id, grid_data)

    # Enqueue task to Griddle for processing
    await create_http_task_async(GRIDDLE_QUEUE, GRIDDLE_SERVICE, grid_id)
    register_dispatch(request, response, background_tasks)

    return Grid(**grid_data)
