"""
api/v2/resources/inventories/tree/chm/router.py

Router for CHM extraction inventory creation.
"""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Request,
    Response,
    status,
)

from api.db.documents import get_document_async, set_document_async
from api.dependencies import VerifiedDomain
from api.quota import QUOTA_429_RESPONSE, enforce_create_quotas, register_dispatch
from api.resources.crown_segmentation import MAX_CROWN_SEGMENTATION_RESOLUTION_M
from api.resources.grids.utils import (
    validate_band_unit,
    validate_grid_input,
    validate_grid_resolution,
)
from api.resources.inventories.schema import (
    CHM_INVENTORY_COLUMNS,
    CROWN_RADIUS_COLUMN,
    Inventory,
)
from api.resources.inventories.tree.chm.examples import CREATE_CHM_OPENAPI_EXAMPLES
from api.resources.inventories.tree.chm.schema import (
    ChmInventorySource,
    CreateChmInventoryRequest,
)
from api.resources.inventories.utils import (
    validate_feature_conditions,
    validate_inventory_wide_treatment_area,
    validate_modification_columns,
    validate_treatment_columns,
)
from api.resources.modifications import stringify_modification_coordinates
from api.schema import JobStatus
from api.tasks import create_http_task_async
from lib.config import (
    GRIDS_COLLECTION,
    INVENTORIES_COLLECTION,
    STANDGEN_QUEUE,
    STANDGEN_SERVICE,
)

router = APIRouter()

COLLECTION = INVENTORIES_COLLECTION


@router.post(
    "",
    response_model=Inventory,
    status_code=status.HTTP_201_CREATED,
    summary="Create an inventory from a Canopy Height Model (CHM)",
    responses=QUOTA_429_RESPONSE,
)
async def create_chm_inventory(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    domain: VerifiedDomain,
    body: Annotated[
        CreateChmInventoryRequest,
        Body(openapi_examples=CREATE_CHM_OPENAPI_EXAMPLES),
    ],
):
    """
    # Create CHM Extraction Inventory

    Extracts individual tree records from a Canopy Height Model (CHM) grid
    using a specified stem isolation algorithm.

    Currently supports two algorithms:
    1. **Local Maximum Filtering (LMF)**: Sweeps a fixed circular window across the CHM.
    2. **Variable Window Filtering (VWF)**: Sweeps a dynamic window that scales in size based on the height of the canopy, allowing for better detection of mixed stand structures.

    ## Request Body

    - **source_chm_grid_id**: (required) ID of a completed CHM grid.
    - **algorithm**: (optional) Configuration for the stem isolation algorithm. Must specify `"name": "lmf"` or `"name": "vwf"`. Defaults to LMF.
    - **crown_segmentation**: (optional) Segment each tree's crown on the CHM
      (`dalponte2016` region growing) and add a `crown_radius` column (m).
      Requires a CHM cell size of 2 m or finer. Default parameters are
      provisional.
    - **modifications**: (optional) Modifications to apply after stem extraction.
      The extracted trees have no `dbh`, `crown_base_height`,
      `fia_species_code` or `live_fuel_moisture`. A rule that reads one of them
      is rejected with 422, unless an earlier rule sets it with a `replace`
      action.
    - **treatments**: (optional) Treatments to apply after modifications. CHM
      extraction produces no diameter or species, so only a `crown_spacing`
      treatment with `rank_by: height` and
      `{"type": "inventory_column", "column": "crown_radius"}` as its
      `max_crown_radius_source` applies, and it needs `crown_segmentation`.
      Any other treatment is rejected with 422.
    - **type**: (optional) Entity type. Default: ``"tree"``.
    - **name**: (optional) Name for the inventory.
    - **description**: (optional) Description.
    - **tags**: (optional) Tags for organizing inventories.

    ## Response

    Returns the created Inventory resource with status ``"pending"``. The
    backend (Standgen) will process the extraction asynchronously and update
    status to ``"completed"`` when ready.
    """
    owner_id = request.state.id
    domain_id = domain["id"]

    await enforce_create_quotas(COLLECTION, request)

    await validate_feature_conditions(
        [*body.modifications, *body.treatments], owner_id, domain_id
    )
    validate_inventory_wide_treatment_area(domain, body.treatments)

    # Validate source CHM grid exists, is owned, in this domain, and completed
    _, source_snapshot = await get_document_async(
        GRIDS_COLLECTION,
        body.source_chm_grid_id,
        owner_id=owner_id,
        domain_id=domain_id,
        document_status="completed",
    )
    source_grid_data = source_snapshot.to_dict()

    # Any completed grid with a 'chm' band qualifies — a canopy-provider grid
    # (Meta/NAIP/LANDFIRE) or a user-uploaded CHM (e.g. ALS/TLS-derived). The band
    # must be in meters: the stem-isolation algorithm compares pixel values to a
    # meter height threshold and sizes detection windows against the metric-CRS
    # resolution without ever converting units, so a non-meter CHM would run but
    # produce silently-wrong tree heights and windows.
    validate_grid_input(body, "source_chm_grid_id", source_grid_data)
    validate_band_unit(source_grid_data, body.source_chm_grid_id, "chm", "m")

    columns = list(CHM_INVENTORY_COLUMNS)
    if body.crown_segmentation is not None:
        validate_grid_resolution(
            source_grid_data,
            body.source_chm_grid_id,
            MAX_CROWN_SEGMENTATION_RESOLUTION_M,
        )
        columns.append(CROWN_RADIUS_COLUMN)
    column_keys = {c.key for c in columns}
    validate_modification_columns(body.modifications, column_keys)
    validate_treatment_columns(body.treatments, column_keys)

    inventory_id = uuid.uuid4().hex
    request_time = datetime.now()

    source = ChmInventorySource(
        source_chm_grid_id=body.source_chm_grid_id,
        source_chm_grid_checksum=source_grid_data.get("checksum"),
        algorithm=body.algorithm,
        crown_segmentation=body.crown_segmentation,
    )

    inventory_data = {
        "id": inventory_id,
        "checksum": uuid.uuid4().hex,
        "domain_id": domain_id,
        "type": body.type.value,
        "name": body.name,
        "description": body.description,
        "status": JobStatus.pending.value,
        "progress": None,
        "created_on": request_time,
        "modified_on": request_time,
        "source": source.model_dump(),
        "modifications": stringify_modification_coordinates(
            [m.model_dump() for m in body.modifications]
        ),
        "treatments": stringify_modification_coordinates(
            [t.model_dump() for t in body.treatments]
        ),
        "columns": [c.model_dump() for c in columns],
        "georeference": None,  # Will be set by standgen
        "error": None,
        "tags": body.tags,
        "owner_id": owner_id,
    }

    await set_document_async(COLLECTION, inventory_id, inventory_data)

    # Enqueue task to Standgen for processing
    await create_http_task_async(STANDGEN_QUEUE, STANDGEN_SERVICE, inventory_id)
    register_dispatch(request, response, background_tasks)

    return Inventory(**inventory_data)
