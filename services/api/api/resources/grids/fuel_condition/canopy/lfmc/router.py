"""
api/v2/resources/grids/fuel_condition/canopy/lfmc/router.py

Router for the live fuel moisture content (LFMC) of a canopy grid. Treevox reads
the canopy grid and writes a new `fuel_moisture.live` grid on the same voxels.
"""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    HTTPException,
    Request,
    Response,
    status,
)

from api.db.documents import get_document_async, set_document_async
from api.dependencies import VerifiedDomain
from api.quota import QUOTA_429_RESPONSE, enforce_create_quotas, register_dispatch
from api.resources.grids.fuel_condition.canopy.lfmc.examples import (
    CREATE_CANOPY_LFMC_OPENAPI_EXAMPLES,
)
from api.resources.grids.fuel_condition.canopy.lfmc.schema import (
    CanopyLfmcSource,
    CreateCanopyLfmcRequest,
    InventoryColumnLfmc,
)
from api.resources.grids.schema import Grid
from api.resources.grids.utils import incomplete_inventory_columns, validate_grid_input
from api.resources.grids.voxelize.inventory.tree.schema import (
    TreeBand,
    build_tree_bands,
)
from api.schema import JobStatus
from api.tasks import create_http_task_async
from lib.config import (
    GRIDS_COLLECTION,
    INVENTORIES_COLLECTION,
    TREEVOX_QUEUE,
    TREEVOX_SERVICE,
)

router = APIRouter()

COLLECTION = GRIDS_COLLECTION


async def _load_canopy_inventory(
    canopy_grid: dict, column: str, owner_id: str, domain_id: str
) -> dict:
    """The inventory that the canopy grid was made from, which must have `column`.

    Its checksum may differ from the one that the canopy grid recorded: an edit
    keeps each `tree_id`, so the values still belong to the right voxels.

    Raises:
        HTTPException(422): If the canopy grid has no inventory, or the inventory
            is gone, is not completed, or lacks the column.
    """
    grid_id = canopy_grid["id"]
    inventory_id = canopy_grid["source"].get("source_inventory_id")
    if inventory_id is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Canopy grid {grid_id} has no tree inventory, because it was not "
                "made by voxelizing one. Use the `uniform` or `species` method."
            ),
        )
    try:
        _, snapshot = await get_document_async(
            INVENTORIES_COLLECTION,
            inventory_id,
            owner_id=owner_id,
            domain_id=domain_id,
            document_status="completed",
        )
    except HTTPException as e:
        # The request names the canopy grid, not its inventory, so a deleted
        # inventory is a problem with the grid rather than a missing resource.
        if e.status_code != status.HTTP_404_NOT_FOUND:
            raise
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Inventory {inventory_id}, which canopy grid {grid_id} was made "
                "from, no longer exists. Use the `uniform` or `species` method."
            ),
        ) from e
    inventory = snapshot.to_dict()
    if incomplete_inventory_columns(inventory, {column}, nullable={column}):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Inventory {inventory_id}, which canopy grid {grid_id} was made "
                f"from, has no `{column}` column. Add it with a `replace` action: "
                f"POST /domains/{domain_id}/inventories/{inventory_id}/modifications."
            ),
        )
    return inventory


@router.post(
    "",
    response_model=Grid,
    status_code=status.HTTP_201_CREATED,
    summary="Create a live fuel moisture grid for the canopy",
    responses=QUOTA_429_RESPONSE,
)
async def create_canopy_lfmc_grid(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    domain: VerifiedDomain,
    body: Annotated[
        CreateCanopyLfmcRequest,
        Body(openapi_examples=CREATE_CANOPY_LFMC_OPENAPI_EXAMPLES),
    ],
):
    """
    # Create Canopy Live Fuel Moisture Grid

    Sets the live fuel moisture content of the canopy: the mass of water in live
    foliage, as a percent of the oven-dry mass of that foliage.

    `(wet weight - dry weight) / dry weight * 100`

    For example, foliage that weighs 220 g wet and 100 g dry has a live fuel
    moisture of 120 %.

    Reads a completed 3D canopy grid and creates a new 3D grid on the same
    voxels, with one band: `fuel_moisture.live` (%). The canopy grid does not
    change, so you can try many moisture values without voxelizing the trees
    again.

    ## Request Body

    - **source_canopy_grid_id**: (required) ID of a completed 3D canopy grid with
      a `bulk_density.foliage.live` band. It can be a voxelized tree inventory or
      an uploaded grid.
    - **lfmc**: (required) How to set the values. All values are in %, from 10 to
      1000. For example, 90 means 90 %. Set `method` to one of:
      - `uniform`: one `value` for all live foliage.
      - `species`: a list of `values`, one for each `fia_species_code`, at most
        5000. A species that is not in the list gets `default`, which is 100 if
        you omit it. The canopy grid needs a `spcd` band.
      - `inventory_column`: one value for each tree, from the
        `live_fuel_moisture` column of the inventory that the canopy grid was
        made from. A tree with no value gets 100, and so does a tree that is no
        longer in the inventory. The canopy grid needs a `tree_id` band, and
        cannot be an uploaded grid.
    - **date**: (optional) The day that the values describe. It is saved with the
      grid as a record and does not change the values.
    - **name**, **description**, **tags**: (optional) Standard metadata.

    Voxelization adds the `spcd` and `tree_id` bands only if you request them.

    ## Tree values

    To fill `live_fuel_moisture`, upload an inventory that has the column, or set
    it with `POST /inventories/{inventory_id}/modifications`. You can edit the
    inventory after you make the canopy grid. You do not need to voxelize again.

    ## Values in the grid

    Voxels without live foliage are 0. Where crowns overlap, the voxel gets the
    value of the one tree that its `spcd` and `tree_id` describe.

    To use the grid in a QUIC-Fire export, set `canopy_moisture` to its
    `fuel_moisture.live` band, and take `canopy_bulk_density` from the same canopy
    grid.

    ## Response

    Returns the created Grid resource with status `"pending"`. Its status changes
    to `"completed"` when the values are ready.

    ## Error Responses

    - **404 Not Found**: The canopy grid does not exist, is not yours, or is in
      another domain.
    - **422 Unprocessable Content**: The canopy grid is not completed, is not 3D,
      or lacks a band that the method needs. For `inventory_column`, also: the
      canopy grid has no inventory, or the inventory was deleted, is not
      completed, or has no `live_fuel_moisture` column.
    """
    owner_id = request.state.id
    domain_id = domain["id"]

    await enforce_create_quotas(COLLECTION, request)

    # Canopy grid: owned, completed, in this domain, 3D, with the method's bands.
    _, canopy_snapshot = await get_document_async(
        collection=COLLECTION,
        document_id=body.source_canopy_grid_id,
        owner_id=owner_id,
        domain_id=domain_id,
        document_status="completed",
    )
    canopy_grid = canopy_snapshot.to_dict()
    validate_grid_input(body, "source_canopy_grid_id", canopy_grid)

    inventory_id = inventory_checksum = None
    if isinstance(body.lfmc, InventoryColumnLfmc):
        inventory = await _load_canopy_inventory(
            canopy_grid, body.lfmc.column, owner_id, domain_id
        )
        inventory_id = inventory["id"]
        inventory_checksum = inventory.get("checksum")

    source = CanopyLfmcSource(
        source_canopy_grid_id=body.source_canopy_grid_id,
        source_canopy_grid_checksum=canopy_grid.get("checksum"),
        source_inventory_id=inventory_id,
        source_inventory_checksum=inventory_checksum,
        date=body.date,
        lfmc=body.lfmc,
    )

    grid_id = uuid.uuid4().hex
    request_time = datetime.now()
    grid_data = {
        "id": grid_id,
        "checksum": uuid.uuid4().hex,
        "domain_id": domain_id,
        "name": body.name,
        "description": body.description,
        "status": JobStatus.pending.value,
        "created_on": request_time,
        "modified_on": request_time,
        "source": source.model_dump(mode="json", exclude_none=True),
        # 3D grids do not support modifications.
        "modifications": [],
        "bands": [
            b.model_dump() for b in build_tree_bands([TreeBand.fuel_moisture_live])
        ],
        # Treevox copies the canopy grid's lattice and chunks.
        "georeference": None,
        "tags": body.tags,
        "chunks": None,
        "owner_id": owner_id,
    }

    await set_document_async(COLLECTION, grid_id, grid_data)

    await create_http_task_async(TREEVOX_QUEUE, TREEVOX_SERVICE, grid_id)
    register_dispatch(request, response, background_tasks)

    return Grid(**grid_data)
