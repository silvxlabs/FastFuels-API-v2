"""
api/v2/resources/inventories/router.py

Router for the Inventory resource with standard CRUD endpoints.
Algorithm-specific creation endpoints are in their respective subdirectories.
"""

import asyncio
import io
import logging
import traceback
import uuid
from datetime import datetime

import pyarrow as pa
import pyarrow.csv as pacsv
from fastapi import (
    APIRouter,
    BackgroundTasks,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
    status,
)
from google.api_core.exceptions import NotFound

from api.db.blobs import copy_directory_verified
from api.db.documents import (
    delete_document_async,
    firestore_client,
    get_document_async,
    list_documents_async,
    set_document_async,
    update_document_async,
)
from api.dependencies import VerifiedDomain
from api.quota import QUOTA_429_RESPONSE, enforce_create_quotas, register_dispatch
from api.resources.inventories.cache import (
    get_inventory_metadata,
    read_partition,
    read_partition_table,
)
from api.resources.inventories.exports.router import router as exports_router
from api.resources.inventories.modifications.router import (
    router as modifications_router,
)
from api.resources.inventories.schema import (
    DuplicateInventoryRequest,
    Inventory,
    InventoryDataMetadata,
    InventoryDataResponse,
    InventoryJsonOrientation,
    InventoryPartitionInfo,
    InventorySortField,
    InventoryType,
    ListInventoriesResponse,
    UpdateInventoryRequestBody,
)
from api.resources.inventories.treatments.router import (
    router as treatments_router,
)
from api.resources.inventories.tree.router import router as tree_router
from api.schema import JobStatus, SortOrder
from lib.config import INVENTORIES_BUCKET, INVENTORIES_COLLECTION

logger = logging.getLogger(__name__)

router = APIRouter()
wildcard_router = APIRouter()

COLLECTION = INVENTORIES_COLLECTION


@wildcard_router.get(
    "",
    response_model=ListInventoriesResponse,
    status_code=status.HTTP_200_OK,
    summary="List inventories across all domains",
)
async def list_inventories_cross_domain(
    request: Request,
    page: int = Query(
        0,
        ge=0,
        description="The page number to retrieve (zero-indexed).",
    ),
    size: int = Query(
        100,
        ge=1,
        le=1000,
        description="The number of inventories to retrieve per page.",
    ),
    sort_by: InventorySortField | None = Query(
        None,
        description="The field to sort results by.",
    ),
    sort_order: SortOrder | None = Query(
        None,
        description="The order to sort results (ascending or descending).",
    ),
    type: InventoryType | None = Query(
        None,
        description="Filter inventories by entity type (e.g., 'tree').",
    ),
    source: str | None = Query(
        None,
        description="Filter inventories by source name (e.g., 'pim').",
    ),
    tag: str | None = Query(
        None,
        description="Filter inventories that contain this tag.",
    ),
) -> ListInventoriesResponse:
    """
    # List Inventories Endpoint

    Retrieves a paginated list of all inventories across all domains belonging to
    the authenticated user.

    ## Query Parameters

    - **page**: (integer, optional) Page number (zero-indexed). Default: 0.
    - **size**: (integer, optional) Items per page (1-1000). Default: 100.
    - **sort_by**: (string, optional) Field to sort by: `created_on`, `modified_on`, `name`.
    - **sort_order**: (string, optional) Sort direction: `ascending`, `descending`.
    - **type**: (string, optional) Filter by entity type (e.g., `tree`).
    - **source**: (string, optional) Filter by source name (e.g., `pim`).
    - **tag**: (string, optional) Filter inventories that contain this tag.

    ## Response

    Returns a paginated list of inventories with metadata.
    """
    owner_id = request.state.id

    # Build equality filters
    filters = {}
    if type:
        filters["type"] = type.value
    if source:
        filters["source.name"] = source

    # Build array-contains filters
    array_contains_filters = {}
    if tag:
        array_contains_filters["tags"] = tag

    # Query Firestore
    documents, total_count = await list_documents_async(
        collection=COLLECTION,
        owner_id=owner_id,
        page=page,
        size=size,
        sort_by=sort_by.value if sort_by else None,
        sort_order=sort_order.value if sort_order else None,
        filters=filters if filters else None,
        array_contains_filters=(
            array_contains_filters if array_contains_filters else None
        ),
    )

    inventories = [Inventory(**doc.to_dict()) for doc in documents]

    return ListInventoriesResponse(
        inventories=inventories,
        current_page=page,
        page_size=size,
        total_items=total_count,
    )


@router.get(
    "",
    response_model=ListInventoriesResponse,
    status_code=status.HTTP_200_OK,
    summary="List all inventories",
)
async def list_inventories(
    request: Request,
    domain: VerifiedDomain,
    page: int = Query(
        0,
        ge=0,
        description="The page number to retrieve (zero-indexed).",
    ),
    size: int = Query(
        100,
        ge=1,
        le=1000,
        description="The number of inventories to retrieve per page.",
    ),
    sort_by: InventorySortField | None = Query(
        None,
        description="The field to sort results by.",
    ),
    sort_order: SortOrder | None = Query(
        None,
        description="The order to sort results (ascending or descending).",
    ),
    type: InventoryType | None = Query(
        None,
        description="Filter inventories by entity type (e.g., 'tree').",
    ),
    source: str | None = Query(
        None,
        description="Filter inventories by source name (e.g., 'pim').",
    ),
    tag: str | None = Query(
        None,
        description="Filter inventories that contain this tag.",
    ),
) -> ListInventoriesResponse:
    """
    # List Inventories Endpoint

    Retrieves a paginated list of all inventories within a domain belonging to
    the authenticated user.

    ## Path Parameters

    - **domain_id**: (string) The domain to list inventories for.

    ## Query Parameters

    - **page**: (integer, optional) Page number (zero-indexed). Default: 0.
    - **size**: (integer, optional) Items per page (1-1000). Default: 100.
    - **sort_by**: (string, optional) Field to sort by: `created_on`, `modified_on`, `name`.
    - **sort_order**: (string, optional) Sort direction: `ascending`, `descending`.
    - **type**: (string, optional) Filter by entity type (e.g., `tree`).
    - **source**: (string, optional) Filter by source name (e.g., `pim`).
    - **tag**: (string, optional) Filter inventories that contain this tag.

    ## Response

    Returns a paginated list of inventories with metadata.
    """
    owner_id = request.state.id
    domain_id = domain["id"]

    # Build equality filters
    filters = {"domain_id": domain_id}
    if type:
        filters["type"] = type.value
    if source:
        filters["source.name"] = source

    # Build array-contains filters
    array_contains_filters = {}
    if tag:
        array_contains_filters["tags"] = tag

    # Query Firestore
    documents, total_count = await list_documents_async(
        collection=COLLECTION,
        owner_id=owner_id,
        page=page,
        size=size,
        sort_by=sort_by.value if sort_by else None,
        sort_order=sort_order.value if sort_order else None,
        filters=filters if filters else None,
        array_contains_filters=(
            array_contains_filters if array_contains_filters else None
        ),
    )

    inventories = [Inventory(**doc.to_dict()) for doc in documents]

    return ListInventoriesResponse(
        inventories=inventories,
        current_page=page,
        page_size=size,
        total_items=total_count,
    )


@router.get(
    "/{inventory_id}",
    response_model=Inventory,
    status_code=status.HTTP_200_OK,
    summary="Get an inventory by ID",
)
async def get_inventory(
    request: Request,
    domain: VerifiedDomain,
    inventory_id: str,
):
    """
    # Get Inventory Endpoint

    Retrieves a specific inventory resource by its unique identifier.

    ## Path Parameters

    - **domain_id**: (string) The domain the inventory belongs to.
    - **inventory_id**: (string) The unique 32-character hex identifier of the inventory.

    ## Response

    Returns the inventory resource.

    ## Error Responses

    - **404 Not Found**: The inventory does not exist or the user does not have access.
    """
    _, snapshot = await get_document_async(
        COLLECTION, inventory_id, owner_id=request.state.id, domain_id=domain["id"]
    )
    return Inventory(**snapshot.to_dict())


@router.patch(
    "/{inventory_id}",
    response_model=Inventory,
    status_code=status.HTTP_200_OK,
    summary="Update an inventory",
)
async def update_inventory(
    request: Request,
    domain: VerifiedDomain,
    inventory_id: str,
    body: UpdateInventoryRequestBody,
):
    """
    # Update Inventory Endpoint

    Updates the metadata of an existing inventory resource. Only the fields
    provided in the request body will be modified.

    ## Path Parameters

    - **domain_id**: (string) The domain the inventory belongs to.
    - **inventory_id**: (string) The unique identifier of the inventory.

    ## Request Body

    All fields are optional:

    - **name**: (string) New name for the inventory.
    - **description**: (string) New description.
    - **tags**: (array of strings) New tags (replaces existing).

    ## What Cannot Be Updated

    The following fields are immutable:

    - **id**, **domain_id**, **type**, **source**, **modifications**, **georeference**
    - **created_on** (creation timestamp is permanent)
    - **checksum** (changes only when the inventory's content is rebuilt, never
      via metadata updates)

    The **modified_on** field is automatically updated.

    ## Response

    Returns the updated inventory resource.
    """
    _, snapshot = await get_document_async(
        COLLECTION, inventory_id, owner_id=request.state.id, domain_id=domain["id"]
    )
    inventory_data = snapshot.to_dict()

    update_data = body.model_dump(exclude_none=True)
    update_data["modified_on"] = datetime.now()

    await update_document_async(
        collection=COLLECTION,
        document_id=inventory_id,
        data=update_data,
    )

    inventory_data.update(update_data)

    return Inventory(**inventory_data)


@router.delete(
    "/{inventory_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an inventory",
)
async def delete_inventory(
    request: Request,
    domain: VerifiedDomain,
    inventory_id: str,
):
    """
    # Delete Inventory Endpoint

    Permanently deletes an inventory resource by its unique identifier.
    This action cannot be undone.

    ## Path Parameters

    - **domain_id**: (string) The domain the inventory belongs to.
    - **inventory_id**: (string) The unique identifier of the inventory.

    ## Response

    Returns HTTP 204 No Content with an empty response body.

    ## Error Responses

    - **404 Not Found**: The inventory does not exist or the user does not have access.
    """
    await get_document_async(
        COLLECTION, inventory_id, owner_id=request.state.id, domain_id=domain["id"]
    )

    await delete_document_async(
        collection=COLLECTION,
        document_id=inventory_id,
    )


async def _copy_inventory_data(
    source_id: str, new_id: str, source_checksum: str
) -> None:
    """Background task: server-side copy the parquet artifact from the source
    inventory to the new one, then flip the new inventory to ``completed``.

    The copy is verified two ways before completing:

    - against a pre-copy snapshot of the source listing, so a source deleted
      or shrunk mid-copy fails the duplicate instead of completing with a
      silently incomplete clone; and
    - against the source doc's ``status``/``checksum``, because an in-place
      modification or treatment rewrites the parquet with new part files —
      possibly while the copy is mid-flight — yielding a clone that mixes old
      and new partitions.

    On any failure the new inventory is marked ``failed`` with a structured
    error so the dangling ``pending`` document never lingers.
    """
    try:
        await copy_directory_verified(INVENTORIES_BUCKET, source_id, new_id)

        source_snapshot = (
            await firestore_client.collection(COLLECTION).document(source_id).get()
        )
        source_data = source_snapshot.to_dict() if source_snapshot.exists else None
        if (
            source_data is None
            or source_data.get("status") != JobStatus.completed.value
            or source_data.get("checksum") != source_checksum
        ):
            raise RuntimeError(
                f"Source inventory {source_id} was deleted or modified during the copy."
            )

        try:
            await update_document_async(
                COLLECTION,
                new_id,
                {"status": JobStatus.completed.value, "modified_on": datetime.now()},
            )
        except NotFound:
            # The new inventory was deleted before the copy finished.
            logger.info(
                "Duplicate target %s no longer exists; skipping completion update",
                new_id,
            )
    except Exception:
        logger.exception("Failed to copy inventory data %s -> %s", source_id, new_id)
        try:
            await update_document_async(
                COLLECTION,
                new_id,
                {
                    "status": JobStatus.failed.value,
                    "modified_on": datetime.now(),
                    "error": {
                        "code": "INVENTORY_DUPLICATE_COPY_FAILED",
                        "message": "Failed to copy inventory data during duplication.",
                        "suggestion": "Retry the duplicate request.",
                        "traceback": traceback.format_exc(),
                    },
                },
            )
        except NotFound:
            # The new inventory was deleted (e.g. cancelled) before the copy
            # finished — there is no document left to mark failed.
            logger.info(
                "Duplicate target %s no longer exists; skipping failure update",
                new_id,
            )


@router.post(
    "/{inventory_id}/duplicate",
    response_model=Inventory,
    status_code=status.HTTP_201_CREATED,
    summary="Duplicate an inventory",
    responses=QUOTA_429_RESPONSE,
)
async def duplicate_inventory(
    request: Request,
    response: Response,
    domain: VerifiedDomain,
    inventory_id: str,
    background_tasks: BackgroundTasks,
    body: DuplicateInventoryRequest | None = None,
):
    """
    # Duplicate an Inventory

    Creates an independent **copy** of a completed inventory under a new ID.
    Use this to branch a scenario: duplicate, then edit the copy in place while
    the original stays untouched.

    This is a true clone, not a re-derivation. The finished data is byte-copied;
    no regeneration is performed. The copy carries over the source's `source`,
    `modifications`, `treatments`, `columns`, `georeference`, and `checksum`
    verbatim — only its `id` and timestamps differ.

    ## Request Body (optional)

    All fields are optional. Any field omitted is carried over from the source.

    - **name**: Name for the copy.
    - **description**: Description for the copy.
    - **tags**: Tags for the copy.

    Send no body at all to copy the metadata unchanged.

    ## Response

    Returns the new Inventory with status `"pending"`. The data is copied in the
    background; the status transitions to `"completed"` once the copy finishes
    (or `"failed"` if it does not). Data endpoints (`/data`) become available
    only after the copy completes. The source inventory is unchanged.

    ## Error Responses

    - **404 Not Found**: The source inventory does not exist, is not owned by the
      caller, or is not in this domain.
    - **422 Unprocessable Content**: The source inventory exists but is not yet
      `completed`, so there is no finished artifact to copy.
    - **429 Too Many Requests**: You have too many active inventory jobs in
      progress (your `max_active_inventories` quota). Wait for jobs to complete
      or delete unneeded inventories, then retry. The response detail names the
      exact `quota` and includes a `Retry-After` header.
    """
    owner_id = request.state.id
    domain_id = domain["id"]

    await enforce_create_quotas(COLLECTION, request)

    # Source must exist, be owned, in this domain, and completed.
    _, source_snapshot = await get_document_async(
        COLLECTION,
        inventory_id,
        owner_id=owner_id,
        domain_id=domain_id,
        document_status="completed",
    )
    source_data = source_snapshot.to_dict()

    overrides = body or DuplicateInventoryRequest()
    new_inventory_id = uuid.uuid4().hex
    request_time = datetime.now()

    inventory_data = {
        # Carry over source, checksum, modifications, treatments, columns,
        # georeference, and type verbatim; override identity, timestamps,
        # transient status fields, and any supplied metadata.
        **source_data,
        "id": new_inventory_id,
        "owner_id": owner_id,
        "created_on": request_time,
        "modified_on": request_time,
        "status": JobStatus.pending.value,
        "progress": None,
        "error": None,
        "name": (
            overrides.name
            if overrides.name is not None
            else source_data.get("name", "")
        ),
        "description": (
            overrides.description
            if overrides.description is not None
            else source_data.get("description", "")
        ),
        "tags": (
            overrides.tags
            if overrides.tags is not None
            else source_data.get("tags", [])
        ),
    }
    # A direct call makes the copy, so the copy belongs to no workflow.
    inventory_data.pop("workflow_id", None)

    # Write the document before constructing the response model: the Inventory
    # before-validator decodes stringified modification/treatment coordinates in
    # place, so building it first would corrupt the values written to Firestore.
    await set_document_async(COLLECTION, new_inventory_id, inventory_data)
    background_tasks.add_task(
        _copy_inventory_data,
        inventory_id,
        new_inventory_id,
        source_data.get("checksum"),
    )
    register_dispatch(request, response, background_tasks)

    return Inventory(**inventory_data)


@router.get(
    "/{inventory_id}/data/metadata",
    response_model=InventoryDataMetadata,
    status_code=status.HTTP_200_OK,
    summary="Get inventory data metadata",
)
async def get_inventory_data_metadata(
    request: Request,
    domain: VerifiedDomain,
    inventory_id: str,
):
    """
    # Get Inventory Data Metadata

    Returns partition count, total rows, per-partition row counts, and column
    names for a completed inventory. Reads only the `_metadata` file from GCS
    (cached after first access).

    ## Path Parameters

    - **domain_id**: The domain the inventory belongs to.
    - **inventory_id**: The unique identifier of the inventory.

    ## Response

    - **inventory_id**: The inventory ID.
    - **num_partitions**: Number of Parquet partitions.
    - **total_rows**: Total row count across all partitions.
    - **columns**: List of column names.
    - **partitions**: Per-partition index and row count.

    ## Error Responses

    - **404 Not Found**: Inventory does not exist or user does not have access.
    - **422 Unprocessable Entity**: Inventory is not completed, or metadata
      file is not available.
    """
    _, snapshot = await get_document_async(
        COLLECTION,
        inventory_id,
        owner_id=request.state.id,
        domain_id=domain["id"],
        document_status="completed",
    )
    checksum = (snapshot.to_dict() or {}).get("checksum")

    try:
        meta = await get_inventory_metadata(inventory_id, checksum)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Inventory data metadata not available. "
                "Re-create the inventory to enable data streaming."
            ),
        )

    return InventoryDataMetadata(
        inventory_id=inventory_id,
        num_partitions=meta.num_partitions,
        total_rows=meta.total_rows,
        columns=meta.columns,
        partitions=[
            InventoryPartitionInfo(index=p.index, num_rows=p.num_rows)
            for p in meta.partitions
        ],
    )


async def _read_inventory_partition(
    request: Request,
    domain: VerifiedDomain,
    inventory_id: str,
    partition_index: int,
    columns: str | None,
    read=read_partition,
):
    """Authorize, validate, and read one partition of an inventory's Parquet
    data with ``read``. Returns what ``read`` returns (a dataframe by default)
    alongside the inventory metadata.
    """
    _, snapshot = await get_document_async(
        COLLECTION,
        inventory_id,
        owner_id=request.state.id,
        domain_id=domain["id"],
        document_status="completed",
    )
    checksum = (snapshot.to_dict() or {}).get("checksum")

    try:
        meta = await get_inventory_metadata(inventory_id, checksum)
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Inventory data metadata not available. "
                "Re-create the inventory to enable data streaming."
            ),
        )

    if partition_index >= meta.num_partitions:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Partition index {partition_index} out of range. "
                f"Inventory has {meta.num_partitions} partitions "
                f"(0-{meta.num_partitions - 1})."
            ),
        )

    requested_columns = None
    if columns:
        requested_columns = [c.strip() for c in columns.split(",")]
        missing = [c for c in requested_columns if c not in meta.columns]
        if missing:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(f"Columns not found: {missing}. Available: {meta.columns}"),
            )

    partition = meta.partitions[partition_index]
    data = await read(inventory_id, partition, columns=requested_columns)
    return data, meta


@router.get(
    "/{inventory_id}/data/{partition_index}",
    response_model=InventoryDataResponse,
    status_code=status.HTTP_200_OK,
    summary="Get inventory data for a partition (JSON)",
)
async def get_inventory_data_json(
    request: Request,
    domain: VerifiedDomain,
    inventory_id: str,
    partition_index: int = Path(..., ge=0, description="Zero-based partition index."),
    json_orientation: InventoryJsonOrientation = Query(
        InventoryJsonOrientation.split,
        description="JSON orientation.",
    ),
    columns: str | None = Query(None, description="Comma-separated column subset."),
):
    """
    # Get Inventory Data (JSON)

    Reads a single partition of a completed inventory's Parquet data on GCS and
    returns the tree records as a JSON payload — either a compact columnar
    layout or self-describing row objects, selected via `json_orientation`.

    For a CSV body, use the CSV variant of this endpoint (append `/csv`).

    ## Path Parameters

    - **domain_id**: The domain the inventory belongs to.
    - **inventory_id**: The unique identifier of the inventory.
    - **partition_index**: Zero-based partition index.

    ## Query Parameters

    - **json_orientation**: JSON layout: `split` (default, compact) or
      `records` (self-describing).
    - **columns**: Comma-separated column subset (default: all).

    ## Response

    **split** (default): column names + 2D array of values.

    **records**: list of row objects.

    ## Error Responses

    - **404 Not Found**: Inventory does not exist or user does not have access.
    - **422 Unprocessable Entity**: Inventory not completed, partition index
      out of range, invalid column names, or metadata not available.
    """
    df, _ = await _read_inventory_partition(
        request, domain, inventory_id, partition_index, columns
    )

    body = await asyncio.to_thread(
        _inventory_json_body, df, partition_index, json_orientation
    )
    return Response(content=body, media_type="application/json")


def _inventory_json_body(
    df, partition_index: int, json_orientation: InventoryJsonOrientation
) -> str:
    if json_orientation == InventoryJsonOrientation.records:
        data = df.to_dict(orient="records")
    else:
        data = df.to_dict(orient="split")["data"]

    return InventoryDataResponse(
        partition=partition_index,
        num_rows=len(df),
        columns=list(df.columns),
        data=data,
    ).model_dump_json()


class CsvResponse(Response):
    """Response class carrying the CSV media type, so the route documents
    ``text/csv`` alone rather than inheriting the default ``application/json``.
    """

    media_type = "text/csv"


@router.get(
    "/{inventory_id}/data/{partition_index}/csv",
    status_code=status.HTTP_200_OK,
    summary="Get inventory data for a partition (CSV)",
    response_class=CsvResponse,
)
async def get_inventory_data_csv(
    request: Request,
    domain: VerifiedDomain,
    inventory_id: str,
    partition_index: int = Path(..., ge=0, description="Zero-based partition index."),
    columns: str | None = Query(None, description="Comma-separated column subset."),
):
    """
    # Get Inventory Data (CSV)

    Reads a single partition of a completed inventory's Parquet data on GCS and
    returns the tree records as a `text/csv` body with a header row. Use this
    when you want to hand the response straight to a CSV reader.

    For a structured JSON payload, use the JSON variant of this endpoint (drop
    the trailing `/csv`).

    ## Path Parameters

    - **domain_id**: The domain the inventory belongs to.
    - **inventory_id**: The unique identifier of the inventory.
    - **partition_index**: Zero-based partition index.

    ## Query Parameters

    - **columns**: Comma-separated column subset (default: all).

    ## Response

    A `text/csv` body, with partition metadata in these response headers:

    - `X-Partition-Index`: the partition this body came from.
    - `X-Row-Count`: rows in this partition.
    - `X-Total-Rows`: rows across all partitions of the inventory.
    - `X-Num-Partitions`: total number of partitions.

    ## Error Responses

    - **404 Not Found**: Inventory does not exist or user does not have access.
    - **422 Unprocessable Entity**: Inventory not completed, partition index
      out of range, invalid column names, or metadata not available.
    """
    table, meta = await _read_inventory_partition(
        request, domain, inventory_id, partition_index, columns, read_partition_table
    )

    content = await asyncio.to_thread(_inventory_csv_body, table)
    return CsvResponse(
        content=content,
        headers={
            "X-Partition-Index": str(partition_index),
            "X-Row-Count": str(table.num_rows),
            "X-Total-Rows": str(meta.total_rows),
            "X-Num-Partitions": str(meta.num_partitions),
        },
    )


def _inventory_csv_body(table: pa.Table) -> bytes:
    # write_csv writes a null in a one-column table as a blank line, which CSV
    # readers skip; pandas writes it as "".
    if table.num_columns == 1 and table.column(0).null_count:
        return table.to_pandas().to_csv(index=False).encode()
    buf = io.BytesIO()
    pacsv.write_csv(table, buf)
    return buf.getvalue()


router.include_router(tree_router, prefix="/tree")
router.include_router(modifications_router, prefix="/{inventory_id}/modifications")
router.include_router(treatments_router, prefix="/{inventory_id}/treatments")
router.include_router(exports_router, prefix="/{inventory_id}/exports")
