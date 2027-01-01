"""
api/v2/resources/workflows/router.py

Router for the Workflow resource. The workflow and node endpoints only save. Run
accepts the nodes, and the signal path starts the nodes that are ready.
"""

import asyncio
import uuid
from collections import Counter
from datetime import UTC, datetime
from typing import Annotated

from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Query,
    Request,
    Security,
    status,
)
from fastapi.security import HTTPAuthorizationCredentials
from google.cloud.firestore import AsyncTransaction

from api.auth import API_KEY_HEADER, AUTH_BEARER, authenticate_user
from api.db.documents import (
    get_document_async,
    list_documents_async,
    update_document_async,
)
from api.dependencies import VerifiedDomain
from api.quota import QUOTA_429_RESPONSE, enforce_create_quotas
from api.resources.workflows.examples import (
    CREATE_WORKFLOW_NODE_OPENAPI_EXAMPLES,
    CREATE_WORKFLOW_OPENAPI_EXAMPLES,
    UPDATE_WORKFLOW_OPENAPI_EXAMPLES,
)
from api.resources.workflows.run import (
    SET_BACK_FIELDS,
    advance,
    delete_unfinished,
    jobs_of,
    nodes_after,
    request_owner,
    set_back,
    show_jobs,
    start_run,
)
from api.resources.workflows.schema import (
    MAX_NODES,
    CreateWorkflowNodeRequest,
    CreateWorkflowRequest,
    ListWorkflowsResponse,
    UpdateWorkflowNodeRequest,
    UpdateWorkflowRequest,
    Workflow,
    WorkflowNode,
    WorkflowNodeCounts,
    WorkflowNodeStatus,
    WorkflowSortField,
    WorkflowStatus,
    WorkflowSummary,
)
from api.resources.workflows.storage import (
    create_node,
    create_workflow_documents,
    delete_node,
    delete_workflow_documents,
    edit_nodes,
    node_changes,
    read_node,
    read_nodes,
    update_node,
)
from api.resources.workflows.validate import (
    check_graph,
    check_ids,
    check_loops,
    check_node,
    check_sources,
    node_label,
    resolve_labels,
)
from api.schema import SortOrder
from api.tasks import skip_dispatch
from lib.config import WORKFLOWS_COLLECTION

router = APIRouter()
wildcard_router = APIRouter()
# The signal path. The app includes this router with no key check.
signal_router = APIRouter()

# The fields of a node that decide its result. A change of one of them sets
# the node, and the nodes after it, back to waiting.
_CALL_FIELDS = {"path", "body", "edges"}


def _new_node(node: dict, now: datetime) -> dict:
    """A checked node of a request, with the fields that the server fills."""
    return {
        **node,
        "status": WorkflowNodeStatus.waiting,
        "progress": None,
        "error": None,
        "resource_id": None,
        "resource_type": None,
        "edited": False,
        "created_on": now,
        "modified_on": now,
    }


def _count_nodes(nodes: list[dict]) -> WorkflowNodeCounts:
    return WorkflowNodeCounts(**Counter(node["status"] for node in nodes))


async def _list_workflows(
    owner_id: str,
    page: int,
    size: int,
    sort_by: WorkflowSortField | None,
    sort_order: SortOrder | None,
    filters: dict | None = None,
) -> ListWorkflowsResponse:
    documents, total_count = await list_documents_async(
        collection=WORKFLOWS_COLLECTION,
        owner_id=owner_id,
        page=page,
        size=size,
        sort_by=sort_by.value if sort_by else None,
        sort_order=sort_order.value if sort_order else None,
        filters=filters,
    )
    nodes = await asyncio.gather(
        *(read_nodes(doc.reference, fields=["status"]) for doc in documents)
    )
    return ListWorkflowsResponse(
        workflows=[
            WorkflowSummary(**doc.to_dict(), node_counts=_count_nodes(doc_nodes))
            for doc, doc_nodes in zip(documents, nodes)
        ],
        current_page=page,
        page_size=size,
        total_items=total_count,
    )


@wildcard_router.get(
    "",
    response_model=ListWorkflowsResponse,
    status_code=status.HTTP_200_OK,
    summary="List workflows across all domains (preview)",
)
async def list_workflows_cross_domain(
    request: Request,
    page: int = Query(
        0,
        ge=0,
        description="The page number to retrieve (zero-indexed).",
    ),
    size: int = Query(
        100,
        ge=1,
        le=100,
        description="The number of workflows to retrieve per page.",
    ),
    sort_by: WorkflowSortField | None = Query(
        None,
        description="The field to sort results by.",
    ),
    sort_order: SortOrder | None = Query(
        None,
        description="The order to sort results (ascending or descending).",
    ),
) -> ListWorkflowsResponse:
    """
    # List Workflows Endpoint

    Retrieves a paginated list of your workflows in all domains.

    ## Query Parameters

    - **page**: (integer, optional) Page number (zero-indexed). Default: 0.
    - **size**: (integer, optional) Items per page (1-100). Default: 100.
    - **sort_by**: (string, optional) Field to sort by: `created_on`, `modified_on`, `name`.
    - **sort_order**: (string, optional) Sort direction: `ascending`, `descending`.

    ## Response

    Each workflow has the number of its nodes with each status, in
    `node_counts`, but not the nodes. To get the nodes, get the workflow by ID.
    """
    return await _list_workflows(request.state.id, page, size, sort_by, sort_order)


@router.get(
    "",
    response_model=ListWorkflowsResponse,
    status_code=status.HTTP_200_OK,
    summary="List all workflows (preview)",
)
async def list_workflows(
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
        le=100,
        description="The number of workflows to retrieve per page.",
    ),
    sort_by: WorkflowSortField | None = Query(
        None,
        description="The field to sort results by.",
    ),
    sort_order: SortOrder | None = Query(
        None,
        description="The order to sort results (ascending or descending).",
    ),
) -> ListWorkflowsResponse:
    """
    # List Workflows Endpoint

    Retrieves a paginated list of the workflows in a domain.

    ## Path Parameters

    - **domain_id**: (string) The domain to list workflows for.

    ## Query Parameters

    - **page**: (integer, optional) Page number (zero-indexed). Default: 0.
    - **size**: (integer, optional) Items per page (1-100). Default: 100.
    - **sort_by**: (string, optional) Field to sort by: `created_on`, `modified_on`, `name`.
    - **sort_order**: (string, optional) Sort direction: `ascending`, `descending`.

    ## Response

    Each workflow has the number of its nodes with each status, in
    `node_counts`, but not the nodes. To get the nodes, get the workflow by ID.
    """
    return await _list_workflows(
        request.state.id,
        page,
        size,
        sort_by,
        sort_order,
        filters={"domain_id": domain["id"]},
    )


@router.post(
    "",
    response_model=Workflow,
    status_code=status.HTTP_201_CREATED,
    summary="Create a workflow (preview)",
    responses=QUOTA_429_RESPONSE,
)
async def create_workflow(
    request: Request,
    domain: VerifiedDomain,
    body: Annotated[
        CreateWorkflowRequest,
        Body(openapi_examples=CREATE_WORKFLOW_OPENAPI_EXAMPLES),
    ],
) -> Workflow:
    """
    # Create Workflow Endpoint

    Saves a set of connected API calls for a domain. **This endpoint is a
    preview and can change.** Creating a workflow does not start any work.

    ## What is a Workflow?

    A workflow holds **nodes**. Each node is one API call that makes one
    resource: a grid, an inventory, a feature, a point cloud or an export. A
    node can need the results of earlier nodes. Each such need is an **edge**,
    which names the earlier node and the field that the ID of its result fills.

    ## Path Parameters

    - **domain_id**: (string) The domain that the workflow is for.

    ## Request Body

    - **name**, **description**, **tags**: (optional) Your own labels.
    - **keep_old_results**: (boolean, optional) Whether to keep the old result
      of a node when a new one replaces it. Default: false.
    - **nodes**: (array, optional) The nodes, 50 at most. Each node has:
      - **temp_id**: (string) A label that other nodes in this request use to
        refer to this node. It is not saved.
      - **name**: (string) The name of the node.
      - **group**: (string, required) `features`, `fuel.surface`,
        `fuel.canopy`, `fuel_moisture`, `topography` or `output`.
      - **path**: (string, required) The path of the call, with the ID of this
        domain.
      - **body**: (object) The request body of the call, without the fields
        that edges fill.
      - **auto**: (boolean) False makes the node wait for you. Default: true.
      - **edges**: (array) The earlier nodes that this node needs.

    ## Edges

    An edge has a `source_node_id`, which holds the `temp_id` of the earlier
    node, and a `field`, which can be:

    - A field of the body: `source_chm_grid_id`.
    - A nested field, with list positions that count from 0:
      `modifications.0.conditions.0.feature_id`.
    - A name in braces in the path. For the path
      `/v2/domains/{your domain ID}/inventories/{inventory_id}/exports/csv`,
      the field is `inventory_id`.

    To use a resource that already exists, put its ID in the body or the path,
    with no edge.

    ## Which Calls Can Be Nodes

    Any `POST` that makes one new resource in this domain. File uploads,
    GeoJSON uploads, copies (`duplicate`), creating a domain, and calls that
    change an existing resource (such as modifications) cannot be nodes. Upload
    files first, and use the ID of the uploaded resource.

    ## Response

    Returns the workflow with status `draft`. Every node has a real `id` and
    the status `waiting`. The nodes are in the order of the request, so you can
    match them with your labels.

    ## Error Responses

    - **403 Forbidden**: Guest accounts cannot create workflows.
    - **404 Not Found**: The domain does not exist or you do not have access.
    - **422 Unprocessable Entity**: The message names the node with the
      problem. For example, a path points to another domain, an edge names a
      node that does not exist, an edge fills a place that already has a value,
      two edges fill one field, or the nodes form a loop. The bodies are not
      checked against their endpoints, so you can save an incomplete workflow.
    """
    if request.state.is_guest:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Guest accounts cannot create workflows. Create an account to "
                "save a workflow."
            ),
        )
    await enforce_create_quotas(WORKFLOWS_COLLECTION, request, dispatch=False)

    data = body.model_dump()
    nodes = resolve_labels(data.pop("nodes"))
    check_graph(nodes, domain["id"], request.app.routes)

    now = datetime.now(UTC)
    nodes = [_new_node(node, now) for node in nodes]
    workflow = {
        **data,
        "id": uuid.uuid4().hex,
        "domain_id": domain["id"],
        "owner_id": request.state.id,
        "status": WorkflowStatus.draft,
        "created_on": now,
        "modified_on": now,
    }
    await create_workflow_documents(workflow, nodes)

    return Workflow(**workflow, node_counts=_count_nodes(nodes), nodes=nodes)


@router.get(
    "/{workflow_id}",
    response_model=Workflow,
    status_code=status.HTTP_200_OK,
    summary="Get a workflow by ID (preview)",
)
async def get_workflow(
    request: Request,
    domain: VerifiedDomain,
    workflow_id: str,
) -> Workflow:
    """
    # Get Workflow Endpoint

    Retrieves a workflow with all its nodes. A node whose job is in progress
    shows the status and the progress of that job at the time of the request.

    ## Path Parameters

    - **domain_id**: (string) The domain the workflow belongs to.
    - **workflow_id**: (string) The unique identifier of the workflow.

    ## Error Responses

    - **404 Not Found**: The workflow does not exist or you do not have access.
    """
    ref, snapshot = await get_document_async(
        WORKFLOWS_COLLECTION,
        workflow_id,
        owner_id=request.state.id,
        domain_id=domain["id"],
    )
    nodes = await read_nodes(ref)
    await show_jobs(nodes)
    return Workflow(**snapshot.to_dict(), node_counts=_count_nodes(nodes), nodes=nodes)


@router.patch(
    "/{workflow_id}",
    response_model=Workflow,
    status_code=status.HTTP_200_OK,
    summary="Update a workflow (preview)",
)
async def update_workflow(
    request: Request,
    domain: VerifiedDomain,
    workflow_id: str,
    body: Annotated[
        UpdateWorkflowRequest,
        Body(openapi_examples=UPDATE_WORKFLOW_OPENAPI_EXAMPLES),
    ],
) -> Workflow:
    """
    # Update Workflow Endpoint

    Changes the name, the description, the tags, the settings or the nodes of a
    workflow. Only the fields that you send change. This only saves the change:
    it does not start any work.

    ## Path Parameters

    - **domain_id**: (string) The domain the workflow belongs to.
    - **workflow_id**: (string) The unique identifier of the workflow.

    ## Request Body

    All fields are optional:

    - **name**: (string) New name for the workflow.
    - **description**: (string) New description.
    - **tags**: (array of strings) New tags (replaces existing).
    - **keep_old_results**: (boolean) Whether to keep the old result of a node
      when a new one replaces it.
    - **nodes**: (array) The complete new list of nodes, 50 at most. If you
      leave it out or send null, the nodes stay as they are. An empty list
      removes every node.

    ## Changing Several Nodes

    Send `nodes` to add, change and remove nodes in one request. All of the
    request is saved, or none of it. The list replaces the saved nodes:

    - **A node with an `id`** stays. It keeps its `id` and its result, and takes
      the values in the request.
    - **A node without an `id`** is new. It can have a `temp_id`.
    - **A saved node that is not in the list** is removed. Its finished result
      is kept.

    Write each node in full, with the same fields as in
    `POST /v2/domains/{domain_id}/workflows`. A field that you leave out gets
    its default. The simplest way is to get the workflow, edit its `nodes`, and
    send them back: the fields that the server fills, such as `status`, are
    ignored.

    In an edge, `source_node_id` is the `id` or the `temp_id` of a node in the
    same request.

    If two requests change the same workflow, the last one wins. A list that
    you send removes the nodes that someone else added after you read it.

    ## After a Run

    If you change the `path`, the `body` or the `edges` of a node, that node
    and each node that needs it go back to `waiting`. A change of the other
    fields, such as `name`, sets no node back. A node that goes back keeps its
    result until a new one is ready. To make the new results, run the workflow.

    Finished results are kept. If a node that goes back or is removed has a job
    in progress, the result of that job is deleted, which stops the job.

    ## Response

    Returns the workflow with all its nodes. If you sent `nodes`, they are in
    the order of the request, so you can match the new ones with your labels.

    ## Error Responses

    - **404 Not Found**: The workflow does not exist or you do not have access.
    - **422 Unprocessable Entity**: The message names the node with the
      problem. An `id` is not in this workflow or appears twice, an edge names a
      node that is not in the request, or a node fails a check of
      `POST /v2/domains/{domain_id}/workflows`.
    """
    ref, snapshot = await get_document_async(
        WORKFLOWS_COLLECTION,
        workflow_id,
        owner_id=request.state.id,
        domain_id=domain["id"],
    )
    update_data = body.model_dump(exclude={"nodes"}, exclude_none=True)
    if body.nodes is None:
        update_data["modified_on"] = datetime.now(UTC)
        await update_document_async(
            collection=WORKFLOWS_COLLECTION,
            document_id=workflow_id,
            data=update_data,
        )
        nodes = await read_nodes(ref)
    else:
        sent_ids = {node.id for node in body.nodes if node.id is not None}
        sent = resolve_labels([node.model_dump() for node in body.nodes])
        check_graph(sent, domain["id"], request.app.routes)

        async def replace(
            transaction: AsyncTransaction, now: datetime
        ) -> tuple[datetime, list[dict], list[tuple[str, str]]]:
            saved = {
                node["id"]: node
                for node in await read_nodes(ref, transaction=transaction)
            }
            check_ids(sent, sent_ids, saved.keys())
            nodes = []
            made_differently = set()
            for node in sent:
                if old := saved.get(node["id"]):
                    changes = node_changes(old, node)
                    # A node that is sent again with no change is not written.
                    if changes:
                        if changes.keys() & _CALL_FIELDS:
                            made_differently.add(node["id"])
                        changes["modified_on"] = now
                        update_node(ref, node["id"], changes, transaction)
                    node = {**old, **changes}
                else:
                    node = _new_node(node, now)
                    create_node(ref, node, transaction)
                nodes.append(node)
            removed = saved.keys() - sent_ids
            for node_id in removed:
                delete_node(ref, node_id, transaction)
            # A node that needed a removed node has new edges, so it is in
            # made_differently too.
            again = made_differently | nodes_after(made_differently, nodes)
            dropped = set_back(ref, nodes, again, transaction, now)
            # A removed node is not set back, so its job is not in that list.
            dropped += jobs_of(saved[node_id] for node_id in removed)
            return now, nodes, dropped

        update_data["modified_on"], nodes, dropped = await edit_nodes(
            ref, replace, update_data
        )
        await delete_unfinished(
            request.app, request_owner(request), domain["id"], dropped
        )

    workflow = {**snapshot.to_dict(), **update_data}
    return Workflow(**workflow, node_counts=_count_nodes(nodes), nodes=nodes)


@router.delete(
    "/{workflow_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a workflow (preview)",
)
async def delete_workflow(
    request: Request,
    domain: VerifiedDomain,
    workflow_id: str,
):
    """
    # Delete Workflow Endpoint

    Permanently deletes a workflow and its nodes. The finished results of the
    nodes are kept: delete them separately. The result of a job that is still
    in progress is deleted, which stops the job.

    ## Path Parameters

    - **domain_id**: (string) The domain the workflow belongs to.
    - **workflow_id**: (string) The unique identifier of the workflow.

    ## Error Responses

    - **404 Not Found**: The workflow does not exist or you do not have access.
    """
    ref, _ = await get_document_async(
        WORKFLOWS_COLLECTION,
        workflow_id,
        owner_id=request.state.id,
        domain_id=domain["id"],
    )
    nodes = await delete_workflow_documents(ref)
    await delete_unfinished(
        request.app, request_owner(request), domain["id"], jobs_of(nodes)
    )


@router.post(
    "/{workflow_id}/run",
    response_model=Workflow,
    status_code=status.HTTP_200_OK,
    summary="Run a workflow (preview)",
)
async def run_workflow(
    request: Request,
    domain: VerifiedDomain,
    workflow_id: str,
) -> Workflow:
    """
    # Run Workflow Endpoint

    Starts the work of a workflow. The server makes the result of each node,
    and a node starts when the results that it needs are ready. You do not have
    to stay connected. The request has no body.

    ## What Run Does

    1. It checks every node. If it finds a problem, it starts nothing.
    2. It sets each node that is `waiting`, `paused` or `failed` to `pending`.
       A `pending` node starts by itself when its turn comes.
    3. It answers at once. To follow the work, get the workflow again.

    A `completed` node is not made again. The exception is a node whose result
    was deleted: Run makes that result again, and then the result of each node
    that needs it.
    If one of those nodes has a job in progress, the result of that job is
    deleted, which stops the job.

    When the turn of a node with `auto` off comes, the node becomes `paused`.
    To continue, set `auto` to true and run the workflow again.

    You can run a workflow again at any time. A node that already started does
    not start a second time.

    ## Path Parameters

    - **domain_id**: (string) The domain the workflow belongs to.
    - **workflow_id**: (string) The unique identifier of the workflow.

    ## Response

    Returns the workflow with the status `started` and all its nodes.

    ## Error Responses

    - **404 Not Found**: The workflow does not exist or you do not have access.
    - **422 Unprocessable Entity**: The check found problems, and nothing
      started. `detail` is a list of all the problems. Each problem has `loc`,
      `msg` and `type`. The `loc` starts with `"nodes"` and the ID of the node.
      The rest says where the problem is in the node. For a problem of the path
      or the body, it is the `loc` that the endpoint of the node gives, for
      example `["nodes", "<node id>", "body", "resolution"]`. For a problem of
      an edge, it is `"edges"` and the position of the edge.
    """
    ref, snapshot = await get_document_async(
        WORKFLOWS_COLLECTION,
        workflow_id,
        owner_id=request.state.id,
        domain_id=domain["id"],
    )
    changes, nodes, dropped = await start_run(
        ref, domain["id"], request.app.routes, request.state.access
    )
    await delete_unfinished(request.app, request_owner(request), domain["id"], dropped)
    workflow = {**snapshot.to_dict(), **changes}
    return Workflow(**workflow, node_counts=_count_nodes(nodes), nodes=nodes)


@router.post(
    "/{workflow_id}/nodes",
    response_model=WorkflowNode,
    status_code=status.HTTP_201_CREATED,
    summary="Add a node to a workflow (preview)",
)
async def create_workflow_node(
    request: Request,
    domain: VerifiedDomain,
    workflow_id: str,
    body: Annotated[
        CreateWorkflowNodeRequest,
        Body(openapi_examples=CREATE_WORKFLOW_NODE_OPENAPI_EXAMPLES),
    ],
) -> WorkflowNode:
    """
    # Create Workflow Node Endpoint

    Adds one node to a workflow. This only saves the node: it does not start any
    work, and it does not change the other nodes.

    ## Path Parameters

    - **domain_id**: (string) The domain the workflow belongs to.
    - **workflow_id**: (string) The unique identifier of the workflow.

    ## Request Body

    The same fields as a node in `POST /v2/domains/{domain_id}/workflows`, with
    two differences: there is no `temp_id`, and `source_node_id` in an edge is
    the real `id` of a node in this workflow.

    ## Response

    Returns the new node, with the status `waiting`.

    ## Error Responses

    - **404 Not Found**: The workflow does not exist or you do not have access.
    - **422 Unprocessable Entity**: The path cannot be a node, an edge names a
      node that is not in this workflow, an edge does not fit the path or the
      body, or the workflow already has 50 nodes.
    """
    ref, _ = await get_document_async(
        WORKFLOWS_COLLECTION,
        workflow_id,
        owner_id=request.state.id,
        domain_id=domain["id"],
    )
    sent = {"id": uuid.uuid4().hex, **body.model_dump()}
    # The caller does not know the new ID, so an error cannot use it as a name.
    label = node_label(sent, position=0)
    check_node(label, sent, domain["id"], request.app.routes)

    async def add(transaction: AsyncTransaction, now: datetime) -> dict:
        saved = await read_nodes(ref, ["id"], transaction)
        if len(saved) >= MAX_NODES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"A workflow can have {MAX_NODES} nodes at most.",
            )
        # Nothing can need the new node yet, so it cannot make a loop.
        check_sources(label, sent["edges"], {node["id"] for node in saved})
        node = _new_node(sent, now)
        create_node(ref, node, transaction)
        return node

    return WorkflowNode(**await edit_nodes(ref, add))


@router.patch(
    "/{workflow_id}/nodes/{node_id}",
    response_model=WorkflowNode,
    status_code=status.HTTP_200_OK,
    summary="Change a node of a workflow (preview)",
)
async def update_workflow_node(
    request: Request,
    domain: VerifiedDomain,
    workflow_id: str,
    node_id: str,
    body: UpdateWorkflowNodeRequest,
) -> WorkflowNode:
    """
    # Update Workflow Node Endpoint

    Changes one node of a workflow. This only saves the change: it does not
    start any work.

    If you change the `path`, the `body` or the `edges`, the node and each node
    that needs it go back to `waiting`. A change of the other fields, such as
    `name`, sets no node back. A node that goes back keeps its result until a
    new one is ready. To make the new results, run the workflow.

    Finished results are kept. If a node that goes back has a job in progress,
    the result of that job is deleted, which stops the job.

    ## Path Parameters

    - **domain_id**: (string) The domain the workflow belongs to.
    - **workflow_id**: (string) The unique identifier of the workflow.
    - **node_id**: (string) The unique identifier of the node.

    ## Request Body

    All fields are optional, and only the fields that you send change:

    - **name**, **group**, **path**, **auto**: The new value.
    - **body**: The new body. It replaces the whole body.
    - **edges**: The new edges. They replace all the edges of the node.

    If you change the order of a list in the body, send the edges that point
    into that list in the same request. If you replace a name in braces in the
    path with a real ID, send the edges without the one that filled it.

    To change several nodes in one request, send the new list of nodes to
    `PATCH /v2/domains/{domain_id}/workflows/{workflow_id}`.

    ## Response

    Returns the changed node.

    ## Error Responses

    - **404 Not Found**: The workflow or the node does not exist, or you do not
      have access.
    - **422 Unprocessable Entity**: The path cannot be a node, an edge names a
      node that is not in this workflow, an edge does not fit the path or the
      body, or the nodes would form a loop.
    """
    ref, _ = await get_document_async(
        WORKFLOWS_COLLECTION,
        workflow_id,
        owner_id=request.state.id,
        domain_id=domain["id"],
    )
    update_data = body.model_dump(exclude_none=True)

    async def change(
        transaction: AsyncTransaction, now: datetime
    ) -> tuple[dict, list[tuple[str, str]]]:
        old = await read_node(ref, node_id, transaction)
        node = {**old, **update_data, "modified_on": now}
        label = node_label(node)
        if update_data.keys() & _CALL_FIELDS:
            check_node(label, node, domain["id"], request.app.routes)
        made_differently = bool(node_changes(old, update_data).keys() & _CALL_FIELDS)
        if "edges" in update_data or made_differently:
            saved = await read_nodes(ref, ["name", *SET_BACK_FIELDS], transaction)
            nodes = [node if other["id"] == node_id else other for other in saved]
        # Only new edges are checked against the other nodes: a node with an
        # edge to a removed node can still get a new name.
        if "edges" in update_data:
            check_sources(label, node["edges"], {other["id"] for other in nodes})
            check_loops(nodes, [node_label(other) for other in nodes])
        update_node(ref, node_id, {**update_data, "modified_on": now}, transaction)
        dropped = []
        if made_differently:
            again = {node_id} | nodes_after({node_id}, nodes)
            dropped = set_back(ref, nodes, again, transaction, now)
        return node, dropped

    node, dropped = await edit_nodes(ref, change)
    await delete_unfinished(request.app, request_owner(request), domain["id"], dropped)
    return WorkflowNode(**node)


@router.delete(
    "/{workflow_id}/nodes/{node_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Remove a node from a workflow (preview)",
)
async def delete_workflow_node(
    request: Request,
    domain: VerifiedDomain,
    workflow_id: str,
    node_id: str,
):
    """
    # Delete Workflow Node Endpoint

    Removes one node from a workflow. The finished result of the node is kept:
    delete it separately.

    You can remove a node that other nodes need. Those nodes keep their edges to
    the removed node until you change them. Each node that needs the removed
    node goes back to `waiting`, and keeps its result.

    If the removed node, or a node that goes back, has a job in progress, the
    result of that job is deleted, which stops the job.

    ## Path Parameters

    - **domain_id**: (string) The domain the workflow belongs to.
    - **workflow_id**: (string) The unique identifier of the workflow.
    - **node_id**: (string) The unique identifier of the node.

    ## Error Responses

    - **404 Not Found**: The workflow or the node does not exist, or you do not
      have access.
    """
    ref, _ = await get_document_async(
        WORKFLOWS_COLLECTION,
        workflow_id,
        owner_id=request.state.id,
        domain_id=domain["id"],
    )

    async def remove(
        transaction: AsyncTransaction, now: datetime
    ) -> list[tuple[str, str]]:
        removed = await read_node(ref, node_id, transaction)
        nodes = await read_nodes(ref, SET_BACK_FIELDS, transaction)
        delete_node(ref, node_id, transaction)
        after = nodes_after({node_id}, nodes)
        # The removed node is not set back, so its job is not in that list.
        return jobs_of([removed]) + set_back(ref, nodes, after, transaction, now)

    dropped = await edit_nodes(ref, remove)
    await delete_unfinished(request.app, request_owner(request), domain["id"], dropped)


async def _key_for_the_skip_header(
    request: Request,
    api_key: str = Security(API_KEY_HEADER),
    bearer: HTTPAuthorizationCredentials = Security(AUTH_BEARER),
) -> None:
    """The skip header starts no worker, so a caller with no key cannot use it."""
    if skip_dispatch.get():
        await authenticate_user(request, api_key, bearer)


@signal_router.post(
    "/{workflow_id}/advance",
    status_code=status.HTTP_204_NO_CONTENT,
    include_in_schema=False,
    dependencies=[Depends(_key_for_the_skip_header)],
)
async def advance_workflow(request: Request, workflow_id: str):
    """Start the nodes of a workflow that are ready.

    A worker adds this call to the signal queue when a job of the workflow ends.
    A worker has no key, so the path checks none. An unknown ID does nothing.
    Only the skip header of the tests needs a key.
    A 409 makes the queue send the signal again. A 429 does that too, but it
    also makes Cloud Tasks slow the queue for every workflow.
    """
    if await advance(request.app, workflow_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "The owner of the workflow has too many jobs in progress. Send "
                "the signal again."
            ),
        )
