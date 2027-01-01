"""
api/v2/resources/workflows/schema.py

Schema models for the Workflow resource and its nodes.
"""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from api.schema import JobError, JobProgress, PaginatedResponse

MAX_NODES = 50


class WorkflowStatus(StrEnum):
    """Whether someone has run the workflow."""

    draft = "draft"
    started = "started"


class WorkflowNodeStatus(StrEnum):
    """Where a node is in its work. The last four values are those of a job."""

    waiting = "waiting"
    paused = "paused"
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class WorkflowNodeGroup(StrEnum):
    """The part of the workflow that a node belongs to."""

    features = "features"
    fuel_surface = "fuel.surface"
    fuel_canopy = "fuel.canopy"
    fuel_moisture = "fuel_moisture"
    topography = "topography"
    output = "output"


class WorkflowNodeMethod(StrEnum):
    """The HTTP method of a node's call."""

    post = "POST"


class WorkflowResourceType(StrEnum):
    """What the result of a node is."""

    grid = "grid"
    inventory = "inventory"
    feature = "feature"
    pointcloud = "pointcloud"
    export = "export"


class WorkflowSortField(StrEnum):
    """Fields available for sorting workflow list results."""

    created_on = "created_on"
    modified_on = "modified_on"
    name = "name"


class WorkflowEdge(BaseModel):
    """A link from an earlier node. The ID of its result fills one field."""

    source_node_id: str = Field(
        ...,
        max_length=255,
        description=(
            "The node whose result this node needs: its `id`, or its `temp_id` "
            "if the same request adds it with a list of `nodes`."
        ),
    )
    field: str = Field(
        ...,
        max_length=255,
        description=(
            "The field that the ID of the result fills, for example "
            "`source_chm_grid_id`. Use dots for a nested field and count list "
            "positions from 0, for example "
            "`modifications.0.conditions.0.feature_id`. To fill a name in "
            "braces in `path`, use that name, for example `inventory_id`. "
            "Leave the field out of `body`."
        ),
    )


# Descriptions shared by the create, update and response models.
_NAME = "The name of the workflow."
_DESCRIPTION = "A description of the workflow."
_TAGS = "Tags for the workflow."
_KEEP_OLD_RESULTS = (
    "When a node is made again, its old result stays until the new result is "
    "ready. Then false deletes the old result, and true keeps it."
)
_NODE_NAME = "The name of the node, for example `Individual trees`."
_NODE_GROUP = "The part of the workflow that the node belongs to."
_NODE_PATH = (
    "The path of the call, with the real domain ID, for example "
    "`/v2/domains/9f2c41d07e8b4a6c93d15e2f80b7a4c1/inventories/tree/chm`. If "
    "the path needs the ID of a result that does not exist yet, write the name "
    "of that parameter in braces, for example "
    "`/v2/domains/9f2c41d07e8b4a6c93d15e2f80b7a4c1/inventories/{inventory_id}"
    "/exports/csv`, and add an edge that fills it."
)
_NODE_BODY = (
    "The request body of the call, 150,000 characters of JSON at most. Leave "
    "out each field that an edge fills. The body is not checked against the "
    "endpoint when you save it, so you can save an incomplete workflow."
)
_NODE_AUTO = (
    "True starts the node as soon as its inputs are ready. False pauses the "
    "node until you set `auto` to true and run the workflow again."
)
_NODE_EDGES = (
    "The earlier nodes that this node needs, with one edge for each field that "
    "a result fills."
)


class CreateWorkflowNodeRequest(BaseModel):
    """Request body for adding a node to a workflow."""

    name: str = Field("", max_length=255, description=_NODE_NAME)
    group: WorkflowNodeGroup = Field(..., description=_NODE_GROUP)
    method: WorkflowNodeMethod = Field(
        WorkflowNodeMethod.post,
        description="The HTTP method of the call. Only `POST` is supported.",
    )
    path: str = Field(..., max_length=1000, description=_NODE_PATH)
    body: dict[str, Any] = Field(default_factory=dict, description=_NODE_BODY)
    auto: bool = Field(True, description=_NODE_AUTO)
    edges: list[WorkflowEdge] = Field(
        default_factory=list, max_length=100, description=_NODE_EDGES
    )


class CreateWorkflowNode(CreateWorkflowNodeRequest):
    """A new node in a request with a list of nodes."""

    temp_id: str | None = Field(
        None,
        max_length=255,
        description=(
            "A label of your choice for this node, for example "
            "`individual_trees`. The edges of the other nodes in this request "
            "use it as `source_node_id`. It must be unique in the request. It "
            "is not saved: the response has the real node IDs, in the order of "
            "the request."
        ),
    )


class CreateWorkflowRequest(BaseModel):
    """Request body for creating a workflow with all its nodes."""

    name: str = Field("", max_length=255, description=_NAME)
    description: str = Field("", max_length=2000, description=_DESCRIPTION)
    tags: list[str] = Field(default_factory=list, max_length=50, description=_TAGS)
    keep_old_results: bool = Field(False, description=_KEEP_OLD_RESULTS)
    nodes: list[CreateWorkflowNode] = Field(
        default_factory=list,
        max_length=MAX_NODES,
        description="The nodes of the workflow, in any order.",
    )


class UpdateWorkflowNode(CreateWorkflowNode):
    """A node in the request that updates a workflow."""

    id: str | None = Field(
        None,
        max_length=255,
        description=(
            "The `id` of a node of this workflow. The node stays, with its "
            "result, and takes the values in this request. Leave it out to add "
            "a new node."
        ),
    )


class UpdateWorkflowRequest(BaseModel):
    """Request body for updating a workflow. Only the fields that you send change."""

    name: str | None = Field(None, max_length=255, description=_NAME)
    description: str | None = Field(None, max_length=2000, description=_DESCRIPTION)
    tags: list[str] | None = Field(None, max_length=50, description=_TAGS)
    keep_old_results: bool | None = Field(None, description=_KEEP_OLD_RESULTS)
    nodes: list[UpdateWorkflowNode] | None = Field(
        None,
        max_length=MAX_NODES,
        description=(
            "The complete new list of nodes, in any order. A node with an `id` "
            "stays, a node without one is added, and a saved node that is not "
            "in the list is removed. Write each node in full: a field that you "
            "leave out gets its default. An empty list removes every node. If "
            "you leave out `nodes` or send null, the nodes stay as they are."
        ),
    )


class UpdateWorkflowNodeRequest(BaseModel):
    """Request body for changing a node. Only the fields that you send change."""

    name: str | None = Field(None, max_length=255, description=_NODE_NAME)
    group: WorkflowNodeGroup | None = Field(None, description=_NODE_GROUP)
    path: str | None = Field(None, max_length=1000, description=_NODE_PATH)
    body: dict[str, Any] | None = Field(
        None, description=f"{_NODE_BODY} Replaces the whole body."
    )
    auto: bool | None = Field(None, description=_NODE_AUTO)
    edges: list[WorkflowEdge] | None = Field(
        None, max_length=100, description=f"{_NODE_EDGES} Replaces all the edges."
    )


class WorkflowNode(CreateWorkflowNodeRequest):
    """One API call of a workflow, which makes one resource."""

    id: str = Field(..., description="The unique ID of the node.")
    status: WorkflowNodeStatus = Field(
        ...,
        description=(
            "`waiting`: nothing happens until you run the workflow. `paused`: "
            "its turn came, but `auto` is off. `pending`: you ran the "
            "workflow, and the node starts by itself. Its turn did not come "
            "yet, or its job is in the queue. `running`: its job is working. "
            "`completed`: its result is ready. `failed`: its call or its job "
            "failed. Only the response to a `GET` of one workflow shows "
            "`running`. In the other responses, the node stays `pending` until "
            "its job ends."
        ),
    )
    progress: JobProgress | None = Field(
        None, description="Progress info while the node runs. Null otherwise."
    )
    error: JobError | None = Field(
        None, description="What went wrong, if the node failed. Null otherwise."
    )
    resource_id: str | None = Field(
        None,
        description=(
            "The ID of the resource that the node made. Null until the node "
            "completes for the first time. When the node is made again, this "
            "stays the ID of the old result until the new result is ready. If "
            "the result was deleted, the next run sets this to null."
        ),
    )
    resource_type: WorkflowResourceType | None = Field(
        None, description="What kind of resource `resource_id` is."
    )
    edited: bool = Field(
        False,
        description=(
            "True if you changed the result of the node by hand after the node "
            "made it, for example with modifications or treatments. False "
            "again when the node goes back to `waiting` or gets a new result."
        ),
    )
    created_on: datetime = Field(..., description="When the node was created.")
    modified_on: datetime = Field(..., description="When the node last changed.")


class WorkflowNodeCounts(BaseModel):
    """The number of nodes with each status."""

    waiting: int = 0
    paused: int = 0
    pending: int = 0
    running: int = 0
    completed: int = 0
    failed: int = 0


class WorkflowSummary(BaseModel):
    """A workflow without its nodes, as lists return it."""

    id: str = Field(..., description="The unique ID of the workflow.")
    domain_id: str = Field(..., description="The domain that the workflow is for.")
    name: str = Field("", description=_NAME)
    description: str = Field("", description=_DESCRIPTION)
    tags: list[str] = Field(default_factory=list, description=_TAGS)
    keep_old_results: bool = Field(False, description=_KEEP_OLD_RESULTS)
    status: WorkflowStatus = Field(
        ...,
        description=(
            "`draft` until the workflow runs for the first time, then "
            "`started`. For the state of the work, see `node_counts`."
        ),
    )
    node_counts: WorkflowNodeCounts = Field(
        ...,
        description=(
            "The number of nodes with each status. Only the response to a "
            "`GET` of one workflow counts `running` nodes. The other responses "
            "count them as `pending`."
        ),
    )
    created_on: datetime = Field(..., description="When the workflow was created.")
    modified_on: datetime = Field(
        ..., description="When the workflow or one of its nodes last changed."
    )


class Workflow(WorkflowSummary):
    """A saved set of connected API calls for one domain."""

    nodes: list[WorkflowNode] = Field(
        ...,
        description=(
            "Every node of the workflow. The response to a request with `nodes` "
            "has them in the order of that request. Elsewhere their order has "
            "no meaning."
        ),
    )


class ListWorkflowsResponse(PaginatedResponse):
    """Paginated response for listing workflows."""

    workflows: list[WorkflowSummary] = Field(
        ..., description="The workflows on this page, without their nodes."
    )
