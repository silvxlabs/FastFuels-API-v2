"""
The start code of a workflow run.

``advance`` reads one workflow and starts every node that is ready. The signal
path calls it each time that a job of the workflow ends.

Three values of a node are only for this code, and no response has them:

- ``call_started``: the mark that the create call of the node was started. It
  stays until the job of the node ends.
- ``job_resource_id`` and ``job_resource_type``: the result that the job still
  makes. It becomes the result of the node when the job completes.

``advance`` writes to the node documents only, each one in a small transaction
of its own. It does not lock the workflow, so a user can edit a node while a
call is in progress. Each write tests the saved node first.
"""

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI
from google.cloud.firestore import AsyncDocumentReference
from httpx import Response

from api.auth import Owner
from api.db.documents import firestore_client
from api.resources.exports.schema import Export
from api.resources.features.schema import Feature
from api.resources.grids.schema import Grid
from api.resources.inventories.schema import Inventory
from api.resources.keys.schema import Access
from api.resources.point_clouds.schema import PointCloud
from api.resources.workflows.calls import call_as_owner
from api.resources.workflows.schema import WorkflowNodeStatus, WorkflowResourceType
from api.resources.workflows.storage import read_nodes, update_node_if, workflow_ref
from api.resources.workflows.validate import (
    check_edge_fields,
    match_route,
    node_label,
)
from api.schema import JobError, JobStatus
from lib.config import (
    EXPORTS_COLLECTION,
    FEATURES_COLLECTION,
    GRIDS_COLLECTION,
    INVENTORIES_COLLECTION,
    POINT_CLOUDS_COLLECTION,
)

logger = logging.getLogger(__name__)

# The values of a node that has no call and no job in progress.
NOT_STARTED = {
    "call_started": False,
    "job_resource_id": None,
    "job_resource_type": None,
}

# What a create call makes, by the response model of its route.
_RESULT_TYPES = {
    Grid: WorkflowResourceType.grid,
    Inventory: WorkflowResourceType.inventory,
    Feature: WorkflowResourceType.feature,
    PointCloud: WorkflowResourceType.pointcloud,
    Export: WorkflowResourceType.export,
}
_COLLECTIONS = {
    WorkflowResourceType.grid: GRIDS_COLLECTION,
    WorkflowResourceType.inventory: INVENTORIES_COLLECTION,
    WorkflowResourceType.feature: FEATURES_COLLECTION,
    WorkflowResourceType.pointcloud: POINT_CLOUDS_COLLECTION,
    WorkflowResourceType.export: EXPORTS_COLLECTION,
}
_FINAL_STATUSES = (JobStatus.completed, JobStatus.failed)


async def advance(app: FastAPI, workflow_id: str) -> bool:
    """Start every node of a workflow that is ready.

    Returns True if a node did not start because the owner has too many jobs in
    progress. The signal must then come again.
    """
    ref = workflow_ref(workflow_id)
    workflow = (await ref.get()).to_dict() or {}
    # The workflow was deleted, or it did not run yet.
    if "owner_access" not in workflow:
        return False
    # A guest cannot have a workflow.
    owner = Owner(workflow["owner_id"], Access(workflow["owner_access"]), False)
    nodes = {node["id"]: node for node in await read_nodes(ref)}

    for node in nodes.values():
        await _end_job(ref, node)

    over_job_limit = False
    tried: set[str] = set()
    # A result that is ready when its call answers makes more nodes ready, so
    # look again after each pass. Each node gets one try.
    while ready := [
        node
        for node in nodes.values()
        if node["id"] not in tried and _is_next(node, nodes)
    ]:
        for node in ready:
            tried.add(node["id"])
            if not await _results_completed(ref, node, nodes):
                continue
            if not node["auto"]:
                await _change(
                    ref, node, _not_started, _status(WorkflowNodeStatus.paused)
                )
            # Of two signals that arrive together, only one makes the mark.
            elif await _change(ref, node, _not_started, {"call_started": True}):
                over_job_limit |= await _start(app, ref, owner, node, nodes)
    return over_job_limit


def _not_started(node: dict) -> bool:
    """Whether Run accepted the node, and it has no call and no job in progress."""
    return (
        node["status"] == WorkflowNodeStatus.pending
        and not node.get("call_started")
        and not node.get("job_resource_id")
    )


def _call_in_progress(node: dict) -> bool:
    """Whether the node has the mark and no answer of its call yet."""
    return (
        node["status"] == WorkflowNodeStatus.pending
        and bool(node.get("call_started"))
        and not node.get("job_resource_id")
    )


def _has_job(job_id: str) -> Callable[[dict], bool]:
    return lambda node: node.get("job_resource_id") == job_id


def _has_result(resource_id: str) -> Callable[[dict], bool]:
    return lambda node: (
        node["status"] == WorkflowNodeStatus.completed
        and node["resource_id"] == resource_id
    )


def _is_next(node: dict, nodes: dict[str, dict]) -> bool:
    """Whether the node can start as far as the statuses of the nodes say."""
    return _not_started(node) and all(
        nodes.get(edge["source_node_id"], {}).get("status")
        == WorkflowNodeStatus.completed
        for edge in node["edges"]
    )


def _status(status: str, error: dict | None = None) -> dict:
    """The changes that give a node a new status."""
    return {"status": status, "error": error, "modified_on": datetime.now(UTC)}


async def _change(
    ref: AsyncDocumentReference,
    node: dict,
    condition: Callable[[dict], bool],
    changes: dict,
) -> bool:
    """Save ``changes`` on a node if ``condition`` holds for the saved node.

    A user can remove a node, or set it back to ``waiting``, at any time. Then
    nothing is written, and ``node`` stays as it was read.
    """
    changed = await update_node_if(ref, node["id"], condition, changes)
    if changed:
        node.update(changes)
    return changed


async def _read_result(resource_type: str | None, resource_id: str | None) -> dict:
    """The document of a result. Empty if the result is gone."""
    if not resource_id:
        return {}
    collection = firestore_client.collection(_COLLECTIONS[resource_type])
    return (await collection.document(resource_id).get()).to_dict() or {}


async def _take_result(
    ref: AsyncDocumentReference,
    node: dict,
    condition: Callable[[dict], bool],
    resource_type: str,
    result: dict,
) -> None:
    """Give a node the final status of its job, and its result if it completed."""
    changes = {**NOT_STARTED, **_status(result["status"], result.get("error"))}
    # Task 7 decides what happens to the result that the new one replaces.
    replaced_resource_id = None
    if result["status"] == JobStatus.completed:
        replaced_resource_id = node["resource_id"]
        changes |= {"resource_id": result["id"], "resource_type": resource_type}
    if await _change(ref, node, condition, changes) and replaced_resource_id:
        logger.info(
            "Workflow %s, node %s: the %s %s replaced %s",
            ref.id,
            node["id"],
            resource_type,
            result["id"],
            replaced_resource_id,
        )


async def _end_job(ref: AsyncDocumentReference, node: dict) -> None:
    """If the job of a node ended, copy its final status to the node."""
    job_id = node.get("job_resource_id")
    if not job_id:
        return
    resource_type = node["job_resource_type"]
    result = await _read_result(resource_type, job_id)
    if result.get("status") in _FINAL_STATUSES:
        await _take_result(ref, node, _has_job(job_id), resource_type, result)


async def _results_completed(
    ref: AsyncDocumentReference, node: dict, nodes: dict[str, dict]
) -> bool:
    """Whether the result of each node that ``node`` needs is completed.

    A hand edit puts a result back in work after its node completed. If the
    edit failed, the node of that result becomes ``failed``. A result that is
    gone holds the node back until the next Run.
    """
    completed = True
    for source_id in {edge["source_node_id"] for edge in node["edges"]}:
        source = nodes[source_id]
        resource_id = source["resource_id"]
        result = await _read_result(source["resource_type"], resource_id)
        if result.get("status") != JobStatus.completed:
            completed = False
        if result.get("status") == JobStatus.failed:
            await _change(
                ref,
                source,
                _has_result(resource_id),
                _status(WorkflowNodeStatus.failed, result.get("error")),
            )
    return completed


async def _start(
    app: FastAPI,
    ref: AsyncDocumentReference,
    owner: Owner,
    node: dict,
    nodes: dict[str, dict],
) -> bool:
    """Make the create call of a marked node, and save what it answers.

    Returns True if the owner has too many jobs in progress. The node then
    stays ``pending`` with no mark, so a later signal starts it.
    """
    try:
        route, parameters = match_route(node["path"], app.routes)
        path, body = _fill(node, parameters, nodes)
        response = await call_as_owner(
            app, "POST", path, json=body, owner=owner, workflow_id=ref.id
        )
    except Exception:
        logger.exception(
            "Workflow %s, node %s: the create call raised an error", ref.id, node["id"]
        )
        error = JobError(
            code="CALL_ERROR",
            message="The server had an error when it started this node.",
            suggestion="Run the workflow again.",
        )
        await _fail(ref, node, error)
        return False

    if _over_job_limit(response):
        await _change(ref, node, _call_in_progress, NOT_STARTED)
        return True
    if not response.is_success:
        error = JobError(
            code="CALL_REJECTED",
            message=_reason(response),
            retryable=response.status_code == 503,
        )
        await _fail(ref, node, error)
        return False

    result = response.json()
    resource_type = _RESULT_TYPES[route.response_model]
    if result["status"] in _FINAL_STATUSES:
        await _take_result(ref, node, _call_in_progress, resource_type, result)
    elif not await _change(
        ref,
        node,
        _call_in_progress,
        {"job_resource_id": result["id"], "job_resource_type": resource_type},
    ):
        logger.warning(
            "Workflow %s, node %s: the node changed during its create call, so "
            "no node points to the %s %s",
            ref.id,
            node["id"],
            resource_type,
            result["id"],
        )
    return False


async def _fail(ref: AsyncDocumentReference, node: dict, error: JobError) -> None:
    """Set a marked node to ``failed`` and remove its mark."""
    changes = {**NOT_STARTED, **_status(WorkflowNodeStatus.failed, error.model_dump())}
    await _change(ref, node, _call_in_progress, changes)


def _fill(
    node: dict, parameters: dict[str, str], nodes: dict[str, dict]
) -> tuple[str, dict]:
    """The path and the body of the call of a node, with its edges filled."""
    values = {
        edge["field"]: nodes[edge["source_node_id"]]["resource_id"]
        for edge in node["edges"]
    }
    body = check_edge_fields(
        node_label(node), parameters, node["body"], node["edges"], values
    )
    path = node["path"]
    for name in parameters.keys() & values.keys():
        path = path.replace(f"{{{name}}}", values[name])
    return path, body


def _detail(response: Response) -> Any:
    """The ``detail`` of an error answer, or None if the answer has none."""
    try:
        return response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return None


def _over_job_limit(response: Response) -> bool:
    """Whether the answer is "too many jobs in progress".

    Jobs end, so this limit clears by itself. The other quotas do not.
    """
    detail = _detail(response)
    return (
        response.status_code == 429
        and isinstance(detail, dict)
        and str(detail.get("quota")).startswith("max_active_")
    )


def _reason(response: Response) -> str:
    """Why an endpoint rejected a call, as one text."""
    detail = _detail(response)
    if isinstance(detail, str):
        return detail
    if isinstance(detail, dict) and "message" in detail:
        return str(detail["message"])
    try:
        # The list format of a bad request.
        return "; ".join(
            f"{'.'.join(str(part) for part in problem['loc'])}: {problem['msg']}"
            for problem in detail
        )
    except (KeyError, TypeError):
        return response.text
