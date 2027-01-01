"""
The start code of a workflow run.

``start_run`` does the work of the Run endpoint: it accepts the nodes and adds
the first signal.

``advance`` reads one workflow and starts every node that is ready. The signal
path calls it each time that a job of the workflow ends. ``show_jobs`` shows
the state of the jobs in progress when a client reads the workflow.

``set_back`` and ``note_hand_edit`` are for what a user changes after a run.
``delete_result`` and ``delete_unfinished`` delete the results that a workflow
does not keep.

Three values of a node are only for this code, and no response has them:

- ``call_started``: the mark that the create call of the node was started. It
  stays until the job of the node ends.
- ``job_resource_id`` and ``job_resource_type``: the result that the job still
  makes. It becomes the result of the node when the job completes.

``advance`` writes to the node documents only, each one in a small transaction
of its own. It does not lock the workflow, so a user can edit a node while a
call is in progress. Each write tests the saved node first. ``start_run``
locks the workflow, as an edit of a user does.
"""

import asyncio
import logging
from collections.abc import Callable, Collection, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from google.cloud.firestore import AsyncDocumentReference, AsyncTransaction
from httpx import Response
from starlette.routing import BaseRoute
from starlette.status import HTTP_404_NOT_FOUND, HTTP_422_UNPROCESSABLE_CONTENT

from api.auth import Owner
from api.db.documents import firestore_client
from api.dependencies import API_PREFIX
from api.resources.exports.schema import Export
from api.resources.features.schema import Feature
from api.resources.grids.schema import Grid
from api.resources.inventories.schema import Inventory
from api.resources.keys.schema import Access
from api.resources.point_clouds.schema import PointCloud
from api.resources.workflows.calls import call_as_owner
from api.resources.workflows.check import check_workflow
from api.resources.workflows.schema import (
    WorkflowNodeStatus,
    WorkflowResourceType,
    WorkflowStatus,
)
from api.resources.workflows.storage import (
    edit_nodes,
    read_nodes,
    saved_node,
    update_node,
    update_node_if,
    workflow_ref,
)
from api.resources.workflows.validate import (
    check_edge_fields,
    match_route,
    node_label,
)
from api.schema import JobError, JobStatus
from api.tasks import skip_dispatch
from lib.config import (
    EXPORTS_COLLECTION,
    FEATURES_COLLECTION,
    GRIDS_COLLECTION,
    INVENTORIES_COLLECTION,
    POINT_CLOUDS_COLLECTION,
)
from lib.jobs import signal_workflow

logger = logging.getLogger(__name__)

# The values of a node that has no call and no job in progress.
NOT_STARTED = {
    "call_started": False,
    "job_resource_id": None,
    "job_resource_type": None,
}
# The fields of a node that ``set_back`` reads.
SET_BACK_FIELDS = ["id", "edges", "status", "edited", *NOT_STARTED]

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
# The path of each type, after the prefix, for one result. An export has no
# domain in its path.
_RESULT_PATHS = {
    WorkflowResourceType.grid: "domains/{domain_id}/grids/{resource_id}",
    WorkflowResourceType.inventory: "domains/{domain_id}/inventories/{resource_id}",
    WorkflowResourceType.feature: "domains/{domain_id}/features/{resource_id}",
    WorkflowResourceType.pointcloud: "domains/{domain_id}/pointclouds/{resource_id}",
    WorkflowResourceType.export: "exports/{resource_id}",
}
_FINAL_STATUSES = (JobStatus.completed, JobStatus.failed)
_IN_PROGRESS_STATUSES = (JobStatus.pending, JobStatus.running)


def request_owner(request: Request) -> Owner:
    """The owner that a request of a user acts for."""
    return Owner(request.state.id, request.state.access, request.state.is_guest)


def jobs_of(nodes: Iterable[dict]) -> list[tuple[str, str]]:
    """The type and the ID of the result of each job in progress of ``nodes``."""
    return [
        (node["job_resource_type"], node["job_resource_id"])
        for node in nodes
        if node.get("job_resource_id")
    ]


async def delete_result(
    app: FastAPI, owner: Owner, domain_id: str, resource_type: str, resource_id: str
) -> None:
    """Delete one result as ``owner``, with the delete endpoint of its type.

    No error leaves this function, because the change that made the result
    unwanted is already saved. A failed delete is logged, and the result stays.
    A result that is already gone is not an error.
    """
    try:
        path = _RESULT_PATHS[resource_type].format(
            domain_id=domain_id, resource_id=resource_id
        )
        response = await call_as_owner(
            app, "DELETE", f"{API_PREFIX}/{path}", owner=owner
        )
    except Exception:
        logger.exception("Could not delete the %s %s", resource_type, resource_id)
        return
    if not response.is_success and response.status_code != HTTP_404_NOT_FOUND:
        logger.error(
            "Could not delete the %s %s: %s %s",
            resource_type,
            resource_id,
            response.status_code,
            response.text,
        )


async def delete_unfinished(
    app: FastAPI, owner: Owner, domain_id: str, jobs: Iterable[tuple[str, str]]
) -> None:
    """Delete the result of each job in ``jobs`` that did not end.

    ``jobs`` are jobs that no node points to now. A result that is still
    ``pending`` or ``running`` is deleted, and its worker then stops. A result
    that is ``completed`` or ``failed`` is finished, so it is kept. No error
    leaves this function.
    """
    for resource_type, resource_id in jobs:
        try:
            result = await _read_result(resource_type, resource_id)
        except Exception:
            logger.exception("Could not read the %s %s", resource_type, resource_id)
            continue
        if result.get("status") in _IN_PROGRESS_STATUSES:
            await delete_result(app, owner, domain_id, resource_type, resource_id)


async def start_run(
    ref: AsyncDocumentReference,
    domain_id: str,
    routes: Sequence[BaseRoute],
    owner_access: str,
) -> tuple[dict, list[dict], list[tuple[str, str]]]:
    """Accept a run of a workflow, and add the signal that starts its nodes.

    If the check finds problems, this raises a 422 with all of them and changes
    nothing. Returns the changes of the workflow document, all its nodes, and
    the jobs that Run dropped (see ``_run_changes``).

    One transaction reads the nodes and writes them, so a write of ``advance``
    to a node in between is not lost: Firestore lets only one of the two finish
    first, and the other one reads the node again.
    """

    async def accept(
        transaction: AsyncTransaction, now: datetime
    ) -> tuple[datetime, list[dict], list[tuple[str, str]]]:
        nodes = await read_nodes(ref, transaction=transaction)
        problems = await check_workflow(nodes, domain_id, routes)
        if problems:
            raise HTTPException(
                status_code=HTTP_422_UNPROCESSABLE_CONTENT, detail=problems
            )
        changes = _run_changes(nodes, await _gone_results(nodes))
        dropped = jobs_of(node for node in nodes if node["id"] in changes)
        for node in nodes:
            if node["id"] in changes:
                update_node(ref, node["id"], changes[node["id"]], transaction)
                node.update(changes[node["id"]])
        return now, nodes, dropped

    # advance acts for the owner, and the quotas need the kind of owner.
    workflow = {"status": WorkflowStatus.started, "owner_access": owner_access}
    workflow["modified_on"], nodes, dropped = await edit_nodes(ref, accept, workflow)

    # The tests send the skip header and call the signal path themselves.
    if not skip_dispatch.get():
        await asyncio.to_thread(signal_workflow, {"workflow_id": ref.id})
    return workflow, nodes, dropped


def nodes_after(node_ids: Collection[str], nodes: list[dict]) -> set[str]:
    """The IDs of every node that needs one of ``node_ids``.

    A node needs another one directly, with an edge, or through other nodes.
    """
    after: set[str] = set()
    found = set(node_ids)
    while found:
        found = {
            node["id"]
            for node in nodes
            if node["id"] not in after
            and any(edge["source_node_id"] in found for edge in node["edges"])
        }
        after |= found
    return after


def set_back(
    ref: AsyncDocumentReference,
    nodes: list[dict],
    node_ids: Collection[str],
    transaction: AsyncTransaction,
    now: datetime,
) -> list[tuple[str, str]]:
    """Set the nodes ``node_ids`` back to ``waiting``, in the edit of a user.

    A node keeps its result until a new one is ready. ``nodes`` are the nodes
    as the transaction read them, and each changed one is updated in place.

    Returns the type and the ID of the result of each job that was in progress.
    No node points to these results now, so the caller gives them to
    ``delete_unfinished`` after the transaction. If the transaction runs again,
    only the list of the last time is true.
    """
    dropped = []
    for node in nodes:
        if node["id"] not in node_ids:
            continue
        if node.get("job_resource_id"):
            dropped.append((node["job_resource_type"], node["job_resource_id"]))
        # A node that already waits needs no write.
        if (
            node["status"] == WorkflowNodeStatus.waiting
            and not node.get("call_started")
            and not node.get("job_resource_id")
            and not node.get("edited")
        ):
            continue
        changes = {
            **NOT_STARTED,
            "status": WorkflowNodeStatus.waiting,
            "error": None,
            "edited": False,
            "modified_on": now,
        }
        update_node(ref, node["id"], changes, transaction)
        node.update(changes)
    return dropped


async def note_hand_edit(request: Request, result: dict) -> None:
    """Tell the workflow that made ``result`` that a user edited it by hand.

    The node of the result gets ``edited``, and the nodes after it go back to
    ``waiting``. The edit is already saved, so no error leaves this function.
    ``request`` is the request of the edit.
    """
    workflow_id = result.get("workflow_id")
    if not workflow_id:
        return
    ref = workflow_ref(workflow_id)
    fields = [*SET_BACK_FIELDS, "resource_id"]

    def made_by(nodes: list[dict]) -> set[str]:
        return {node["id"] for node in nodes if node.get("resource_id") == result["id"]}

    async def mark(
        transaction: AsyncTransaction, now: datetime
    ) -> list[tuple[str, str]]:
        nodes = await read_nodes(ref, fields, transaction)
        edited = made_by(nodes)
        for node_id in edited:
            changes = {"edited": True, "modified_on": now}
            update_node(ref, node_id, changes, transaction)
        return set_back(ref, nodes, nodes_after(edited, nodes), transaction, now)

    try:
        # An edit locks the workflow, so first look without one. Most of the
        # old results have no node.
        if made_by(await read_nodes(ref, ["id", "resource_id"])):
            dropped = await edit_nodes(ref, mark)
            # The workflow is in the domain of the result that its node made.
            await delete_unfinished(
                request.app, request_owner(request), result["domain_id"], dropped
            )
    except Exception:
        logger.exception(
            "Workflow %s: could not save the hand edit of %s", workflow_id, result["id"]
        )


async def _gone_results(nodes: list[dict]) -> set[str]:
    """The IDs of the nodes whose result, or whose job, has no document.

    One Firestore request reads all the documents. The read is not in the
    transaction of Run, because that locks each result against its worker.
    """
    refs = {}
    for node in nodes:
        if node.get("job_resource_id"):
            result = node["job_resource_type"], node["job_resource_id"]
        elif node["status"] == WorkflowNodeStatus.completed:
            result = node["resource_type"], node["resource_id"]
        else:
            continue
        resource_type, resource_id = result
        collection = firestore_client.collection(_COLLECTIONS[resource_type])
        refs[node["id"]] = collection.document(resource_id)
    if not refs:
        return set()
    existing = {
        snapshot.reference.path
        async for snapshot in firestore_client.get_all(list(refs.values()))
        if snapshot.exists
    }
    return {node_id for node_id, ref in refs.items() if ref.path not in existing}


def _run_changes(nodes: list[dict], gone: set[str]) -> dict[str, dict]:
    """What Run changes on each node, by node ID. A node that stays is left out.

    ``gone`` has the nodes whose result or job has no document. Run makes them
    again. For a completed node, it also makes every node after it again. A
    node that is made again loses its job, and the caller deletes the result of
    that job if it did not end.
    """
    lost = {
        node["id"]
        for node in nodes
        if node["id"] in gone and node["status"] == WorkflowNodeStatus.completed
    }
    again = gone | nodes_after(lost, nodes)
    changes = {}
    for node in nodes:
        # Run never removes a mark. It cannot tell a call in progress from a
        # call that was cut off, and a removed mark lets the node start twice.
        if _call_in_progress(node):
            continue
        # A job in progress and a finished result stay. So does a node that
        # Run already accepted.
        stays = node.get("job_resource_id") or node["status"] in (
            WorkflowNodeStatus.completed,
            WorkflowNodeStatus.pending,
        )
        if node["id"] in again or not stays:
            changes[node["id"]] = {
                **NOT_STARTED,
                **_status(WorkflowNodeStatus.pending),
            }
        if node["id"] in lost:
            changes[node["id"]] |= {
                "resource_id": None,
                "resource_type": None,
                "edited": False,
            }
    return changes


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
        await _end_job(app, ref, owner, workflow, node)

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
                over_job_limit |= await _start(app, ref, owner, workflow, node, nodes)
    return over_job_limit


async def show_jobs(nodes: list[dict]) -> None:
    """Show the state of each job in progress on its node. Nothing is saved.

    A saved node stays ``pending`` while its job works. One Firestore request
    reads the results of all the jobs. A job that ended shows what ``advance``
    will save on its node.
    """
    with_job = [node for node in nodes if node.get("job_resource_id")]
    if not with_job:
        return
    refs = [
        firestore_client.collection(_COLLECTIONS[node["job_resource_type"]]).document(
            node["job_resource_id"]
        )
        for node in with_job
    ]
    results = {
        snapshot.reference.path: snapshot.to_dict() or {}
        async for snapshot in firestore_client.get_all(refs)
    }
    for node, ref in zip(with_job, refs):
        # A result that is gone, or still in the queue, changes nothing.
        result = results.get(ref.path, {})
        status = result.get("status")
        if status == JobStatus.running:
            node.update(status=status, progress=result.get("progress"))
        elif status in _FINAL_STATUSES:
            node.update(status=status, error=result.get("error"))
            if status == JobStatus.completed:
                node.update(
                    resource_id=node["job_resource_id"],
                    resource_type=node["job_resource_type"],
                    edited=False,
                )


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

    A user, or another signal, can change the node first. Then nothing is
    written, and ``node`` gets what is saved now.
    """
    changed = await update_node_if(ref, node["id"], condition, changes)
    if changed:
        node.update(changes)
    else:
        node.update(await saved_node(ref, node["id"]))
    return changed


async def _read_result(resource_type: str | None, resource_id: str | None) -> dict:
    """The document of a result. Empty if the result is gone."""
    if not resource_id:
        return {}
    collection = firestore_client.collection(_COLLECTIONS[resource_type])
    return (await collection.document(resource_id).get()).to_dict() or {}


async def _take_result(
    app: FastAPI,
    ref: AsyncDocumentReference,
    owner: Owner,
    workflow: dict,
    node: dict,
    condition: Callable[[dict], bool],
    resource_type: str,
    result: dict,
) -> None:
    """Give a node the final status of its job, and its result if it completed.

    The old result of the node stays until the node has the new one. Then it
    is deleted, unless the workflow keeps its old results.
    """
    changes = {**NOT_STARTED, **_status(result["status"], result.get("error"))}
    old_type, old_id = None, None
    if result["status"] == JobStatus.completed:
        old_type, old_id = node["resource_type"], node["resource_id"]
        changes |= {
            "resource_id": result["id"],
            "resource_type": resource_type,
            "edited": False,
        }
    took = await _change(ref, node, condition, changes)
    if took and old_id and not workflow.get("keep_old_results"):
        await delete_result(app, owner, workflow["domain_id"], old_type, old_id)


async def _end_job(
    app: FastAPI,
    ref: AsyncDocumentReference,
    owner: Owner,
    workflow: dict,
    node: dict,
) -> None:
    """If the job of a node ended, copy its final status to the node."""
    job_id = node.get("job_resource_id")
    if not job_id:
        return
    resource_type = node["job_resource_type"]
    result = await _read_result(resource_type, job_id)
    if result.get("status") in _FINAL_STATUSES:
        await _take_result(
            app, ref, owner, workflow, node, _has_job(job_id), resource_type, result
        )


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
    workflow: dict,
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
        await _take_result(
            app, ref, owner, workflow, node, _call_in_progress, resource_type, result
        )
    elif await _change(
        ref,
        node,
        _call_in_progress,
        {"job_resource_id": result["id"], "job_resource_type": resource_type},
    ):
        # A signal that came before this write found no job on the node.
        await _end_job(app, ref, owner, workflow, node)
    else:
        # A user removed the node, or set it back, during its create call. No
        # node points to the new job.
        logger.info(
            "Workflow %s, node %s: the node changed during its create call",
            ref.id,
            node["id"],
        )
        await delete_unfinished(
            app, owner, workflow["domain_id"], [(resource_type, result["id"])]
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
