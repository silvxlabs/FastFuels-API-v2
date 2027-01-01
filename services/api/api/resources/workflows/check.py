"""
The check before a run.

Saving accepts a workflow that is not finished, so these problems are found
only here. ``check_workflow`` returns all of them in the list format that
FastAPI uses for a bad request: each problem has ``loc``, ``msg`` and ``type``.
"""

import uuid
from collections.abc import Sequence
from typing import Any

from fastapi import HTTPException
from fastapi.dependencies.utils import get_flat_dependant
from fastapi.routing import APIRoute
from starlette.routing import BaseRoute

from api.db.documents import get_document_async
from api.resources.workflows.validate import (
    check_edge_fields,
    check_path,
    match_route,
    node_label,
)
from lib.config import FEATURES_COLLECTION, GRIDS_COLLECTION, INVENTORIES_COLLECTION

# Where the resource of each ID in a path is saved.
RESOURCE_COLLECTIONS = {
    "grid_id": GRIDS_COLLECTION,
    "inventory_id": INVENTORIES_COLLECTION,
    "feature_id": FEATURES_COLLECTION,
}
# Every field that takes an ID rejects this value.
_NOT_AN_ID: dict = {}


async def check_workflow(
    nodes: list[dict], domain_id: str, routes: Sequence[BaseRoute]
) -> list[dict]:
    """Every problem that stops a run of ``nodes``. Empty if there is none.

    Each ``loc`` starts with ``"nodes"`` and the ID of the node. The rest is the
    ``loc`` that the endpoint of the node gives for a direct call, or
    ``"edges"`` and the position of an edge.
    """
    node_ids = {node["id"] for node in nodes}
    problems = []
    for node in nodes:
        for problem in await _check_node(node, node_ids, domain_id, routes):
            problem["loc"] = ["nodes", node["id"], *problem["loc"]]
            problems.append(problem)
    return problems


def _problem(loc: Sequence[str | int], type_: str, msg: str) -> dict:
    return {"loc": list(loc), "msg": msg, "type": type_}


def _from_pydantic(errors: list[dict] | None) -> list[dict]:
    return [_problem(e["loc"], e["type"], e["msg"]) for e in errors or []]


async def _check_node(
    node: dict, node_ids: set[str], domain_id: str, routes: Sequence[BaseRoute]
) -> list[dict]:
    """The problems of one node, with each ``loc`` inside the node."""
    label = node_label(node)
    try:
        parameters = check_path(label, node["path"], domain_id, routes)
    except HTTPException as error:
        return [_problem(["path"], "path_invalid", error.detail)]
    route, _ = match_route(node["path"], routes)

    return [
        *_check_sources(node["edges"], node_ids),
        *_check_parameters(route, parameters, node["edges"]),
        *await _check_resources(parameters, domain_id),
        *_check_body(label, route, parameters, node["body"], node["edges"]),
    ]


def _check_sources(edges: list[dict], node_ids: set[str]) -> list[dict]:
    return [
        _problem(
            ["edges", position],
            "edge_source_missing",
            f"The edge for {edge['field']!r} comes from a node that is not in "
            "this workflow. Remove the edge, or connect it to another node.",
        )
        for position, edge in enumerate(edges)
        if edge["source_node_id"] not in node_ids
    ]


def _check_parameters(
    route: APIRoute, parameters: dict[str, str], edges: list[dict]
) -> list[dict]:
    """Check each value in the path, such as the format of an export."""
    fields = {
        field.alias: field for field in get_flat_dependant(route.dependant).path_params
    }
    filled = {edge["field"] for edge in edges}
    problems = []
    for name, value in parameters.items():
        if "{" in value:
            if name not in filled:
                problems.append(
                    _problem(
                        ["path", name],
                        "edge_missing",
                        f"The path needs {name!r}, but no edge fills it. Add an "
                        "edge from the node that makes it, or write the ID in "
                        "the path.",
                    )
                )
        elif name in fields:
            _, errors = fields[name].validate(value, {}, loc=("path", name))
            problems += _from_pydantic(errors)
    return problems


async def _check_resources(parameters: dict[str, str], domain_id: str) -> list[dict]:
    """Check that each ID written in the path is a finished resource.

    Such a resource does not come from a node: it is an upload, or the result of
    a direct call.
    """
    problems = []
    for name, resource_id in parameters.items():
        if name not in RESOURCE_COLLECTIONS or "{" in resource_id:
            continue
        kind = name.removesuffix("_id")
        try:
            _, snapshot = await get_document_async(
                RESOURCE_COLLECTIONS[name], resource_id, domain_id=domain_id
            )
        except HTTPException:
            problems.append(
                _problem(
                    ["path", name],
                    "resource_not_found",
                    f"The {kind} {resource_id!r} does not exist in this domain.",
                )
            )
            continue
        resource_status = snapshot.to_dict().get("status")
        if resource_status != "completed":
            problems.append(
                _problem(
                    ["path", name],
                    "resource_not_completed",
                    f"The {kind} {resource_id!r} is not ready: its status is "
                    f"{resource_status!r}. A workflow can use it only when its "
                    "status is 'completed'.",
                )
            )
    return problems


def _check_body(
    label: str,
    route: APIRoute,
    parameters: dict[str, str],
    body: dict,
    edges: list[dict],
) -> list[dict]:
    """Check the body, with its edges filled, against the model of the endpoint."""
    problems = []
    fillable = []
    for position, edge in enumerate(edges):
        if edge["field"] in parameters:
            continue
        if _makes_list_item(body, edge["field"]):
            problems.append(
                _problem(
                    ["edges", position],
                    "edge_item_missing",
                    f"The edge for {edge['field']!r} fills a field of a list "
                    "item that the body does not have. Remove the edge, or add "
                    "the item to the list in the body.",
                )
            )
        else:
            fillable.append((position, edge))

    # One node gives one ID, so two edges from a node fill in the same value.
    values = {
        edge["field"]: uuid.uuid5(uuid.NAMESPACE_OID, edge["source_node_id"]).hex
        for _, edge in fillable
    }

    def validate(values: dict[str, Any]) -> list[dict]:
        """What the endpoint says about the body with these values in it."""
        if route.body_field is None:
            return []
        filled = check_edge_fields(
            label, parameters, body, [edge for _, edge in fillable], values
        )
        _, errors = route.body_field.validate(filled, {}, loc=("body",))
        return _from_pydantic(errors)

    try:
        errors = validate(values)
    except HTTPException as error:
        # Saving rejects such edges, so only a change of the saved data gets here.
        return [*problems, _problem(["edges"], "edges_invalid", error.detail)]

    # Most endpoints ignore a field that they do not have, so the ID would be
    # dropped with no message. To find such a field, put a value that is not an
    # ID in it: an endpoint that has the field then gives a new problem. If the
    # endpoint already has a problem with the body itself or inside the same
    # top-level field, it may not read the whole field, so the edge is not
    # tested.
    unread = {tuple(error["loc"][1:2]) for error in errors}
    for position, edge in fillable:
        top_field = edge["field"].split(".")[0]
        if unread & {(), (top_field,)}:
            continue
        if validate({**values, edge["field"]: _NOT_AN_ID}) == errors:
            problems.append(
                _problem(
                    ["edges", position],
                    "edge_field_unknown",
                    f"The edge fills {edge['field']!r}, but this call has no "
                    "such field, so it does not use the result. Change the "
                    "field of the edge, or remove the edge.",
                )
            )
    return problems + errors


def _makes_list_item(body: dict, field: str) -> bool:
    """Whether ``field`` goes into a list item that the body does not have.

    The position is past the end of a list, or the body does not have the list.
    An edge can add an ID to a list. It cannot add an object, because the body
    gives the other values of the object.
    """
    place: Any = body
    for part in field.split(".")[:-1]:
        if isinstance(place, dict):
            place = place.get(part)
        elif isinstance(place, list) and part.isdecimal() and int(part) < len(place):
            place = place[int(part)]
        elif part.isdecimal() and (place is None or isinstance(place, list)):
            return True
        elif place is not None:
            return False
    return False
