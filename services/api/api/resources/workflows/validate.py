"""
Checks for the graph of a workflow.

Each function checks one thing and raises a 422 that names the node. They check
only what can be known when a workflow is saved: missing values, and values that
the endpoint of a node would reject, wait until the workflow runs.
"""

import json
import string
import uuid
from collections.abc import Collection, Iterable
from copy import deepcopy
from graphlib import CycleError, TopologicalSorter
from typing import Any, NoReturn

from fastapi import HTTPException, status
from fastapi.routing import APIRoute
from starlette.routing import BaseRoute, Match

from api.dependencies import API_PREFIX
from api.resources.exports.schema import Export
from api.resources.features.schema import Feature
from api.resources.grids.schema import Grid
from api.resources.inventories.schema import Inventory
from api.resources.point_clouds.schema import PointCloud

MAX_BODY_CHARACTERS = 150_000
# The response encoder fails at about 250 levels, so a deeper body could be
# saved but never read back.
MAX_BODY_DEPTH = 100

_PATH_CHARACTERS = frozenset(string.ascii_letters + string.digits + "-_/{}")
_RESULT_MODELS = (Grid, Inventory, Feature, PointCloud, Export)
# Marks a place that an edge fills, in a copy of the body.
_FILLED = object()


def _reject(message: str) -> NoReturn:
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=message
    )


def can_be_node(route: APIRoute) -> bool:
    """Whether the call makes one new result in a domain.

    A call that changes a result in place returns 200, and a file upload returns
    its own response model. The GeoJSON calls are uploads too, but they return
    the feature itself, so only their path tells them apart.

    A copy of a grid or of an inventory is also told apart by its path. The API
    makes the copy itself, so no worker sends a signal when the copy ends.
    """
    return (
        "POST" in route.methods
        and route.path.startswith(f"{API_PREFIX}/domains/{{domain_id}}/")
        and route.status_code == status.HTTP_201_CREATED
        and route.response_model in _RESULT_MODELS
        and not route.path.endswith(("/geojson", "/duplicate"))
    )


def match_route(
    path: str, routes: Iterable[BaseRoute]
) -> tuple[APIRoute, dict[str, str]] | None:
    """The route that a ``POST`` to ``path`` reaches, and its path parameters."""
    scope = {"type": "http", "method": "POST", "path": path}
    for route in routes:
        match, child_scope = route.matches(scope)
        if match is Match.FULL and isinstance(route, APIRoute):
            return route, child_scope["path_params"]
    return None


def check_path(
    node: str, path: str, domain_id: str, routes: Iterable[BaseRoute]
) -> dict[str, str]:
    """Check that ``path`` is a call that can be a node of this domain.

    Returns the path parameters. Edges fill the ones whose value is their own
    name in braces.
    """
    if not _PATH_CHARACTERS.issuperset(path):
        _reject(
            f"{node}: the path {path!r} can hold only letters, digits, '-', '_', "
            "'/' and names in braces."
        )
    match = match_route(path, routes)
    if match is None or not can_be_node(match[0]):
        _reject(
            f"{node}: the path {path!r} cannot be a node. A node must be a POST "
            "call that makes one new grid, inventory, feature, point cloud or "
            f"export, with a path that starts with {API_PREFIX}/domains/"
            f"{domain_id}/. File uploads, copies (duplicate) and calls that "
            "change an existing resource cannot be nodes."
        )
    _, parameters = match
    if parameters["domain_id"] != domain_id:
        _reject(
            f"{node}: the path points to domain {parameters['domain_id']!r}, but "
            f"this workflow belongs to domain {domain_id!r}."
        )

    for name, value in parameters.items():
        if "{" not in value and "}" not in value:
            continue
        if value != f"{{{name}}}" or not name.endswith("_id"):
            _reject(
                f"{node}: {value!r} is not allowed in the path {path!r}. Braces "
                "can mark only the ID of a result that does not exist yet, with "
                "the name that the endpoint uses, such as {grid_id}."
            )
    return parameters


def _depth(value: Any) -> int:
    """How many dicts and lists are nested in ``value``, without recursion."""
    depth = 0
    level = [value]
    while level := [item for item in level if isinstance(item, dict | list)]:
        depth += 1
        level = [
            child
            for item in level
            for child in (item.values() if isinstance(item, dict) else item)
        ]
    return depth


def check_body(node: str, body: dict) -> None:
    """Check that ``body`` can be saved and sent back as JSON."""
    if _depth(body) > MAX_BODY_DEPTH:
        _reject(f"{node}: the body can have {MAX_BODY_DEPTH} nested levels at most.")
    try:
        size = len(json.dumps(body, allow_nan=False))
    except ValueError:
        _reject(f"{node}: the body cannot hold NaN or Infinity.")
    if size > MAX_BODY_CHARACTERS:
        _reject(
            f"{node}: the body has {size:,} characters as JSON. The limit is "
            f"{MAX_BODY_CHARACTERS:,}."
        )
    try:
        json.dumps(body, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        _reject(f"{node}: the body holds text that is not valid Unicode.")


def _field_order(field: str) -> list[tuple[int, int, str]]:
    """Sort key that puts list positions in number order, so 2 is before 10."""
    return [
        (0, int(part), "") if _is_position(part) else (1, 0, part)
        for part in field.split(".")
    ]


def _is_position(part: str) -> bool:
    return part.isascii() and part.isdecimal()


def check_edge_fields(
    node: str,
    parameters: dict[str, str],
    body: dict,
    edges: list[dict],
    values: dict[str, Any] | None = None,
) -> dict:
    """Check that each edge has a free place to fill, and return the filled body.

    Fills a copy of the body in field order, so edges that build a list together
    are accepted in any order. An edge that names a path parameter fills the path
    instead, so the path must hold that name in braces.

    ``values`` gives the value that fills each field. A field that is not in it
    gets a stand-in.
    """
    fields = [edge["field"] for edge in edges]
    for field in fields:
        if fields.count(field) > 1:
            _reject(f"{node}: two edges fill the field {field!r}.")
        if field in parameters and "{" not in parameters[field]:
            _reject(
                f"{node}: an edge fills {field!r}, but the path already has the "
                f"value {parameters[field]!r} there. Remove the edge, or put the "
                "name in braces in the path."
            )

    values = values or {}
    filled = deepcopy(body)
    for field in sorted(set(fields) - parameters.keys(), key=_field_order):
        _fill(node, filled, field, values.get(field, _FILLED))
    return filled


def _fill(node: str, body: dict, field: str, value: Any) -> None:
    """Put ``value`` at the dotted path ``field``, or reject the field."""
    parts = field.split(".")
    if "" in parts:
        _reject(f"{node}: the edge field {field!r} has an empty name.")

    place: Any = body
    for i, part in enumerate(parts):
        here = ".".join(parts[:i])
        is_last = i == len(parts) - 1
        # The value that fills a new place: what the rest of the field needs.
        if is_last:
            new = value
        else:
            new = [] if _is_position(parts[i + 1]) else {}

        if isinstance(place, dict):
            exists = part in place
            key: str | int = part
            if not exists:
                place[key] = new
        elif isinstance(place, list):
            if not _is_position(part):
                _reject(
                    f"{node}: {here!r} is a list, so the edge field {field!r} needs "
                    f"a number after it, not {part!r}."
                )
            key = int(part)
            exists = key < len(place)
            if key > len(place):
                _reject(
                    f"{node}: the edge field {field!r} leaves a gap in the list "
                    f"{here!r}, which has {len(place)} items."
                )
            if not exists:
                place.append(new)
        else:
            _reject(
                f"{node}: the edge field {field!r} does not fit, because {here!r} "
                "already holds a single value."
            )

        if exists and is_last:
            _reject(
                f"{node}: an edge fills the field {field!r}, but the body or another "
                "edge already has it. Leave the field out of the body."
            )
        place = place[key]


def check_node(
    node: str, data: dict, domain_id: str, routes: Iterable[BaseRoute]
) -> None:
    """Check the path, the body and the edge fields of one node."""
    parameters = check_path(node, data["path"], domain_id, routes)
    check_body(node, data["body"])
    check_edge_fields(node, parameters, data["body"], data["edges"])


def check_sources(node: str, edges: list[dict], node_ids: Collection[str]) -> None:
    """Check that each edge names a node of the workflow."""
    for edge in edges:
        if edge["source_node_id"] not in node_ids:
            _reject(
                f"{node}: an edge names the node {edge['source_node_id']!r}, which "
                "is not in this workflow."
            )


def check_loops(nodes: list[dict], labels: list[str]) -> None:
    """Check that no node needs its own result, directly or through others.

    ``labels`` names each node for the error message, in the order of ``nodes``.
    An edge to a node that is not in ``nodes`` is accepted: a node that others
    use can be removed.
    """
    graph = {
        node["id"]: {edge["source_node_id"] for edge in node["edges"]} for node in nodes
    }
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as error:
        names = {node["id"]: label for node, label in zip(nodes, labels)}
        loop = " -> ".join(names[node_id] for node_id in error.args[1])
        _reject(f"The nodes form a loop: {loop}.")


def check_ids(
    nodes: list[dict], sent_ids: Collection[str], saved_ids: Collection[str]
) -> None:
    """Check that each ID that the request sent is one of a saved node."""
    for position, node in enumerate(nodes):
        if node["id"] in sent_ids and node["id"] not in saved_ids:
            _reject(
                f"{node_label(node, position)}: the id {node['id']!r} is not in "
                "this workflow. To add a new node, leave out the id."
            )


def check_graph(nodes: list[dict], domain_id: str, routes: Iterable[BaseRoute]) -> None:
    """Check a request that holds every node of a workflow."""
    labels = [node_label(node, position) for position, node in enumerate(nodes)]
    for label, node in zip(labels, nodes):
        check_node(label, node, domain_id, routes)
    check_loops(nodes, labels)


def resolve_labels(nodes: list[dict]) -> list[dict]:
    """Give each new node an ID, and swap the labels in the edges for the IDs.

    A node that has an ``id`` keeps it, and edges can name it by that ID.
    """
    ids: dict[str, str] = {}
    resolved = []
    for position, node in enumerate(nodes):
        node_id = node.get("id")
        if node_id is None:
            node_id = uuid.uuid4().hex
        for key in ("id", "temp_id"):
            label = node.get(key)
            if label in ids:
                _reject(
                    f"{node_label(node, position)}: the {key} {label!r} appears "
                    "twice in this request. Each one must be unique."
                )
            if label is not None:
                ids[label] = node_id
        fields = {k: v for k, v in node.items() if k != "temp_id"}
        resolved.append({**fields, "id": node_id})

    label_fields = "id or temp_id" if any("id" in node for node in nodes) else "temp_id"
    for position, node in enumerate(resolved):
        for edge in node["edges"]:
            if edge["source_node_id"] not in ids:
                _reject(
                    f"{node_label(node, position)}: an edge names the node "
                    f"{edge['source_node_id']!r}, but no node in this request has "
                    f"that {label_fields}."
                )
        node["edges"] = [
            {**edge, "source_node_id": ids[edge["source_node_id"]]}
            for edge in node["edges"]
        ]
    return resolved


def node_label(node: dict, position: int | None = None) -> str:
    """How error messages name a node: by its name, or else by its place or ID."""
    if node["name"]:
        return f"Node {node['name']!r}"
    if position is not None:
        return f"Node {position + 1} in the request"
    return f"Node {node['id']!r}"
