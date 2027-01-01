"""Tests for api/resources/workflows/check.py. No server needed.

Only the tests of an ID that is written in a path use Firestore.
"""

import uuid

import pytest
from api.app import app
from api.resources.grids.schema import Grid
from api.resources.workflows.check import RESOURCE_COLLECTIONS, check_workflow
from api.resources.workflows.examples import (
    EXAMPLE_DOMAIN_ID,
    EXAMPLE_NEW_NODES,
    EXAMPLE_TREE_LIST,
)
from api.resources.workflows.schema import CreateWorkflowRequest, UpdateWorkflowRequest
from api.resources.workflows.validate import can_be_node, resolve_labels
from fastapi import FastAPI
from fastapi.dependencies.utils import get_flat_dependant
from fastapi.routing import APIRoute

from tests.resources.workflows.data import DEFAULT_QUICFIRE_WORKFLOW

pytestmark = pytest.mark.asyncio(loop_scope="session")

DOMAIN_ID = EXAMPLE_DOMAIN_ID


def mask(source: str = "feature") -> dict:
    """A modification that removes the trees inside a feature."""
    return {
        "conditions": [{"source": source, "operator": "within"}],
        "actions": [{"modifier": "remove"}],
    }


def node(node_id: str, path: str, body: dict | None = None, *edges) -> dict:
    """A saved node. Each edge is ``(source node ID, field)``."""
    return {
        "id": node_id,
        "name": "",
        "path": f"/v2/domains/{DOMAIN_ID}/{path}",
        "body": body or {},
        "edges": [
            {"source_node_id": source, "field": field} for source, field in edges
        ],
    }


SOURCE = node("src", "grids/canopy/naip")
OTHER_SOURCE = node("src2", "grids/canopy/naip")


async def problems(*nodes: dict, routes=app.routes) -> list[tuple]:
    """The ``loc`` and the ``type`` of each problem of a workflow."""
    found = await check_workflow(list(nodes), DOMAIN_ID, routes)
    assert all(problem.keys() == {"loc", "msg", "type"} for problem in found)
    assert all(problem["msg"] for problem in found)
    return [(problem["loc"], problem["type"]) for problem in found]


class TestBody:
    async def test_a_value_that_the_endpoint_rejects(self):
        body = {"alignment": {"target": "domain", "resolution": "big"}}
        assert await problems(node("n", "grids/topography/3dep", body)) == [
            (
                ["nodes", "n", "body", "alignment", "domain", "resolution"],
                "float_parsing",
            )
        ]

    async def test_a_missing_value(self):
        assert await problems(node("n", "inventories/tree/chm")) == [
            (["nodes", "n", "body", "source_chm_grid_id"], "missing")
        ]

    async def test_an_edge_gives_a_required_value(self):
        trees = node("n", "inventories/tree/chm", {}, ("src", "source_chm_grid_id"))
        assert await problems(SOURCE, trees) == []

    async def test_two_edges_from_one_node_give_the_same_id(self):
        """This endpoint rejects an ID that is listed twice."""

        def roads(second_source):
            edges = [("src", "source_feature_ids.0")]
            edges.append((second_source, "source_feature_ids.1"))
            return node("n", "features/road/concatenate", {}, *edges)

        assert await problems(SOURCE, OTHER_SOURCE, roads("src2")) == []
        assert await problems(SOURCE, OTHER_SOURCE, roads("src")) == [
            (["nodes", "n", "body", "source_feature_ids"], "value_error")
        ]

    async def test_a_call_with_no_body(self):
        small = FastAPI()

        @small.post(
            "/v2/domains/{domain_id}/grids/plain", status_code=201, response_model=Grid
        )
        def plain(domain_id: str): ...

        source = node("src", "grids/plain")
        assert await problems(source, routes=small.routes) == []
        with_edge = node("n", "grids/plain", {}, ("src", "source_grid_id"))
        assert await problems(source, with_edge, routes=small.routes) == [
            (["nodes", "n", "edges", 0], "edge_field_unknown")
        ]


class TestEdgeField:
    """An edge whose field the endpoint does not have."""

    async def test_a_field_that_the_endpoint_ignores(self):
        elevation = node(
            "n", "grids/topography/3dep", {}, ("src", "source_chm_grid_id")
        )
        assert await problems(SOURCE, elevation) == [
            (["nodes", "n", "edges", 0], "edge_field_unknown")
        ]

    async def test_a_node_that_was_changed_to_another_call(self):
        """The old edge stays, and the new call needs another field."""
        sizes = node(
            "n", "inventories/tree/allometry/gdam", {}, ("src", "source_chm_grid_id")
        )
        assert await problems(SOURCE, sizes) == [
            (["nodes", "n", "edges", 0], "edge_field_unknown"),
            (["nodes", "n", "body", "source_tree_inventory_id"], "missing"),
        ]

    @pytest.mark.parametrize(
        "alignment,expected",
        [
            ({"target": "grid"}, []),
            (
                {"target": "domain", "resolution": 2},
                [(["nodes", "n", "edges", 0], "edge_field_unknown")],
            ),
        ],
    )
    async def test_a_field_of_another_kind_of_the_same_value(self, alignment, expected):
        """Only an alignment to a grid has a ``grid_id``."""
        elevation = node(
            "n",
            "grids/topography/3dep",
            {"alignment": alignment},
            ("src", "alignment.grid_id"),
        )
        assert await problems(SOURCE, elevation) == expected

    async def test_an_endpoint_that_rejects_unknown_fields_says_it_itself(self):
        shade = node(
            "n",
            "grids/solar/irradiance/leaflux",
            {"date_time": "2026-08-15T21:00:00Z"},
            ("src", "source_lad_grid_id"),
            ("src", "source_chm_grid_id"),
        )
        assert await problems(SOURCE, shade) == [
            (["nodes", "n", "body", "source_chm_grid_id"], "extra_forbidden")
        ]

    async def test_no_test_inside_a_field_that_has_a_problem(self):
        """The endpoint cannot read a condition whose ``source`` is wrong."""
        trees = node(
            "n",
            "inventories/tree/chm",
            {"modifications": [mask(source="features")]},
            ("src", "source_chm_grid_id"),
            ("src", "modifications.0.conditions.0.feature_id"),
        )
        found = await problems(SOURCE, trees)
        assert found
        assert all(
            loc[:4] == ["nodes", "n", "body", "modifications"] for loc, _ in found
        )


class TestListItem:
    """An edge that points past the end of a list in the body."""

    def trees(self, body: dict, masks: int) -> dict:
        edges = [("src", "source_chm_grid_id")]
        edges += [
            ("src", f"modifications.{i}.conditions.0.feature_id") for i in range(masks)
        ]
        return node("n", "inventories/tree/chm", body, *edges)

    async def test_each_mask_has_its_item(self):
        trees = self.trees({"modifications": [mask(), mask()]}, masks=2)
        assert await problems(SOURCE, trees) == []

    @pytest.mark.parametrize(
        "body", [{"modifications": [mask()]}, {"modifications": []}, {}]
    )
    async def test_a_mask_that_was_removed_from_the_body(self, body):
        trees = self.trees(body, masks=len(body.get("modifications", [])) + 1)
        assert await problems(SOURCE, trees) == [
            (["nodes", "n", "edges", len(trees["edges"]) - 1], "edge_item_missing")
        ]

    async def test_an_edge_can_add_an_id_to_a_list(self):
        roads = node(
            "n",
            "features/road/concatenate",
            {"source_feature_ids": ["5d0c"]},
            ("src", "source_feature_ids.1"),
        )
        assert await problems(SOURCE, roads) == []


class TestPath:
    async def test_a_name_in_braces_with_no_edge(self):
        export = node("n", "inventories/{inventory_id}/exports/csv")
        assert await problems(export) == [
            (["nodes", "n", "path", "inventory_id"], "edge_missing")
        ]

    @pytest.mark.parametrize(
        "path,expected",
        [
            ("grids/{grid_id}/exports/zarr", []),
            ("inventories/{inventory_id}/exports/csv", []),
            ("features/{feature_id}/exports/parquet", []),
            (
                "grids/{grid_id}/exports/xyz",
                [(["nodes", "n", "path", "format"], "enum")],
            ),
            (
                "inventories/{inventory_id}/exports/xyz",
                [(["nodes", "n", "path", "format"], "enum")],
            ),
            (
                "features/{feature_id}/exports/xyz",
                [(["nodes", "n", "path", "format"], "enum")],
            ),
        ],
    )
    async def test_the_format_of_an_export(self, path, expected):
        name = path.split("{")[1].split("}")[0]
        assert await problems(SOURCE, node("n", path, {}, ("src", name))) == expected

    async def test_a_path_that_cannot_be_a_node(self):
        upload = node("n", "features/road/geojson")
        assert await problems(upload) == [(["nodes", "n", "path"], "path_invalid")]

    @pytest.mark.parametrize(
        "path,field",
        [
            ("grids/{grid_id}/duplicate", "grid_id"),
            ("inventories/{inventory_id}/duplicate", "inventory_id"),
        ],
    )
    async def test_a_copy_node_that_was_saved_earlier(self, path, field):
        """Saving accepted a copy as a node at first. Now it rejects one."""
        copy = node("n", path, {}, ("src", field))
        assert await problems(SOURCE, copy) == [
            (["nodes", "n", "path"], "path_invalid")
        ]


class TestEdges:
    async def test_an_edge_from_a_node_that_was_removed(self):
        trees = node("n", "inventories/tree/chm", {}, ("gone", "source_chm_grid_id"))
        assert await problems(trees) == [
            (["nodes", "n", "edges", 0], "edge_source_missing")
        ]

    async def test_edges_that_saving_rejects(self):
        twice = [("src", "source_chm_grid_id")] * 2
        trees = node("n", "inventories/tree/chm", {}, *twice)
        assert await problems(SOURCE, trees) == [
            (["nodes", "n", "edges"], "edges_invalid")
        ]


class TestResource:
    """An ID that is written in the path must be a finished resource."""

    PATHS = {
        "grid_id": "grids/{}/exports/zarr",
        "inventory_id": "inventories/{}/exports/csv",
        "feature_id": "features/{}/exports/parquet",
    }

    @pytest.fixture
    def seed(self, firestore_client):
        """Write a resource with only the values that the check reads."""
        written = []

        def seed(name: str, status: str, domain_id: str = DOMAIN_ID) -> str:
            resource_id = f"test-{uuid.uuid4().hex}"
            document = firestore_client.collection(RESOURCE_COLLECTIONS[name]).document(
                resource_id
            )
            document.set({"id": resource_id, "domain_id": domain_id, "status": status})
            written.append(document)
            return resource_id

        yield seed
        for document in written:
            document.delete()

    async def test_every_id_in_a_path_has_a_collection(self):
        names = {
            field.alias
            for route in app.routes
            if isinstance(route, APIRoute) and can_be_node(route)
            for field in get_flat_dependant(route.dependant).path_params
            if field.alias.endswith("_id")
        }
        assert names - {"domain_id"} == RESOURCE_COLLECTIONS.keys() == self.PATHS.keys()

    @pytest.mark.parametrize("name", PATHS)
    async def test_a_finished_resource(self, seed, name):
        export = node("n", self.PATHS[name].format(seed(name, "completed")))
        assert await problems(export) == []

    @pytest.mark.parametrize("name", PATHS)
    @pytest.mark.parametrize("status", ["pending", "running", "failed"])
    async def test_a_resource_that_is_not_finished(self, seed, name, status):
        export = node("n", self.PATHS[name].format(seed(name, status)))
        assert await problems(export) == [
            (["nodes", "n", "path", name], "resource_not_completed")
        ]

    async def test_a_resource_that_does_not_exist(self):
        export = node("n", self.PATHS["grid_id"].format(f"test-{uuid.uuid4().hex}"))
        assert await problems(export) == [
            (["nodes", "n", "path", "grid_id"], "resource_not_found")
        ]

    async def test_a_resource_of_another_domain(self, seed):
        grid_id = seed("grid_id", "completed", domain_id="another-domain")
        export = node("n", self.PATHS["grid_id"].format(grid_id))
        assert await problems(export) == [
            (["nodes", "n", "path", "grid_id"], "resource_not_found")
        ]


async def test_three_problems_give_three_problems():
    workflow = [
        SOURCE,
        node("a", "inventories/tree/chm"),
        node("b", "grids/topography/3dep", {}, ("src", "source_chm_grid_id")),
        node("c", "inventories/{inventory_id}/exports/xyz", {}, ("a", "inventory_id")),
    ]
    assert await problems(*workflow) == [
        (["nodes", "a", "body", "source_chm_grid_id"], "missing"),
        (["nodes", "b", "edges", 0], "edge_field_unknown"),
        (["nodes", "c", "path", "format"], "enum"),
    ]


@pytest.mark.parametrize(
    "request_model,request_body,node_count,edge_count",
    [
        (CreateWorkflowRequest, DEFAULT_QUICFIRE_WORKFLOW, 15, 23),
        (CreateWorkflowRequest, EXAMPLE_TREE_LIST, 4, 3),
        (UpdateWorkflowRequest, EXAMPLE_NEW_NODES, 4, 3),
    ],
)
async def test_real_workflows_have_no_problems(
    request_model, request_body, node_count, edge_count
):
    nodes = resolve_labels(request_model(**request_body).model_dump()["nodes"])
    assert len(nodes) == node_count
    assert sum(len(node["edges"]) for node in nodes) == edge_count
    assert await check_workflow(nodes, DOMAIN_ID, app.routes) == []
