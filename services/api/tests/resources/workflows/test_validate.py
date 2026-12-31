"""Unit tests for api/resources/workflows/validate.py. No server needed."""

import pytest
from api.app import app
from api.resources.workflows.examples import EXAMPLE_DOMAIN_ID, EXAMPLE_TREE_LIST
from api.resources.workflows.schema import CreateWorkflowRequest
from api.resources.workflows.validate import (
    MAX_BODY_CHARACTERS,
    MAX_BODY_DEPTH,
    can_be_node,
    check_body,
    check_edge_fields,
    check_ids,
    check_loops,
    check_node,
    check_path,
    check_sources,
    node_label,
    resolve_labels,
)
from fastapi import HTTPException
from fastapi.routing import APIRoute

from tests.resources.workflows.data import DEFAULT_QUICFIRE_WORKFLOW

DOMAIN_ID = EXAMPLE_DOMAIN_ID
BASE = f"/v2/domains/{DOMAIN_ID}"
NODE = "Node 'Trees'"


def rejected(check, *args) -> str:
    """The text of the 422 that ``check(*args)`` raises."""
    with pytest.raises(HTTPException) as exc:
        check(*args)
    assert exc.value.status_code == 422
    return exc.value.detail


def edge(field: str, source: str = "a") -> dict:
    return {"source_node_id": source, "field": field}


class TestCanBeNode:
    def test_excluded_calls_are_pinned(self):
        """A new POST under a domain must be put on one side on purpose."""
        prefix = "/v2/domains/{domain_id}/"
        excluded = {
            route.path.removeprefix(prefix)
            for route in app.routes
            if isinstance(route, APIRoute)
            and "POST" in route.methods
            and route.path.startswith(prefix)
            and not can_be_node(route)
        }
        assert excluded == {
            # Change a result in place
            "grids/{grid_id}/modifications",
            "inventories/{inventory_id}/modifications",
            "inventories/{inventory_id}/treatments",
            # Copies: the API makes them itself, so no worker sends a signal
            "grids/{grid_id}/duplicate",
            "inventories/{inventory_id}/duplicate",
            # Uploads
            "grids/upload/geotiff",
            "grids/upload/netcdf",
            "inventories/tree/upload",
            "pointclouds/upload",
            "features/road/geojson",
            "features/water/geojson",
            "features/building/geojson",
            "features/disturbance/geojson",
            "features/layerset/geojson",
            # Workflows themselves
            "workflows",
            "workflows/{workflow_id}/nodes",
            "workflows/{workflow_id}/run",
        }


class TestCheckPath:
    def check(self, path):
        return check_path(NODE, path, DOMAIN_ID, app.routes)

    @pytest.mark.parametrize(
        "path,braces",
        [
            ("/inventories/tree/chm", set()),
            ("/grids/exports/quicfire", set()),
            ("/pointclouds/3dep", set()),
            ("/features/road/osm", set()),
            ("/inventories/{inventory_id}/exports/csv", {"inventory_id"}),
            ("/grids/{grid_id}/exports/zarr", {"grid_id"}),
            ("/grids/5d0c9e2a41f74c3e9a6b2f0d8e7c1b55/exports/zarr", set()),
        ],
    )
    def test_accepts_calls_that_make_one_result(self, path, braces):
        parameters = self.check(BASE + path)
        assert {name for name, value in parameters.items() if "{" in value} == braces

    def test_rejects_another_domain(self):
        detail = self.reject("/v2/domains/0000/inventories/tree/chm")
        assert "0000" in detail
        assert DOMAIN_ID in detail

    def test_rejects_a_brace_for_the_domain(self):
        detail = self.reject("/v2/domains/{domain_id}/inventories/tree/chm")
        assert DOMAIN_ID in detail

    @pytest.mark.parametrize(
        "path",
        [
            f"/domains/{DOMAIN_ID}/inventories/tree/chm",  # no /v2
            f"{BASE}/grids/no/such/call",
            f"{BASE}/inventories/tree/chm/",  # trailing slash
            f"{BASE}/grids/upload/geotiff",
            f"{BASE}/features/road/geojson",
            f"{BASE}/grids/{{grid_id}}/modifications",
            f"{BASE}/grids/{{grid_id}}/duplicate",
            f"{BASE}/inventories/5d0c/duplicate",
            "/v2/domains",
            BASE,
            "",
        ],
    )
    def test_rejects_paths_that_are_not_node_calls(self, path):
        assert "cannot be a node" in self.reject(path)

    @pytest.mark.parametrize(
        "path",
        [
            "/inventories/tree/chm?force=true",
            "/inventories/tree/chm#top",
            "/inventories/tree/chm\n",
            "/grids/../grids/uniform",
            "/grids/a%2Fb/exports/zarr",
        ],
    )
    def test_rejects_other_characters(self, path):
        assert "letters, digits" in self.reject(BASE + path)

    @pytest.mark.parametrize(
        "path,brace",
        [
            ("/grids/{foo}/exports/zarr", "{foo}"),
            ("/grids/{inventory_id}/exports/zarr", "{inventory_id}"),
            ("/grids/x{grid_id}/exports/zarr", "x{grid_id}"),
            ("/inventories/{inventory_id}/exports/{format}", "{format}"),
        ],
    )
    def test_rejects_braces_that_do_not_mark_a_result(self, path, brace):
        assert brace in self.reject(BASE + path)

    def reject(self, path):
        detail = rejected(check_path, NODE, path, DOMAIN_ID, app.routes)
        assert detail.startswith(NODE)
        return detail


class TestCheckBody:
    def test_accepts_nested_lists_and_nulls(self):
        check_body(NODE, {"a": [[1, 2], [3, None]], "b": {"c.d": "é"}})

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_rejects_numbers_that_are_not_json(self, value):
        assert "NaN" in rejected(check_body, NODE, {"a": value})

    def test_rejects_text_that_cannot_be_sent_back(self):
        """A lone surrogate passes the JSON parser but cannot become UTF-8."""
        assert "text" in rejected(check_body, NODE, {"a": "\ud800"})

    def test_size_limit(self):
        overhead = len('{"a": ""}')
        check_body(NODE, {"a": "x" * (MAX_BODY_CHARACTERS - overhead)})
        detail = rejected(
            check_body, NODE, {"a": "x" * (MAX_BODY_CHARACTERS - overhead + 1)}
        )
        assert "150,000" in detail

    def test_depth_limit(self):
        """The response encoder fails on very deep data, so it is never saved."""

        def nested(depth):
            body = {}
            for _ in range(depth - 1):
                body = {"a": body}
            return body

        check_body(NODE, nested(MAX_BODY_DEPTH))
        assert "levels" in rejected(check_body, NODE, nested(MAX_BODY_DEPTH + 1))


class TestCheckEdgeFields:
    def check(self, body, fields, braces=frozenset()):
        parameters = {name: f"{{{name}}}" for name in braces}
        check_edge_fields(NODE, parameters, body, [edge(f) for f in fields])

    def reject(self, body, fields, braces=frozenset()):
        detail = rejected(self.check, body, fields, braces)
        assert detail.startswith(NODE)
        return detail

    @pytest.mark.parametrize(
        "body,fields",
        [
            ({}, ["source_chm_grid_id"]),
            ({}, ["alignment.grid_id"]),
            ({"topography": {"band": "elevation"}}, ["topography.grid_id"]),
            (
                {"modifications": [{"conditions": [{"source": "feature"}]}]},
                ["modifications.0.conditions.0.feature_id"],
            ),
            ({}, ["source_feature_ids.0", "source_feature_ids.1"]),
            ({}, ["source_feature_ids.1", "source_feature_ids.0"]),
            ({"source_feature_ids": ["x"]}, ["source_feature_ids.1"]),
            ({}, [f"ids.{i}" for i in range(12)]),
            ({"by_number": {}}, ["by_number.7"]),
        ],
    )
    def test_accepts_fields_that_fit_the_body(self, body, fields):
        self.check(body, fields)

    def test_leaves_the_body_unchanged(self):
        body = {"modifications": [{"conditions": [{}]}]}
        self.check(body, ["modifications.0.conditions.0.feature_id"])
        assert body == {"modifications": [{"conditions": [{}]}]}

    def test_returns_the_body_with_the_given_values(self):
        body = {"topography": {"band": "elevation"}}
        edges = [edge("topography.grid_id"), edge("ids.0"), edge("inventory_id")]
        values = {"topography.grid_id": "5d0c", "ids.0": "77ab"}
        parameters = {"inventory_id": "{inventory_id}"}
        assert check_edge_fields(NODE, parameters, body, edges, values) == {
            "topography": {"band": "elevation", "grid_id": "5d0c"},
            "ids": ["77ab"],
        }

    @pytest.mark.parametrize("value", ["x", None, {}, []])
    def test_rejects_a_field_that_the_body_has(self, value):
        detail = self.reject({"source_grid_id": value}, ["source_grid_id"])
        assert "'source_grid_id'" in detail
        assert "body" in detail

    def test_rejects_a_list_place_that_the_body_has(self):
        assert "'ids.0'" in self.reject({"ids": ["x"]}, ["ids.0"])

    def test_rejects_two_edges_on_one_field(self):
        detail = self.reject({}, ["source_grid_id", "source_grid_id"])
        assert "two edges" in detail.lower()

    @pytest.mark.parametrize("fields", [["a", "a.b"], ["a", "a.0"], ["a.0", "a.0.b"]])
    def test_rejects_a_field_inside_the_field_of_another_edge(self, fields):
        self.reject({}, fields)

    @pytest.mark.parametrize(
        "body,field",
        [({}, "ids.1"), ({"ids": ["x"]}, "ids.2"), ({"ids": [{}]}, "ids.1000.a")],
    )
    def test_rejects_a_gap_in_a_list(self, body, field):
        assert "gap" in self.reject(body, [field])

    @pytest.mark.parametrize("field", ["ids.first", "ids.-1", "ids.²"])
    def test_rejects_a_list_place_that_is_not_a_number(self, field):
        assert "number" in self.reject({"ids": ["x"]}, [field])

    @pytest.mark.parametrize("value", ["x", 3, None])
    def test_rejects_a_step_into_a_plain_value(self, value):
        assert "'a'" in self.reject({"a": value}, ["a.b"])

    @pytest.mark.parametrize("field", ["", ".", "a.", ".a", "a..b"])
    def test_rejects_empty_names(self, field):
        self.reject({}, [field])

    def test_a_brace_name_fills_the_path(self):
        self.check({}, ["inventory_id"], braces={"inventory_id"})
        # The path takes it, so a body field of that name is not in the way.
        self.check({"inventory_id": "x"}, ["inventory_id"], braces={"inventory_id"})

    def test_rejects_two_edges_on_one_brace(self):
        self.reject({}, ["inventory_id", "inventory_id"], braces={"inventory_id"})

    def test_a_brace_without_an_edge_is_accepted(self):
        """It is an input that is still missing, so only Run rejects it."""
        self.check({}, [], braces={"inventory_id"})


class TestCheckLoops:
    @staticmethod
    def nodes(**sources):
        return [
            {
                "id": node_id,
                "name": f"Name {node_id}",
                "edges": [edge(f"f{i}", s) for i, s in enumerate(source_ids)],
            }
            for node_id, source_ids in sources.items()
        ]

    @pytest.mark.parametrize(
        "sources",
        [
            {},
            {"a": []},
            {"a": [], "b": ["a"], "c": ["a", "b"]},
            {"a": [], "b": ["a", "a"]},  # one parent fills two fields
            {"b": ["removed"]},
        ],
    )
    def test_accepts_graphs_without_a_loop(self, sources):
        nodes = self.nodes(**sources)
        check_loops(nodes, [node["name"] for node in nodes])

    @pytest.mark.parametrize(
        "sources,names",
        [
            ({"a": ["a"]}, ["Name a"]),
            ({"a": ["b"], "b": ["a"]}, ["Name a", "Name b"]),
            ({"a": ["c"], "b": ["a"], "c": ["b"]}, ["Name a", "Name b", "Name c"]),
        ],
    )
    def test_rejects_loops_and_names_the_nodes(self, sources, names):
        nodes = self.nodes(**sources)
        detail = rejected(check_loops, nodes, [node["name"] for node in nodes])
        assert "loop" in detail
        for name in names:
            assert name in detail


class TestCheckSources:
    def test_accepts_edges_to_saved_nodes(self):
        check_sources(NODE, [edge("f", "a"), edge("g", "b")], {"a", "b", "c"})
        check_sources(NODE, [], set())

    def test_rejects_an_edge_to_a_missing_node(self):
        detail = rejected(check_sources, NODE, [edge("f", "a"), edge("g", "x")], {"a"})
        assert detail.startswith(NODE)
        assert "'x'" in detail


class TestResolveLabels:
    @staticmethod
    def node(temp_id, *sources):
        return {
            "temp_id": temp_id,
            "name": f"Name {temp_id}",
            "edges": [edge("f", s) for s in sources],
        }

    def test_swaps_labels_for_ids_in_request_order(self):
        # An edge can name a node that comes later in the request.
        nodes = resolve_labels(
            [self.node("trees", "height"), self.node("height"), self.node(None)]
        )
        assert [n["name"] for n in nodes] == ["Name trees", "Name height", "Name None"]
        assert all(len(n["id"]) == 32 and "temp_id" not in n for n in nodes)
        assert len({n["id"] for n in nodes}) == 3
        assert nodes[0]["edges"] == [edge("f", nodes[1]["id"])]

    def test_rejects_an_unknown_label(self):
        detail = rejected(resolve_labels, [self.node("trees", "height")])
        assert "'height'" in detail
        assert "Name trees" in detail

    def test_rejects_a_repeated_label(self):
        detail = rejected(resolve_labels, [self.node("trees"), self.node("trees")])
        assert "'trees'" in detail
        assert "Name trees" in detail

    def test_a_saved_node_keeps_its_id(self):
        """Edges can name an ID or a label, in both directions."""
        nodes = resolve_labels(
            [
                {**self.node(None, "litter"), "id": "a1"},
                {**self.node("litter", "a1", "loads"), "id": None},
                {**self.node("loads"), "id": "b2"},
            ]
        )
        litter = nodes[1]["id"]
        assert [n["id"] for n in nodes] == ["a1", litter, "b2"]
        assert len(litter) == 32
        assert nodes[0]["edges"] == [edge("f", litter)]
        assert nodes[1]["edges"] == [edge("f", "a1"), edge("f", "b2")]

    @pytest.mark.parametrize(
        "first,second",
        [
            ({"id": "x", "temp_id": None}, {"id": "x", "temp_id": None}),
            ({"id": "x", "temp_id": None}, {"id": None, "temp_id": "x"}),
            ({"id": None, "temp_id": "x"}, {"id": "x", "temp_id": None}),
        ],
    )
    def test_rejects_an_id_that_appears_twice(self, first, second):
        nodes = [
            {"name": "A", "edges": [], **first},
            {"name": "B", "edges": [], **second},
        ]
        detail = rejected(resolve_labels, nodes)
        assert detail.startswith("Node 'B'")
        assert "'x'" in detail
        assert "twice" in detail

    def test_rejects_an_edge_to_a_node_that_is_left_out(self):
        detail = rejected(resolve_labels, [{**self.node(None, "gone"), "id": "a1"}])
        assert detail.startswith("Node 'Name None'")
        assert "'gone'" in detail
        assert "id or temp_id" in detail


class TestCheckIds:
    NODES = [{"id": "a1", "name": "Trees"}, {"id": "b2", "name": ""}]

    def test_accepts_the_ids_of_saved_nodes(self):
        check_ids(self.NODES, {"a1", "b2"}, {"a1", "b2", "c3"})

    def test_accepts_the_new_id_of_a_node_that_had_none(self):
        check_ids(self.NODES, {"a1"}, {"a1"})

    def test_rejects_an_id_that_is_not_saved(self):
        detail = rejected(check_ids, self.NODES, {"a1", "b2"}, {"a1"})
        assert detail.startswith("Node 2 in the request")
        assert "'b2'" in detail


@pytest.mark.parametrize(
    "name,position,label",
    [
        ("Trees", 2, "Node 'Trees'"),
        ("", 2, "Node 3 in the request"),
        ("", None, "Node 'a1'"),
    ],
)
def test_node_label(name, position, label):
    assert node_label({"id": "a1", "name": name}, position) == label


class TestCheckNode:
    def node(self, inventory_id, *fields):
        return {
            "path": f"{BASE}/inventories/{inventory_id}/exports/csv",
            "body": {},
            "edges": [edge(field) for field in fields],
        }

    @pytest.mark.parametrize(
        "field,value",
        [("inventory_id", "5d0c"), ("format", "csv"), ("domain_id", DOMAIN_ID)],
    )
    def test_rejects_an_edge_where_the_path_has_a_value(self, field, value):
        """The edge would fill nothing, and look as if it did."""
        detail = rejected(
            check_node, NODE, self.node("5d0c", field), DOMAIN_ID, app.routes
        )
        assert detail.startswith(NODE)
        assert f"'{field}'" in detail
        assert f"'{value}'" in detail
        assert "path" in detail

    def test_accepts_a_real_id_without_an_edge(self):
        check_node(NODE, self.node("5d0c"), DOMAIN_ID, app.routes)

    def test_accepts_an_edge_that_fills_a_brace(self):
        node = self.node("{inventory_id}", "inventory_id")
        check_node(NODE, node, DOMAIN_ID, app.routes)


@pytest.mark.parametrize(
    "request_body,node_count,edge_count",
    [(DEFAULT_QUICFIRE_WORKFLOW, 15, 23), (EXAMPLE_TREE_LIST, 4, 3)],
)
def test_real_workflows_pass_every_check(request_body, node_count, edge_count):
    workflow = CreateWorkflowRequest(**request_body)
    nodes = resolve_labels(workflow.model_dump()["nodes"])
    for node in nodes:
        check_node(NODE, node, DOMAIN_ID, app.routes)
    check_loops(nodes, [node["name"] for node in nodes])
    assert len(nodes) == node_count
    assert sum(len(node["edges"]) for node in nodes) == edge_count
