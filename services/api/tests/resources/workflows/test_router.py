"""
Integration tests for api/resources/workflows/router.py: the workflow endpoints.

Requires a running local API server (http://127.0.0.1:8080) and Firestore. The
rules of the graph have their own unit tests in test_validate.py: here each one
is checked once, to see that the endpoint applies it.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from api.resources.workflows.examples import (
    EXAMPLE_EMPTY,
    EXAMPLE_NEW_NODES,
    EXAMPLE_TREE_LIST,
)
from api.resources.workflows.router import create_workflow
from api.resources.workflows.run import NOT_STARTED
from api.resources.workflows.schema import CreateWorkflowRequest
from fastapi import HTTPException
from google.cloud.firestore import FieldFilter

from lib.config import (
    DOMAINS_COLLECTION,
    EXPORTS_COLLECTION,
    FEATURES_COLLECTION,
    GRIDS_COLLECTION,
    INVENTORIES_COLLECTION,
    POINT_CLOUDS_COLLECTION,
    USERS_COLLECTION,
    WORKFLOWS_COLLECTION,
)
from tests.fixtures import (
    make_domain_data,
    make_grid_data,
    make_workflow_data,
)
from tests.resources.workflows.conftest import edge, node
from tests.resources.workflows.data import (
    DEFAULT_QUICFIRE_WORKFLOW,
    for_domain,
    switch_to_duet,
)

NO_COUNTS = dict.fromkeys(
    ["waiting", "paused", "pending", "running", "completed", "failed"], 0
)


def by_id(nodes: list[dict]) -> dict[str, dict]:
    return {n["id"]: n for n in nodes}


class TestCreateWorkflow:
    def test_create_default_quicfire_workflow(self, workflow_env):
        """15 nodes in one request come back with real IDs in all 23 edges."""
        client, domain_id, create = workflow_env
        request = for_domain(DEFAULT_QUICFIRE_WORKFLOW, domain_id)
        response = create(request)
        assert response.status_code == 201, response.text
        workflow = response.json()

        assert workflow["domain_id"] == domain_id
        assert workflow["name"] == "QUIC-Fire inputs"
        assert workflow["description"] == "The default workflow"
        assert workflow["tags"] == ["quicfire"]
        assert workflow["keep_old_results"] is False
        assert workflow["status"] == "draft"
        assert workflow["node_counts"] == {**NO_COUNTS, "waiting": 15}

        # The nodes keep the order of the request, which maps labels to IDs.
        ids = {
            sent["temp_id"]: saved["id"]
            for sent, saved in zip(request["nodes"], workflow["nodes"], strict=True)
        }
        assert all(len(node_id) == 32 for node_id in ids.values())
        for sent, saved in zip(request["nodes"], workflow["nodes"], strict=True):
            for field in ("name", "group", "path", "body"):
                assert saved[field] == sent[field]
            assert saved["edges"] == [
                {**e, "source_node_id": ids[e["source_node_id"]]} for e in sent["edges"]
            ]
            assert saved["method"] == "POST"
            assert saved["auto"] is True
            assert saved["status"] == "waiting"
            for field in ("progress", "error", "resource_id", "resource_type"):
                assert saved[field] is None
            assert "temp_id" not in saved
        assert sum(len(n["edges"]) for n in workflow["nodes"]) == 23

        read = client.get(f"/domains/{domain_id}/workflows/{workflow['id']}")
        assert read.status_code == 200
        assert {**read.json(), "nodes": by_id(read.json()["nodes"])} == {
            **workflow,
            "nodes": by_id(workflow["nodes"]),
        }

    @pytest.mark.parametrize("example", [EXAMPLE_TREE_LIST, EXAMPLE_EMPTY])
    def test_documented_examples(self, workflow_env, example):
        _, domain_id, create = workflow_env
        response = create(for_domain(example, domain_id))
        assert response.status_code == 201, response.text
        assert len(response.json()["nodes"]) == len(example.get("nodes", []))

    def test_body_that_firestore_cannot_store_as_is(self, workflow_env):
        client, domain_id, create = workflow_env
        body = {"ring": [[[0.5, 1], [2, 3]]], "fuel_load.1hr": None, "n": 2**70}
        workflow = create({"nodes": [node(domain_id, body=body)]}).json()
        read = client.get(f"/domains/{domain_id}/workflows/{workflow['id']}")
        assert read.json()["nodes"][0]["body"] == body

    def test_rejects_an_unknown_label(self, workflow_env):
        _, domain_id, create = workflow_env
        response = create({"nodes": [node(domain_id, "Trees", edges=[edge("x")])]})
        assert response.status_code == 422
        assert "'x'" in response.json()["detail"]
        assert "Trees" in response.json()["detail"]

    def test_rejects_a_loop(self, workflow_env):
        _, domain_id, create = workflow_env
        nodes = [
            node(domain_id, "Trees", temp_id="a", edges=[edge("b")]),
            node(domain_id, temp_id="b", edges=[edge("a")]),
        ]
        response = create({"nodes": nodes})
        assert response.status_code == 422
        assert "loop" in response.json()["detail"]
        assert "Trees" in response.json()["detail"]
        assert "Node 2 in the request" in response.json()["detail"]

    def test_rejects_another_domain(self, workflow_env):
        _, domain_id, create = workflow_env
        response = create({"nodes": [node("0000")]})
        assert response.status_code == 422
        assert "0000" in response.json()["detail"]
        assert domain_id in response.json()["detail"]

    def test_rejects_an_edge_on_a_filled_field(self, workflow_env):
        _, domain_id, create = workflow_env
        nodes = [
            node(domain_id, temp_id="a"),
            node(domain_id, body={"source_grid_id": "x"}, edges=[edge("a")]),
        ]
        response = create({"nodes": nodes})
        assert response.status_code == 422
        assert "source_grid_id" in response.json()["detail"]

    def test_rejects_an_edge_where_the_path_has_an_id(self, workflow_env):
        _, domain_id, create = workflow_env
        path = f"/v2/domains/{domain_id}/grids/5d0c/exports/zarr"
        nodes = [
            node(domain_id, temp_id="a"),
            node(domain_id, path=path, edges=[edge("a", "grid_id")]),
        ]
        response = create({"nodes": nodes})
        assert response.status_code == 422
        assert "'grid_id'" in response.json()["detail"]

    @pytest.mark.parametrize("kind", ["grids", "inventories"])
    def test_rejects_a_copy_node(self, workflow_env, kind):
        """No worker makes a copy, so nothing can tell a run that it ended."""
        _, domain_id, create = workflow_env
        path = f"/v2/domains/{domain_id}/{kind}/5d0c/duplicate"
        response = create({"nodes": [node(domain_id, "Copy", path=path)]})
        assert response.status_code == 422
        assert "Copy" in response.json()["detail"]
        assert "cannot be a node" in response.json()["detail"]

    def test_rejects_a_body_with_nan(self, workflow_env):
        client, domain_id, _ = workflow_env
        response = client.post(
            f"/domains/{domain_id}/workflows",
            content='{"nodes": [{"group": "output", "body": {"a": NaN}, "path": '
            f'"/v2/domains/{domain_id}/grids/uniform"}}]}}',
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422
        assert "NaN" in response.json()["detail"]

    def test_a_rejected_workflow_is_not_saved(self, workflow_env):
        client, domain_id, create = workflow_env
        assert create({"nodes": [node(domain_id), node("0000")]}).status_code == 422
        listed = client.get(f"/domains/{domain_id}/workflows").json()
        assert listed["total_items"] == 0

    def test_domain_of_another_owner_returns_404(
        self, workflow_env, domain_with_different_owner
    ):
        _, _, create = workflow_env
        response = create({}, domain_id=domain_with_different_owner["id"])
        assert response.status_code == 404

    @pytest.mark.anyio
    async def test_guest_returns_403(self):
        request = MagicMock()
        request.state = SimpleNamespace(id="guest-uid", is_guest=True)
        with pytest.raises(HTTPException) as exc:
            await create_workflow(request, {"id": "d"}, CreateWorkflowRequest())
        assert exc.value.status_code == 403
        assert "account" in exc.value.detail

    def test_over_the_limit_returns_429(self, isolated_owner, firestore_client):
        client, owner_id, seed = isolated_owner
        seed(
            USERS_COLLECTION,
            {"id": owner_id, "quota_overrides": {"max_workflows": 1}},
        )
        domain_id = seed(DOMAINS_COLLECTION, make_domain_data(owner_id=owner_id))["id"]
        seed(WORKFLOWS_COLLECTION, make_workflow_data(domain_id, owner_id=owner_id))

        response = client.post(f"/domains/{domain_id}/workflows", json={})
        assert response.status_code == 429
        detail = response.json()["detail"]
        assert detail["quota"] == "max_workflows"
        assert (detail["current"], detail["limit"]) == (1, 1)


class TestGetWorkflow:
    def test_unknown_id_returns_404(self, workflow_env):
        client, domain_id, _ = workflow_env
        response = client.get(f"/domains/{domain_id}/workflows/{'0' * 32}")
        assert response.status_code == 404

    @pytest.mark.parametrize("method", ["GET", "PATCH", "DELETE"])
    def test_another_owner_returns_404(self, client, workflow_env, method):
        """The shared test owner cannot reach the workflow of a fresh owner."""
        _, domain_id, create = workflow_env
        workflow_id = create({}).json()["id"]
        response = client.request(
            method,
            f"/domains/{domain_id}/workflows/{workflow_id}",
            json={} if method == "PATCH" else None,
        )
        assert response.status_code == 404

    @pytest.mark.parametrize("method", ["GET", "PATCH", "DELETE"])
    def test_another_domain_of_the_owner_returns_404(
        self, workflow_env, isolated_owner, method
    ):
        _, owner_id, seed = isolated_owner
        client, domain_id, create = workflow_env
        other = seed(DOMAINS_COLLECTION, make_domain_data(owner_id=owner_id))["id"]
        workflow_id = create({}).json()["id"]
        response = client.request(
            method,
            f"/domains/{other}/workflows/{workflow_id}",
            json={} if method == "PATCH" else None,
        )
        assert response.status_code == 404
        still = client.get(f"/domains/{domain_id}/workflows/{workflow_id}")
        assert still.status_code == 200


class TestListWorkflows:
    @pytest.fixture
    def listed(self, workflow_env, isolated_owner):
        """Workflows A and B in one domain, and C in another domain."""
        _, owner_id, seed = isolated_owner
        client, domain_id, create = workflow_env
        other = seed(DOMAINS_COLLECTION, make_domain_data(owner_id=owner_id))["id"]
        create({"name": "B", "nodes": [node(domain_id), node(domain_id)]})
        create({"name": "A"})
        create({"name": "C"}, domain_id=other)
        return client, domain_id

    def test_domain_list_has_counts_and_no_nodes(self, listed):
        client, domain_id = listed
        response = client.get(f"/domains/{domain_id}/workflows")
        assert response.status_code == 200
        data = response.json()
        assert data["total_items"] == 2
        assert (data["current_page"], data["page_size"]) == (0, 100)
        workflows = {w["name"]: w for w in data["workflows"]}
        assert workflows["B"]["node_counts"] == {**NO_COUNTS, "waiting": 2}
        assert workflows["A"]["node_counts"] == NO_COUNTS
        assert all("nodes" not in w for w in workflows.values())

    def test_wildcard_list_covers_all_domains(self, listed):
        client, _ = listed
        response = client.get("/domains/-/workflows")
        assert response.status_code == 200
        assert {w["name"] for w in response.json()["workflows"]} == {"A", "B", "C"}

    def test_pages(self, listed):
        client, domain_id = listed
        url = f"/domains/{domain_id}/workflows"
        pages = [client.get(f"{url}?size=1&page={i}").json() for i in range(3)]
        assert [len(p["workflows"]) for p in pages] == [1, 1, 0]
        assert client.get(f"{url}?size=101").status_code == 422

    @pytest.mark.parametrize("domain", ["one", "all"])
    @pytest.mark.parametrize("sort_by", ["created_on", "modified_on", "name"])
    @pytest.mark.parametrize("sort_order", ["ascending", "descending"])
    def test_sorting(self, listed, domain, sort_by, sort_order):
        """Each combination needs its own Firestore index."""
        client, domain_id = listed
        scope = domain_id if domain == "one" else "-"
        response = client.get(
            f"/domains/{scope}/workflows?sort_by={sort_by}&sort_order={sort_order}"
        )
        assert response.status_code == 200, response.text
        # B was created first, then A, then C (in the other domain).
        order = ["A", "B", "C"] if sort_by == "name" else ["B", "A", "C"]
        if domain == "one":
            order.remove("C")
        if sort_order == "descending":
            order.reverse()
        assert [w["name"] for w in response.json()["workflows"]] == order


class TestUpdateWorkflow:
    def test_changes_only_what_is_sent_and_keeps_the_nodes(self, workflow_env):
        client, domain_id, create = workflow_env
        before = create(
            {"name": "Old", "description": "Text", "nodes": [node(domain_id, "N")]}
        ).json()
        url = f"/domains/{domain_id}/workflows/{before['id']}"
        response = client.patch(
            url, json={"name": "New", "tags": ["t"], "keep_old_results": True}
        )
        assert response.status_code == 200
        after = response.json()
        assert datetime.fromisoformat(after["modified_on"]) > datetime.fromisoformat(
            before["modified_on"]
        )
        assert after == {
            **before,
            "name": "New",
            "tags": ["t"],
            "keep_old_results": True,
            "modified_on": after["modified_on"],
        }
        assert client.get(url).json() == after

    def test_fields_of_the_server_cannot_be_set(self, workflow_env):
        client, domain_id, create = workflow_env
        workflow_id = create({}).json()["id"]
        response = client.patch(
            f"/domains/{domain_id}/workflows/{workflow_id}",
            json={"status": "started", "owner_id": "x"},
        )
        assert response.json()["status"] == "draft"


class TestUpdateNodes:
    """PATCH of a workflow with ``nodes``, the complete new list."""

    @staticmethod
    def finish(firestore_client, url) -> dict[str, dict]:
        """Give every node a result, as a run does. Returns the node documents."""
        nodes = nodes_ref(firestore_client, url)
        for document in nodes.get():
            document.reference.update(
                {
                    "status": "completed",
                    "resource_id": f"result-of-{document.id}",
                    "resource_type": "grid",
                }
            )
        return read_documents(firestore_client, url)

    def test_switch_from_landfire_to_duet(self, workflow_env, firestore_client):
        """One request adds 1 node, changes 3 and removes 2.

        The changed nodes and the nodes after them are set back. The rest stay.
        """
        client, domain_id, create = workflow_env
        workflow = create(for_domain(DEFAULT_QUICFIRE_WORKFLOW, domain_id)).json()
        url = f"/domains/{domain_id}/workflows/{workflow['id']}"
        before = self.finish(firestore_client, url)
        ids = {n["name"]: n["id"] for n in workflow["nodes"]}
        sent = switch_to_duet(workflow)

        response = client.patch(url, json={"nodes": sent})
        assert response.status_code == 200, response.text
        saved = response.json()["nodes"]

        # The nodes keep the order of the request, which maps the label to an ID.
        assert [n["name"] for n in saved] == [n["name"] for n in sent]
        litter = saved[-1]
        assert litter["id"] not in before
        assert (litter["status"], litter["resource_id"]) == ("waiting", None)
        by_name = {n["name"]: n for n in saved}
        assert by_name["Surface fuel"]["edges"][0]["source_node_id"] == litter["id"]
        assert by_name.keys() - ids.keys() == {"Litter and grass"}
        assert ids.keys() - by_name.keys() == {"Fuel models", "Fuel loads"}
        for n in saved[:-1]:
            assert n["id"] == ids[n["name"]]
            assert n["resource_id"] == f"result-of-{n['id']}"

        after = read_documents(firestore_client, url)
        assert after.keys() == {n["id"] for n in saved}
        changed = {n["name"] for i, n in after.items() if n != before.get(i)}
        # The request changes the first three. The others need the canopy fuel.
        set_back = {
            "Canopy fuel",
            "Surface fuel",
            "QUIC-Fire files",
            "Live fuel moisture",
            "Canopy shade",
            "Dead fuel moisture",
        }
        assert changed == {"Litter and grass", *set_back}
        # A node that is set back waits for Run. Its result is checked above.
        for n in saved[:-1]:
            assert n["status"] == ("waiting" if n["name"] in set_back else "completed")
        assert by_id(client.get(url).json()["nodes"]) == by_id(saved)

    def test_changes_the_workflow_too(self, chain):
        client, url, ids = chain
        before = client.get(url).json()
        kept = [n for n in before["nodes"] if n["name"] == "A"]
        response = client.patch(url, json={"name": "New", "tags": ["t"], "nodes": kept})
        assert response.status_code == 200, response.text
        after = response.json()
        assert after["modified_on"] > before["modified_on"]
        assert after == {
            **before,
            "name": "New",
            "tags": ["t"],
            "nodes": kept,
            "node_counts": {**NO_COUNTS, "waiting": 1},
            "modified_on": after["modified_on"],
        }
        assert client.get(url).json() == after

    def test_a_changed_node_takes_the_values_of_the_request(
        self, chain, workflow_env, firestore_client
    ):
        """A field that is left out gets its default, as in a create request."""
        client, url, ids = chain
        _, domain_id, _ = workflow_env
        before = self.finish(firestore_client, url)[ids["A"]]
        sent = node(domain_id, "A2", id=ids["A"], auto=False)
        response = client.patch(url, json={"nodes": [sent]})
        assert response.status_code == 200, response.text

        after = read_documents(firestore_client, url)[ids["A"]]
        assert after.pop("modified_on") > before.pop("modified_on")
        # The body changed, so the node is set back and keeps its result.
        assert after == {
            **before,
            "name": "A2",
            "auto": False,
            "body": "{}",
            "status": "waiting",
            **NOT_STARTED,
        }

    def test_sending_the_nodes_back_changes_no_node(self, chain, firestore_client):
        client, url, _ = chain
        before = self.finish(firestore_client, url)
        nodes = client.get(url).json()["nodes"]
        response = client.patch(url, json={"nodes": nodes})
        assert response.status_code == 200, response.text
        assert response.json()["nodes"] == nodes
        assert read_documents(firestore_client, url) == before

    def test_an_empty_list_removes_every_node(self, chain, firestore_client):
        client, url, _ = chain
        response = client.patch(url, json={"nodes": []})
        assert response.status_code == 200
        assert response.json()["nodes"] == []
        assert response.json()["node_counts"] == NO_COUNTS
        assert read_documents(firestore_client, url) == {}

    def test_null_leaves_the_nodes_alone(self, chain):
        client, url, _ = chain
        before = client.get(url).json()
        response = client.patch(url, json={"nodes": None})
        assert response.status_code == 200
        assert by_id(response.json()["nodes"]) == by_id(before["nodes"])

    def test_documented_example(self, workflow_env):
        """The example edits the workflow of the create example."""
        client, domain_id, create = workflow_env
        workflow = create(for_domain(EXAMPLE_TREE_LIST, domain_id)).json()
        ids = {n["name"]: n["id"] for n in workflow["nodes"]}
        text = json.dumps(for_domain(EXAMPLE_NEW_NODES, domain_id))
        for sent in EXAMPLE_NEW_NODES["nodes"]:
            if "id" in sent:
                text = text.replace(sent["id"], ids[sent["name"]])
        url = f"/domains/{domain_id}/workflows/{workflow['id']}"
        response = client.patch(url, json=json.loads(text))
        assert response.status_code == 200, response.text
        saved = {n["name"]: n["id"] for n in response.json()["nodes"]}
        assert saved.keys() - ids.keys() == {"Species and size"}
        assert ids.keys() - saved.keys() == {"Roads"}
        assert all(saved[name] == ids[name] for name in saved.keys() & ids.keys())

    @pytest.mark.parametrize(
        "change,parts",
        [
            ({"path": "/v2/domains/0000/grids/uniform"}, ["0000"]),
            ({"body": {"source_grid_id": "x"}}, ["source_grid_id"]),
            ({"edges": [edge("nope")]}, ["'nope'"]),
            ({"id": "0" * 32}, ["0" * 32, "not in this workflow"]),
        ],
    )
    def test_one_rejected_node_saves_nothing(self, chain, workflow_env, change, parts):
        client, url, ids = chain
        _, domain_id, _ = workflow_env
        before = client.get(url).json()
        nodes = [
            node(domain_id, "A2", id=ids["A"]),
            node(domain_id, "New", temp_id="new"),
            {**node(domain_id, "Bad", id=ids["B"], edges=[edge("new")]), **change},
        ]
        response = client.patch(url, json={"name": "New", "nodes": nodes})
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail.startswith("Node 'Bad'")
        for part in parts:
            assert part in detail
        after = client.get(url).json()
        assert {**after, "nodes": by_id(after["nodes"])} == {
            **before,
            "nodes": by_id(before["nodes"]),
        }

    def test_rejects_an_edge_to_a_node_that_is_left_out(self, chain):
        client, url, ids = chain
        nodes = [n for n in client.get(url).json()["nodes"] if n["name"] != "A"]
        response = client.patch(url, json={"nodes": nodes})
        assert response.status_code == 422
        assert ids["A"] in response.json()["detail"]
        assert "Node 'B'" in response.json()["detail"]

    def test_rejects_a_repeated_id(self, chain, workflow_env):
        client, url, ids = chain
        _, domain_id, _ = workflow_env
        nodes = [node(domain_id, name, id=ids["A"]) for name in ("A", "A again")]
        response = client.patch(url, json={"nodes": nodes})
        assert response.status_code == 422
        assert ids["A"] in response.json()["detail"]
        assert "A again" in response.json()["detail"]

    def test_rejects_a_loop(self, chain, workflow_env):
        client, url, ids = chain
        _, domain_id, _ = workflow_env
        nodes = [
            node(domain_id, "A", id=ids["A"], edges=[edge("new")]),
            node(domain_id, "New", temp_id="new", edges=[edge(ids["A"])]),
        ]
        response = client.patch(url, json={"nodes": nodes})
        assert response.status_code == 422
        assert "loop" in response.json()["detail"]

    def test_the_node_of_another_workflow_is_rejected(self, chain, workflow_env):
        client, url, ids = chain
        _, domain_id, create = workflow_env
        other = create({"nodes": [node(domain_id, "Other")]}).json()
        response = client.patch(url, json={"nodes": other["nodes"]})
        assert response.status_code == 422
        assert other["nodes"][0]["id"] in response.json()["detail"]

    def test_the_last_of_two_lists_wins_as_a_whole(self, chain, workflow_env):
        """Parallel saves never mix: the workflow has the nodes of one of them."""
        client, url, ids = chain
        _, domain_id, _ = workflow_env
        lists = [
            [node(domain_id, f"A{i}", id=ids["A"]), node(domain_id, f"New {i}")]
            for i in range(4)
        ]
        with ThreadPoolExecutor(len(lists)) as pool:
            responses = list(
                pool.map(lambda nodes: client.patch(url, json={"nodes": nodes}), lists)
            )
        assert [r.status_code for r in responses] == [200] * len(lists)
        saved = client.get(url).json()
        last = max(responses, key=lambda r: r.json()["modified_on"]).json()
        assert by_id(saved["nodes"]) == by_id(last["nodes"])
        assert len(saved["nodes"]) == 2


def nodes_ref(firestore_client, url):
    workflow_id = url.rsplit("/", 1)[-1]
    workflow = firestore_client.collection(WORKFLOWS_COLLECTION).document(workflow_id)
    return workflow.collection("nodes")


def read_documents(firestore_client, url) -> dict[str, dict]:
    return {d.id: d.to_dict() for d in nodes_ref(firestore_client, url).get()}


class TestDeleteWorkflow:
    def test_delete_workflow_keeps_grid(
        self, workflow_env, isolated_owner, firestore_client
    ):
        _, owner_id, seed = isolated_owner
        client, domain_id, create = workflow_env
        grid = seed(GRIDS_COLLECTION, make_grid_data(domain_id, owner_id=owner_id))
        workflow_id = create({"nodes": [node(domain_id), node(domain_id)]}).json()["id"]
        ref = firestore_client.collection(WORKFLOWS_COLLECTION).document(workflow_id)
        assert len(ref.collection("nodes").get()) == 2

        url = f"/domains/{domain_id}/workflows/{workflow_id}"
        response = client.delete(url)
        assert response.status_code == 204
        assert response.content == b""
        assert client.get(url).status_code == 404
        assert client.delete(url).status_code == 404
        assert ref.collection("nodes").get() == []
        assert client.get(f"/domains/{domain_id}/grids/{grid['id']}").status_code == 200


def test_workflow_calls_create_no_resources(workflow_env, firestore_client):
    """Saving never starts work: only Run does."""
    client, domain_id, create = workflow_env
    workflow = create(for_domain(DEFAULT_QUICFIRE_WORKFLOW, domain_id)).json()
    url = f"/domains/{domain_id}/workflows/{workflow['id']}"
    client.patch(url, json={"name": "New"})
    switched = client.patch(url, json={"nodes": switch_to_duet(workflow)})
    assert switched.status_code == 200, switched.text

    read = client.get(url).json()
    assert read["status"] == "draft"
    assert {n["status"] for n in read["nodes"]} == {"waiting"}
    assert_no_resources(firestore_client, domain_id)


def assert_no_resources(firestore_client, domain_id):
    for collection in (
        GRIDS_COLLECTION,
        INVENTORIES_COLLECTION,
        FEATURES_COLLECTION,
        POINT_CLOUDS_COLLECTION,
        EXPORTS_COLLECTION,
    ):
        query = firestore_client.collection(collection).where(
            filter=FieldFilter("domain_id", "==", domain_id)
        )
        assert query.limit(1).get() == [], collection
