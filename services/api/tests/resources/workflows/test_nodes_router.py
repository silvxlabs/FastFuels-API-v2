"""
Integration tests for api/resources/workflows/router.py: the node endpoints.

Requires a running local API server (http://127.0.0.1:8080) and Firestore.
"""

from concurrent.futures import ThreadPoolExecutor

import pytest
from api.resources.workflows.examples import EXAMPLE_NODE

from lib.config import DOMAINS_COLLECTION, WORKFLOWS_COLLECTION
from tests.fixtures import make_domain_data
from tests.resources.workflows.conftest import edge, node
from tests.resources.workflows.data import for_domain
from tests.resources.workflows.test_router import assert_no_resources


@pytest.fixture
def chain(workflow_env):
    """A saved workflow A -> B -> C.

    Yields ``(client, url, ids)``, with the URL of the workflow and the node IDs
    by name.
    """
    client, domain_id, create = workflow_env
    workflow = create(
        {
            "nodes": [
                node(domain_id, "A", temp_id="a", body={"x": [[1]]}),
                node(domain_id, "B", temp_id="b", edges=[edge("a")]),
                node(domain_id, "C", temp_id="c", edges=[edge("b")]),
            ]
        }
    ).json()
    url = f"/domains/{domain_id}/workflows/{workflow['id']}"
    return client, url, {n["name"]: n["id"] for n in workflow["nodes"]}


def read_nodes(client, url) -> dict[str, dict]:
    return {n["id"]: n for n in client.get(url).json()["nodes"]}


class TestCreateNode:
    def test_adds_a_node(self, chain, workflow_env):
        client, url, ids = chain
        _, domain_id, _ = workflow_env
        before = client.get(url).json()
        sent = node(
            domain_id, "D", body={"y": 1}, auto=False, edges=[edge(ids["C"], "f.0")]
        )
        response = client.post(f"{url}/nodes", json=sent)
        assert response.status_code == 201, response.text
        added = response.json()
        assert {k: added[k] for k in sent} == sent
        assert added["status"] == "waiting"
        assert len(added["id"]) == 32

        after = client.get(url).json()
        assert after["node_counts"]["waiting"] == 4
        assert after["modified_on"] > before["modified_on"]
        after_nodes = {n["id"]: n for n in after["nodes"]}
        assert after_nodes.pop(added["id"]) == added
        assert after_nodes == {n["id"]: n for n in before["nodes"]}

    def test_documented_example(self, chain, workflow_env):
        client, url, ids = chain
        _, domain_id, _ = workflow_env
        body = for_domain(EXAMPLE_NODE, domain_id)
        body["edges"][0]["source_node_id"] = ids["A"]
        assert client.post(f"{url}/nodes", json=body).status_code == 201

    def test_rejects_an_unknown_source(self, chain, workflow_env):
        client, url, _ = chain
        _, domain_id, _ = workflow_env
        response = client.post(
            f"{url}/nodes", json=node(domain_id, "D", edges=[edge("nope")])
        )
        assert response.status_code == 422
        assert "'nope'" in response.json()["detail"]
        assert "'D'" in response.json()["detail"]

    def test_rejects_another_domain(self, chain):
        client, url, _ = chain
        response = client.post(f"{url}/nodes", json=node("0000"))
        assert response.status_code == 422
        assert "0000" in response.json()["detail"]

    def test_node_limit(self, workflow_env):
        client, domain_id, create = workflow_env
        workflow = create({"nodes": [node(domain_id)] * 50}).json()
        url = f"/domains/{domain_id}/workflows/{workflow['id']}"
        response = client.post(f"{url}/nodes", json=node(domain_id))
        assert response.status_code == 422
        assert "50" in response.json()["detail"]
        assert client.get(url).json()["node_counts"]["waiting"] == 50


class TestUpdateNode:
    def test_patch_node_leaves_other_nodes_unchanged(
        self, chain, workflow_env, firestore_client
    ):
        client, url, ids = chain
        ref = firestore_client.collection(WORKFLOWS_COLLECTION).document(
            url.rsplit("/", 1)[-1]
        )
        documents = {d.id: d.to_dict() for d in ref.collection("nodes").get()}
        modified_on = client.get(url).json()["modified_on"]

        response = client.patch(f"{url}/nodes/{ids['B']}", json={"auto": False})
        assert response.status_code == 200, response.text
        changed = response.json()
        assert changed["auto"] is False

        after = {d.id: d.to_dict() for d in ref.collection("nodes").get()}
        before_b, after_b = documents.pop(ids["B"]), after.pop(ids["B"])
        assert after == documents
        assert after_b.pop("modified_on") > before_b.pop("modified_on")
        assert after_b == {**before_b, "auto": False}
        workflow = client.get(url).json()
        assert workflow["modified_on"] > modified_on
        assert next(n for n in workflow["nodes"] if n["id"] == ids["B"]) == changed

    def test_switch_the_call(self, chain, workflow_env):
        """Another way to make the same result: a new path, body and edges."""
        client, url, ids = chain
        _, domain_id, _ = workflow_env
        change = {
            "name": "B2",
            "group": "fuel.surface",
            "path": f"/v2/domains/{domain_id}/grids/{{grid_id}}/duplicate",
            "body": {"name": None},
            "edges": [edge(ids["A"], "grid_id")],
        }
        response = client.patch(f"{url}/nodes/{ids['B']}", json=change)
        assert response.status_code == 200, response.text
        assert {k: response.json()[k] for k in change} == change
        assert read_nodes(client, url)[ids["B"]] == response.json()

    def test_checks_the_merged_node(self, chain):
        """The new body fills a field that a saved edge fills."""
        client, url, ids = chain
        response = client.patch(
            f"{url}/nodes/{ids['B']}", json={"body": {"source_grid_id": "x"}}
        )
        assert response.status_code == 422
        assert "source_grid_id" in response.json()["detail"]

    def test_real_id_in_the_path_needs_the_edge_removed(self, workflow_env):
        """A new path alone would leave an edge that fills nothing."""
        client, domain_id, create = workflow_env
        grids = f"/v2/domains/{domain_id}/grids"
        copy = node(
            domain_id,
            path=f"{grids}/{{grid_id}}/duplicate",
            edges=[edge("a", "grid_id")],
        )
        workflow = create({"nodes": [node(domain_id, temp_id="a"), copy]}).json()
        url = f"/domains/{domain_id}/workflows/{workflow['id']}"
        node_id = workflow["nodes"][1]["id"]
        before = read_nodes(client, url)

        change = {"path": f"{grids}/5d0c/duplicate"}
        response = client.patch(f"{url}/nodes/{node_id}", json=change)
        assert response.status_code == 422
        assert "'grid_id'" in response.json()["detail"]
        assert read_nodes(client, url) == before

        response = client.patch(f"{url}/nodes/{node_id}", json={**change, "edges": []})
        assert response.status_code == 200, response.text
        assert response.json()["path"] == change["path"]

    def test_rejects_an_unknown_source(self, chain):
        client, url, ids = chain
        response = client.patch(
            f"{url}/nodes/{ids['A']}", json={"edges": [edge("nope")]}
        )
        assert response.status_code == 422
        assert "'nope'" in response.json()["detail"]

    @pytest.mark.parametrize("source", ["A", "C"])
    def test_rejects_a_loop(self, chain, source):
        client, url, ids = chain
        before = read_nodes(client, url)
        response = client.patch(
            f"{url}/nodes/{ids['A']}", json={"edges": [edge(ids[source])]}
        )
        assert response.status_code == 422
        assert "loop" in response.json()["detail"]
        assert read_nodes(client, url) == before

    def test_rejects_another_domain(self, chain):
        client, url, ids = chain
        response = client.patch(
            f"{url}/nodes/{ids['A']}",
            json={"path": "/v2/domains/0000/grids/uniform"},
        )
        assert response.status_code == 422
        assert "0000" in response.json()["detail"]

    def test_parallel_patches_cannot_make_a_loop(self, workflow_env):
        """Each edge is fine alone. Together they are a loop, so one must fail."""
        client, domain_id, create = workflow_env
        workflow = create(
            {"nodes": [node(domain_id, "A"), node(domain_id, "B")]}
        ).json()
        url = f"/domains/{domain_id}/workflows/{workflow['id']}/nodes"
        a, b = (n["id"] for n in workflow["nodes"])
        with ThreadPoolExecutor(2) as pool:
            responses = list(
                pool.map(
                    lambda pair: client.patch(
                        f"{url}/{pair[0]}", json={"edges": [edge(pair[1])]}
                    ),
                    [(a, b), (b, a)],
                )
            )
        assert sorted(r.status_code for r in responses) == [200, 422]

    def test_parallel_patches_all_succeed(self, workflow_env):
        client, domain_id, create = workflow_env
        count = 12
        workflow = create({"nodes": [node(domain_id)] * count}).json()
        url = f"/domains/{domain_id}/workflows/{workflow['id']}"
        ids = [n["id"] for n in workflow["nodes"]]
        # New edges read every node, so these edits collide in their reads too.
        changes = [{"name": f"New {i}", "edges": []} for i in range(count)]
        with ThreadPoolExecutor(count) as pool:
            responses = list(
                pool.map(
                    lambda node_id, change: client.patch(
                        f"{url}/nodes/{node_id}", json=change
                    ),
                    ids,
                    changes,
                )
            )
        assert [r.status_code for r in responses] == [200] * count
        nodes = read_nodes(client, url)
        assert [nodes[node_id]["name"] for node_id in ids] == [
            change["name"] for change in changes
        ]


class TestDeleteNode:
    def test_delete_node_that_others_use(self, chain):
        client, url, ids = chain
        before = read_nodes(client, url)
        modified_on = client.get(url).json()["modified_on"]

        response = client.delete(f"{url}/nodes/{ids['A']}")
        assert response.status_code == 204
        assert response.content == b""

        # B keeps its edge to A, so that a user can see what is missing.
        del before[ids["A"]]
        assert read_nodes(client, url) == before
        assert client.get(url).json()["modified_on"] > modified_on

        node_b = f"{url}/nodes/{ids['B']}"
        assert client.patch(node_b, json={"name": "New"}).status_code == 200
        dead_edge = client.patch(node_b, json={"edges": [edge(ids["A"])]})
        assert dead_edge.status_code == 422
        assert ids["A"] in dead_edge.json()["detail"]
        assert client.patch(node_b, json={"edges": []}).status_code == 200

    def test_no_node_outlives_a_workflow_deleted_during_adds(
        self, workflow_env, firestore_client
    ):
        client, domain_id, create = workflow_env
        workflow_id = create({"nodes": [node(domain_id)] * 3}).json()["id"]
        url = f"/domains/{domain_id}/workflows/{workflow_id}"
        with ThreadPoolExecutor(5) as pool:
            adds = [
                pool.submit(client.post, f"{url}/nodes", json=node(domain_id))
                for _ in range(4)
            ]
            assert pool.submit(client.delete, url).result().status_code == 204
            assert {add.result().status_code for add in adds} <= {201, 404}
        ref = firestore_client.collection(WORKFLOWS_COLLECTION).document(workflow_id)
        assert list(ref.collection("nodes").list_documents()) == []


class TestMissingNodes:
    @pytest.mark.parametrize("method", ["PATCH", "DELETE"])
    def test_unknown_node_returns_404(self, chain, method):
        client, url, _ = chain
        response = client.request(
            method,
            f"{url}/nodes/{'0' * 32}",
            json={} if method == "PATCH" else None,
        )
        assert response.status_code == 404

    @pytest.mark.parametrize("method", ["POST", "PATCH", "DELETE"])
    def test_another_workflow_returns_404(self, chain, workflow_env, method):
        """A node is reached only through its own workflow."""
        client, url, ids = chain
        _, domain_id, create = workflow_env
        if method == "POST":
            workflow_id, suffix = "0" * 32, "nodes"
        else:
            workflow_id, suffix = create({}).json()["id"], f"nodes/{ids['A']}"
        response = client.request(
            method,
            f"/domains/{domain_id}/workflows/{workflow_id}/{suffix}",
            json=node(domain_id) if method != "DELETE" else None,
        )
        assert response.status_code == 404
        assert ids["A"] in read_nodes(client, url)


@pytest.mark.parametrize("method", ["POST", "PATCH", "DELETE"])
class TestNodeAccess:
    """Each request is valid except for who sends it, or through which domain."""

    @staticmethod
    def assert_refused(sender, domain_id, method, chain):
        """``sender`` gets a 404 through ``domain_id``, and nothing changes."""
        client, url, ids = chain
        before = client.get(url).json()
        nodes = f"/domains/{domain_id}/workflows/{before['id']}/nodes"
        if method == "POST":
            response = sender.post(nodes, json=node(domain_id))
        else:
            response = sender.request(
                method,
                f"{nodes}/{ids['A']}",
                json={"name": "Changed"} if method == "PATCH" else None,
            )
        assert response.status_code == 404
        after = client.get(url).json()
        assert after["modified_on"] == before["modified_on"]
        assert {n["id"]: n for n in after["nodes"]} == {
            n["id"]: n for n in before["nodes"]
        }

    def test_another_owner_returns_404(self, client, chain, workflow_env, method):
        _, domain_id, _ = workflow_env
        self.assert_refused(client, domain_id, method, chain)

    def test_another_owner_with_their_own_domain_returns_404(
        self, client, domain_for_testing, chain, method
    ):
        self.assert_refused(client, domain_for_testing["id"], method, chain)

    def test_another_domain_of_the_owner_returns_404(
        self, chain, isolated_owner, method
    ):
        owner_client, owner_id, seed = isolated_owner
        other = seed(DOMAINS_COLLECTION, make_domain_data(owner_id=owner_id))["id"]
        self.assert_refused(owner_client, other, method, chain)


def test_node_calls_create_no_resources(chain, workflow_env, firestore_client):
    """Saving never starts work: only Run does."""
    client, url, ids = chain
    _, domain_id, _ = workflow_env
    responses = [
        client.post(f"{url}/nodes", json=node(domain_id, "D")),
        client.patch(f"{url}/nodes/{ids['A']}", json={"auto": True, "body": {"a": 1}}),
        client.delete(f"{url}/nodes/{ids['C']}"),
    ]
    assert [r.status_code for r in responses] == [201, 200, 204]

    workflow = client.get(url).json()
    assert workflow["status"] == "draft"
    assert {n["status"] for n in workflow["nodes"]} == {"waiting"}
    assert_no_resources(firestore_client, domain_id)
