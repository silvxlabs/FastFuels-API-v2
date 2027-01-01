"""Tests for what a change of a user does to a workflow after a run.

A node that is "set back" waits for Run again, with no call and no job in
progress, and it keeps its old result. The four kinds of change:

1. A change of the path, the body or the edges of a node sets that node and
   the nodes after it back.
2. Removing a node sets the nodes after it back.
3. Any other change, such as a new name, sets nothing back.
4. A hand edit of a result sets ``edited`` on its node, and sets the nodes
   after it back.

No worker and no queue take part. The clients send the skip header, so a create
call and a hand edit save a ``pending`` result and start no worker. A test
writes the final status on a result as a worker does, and calls the signal path
itself.

Requires a running local API server (http://127.0.0.1:8080) and Firestore.
"""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import httpx
import pytest
from api.resources.inventories.modifications.examples import EXAMPLE_REMOVE_SMALL_TREES
from api.resources.inventories.treatments.examples import EXAMPLE_DIAMETER_FROM_BELOW
from api.resources.workflows import run as run_module
from api.resources.workflows.run import note_hand_edit, set_back

from lib.config import WORKFLOWS_COLLECTION
from tests.resources.workflows.test_advance import (
    CLEAR_AT_FEATURE,
    FEATURE_EDGE_FIELD,
    INTERNAL_FIELDS,
    JOB_ERROR,
    RunEnv,
    assert_not_started,
)
from tests.resources.workflows.test_run import export_node, run, work


@pytest.fixture
def env(isolated_owner, firestore_client):
    client, owner_id, seed = isolated_owner
    env = RunEnv(client, owner_id, seed, firestore_client)
    yield env
    env.clean_up()


@pytest.fixture
def finished(env):
    """A workflow that ran to the end: roads -> grid -> export, and other.

    Returns ``(workflow_id, nodes)``, with the saved nodes by name.
    """
    workflow_id = env.create(
        env.node("roads", "features/road/osm"),
        env.grid_node(
            "grid", body=CLEAR_AT_FEATURE, edges=[("roads", FEATURE_EDGE_FIELD)]
        ),
        export_node(env),
        env.grid_node("other"),
    )
    return workflow_id, run_to_the_end(env, workflow_id)


@pytest.fixture
def trees(env):
    """A workflow that ran to the end: pim -> trees -> csv.

    ``trees`` is an inventory. Returns ``(workflow_id, nodes)``.
    """
    workflow_id = env.create(
        env.node("pim", "grids/pim/treemap"),
        env.node(
            "trees", "inventories/tree/pim", edges=[("pim", "source_pim_grid_id")]
        ),
        env.node(
            "csv",
            "inventories/{inventory_id}/exports/csv",
            edges=[("trees", "inventory_id")],
        ),
    )
    return workflow_id, run_to_the_end(env, workflow_id)


def run_to_the_end(env, workflow_id) -> dict[str, dict]:
    assert run(env, workflow_id).status_code == 200
    work(env, workflow_id)
    nodes = env.nodes(workflow_id)
    assert {node["status"] for node in nodes.values()} == {"completed"}
    return nodes


def workflow_url(env, workflow_id) -> str:
    return f"/domains/{env.domain_id}/workflows/{workflow_id}"


def change(env, workflow_id, node, **fields) -> httpx.Response:
    """Change one node with the endpoint of the node."""
    url = f"{workflow_url(env, workflow_id)}/nodes/{node['id']}"
    return env.client.patch(url, json=fields)


def read(env, workflow_id) -> dict:
    response = env.client.get(workflow_url(env, workflow_id))
    assert response.status_code == 200, response.text
    return response.json()


def edit_grid_by_hand(env, grid_id) -> httpx.Response:
    """Set one band of a finished grid to 0, with the modifications endpoint."""
    url = f"/domains/{env.domain_id}/grids/{grid_id}"
    band = env.client.get(url).json()["bands"][0]["key"]
    action = {"band": band, "modifier": "replace", "value": 0}
    rule = {"conditions": [], "actions": [action]}
    return env.client.post(f"{url}/modifications", json={"modifications": [rule]})


def assert_set_back(node: dict, old: dict):
    assert node["status"] == "waiting"
    assert node["error"] is None
    assert node["edited"] is False
    assert_not_started(node)
    # The old result stays until a new one is ready.
    assert node["resource_id"] == old["resource_id"]
    assert node["resource_type"] == old["resource_type"]


def assert_only_set_back(env, workflow_id, old, names) -> dict[str, dict]:
    """Only the named nodes are set back. The other nodes got no write."""
    nodes = env.nodes(workflow_id)
    for name, node in nodes.items():
        if name in names:
            assert_set_back(node, old[name])
        else:
            assert node == old[name], name
    return nodes


class TestSetBack:
    def test_returns_the_jobs_in_progress_and_writes_only_what_changes(self):
        now = datetime.now(UTC)
        transaction = MagicMock()
        nodes = [
            {
                "id": "job",
                "status": "pending",
                "call_started": True,
                "job_resource_id": "grid-1",
                "job_resource_type": "grid",
            },
            {"id": "done", "status": "completed", "edited": True},
            {"id": "waits", "status": "waiting"},
            {"id": "not named", "status": "completed"},
        ]
        not_named = dict(nodes[3])

        dropped = set_back(
            MagicMock(), nodes, {"job", "done", "waits"}, transaction, now
        )

        # No node points to these results now.
        assert dropped == [("grid", "grid-1")]
        # The node that already waits, and the node that is not named, stay.
        assert transaction.update.call_count == 2
        for node in nodes[:2]:
            assert node["status"] == "waiting"
            assert node["error"] is None
            assert node["edited"] is False
            assert node["modified_on"] == now
            assert_not_started(node)
        assert nodes[2] == {"id": "waits", "status": "waiting"}
        assert nodes[3] == not_named


class TestChangedNode:
    """Case 1: the path, the body or the edges of a node change."""

    def test_new_body_sets_the_node_and_the_nodes_after_it_back(self, env, finished):
        workflow_id, old = finished

        response = change(env, workflow_id, old["roads"], body={"name": "New roads"})

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "waiting"
        # The grid needs the roads, and the export needs the grid.
        assert_only_set_back(env, workflow_id, old, {"roads", "grid", "export"})

    def test_new_path_sets_the_node_back(self, env, finished):
        workflow_id, old = finished
        path = f"/v2/domains/{env.domain_id}/grids/topography/3dep"

        response = change(env, workflow_id, old["other"], path=path)

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "waiting"
        assert response.json()["resource_id"] == old["other"]["resource_id"]
        assert_only_set_back(env, workflow_id, old, {"other"})

    def test_new_edges_set_the_node_back(self, env, finished):
        workflow_id, old = finished
        edges = [{"source_node_id": old["other"]["id"], "field": "grid_id"}]

        response = change(env, workflow_id, old["export"], edges=edges)

        assert response.status_code == 200, response.text
        assert_only_set_back(env, workflow_id, old, {"export"})

    def test_same_values_sent_again_set_nothing_back(self, env, finished):
        workflow_id, old = finished
        grid = old["grid"]

        response = change(
            env, workflow_id, grid, path=grid["path"], edges=grid["edges"]
        )

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "completed"
        nodes = env.nodes(workflow_id)
        assert nodes["grid"] == {**grid, "modified_on": nodes["grid"]["modified_on"]}
        assert_only_set_back(env, workflow_id, {**old, "grid": nodes["grid"]}, set())

    def test_list_of_nodes_with_a_new_body_sets_the_nodes_back(self, env, finished):
        workflow_id, old = finished
        sent = read(env, workflow_id)["nodes"]
        for node in sent:
            if node["name"] == "grid":
                node["body"] = {**CLEAR_AT_FEATURE, "name": "Changed grid"}
            if node["name"] == "other":
                node["name"] = "renamed"

        response = env.client.patch(
            workflow_url(env, workflow_id), json={"nodes": sent}
        )

        assert response.status_code == 200, response.text
        answer = response.json()
        statuses = {node["name"]: node["status"] for node in answer["nodes"]}
        assert statuses == {
            "roads": "completed",
            "grid": "waiting",
            "export": "waiting",
            "renamed": "completed",
        }
        assert answer["node_counts"]["waiting"] == 2
        assert answer["node_counts"]["completed"] == 2
        nodes = env.nodes(workflow_id)
        assert nodes["roads"] == old["roads"]
        assert_set_back(nodes["grid"], old["grid"])
        assert_set_back(nodes["export"], old["export"])
        assert nodes["renamed"]["status"] == "completed"
        assert nodes["renamed"]["resource_id"] == old["other"]["resource_id"]

    def test_list_of_nodes_sent_again_sets_nothing_back(self, env, finished):
        workflow_id, old = finished
        sent = read(env, workflow_id)["nodes"]

        response = env.client.patch(
            workflow_url(env, workflow_id), json={"nodes": sent}
        )

        assert response.status_code == 200, response.text
        assert env.nodes(workflow_id) == old


class TestRemovedNode:
    """Case 2: a node is removed."""

    def test_removed_node_sets_the_nodes_after_it_back(self, env, finished):
        workflow_id, old = finished
        url = f"{workflow_url(env, workflow_id)}/nodes/{old['roads']['id']}"

        assert env.client.delete(url).status_code == 204

        nodes = assert_only_set_back(env, workflow_id, old, {"grid", "export"})
        assert nodes.keys() == {"grid", "export", "other"}
        # The result of the removed node is kept.
        [feature] = env.results(workflow_id, "feature")
        assert feature["id"] == old["roads"]["resource_id"]

    def test_removed_last_node_sets_nothing_back(self, env, finished):
        workflow_id, old = finished
        url = f"{workflow_url(env, workflow_id)}/nodes/{old['export']['id']}"

        assert env.client.delete(url).status_code == 204

        del old["export"]
        assert env.nodes(workflow_id) == old

    def test_list_without_a_node_sets_the_nodes_after_it_back(self, env, finished):
        workflow_id, old = finished
        sent = [n for n in read(env, workflow_id)["nodes"] if n["name"] != "roads"]
        for node in sent:
            # The grid cannot keep its edge to a node that is not in the list.
            if node["name"] == "grid":
                node.update(body={}, edges=[])

        response = env.client.patch(
            workflow_url(env, workflow_id), json={"nodes": sent}
        )

        assert response.status_code == 200, response.text
        nodes = assert_only_set_back(env, workflow_id, old, {"grid", "export"})
        assert nodes.keys() == {"grid", "export", "other"}


class TestOtherChange:
    """Case 3: a change that does not touch the path, the body or the edges."""

    def test_new_name_auto_and_group_set_nothing_back(self, env, finished):
        workflow_id, old = finished
        fields = {"name": "Roads from OSM", "auto": False, "group": "features"}

        response = change(env, workflow_id, old["roads"], **fields)

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "completed"
        nodes = env.nodes(workflow_id)
        renamed = nodes.pop("Roads from OSM")
        assert renamed == {
            **old.pop("roads"),
            **fields,
            "modified_on": renamed["modified_on"],
        }
        assert nodes == old

    def test_new_name_of_the_workflow_sets_nothing_back(self, env, finished):
        workflow_id, old = finished

        response = env.client.patch(
            workflow_url(env, workflow_id), json={"name": "New name"}
        )

        assert response.status_code == 200, response.text
        assert response.json()["node_counts"]["completed"] == 4
        assert env.nodes(workflow_id) == old


class TestRunAfterAChange:
    def test_only_the_changed_node_and_the_nodes_after_it_are_made_again(
        self, env, finished
    ):
        workflow_id, old = finished
        body = {**CLEAR_AT_FEATURE, "name": "Changed grid"}
        assert change(env, workflow_id, old["grid"], body=body).status_code == 200

        response = run(env, workflow_id)

        assert response.status_code == 200, response.text
        assert response.json()["node_counts"]["pending"] == 2
        assert response.json()["node_counts"]["completed"] == 2

        work(env, workflow_id)

        new = env.nodes(workflow_id)
        assert {node["status"] for node in new.values()} == {"completed"}
        # The nodes that did not change keep their results, and got no write.
        assert new["roads"] == old["roads"]
        assert new["other"] == old["other"]
        # One new result for each node that was set back, and no other one.
        # Each new result replaced the old one, which is deleted.
        [feature] = env.results(workflow_id, "feature")
        assert feature["id"] == old["roads"]["resource_id"]
        grids = {grid["id"]: grid for grid in env.results(workflow_id)}
        assert grids.keys() == {
            new["grid"]["resource_id"],
            old["other"]["resource_id"],
        }
        assert len(grids) == 2
        assert new["grid"]["resource_id"] != old["grid"]["resource_id"]
        exports = {e["id"]: e for e in env.results(workflow_id, "export")}
        assert exports.keys() == {new["export"]["resource_id"]}
        assert new["export"]["resource_id"] != old["export"]["resource_id"]
        # The new results come from the new body and from each other.
        new_grid = grids[new["grid"]["resource_id"]]
        assert new_grid["name"] == "Changed grid"
        condition = new_grid["modifications"][0]["conditions"][0]
        assert condition["feature_id"] == feature["id"]
        new_export = exports[new["export"]["resource_id"]]
        assert new_export["source"]["grid_id"] == new_grid["id"]


class TestJobInProgress:
    def test_node_with_a_job_is_set_back_and_the_next_run_makes_a_new_job(self, env):
        workflow_id = env.create(env.grid_node("grid"), export_node(env))
        assert run(env, workflow_id).status_code == 200
        assert env.advance(workflow_id).status_code == 204
        started = env.nodes(workflow_id)["grid"]
        old_job = started["job_resource_id"]
        assert old_job is not None

        response = change(env, workflow_id, started, body={"name": "Changed"})

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "waiting"
        nodes = env.nodes(workflow_id)
        for node in nodes.values():
            assert node["status"] == "waiting"
            assert node["resource_id"] is None
            assert_not_started(node)

        # The old job did not end, so its result is deleted. A signal starts
        # nothing.
        assert env.results(workflow_id) == []
        assert env.advance(workflow_id).status_code == 204

        assert env.nodes(workflow_id) == nodes
        assert env.results(workflow_id, "export") == []

        # The next Run makes a new result from the new body.
        assert run(env, workflow_id).status_code == 200
        assert env.advance(workflow_id).status_code == 204
        new_job = env.nodes(workflow_id)["grid"]["job_resource_id"]
        assert new_job not in (None, old_job)
        [grid] = env.results(workflow_id)
        assert grid["id"] == new_job
        assert grid["name"] == "Changed"

    def test_hand_edit_sets_back_a_node_after_it_that_has_a_job(self, env):
        workflow_id = env.create(env.grid_node("grid"), export_node(env))
        assert run(env, workflow_id).status_code == 200
        assert env.advance(workflow_id).status_code == 204
        grid_id = env.nodes(workflow_id)["grid"]["job_resource_id"]
        env.end_job("grid", grid_id)
        assert env.advance(workflow_id).status_code == 204
        old = env.nodes(workflow_id)
        old_job = old["export"]["job_resource_id"]
        assert old_job is not None

        assert edit_grid_by_hand(env, grid_id).status_code == 200

        nodes = env.nodes(workflow_id)
        assert nodes["grid"]["status"] == "completed"
        assert nodes["grid"]["edited"] is True
        assert_set_back(nodes["export"], old["export"])

        # The old export did not end, so it is deleted. A signal starts nothing.
        assert env.results(workflow_id, "export") == []
        assert env.advance(workflow_id).status_code == 204

        assert env.nodes(workflow_id) == nodes


class TestHandEdit:
    """Case 4: a user changes a finished result in place."""

    def test_grid_modifications_mark_the_node_and_set_the_nodes_after_it_back(
        self, env, finished
    ):
        workflow_id, old = finished
        grid_id = old["grid"]["resource_id"]

        response = edit_grid_by_hand(env, grid_id)

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "pending"
        nodes = env.nodes(workflow_id)
        # The node of the result keeps its status.
        assert nodes["grid"] == {
            **old["grid"],
            "edited": True,
            "modified_on": nodes["grid"]["modified_on"],
        }
        assert_only_set_back(
            env, workflow_id, {**old, "grid": nodes["grid"]}, {"export"}
        )

        # GET shows the mark, and not the fields of the start code.
        answer = env.client.get(workflow_url(env, workflow_id))
        shown = {node["name"]: node for node in answer.json()["nodes"]}
        assert {name: node["edited"] for name, node in shown.items()} == {
            "roads": False,
            "grid": True,
            "export": False,
            "other": False,
        }
        assert shown["grid"]["status"] == "completed"
        assert shown["export"]["status"] == "waiting"
        for field in (*INTERNAL_FIELDS, "owner_access", "owner_id"):
            assert field not in answer.text

    @pytest.mark.parametrize(
        ("call", "body"),
        [
            ("modifications", EXAMPLE_REMOVE_SMALL_TREES),
            ("treatments", EXAMPLE_DIAMETER_FROM_BELOW),
        ],
    )
    def test_inventory_edit_marks_the_node_and_sets_the_nodes_after_it_back(
        self, env, trees, call, body
    ):
        workflow_id, old = trees
        inventory_id = old["trees"]["resource_id"]

        response = env.client.post(
            f"/domains/{env.domain_id}/inventories/{inventory_id}/{call}", json=body
        )

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "pending"
        nodes = env.nodes(workflow_id)
        assert nodes["trees"] == {
            **old["trees"],
            "edited": True,
            "modified_on": nodes["trees"]["modified_on"],
        }
        # The grid before the inventory got no write.
        assert_only_set_back(
            env, workflow_id, {**old, "trees": nodes["trees"]}, {"csv"}
        )

    def test_run_during_a_hand_edit_starts_the_nodes_after_it_when_it_ends(
        self, env, finished
    ):
        workflow_id, old = finished
        grid_id = old["grid"]["resource_id"]
        assert edit_grid_by_hand(env, grid_id).status_code == 200

        response = run(env, workflow_id)

        # Run is accepted while the edit is in the queue.
        assert response.status_code == 200, response.text
        nodes = env.nodes(workflow_id)
        assert nodes["grid"]["status"] == "completed"
        assert nodes["export"]["status"] == "pending"

        # The edit is in the queue, and then it works: the export does not start.
        assert env.advance(workflow_id).status_code == 204
        env.end_job("grid", grid_id, "running")
        assert env.advance(workflow_id).status_code == 204
        nodes = env.nodes(workflow_id)
        assert nodes["export"]["status"] == "pending"
        assert_not_started(nodes["export"])
        assert len(env.results(workflow_id, "export")) == 1

        # The edit ends, and its worker sends the signal.
        env.end_job("grid", grid_id)
        assert env.advance(workflow_id).status_code == 204
        new_job = env.nodes(workflow_id)["export"]["job_resource_id"]
        assert new_job not in (None, old["export"]["resource_id"])

        work(env, workflow_id)

        nodes = env.nodes(workflow_id)
        assert nodes["export"]["status"] == "completed"
        assert nodes["export"]["resource_id"] == new_job
        # The edited grid was not made again, and it keeps its mark.
        assert nodes["grid"]["resource_id"] == grid_id
        assert nodes["grid"]["edited"] is True
        assert len(env.results(workflow_id)) == 2
        # The new export replaced the old one, which is deleted.
        [export] = env.results(workflow_id, "export")
        assert export["id"] == new_job
        assert export["source"]["grid_id"] == grid_id

    def test_failed_hand_edit_fails_its_node_and_run_makes_the_result_again(
        self, env, finished
    ):
        workflow_id, old = finished
        grid_id = old["grid"]["resource_id"]
        assert edit_grid_by_hand(env, grid_id).status_code == 200
        assert run(env, workflow_id).status_code == 200

        env.end_job("grid", grid_id, "failed", JOB_ERROR)
        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        assert nodes["grid"]["status"] == "failed"
        assert nodes["grid"]["error"] == JOB_ERROR
        assert nodes["grid"]["edited"] is True
        assert nodes["export"]["status"] == "pending"
        assert_not_started(nodes["export"])

        # Run makes the grid again. The new result was not edited by hand.
        assert run(env, workflow_id).status_code == 200
        work(env, workflow_id)

        nodes = env.nodes(workflow_id)
        assert nodes["grid"]["status"] == "completed"
        assert nodes["grid"]["resource_id"] != grid_id
        assert nodes["grid"]["edited"] is False
        assert nodes["export"]["status"] == "completed"

    def test_change_of_an_edited_node_removes_the_mark(self, env, finished):
        workflow_id, old = finished
        grid_id = old["grid"]["resource_id"]
        assert edit_grid_by_hand(env, grid_id).status_code == 200
        edited = env.nodes(workflow_id)
        assert edited["grid"]["edited"] is True

        body = {**CLEAR_AT_FEATURE, "name": "Changed grid"}
        response = change(env, workflow_id, edited["grid"], body=body)

        assert response.status_code == 200, response.text
        assert response.json()["edited"] is False
        assert_only_set_back(env, workflow_id, edited, {"grid"})

    def test_edit_of_a_result_with_no_node_changes_nothing(self, env, finished):
        workflow_id, old = finished
        grid_id = old["grid"]["resource_id"]
        url = f"{workflow_url(env, workflow_id)}/nodes/{old['grid']['id']}"
        assert env.client.delete(url).status_code == 204
        ref = env.db.collection(WORKFLOWS_COLLECTION).document(workflow_id)
        workflow = ref.get().to_dict()
        nodes = env.nodes(workflow_id)

        assert edit_grid_by_hand(env, grid_id).status_code == 200

        assert env.nodes(workflow_id) == nodes
        assert ref.get().to_dict() == workflow

    def test_edit_succeeds_after_the_workflow_is_deleted(self, env, finished):
        workflow_id, old = finished
        assert env.client.delete(workflow_url(env, workflow_id)).status_code == 204

        response = edit_grid_by_hand(env, old["grid"]["resource_id"])

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "pending"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_error_of_the_workflow_does_not_leave_the_function(self):
        result = {"id": "grid-1", "workflow_id": "workflow-1"}

        with patch.object(
            run_module, "read_nodes", side_effect=RuntimeError("no database")
        ) as read_nodes:
            await note_hand_edit(MagicMock(), result)

        read_nodes.assert_called_once()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_result_that_no_workflow_made_reads_nothing(self):
        with patch.object(run_module, "read_nodes") as read_nodes:
            await note_hand_edit(MagicMock(), {"id": "grid-1"})

        read_nodes.assert_not_called()
