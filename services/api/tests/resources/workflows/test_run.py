"""Tests for the Run endpoint (``start_run`` in api/resources/workflows/run.py).

No worker and no queue take part. The clients send the skip header, so a create
call saves its result as ``pending`` and starts no worker, and Run adds no
signal. A test stands in for both: it calls the signal path itself, and it
writes the final status on a result as a worker does.

Requires a running local API server (http://127.0.0.1:8080) and Firestore.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from api.app import app
from api.resources.keys.schema import Access
from api.resources.workflows import run as run_module
from api.resources.workflows.router import run_workflow, update_workflow
from api.resources.workflows.run import _call_in_progress, nodes_after, start_run
from api.resources.workflows.schema import UpdateWorkflowRequest
from api.resources.workflows.storage import update_node_if, workflow_ref
from api.tasks import SKIP_DISPATCH_HEADER
from fastapi import HTTPException

from lib.config import GRIDS_COLLECTION, WORKFLOWS_COLLECTION
from tests.conftest import TEST_URL
from tests.resources.workflows.conftest import edge
from tests.resources.workflows.test_advance import (
    CLEAR_AT_FEATURE,
    COLLECTIONS,
    FEATURE_EDGE_FIELD,
    INTERNAL_FIELDS,
    JOB_ERROR,
    RunEnv,
    assert_not_started,
)

SIGNAL = "api.resources.workflows.run.signal_workflow"


@pytest.fixture
def env(isolated_owner, firestore_client):
    client, owner_id, seed = isolated_owner
    env = RunEnv(client, owner_id, seed, firestore_client)
    yield env
    env.clean_up()


def run_url(env, workflow_id) -> str:
    return f"/domains/{env.domain_id}/workflows/{workflow_id}/run"


def run(env, workflow_id) -> httpx.Response:
    return env.client.post(run_url(env, workflow_id))


def export_node(env, name="export", source="grid") -> dict:
    """A node that exports the grid of the node ``source``."""
    return env.node(name, "grids/{grid_id}/exports/zarr", edges=[(source, "grid_id")])


def saved_workflow(env, workflow_id) -> dict:
    ref = env.db.collection(WORKFLOWS_COLLECTION).document(workflow_id)
    return ref.get().to_dict()


def delete_result(env, resource_type, resource_id):
    env.db.collection(COLLECTIONS[resource_type]).document(resource_id).delete()


def work(env, workflow_id):
    """Stand in for the signals and the workers until no job is in progress."""
    for _ in range(10):
        assert env.advance(workflow_id).status_code == 204
        jobs = [n for n in env.nodes(workflow_id).values() if n.get("job_resource_id")]
        if not jobs:
            return
        for job in jobs:
            env.end_job(job["job_resource_type"], job["job_resource_id"])
    raise AssertionError("the workflow did not come to an end")


class TestNodesAfter:
    def test_finds_the_nodes_that_need_a_node_through_other_nodes(self):
        nodes = [
            {"id": "a", "edges": []},
            {"id": "b", "edges": [edge("a")]},
            {"id": "c", "edges": [edge("b"), edge("other", "x")]},
            {"id": "other", "edges": []},
            {"id": "d", "edges": [edge("other")]},
        ]

        assert nodes_after({"a"}, nodes) == {"b", "c"}
        assert nodes_after({"b", "other"}, nodes) == {"c", "d"}
        assert nodes_after({"c"}, nodes) == set()
        assert nodes_after(set(), nodes) == set()


class TestCheck:
    def test_problems_give_422_and_nothing_changes(self, env):
        workflow_id = env.create(
            env.grid_node("bad", body={"version": "1999"}),
            export_node(env, source="bad"),
            env.node("no grid", "grids/no-such-grid/exports/zarr"),
        )
        workflow = saved_workflow(env, workflow_id)
        nodes = env.nodes(workflow_id)

        response = run(env, workflow_id)

        assert response.status_code == 422
        problems = response.json()["detail"]
        assert all(problem.keys() == {"loc", "msg", "type"} for problem in problems)
        assert {tuple(problem["loc"]) for problem in problems} == {
            ("nodes", nodes["bad"]["id"], "body", "version"),
            ("nodes", nodes["no grid"]["id"], "path", "grid_id"),
        }
        assert saved_workflow(env, workflow_id) == workflow
        assert workflow["status"] == "draft"
        assert "owner_access" not in workflow
        assert env.nodes(workflow_id) == nodes
        assert env.advance(workflow_id).status_code == 204
        assert env.results(workflow_id) == []


class TestRun:
    def test_run_accepts_the_nodes(self, env):
        workflow_id = env.create(env.grid_node("grid"), export_node(env))

        response = run(env, workflow_id)

        assert response.status_code == 200, response.text
        workflow = response.json()
        assert workflow["status"] == "started"
        assert workflow["node_counts"]["pending"] == 2
        assert [n["status"] for n in workflow["nodes"]] == ["pending"] * 2
        for field in (*INTERNAL_FIELDS, "owner_access", "owner_id"):
            assert field not in response.text
        # The answer has the shape of a GET of the workflow.
        read = env.client.get(f"/domains/{env.domain_id}/workflows/{workflow_id}")
        assert read.json() == workflow

        saved = saved_workflow(env, workflow_id)
        assert saved["status"] == "started"
        assert saved["owner_access"] == "personal"
        for saved_node in env.nodes(workflow_id).values():
            assert saved_node["status"] == "pending"
            assert_not_started(saved_node)
        # Run itself starts no node.
        assert env.results(workflow_id) == []

    def test_run_twice_starts_no_node_twice(self, env):
        workflow_id = env.create(env.grid_node("grid"))

        assert run(env, workflow_id).status_code == 200
        assert env.advance(workflow_id).status_code == 204
        started = env.nodes(workflow_id)["grid"]
        assert run(env, workflow_id).status_code == 200
        assert env.advance(workflow_id).status_code == 204

        [grid] = env.results(workflow_id)
        assert started["job_resource_id"] == grid["id"]
        # The second Run found nothing to change.
        assert env.nodes(workflow_id)["grid"] == started

    def test_second_run_before_the_signal_changes_no_node(self, env):
        workflow_id = env.create(env.grid_node("grid"))
        assert run(env, workflow_id).status_code == 200
        accepted = env.nodes(workflow_id)

        assert run(env, workflow_id).status_code == 200

        assert env.nodes(workflow_id) == accepted

    def test_failed_node_is_made_again_with_no_error(self, env):
        workflow_id = env.create(env.grid_node("grid"), env.grid_node("other"))
        run(env, workflow_id)
        env.advance(workflow_id)
        nodes = env.nodes(workflow_id)
        env.end_job("grid", nodes["grid"]["job_resource_id"], "failed", JOB_ERROR)
        env.end_job("grid", nodes["other"]["job_resource_id"])
        env.advance(workflow_id)
        nodes = env.nodes(workflow_id)
        assert nodes["grid"]["status"] == "failed"
        assert nodes["grid"]["error"] == JOB_ERROR

        response = run(env, workflow_id)

        assert response.status_code == 200
        assert response.json()["node_counts"] == {
            **dict.fromkeys(("waiting", "paused", "running", "failed"), 0),
            "pending": 1,
            "completed": 1,
        }
        again = env.nodes(workflow_id)
        assert again["grid"]["status"] == "pending"
        assert again["grid"]["error"] is None
        assert_not_started(again["grid"])
        assert again["other"] == nodes["other"]

        work(env, workflow_id)

        assert env.nodes(workflow_id)["grid"]["status"] == "completed"
        # The failed grid, the grid of the second try, and the grid of "other".
        assert len(env.results(workflow_id)) == 3

    def test_paused_node_continues_after_auto_on_and_run(self, env):
        workflow_id = env.create(env.grid_node("grid", auto=False))
        run(env, workflow_id)
        env.advance(workflow_id)
        paused = env.nodes(workflow_id)["grid"]
        assert paused["status"] == "paused"

        # With auto off, a second Run gives the same end.
        run(env, workflow_id)
        env.advance(workflow_id)
        assert env.nodes(workflow_id)["grid"]["status"] == "paused"
        assert env.results(workflow_id) == []

        node_url = f"/domains/{env.domain_id}/workflows/{workflow_id}/nodes"
        env.client.patch(f"{node_url}/{paused['id']}", json={"auto": True})
        run(env, workflow_id)
        env.advance(workflow_id)

        [grid] = env.results(workflow_id)
        assert env.nodes(workflow_id)["grid"]["job_resource_id"] == grid["id"]


class TestGoneResults:
    def test_deleted_result_is_made_again_with_the_nodes_after_it(self, env):
        workflow_id = env.create(
            env.grid_node("grid"), export_node(env), env.grid_node("other")
        )
        run(env, workflow_id)
        work(env, workflow_id)
        old = env.nodes(workflow_id)
        assert [n["status"] for n in old.values()] == ["completed"] * 3
        delete_result(env, "grid", old["grid"]["resource_id"])

        response = run(env, workflow_id)

        assert response.status_code == 200
        accepted = env.nodes(workflow_id)
        assert accepted["grid"]["status"] == "pending"
        assert accepted["grid"]["resource_id"] is None
        assert accepted["grid"]["resource_type"] is None
        # The node after it keeps its old result until the new one is ready.
        assert accepted["export"]["status"] == "pending"
        assert accepted["export"]["resource_id"] == old["export"]["resource_id"]
        assert accepted["other"] == old["other"]

        work(env, workflow_id)

        new = env.nodes(workflow_id)
        assert [n["status"] for n in new.values()] == ["completed"] * 3
        grids = {grid["id"] for grid in env.results(workflow_id)}
        assert grids == {new["grid"]["resource_id"], old["other"]["resource_id"]}
        assert new["export"]["resource_id"] != old["export"]["resource_id"]
        exports = {e["id"]: e for e in env.results(workflow_id, "export")}
        # This task deletes no result, so the old export is still there.
        assert exports.keys() == {
            old["export"]["resource_id"],
            new["export"]["resource_id"],
        }
        new_export = exports[new["export"]["resource_id"]]
        assert new_export["source"]["grid_id"] == new["grid"]["resource_id"]

    def test_job_of_a_node_after_a_deleted_result_is_dropped(self, env):
        workflow_id = env.create(env.grid_node("grid"), export_node(env))
        run(env, workflow_id)
        env.advance(workflow_id)
        env.end_job("grid", env.nodes(workflow_id)["grid"]["job_resource_id"])
        env.advance(workflow_id)
        old = env.nodes(workflow_id)
        assert old["export"]["job_resource_id"] is not None
        delete_result(env, "grid", old["grid"]["resource_id"])

        assert run(env, workflow_id).status_code == 200

        nodes = env.nodes(workflow_id)
        assert nodes["grid"]["status"] == "pending"
        assert nodes["export"]["status"] == "pending"
        assert_not_started(nodes["export"])

        work(env, workflow_id)

        new = env.nodes(workflow_id)
        exports = {e["id"]: e for e in env.results(workflow_id, "export")}
        new_export = exports[new["export"]["resource_id"]]
        assert new_export["id"] != old["export"]["job_resource_id"]
        assert new_export["source"]["grid_id"] == new["grid"]["resource_id"]

    def test_pending_node_whose_job_is_gone_starts_again(self, env):
        workflow_id = env.create(env.grid_node("grid"))
        run(env, workflow_id)
        env.advance(workflow_id)
        old_job = env.nodes(workflow_id)["grid"]["job_resource_id"]
        delete_result(env, "grid", old_job)

        assert run(env, workflow_id).status_code == 200

        saved = env.nodes(workflow_id)["grid"]
        assert saved["status"] == "pending"
        assert_not_started(saved)

        env.advance(workflow_id)

        [grid] = env.results(workflow_id)
        assert grid["id"] != old_job
        assert env.nodes(workflow_id)["grid"]["job_resource_id"] == grid["id"]


class TestNodesInProgress:
    def test_cut_off_call_loses_the_mark_and_a_job_stays(self, env):
        workflow_id = env.create(env.grid_node("cut off"), env.grid_node("job"))
        run(env, workflow_id)
        # What the API leaves if it stops between the mark and the answer.
        ref = env.db.collection(WORKFLOWS_COLLECTION).document(workflow_id)
        nodes = env.nodes(workflow_id)
        cut_off = ref.collection("nodes").document(nodes["cut off"]["id"])
        cut_off.update({"call_started": True})
        # The other node starts its job.
        assert env.advance(workflow_id).status_code == 204
        before = env.nodes(workflow_id)
        assert before["job"]["job_resource_id"] is not None
        assert before["cut off"]["call_started"] is True
        assert before["cut off"]["job_resource_id"] is None

        assert run(env, workflow_id).status_code == 200

        after = env.nodes(workflow_id)
        assert after["job"] == before["job"]
        assert after["cut off"]["status"] == "pending"
        assert_not_started(after["cut off"])

        assert env.advance(workflow_id).status_code == 204

        assert env.nodes(workflow_id)["cut off"]["job_resource_id"] is not None
        assert len(env.results(workflow_id)) == 2

    @pytest.mark.parametrize("status", ["pending", "running"])
    def test_run_is_accepted_during_a_hand_edit(self, env, status):
        workflow_id = env.create(env.grid_node("grid"), export_node(env))
        run(env, workflow_id)
        env.advance(workflow_id)
        grid_id = env.nodes(workflow_id)["grid"]["job_resource_id"]
        env.end_job("grid", grid_id)
        env.advance(workflow_id)
        before = env.nodes(workflow_id)
        assert before["grid"]["status"] == "completed"
        # A hand edit puts the result back in work.
        env.end_job("grid", grid_id, status)

        response = run(env, workflow_id)

        assert response.status_code == 200
        assert env.nodes(workflow_id) == before


class TestRunToTheEnd:
    def test_three_nodes_in_a_chain_run_to_the_end(self, env):
        workflow_id = env.create(
            env.node("roads", "features/road/osm"),
            env.grid_node(
                "grid", body=CLEAR_AT_FEATURE, edges=[("roads", FEATURE_EDGE_FIELD)]
            ),
            export_node(env),
        )

        assert run(env, workflow_id).status_code == 200

        # The test is the workers: after each signal, it ends the job that the
        # signal started, and it sends the next signal.
        order = []
        for _ in range(3):
            assert env.advance(workflow_id).status_code == 204
            [job] = [
                n for n in env.nodes(workflow_id).values() if n.get("job_resource_id")
            ]
            order.append(job["name"])
            env.end_job(job["job_resource_type"], job["job_resource_id"])
        assert env.advance(workflow_id).status_code == 204

        assert order == ["roads", "grid", "export"]
        nodes = env.nodes(workflow_id)
        [feature] = env.results(workflow_id, "feature")
        [grid] = env.results(workflow_id, "grid")
        [export] = env.results(workflow_id, "export")
        for name, result in (("roads", feature), ("grid", grid), ("export", export)):
            assert nodes[name]["status"] == "completed"
            assert nodes[name]["resource_id"] == result["id"]
            assert_not_started(nodes[name])
            assert result["owner_id"] == env.owner_id
        # Each edge filled the ID of the result before it.
        condition = grid["modifications"][0]["conditions"][0]
        assert condition["feature_id"] == feature["id"]
        assert export["source"]["grid_id"] == grid["id"]

        read = env.client.get(f"/domains/{env.domain_id}/workflows/{workflow_id}")
        assert read.json()["status"] == "started"
        assert read.json()["node_counts"]["completed"] == 3


class TestAccess:
    def test_no_key_returns_401(self, env):
        workflow_id = env.create(env.grid_node("grid"))

        with httpx.Client(base_url=TEST_URL, timeout=30.0) as no_key:
            response = no_key.post(run_url(env, workflow_id))

        assert response.status_code == 401
        assert env.nodes(workflow_id)["grid"]["status"] == "waiting"

    def test_workflow_of_another_owner_returns_404(self, env, client):
        workflow_id = env.create(env.grid_node("grid"))

        # The shared client has the key of another owner.
        assert client.post(run_url(env, workflow_id)).status_code == 404
        assert env.nodes(workflow_id)["grid"]["status"] == "waiting"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_guest_gets_the_answer_of_the_other_write_endpoints(self, env):
        # A guest cannot create a workflow, so each write endpoint finds none.
        workflow_id = env.create(env.grid_node("grid"))
        request = MagicMock()
        request.state = SimpleNamespace(
            id="guest-uid", is_guest=True, access=Access.PERSONAL
        )
        domain = {"id": env.domain_id}

        with pytest.raises(HTTPException) as run_error:
            await run_workflow(request, domain, workflow_id)
        with pytest.raises(HTTPException) as update_error:
            await update_workflow(request, domain, workflow_id, UpdateWorkflowRequest())

        assert run_error.value.status_code == update_error.value.status_code == 404
        assert run_error.value.detail == update_error.value.detail
        assert env.nodes(workflow_id)["grid"]["status"] == "waiting"


@pytest.mark.asyncio(loop_scope="session")
class TestSignal:
    """The app runs inside the test process here, so the signal can be replaced."""

    async def run(self, env, workflow_id, headers=None) -> httpx.Response:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        key = {"API-KEY": env.client.headers["API-KEY"]}
        async with httpx.AsyncClient(
            transport=transport, base_url="http://api", headers=key
        ) as client:
            return await client.post("/v2" + run_url(env, workflow_id), headers=headers)

    async def test_each_run_adds_one_signal(self, env):
        workflow_id = env.create(env.grid_node("grid"))

        with patch(SIGNAL) as signal:
            first = await self.run(env, workflow_id)
            second = await self.run(env, workflow_id)

        assert first.status_code == second.status_code == 200
        assert signal.call_count == 2
        signal.assert_called_with({"workflow_id": workflow_id})

    async def test_skip_header_adds_no_signal(self, env):
        workflow_id = env.create(env.grid_node("grid"))

        with patch(SIGNAL) as signal:
            response = await self.run(env, workflow_id, {SKIP_DISPATCH_HEADER: "1"})

        assert response.status_code == 200
        signal.assert_not_called()

    async def test_problems_add_no_signal(self, env):
        workflow_id = env.create(env.grid_node("bad", body={"version": "1999"}))

        with patch(SIGNAL) as signal:
            response = await self.run(env, workflow_id)

        assert response.status_code == 422
        signal.assert_not_called()

    async def test_error_of_the_signal_is_a_server_error(self, env):
        workflow_id = env.create(env.grid_node("grid"))

        with patch(SIGNAL, side_effect=RuntimeError("no queue")):
            response = await self.run(env, workflow_id)

        assert response.status_code == 500
        assert "no queue" not in response.text
        # The nodes are accepted, so the next Run only has to add the signal.
        assert env.nodes(workflow_id)["grid"]["status"] == "pending"
        with patch(SIGNAL) as signal:
            assert (await self.run(env, workflow_id)).status_code == 200
        signal.assert_called_once_with({"workflow_id": workflow_id})


@pytest.mark.asyncio(loop_scope="session")
class TestRunAndAdvanceTogether:
    async def test_write_of_advance_during_a_run_is_not_lost(self, env, monkeypatch):
        """``advance`` saves the job of a node between the read and the write of Run.

        Firestore lets one of the two finish first. If it is ``advance``, Run
        reads the node again and leaves the job. If it is Run, the write of
        ``advance`` tests the node again and is not made. In no case does
        ``advance`` save a job that Run then removes.
        """
        workflow_id = env.create(env.grid_node("grid"))
        assert run(env, workflow_id).status_code == 200
        node_id = env.nodes(workflow_id)["grid"]["id"]
        # The create call of the node is in progress.
        saved_workflow_ref = env.db.collection(WORKFLOWS_COLLECTION).document(
            workflow_id
        )
        saved_workflow_ref.collection("nodes").document(node_id).update(
            {"call_started": True}
        )
        job = {"id": uuid4().hex, "owner_id": env.owner_id, "status": "pending"}
        env.seed(GRIDS_COLLECTION, job)
        ref = workflow_ref(workflow_id)
        check = run_module.check_workflow
        writes = []

        async def check_while_advance_writes(*args):
            # Run read the nodes and did not write them yet.
            if not writes:
                changes = {"job_resource_id": job["id"], "job_resource_type": "grid"}
                write = update_node_if(ref, node_id, _call_in_progress, changes)
                writes.append(asyncio.create_task(write))
                await asyncio.sleep(0.3)
            return await check(*args)

        monkeypatch.setattr(run_module, "check_workflow", check_while_advance_writes)
        with patch(SIGNAL):
            await start_run(ref, env.domain_id, app.routes, "personal")
        [write] = writes
        job_was_saved = await write

        saved = env.nodes(workflow_id)["grid"]
        if job_was_saved:
            assert saved["job_resource_id"] == job["id"]
            assert saved["call_started"] is True
        else:
            assert_not_started(saved)
