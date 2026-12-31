"""Tests for the results that a workflow deletes.

A finished result is always kept. Two kinds of result are deleted:

1. The old result of a node, when the new one is ready, unless the workflow
   has ``keep_old_results``.
2. The result of a job that did not end, when no node points to it any more:
   its node went back to ``waiting``, its node was removed, or the workflow was
   deleted. "Did not end" means that the result says ``pending`` or
   ``running``.

No worker and no queue take part. The clients send the skip header, so a create
call saves a ``pending`` result and starts no worker. A test writes the status
on a result as a worker does, and calls the signal path itself.

Requires a running local API server (http://127.0.0.1:8080) and Firestore.
"""

from contextlib import contextmanager
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from api.app import app
from api.auth import Owner
from api.resources.keys.schema import Access
from api.resources.workflows import run as run_module
from api.resources.workflows.calls import call_as_owner
from api.resources.workflows.run import advance, delete_result
from api.tasks import SKIP_DISPATCH_HEADER, skip_dispatch

from lib.config import POINT_CLOUDS_COLLECTION, WORKFLOWS_COLLECTION
from tests.resources.workflows.test_advance import (
    COLLECTIONS,
    RunEnv,
    assert_not_started,
)
from tests.resources.workflows.test_changes import (
    change,
    edit_grid_by_hand,
    read,
    workflow_url,
)
from tests.resources.workflows.test_run import export_node, run, work

ALL_COLLECTIONS = {**COLLECTIONS, "pointcloud": POINT_CLOUDS_COLLECTION}
NEW_BODY = {"name": "Changed"}


@pytest.fixture
def env(isolated_owner, firestore_client):
    client, owner_id, seed = isolated_owner
    env = RunEnv(client, owner_id, seed, firestore_client)
    yield env
    env.clean_up()


def exists(env, resource_type, resource_id) -> bool:
    collection = env.db.collection(ALL_COLLECTIONS[resource_type])
    return collection.document(resource_id).get().exists


def node_url(env, workflow_id, node) -> str:
    return f"{workflow_url(env, workflow_id)}/nodes/{node['id']}"


def node_ref(env, workflow_id, node):
    workflow = env.db.collection(WORKFLOWS_COLLECTION).document(workflow_id)
    return workflow.collection("nodes").document(node["id"])


def start(env, *nodes) -> tuple[str, dict[str, dict]]:
    """Save a workflow, press Run and send one signal.

    Returns the workflow ID and the saved nodes by name. Each node that needs
    no other node has a job in progress.
    """
    workflow_id = env.create(*nodes)
    assert run(env, workflow_id).status_code == 200
    assert env.advance(workflow_id).status_code == 204
    return workflow_id, env.nodes(workflow_id)


def start_export(env) -> tuple[str, dict[str, dict]]:
    """grid -> export. The grid is completed, and the export has a job."""
    workflow_id, nodes = start(env, env.grid_node("grid"), export_node(env))
    env.end_job("grid", nodes["grid"]["job_resource_id"])
    assert env.advance(workflow_id).status_code == 204
    nodes = env.nodes(workflow_id)
    assert nodes["grid"]["status"] == "completed"
    assert nodes["export"]["job_resource_id"] is not None
    return workflow_id, nodes


def make_again(env, **workflow_fields) -> tuple[str, str, str]:
    """A node that has a result, and a job in progress that makes a new one.

    Returns the workflow ID, the ID of the old result and the ID of the job.
    """
    workflow_id = env.create(env.grid_node("grid"))
    if workflow_fields:
        response = env.client.patch(
            workflow_url(env, workflow_id), json=workflow_fields
        )
        assert response.status_code == 200, response.text
    assert run(env, workflow_id).status_code == 200
    work(env, workflow_id)
    node = env.nodes(workflow_id)["grid"]
    old_result = node["resource_id"]
    assert change(env, workflow_id, node, body=NEW_BODY).status_code == 200
    assert run(env, workflow_id).status_code == 200
    assert env.advance(workflow_id).status_code == 204
    job = env.nodes(workflow_id)["grid"]["job_resource_id"]
    assert job not in (None, old_result)
    return workflow_id, old_result, job


@pytest.fixture(params=["completed", "running"])
def finished(env, request) -> tuple[str, dict[str, dict]]:
    """grid -> export, run to the end. Returns the workflow ID and the nodes.

    With ``running``, the grid is under a hand edit: its node is ``completed``,
    and the result says ``running``. Such a result counts as finished.
    """
    workflow_id = env.create(env.grid_node("grid"), export_node(env))
    assert run(env, workflow_id).status_code == 200
    work(env, workflow_id)
    nodes = env.nodes(workflow_id)
    assert {node["status"] for node in nodes.values()} == {"completed"}
    env.end_job("grid", nodes["grid"]["resource_id"], request.param)
    return workflow_id, nodes


@contextmanager
def no_workers():
    """What the skip header does, for code that runs inside the test process."""
    token = skip_dispatch.set(True)
    try:
        yield
    finally:
        skip_dispatch.reset(token)


async def send(env, method, url, **kwargs) -> httpx.Response:
    """Send a request to the app inside the test process.

    A test can then replace the calls that the app makes to itself.
    """
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    headers = {"API-KEY": env.client.headers["API-KEY"], SKIP_DISPATCH_HEADER: "1"}
    async with httpx.AsyncClient(
        transport=transport, base_url="http://api", headers=headers
    ) as client:
        return await client.request(method, "/v2" + url, **kwargs)


class TestOldResult:
    """The old result of a node stays until the new one is ready."""

    def test_old_result_is_deleted_after_the_new_one_is_ready(self, env):
        workflow_id, old_result, job = make_again(env)

        # While the new job is in progress, the node keeps the old result.
        assert env.nodes(workflow_id)["grid"]["resource_id"] == old_result
        assert exists(env, "grid", old_result)

        env.end_job("grid", job)
        assert env.advance(workflow_id).status_code == 204

        assert env.nodes(workflow_id)["grid"]["resource_id"] == job
        assert not exists(env, "grid", old_result)
        assert exists(env, "grid", job)

    def test_keep_old_results_keeps_the_old_result(self, env):
        workflow_id, old_result, job = make_again(env, keep_old_results=True)

        env.end_job("grid", job)
        assert env.advance(workflow_id).status_code == 204

        assert env.nodes(workflow_id)["grid"]["resource_id"] == job
        assert exists(env, "grid", old_result)
        assert exists(env, "grid", job)

    def test_failed_new_job_keeps_the_old_result(self, env):
        workflow_id, old_result, job = make_again(env)

        env.end_job("grid", job, "failed")
        assert env.advance(workflow_id).status_code == 204

        node = env.nodes(workflow_id)["grid"]
        assert node["status"] == "failed"
        assert node["resource_id"] == old_result
        assert exists(env, "grid", old_result)
        # A failed result is finished, so it is kept too.
        assert exists(env, "grid", job)

    def test_old_result_that_was_edited_by_hand_is_deleted_too(self, env):
        workflow_id, old_result, job = make_again(env)
        # The hand edit of the old result is still in progress.
        env.end_job("grid", old_result, "running")

        env.end_job("grid", job)
        assert env.advance(workflow_id).status_code == 204

        assert env.nodes(workflow_id)["grid"]["resource_id"] == job
        assert not exists(env, "grid", old_result)

    def test_old_result_that_is_already_gone_is_not_an_error(self, env):
        workflow_id, old_result, job = make_again(env)
        env.db.collection(COLLECTIONS["grid"]).document(old_result).delete()

        env.end_job("grid", job)
        assert env.advance(workflow_id).status_code == 204

        assert env.nodes(workflow_id)["grid"]["resource_id"] == job

    def test_result_that_is_ready_at_the_answer_replaces_the_old_one(self, env):
        roads = [env.upload_road(), env.upload_road()]
        body = {"source_feature_ids": roads}
        workflow_id, nodes = start(
            env, env.node("roads", "features/road/concatenate", body)
        )
        old_result = nodes["roads"]["resource_id"]
        assert nodes["roads"]["status"] == "completed"
        new_body = {"source_feature_ids": roads[::-1]}
        response = change(env, workflow_id, nodes["roads"], body=new_body)
        assert response.status_code == 200, response.text
        assert exists(env, "feature", old_result)

        assert run(env, workflow_id).status_code == 200
        assert env.advance(workflow_id).status_code == 204

        node = env.nodes(workflow_id)["roads"]
        assert node["status"] == "completed"
        assert node["resource_id"] != old_result
        assert not exists(env, "feature", old_result)
        # The two features that the call reads are not results of the workflow.
        assert all(exists(env, "feature", road) for road in roads)


class TestNodeSetBack:
    """A node goes back to ``waiting`` while its job is in progress."""

    @pytest.mark.parametrize("status", ["pending", "running"])
    def test_change_of_a_node_deletes_the_job_that_did_not_end(self, env, status):
        workflow_id, nodes = start(env, env.grid_node("grid"))
        job = nodes["grid"]["job_resource_id"]
        env.end_job("grid", job, status)

        response = change(env, workflow_id, nodes["grid"], body=NEW_BODY)

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "waiting"
        assert_not_started(env.nodes(workflow_id)["grid"])
        assert not exists(env, "grid", job)

    @pytest.mark.parametrize("status", ["completed", "failed"])
    def test_job_that_ended_before_the_change_is_kept(self, env, status):
        workflow_id, nodes = start(env, env.grid_node("grid"))
        job = nodes["grid"]["job_resource_id"]
        # The job ended, and its signal did not arrive yet.
        env.end_job("grid", job, status)

        response = change(env, workflow_id, nodes["grid"], body=NEW_BODY)

        assert response.status_code == 200, response.text
        assert exists(env, "grid", job)
        # The signal arrives. The node does not take the result.
        saved = env.nodes(workflow_id)
        assert env.advance(workflow_id).status_code == 204
        assert env.nodes(workflow_id) == saved
        assert saved["grid"]["status"] == "waiting"
        assert saved["grid"]["resource_id"] is None

    def test_job_of_a_node_after_the_changed_node_is_deleted(self, env):
        workflow_id, nodes = start_export(env)
        job = nodes["export"]["job_resource_id"]

        response = change(env, workflow_id, nodes["grid"], body=NEW_BODY)

        assert response.status_code == 200, response.text
        assert_not_started(env.nodes(workflow_id)["export"])
        assert not exists(env, "export", job)
        # The finished result of the changed node is kept.
        assert exists(env, "grid", nodes["grid"]["resource_id"])

    def test_list_of_nodes_with_a_new_body_deletes_the_job(self, env):
        workflow_id, nodes = start(env, env.grid_node("grid"), env.grid_node("other"))
        sent = read(env, workflow_id)["nodes"]
        for node in sent:
            if node["name"] == "grid":
                node["body"] = NEW_BODY

        response = env.client.patch(
            workflow_url(env, workflow_id), json={"nodes": sent}
        )

        assert response.status_code == 200, response.text
        assert not exists(env, "grid", nodes["grid"]["job_resource_id"])
        # The node that did not change keeps its job.
        assert exists(env, "grid", nodes["other"]["job_resource_id"])
        assert env.nodes(workflow_id)["other"] == nodes["other"]

    def test_hand_edit_deletes_the_job_of_a_node_after_it(self, env):
        workflow_id, nodes = start_export(env)
        grid_id = nodes["grid"]["resource_id"]
        job = nodes["export"]["job_resource_id"]

        response = edit_grid_by_hand(env, grid_id)

        assert response.status_code == 200, response.text
        saved = env.nodes(workflow_id)
        assert saved["grid"]["edited"] is True
        assert saved["export"]["status"] == "waiting"
        assert not exists(env, "export", job)
        assert exists(env, "grid", grid_id)

    def test_finished_result_of_a_node_that_goes_back_is_kept(self, env, finished):
        workflow_id, nodes = finished

        response = change(env, workflow_id, nodes["grid"], body=NEW_BODY)

        assert response.status_code == 200, response.text
        saved = env.nodes(workflow_id)
        assert {node["status"] for node in saved.values()} == {"waiting"}
        assert exists(env, "grid", nodes["grid"]["resource_id"])
        assert exists(env, "export", nodes["export"]["resource_id"])


class TestRename:
    def test_rename_deletes_nothing(self, env):
        workflow_id, nodes = start(env, env.grid_node("grid"))
        job = nodes["grid"]["job_resource_id"]
        url = workflow_url(env, workflow_id)
        sent = read(env, workflow_id)["nodes"]
        sent[0]["name"] = "Third name"

        answers = [
            change(env, workflow_id, nodes["grid"], name="Second name"),
            env.client.patch(url, json={"name": "A new name"}),
            env.client.patch(url, json={"nodes": sent}),
        ]

        assert [answer.status_code for answer in answers] == [200] * 3
        node = env.nodes(workflow_id)["Third name"]
        assert node["job_resource_id"] == job
        assert node["status"] == "pending"
        assert exists(env, "grid", job)


class TestRemovedNode:
    def test_removed_node_loses_the_job_that_did_not_end(self, env):
        workflow_id, nodes = start(env, env.grid_node("grid"), env.grid_node("other"))

        response = env.client.delete(node_url(env, workflow_id, nodes["grid"]))

        assert response.status_code == 204
        assert not exists(env, "grid", nodes["grid"]["job_resource_id"])
        assert env.nodes(workflow_id) == {"other": nodes["other"]}
        assert exists(env, "grid", nodes["other"]["job_resource_id"])

    def test_job_of_a_node_after_the_removed_node_is_deleted(self, env):
        workflow_id, nodes = start_export(env)

        response = env.client.delete(node_url(env, workflow_id, nodes["grid"]))

        assert response.status_code == 204
        saved = env.nodes(workflow_id)
        assert saved.keys() == {"export"}
        assert saved["export"]["status"] == "waiting"
        assert not exists(env, "export", nodes["export"]["job_resource_id"])

    def test_list_without_a_node_deletes_its_job(self, env):
        workflow_id, nodes = start(env, env.grid_node("grid"), env.grid_node("other"))
        sent = [n for n in read(env, workflow_id)["nodes"] if n["name"] == "other"]

        response = env.client.patch(
            workflow_url(env, workflow_id), json={"nodes": sent}
        )

        assert response.status_code == 200, response.text
        assert not exists(env, "grid", nodes["grid"]["job_resource_id"])
        assert env.nodes(workflow_id) == {"other": nodes["other"]}
        assert exists(env, "grid", nodes["other"]["job_resource_id"])

    def test_job_that_ended_is_kept(self, env):
        workflow_id, nodes = start(env, env.grid_node("grid"))
        job = nodes["grid"]["job_resource_id"]
        env.end_job("grid", job)

        response = env.client.delete(node_url(env, workflow_id, nodes["grid"]))

        assert response.status_code == 204
        assert exists(env, "grid", job)

    def test_finished_result_of_a_removed_node_is_kept(self, env, finished):
        workflow_id, nodes = finished

        response = env.client.delete(node_url(env, workflow_id, nodes["grid"]))

        assert response.status_code == 204
        assert env.nodes(workflow_id).keys() == {"export"}
        assert exists(env, "grid", nodes["grid"]["resource_id"])
        assert exists(env, "export", nodes["export"]["resource_id"])


class TestRun:
    """Run makes a node again when it is after a result that is gone."""

    @pytest.mark.parametrize(
        ("status", "kept"), [("pending", False), ("completed", True)]
    )
    def test_job_of_a_node_that_run_makes_again(self, env, status, kept):
        workflow_id, nodes = start_export(env)
        job = nodes["export"]["job_resource_id"]
        env.end_job("export", job, status)
        grid_id = nodes["grid"]["resource_id"]
        env.db.collection(COLLECTIONS["grid"]).document(grid_id).delete()

        assert run(env, workflow_id).status_code == 200

        saved = env.nodes(workflow_id)
        assert saved["export"]["status"] == "pending"
        assert_not_started(saved["export"])
        assert exists(env, "export", job) is kept


@pytest.mark.asyncio(loop_scope="session")
class TestNodeChangedDuringItsCreateCall:
    """The app runs inside the test process here, so the call can be replaced."""

    @pytest.mark.parametrize("removed", [False, True])
    async def test_new_job_is_deleted(self, env, removed):
        workflow_id = env.create(env.grid_node("grid"))
        env.accept(workflow_id)
        saved = node_ref(env, workflow_id, env.nodes(workflow_id)["grid"])

        async def call_while_a_user_changes_the_node(app, method, path, **kwargs):
            response = await call_as_owner(app, method, path, **kwargs)
            if method == "POST":
                assert len(env.results(workflow_id)) == 1
                if removed:
                    saved.delete()
                else:
                    saved.update({"status": "waiting", "call_started": False})
            return response

        with (
            no_workers(),
            patch.object(
                run_module, "call_as_owner", call_while_a_user_changes_the_node
            ),
        ):
            assert await advance(app, workflow_id) is False

        assert env.results(workflow_id) == []
        if not removed:
            node = env.nodes(workflow_id)["grid"]
            assert node["status"] == "waiting"
            assert_not_started(node)


class TestDeletedWorkflow:
    def test_only_the_jobs_that_did_not_end_are_deleted(self, env):
        workflow_id, nodes = start(
            env,
            env.grid_node("grid"),
            export_node(env),
            env.grid_node("works"),
            env.grid_node("ended"),
        )
        env.end_job("grid", nodes["grid"]["job_resource_id"])
        assert env.advance(workflow_id).status_code == 204
        nodes = env.nodes(workflow_id)
        grid_id = nodes["grid"]["resource_id"]
        in_queue = nodes["export"]["job_resource_id"]
        works = nodes["works"]["job_resource_id"]
        ended = nodes["ended"]["job_resource_id"]
        assert None not in (grid_id, in_queue, works, ended)
        env.end_job("grid", works, "running")
        # This job ended, and its signal did not arrive yet.
        env.end_job("grid", ended)

        response = env.client.delete(workflow_url(env, workflow_id))

        assert response.status_code == 204
        assert env.client.get(workflow_url(env, workflow_id)).status_code == 404
        assert exists(env, "grid", grid_id)
        assert exists(env, "grid", ended)
        assert not exists(env, "export", in_queue)
        assert not exists(env, "grid", works)

    def test_finished_results_are_kept(self, env, finished):
        workflow_id, nodes = finished

        response = env.client.delete(workflow_url(env, workflow_id))

        assert response.status_code == 204
        assert exists(env, "grid", nodes["grid"]["resource_id"])
        assert exists(env, "export", nodes["export"]["resource_id"])


@pytest.mark.asyncio(loop_scope="session")
class TestDeleteResult:
    """The app runs inside the test process here."""

    def owner(self, env) -> Owner:
        return Owner(env.owner_id, Access.PERSONAL, False)

    @pytest.mark.parametrize("resource_type", list(ALL_COLLECTIONS))
    async def test_deletes_a_result_of_each_type(self, env, resource_type):
        result = {
            "id": uuid4().hex,
            "owner_id": env.owner_id,
            "domain_id": env.domain_id,
            "status": "running",
        }
        env.seed(ALL_COLLECTIONS[resource_type], result)

        with patch.object(run_module, "logger") as logger:
            await delete_result(
                app, self.owner(env), env.domain_id, resource_type, result["id"]
            )

        assert not exists(env, resource_type, result["id"])
        assert logger.mock_calls == []

    async def test_result_that_is_gone_is_not_an_error(self, env):
        with patch.object(run_module, "logger") as logger:
            await delete_result(
                app, self.owner(env), env.domain_id, "grid", uuid4().hex
            )

        assert logger.mock_calls == []

    async def test_result_of_another_owner_is_not_deleted(self, env):
        result = {"id": uuid4().hex, "owner_id": "other", "domain_id": env.domain_id}
        env.seed(COLLECTIONS["grid"], result)

        await delete_result(app, self.owner(env), env.domain_id, "grid", result["id"])

        assert exists(env, "grid", result["id"])


@pytest.mark.asyncio(loop_scope="session")
class TestFailedDelete:
    """A delete that fails does not fail the request.

    The app runs inside the test process here, so the delete can be replaced.
    """

    FAILURES = [
        pytest.param({"side_effect": RuntimeError("no delete")}, id="error"),
        pytest.param({"return_value": httpx.Response(500, text="no")}, id="rejected"),
    ]

    @pytest.mark.parametrize("failure", FAILURES)
    async def test_change_of_a_node_still_answers_and_sets_the_node_back(
        self, env, failure
    ):
        workflow_id, nodes = start(env, env.grid_node("grid"))
        job = nodes["grid"]["job_resource_id"]
        url = node_url(env, workflow_id, nodes["grid"])

        with patch.object(run_module, "call_as_owner", **failure) as call:
            response = await send(env, "PATCH", url, json={"body": NEW_BODY})

        assert response.status_code == 200, response.text
        assert response.json()["status"] == "waiting"
        assert response.json()["body"] == NEW_BODY
        call.assert_called_once()
        assert call.call_args.args[1] == "DELETE"
        node = env.nodes(workflow_id)["grid"]
        assert node["status"] == "waiting"
        assert_not_started(node)
        # The job goes on, and no node points to its result.
        assert exists(env, "grid", job)

    async def test_removed_node_and_deleted_workflow_still_answer(self, env):
        workflow_id, nodes = start(env, env.grid_node("grid"), env.grid_node("other"))
        error = RuntimeError("no delete")

        with patch.object(run_module, "call_as_owner", side_effect=error) as call:
            removed = await send(
                env, "DELETE", node_url(env, workflow_id, nodes["grid"])
            )
            deleted = await send(env, "DELETE", workflow_url(env, workflow_id))

        assert removed.status_code == deleted.status_code == 204
        assert call.call_count == 2
        assert env.client.get(workflow_url(env, workflow_id)).status_code == 404
        assert exists(env, "grid", nodes["grid"]["job_resource_id"])
        assert exists(env, "grid", nodes["other"]["job_resource_id"])

    async def test_node_takes_its_new_result_when_the_old_one_stays(self, env):
        workflow_id, old_result, job = make_again(env)
        env.end_job("grid", job)
        error = RuntimeError("no delete")

        with patch.object(run_module, "call_as_owner", side_effect=error) as call:
            assert await advance(app, workflow_id) is False

        call.assert_called_once()
        node = env.nodes(workflow_id)["grid"]
        assert node["status"] == "completed"
        assert node["resource_id"] == job
        assert exists(env, "grid", old_result)

    async def test_status_that_cannot_be_read_deletes_nothing(self, env):
        workflow_id, nodes = start(env, env.grid_node("grid"))
        job = nodes["grid"]["job_resource_id"]
        url = node_url(env, workflow_id, nodes["grid"])
        error = RuntimeError("no database")

        with patch.object(run_module, "_read_result", side_effect=error):
            response = await send(env, "PATCH", url, json={"body": NEW_BODY})

        assert response.status_code == 200, response.text
        assert env.nodes(workflow_id)["grid"]["status"] == "waiting"
        assert exists(env, "grid", job)
