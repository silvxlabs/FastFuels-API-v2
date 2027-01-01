"""Tests for the state of the jobs in ``GET`` of one workflow (``show_jobs``).

No worker and no queue take part. A test saves a workflow through the API. Then
it writes what a run leaves straight to Firestore: a ``pending`` node with the
ID of its job, and the result document of that job.

Requires a running local API server (http://127.0.0.1:8080) and Firestore.
"""

from collections import Counter
from copy import deepcopy
from unittest.mock import patch
from uuid import uuid4

import pytest
from api.resources.workflows import run
from api.resources.workflows.run import show_jobs
from google.cloud.firestore import FieldFilter

from lib.config import GRIDS_COLLECTION, INVENTORIES_COLLECTION, WORKFLOWS_COLLECTION
from tests.resources.workflows.conftest import node

COLLECTIONS = {"grid": GRIDS_COLLECTION, "inventory": INVENTORIES_COLLECTION}
PROGRESS = {"percent": 40, "message": "Fetching LANDFIRE data..."}
JOB_ERROR = {
    "code": "LANDFIRE_COVERAGE_ERROR",
    "message": "No data here.",
    "suggestion": None,
    "retryable": False,
}


class JobEnv:
    """One workflow of a fresh owner, and the jobs that a test gives its nodes."""

    def __init__(self, workflow_env, owner_id, seed, firestore_client):
        self.client, self.domain_id, self._create = workflow_env
        self.owner_id = owner_id
        self.seed = seed
        self.db = firestore_client

    def create(self, *names):
        """Save a workflow with one node for each name."""
        response = self._create(
            {"nodes": [node(self.domain_id, name) for name in names]}
        )
        assert response.status_code == 201, response.text
        workflow_id = response.json()["id"]
        self.url = f"/domains/{self.domain_id}/workflows/{workflow_id}"
        self.ref = self.db.collection(WORKFLOWS_COLLECTION).document(workflow_id)

    def result(self, resource_type, status, **fields) -> str:
        """Write a result document with a status, and return its ID.

        The fixture of the owner deletes it after the test.
        """
        result = {"id": uuid4().hex, "owner_id": self.owner_id, "status": status}
        self.seed(COLLECTIONS[resource_type], {**result, **fields})
        return result["id"]

    def start_job(self, name, result_id, resource_type="grid"):
        """Write on a node what the start code saves when its job starts."""
        query = self.ref.collection("nodes").where(
            filter=FieldFilter("name", "==", name)
        )
        [saved] = query.get()
        saved.reference.update(
            {
                "status": "pending",
                "call_started": True,
                "job_resource_id": result_id,
                "job_resource_type": resource_type,
            }
        )

    def saved(self) -> dict[str, dict]:
        """The saved node documents, by name."""
        return {
            saved.get("name"): saved.to_dict()
            for saved in self.ref.collection("nodes").stream()
        }

    def get(self) -> tuple[dict, dict[str, dict]]:
        """``GET`` of the workflow: the answer, and its nodes by name."""
        response = self.client.get(self.url)
        assert response.status_code == 200, response.text
        workflow = response.json()
        return workflow, {n["name"]: n for n in workflow["nodes"]}


@pytest.fixture
def env(workflow_env, isolated_owner, firestore_client):
    _, owner_id, seed = isolated_owner
    return JobEnv(workflow_env, owner_id, seed, firestore_client)


def job_node(result_id=None, resource_type=None, **fields) -> dict:
    """A node as ``read_nodes`` returns it, for a direct call of ``show_jobs``."""
    return {
        "status": "pending",
        "progress": None,
        "error": None,
        "resource_id": None,
        "resource_type": None,
        "job_resource_id": result_id,
        "job_resource_type": resource_type,
        **fields,
    }


class TestGetWorkflow:
    def test_running_job_shows_its_status_and_progress(self, env):
        env.create("grid")
        env.start_job("grid", env.result("grid", "running", progress=PROGRESS))
        saved = env.saved()

        workflow, nodes = env.get()

        assert nodes["grid"]["status"] == "running"
        assert nodes["grid"]["progress"] == PROGRESS
        assert workflow["node_counts"]["running"] == 1
        assert workflow["node_counts"]["pending"] == 0
        # Nothing is saved.
        assert saved["grid"]["status"] == "pending"
        assert saved["grid"]["progress"] is None
        assert env.saved() == saved

    def test_completed_job_shows_its_result(self, env):
        env.create("grid")
        result_id = env.result("grid", "completed")
        env.start_job("grid", result_id)
        saved = env.saved()

        workflow, nodes = env.get()

        assert nodes["grid"]["status"] == "completed"
        assert nodes["grid"]["resource_id"] == result_id
        assert nodes["grid"]["resource_type"] == "grid"
        assert nodes["grid"]["error"] is None
        assert workflow["node_counts"]["completed"] == 1
        assert saved["grid"]["status"] == "pending"
        assert saved["grid"]["resource_id"] is None
        assert env.saved() == saved

    def test_failed_job_shows_its_error(self, env):
        env.create("grid")
        error = {**JOB_ERROR, "traceback": "Traceback (most recent call last): ..."}
        env.start_job("grid", env.result("grid", "failed", error=error))
        saved = env.saved()

        workflow, nodes = env.get()

        assert nodes["grid"]["status"] == "failed"
        # No response has the traceback.
        assert nodes["grid"]["error"] == JOB_ERROR
        assert nodes["grid"]["resource_id"] is None
        assert workflow["node_counts"]["failed"] == 1
        assert saved["grid"]["status"] == "pending"
        assert saved["grid"]["error"] is None
        assert env.saved() == saved

    def test_job_in_the_queue_and_missing_result_change_nothing(self, env):
        env.create("in queue", "gone")
        env.start_job("in queue", env.result("grid", "pending"))
        env.start_job("gone", uuid4().hex)

        workflow, nodes = env.get()

        for shown in nodes.values():
            assert shown["status"] == "pending"
            assert shown["progress"] is None
            assert shown["resource_id"] is None
        assert workflow["node_counts"]["pending"] == 2

    def test_counts_agree_with_the_nodes(self, env):
        env.create("no job", "in queue", "running", "completed", "failed")
        env.start_job("in queue", env.result("grid", "pending"))
        env.start_job("running", env.result("grid", "running", progress=PROGRESS))
        # The results are in two collections.
        env.start_job(
            "completed", env.result("inventory", "completed"), resource_type="inventory"
        )
        env.start_job("failed", env.result("grid", "failed", error=JOB_ERROR))

        workflow, nodes = env.get()

        assert {name: shown["status"] for name, shown in nodes.items()} == {
            "no job": "waiting",
            "in queue": "pending",
            "running": "running",
            "completed": "completed",
            "failed": "failed",
        }
        assert nodes["completed"]["resource_type"] == "inventory"
        counts = Counter(shown["status"] for shown in nodes.values())
        assert workflow["node_counts"] == {"paused": 0, **counts}

    def test_other_endpoints_show_the_saved_status(self, env):
        env.create("grid")
        env.start_job("grid", env.result("grid", "running", progress=PROGRESS))

        listed = env.client.get(f"/domains/{env.domain_id}/workflows").json()
        updated = env.client.patch(env.url, json={"name": "New name"}).json()

        [summary] = listed["workflows"]
        assert summary["node_counts"]["pending"] == 1
        assert summary["node_counts"]["running"] == 0
        assert updated["nodes"][0]["status"] == "pending"
        assert updated["node_counts"]["pending"] == 1


# These tests call ``show_jobs`` inside the test process, so they can count its
# Firestore requests.
class TestShowJobs:
    @pytest.mark.asyncio(loop_scope="session")
    async def test_no_job_makes_no_read(self):
        nodes = [
            job_node(status="waiting"),
            job_node(),
            job_node(status="completed", resource_id="abc", resource_type="grid"),
        ]
        before = deepcopy(nodes)

        with patch.object(run, "firestore_client") as db:
            await show_jobs(nodes)

        assert db.mock_calls == []
        assert nodes == before

    @pytest.mark.asyncio(loop_scope="session")
    async def test_two_jobs_make_one_read(self, env):
        grid_id = env.result("grid", "running", progress=PROGRESS)
        inventory_id = env.result("inventory", "completed")
        nodes = [
            job_node(grid_id, "grid"),
            job_node(status="waiting"),
            job_node(inventory_id, "inventory"),
        ]

        db = run.firestore_client
        with patch.object(db, "get_all", wraps=db.get_all) as get_all:
            await show_jobs(nodes)

        assert get_all.call_count == 1
        [refs] = get_all.call_args.args
        assert [ref.path for ref in refs] == [
            f"{GRIDS_COLLECTION}/{grid_id}",
            f"{INVENTORIES_COLLECTION}/{inventory_id}",
        ]
        assert nodes[0]["status"] == "running"
        assert nodes[0]["progress"] == PROGRESS
        assert nodes[1]["status"] == "waiting"
        assert nodes[2]["status"] == "completed"
        assert nodes[2]["resource_id"] == inventory_id
        assert nodes[2]["resource_type"] == "inventory"
