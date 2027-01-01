"""Tests for api/resources/workflows/run.py and the signal path.

No worker and no queue take part. The clients send the skip header, so a create
call saves its result as ``pending`` and starts no worker. There is no Run
endpoint in these tests: a test writes the state that Run leaves (``pending``
nodes, and ``owner_access`` on the workflow) straight to Firestore. To let a
job end, a test writes the final status on the result and calls the signal path
again.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from unittest.mock import patch

import httpx
import pytest
from api.app import app
from api.quota import iso_week_id
from api.resources.features.road.examples import EXAMPLE_ROAD_GEOJSON
from api.resources.workflows import run as run_module
from api.resources.workflows.calls import call_as_owner
from api.resources.workflows.run import advance
from api.tasks import SKIP_DISPATCH_HEADER, skip_dispatch
from google.cloud.firestore import FieldFilter

from lib.config import (
    CREATE_BUDGETS_COLLECTION,
    DOMAINS_COLLECTION,
    EXPORTS_COLLECTION,
    FEATURES_COLLECTION,
    GRIDS_COLLECTION,
    INVENTORIES_COLLECTION,
    USERS_COLLECTION,
    WORKFLOWS_COLLECTION,
)
from lib.testing import SHARED_TEST_DOMAINS_DIR
from tests.conftest import TEST_URL
from tests.fixtures import load_domain_from_file

COLLECTIONS = {
    "grid": GRIDS_COLLECTION,
    "inventory": INVENTORIES_COLLECTION,
    "feature": FEATURES_COLLECTION,
    "export": EXPORTS_COLLECTION,
}
INTERNAL_FIELDS = ("call_started", "job_resource_id", "job_resource_type")
JOB_ERROR = {
    "code": "LANDFIRE_COVERAGE_ERROR",
    "message": "No data here.",
    "suggestion": None,
    "retryable": False,
    "traceback": "Traceback (most recent call last): ...",
}
# Sets the elevation to 0 where a feature is. An edge fills the ID of the feature.
FEATURE_EDGE_FIELD = "modifications.0.conditions.0.feature_id"
CLEAR_AT_FEATURE = {
    "modifications": [
        {
            "conditions": [
                {"source": "feature", "operator": "intersects", "target": "cell"}
            ],
            "actions": [{"band": "elevation", "modifier": "replace", "value": 0}],
        }
    ]
}


class RunEnv:
    """A fresh owner with one domain, and what a test does to a workflow."""

    def __init__(self, client, owner_id, seed, firestore_client):
        self.client = client
        self.owner_id = owner_id
        self.seed = seed
        self.db = firestore_client
        domain = load_domain_from_file(
            SHARED_TEST_DOMAINS_DIR / "blackfoot.json", owner_id=owner_id
        )
        self.domain_id = seed(DOMAINS_COLLECTION, domain)["id"]
        self.workflows = []

    def set_quotas(self, **quotas):
        """Give the owner other limits. Call it before the first request."""
        self.seed(USERS_COLLECTION, {"id": self.owner_id, "quota_overrides": quotas})

    def node(self, name, call, body=None, edges=(), **fields) -> dict:
        """A node for a create request. ``edges`` are (source, field) pairs."""
        return {
            "temp_id": name,
            "name": name,
            "group": "topography",
            "path": f"/v2/domains/{self.domain_id}/{call}",
            "body": body or {},
            "edges": [{"source_node_id": s, "field": f} for s, f in edges],
            **fields,
        }

    def grid_node(self, name, **fields) -> dict:
        """A node whose call needs nothing and makes a pending grid."""
        return self.node(name, "grids/topography/landfire", **fields)

    def create(self, *nodes) -> str:
        """Save a workflow, and return its ID."""
        response = self.client.post(
            f"/domains/{self.domain_id}/workflows", json={"nodes": list(nodes)}
        )
        assert response.status_code == 201, response.text
        self.workflows.append(response.json()["id"])
        return response.json()["id"]

    def accept(self, workflow_id, *names):
        """Write what Run leaves: the owner, and ``pending`` on the named nodes.

        With no names, every node becomes ``pending``.
        """
        ref = self.db.collection(WORKFLOWS_COLLECTION).document(workflow_id)
        ref.update({"owner_access": "personal"})
        for node in ref.collection("nodes").stream():
            if not names or node.get("name") in names:
                node.reference.update({"status": "pending"})

    def advance(self, workflow_id) -> httpx.Response:
        return self.client.post(f"/workflows/{workflow_id}/advance")

    def nodes(self, workflow_id) -> dict[str, dict]:
        """The saved node documents, by name."""
        ref = self.db.collection(WORKFLOWS_COLLECTION).document(workflow_id)
        return {
            node.get("name"): node.to_dict()
            for node in ref.collection("nodes").stream()
        }

    def results(self, workflow_id, resource_type="grid") -> list[dict]:
        """The saved results of one type that the workflow made."""
        query = self.db.collection(COLLECTIONS[resource_type]).where(
            filter=FieldFilter("workflow_id", "==", workflow_id)
        )
        return [result.to_dict() for result in query.stream()]

    def end_job(self, resource_type, resource_id, status="completed", error=None):
        """Write a status on a result, as a worker does."""
        self.db.collection(COLLECTIONS[resource_type]).document(resource_id).update(
            {"status": status, "error": error}
        )

    def upload_road(self) -> str:
        """A completed road feature with real data, and return its ID."""
        response = self.client.post(
            f"/domains/{self.domain_id}/features/road/geojson",
            json=EXAMPLE_ROAD_GEOJSON,
        )
        assert response.status_code == 201, response.text
        return response.json()["id"]

    def clean_up(self):
        for workflow_id in self.workflows:
            self.client.delete(f"/domains/{self.domain_id}/workflows/{workflow_id}")
        for collection in COLLECTIONS.values():
            query = self.db.collection(collection).where(
                filter=FieldFilter("owner_id", "==", self.owner_id)
            )
            for result in query.stream():
                result.reference.delete()
        weeks = f"{CREATE_BUDGETS_COLLECTION}/{self.owner_id}/weeks"
        self.db.collection(weeks).document(iso_week_id(datetime.now(UTC))).delete()


@pytest.fixture
def env(isolated_owner, firestore_client):
    client, owner_id, seed = isolated_owner
    env = RunEnv(client, owner_id, seed, firestore_client)
    yield env
    env.clean_up()


@contextmanager
def no_workers():
    """What the skip header does, for code that runs inside the test process."""
    token = skip_dispatch.set(True)
    try:
        yield
    finally:
        skip_dispatch.reset(token)


def assert_not_started(node: dict):
    assert not node.get("call_started")
    assert node.get("job_resource_id") is None
    assert node.get("job_resource_type") is None


class TestStart:
    def test_node_starts_when_the_nodes_that_it_needs_are_completed(self, env):
        workflow_id = env.create(
            env.grid_node("grid"),
            env.node(
                "export", "grids/{grid_id}/exports/zarr", edges=[("grid", "grid_id")]
            ),
        )
        env.accept(workflow_id)

        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        [grid] = env.results(workflow_id)
        assert grid["owner_id"] == env.owner_id
        assert grid["status"] == "pending"
        assert nodes["grid"]["status"] == "pending"
        assert nodes["grid"]["call_started"] is True
        assert nodes["grid"]["job_resource_id"] == grid["id"]
        assert nodes["grid"]["job_resource_type"] == "grid"
        assert nodes["grid"]["resource_id"] is None
        assert nodes["export"]["status"] == "pending"
        assert_not_started(nodes["export"])
        assert env.results(workflow_id, "export") == []

        env.end_job("grid", grid["id"])
        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        assert nodes["grid"]["status"] == "completed"
        assert nodes["grid"]["resource_id"] == grid["id"]
        assert nodes["grid"]["resource_type"] == "grid"
        assert_not_started(nodes["grid"])
        [export] = env.results(workflow_id, "export")
        # The edge filled the name in braces in the path.
        assert export["source"]["grid_id"] == grid["id"]
        assert nodes["export"]["status"] == "pending"
        assert nodes["export"]["job_resource_id"] == export["id"]
        assert nodes["export"]["job_resource_type"] == "export"

    def test_same_signal_twice_starts_nothing_new(self, env):
        workflow_id = env.create(env.grid_node("grid"))
        env.accept(workflow_id)

        assert env.advance(workflow_id).status_code == 204
        assert env.advance(workflow_id).status_code == 204

        assert len(env.results(workflow_id)) == 1

    def test_two_signals_at_the_same_time_start_a_node_once(self, env):
        workflow_id = env.create(env.grid_node("grid"))
        env.accept(workflow_id)

        with ThreadPoolExecutor(max_workers=4) as pool:
            answers = list(pool.map(env.advance, [workflow_id] * 4))

        assert [answer.status_code for answer in answers] == [204] * 4
        [grid] = env.results(workflow_id)
        assert env.nodes(workflow_id)["grid"]["job_resource_id"] == grid["id"]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_signal_that_loses_a_write_still_starts_the_next_node(self, env):
        """Two jobs end close together, and the node after them needs both.

        Each signal reads the nodes one time. The signal of the job that ends
        last has an old copy of the other node, and the first signal saves that
        node before it. The last signal must still see that both are completed.
        """
        workflow_id = env.create(
            env.node("one", "features/road/osm"),
            env.node("two", "features/road/osm"),
            env.grid_node(
                "after both",
                body={"modifications": CLEAR_AT_FEATURE["modifications"] * 2},
                edges=[
                    ("one", "modifications.0.conditions.0.feature_id"),
                    ("two", "modifications.1.conditions.0.feature_id"),
                ],
            ),
        )
        env.accept(workflow_id)
        assert env.advance(workflow_id).status_code == 204
        nodes = env.nodes(workflow_id)
        # advance looks at the nodes in the order of their IDs.
        late, early = sorted((nodes["one"], nodes["two"]), key=lambda node: node["id"])
        env.end_job("feature", early["job_resource_id"])

        signals = {}
        at_write = {"first": asyncio.Event(), "last": asyncio.Event()}
        go_on = {"first": asyncio.Event(), "last": asyncio.Event()}
        take_result = run_module._take_result

        async def wait_before_the_write(*args):
            # Hold each signal just before it saves the node of the early job.
            if args[4]["id"] == early["id"]:
                [name] = [
                    name
                    for name, task in signals.items()
                    if task is asyncio.current_task()
                ]
                at_write[name].set()
                await go_on[name].wait()
            return await take_result(*args)

        with (
            no_workers(),
            patch.object(run_module, "_take_result", wait_before_the_write),
        ):
            # The first signal sees the late job still at work.
            signals["first"] = asyncio.create_task(advance(app, workflow_id))
            await at_write["first"].wait()
            # The late job ends. Its signal reads the nodes before the first
            # signal saves anything.
            env.end_job("feature", late["job_resource_id"])
            signals["last"] = asyncio.create_task(advance(app, workflow_id))
            await at_write["last"].wait()
            go_on["first"].set()
            await signals["first"]
            go_on["last"].set()
            await signals["last"]

        nodes = env.nodes(workflow_id)
        assert nodes["one"]["status"] == nodes["two"]["status"] == "completed"
        [grid] = env.results(workflow_id)
        assert nodes["after both"]["job_resource_id"] == grid["id"]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_job_that_ends_during_its_create_call_is_not_missed(self, env):
        """A job ends before the API saves the ID of the job on the node.

        The signal of the job then finds no job on the node, and no other
        signal comes.
        """
        workflow_id = env.create(
            env.grid_node("grid"),
            env.node(
                "export", "grids/{grid_id}/exports/zarr", edges=[("grid", "grid_id")]
            ),
        )
        env.accept(workflow_id)

        async def call_while_the_job_ends(app, method, path, **kwargs):
            response = await call_as_owner(app, method, path, **kwargs)
            if path.endswith("grids/topography/landfire"):
                env.end_job("grid", response.json()["id"])
                assert await advance(app, workflow_id) is False
                assert not env.nodes(workflow_id)["grid"].get("job_resource_id")
            return response

        with (
            no_workers(),
            patch.object(run_module, "call_as_owner", call_while_the_job_ends),
        ):
            assert await advance(app, workflow_id) is False

        nodes = env.nodes(workflow_id)
        [grid] = env.results(workflow_id)
        assert nodes["grid"]["status"] == "completed"
        assert nodes["grid"]["resource_id"] == grid["id"]
        assert_not_started(nodes["grid"])
        [export] = env.results(workflow_id, "export")
        assert nodes["export"]["job_resource_id"] == export["id"]

    def test_failed_job_fails_its_node_and_holds_the_next_node(self, env):
        workflow_id = env.create(
            env.grid_node("grid"),
            env.node(
                "export", "grids/{grid_id}/exports/zarr", edges=[("grid", "grid_id")]
            ),
        )
        env.accept(workflow_id)
        env.advance(workflow_id)
        [grid] = env.results(workflow_id)

        env.end_job("grid", grid["id"], "failed", JOB_ERROR)
        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        assert nodes["grid"]["status"] == "failed"
        assert nodes["grid"]["error"] == JOB_ERROR
        assert nodes["grid"]["resource_id"] is None
        assert_not_started(nodes["grid"])
        assert nodes["export"]["status"] == "pending"
        assert_not_started(nodes["export"])

        # The response has the error, without the traceback.
        response = env.client.get(f"/domains/{env.domain_id}/workflows/{workflow_id}")
        [error] = [n["error"] for n in response.json()["nodes"] if n["error"]]
        assert error == {k: v for k, v in JOB_ERROR.items() if k != "traceback"}

    def test_auto_off_pauses_a_ready_node(self, env):
        workflow_id = env.create(env.grid_node("grid", auto=False))
        env.accept(workflow_id)

        assert env.advance(workflow_id).status_code == 204

        node = env.nodes(workflow_id)["grid"]
        assert node["status"] == "paused"
        assert_not_started(node)
        assert env.results(workflow_id) == []

    def test_waiting_node_does_not_start(self, env):
        workflow_id = env.create(env.grid_node("accepted"), env.grid_node("not yet"))
        env.accept(workflow_id, "accepted")

        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        assert nodes["not yet"]["status"] == "waiting"
        assert_not_started(nodes["not yet"])
        [grid] = env.results(workflow_id)
        assert nodes["accepted"]["job_resource_id"] == grid["id"]

    def test_workflow_that_did_not_run_starts_nothing(self, env, firestore_client):
        workflow_id = env.create(env.grid_node("grid"))
        # A pending node, but no owner_access: Run did not accept the workflow.
        ref = firestore_client.collection(WORKFLOWS_COLLECTION).document(workflow_id)
        for node in ref.collection("nodes").stream():
            node.reference.update({"status": "pending"})

        assert env.advance(workflow_id).status_code == 204

        assert_not_started(env.nodes(workflow_id)["grid"])
        assert env.results(workflow_id) == []


class TestRejectedCall:
    def test_rejected_call_fails_the_node_with_the_reason(self, env):
        workflow_id = env.create(
            env.grid_node("bad", body={"version": "1999"}),
            env.grid_node("good"),
        )
        env.accept(workflow_id)

        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        assert nodes["bad"]["status"] == "failed"
        assert nodes["bad"]["error"]["code"] == "CALL_REJECTED"
        assert nodes["bad"]["error"]["message"] == (
            "body.version: Input should be '2020'"
        )
        assert_not_started(nodes["bad"])
        # The other node still starts.
        [grid] = env.results(workflow_id)
        assert nodes["good"]["job_resource_id"] == grid["id"]

    def test_answer_404_fails_the_node(self, env):
        # The ID in the path is of no grid.
        workflow_id = env.create(env.node("export", "grids/no-such-grid/exports/zarr"))
        env.accept(workflow_id)

        assert env.advance(workflow_id).status_code == 204

        node = env.nodes(workflow_id)["export"]
        assert node["status"] == "failed"
        assert node["error"]["message"] == "Document not found: grids/no-such-grid"

    def test_other_quota_fails_the_node(self, env):
        env.set_quotas(max_grids=0)
        workflow_id = env.create(env.grid_node("grid"))
        env.accept(workflow_id)

        assert env.advance(workflow_id).status_code == 204

        node = env.nodes(workflow_id)["grid"]
        assert node["status"] == "failed"
        assert node["error"]["code"] == "CALL_REJECTED"
        assert "grids (limit 0)" in node["error"]["message"]
        assert_not_started(node)

    @pytest.mark.asyncio(loop_scope="session")
    async def test_error_in_a_call_fails_the_node_and_the_others_go_on(self, env):
        workflow_id = env.create(env.grid_node("first"), env.grid_node("second"))
        env.accept(workflow_id)

        # The app runs inside the test process here, so the call can be replaced.
        with patch(
            "api.resources.workflows.run.call_as_owner",
            side_effect=RuntimeError("boom"),
        ) as call:
            over_job_limit = await advance(app, workflow_id)

        assert over_job_limit is False
        assert call.call_count == 2
        for node in env.nodes(workflow_id).values():
            assert node["status"] == "failed"
            assert node["error"]["code"] == "CALL_ERROR"
            assert "boom" not in node["error"]["message"]
            assert_not_started(node)


class TestTooManyJobs:
    def test_answers_409_and_the_node_stays_pending(self, env):
        env.set_quotas(max_active_grids=1)
        workflow_id = env.create(env.grid_node("one"), env.grid_node("two"))
        env.accept(workflow_id)

        assert env.advance(workflow_id).status_code == 409

        [grid] = env.results(workflow_id)
        nodes = env.nodes(workflow_id)
        [started] = [n for n in nodes.values() if n.get("job_resource_id")]
        [held] = [n for n in nodes.values() if not n.get("job_resource_id")]
        assert started["job_resource_id"] == grid["id"]
        assert held["status"] == "pending"
        assert held["error"] is None
        assert_not_started(held)

        # The queue sends the signal again. Now a job slot is free.
        env.end_job("grid", grid["id"])
        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        assert len(env.results(workflow_id)) == 2
        assert sorted(n["status"] for n in nodes.values()) == ["completed", "pending"]
        assert nodes[held["name"]]["job_resource_id"] is not None


class TestResultFinishedAtTheAnswer:
    def test_concatenate_node_completes_and_the_next_node_starts(self, env):
        roads = [env.upload_road(), env.upload_road()]
        workflow_id = env.create(
            env.node(
                "roads", "features/road/concatenate", {"source_feature_ids": roads}
            ),
            env.grid_node(
                "grid", body=CLEAR_AT_FEATURE, edges=[("roads", FEATURE_EDGE_FIELD)]
            ),
        )
        env.accept(workflow_id)

        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        [feature] = env.results(workflow_id, "feature")
        assert feature["status"] == "completed"
        assert nodes["roads"]["status"] == "completed"
        assert nodes["roads"]["resource_id"] == feature["id"]
        assert nodes["roads"]["resource_type"] == "feature"
        assert_not_started(nodes["roads"])

        [grid] = env.results(workflow_id)
        assert nodes["grid"]["job_resource_id"] == grid["id"]
        # The edge filled the ID of the new feature in the body.
        saved = env.client.get(f"/domains/{env.domain_id}/grids/{grid['id']}").json()
        condition = saved["modifications"][0]["conditions"][0]
        assert condition["feature_id"] == feature["id"]


class TestNeededResults:
    """A hand edit puts a result back in work after its node completed."""

    @pytest.fixture
    def after_roads(self, env):
        """A workflow whose node ``roads`` completed, and whose node ``grid`` waits.

        Yields ``(workflow_id, feature_id)``.
        """
        workflow_id = env.create(
            env.node("roads", "features/road/osm"),
            env.grid_node(
                "grid", body=CLEAR_AT_FEATURE, edges=[("roads", FEATURE_EDGE_FIELD)]
            ),
        )
        env.accept(workflow_id, "roads")
        env.advance(workflow_id)
        [feature] = env.results(workflow_id, "feature")
        env.end_job("feature", feature["id"])
        env.advance(workflow_id)
        assert env.nodes(workflow_id)["roads"]["status"] == "completed"
        return workflow_id, feature["id"]

    @pytest.mark.parametrize("status", ["pending", "running"])
    def test_edit_in_progress_holds_the_node(self, env, after_roads, status):
        workflow_id, feature_id = after_roads
        env.end_job("feature", feature_id, status)
        env.accept(workflow_id, "grid")

        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        assert nodes["roads"]["status"] == "completed"
        assert nodes["grid"]["status"] == "pending"
        assert_not_started(nodes["grid"])

        # The edit ends, and its worker sends the signal.
        env.end_job("feature", feature_id)
        assert env.advance(workflow_id).status_code == 204

        [grid] = env.results(workflow_id)
        assert env.nodes(workflow_id)["grid"]["job_resource_id"] == grid["id"]

    def test_failed_edit_fails_the_node_of_the_result(self, env, after_roads):
        workflow_id, feature_id = after_roads
        env.end_job("feature", feature_id, "failed", JOB_ERROR)
        env.accept(workflow_id, "grid")

        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        assert nodes["roads"]["status"] == "failed"
        assert nodes["roads"]["error"] == JOB_ERROR
        assert nodes["roads"]["resource_id"] == feature_id
        assert nodes["grid"]["status"] == "pending"
        assert_not_started(nodes["grid"])
        assert env.results(workflow_id) == []

    def test_result_that_is_gone_holds_the_node(
        self, env, after_roads, firestore_client
    ):
        workflow_id, feature_id = after_roads
        firestore_client.collection(FEATURES_COLLECTION).document(feature_id).delete()
        env.accept(workflow_id, "grid")

        assert env.advance(workflow_id).status_code == 204

        nodes = env.nodes(workflow_id)
        assert nodes["roads"]["status"] == "completed"
        assert nodes["grid"]["status"] == "pending"
        assert_not_started(nodes["grid"])


class TestSignalPath:
    @pytest.fixture
    def no_key(self):
        with httpx.Client(base_url=TEST_URL, timeout=30.0) as client:
            yield client

    def test_unknown_workflow_answers_204(self, no_key):
        response = no_key.post("/workflows/no-such-workflow/advance")

        assert response.status_code == 204
        assert response.content == b""

    def test_skip_header_needs_a_key(self, no_key, env):
        """The skip header starts no worker, so a job made with it never ends."""
        workflow_id = env.create(env.grid_node("grid"))
        env.accept(workflow_id)

        response = no_key.post(
            f"/workflows/{workflow_id}/advance", headers={SKIP_DISPATCH_HEADER: "1"}
        )

        assert response.status_code == 401
        assert env.results(workflow_id) == []
        assert_not_started(env.nodes(workflow_id)["grid"])

    def test_other_paths_still_need_a_key(self, no_key, env):
        workflow_id = env.create(env.grid_node("grid"))
        workflow_url = f"/domains/{env.domain_id}/workflows/{workflow_id}"

        assert no_key.get("/domains").status_code == 401
        assert no_key.get("/domains/-/workflows").status_code == 401
        assert no_key.get(workflow_url).status_code == 401
        assert no_key.delete(workflow_url).status_code == 401
        assert no_key.post(workflow_url + "/nodes", json={}).status_code == 401

    def test_signal_path_is_not_in_the_api_docs(self, no_key):
        paths = no_key.get("/openapi.json").json()["paths"]

        assert not [path for path in paths if "advance" in path]

    def test_no_response_has_the_internal_fields(self, env):
        workflow_id = env.create(env.grid_node("grid"))
        env.accept(workflow_id)
        env.advance(workflow_id)
        saved = env.nodes(workflow_id)["grid"]
        assert saved["call_started"] is True
        assert saved["job_resource_id"] is not None
        workflow_url = f"/domains/{env.domain_id}/workflows/{workflow_id}"

        answers = [
            env.client.get(workflow_url),
            env.client.get(f"/domains/{env.domain_id}/workflows"),
            env.client.get("/domains/-/workflows"),
            env.client.patch(workflow_url, json={"name": "New name"}),
            env.client.patch(
                f"{workflow_url}/nodes/{saved['id']}", json={"name": "New name"}
            ),
        ]

        for answer in answers:
            assert answer.status_code == 200, answer.text
            for field in (*INTERNAL_FIELDS, "owner_access", "owner_id"):
                assert field not in answer.text
        workflow = answers[0].json()
        assert workflow["nodes"][0]["status"] == "pending"
        assert workflow["nodes"][0]["resource_id"] is None
