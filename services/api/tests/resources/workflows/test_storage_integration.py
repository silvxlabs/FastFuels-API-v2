"""Integration tests for api/resources/workflows/storage.py on real Firestore."""

import asyncio
import uuid

import pytest
import pytest_asyncio
from api.resources.workflows.storage import (
    create_workflow_documents,
    delete_workflow_documents,
    read_nodes,
    update_node_if,
    workflow_ref,
)

from tests.fixtures import make_workflow_data, make_workflow_node_data

pytestmark = pytest.mark.asyncio(loop_scope="session")

OWNER_ID = "test-owner-123"
# Firestore cannot store a list inside a list, and reads dots in a key as a path.
BODY = {
    "geometry": {"coordinates": [[[0.5, 1], [2, 3]]]},
    "method_overrides": {"fuel_load.1hr": None},
    "big": 2**70,
    "text": "é",
}


@pytest_asyncio.fixture(loop_scope="session")
async def saved_workflow():
    """A saved workflow with two nodes."""
    domain_id = f"test-{uuid.uuid4().hex}"
    workflow = make_workflow_data(domain_id=domain_id, owner_id=OWNER_ID)
    nodes = [
        {**make_workflow_node_data(domain_id=domain_id, name=name), "body": BODY}
        for name in ("first", "second")
    ]
    await create_workflow_documents(workflow, nodes)
    yield workflow, nodes
    ref = workflow_ref(workflow["id"])
    for node in nodes:
        await ref.collection("nodes").document(node["id"]).delete()
    await ref.delete()


async def test_bodies_survive_a_round_trip(saved_workflow):
    workflow, nodes = saved_workflow
    ref = workflow_ref(workflow["id"])
    assert (await ref.get()).to_dict()["owner_id"] == OWNER_ID

    read = await read_nodes(ref)
    assert {n["id"] for n in read} == {n["id"] for n in nodes}
    assert all(n["body"] == BODY for n in read)


async def test_read_only_some_fields(saved_workflow):
    workflow, nodes = saved_workflow
    read = await read_nodes(workflow_ref(workflow["id"]), fields=["status"])
    assert read == [{"status": "waiting"}] * len(nodes)


async def test_delete_removes_every_node(saved_workflow):
    workflow, nodes = saved_workflow
    ref = workflow_ref(workflow["id"])
    await delete_workflow_documents(ref)
    assert not (await ref.get()).exists
    assert await read_nodes(ref) == []


async def test_delete_twice_is_harmless(saved_workflow):
    ref = workflow_ref(saved_workflow[0]["id"])
    await delete_workflow_documents(ref)
    await delete_workflow_documents(ref)


def _is_waiting(node: dict) -> bool:
    return node["status"] == "waiting"


async def test_update_node_if_tests_the_saved_node(saved_workflow):
    workflow, nodes = saved_workflow
    ref = workflow_ref(workflow["id"])
    node_id = nodes[0]["id"]

    assert await update_node_if(ref, node_id, _is_waiting, {"status": "pending"})
    assert not await update_node_if(ref, node_id, _is_waiting, {"status": "paused"})

    statuses = {n["id"]: n["status"] for n in await read_nodes(ref)}
    assert statuses == {node_id: "pending", nodes[1]["id"]: "waiting"}


async def test_update_node_if_does_nothing_for_a_node_that_is_gone(saved_workflow):
    workflow, nodes = saved_workflow
    ref = workflow_ref(workflow["id"])

    changed = await update_node_if(ref, "gone", lambda node: True, {"status": "paused"})

    assert not changed
    assert len(await read_nodes(ref)) == len(nodes)


async def test_update_node_if_lets_one_of_many_callers_win(saved_workflow):
    workflow, nodes = saved_workflow
    ref = workflow_ref(workflow["id"])

    changed = await asyncio.gather(
        *(
            update_node_if(ref, nodes[0]["id"], _is_waiting, {"status": "pending"})
            for _ in range(5)
        )
    )

    assert sorted(changed) == [False] * 4 + [True]
