"""Tests for api/resources/workflows/calls.py.

The app runs inside the test process, so these tests need no API server.
Firestore is real.
"""

import asyncio
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from unittest.mock import patch

import httpx
import pytest
from api.app import app
from api.auth import Owner, acting_owner
from api.db import documents
from api.quota import iso_week_id
from api.resources.keys.schema import Access
from api.resources.workflows.calls import call_as_owner
from api.tasks import SkipDispatchMiddleware, skip_dispatch
from fastapi import FastAPI
from google.cloud.firestore import FieldFilter

from lib.config import (
    CREATE_BUDGETS_COLLECTION,
    DOMAINS_COLLECTION,
    GRIDS_COLLECTION,
    USERS_COLLECTION,
)
from tests.fixtures import make_domain_data

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def no_real_dispatch():
    """If the skip value does not reach an endpoint, fail and start no worker."""
    error = AssertionError("dispatch was not skipped")
    with patch("api.tasks._get_service_target", side_effect=error):
        yield


@contextmanager
def dispatch_skipped():
    """Set ``skip_dispatch`` the way the middleware does for an outer request."""
    token = skip_dispatch.set(True)
    try:
        yield
    finally:
        skip_dispatch.reset(token)


def owner_grids(firestore_client, owner_id: str) -> list:
    query = firestore_client.collection(GRIDS_COLLECTION).where(
        filter=FieldFilter("owner_id", "==", owner_id)
    )
    return list(query.stream())


async def post_with_no_key(path: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://api") as client:
        return await client.post(path, json={})


@pytest.fixture
def owner_env(isolated_owner, firestore_client):
    """A fresh owner who can have one grid job at a time, with one domain.

    Yields ``(owner, path)``, with the path of a cheap create call. Teardown
    deletes the grids of the owner and the weekly count of their jobs.
    """
    _, owner_id, seed = isolated_owner
    seed(
        USERS_COLLECTION,
        {"id": owner_id, "quota_overrides": {"max_active_grids": 1}},
    )
    domain_id = seed(DOMAINS_COLLECTION, make_domain_data(owner_id=owner_id))["id"]

    yield (
        Owner(owner_id, Access.PERSONAL, False),
        f"/v2/domains/{domain_id}/grids/topography/3dep",
    )

    for grid in owner_grids(firestore_client, owner_id):
        grid.reference.delete()
    budget_ref(firestore_client, owner_id).delete()


def budget_ref(firestore_client, owner_id: str):
    weeks = f"{CREATE_BUDGETS_COLLECTION}/{owner_id}/weeks"
    return firestore_client.collection(weeks).document(iso_week_id(datetime.now(UTC)))


async def test_values_reach_the_endpoint_and_are_reset():
    probe = FastAPI()
    probe.add_middleware(SkipDispatchMiddleware)

    @probe.get("/")
    async def endpoint():
        return {
            "owner": acting_owner.get(),
            "workflow_id": documents.workflow_id.get(),
            "skip": skip_dispatch.get(),
        }

    owner = Owner("owner-1", Access.PERSONAL, False)

    response = await call_as_owner(probe, "GET", "/", owner=owner, workflow_id="w-1")
    assert response.json() == {
        "owner": ["owner-1", "personal", False],
        "workflow_id": "w-1",
        "skip": False,
    }

    with dispatch_skipped():
        response = await call_as_owner(probe, "GET", "/", owner=owner)
    assert response.json()["skip"] is True
    assert response.json()["workflow_id"] is None

    assert acting_owner.get() is None
    assert documents.workflow_id.get() is None


async def test_values_are_reset_after_an_error():
    probe = FastAPI()

    @probe.get("/")
    async def endpoint():
        raise RuntimeError("boom")

    owner = Owner("owner-1", Access.PERSONAL, False)
    with pytest.raises(RuntimeError, match="boom"):
        await call_as_owner(probe, "GET", "/", owner=owner, workflow_id="w-1")

    assert acting_owner.get() is None
    assert documents.workflow_id.get() is None


async def test_makes_a_grid_with_no_key(owner_env, firestore_client):
    owner, path = owner_env
    workflow_id = f"test-{uuid.uuid4().hex}"

    with dispatch_skipped():
        response = await call_as_owner(
            app, "POST", path, json={}, owner=owner, workflow_id=workflow_id
        )

    assert response.status_code == 201, response.text
    grid = response.json()
    assert "workflow_id" not in grid

    saved = firestore_client.collection(GRIDS_COLLECTION).document(grid["id"]).get()
    assert saved.get("owner_id") == owner.id
    assert saved.get("workflow_id") == workflow_id
    assert saved.get("status") == "pending"


async def test_no_workflow_id_saves_no_field(owner_env, firestore_client):
    owner, path = owner_env

    with dispatch_skipped():
        response = await call_as_owner(app, "POST", path, json={}, owner=owner)

    assert response.status_code == 201, response.text
    saved = firestore_client.collection(GRIDS_COLLECTION).document(
        response.json()["id"]
    )
    assert "workflow_id" not in saved.get().to_dict()


async def test_counts_toward_the_quotas_of_the_owner(owner_env, firestore_client):
    owner, path = owner_env

    with dispatch_skipped():
        first = await call_as_owner(app, "POST", path, json={}, owner=owner)
        # The grid of the first call is pending, and the limit is one job.
        second = await call_as_owner(app, "POST", path, json={}, owner=owner)

    assert first.status_code == 201, first.text
    assert second.status_code == 429
    assert second.headers["Retry-After"] == "60"
    detail = second.json()["detail"]
    assert detail["reason"] == "QUOTA_EXCEEDED"
    assert detail["quota"] == "max_active_grids"
    assert detail["current"] == 1
    assert detail["limit"] == 1

    assert len(owner_grids(firestore_client, owner.id)) == 1
    # The weekly count is a background task. The call returns after it ends.
    budget = budget_ref(firestore_client, owner.id).get().to_dict()
    assert budget["grid_dispatches"] == 1


async def test_no_key_from_outside_is_401(owner_env):
    _, path = owner_env

    response = await post_with_no_key(path)

    assert response.status_code == 401


async def test_another_request_does_not_get_the_owner(owner_env):
    owner, path = owner_env

    with dispatch_skipped():
        made, outside = await asyncio.gather(
            call_as_owner(app, "POST", path, json={}, owner=owner),
            post_with_no_key(path),
        )

    assert made.status_code == 201, made.text
    assert outside.status_code == 401
    assert (await post_with_no_key(path)).status_code == 401
