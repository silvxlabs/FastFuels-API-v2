"""
Calls that the API makes to itself, as the owner of a workflow.
"""

from typing import Any

import httpx
from starlette.types import ASGIApp

from api.auth import Owner, acting_owner
from api.db import documents
from api.tasks import SKIP_DISPATCH_HEADER, skip_dispatch


async def call_as_owner(
    app: ASGIApp,
    method: str,
    path: str,
    *,
    json: Any = None,
    owner: Owner,
    workflow_id: str | None = None,
) -> httpx.Response:
    """Call one path of ``app`` inside this process, as ``owner``.

    The call needs no key. The endpoint does the same checks as for a call from
    outside, quotas included. With ``workflow_id``, each document that the
    endpoint saves gets that ID.

    The call returns after the background tasks of the endpoint end. An error
    that the endpoint does not handle is raised here, not returned as a 500.

    Pass ``request.app`` as ``app``. This module cannot import it.
    """
    # The middleware of the inner request sets skip_dispatch again from the
    # headers, so the value of the caller must travel as a header.
    headers = {SKIP_DISPATCH_HEADER: "1"} if skip_dispatch.get() else {}

    owner_token = acting_owner.set(owner)
    workflow_token = documents.workflow_id.set(workflow_id)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://api"
        ) as client:
            return await client.request(method, path, json=json, headers=headers)
    finally:
        documents.workflow_id.reset(workflow_token)
        acting_owner.reset(owner_token)
