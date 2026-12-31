"""
api/v2/resources/inventories/modifications/router.py

Router for the in-place inventory modifications endpoint.

POST /domains/{domain_id}/inventories/{inventory_id}/modifications
Applies modifications to the existing inventory in place (same ID), asynchronously.
"""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    HTTPException,
    Request,
    Response,
    status,
)
from google.cloud import firestore

from api.db.documents import firestore_client
from api.dependencies import VerifiedDomain
from api.quota import QUOTA_429_RESPONSE, enforce_create_quotas, register_dispatch
from api.resources.inventories.modifications.examples import (
    APPLY_MODIFICATIONS_OPENAPI_EXAMPLES,
)
from api.resources.inventories.modifications.schema import ApplyModificationsRequest
from api.resources.inventories.schema import Inventory
from api.resources.inventories.utils import (
    validate_feature_conditions,
    validate_modification_columns,
)
from api.resources.modifications import Modifier, stringify_modification_coordinates
from api.resources.workflows.run import note_hand_edit
from api.schema import JobStatus
from api.tasks import create_http_task_async
from lib.config import INVENTORIES_COLLECTION, STANDGEN_QUEUE, STANDGEN_SERVICE

router = APIRouter()

COLLECTION = INVENTORIES_COLLECTION


@router.post(
    "",
    response_model=Inventory,
    status_code=status.HTTP_200_OK,
    summary="Apply modifications to an inventory in place",
    responses=QUOTA_429_RESPONSE,
)
async def apply_modifications(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    domain: VerifiedDomain,
    inventory_id: str,
    body: Annotated[
        ApplyModificationsRequest,
        Body(openapi_examples=APPLY_MODIFICATIONS_OPENAPI_EXAMPLES),
    ],
):
    """
    # Apply Modifications to an Inventory (in place)

    Applies modifications to **this** inventory in place — the inventory keeps
    its ID and the submitted rules are appended to its cumulative
    `modifications` list, then the tree data is re-derived asynchronously. To
    keep the original data instead, duplicate the inventory first
    (`POST .../{inventory_id}/duplicate`) and modify the copy.

    Modifications filter trees by conditions and apply actions (remove,
    multiply, divide, add, subtract, replace) to matching rows. Conditions
    within a single rule are ANDed together; multiple rules are evaluated
    independently in order.

    ## Conditions

    A rule with an **empty `conditions` list applies its actions to the whole
    inventory** — every tree. Combined with `{"modifier": "remove"}` this
    clears the inventory of all trees; use it deliberately.

    **Attribute conditions** compare a single tree attribute against a value:
    - `attribute`: one of `dbh` (cm), `height` (m), `crown_base_height` (m),
      `live_fuel_moisture` (%, takes no `unit`), `fia_species_code`, `tree_id`
    - `operator`: `eq`, `ne`, `gt`, `lt`, `ge`, `le`
      (`fia_species_code` and `tree_id` only support `eq`/`ne`)
    - `value`: number, or a list of numbers for `eq`/`ne`
    - `unit`: (optional) pint-compatible unit string (e.g., `"in"`, `"ft"`)

    To select individual trees, test `tree_id` against a list of IDs: with
    `eq` the rule applies to exactly the listed trees; with `ne`, to every
    other tree. `tree_id` values are integers and take no `unit`. `tree_id`
    can only be tested, not changed by an action.

    **Expression conditions** use a boolean expression:
    - `expression`: e.g., `"dbh < 5 and height < 2"`
    - Only `dbh`, `height`, `crown_base_height` and numbers are allowed in
      expressions
    - Expressions always use native units (`dbh` in cm, `height` and
      `crown_base_height` in m)

    **Spatial conditions** test each tree's location (a point) against a
    geometry. Two variants discriminated by the required `source` field:

    - `source: "geometry"` — supply GeoJSON directly via `geometry` (plus
      optional `crs`; defaults to the domain CRS).
    - `source: "feature"` — reference a persisted Feature resource by
      `feature_id` (road, water, building, layerset). The Feature must belong to the
      same domain as this inventory and be in `completed` status;
      cross-domain, missing, or unfinished references are rejected with 422.
      A Feature with no geometry (e.g. OSM water over a domain with none)
      matches no trees with `within` or `intersects` and every tree with
      `outside`.

    Both spatial variants accept:
    - `operator`: `within`, `outside`, or `intersects`
    - `buffer_m`: (optional, meters) expands the geometry outward in the
      domain's projected CRS before testing, e.g. to select a corridor
      around road polygons.

    Spatial conditions have **no `target` field** — trees are points, so
    the test is always point-in-(optionally-buffered)-geometry.

    Spatial and attribute conditions can be combined in a single rule
    (AND semantics). For example: `{conditions: [feature within road
    buffer, dbh > 30], actions: [remove]}` removes only large trees that
    fall inside the buffered road.

    ## Actions

    - `{"modifier": "remove"}` — remove matching trees (must be sole action)
    - `{"attribute": "...", "modifier": "multiply|divide|add|subtract|replace", "value": ...}`
      (`fia_species_code` and `live_fuel_moisture` only support `replace`, and
      `live_fuel_moisture` must be from 10 to 1000 %, where the percent is
      `(wet weight - dry weight) / dry weight * 100`)
    - `unit` on actions converts the value before applying

    ## Missing columns

    Some inventories do not have every attribute. For example, an inventory
    made from a CHM has no `dbh`, and an inventory has `live_fuel_moisture` only
    if you upload or set it. A rule that tests a missing column, or changes
    it with `multiply`, `divide`, `add` or `subtract`, is rejected with 422. A
    `replace` action can set a missing column: the trees it does not select
    stay empty, and the rules after it can use the column. A condition never
    matches a tree with no value, also with `ne`.

    ## Response

    Returns this inventory (same ID) with status `"pending"`. Its `checksum`
    changes immediately, so any resource derived from it can detect that the
    source has changed. The submitted rules appear in the inventory's
    `modifications` list once processing completes — poll the inventory until
    status returns to `"completed"`.

    If processing fails, the inventory's status becomes `"failed"` with error
    details, the stored data is unchanged, and the queued rules are retained —
    submit another POST to retry (the new rules are applied together with the
    retained ones).

    If a node of a workflow made this inventory, the node shows `edited: true`,
    and each node that needs it goes back to `waiting`.

    ## Error Responses

    - **404 Not Found**: The inventory does not exist, is not owned by the
      caller, or is not in this domain.
    - **422 Unprocessable Content**: The inventory is not in `completed` status
      (and is not a retryable failed modification); a rule reads a column the
      inventory does not have; or a referenced `feature_id` is missing,
      cross-domain, or not completed.
    - **429 Too Many Requests**: You have too many active inventory jobs in
      progress (your `max_active_inventories` quota). Wait for jobs to complete
      or delete unneeded inventories, then retry. The response detail names the
      exact `quota` and includes a `Retry-After` header.
    """
    owner_id = request.state.id
    domain_id = domain["id"]

    await enforce_create_quotas(COLLECTION, request)

    await validate_feature_conditions(body.modifications, owner_id, domain_id)

    new_modifications = stringify_modification_coordinates(
        [m.model_dump() for m in body.modifications]
    )
    new_checksum = uuid.uuid4().hex
    ref = firestore_client.collection(COLLECTION).document(inventory_id)

    @firestore.async_transactional
    async def _append_pending(transaction) -> dict:
        """Read-validate-append atomically so concurrent POSTs can't drop a
        rule: the loser's transaction retries, re-reads the now-`pending`
        status, and is rejected instead of overwriting the winner's delta."""
        snapshot = await ref.get(transaction=transaction)
        inventory_data = snapshot.to_dict() if snapshot.exists else None
        if (
            inventory_data is None
            or inventory_data.get("owner_id") != owner_id
            or inventory_data.get("domain_id") != domain_id
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document not found: inventories/{inventory_id}",
            )

        pending = inventory_data.get("pending_modifications") or []
        inventory_status = inventory_data.get("status")
        retryable_failed = inventory_status == JobStatus.failed.value and pending
        if inventory_status != JobStatus.completed.value and not retryable_failed:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"inventories/{inventory_id} status is '{inventory_status}', "
                    f"expected 'completed'."
                ),
            )

        # Reject here, not in the job: a rule that fails there stays queued and
        # fails every later edit too. Rules already queued run before the new ones.
        columns = {column["key"] for column in inventory_data.get("columns", [])}
        queued_columns = {
            action["attribute"]
            for modification in pending
            for action in modification["actions"]
            if action["modifier"] == Modifier.replace
        }
        validate_modification_columns(body.modifications, columns | queued_columns)

        # Queue only the delta; standgen merges pending_modifications into the
        # cumulative `modifications` ledger atomically with status=completed, so
        # the ledger always equals the applied data (#319). The checksum rotates
        # now so derivatives become detectably stale (#304).
        update = {
            "pending_modifications": pending + new_modifications,
            "checksum": new_checksum,
            "status": JobStatus.pending.value,
            "progress": None,
            "error": None,
            "modified_on": datetime.now(),
        }
        transaction.update(ref, update)
        return {**inventory_data, **update}

    inventory_data = await _append_pending(firestore_client.transaction())
    await note_hand_edit(request, inventory_data)

    # The task name embeds the fresh checksum: Cloud Tasks tombstones reused
    # task names, so re-using the bare inventory_id (the create task's name)
    # would silently drop this task.
    await create_http_task_async(
        STANDGEN_QUEUE,
        STANDGEN_SERVICE,
        inventory_id,
        task_name=f"{inventory_id}-{new_checksum}",
    )
    register_dispatch(request, response, background_tasks)

    # pending_modifications is an internal work-queue field, not part of the
    # Inventory schema; Pydantic ignores it (and owner_id) on construction.
    return Inventory(**inventory_data)
