"""
api/quota.py

Per-owner usage quotas (epic #340).

Each resource-creating endpoint calls ``enforce_create_quotas()`` before
writing; if the owner is over an active-jobs limit, a structured 429 is raised.
The limits come from ``resolve_quotas()``, which layers an owner's tier and overrides on top of the defaults.

The structured 503 for a failed outside data source (#831) lives here too, next
to the 429 it is modeled on.
"""

import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from enum import StrEnum
from typing import NoReturn

from fastapi import BackgroundTasks, HTTPException, Request, Response, status
from google.cloud import firestore
from google.cloud.firestore import AsyncDocumentReference, FieldFilter, Increment
from pydantic import BaseModel, Field, ValidationError
from ring import lru

from api.db.documents import firestore_client
from api.resources.keys.schema import Access
from api.schema import JobStatus
from lib.config import (
    APPLICATIONS_COLLECTION,
    CREATE_BUDGETS_COLLECTION,
    DOMAINS_COLLECTION,
    EXPORTS_COLLECTION,
    FEATURES_COLLECTION,
    GRIDS_COLLECTION,
    INVENTORIES_COLLECTION,
    KEYS_COLLECTION,
    POINT_CLOUDS_COLLECTION,
    SUPPORT_EMAIL,
    USERS_COLLECTION,
    WORKFLOWS_COLLECTION,
)

logger = logging.getLogger(__name__)

GiB = 2**30  # bytes; storage quotas are expressed in GiB


class Quotas(BaseModel):
    """Usage limits for an owner. Field defaults are the standard tier."""

    # Concurrent jobs (status in {pending, running}), per resource type.
    max_active_grids: int = 25
    max_active_exports: int = 10
    max_active_inventories: int = 10
    max_active_features: int = 10
    max_active_pointclouds: int = 5

    # Total resource counts (enforced in phase 3).
    max_domains: int = 50
    max_grids: int = 1_000
    max_exports: int = 500
    max_inventories: int = 500
    max_features: int = 500
    max_pointclouds: int = 50
    max_api_keys: int = 50
    max_applications: int = 5
    max_workflows: int = 200

    # Storage: GCS artifact bytes per resource type (enforced in phase 3).
    max_grid_storage_bytes: int = 50 * GiB
    max_export_storage_bytes: int = 25 * GiB
    max_inventory_storage_bytes: int = 10 * GiB
    max_feature_storage_bytes: int = 1 * GiB
    max_pointcloud_storage_bytes: int = 50 * GiB

    # Weekly worker-job dispatch budgets (#431); reset at ISO-week boundaries.
    # Unlike the other quotas, "dispatch" isn't guessable from the field name,
    # so these carry OpenAPI descriptions: a dispatch is any worker job
    # commissioned on the owner's behalf (creates, modifications, treatments,
    # duplicates, uploads), and deleting resources refunds nothing.
    max_weekly_grid_dispatches: int = Field(
        500,
        description=(
            "Grid worker jobs allowed per ISO week (Monday 00:00 UTC reset): "
            "creates, modifications, duplicates, and uploads all count. "
            "Deleting grids does not refund spent budget."
        ),
    )
    max_weekly_export_dispatches: int = Field(
        250,
        description=(
            "Export worker jobs allowed per ISO week (Monday 00:00 UTC "
            "reset). Deleting exports does not refund spent budget."
        ),
    )
    max_weekly_inventory_dispatches: int = Field(
        250,
        description=(
            "Inventory worker jobs allowed per ISO week (Monday 00:00 UTC "
            "reset): creates, modifications, treatments, duplicates, and "
            "uploads all count. Deleting inventories does not refund spent "
            "budget."
        ),
    )
    max_weekly_feature_dispatches: int = Field(
        250,
        description=(
            "Feature worker jobs allowed per ISO week (Monday 00:00 UTC "
            "reset). Synchronous layerset creates are exempt. Deleting "
            "features does not refund spent budget."
        ),
    )
    max_weekly_pointcloud_dispatches: int = Field(
        50,
        description=(
            "Point cloud worker jobs allowed per ISO week (Monday 00:00 UTC "
            "reset): each upload counts. Deleting point clouds does not "
            "refund spent budget."
        ),
    )

    # Lifecycle (enforced by the sweeper in phase 5); None = never expires.
    resource_ttl_days: int | None = 180
    failed_resource_ttl_days: int | None = 14


# Named limit presets applied per owner in phase 2. "standard" is the schema
# defaults; "suspended" is the abuse-response kill switch (zero every create
# limit while reads and deletes keep working). Phase 1 resolves every owner to
# the default tier.
TIER_PRESETS: dict[str, dict] = {
    "standard": {},
    "application": {
        "max_active_grids": 100,
        "max_active_exports": 50,
        "max_grids": 10_000,
        "max_exports": 5_000,
        "max_grid_storage_bytes": 500 * GiB,
        "max_export_storage_bytes": 250 * GiB,
        "max_pointcloud_storage_bytes": 500 * GiB,
        "max_weekly_grid_dispatches": 5_000,
        "max_weekly_export_dispatches": 2_500,
        "max_weekly_inventory_dispatches": 2_500,
        "max_weekly_feature_dispatches": 1_000,
        "max_weekly_pointcloud_dispatches": 250,
        "resource_ttl_days": None,
    },
    "partner": {},  # negotiated per partner; defaults until one is onboarded
    "guest": {
        "max_active_grids": 2,
        "max_active_exports": 1,
        "max_active_inventories": 1,
        "max_active_features": 1,
        "max_active_pointclouds": 0,
        "max_domains": 2,
        "max_grids": 8,
        "max_exports": 2,
        "max_inventories": 3,
        "max_features": 3,
        "max_pointclouds": 0,
        "max_api_keys": 0,
        "max_applications": 0,
        "max_workflows": 0,
        "max_grid_storage_bytes": 1 * GiB,
        "max_export_storage_bytes": 1 * GiB,
        "max_inventory_storage_bytes": GiB // 2,
        "max_feature_storage_bytes": GiB // 10,
        "max_pointcloud_storage_bytes": 0,
        "max_weekly_grid_dispatches": 10,
        "max_weekly_export_dispatches": 3,
        "max_weekly_inventory_dispatches": 4,
        "max_weekly_feature_dispatches": 4,
        "max_weekly_pointcloud_dispatches": 0,
        "resource_ttl_days": 1,
    },
    "suspended": {
        field: 0 for field in Quotas.model_fields if field.startswith("max_")
    },
}

_DEFAULT_TIER = "standard"

# All guests resolve from this one users-v2 doc and share a single cache entry
# (the guest id is fixed before the cache boundary), so setting its tier to
# "suspended" stops every guest's creates together once the shared entry
# refreshes — no per-uid entries drift out of sync.
GUEST_OWNER_ID = "guest"

# Anonymous uids are free to mint, so per-uid budgets alone don't bound guest
# spend: one shared weekly dispatch cap across every guest and resource type
# (#567), counted on create-budgets-v2/guest/weeks/{iso_week}.
GUEST_WEEKLY_DISPATCHES = int(os.getenv("GUEST_WEEKLY_DISPATCHES", "500"))
_GUEST_COUNTER_FIELD = "dispatches"


@dataclass(frozen=True)
class OwnerQuotaConfig:
    """An owner's resolved quota configuration: the effective tier and limits."""

    tier: str  # always a known TIER_PRESETS key (the tier actually in effect)
    quotas: Quotas


@lru(force_asyncio=True, expire=300)
async def _resolve_owner_config_cached(
    owner_id: str, access: Access, default_tier: str
) -> OwnerQuotaConfig:
    """Read ``owner_id``'s doc and resolve its tier and quotas (cached).

    Keyed on the *effective* owner id: guests have already collapsed to
    ``GUEST_OWNER_ID`` here, so they share one entry rather than one per uid.
    See :func:`resolve_owner_config`.
    """
    collection = (
        USERS_COLLECTION if access == Access.PERSONAL else APPLICATIONS_COLLECTION
    )
    doc = await firestore_client.collection(collection).document(owner_id).get()
    data = doc.to_dict() if doc.exists else {}

    tier = data.get("tier") or default_tier
    if tier not in TIER_PRESETS:
        tier = default_tier
    preset = TIER_PRESETS[tier]
    overrides = data.get("quota_overrides") or {}
    try:
        quotas = Quotas(**{**preset, **overrides})
    except (TypeError, ValidationError):
        logger.error(
            "Malformed quota config for owner %s; using tier defaults", owner_id
        )
        quotas = Quotas(**preset)
    return OwnerQuotaConfig(tier=tier, quotas=quotas)


async def resolve_owner_config(
    owner_id: str, access: Access, is_guest: bool = False
) -> OwnerQuotaConfig:
    """Resolve an owner's tier and quotas from its owner document.

    Applies the owner's tier preset and any ``quota_overrides`` on top of the
    defaults. A missing or malformed document resolves to the default tier. The
    reported ``tier`` is always a known preset — an unrecognized stored value
    reports (and applies) the default tier, so ``tier`` and ``quotas`` never
    disagree. Guests resolve from the shared ``GUEST_OWNER_ID`` doc and default
    to the ``guest`` tier; the guest reassignment happens *before* the cache
    boundary, so all guests collapse to one cache entry and the kill switch
    (suspending that doc) reaches every guest without per-uid caches to churn.
    """
    default_tier = _DEFAULT_TIER
    if is_guest:
        owner_id, default_tier = GUEST_OWNER_ID, "guest"
    return await _resolve_owner_config_cached(owner_id, access, default_tier)


async def resolve_quotas(
    owner_id: str, access: Access, is_guest: bool = False
) -> Quotas:
    """Resolve an owner's usage limits (see :func:`resolve_owner_config`)."""
    return (await resolve_owner_config(owner_id, access, is_guest)).quotas


@dataclass(frozen=True)
class _ResourceQuota:
    """The quota fields checked when creating a resource of one type.

    ``active_field`` and ``storage_field`` are ``None`` for types without that
    limit (a domain has no in-flight job and no stored artifact).
    ``weekly_field`` / ``counter_field`` are ``None`` for types whose creation
    never dispatches a worker job (domains, applications, workflows).
    """

    label: str  # singular noun for user messages ("grid", "point cloud")
    active_field: str | None  # max_active_<type>: concurrent pending/running jobs
    count_field: str  # max_<type> / max_domains: total resources owned
    storage_field: str | None  # max_<type>_storage_bytes: summed artifact bytes
    weekly_field: str | None = None  # max_weekly_<type>_dispatches
    counter_field: str | None = None  # budget-doc count field, e.g. "grid_dispatches"


# Collection -> the quota fields enforced on create. A collection absent here is
# not quota-checked (API keys are pending a metering-identity decision).
_RESOURCE_QUOTAS: dict[str, _ResourceQuota] = {
    GRIDS_COLLECTION: _ResourceQuota(
        "grid",
        "max_active_grids",
        "max_grids",
        "max_grid_storage_bytes",
        "max_weekly_grid_dispatches",
        "grid_dispatches",
    ),
    EXPORTS_COLLECTION: _ResourceQuota(
        "export",
        "max_active_exports",
        "max_exports",
        "max_export_storage_bytes",
        "max_weekly_export_dispatches",
        "export_dispatches",
    ),
    INVENTORIES_COLLECTION: _ResourceQuota(
        "inventory",
        "max_active_inventories",
        "max_inventories",
        "max_inventory_storage_bytes",
        "max_weekly_inventory_dispatches",
        "inventory_dispatches",
    ),
    FEATURES_COLLECTION: _ResourceQuota(
        "feature",
        "max_active_features",
        "max_features",
        "max_feature_storage_bytes",
        "max_weekly_feature_dispatches",
        "feature_dispatches",
    ),
    POINT_CLOUDS_COLLECTION: _ResourceQuota(
        "point cloud",
        "max_active_pointclouds",
        "max_pointclouds",
        "max_pointcloud_storage_bytes",
        "max_weekly_pointcloud_dispatches",
        "pointcloud_dispatches",
    ),
    DOMAINS_COLLECTION: _ResourceQuota("domain", None, "max_domains", None),
    APPLICATIONS_COLLECTION: _ResourceQuota(
        "application", None, "max_applications", None
    ),
    WORKFLOWS_COLLECTION: _ResourceQuota("workflow", None, "max_workflows", None),
}

# A job is "in flight" while pending or running; both count so the limit caps
# total concurrent work. completed / failed never count.
_ACTIVE_STATUSES = [JobStatus.pending.value, JobStatus.running.value]

RETRY_AFTER_SECONDS = 60


class QuotaExceededDetail(BaseModel):
    """Structured ``detail`` for a 429 quota rejection.

    The flat ``{reason, quota, message, current, limit}`` shape is the template
    for future structured error details: a machine-readable ``reason`` code plus
    flat, typed context fields.
    """

    reason: str = Field("QUOTA_EXCEEDED", description="Machine-readable error code.")
    quota: str = Field(..., description="The Quotas field that was exceeded.")
    message: str = Field(..., description="Human-readable explanation and next steps.")
    current: int = Field(..., description="The owner's current usage for this quota.")
    limit: int = Field(..., description="The limit that was reached.")
    window_reset_on: datetime | None = Field(
        None,
        description=(
            "When a windowed (weekly) quota resets; absent for non-windowed quotas."
        ),
    )


# Declared by every resource-creating route so the 429 is part of the OpenAPI
# surface (the user-facing documentation).
QUOTA_429_RESPONSE: dict = {
    status.HTTP_429_TOO_MANY_REQUESTS: {
        "model": QuotaExceededDetail,
        "description": (
            "Quota exceeded. The `detail` names the exact `quota`; active-job "
            "rejections also include a `Retry-After` header, and weekly-budget "
            "rejections include `window_reset_on` plus the IETF `RateLimit` / "
            "`RateLimit-Policy` headers with `r=0`."
        ),
        "headers": {
            "Retry-After": {
                "description": (
                    "Seconds to wait before retrying. Present only on "
                    "active-job rejections, which clear on their own as jobs "
                    "finish."
                ),
                "schema": {"type": "integer"},
            },
            "RateLimit": {
                "description": (
                    "IETF RateLimit header (weekly-budget rejections only): "
                    'the spent policy, e.g. `"max_weekly_grid_dispatches";'
                    "r=0;t=259200` — `r` remaining dispatches, `t` seconds "
                    "until the ISO-week reset. Also sent with the live "
                    "remaining count on successful dispatching responses."
                ),
                "schema": {"type": "string"},
            },
            "RateLimit-Policy": {
                "description": (
                    "IETF RateLimit-Policy header (weekly-budget rejections "
                    'only): the policy itself, e.g. `"max_weekly_grid_'
                    'dispatches";q=500;w=604800` — `q` the weekly limit, `w` '
                    "the window in seconds (one week). Also sent on "
                    "successful dispatching responses."
                ),
                "schema": {"type": "string"},
            },
        },
    }
}


def _raise_quota_exceeded(
    *,
    quota: str,
    message: str,
    current: int,
    limit: int,
    retry_after: bool,
    window_reset_on: datetime | None = None,
    headers: dict[str, str] | None = None,
) -> None:
    """Raise a structured 429. ``retry_after`` adds the header for limits that
    clear by waiting (active jobs) and omits it for those that need deletion
    (count, storage) or a window reset (weekly budgets, which carry
    ``window_reset_on`` in the detail and the ``RateLimit`` headers instead)."""
    all_headers = dict(headers or {})
    if retry_after:
        all_headers["Retry-After"] = str(RETRY_AFTER_SECONDS)
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=QuotaExceededDetail(
            quota=quota,
            message=message,
            current=current,
            limit=limit,
            window_reset_on=window_reset_on,
        ).model_dump(mode="json", exclude_none=True),
        headers=all_headers or None,
    )


class OutsideSource(StrEnum):
    """Outside data services the API reads while it handles a request."""

    usgs_3dep_lidar_index = "usgs_3dep_lidar_index"
    usgs_tnm = "usgs_tnm"
    usgs_3dep_s3 = "usgs_3dep_s3"
    usgs_lidar_catalog = "usgs_lidar_catalog"
    lfps = "lfps"


class SourceUnavailableDetail(BaseModel):
    """Structured ``detail`` for a 503: an outside data source failed.

    The API created nothing, so the client can send the same request again.
    """

    code: str = Field("SOURCE_UNAVAILABLE", description="Machine-readable error code.")
    source: OutsideSource = Field(
        ..., description="The outside data source that failed."
    )
    message: str = Field(..., description="Human-readable explanation and next steps.")


# Declared by every route that reads an outside data source during the request,
# so the 503 is part of the OpenAPI surface.
SOURCE_503_RESPONSE: dict = {
    status.HTTP_503_SERVICE_UNAVAILABLE: {
        "model": SourceUnavailableDetail,
        "description": (
            "An outside data source (USGS or LANDFIRE) did not respond, so the "
            "request could not finish. `detail.source` names the source. "
            "Nothing was created, so the same request is safe to send again: "
            "retry with exponential back-off. There is no `Retry-After` "
            "header, because the recovery time is not known."
        ),
    }
}


class _StructuredLogHandler(logging.Handler):
    """Write each record as one JSON line, so Cloud Logging stores ``severity``,
    ``code`` and ``source`` as fields of ``jsonPayload``."""

    def emit(self, record: logging.LogRecord) -> None:
        entry = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "code": "SOURCE_UNAVAILABLE",
            "source": getattr(record, "source", None),
        }
        print(json.dumps(entry), file=sys.stderr)


_source_logger = logging.getLogger(f"{__name__}.source_unavailable")
_source_logger.addHandler(_StructuredLogHandler())


def raise_source_unavailable(
    source: OutsideSource, message: str, error: Exception
) -> NoReturn:
    """Raise a structured 503 for a failed outside source, and log it at WARNING.

    Use it only before anything is written, so a 503 always means that
    nothing was created.
    """
    _source_logger.warning(
        f"Outside source {source} unavailable: {error}", extra={"source": source}
    )
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=SourceUnavailableDetail(source=source, message=message).model_dump(
            mode="json"
        ),
    ) from error


# Weekly dispatch budgets (#431). One Firestore doc per owner per ISO week at
# create-budgets-v2/{owner_id}/weeks/{iso_week} holds per-type dispatch
# counters. A new week is a new doc id, so the reset is free. One doc per
# owner-week is fine for per-owner budgets: Firestore sustains ~1 write/s/doc,
# far above any single owner's dispatch rate. The per-owner budget fails OPEN —
# an outage in the limiter must never block a create — and every fail-open is
# logged at WARNING so it stays visible.
#
# The shared guest doc (owner_id == GUEST_OWNER_ID, #567) is the exception: it
# aggregates EVERY guest, so the per-owner write-rate argument above does not
# apply to it. Because anonymous uids are free to mint, its cap is a hard cap,
# reserved atomically with a transaction on the request path (see
# _reserve_guest_slot), not the post-response increment used per owner. Under
# very high global guest load that single doc could hit the ~1 write/s ceiling
# and contend; sharding would be the escalation, but it is not required for the
# current cap.
#
# Week docs are retained indefinitely: they are the only durable record of
# per-owner weekly activity (resource docs vanish on delete).

_WEEK_SECONDS = 7 * 24 * 3600


def iso_week_id(now: datetime) -> str:
    """The ISO week id for ``now``, e.g. ``"2026-W28"``.

    Uses the ISO year, which differs from the calendar year around January 1
    (2025-12-29 falls in 2026-W01).
    """
    year, week, _ = now.isocalendar()
    return f"{year}-W{week:02d}"


def next_week_start(now: datetime) -> datetime:
    """The next ISO week boundary: the upcoming Monday at 00:00 UTC.

    ``now`` must be timezone-aware UTC.
    """
    monday = now.date() - timedelta(days=now.weekday())
    return datetime.combine(monday + timedelta(days=7), time.min, tzinfo=UTC)


@dataclass(frozen=True)
class _WeeklyBudget:
    """Weekly-budget state stashed on ``request.state.weekly_budget`` by
    :func:`enforce_create_quotas` so :func:`register_dispatch` can set the
    RateLimit headers and schedule the increment without a second read."""

    owner_id: str
    quota_field: str  # max_weekly_<type>_dispatches
    counter_field: str  # budget-doc count field, e.g. "grid_dispatches"
    limit: int
    used: int | None  # None: the read failed open
    reset_at: datetime
    guest: bool = False  # slot already reserved against the shared guest cap


def _ratelimit_headers(
    quota_field: str, remaining: int, limit: int, reset_at: datetime
) -> dict[str, str]:
    """The IETF ``RateLimit`` / ``RateLimit-Policy`` header pair for a weekly
    budget — sent on successful dispatches (gauge) and on the budget 429
    (``r=0``), so generic client throttle logic works on both."""
    reset_seconds = max(int((reset_at - datetime.now(UTC)).total_seconds()), 0)
    return {
        "RateLimit": f'"{quota_field}";r={remaining};t={reset_seconds}',
        "RateLimit-Policy": f'"{quota_field}";q={limit};w={_WEEK_SECONDS}',
    }


def _budget_ref(owner_id: str, week_id: str) -> AsyncDocumentReference:
    return (
        firestore_client.collection(CREATE_BUDGETS_COLLECTION)
        .document(owner_id)
        .collection("weeks")
        .document(week_id)
    )


async def _read_budget_used(
    owner_id: str, week_id: str, counter_field: str
) -> int | None:
    """Read the owner's dispatch count for the week; never raises.

    A missing doc means nothing dispatched yet (0). ``None`` means the read
    failed and the caller must fail open.
    """
    try:
        doc = await _budget_ref(owner_id, week_id).get()
        return int((doc.to_dict() or {}).get(counter_field, 0) or 0)
    except Exception:
        logger.warning(
            "Weekly budget read failed for owner %s; failing open",
            owner_id,
            exc_info=True,
        )
        return None


async def _increment_budget(owner_id: str, counter_field: str) -> None:
    """Increment the owner's weekly dispatch counter; never raises.

    Runs as a fire-and-forget background task after the response is sent.
    """
    try:
        week_id = iso_week_id(datetime.now(UTC))
        await _budget_ref(owner_id, week_id).set(
            {
                counter_field: Increment(1),
                "owner_id": owner_id,
                "iso_week": week_id,
            },
            merge=True,
        )
    except Exception:
        logger.warning(
            "Weekly budget increment (%s) failed for owner %s; failing open",
            counter_field,
            owner_id,
            exc_info=True,
        )


async def _reserve_guest_slot(week_id: str, reset_at: datetime) -> None:
    """Atomically reserve one slot against the shared guest weekly cap (#567).

    Read-modify-writes create-budgets-v2/guest/weeks/{week_id}.dispatches in a
    Firestore transaction so a burst of concurrent guests (fresh anonymous uids
    are free to mint) can't each read used<cap and all pass: the cap is a hard
    cap, reserved inline on the request path before the job is dispatched.

    Raises the guest 429 when the week is full. Fails OPEN on infra errors, the
    same as the per-owner budget read — but the 429 is not an infra error and
    must escape the fail-open guard.
    """
    ref = _budget_ref(GUEST_OWNER_ID, week_id)

    @firestore.async_transactional
    async def _reserve(transaction) -> None:
        snapshot = await ref.get(transaction=transaction)
        used = int((snapshot.to_dict() or {}).get(_GUEST_COUNTER_FIELD, 0) or 0)
        if used >= GUEST_WEEKLY_DISPATCHES:
            _raise_quota_exceeded(
                quota="guest_weekly_dispatches",
                current=used,
                limit=GUEST_WEEKLY_DISPATCHES,
                retry_after=False,
                window_reset_on=reset_at,
                headers=_ratelimit_headers(
                    "guest_weekly_dispatches", 0, GUEST_WEEKLY_DISPATCHES, reset_at
                ),
                message=(
                    f"Guest capacity for this week is used up ({used}/"
                    f"{GUEST_WEEKLY_DISPATCHES} jobs across all guests). It "
                    f"resets {reset_at:%Y-%m-%d} (UTC). Create an account to "
                    f"keep working."
                ),
            )
        transaction.set(
            ref,
            {
                _GUEST_COUNTER_FIELD: used + 1,
                "owner_id": GUEST_OWNER_ID,
                "iso_week": week_id,
            },
            merge=True,
        )

    try:
        await _reserve(firestore_client.transaction())
    except HTTPException:
        raise
    except Exception:
        logger.warning(
            "Guest weekly cap reservation failed; failing open", exc_info=True
        )


def register_dispatch(
    request: Request, response: Response, background_tasks: BackgroundTasks
) -> None:
    """Record a worker-job dispatch against the owner's weekly budget.

    Called once, immediately after a job is dispatched — never before, so
    requests that fail validation don't consume the per-owner budget. Sets the
    IETF ``RateLimit`` / ``RateLimit-Policy`` headers on the response (skipped
    when the budget read failed open) and schedules the per-owner counter
    increment. No-op if :func:`enforce_create_quotas` did not run a weekly check
    for this request.

    The shared guest counter is NOT touched here: guests already reserved their
    slot atomically in :func:`enforce_create_quotas` (see
    :func:`_reserve_guest_slot`), so incrementing it again would double-count.
    """
    budget: _WeeklyBudget | None = getattr(request.state, "weekly_budget", None)
    if budget is None:
        return
    if budget.used is not None:
        remaining = max(budget.limit - budget.used - 1, 0)
        response.headers.update(
            _ratelimit_headers(
                budget.quota_field, remaining, budget.limit, budget.reset_at
            )
        )
    background_tasks.add_task(_increment_budget, budget.owner_id, budget.counter_field)


async def enforce_create_quotas(
    collection: str, request: Request, *, dispatch: bool = True
) -> None:
    """Check create-time quotas for the authenticated owner; raise 429 if over.

    Called at the top of every resource-creating endpoint, before any validation
    or Firestore write. Runs up to three aggregation queries concurrently over
    ``owner_id ==``: the active-jobs count (also filtered ``status in {pending,
    running}``), the total-resource count, and the summed ``size_bytes``. The sum
    is a separate query because its ``(owner_id, size_bytes)`` index is sparse —
    docs without ``size_bytes`` are absent from it — so folding it into the count
    would undercount in-flight resources. Checks are evaluated active-jobs ->
    count -> storage -> weekly budget; the first over its limit raises.
    Collections absent from ``_RESOURCE_QUOTAS`` are a no-op.

    The weekly dispatch budget is read in the same gather and checked only when
    ``dispatch`` is true (the default) and the type has a budget. Endpoints that
    create a resource without commissioning a worker job (layerset features)
    pass ``dispatch=False``. Guests then reserve a slot against the shared
    ``GUEST_WEEKLY_DISPATCHES`` cap atomically (:func:`_reserve_guest_slot`), a
    hard cap that holds under concurrent guests. On pass, the budget state is
    stashed on ``request.state.weekly_budget`` for :func:`register_dispatch`.
    """
    spec = _RESOURCE_QUOTAS.get(collection)
    if spec is None:
        return

    owner_id = request.state.id
    quotas = await resolve_quotas(
        owner_id, request.state.access, request.state.is_guest
    )
    # Guests cannot ask for more; an account is their next step.
    raise_limit = (
        "Create an account for higher limits."
        if request.state.is_guest
        else f"To request a higher limit, contact {SUPPORT_EMAIL}."
    )
    base = firestore_client.collection(collection).where(
        filter=FieldFilter("owner_id", "==", owner_id)
    )

    # Each check is its own aggregation query, run concurrently. count() over
    # owner_id== counts every doc the owner has (non-sparse single-field index).
    # The storage sum needs the (owner_id, size_bytes) composite index, which is
    # sparse — it omits docs that lack size_bytes (still-in-flight jobs) — so it
    # can NOT be folded into count() without undercounting; it stays separate.
    aggregations = {"count": base.count(alias="count")}
    if spec.active_field:
        aggregations["active"] = base.where(
            filter=FieldFilter("status", "in", _ACTIVE_STATUSES)
        ).count(alias="active")
    if spec.storage_field:
        aggregations["bytes"] = base.sum("size_bytes", alias="bytes")

    check_weekly = dispatch and spec.weekly_field is not None
    check_guest = check_weekly and request.state.is_guest
    now = datetime.now(UTC)
    week_id = iso_week_id(now)

    names = list(aggregations)
    coros = [aggregations[n].get() for n in names]
    if check_weekly:
        # _read_budget_used never raises (fails open to None), so appending it
        # to the gather cannot break the aggregation checks. The shared guest
        # cap is NOT read here: it is reserved atomically below so the cap holds
        # under concurrent guests.
        coros.append(_read_budget_used(owner_id, week_id, spec.counter_field))
    results = await asyncio.gather(*coros)
    values = {n: res[0][0].value for n, res in zip(names, results)}

    count = values["count"]
    active = values.get("active")
    total_bytes = values.get("bytes") or 0

    if spec.active_field:
        limit = getattr(quotas, spec.active_field)
        if active >= limit:
            _raise_quota_exceeded(
                quota=spec.active_field,
                current=active,
                limit=limit,
                retry_after=True,
                message=(
                    f"You have {active} {spec.label} jobs in progress (limit "
                    f"{limit}). Wait for jobs to complete or delete unneeded "
                    f"{spec.label}s, then retry. {raise_limit}"
                ),
            )

    limit = getattr(quotas, spec.count_field)
    if count >= limit:
        _raise_quota_exceeded(
            quota=spec.count_field,
            current=count,
            limit=limit,
            retry_after=False,
            message=(
                f"You have {count} {spec.label}s (limit {limit}). Delete unneeded "
                f"{spec.label}s, then retry. {raise_limit}"
            ),
        )

    if spec.storage_field:
        limit = getattr(quotas, spec.storage_field)
        if total_bytes >= limit:
            _raise_quota_exceeded(
                quota=spec.storage_field,
                current=total_bytes,
                limit=limit,
                retry_after=False,
                message=(
                    f"Your {spec.label}s use {total_bytes / GiB:.1f} GiB of storage "
                    f"(limit {limit / GiB:.0f} GiB). Delete unneeded {spec.label}s "
                    f"to free space, then retry. {raise_limit}"
                ),
            )

    if check_weekly:
        used = results[len(names)]
        limit = getattr(quotas, spec.weekly_field)
        reset_at = next_week_start(now)
        # Deleting resources refunds nothing: the budget counts dispatches, so
        # the only ways forward are the window reset or a raised limit.
        if used is not None and used >= limit:
            _raise_quota_exceeded(
                quota=spec.weekly_field,
                current=used,
                limit=limit,
                retry_after=False,
                window_reset_on=reset_at,
                headers=_ratelimit_headers(spec.weekly_field, 0, limit, reset_at),
                message=(
                    f"Your weekly {spec.label} budget is spent ({used}/{limit} "
                    f"jobs this week). It resets {reset_at:%Y-%m-%d} (UTC). "
                    f"{raise_limit}"
                ),
            )
        if check_guest:
            # Reserve the shared guest slot atomically (raises the guest 429 if
            # the week is full). Done after the per-uid check so per-uid still
            # takes precedence, and inline so the cap can't be overshot by a
            # burst of guests. register_dispatch must NOT re-increment it.
            await _reserve_guest_slot(week_id, reset_at)
        request.state.weekly_budget = _WeeklyBudget(
            owner_id=owner_id,
            quota_field=spec.weekly_field,
            counter_field=spec.counter_field,
            limit=limit,
            used=used,
            reset_at=reset_at,
            guest=check_guest,
        )


# Output-key -> collection for GET /users/me/usage. The keys are the JSON field
# names the read API exposes (e.g. "pointclouds", not the "point cloud" message
# label in _RESOURCE_QUOTAS); order sets the response order. API keys are handled
# separately because their metering identity depends on the caller (see below).
_USAGE_COLLECTIONS: dict[str, str] = {
    "grids": GRIDS_COLLECTION,
    "exports": EXPORTS_COLLECTION,
    "inventories": INVENTORIES_COLLECTION,
    "features": FEATURES_COLLECTION,
    "pointclouds": POINT_CLOUDS_COLLECTION,
    "domains": DOMAINS_COLLECTION,
    "applications": APPLICATIONS_COLLECTION,
    "workflows": WORKFLOWS_COLLECTION,
}


async def get_usage(owner_id: str, access: Access, is_guest: bool = False) -> dict:
    """Compute an owner's current usage against their resolved limits.

    Backs ``GET /users/me/usage``. Runs the same aggregations enforcement uses —
    a total ``count()`` per resource type, an active-jobs ``count()`` and a
    ``sum(size_bytes)`` where those limits apply, and an API-key ``count()`` —
    all concurrently in one ``asyncio.gather``. Not on any hot path. Returns the
    §9 usage shape; ``lifecycle.next_expiry_on`` is ``None`` until the retention
    sweeper ships (phase 5).
    """
    quotas = (await resolve_owner_config(owner_id, access, is_guest)).quotas

    # Build every aggregation up front, keyed by (output-key, metric), so they
    # can be gathered together and reassembled by key.
    jobs: dict[tuple[str, str], object] = {}
    for out_key, collection in _USAGE_COLLECTIONS.items():
        spec = _RESOURCE_QUOTAS[collection]
        base = firestore_client.collection(collection).where(
            filter=FieldFilter("owner_id", "==", owner_id)
        )
        jobs[(out_key, "total")] = base.count(alias="v").get()
        if spec.active_field:
            jobs[(out_key, "active")] = (
                base.where(filter=FieldFilter("status", "in", _ACTIVE_STATUSES))
                .count(alias="v")
                .get()
            )
        if spec.storage_field:
            jobs[(out_key, "bytes")] = base.sum("size_bytes", alias="v").get()

    # API keys: mirror the keys list endpoint's identity — personal callers own
    # keys by creator_id (they may have created application keys too), while an
    # application owns keys by owner_id.
    key_field = "creator_id" if access == Access.PERSONAL else "owner_id"
    jobs[("api_keys", "total")] = (
        firestore_client.collection(KEYS_COLLECTION)
        .where(filter=FieldFilter(key_field, "==", owner_id))
        .count(alias="v")
        .get()
    )

    keys = list(jobs)
    results = await asyncio.gather(*(jobs[k] for k in keys))
    values = {k: res[0][0].value for k, res in zip(keys, results)}

    def _count(usage: object, limit_field: str) -> dict:
        return {"usage": int(usage or 0), "limit": getattr(quotas, limit_field)}

    usage: dict = {}
    for out_key, collection in _USAGE_COLLECTIONS.items():
        spec = _RESOURCE_QUOTAS[collection]
        entry = {"total": _count(values[(out_key, "total")], spec.count_field)}
        if spec.active_field:
            entry["active"] = _count(values[(out_key, "active")], spec.active_field)
        if spec.storage_field:
            entry["storage"] = {
                "usage_bytes": int(values[(out_key, "bytes")] or 0),
                "limit_bytes": getattr(quotas, spec.storage_field),
            }
        usage[out_key] = entry

    usage["api_keys"] = {"total": _count(values[("api_keys", "total")], "max_api_keys")}
    usage["lifecycle"] = {
        "resource_ttl_days": quotas.resource_ttl_days,
        "failed_resource_ttl_days": quotas.failed_resource_ttl_days,
        "next_expiry_on": None,
    }
    return usage
