"""Unit tests for walle's cleanup logic (finders, TTL resolution, batched reaping).

The pure finders take in-memory records, so they run without GCP; the Firestore
and GCS touching helpers are exercised with monkeypatched clients. The full
``run()`` pass is deliberately not exercised here — it reconciles whole buckets
and would act on real project data — its behaviour is covered piece-wise.
"""

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path

from walle import cleanup, layouts
from walle.cleanup import (
    Record,
    find_expired,
    find_orphan_blobs,
    find_orphan_docs,
)
from walle.config import TEST_TTL_DAYS, TTL_FLOOR_DAYS
from walle.layouts import RESOURCE_LAYOUTS

NOW = datetime(2026, 7, 6, tzinfo=UTC)
STD = {"o1": (180, 14)}  # standard TTLs for rec()'s default owner "o1"


def rec(**kw) -> Record:
    base = dict(
        collection="grids-v2",
        doc_id="g1",
        domain_id="d1",
        owner_id="o1",
        status="completed",
        created_on=NOW,
        modified_on=NOW,
        size_bytes=100,
    )
    base.update(kw)
    return Record(**base)


# --- orphaned child docs --------------------------------------------------


def test_orphan_when_domain_missing():
    r = rec(domain_id="gone", modified_on=NOW - timedelta(days=2))
    assert find_orphan_docs([r], {"d1"}, NOW) == [r]


def test_not_orphan_when_domain_present():
    r = rec(domain_id="d1", modified_on=NOW - timedelta(days=2))
    assert find_orphan_docs([r], {"d1"}, NOW) == []


def test_orphan_age_guard_skips_recent():
    # Domain is gone, but the doc was modified an hour ago — mid-creation safety.
    r = rec(domain_id="gone", modified_on=NOW - timedelta(hours=1))
    assert find_orphan_docs([r], {"d1"}, NOW) == []


def test_orphan_skips_null_domain():
    r = rec(domain_id=None, modified_on=NOW - timedelta(days=5))
    assert find_orphan_docs([r], {"d1"}, NOW) == []


def test_confirm_orphan_docs_drops_live_domains(monkeypatch):
    # Batched re-check: "d-live" still exists (missed in the stream) -> its child
    # is spared; "d-gone" is genuinely absent -> its child is confirmed orphan.
    monkeypatch.setattr(cleanup, "_existing_ids", lambda _c, ids: {"d-live"} & set(ids))
    kept = rec(doc_id="c1", domain_id="d-gone")
    dropped = rec(doc_id="c2", domain_id="d-live")
    assert cleanup.confirm_orphan_docs([kept, dropped]) == [kept]


# --- TTL expiry -----------------------------------------------------------


def test_expired_past_standard_ttl():
    old = rec(modified_on=NOW - timedelta(days=200))
    fresh = rec(modified_on=NOW - timedelta(days=10))
    assert find_expired([old, fresh], NOW, STD) == [old]


def test_failed_uses_failed_clock():
    expired = rec(status="failed", modified_on=NOW - timedelta(days=20))
    fresh = rec(status="failed", modified_on=NOW - timedelta(days=10))
    assert find_expired([expired, fresh], NOW, STD) == [expired]


def test_application_tier_never_expires():
    ancient = rec(modified_on=NOW - timedelta(days=9999))
    assert find_expired([ancient], NOW, {"o1": (None, 14)}) == []


def test_null_modified_on_never_expires():
    assert find_expired([rec(modified_on=None)], NOW, STD) == []


def test_unknown_owner_falls_back_to_defaults():
    # An owner absent from the resolved map uses the standard defaults.
    old = rec(owner_id="not-resolved", modified_on=NOW - timedelta(days=200))
    assert find_expired([old], NOW, {}) == [old]


def test_ttl_clamped_to_floor():
    # An override below the floor is clamped up, so it can't sweep too eagerly.
    ttls = {"o1": (3, 3)}
    assert cleanup._effective_ttl_days(rec(), ttls) == TTL_FLOOR_DAYS
    just_inside = rec(modified_on=NOW - timedelta(days=TTL_FLOOR_DAYS - 1))
    assert find_expired([just_inside], NOW, ttls) == []


# --- stale test resources -------------------------------------------------


def test_find_stale_test_matches_old_test_ids():
    old = rec(doc_id="test-abc", modified_on=NOW - timedelta(days=TEST_TTL_DAYS + 1))
    assert cleanup.find_stale_test([old], NOW) == [old]


def test_find_stale_test_age_guard_spares_recent():
    # A test in flight (created minutes/hours ago) must never be raced.
    recent = rec(doc_id="test-abc", modified_on=NOW - timedelta(days=1))
    assert cleanup.find_stale_test([recent], NOW) == []


def test_find_stale_test_ignores_real_and_static_ids():
    # A real resource (bare-hex id under a real owner) and a static fixture are
    # both spared: no "test-" id prefix, "o1" is not a test owner, and
    # static-test- is protected.
    real = rec(doc_id="abc123def", modified_on=NOW - timedelta(days=999))
    static = rec(doc_id="static-test-blue-mtn", modified_on=NOW - timedelta(days=999))
    assert cleanup.find_stale_test([real, static], NOW) == []


def test_find_stale_test_matches_test_owned_bare_hex_id():
    # Created through the API as the test owner -> server-generated bare-hex id
    # (no "test-" prefix). Caught by owner, which the id check alone misses.
    leaked = rec(
        doc_id="abc123def456",
        owner_id="test-owner",
        modified_on=NOW - timedelta(days=TEST_TTL_DAYS + 1),
    )
    assert cleanup.find_stale_test([leaked], NOW) == [leaked]


def test_find_stale_test_matches_per_test_owner_prefix():
    # Per-test isolated owners are "test-<uuid4hex>"; their resources reap too.
    leaked = rec(
        doc_id="deadbeef",
        owner_id="test-0123456789abcdef",
        modified_on=NOW - timedelta(days=TEST_TTL_DAYS + 1),
    )
    assert cleanup.find_stale_test([leaked], NOW) == [leaked]


def test_find_stale_test_spares_static_fixture_under_test_owner():
    # A protected static fixture owned by the test owner is still never reaped.
    static = rec(
        doc_id="static-test-blue-mtn",
        owner_id="test-owner",
        modified_on=NOW - timedelta(days=999),
    )
    assert cleanup.find_stale_test([static], NOW) == []


def test_find_stale_test_owner_match_respects_age_guard():
    # Owner-matched but recently modified -> an in-flight test is never raced.
    recent = rec(
        doc_id="abc123", owner_id="test-owner", modified_on=NOW - timedelta(days=1)
    )
    assert cleanup.find_stale_test([recent], NOW) == []


def test_find_stale_test_null_modified_on_spared():
    r = rec(doc_id="test-abc", modified_on=None)
    assert cleanup.find_stale_test([r], NOW) == []


def test_non_datetime_modified_on_spared_everywhere():
    # Some legacy domain docs store modified_on as a string; age comparisons must
    # treat that as unknown age (never reaped) rather than crash.
    s = "2020-01-01T00:00:00Z"
    assert cleanup.find_stale_test([rec(doc_id="test-x", modified_on=s)], NOW) == []
    assert find_expired([rec(modified_on=s)], NOW, STD) == []


# --- owner TTL resolution -------------------------------------------------


def test_ttls_from_doc_standard():
    assert cleanup._ttls_from_doc({}) == (180, 14)


def test_ttls_from_doc_application():
    assert cleanup._ttls_from_doc({"tier": "application"}) == (None, 14)


def test_ttls_from_doc_honours_overrides():
    data = {"quota_overrides": {"resource_ttl_days": 30}}
    assert cleanup._ttls_from_doc(data) == (30, 14)


def test_resolve_owner_ttls_bulk(monkeypatch):
    def fake_get_all_docs(collection, ids):
        if collection == cleanup.APPLICATIONS_COLLECTION:
            return {"a1": {"tier": "application"}} if "a1" in ids else {}
        if collection == cleanup.USERS_COLLECTION:
            return (
                {"u1": {"quota_overrides": {"resource_ttl_days": 30}}}
                if "u1" in ids
                else {}
            )
        return {}

    monkeypatch.setattr(cleanup, "_get_all_docs", fake_get_all_docs)
    # None is dropped, "a1" deduped; "x1" is in neither collection -> defaults.
    result = cleanup.resolve_owner_ttls_bulk(["a1", "u1", "x1", None, "a1"])
    assert result == {"a1": (None, 14), "u1": (30, 14), "x1": (180, 14)}


def _api_ttl_contract() -> tuple[dict, dict]:
    """(Quotas TTL defaults, per-tier TTL presets) parsed from api/quota.py."""
    path = Path(__file__).parents[2] / "api" / "api" / "quota.py"
    tree = ast.parse(path.read_text())
    defaults, tiers = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Quotas":
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and st.target.id.endswith("ttl_days"):
                    defaults[st.target.id] = ast.literal_eval(st.value)
        if isinstance(node, ast.AnnAssign) and node.target.id == "TIER_PRESETS":
            for tier, preset in zip(node.value.keys, node.value.values):
                if not isinstance(preset, ast.Dict):  # suspended: dict comp
                    tiers[tier.value] = {}
                    continue
                tiers[tier.value] = {
                    k.value: ast.literal_eval(v)
                    for k, v in zip(preset.keys, preset.values)
                    if k.value.endswith("ttl_days")
                }
    return defaults, tiers


def test_ttl_defaults_match_api_contract():
    # Read from api/quota.py by path (the services can't import each other), so
    # drift in a default or in any tier's TTL fields fails here.
    defaults, tiers = _api_ttl_contract()
    assert defaults == {
        "resource_ttl_days": cleanup.DEFAULT_RESOURCE_TTL_DAYS,
        "failed_resource_ttl_days": cleanup.DEFAULT_FAILED_RESOURCE_TTL_DAYS,
    }
    assert tiers["guest"] == {"resource_ttl_days": 1}
    for tier, preset in tiers.items():
        assert cleanup._TIER_TTL_OVERRIDES.get(tier, {}) == preset, tier


# --- orphaned blobs (with the batched re-check) ---------------------------


def test_orphan_blob_diff_and_recheck(monkeypatch):
    layout = RESOURCE_LAYOUTS[0]  # grids, PREFIX
    artifacts = {"a": "b/a", "b": "b/b", "live": "b/live"}

    class _Ref:
        def __init__(self, doc_id):
            self.id = doc_id

    class _Coll:
        def document(self, doc_id):
            return _Ref(doc_id)

    class _Snap:
        def __init__(self, doc_id, exists):
            self.id = doc_id
            self.exists = exists

    monkeypatch.setattr(cleanup.firestore_client, "collection", lambda _c: _Coll())
    # Batched re-check: "b" still has a live doc (missed in the stream) -> spared.
    monkeypatch.setattr(
        cleanup.firestore_client,
        "get_all",
        lambda refs: [_Snap(r.id, r.id == "b") for r in refs],
    )

    monkeypatch.setattr(cleanup, "artifact_mtime", lambda _p: NOW - timedelta(days=5))

    # "live" is filtered by the id set; "b" is spared by the re-check; only "a".
    assert find_orphan_blobs(layout, artifacts, {"live"}, NOW) == {"a": "b/a"}


def test_orphan_blob_spares_staging_dirs_and_young_artifacts(monkeypatch):
    # #647: standgen's "<id>__rev" staging prefix never has a doc and may be the
    # only surviving copy after INVENTORY_REWRITE_INCOMPLETE, so it is never an
    # orphan however old. Doc-less test fixtures mid-run are young, so a recent
    # GCS write spares them.
    layout = next(x for x in RESOURCE_LAYOUTS if x.name == "inventories")
    ages = {"i/old": 5, "i/old__rev": 30, "i/young": 0.01}
    monkeypatch.setattr(cleanup.firestore_client, "get_all", lambda refs: [])
    monkeypatch.setattr(
        cleanup, "artifact_mtime", lambda p: NOW - timedelta(days=ages[p])
    )
    artifacts = {"old": "i/old", "old__rev": "i/old__rev", "young": "i/young"}
    assert find_orphan_blobs(layout, artifacts, set(), NOW) == {"old": "i/old"}


def test_artifact_mtime_is_newest_object(monkeypatch):
    class _FS:
        def find(self, path, detail):
            assert detail
            return {
                f"{path}/a": {"mtime": NOW - timedelta(days=3)},
                f"{path}/b": {"mtime": NOW - timedelta(hours=1)},
            }

    monkeypatch.setattr(layouts, "get_gcsfs_client", lambda: _FS())
    assert layouts.artifact_mtime("bucket/x") == NOW - timedelta(hours=1)


def test_exports_layout_exempt_from_orphan_docs():
    exports = next(x for x in RESOURCE_LAYOUTS if x.name == "exports")
    assert exports.orphan_on_missing_domain is False
    others = [x for x in RESOURCE_LAYOUTS if x.name != "exports"]
    assert all(x.orphan_on_missing_domain for x in others)


def test_static_test_fixtures_protected_both_directions(monkeypatch):
    layout = RESOURCE_LAYOUTS[0]

    # A static-test GCS blob with no live doc must not be reaped. get_all returns
    # [] (no live docs), so if it weren't filtered it would come back as an
    # orphan — the empty result proves it was excluded before the re-check.
    monkeypatch.setattr(cleanup.firestore_client, "get_all", lambda refs: [])
    artifacts = {"static-test-blue-mtn": "b/static-test-blue-mtn"}
    assert find_orphan_blobs(layout, artifacts, set(), NOW) == {}

    # A static-test doc must not be reaped as an orphaned child (domain gone)...
    orphan = rec(
        doc_id="static-test-fixture",
        domain_id="gone",
        modified_on=NOW - timedelta(days=5),
    )
    assert find_orphan_docs([orphan], {"d1"}, NOW) == []

    # ...nor as TTL-expired, however old.
    ancient = rec(doc_id="static-test-fixture", modified_on=NOW - timedelta(days=999))
    assert find_expired([ancient], NOW, STD) == []


# --- batched reaping (accumulate, then bulk-delete) -----------------------


def test_reap_blob_accumulates_only_in_enforce():
    layout = RESOURCE_LAYOUTS[0]
    summary = cleanup.Summary()
    gcs: list[str] = []

    cleanup._reap_blob(
        layout, "b1", "grids/b1", dry_run=False, summary=summary, gcs_deletes=gcs
    )
    assert gcs == ["grids/b1"]
    assert summary.deleted["orphan_blob"] == 1

    # Dry-run logs but never accumulates a delete.
    cleanup._reap_blob(
        layout, "b2", "grids/b2", dry_run=True, summary=summary, gcs_deletes=gcs
    )
    assert gcs == ["grids/b1"]
    assert summary.dry_run["orphan_blob"] == 1


def test_delete_artifacts_batches_and_tolerates_missing(monkeypatch):
    calls = []

    class _FS:
        def rm(self, paths, recursive):
            calls.append(paths)
            names = paths if isinstance(paths, list) else [paths]
            if "missing" in names:  # simulate an already-gone path
                raise FileNotFoundError

    monkeypatch.setattr(layouts, "get_gcsfs_client", lambda: _FS())
    monkeypatch.setattr(layouts, "_RM_CHUNK", 2)  # force chunking

    layouts.delete_artifacts(["a", "b", "missing", "c"])

    assert ["a", "b"] in calls  # first chunk deleted as one batch
    # second chunk raised on "missing" -> retried per path so "c" still deletes
    assert "missing" in calls and "c" in calls


def test_delete_artifacts_empty_is_noop(monkeypatch):
    monkeypatch.setattr(
        layouts, "get_gcsfs_client", lambda: (_ for _ in ()).throw(AssertionError)
    )
    layouts.delete_artifacts([])  # must not touch GCS


# --- guest (anonymous-owner) expiry ---------------------------------------


class _FakeUser:
    def __init__(self, uid, provider_data):
        self.uid = uid
        self.provider_data = provider_data


class _FakeGetUsersResult:
    def __init__(self, users):
        self.users = users


def test_anonymous_owners_only_provider_less_known_users(monkeypatch):
    monkeypatch.setattr(
        cleanup.firebase_auth,
        "get_users",
        lambda ids: _FakeGetUsersResult(
            [_FakeUser("anon", []), _FakeUser("real", [object()])]
        ),
    )
    # "app-id" and "test-owner" are unknown to Auth -> not guests.
    result = cleanup.anonymous_owners(["anon", "real", "app-id", "test-owner", None])
    assert result == {"anon"}


def test_anonymous_owners_empty_skips_firebase(monkeypatch):
    monkeypatch.setattr(cleanup.firebase_auth, "get_users", lambda ids: 1 / 0)
    assert cleanup.anonymous_owners([None, ""]) == set()


def test_anonymous_owners_chunks_and_dedupes(monkeypatch):
    monkeypatch.setattr(cleanup, "_GET_USERS_CHUNK", 2)
    calls = []

    def fake_get_users(ids):
        calls.append(len(ids))
        return _FakeGetUsersResult([_FakeUser(i.uid, []) for i in ids])

    monkeypatch.setattr(cleanup.firebase_auth, "get_users", fake_get_users)
    assert cleanup.anonymous_owners(["a", "b", "c", "a"]) == {"a", "b", "c"}
    assert calls == [2, 1]


def test_anonymous_owners_probe_failure_is_soft(monkeypatch, caplog):
    # A probe failure must not fail the run: return empty so guest is skipped,
    # but emit a distinct, greppable WARNING naming the probable IAM cause so a
    # permanent silent skip is detectable during dry-run review.
    def boom(ids):
        raise RuntimeError("permission denied")

    monkeypatch.setattr(cleanup.firebase_auth, "get_users", boom)
    with caplog.at_level("WARNING", logger=cleanup.logger.name):
        assert cleanup.anonymous_owners(["a", "b"]) == set()

    probe_warnings = [
        r
        for r in caplog.records
        if r.levelname == "WARNING" and "GUEST PROBE FAILED" in r.getMessage()
    ]
    assert len(probe_warnings) == 1
    assert "get_users" in probe_warnings[0].getMessage()


def test_guest_expired_reaps_old_anonymous_only():
    old = rec(doc_id="1", owner_id="anon", created_on=NOW - timedelta(hours=25))
    fresh = rec(doc_id="2", owner_id="anon", created_on=NOW - timedelta(hours=1))
    real = rec(doc_id="3", owner_id="real", created_on=NOW - timedelta(days=99))
    assert cleanup.find_guest_expired([old, fresh, real], NOW, {"anon"}) == [old]


def test_guest_expired_keys_on_creation_not_modification():
    # Touching a resource must not extend its life.
    touched = rec(
        owner_id="anon", created_on=NOW - timedelta(hours=25), modified_on=NOW
    )
    assert cleanup.find_guest_expired([touched], NOW, {"anon"}) == [touched]


def test_guest_expired_ignores_ttl_floor():
    # 25 h is far under the 7-day TTL floor; the guest category reaps anyway.
    old = rec(owner_id="anon", created_on=NOW - timedelta(hours=25))
    assert cleanup.find_guest_expired([old], NOW, {"anon"}) == [old]


def test_guest_expired_spares_protected_and_unknown_age():
    static = rec(
        doc_id="static-test-x", owner_id="anon", created_on=NOW - timedelta(days=9)
    )
    no_age = rec(owner_id="anon", created_on=None)
    assert cleanup.find_guest_expired([static, no_age], NOW, {"anon"}) == []


def _reap_log_age(category, r, caplog):
    """The age=... token from a dry-run _reap_doc log line for one record."""
    caplog.clear()
    with caplog.at_level("INFO", logger=cleanup.logger.name):
        cleanup._reap_doc(
            "grids",
            r,
            None,
            NOW,
            category=category,
            dry_run=True,
            summary=cleanup.Summary(),
            gcs_deletes=[],
            doc_deletes=[],
        )
    msg = caplog.records[-1].getMessage()
    return next(tok for tok in msg.split() if tok.startswith("age="))


def test_reap_log_guest_age_uses_created_on(caplog):
    # Guest decisions key on created_on, so the vetting log must report the
    # created_on-based age — not the (misleading) modified_on age.
    r = rec(
        owner_id="anon",
        created_on=NOW - timedelta(days=10),
        modified_on=NOW - timedelta(days=1),
    )
    assert _reap_log_age("guest", r, caplog) == "age=10.0d"


def test_reap_log_nonguest_age_uses_modified_on(caplog):
    # Every other category still reports the modified_on age.
    r = rec(
        created_on=NOW - timedelta(days=10),
        modified_on=NOW - timedelta(days=1),
    )
    assert _reap_log_age("ttl", r, caplog) == "age=1.0d"


# --- expired test keys ----------------------------------------------------


def test_find_expired_test_keys_keeps_only_test_owners(monkeypatch):
    calls = {}

    class _Snap:
        def __init__(self, doc_id, owner_id):
            self.reference = doc_id
            self._data = {"owner_id": owner_id} if owner_id is not None else {}

        def to_dict(self):
            return self._data

    class _Query:
        def where(self, filter):
            calls["filter"] = (filter.field_path, filter.op_string, filter.value)
            return self

        def select(self, fields):
            calls["select"] = fields
            return self

        def stream(self):
            return [
                _Snap("k-test-owner", "test-owner"),
                _Snap("k-test-uuid", "test-0123abcd"),
                _Snap("k-user", "real-user"),
                _Snap("k-no-owner", None),
            ]

    monkeypatch.setattr(cleanup.firestore_client, "collection", lambda _c: _Query())

    assert cleanup.find_expired_test_keys(NOW) == ["k-test-owner", "k-test-uuid"]
    # Only expired keys are read, so a valid key (like the shared CI key) is
    # never a candidate.
    assert calls["filter"] == ("expires_on", "<", NOW)
    assert calls["select"] == ["owner_id"]


# --- workflows ------------------------------------------------------------


def _reap_workflows(monkeypatch, records, live_domains=frozenset()):
    """Run the workflow pass on ``records``. Returns its bulk deletes in order.

    Each workflow has two nodes. No Firestore call is made.
    """
    deletes = []
    monkeypatch.setattr(
        cleanup, "_existing_ids", lambda _c, ids: set(live_domains) & set(ids)
    )
    monkeypatch.setattr(
        cleanup,
        "_workflow_node_refs",
        lambda workflow_id: [f"{workflow_id}/n1", f"{workflow_id}/n2"],
    )
    monkeypatch.setattr(
        cleanup, "_bulk_delete_docs", lambda refs: deletes.append(list(refs))
    )
    summary = cleanup.Summary()
    cleanup.reap_workflows(records, set(live_domains), NOW, summary)
    return [
        [ref if isinstance(ref, str) else ref.id for ref in batch] for batch in deletes
    ], summary


def _workflow(**kw) -> Record:
    base = dict(
        collection="workflows-v2",
        doc_id="w1",
        domain_id="gone",
        status="draft",
        modified_on=NOW - timedelta(days=2),
        size_bytes=None,
    )
    return rec(**{**base, **kw})


def test_orphan_workflow_nodes_go_before_the_workflow(monkeypatch):
    # The other way round, a crash would leave nodes that no scan can find.
    deletes, summary = _reap_workflows(monkeypatch, [_workflow()])
    assert deletes == [["w1/n1", "w1/n2"], ["w1"]]
    assert summary.deleted["orphan_doc"] == 1


def test_workflows_that_must_stay(monkeypatch):
    records = [
        _workflow(doc_id="live", domain_id="d1"),
        _workflow(doc_id="recent", modified_on=NOW - timedelta(hours=1)),
        _workflow(doc_id="static-test-w"),
        # Workflows never expire, however old.
        _workflow(doc_id="old", domain_id="d1", modified_on=NOW - timedelta(days=999)),
    ]
    deletes, summary = _reap_workflows(monkeypatch, records, {"d1"})
    assert deletes == [[], []]
    assert not summary.deleted


def test_stale_test_workflow_is_reaped_once(monkeypatch):
    old = NOW - timedelta(days=TEST_TTL_DAYS + 1)
    records = [
        _workflow(doc_id="test-w", domain_id="d1", modified_on=old),
        # Both an orphan and a stale test workflow.
        _workflow(doc_id="w2", owner_id="test-owner", modified_on=old),
    ]
    deletes, summary = _reap_workflows(monkeypatch, records, {"d1"})
    assert sorted(deletes[1]) == ["test-w", "w2"]
    assert summary.deleted == {"orphan_doc": 1, "test_stale": 1}


def test_workflow_dry_run_deletes_nothing(monkeypatch):
    monkeypatch.setattr(cleanup, "ORPHAN_DOCS_DRY_RUN", True)
    deletes, summary = _reap_workflows(monkeypatch, [_workflow()])
    assert deletes == [[], []]
    assert summary.dry_run["orphan_doc"] == 1
