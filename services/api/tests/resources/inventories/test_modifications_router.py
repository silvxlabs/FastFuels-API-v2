"""
Integration tests for the in-place inventory modifications endpoint.

Tests POST /domains/{domain_id}/inventories/{inventory_id}/modifications

The endpoint mutates the inventory **in place** (same ID): it queues the
submitted rules in ``pending_modifications``, re-assigns its ``checksum``, flips
status to ``pending``, and enqueues standgen to re-derive the data. The visible
``modifications`` ledger grows only on completion (standgen merges the pending
delta into the ledger atomically with status=completed), so the stored ledger
always equals the applied data. The read-validate-append runs in a Firestore
transaction so concurrent POSTs cannot drop a rule. These tests make real HTTP
requests and interact with Firestore.
"""

import threading
import uuid

import pytest
from api.resources.inventories.modifications.examples import (
    ALL_MODIFICATIONS_EXAMPLE_VALUES,
)
from api.resources.inventories.modifications.schema import ApplyModificationsRequest
from api.resources.inventories.schema import CHM_INVENTORY_COLUMNS

from lib.config import FEATURES_COLLECTION, INVENTORIES_COLLECTION
from tests.fixtures import make_feature_data, make_inventory_data


@pytest.fixture
def cleanup_inventories(firestore_client):
    """Collect inventory IDs created during a test; delete their Firestore docs
    on teardown."""
    created: list[str] = []
    yield created
    for inv_id in created:
        firestore_client.collection(INVENTORIES_COLLECTION).document(inv_id).delete()


@pytest.fixture
def source_inventory(firestore_client, domain_for_testing, cleanup_inventories):
    """A fresh completed inventory to modify in place.

    Function-scoped: the endpoint mutates this document (status -> pending), so
    each test gets its own. Carries a checksum and one existing modification so
    tests can assert the checksum changes and the existing ledger is left
    untouched (the new delta is queued, not appended to the ledger).
    """
    inv = make_inventory_data(
        domain_id=domain_for_testing["id"],
        name="Source Inventory for Modifications",
        status="completed",
        georeference={
            "crs": "EPSG:32611",
            "bounds": [500000.0, 5200000.0, 501000.0, 5201000.0],
        },
    )
    inv["checksum"] = uuid.uuid4().hex
    inv["modifications"] = [
        {
            "conditions": [{"attribute": "height", "operator": "gt", "value": 40.0}],
            "actions": [{"attribute": "height", "modifier": "multiply", "value": 0.9}],
        }
    ]
    firestore_client.collection(INVENTORIES_COLLECTION).document(inv["id"]).set(inv)
    cleanup_inventories.append(inv["id"])
    return inv


@pytest.fixture
def chm_inventory(firestore_client, domain_for_testing, cleanup_inventories):
    """A fresh completed CHM inventory: position and height, no dbh."""
    inv = make_inventory_data(
        domain_id=domain_for_testing["id"],
        name="CHM Inventory for Modifications",
        status="completed",
        columns=[c.model_dump() for c in CHM_INVENTORY_COLUMNS],
    )
    inv["checksum"] = uuid.uuid4().hex
    firestore_client.collection(INVENTORIES_COLLECTION).document(inv["id"]).set(inv)
    cleanup_inventories.append(inv["id"])
    return inv


@pytest.fixture(scope="session")
def pending_inventory(firestore_client, domain_for_testing):
    """A pending (not completed) inventory for status validation tests."""
    inv_data = make_inventory_data(
        domain_id=domain_for_testing["id"],
        name="Pending Inventory",
        status="pending",
    )
    doc_ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
        inv_data["id"]
    )
    doc_ref.set(inv_data)
    yield inv_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def completed_inventory_different_owner(firestore_client, domain_with_different_owner):
    """A completed inventory owned by a different user."""
    inv_data = make_inventory_data(
        domain_id=domain_with_different_owner["id"],
        owner_id="different-owner",
        name="Other Owner's Completed Inventory",
        status="completed",
        georeference={
            "crs": "EPSG:32611",
            "bounds": [500000.0, 5200000.0, 501000.0, 5201000.0],
        },
    )
    doc_ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
        inv_data["id"]
    )
    doc_ref.set(inv_data)
    yield inv_data
    doc_ref.delete()


MINIMAL_MODIFICATIONS_BODY = {
    "modifications": [
        {
            "conditions": {"attribute": "dbh", "operator": "lt", "value": 5.0},
            "actions": {"modifier": "remove"},
        }
    ],
}


class TestApplyModificationsInPlace:
    """POST /domains/{domain_id}/inventories/{inventory_id}/modifications."""

    def route(self, domain_id, inventory_id):
        return f"/domains/{domain_id}/inventories/{inventory_id}/modifications"

    def test_applies_in_place_same_id(
        self, client, domain_for_testing, source_inventory, firestore_client
    ):
        """Mutates the same inventory: same ID, status pending, checksum
        changes, and the delta is queued in pending_modifications while the
        visible ledger is left untouched (it grows only on completion)."""
        source_id = source_inventory["id"]
        response = client.post(
            self.route(domain_for_testing["id"], source_id),
            json=MINIMAL_MODIFICATIONS_BODY,
        )

        assert response.status_code == 200, response.json()
        data = response.json()

        # Same inventory — not a new resource.
        assert data["id"] == source_id
        assert data["domain_id"] == domain_for_testing["id"]
        assert data["status"] == "pending"
        assert data["error"] is None

        # Ledger == applied data: the submitted rule is queued, not yet part of
        # the visible modifications list, so the existing ledger is unchanged.
        assert len(data["modifications"]) == 1
        assert data["modifications"][0]["conditions"][0]["attribute"] == "height"

        # checksum is re-assigned so derivatives become detectably stale.
        assert data["checksum"] != source_inventory["checksum"]

        # The source is unchanged (still the root pim source, not "modifications").
        assert data["source"]["name"] == source_inventory["source"]["name"]

        # Firestore: only the new delta is queued for standgen to apply; the
        # ledger still holds just the pre-existing rule. The job is in flight (a
        # real standgen task was enqueued), so its status may have advanced past
        # pending — but it cannot be completed (these test docs have no backing
        # parquet), so the queue is never cleared/merged here.
        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_id)
            .get()
            .to_dict()
        )
        assert doc["status"] != "completed"
        assert len(doc["pending_modifications"]) == 1
        assert doc["pending_modifications"][0]["conditions"][0]["attribute"] == "dbh"
        assert len(doc["modifications"]) == 1

    def test_response_excludes_owner_id(
        self, client, domain_for_testing, source_inventory
    ):
        """Response should not expose the owner_id field."""
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=MINIMAL_MODIFICATIONS_BODY,
        )
        assert response.status_code == 200
        assert "owner_id" not in response.json()

    def test_preserves_columns_and_georeference(
        self, client, domain_for_testing, source_inventory
    ):
        """In-place edit keeps the inventory's columns and georeference."""
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=MINIMAL_MODIFICATIONS_BODY,
        )
        assert response.status_code == 200
        data = response.json()
        expected_columns = [
            {**col, "summary": None} for col in source_inventory["columns"]
        ]
        assert data["columns"] == expected_columns
        assert data["georeference"] == source_inventory["georeference"]

    def test_queues_multiple_modifications(
        self, client, domain_for_testing, source_inventory, firestore_client
    ):
        """Multiple rules in one request are all queued in the delta; the
        visible ledger stays at its pre-existing size until completion."""
        body = {
            "modifications": [
                {
                    "conditions": {"attribute": "dbh", "operator": "lt", "value": 2.54},
                    "actions": {"modifier": "remove"},
                },
                {
                    "conditions": {
                        "attribute": "height",
                        "operator": "gt",
                        "value": 50,
                    },
                    "actions": {
                        "attribute": "height",
                        "modifier": "multiply",
                        "value": 0.9,
                    },
                },
            ]
        }
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=body,
        )
        assert response.status_code == 200
        # Ledger unchanged (1 pre-existing rule); both submitted rules queued.
        assert len(response.json()["modifications"]) == 1
        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_inventory["id"])
            .get()
            .to_dict()
        )
        assert len(doc["pending_modifications"]) == 2

    def test_unit_conversion_preserved(
        self, client, domain_for_testing, source_inventory, firestore_client
    ):
        """A unit field on a condition round-trips into the queued delta."""
        body = {
            "modifications": [
                {
                    "conditions": {
                        "attribute": "dbh",
                        "operator": "lt",
                        "value": 1.0,
                        "unit": "in",
                    },
                    "actions": {"modifier": "remove"},
                }
            ]
        }
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=body,
        )
        assert response.status_code == 200
        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_inventory["id"])
            .get()
            .to_dict()
        )
        assert doc["pending_modifications"][-1]["conditions"][0]["unit"] == "in"

    def test_expression_condition_accepted(
        self, client, domain_for_testing, source_inventory
    ):
        """Expression conditions are accepted."""
        body = {
            "modifications": [
                {
                    "conditions": {"expression": "height - crown_base_height < 1.0"},
                    "actions": {"modifier": "remove"},
                }
            ]
        }
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=body,
        )
        assert response.status_code == 200

    # Error cases

    def test_nonexistent_inventory_returns_404(self, client, domain_for_testing):
        response = client.post(
            self.route(domain_for_testing["id"], "00000000000000000000000000000000"),
            json=MINIMAL_MODIFICATIONS_BODY,
        )
        assert response.status_code == 404

    def test_inventory_not_completed_returns_422(
        self, client, domain_for_testing, pending_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"], pending_inventory["id"]),
            json=MINIMAL_MODIFICATIONS_BODY,
        )
        assert response.status_code == 422

    @pytest.mark.parametrize(
        "rule",
        [
            {
                "conditions": {"attribute": "dbh", "operator": "ne", "value": 90},
                "actions": {"modifier": "remove"},
            },
            {
                "conditions": {"expression": "dbh < 5 and height < 2"},
                "actions": {"modifier": "remove"},
            },
            {
                "conditions": [],
                "actions": {"attribute": "dbh", "modifier": "multiply", "value": 2},
            },
        ],
        ids=["attribute", "expression", "arithmetic_action"],
    )
    def test_missing_column_returns_422_and_queues_nothing(
        self, client, firestore_client, domain_for_testing, chm_inventory, rule
    ):
        """A queued rule that cannot run would fail every later edit, so the
        inventory must be left as it was (#320)."""
        response = client.post(
            self.route(domain_for_testing["id"], chm_inventory["id"]),
            json={"modifications": [rule]},
        )
        assert response.status_code == 422
        assert "`dbh`" in response.json()["detail"]

        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(chm_inventory["id"])
            .get()
            .to_dict()
        )
        assert doc["status"] == "completed"
        assert doc["checksum"] == chm_inventory["checksum"]
        assert not doc.get("pending_modifications")

    def test_column_set_by_an_earlier_rule_is_accepted(
        self, client, domain_for_testing, chm_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"], chm_inventory["id"]),
            json={
                "modifications": [
                    {
                        "conditions": [],
                        "actions": {
                            "attribute": "dbh",
                            "modifier": "replace",
                            "value": 20.0,
                        },
                    },
                    *MINIMAL_MODIFICATIONS_BODY["modifications"],
                ]
            },
        )
        assert response.status_code == 200, response.json()

    def test_retry_can_read_a_column_that_a_queued_rule_sets(
        self, client, firestore_client, domain_for_testing, chm_inventory
    ):
        """The queued rules of a failed edit run before the new ones."""
        ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
            chm_inventory["id"]
        )
        set_height, set_dbh = (
            {
                "conditions": [],
                "actions": [{"attribute": a, "modifier": "replace", "value": 20.0}],
            }
            for a in ("height", "dbh")
        )
        route = self.route(domain_for_testing["id"], chm_inventory["id"])

        ref.update({"status": "failed", "pending_modifications": [set_height]})
        response = client.post(route, json=MINIMAL_MODIFICATIONS_BODY)
        assert response.status_code == 422
        assert "`dbh`" in response.json()["detail"]

        ref.update({"pending_modifications": [set_dbh]})
        response = client.post(route, json=MINIMAL_MODIFICATIONS_BODY)
        assert response.status_code == 200, response.json()

    def test_busy_inventory_reports_its_status(
        self, client, firestore_client, domain_for_testing, chm_inventory
    ):
        """The status is the reason, not the column that is missing until the
        running job ends."""
        firestore_client.collection(INVENTORIES_COLLECTION).document(
            chm_inventory["id"]
        ).update({"status": "running"})
        response = client.post(
            self.route(domain_for_testing["id"], chm_inventory["id"]),
            json=MINIMAL_MODIFICATIONS_BODY,
        )
        assert response.status_code == 422
        assert "status is 'running'" in response.json()["detail"]

    def test_retry_post_on_failed_inventory_with_pending_appends(
        self, client, firestore_client, domain_for_testing, cleanup_inventories
    ):
        """A failed in-place modification is not dead-ended: another POST is
        accepted and its delta joins the retained queue."""
        inv = make_inventory_data(
            domain_id=domain_for_testing["id"],
            name="Failed modify",
            status="failed",
            georeference={
                "crs": "EPSG:32611",
                "bounds": [500000.0, 5200000.0, 501000.0, 5201000.0],
            },
        )
        inv["checksum"] = uuid.uuid4().hex
        inv["pending_modifications"] = [
            {
                "conditions": [{"attribute": "dbh", "operator": "lt", "value": 5.0}],
                "actions": [{"modifier": "remove"}],
            }
        ]
        firestore_client.collection(INVENTORIES_COLLECTION).document(inv["id"]).set(inv)
        cleanup_inventories.append(inv["id"])

        response = client.post(
            self.route(domain_for_testing["id"], inv["id"]),
            json=MINIMAL_MODIFICATIONS_BODY,
        )
        assert response.status_code == 200, response.json()
        data = response.json()
        assert data["status"] == "pending"
        assert data["error"] is None

        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(inv["id"])
            .get()
            .to_dict()
        )
        assert len(doc["pending_modifications"]) == 2

    def test_failed_inventory_without_pending_returns_422(
        self, client, firestore_client, domain_for_testing, cleanup_inventories
    ):
        """A failed initial build has no queued delta to retry — not retryable
        here, so a fresh modification is rejected until the build succeeds."""
        inv = make_inventory_data(
            domain_id=domain_for_testing["id"],
            name="Failed build",
            status="failed",
        )
        firestore_client.collection(INVENTORIES_COLLECTION).document(inv["id"]).set(inv)
        cleanup_inventories.append(inv["id"])

        response = client.post(
            self.route(domain_for_testing["id"], inv["id"]),
            json=MINIMAL_MODIFICATIONS_BODY,
        )
        assert response.status_code == 422

    def test_concurrent_posts_exactly_one_wins(
        self, client, firestore_client, domain_for_testing, source_inventory
    ):
        """Two racing POSTs cannot drop a rule: the transactional append lets
        exactly one through; the loser sees the pending status and is
        rejected."""
        results = []

        def _post():
            r = client.post(
                self.route(domain_for_testing["id"], source_inventory["id"]),
                json=MINIMAL_MODIFICATIONS_BODY,
            )
            results.append(r.status_code)

        threads = [threading.Thread(target=_post) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sorted(results) == [200, 422], results
        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_inventory["id"])
            .get()
            .to_dict()
        )
        assert len(doc["pending_modifications"]) == 1

    def test_wrong_owner_returns_404(
        self, client, domain_with_different_owner, completed_inventory_different_owner
    ):
        response = client.post(
            self.route(
                domain_with_different_owner["id"],
                completed_inventory_different_owner["id"],
            ),
            json=MINIMAL_MODIFICATIONS_BODY,
        )
        assert response.status_code == 404

    def test_invalid_domain_returns_404(self, client):
        response = client.post(
            self.route(
                "00000000000000000000000000000000",
                "00000000000000000000000000000000",
            ),
            json=MINIMAL_MODIFICATIONS_BODY,
        )
        assert response.status_code == 404

    def test_empty_modifications_returns_422(
        self, client, domain_for_testing, source_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json={"modifications": []},
        )
        assert response.status_code == 422

    def test_empty_conditions_accepted_whole_inventory(
        self, client, domain_for_testing, source_inventory, firestore_client
    ):
        """A rule with no conditions is accepted (previously 422) and queued —
        it applies to the whole inventory."""
        source_id = source_inventory["id"]
        response = client.post(
            self.route(domain_for_testing["id"], source_id),
            json={
                "modifications": [
                    {
                        "conditions": [],
                        "actions": {
                            "attribute": "height",
                            "modifier": "multiply",
                            "value": 0.9,
                        },
                    }
                ]
            },
        )
        assert response.status_code == 200, response.json()
        assert response.json()["status"] == "pending"

        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_id)
            .get()
            .to_dict()
        )
        assert doc["pending_modifications"][-1]["conditions"] == []

    def test_invalid_operator_for_species_returns_422(
        self, client, domain_for_testing, source_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json={
                "modifications": [
                    {
                        "conditions": {
                            "attribute": "fia_species_code",
                            "operator": "gt",
                            "value": 100,
                        },
                        "actions": {"modifier": "remove"},
                    }
                ]
            },
        )
        assert response.status_code == 422

    @pytest.mark.parametrize(
        "condition, message",
        [
            (
                {"attribute": "fia_species_code", "operator": "ne", "value": "122"},
                "valid number",
            ),
            (
                {"attribute": "fia_species_code", "operator": "ne", "value": ["122"]},
                "valid number",
            ),
            ({"expression": 'dbh != "20"'}, "must be numbers"),
        ],
        ids=["text", "text_in_list", "text_in_expression"],
    )
    def test_text_in_a_condition_returns_422(
        self,
        client,
        domain_for_testing,
        source_inventory,
        firestore_client,
        condition,
        message,
    ):
        """Text is rejected and nothing is queued: a number is never equal to
        text, so the rule would remove every tree (#882)."""
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json={
                "modifications": [
                    {"conditions": condition, "actions": {"modifier": "remove"}}
                ]
            },
        )
        assert response.status_code == 422
        messages = [error["msg"] for error in response.json()["detail"]]
        assert any(message in m for m in messages), messages

        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_inventory["id"])
            .get()
            .to_dict()
        )
        assert doc["status"] == "completed"
        assert "pending_modifications" not in doc

    def test_incompatible_unit_returns_422(
        self, client, domain_for_testing, source_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json={
                "modifications": [
                    {
                        "conditions": {
                            "attribute": "dbh",
                            "operator": "lt",
                            "value": 5.0,
                            "unit": "kg",
                        },
                        "actions": {"modifier": "remove"},
                    }
                ]
            },
        )
        assert response.status_code == 422

    def test_invalid_expression_returns_422(
        self, client, domain_for_testing, source_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json={
                "modifications": [
                    {
                        "conditions": {"expression": "abs(dbh) < 5"},
                        "actions": {"modifier": "remove"},
                    }
                ]
            },
        )
        assert response.status_code == 422

    def test_divide_by_zero_returns_422(
        self, client, domain_for_testing, source_inventory
    ):
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json={
                "modifications": [
                    {
                        "conditions": {
                            "attribute": "height",
                            "operator": "gt",
                            "value": 0,
                        },
                        "actions": {
                            "attribute": "height",
                            "modifier": "divide",
                            "value": 0,
                        },
                    }
                ]
            },
        )
        assert response.status_code == 422

    @pytest.mark.parametrize("modifier", ["add", "subtract", "multiply", "divide"])
    def test_math_on_species_code_returns_422_and_queues_nothing(
        self, client, domain_for_testing, source_inventory, firestore_client, modifier
    ):
        """A queued rule that cannot run would fail every later edit (#883)."""
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json={
                "modifications": [
                    {
                        "actions": {
                            "attribute": "fia_species_code",
                            "modifier": modifier,
                            "value": 2,
                        },
                    }
                ]
            },
        )
        assert response.status_code == 422
        assert "Use 'replace' to set a new code" in response.text

        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_inventory["id"])
            .get()
            .to_dict()
        )
        assert doc["status"] == "completed"
        assert not doc.get("pending_modifications")

    def test_replace_species_code_is_queued(
        self, client, domain_for_testing, source_inventory, firestore_client
    ):
        action = {"attribute": "fia_species_code", "modifier": "replace", "value": 202}
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json={"modifications": [{"actions": action}]},
        )
        assert response.status_code == 200, response.json()

        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_inventory["id"])
            .get()
            .to_dict()
        )
        assert doc["pending_modifications"][-1]["actions"] == [{**action, "unit": None}]

    def test_live_fuel_moisture_needs_a_value_first(
        self, client, domain_for_testing, source_inventory, firestore_client
    ):
        """A rule can test the column only after another rule sets it (#870)."""
        route = self.route(domain_for_testing["id"], source_inventory["id"])
        doc_ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
            source_inventory["id"]
        )
        set_dry = {
            "conditions": {
                "attribute": "fia_species_code",
                "operator": "eq",
                "value": 122,
            },
            "actions": {
                "attribute": "live_fuel_moisture",
                "modifier": "replace",
                "value": 80,
            },
        }
        remove_dry = {
            "conditions": {
                "attribute": "live_fuel_moisture",
                "operator": "lt",
                "value": 90,
            },
            "actions": {"modifier": "remove"},
        }

        response = client.post(route, json={"modifications": [remove_dry, set_dry]})
        assert response.status_code == 422
        assert "`live_fuel_moisture`" in response.json()["detail"]
        doc = doc_ref.get().to_dict()
        assert doc["status"] == "completed"
        assert not doc.get("pending_modifications")

        response = client.post(route, json={"modifications": [set_dry, remove_dry]})
        assert response.status_code == 200, response.json()
        assert len(doc_ref.get().to_dict()["pending_modifications"]) == 2

    @pytest.mark.parametrize(
        "action",
        [
            {"modifier": "replace", "value": 0.9},
            {"modifier": "replace", "value": 1001},
            {"modifier": "multiply", "value": 0.9},
        ],
        ids=["fraction", "too_high", "multiply"],
    )
    def test_invalid_live_fuel_moisture_returns_422_and_queues_nothing(
        self, client, domain_for_testing, source_inventory, firestore_client, action
    ):
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json={
                "modifications": [
                    {"actions": {"attribute": "live_fuel_moisture", **action}}
                ]
            },
        )
        assert response.status_code == 422
        assert "live_fuel_moisture" in response.text

        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_inventory["id"])
            .get()
            .to_dict()
        )
        assert doc["status"] == "completed"
        assert not doc.get("pending_modifications")


# Feature-based spatial conditions (issue #276 — end-to-end through the
# in-place modifications endpoint).


@pytest.fixture(scope="session")
def completed_feature(firestore_client, domain_for_testing):
    data = make_feature_data(domain_id=domain_for_testing["id"], status="completed")
    ref = firestore_client.collection(FEATURES_COLLECTION).document(data["id"])
    ref.set(data)
    yield data
    ref.delete()


@pytest.fixture(scope="session")
def pending_feature(firestore_client, domain_for_testing):
    data = make_feature_data(domain_id=domain_for_testing["id"], status="pending")
    ref = firestore_client.collection(FEATURES_COLLECTION).document(data["id"])
    ref.set(data)
    yield data
    ref.delete()


@pytest.fixture(scope="session")
def feature_in_different_domain(firestore_client, second_domain):
    data = make_feature_data(domain_id=second_domain["id"], status="completed")
    ref = firestore_client.collection(FEATURES_COLLECTION).document(data["id"])
    ref.set(data)
    yield data
    ref.delete()


class TestFeatureConditions:
    """Feature-source spatial conditions are validated at request time (#276/#282)."""

    def route(self, domain_id, inventory_id):
        return f"/domains/{domain_id}/inventories/{inventory_id}/modifications"

    def _body(self, feature_id):
        return {
            "modifications": [
                {
                    "conditions": [
                        {
                            "source": "feature",
                            "operator": "within",
                            "feature_id": feature_id,
                            "buffer_m": 3,
                        }
                    ],
                    "actions": [{"modifier": "remove"}],
                }
            ]
        }

    def test_unknown_feature_id_returns_422(
        self, client, domain_for_testing, source_inventory
    ):
        unknown = "00000000000000000000000000000000"
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=self._body(unknown),
        )
        assert response.status_code == 422
        assert unknown in response.json()["detail"]

    def test_feature_in_different_domain_returns_422(
        self, client, domain_for_testing, source_inventory, feature_in_different_domain
    ):
        feature_id = feature_in_different_domain["id"]
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=self._body(feature_id),
        )
        assert response.status_code == 422
        assert feature_id in response.json()["detail"]

    def test_pending_feature_returns_422(
        self, client, domain_for_testing, source_inventory, pending_feature
    ):
        feature_id = pending_feature["id"]
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=self._body(feature_id),
        )
        assert response.status_code == 422
        assert feature_id in response.json()["detail"]

    def test_completed_feature_succeeds(
        self,
        client,
        domain_for_testing,
        source_inventory,
        completed_feature,
        firestore_client,
    ):
        feature_id = completed_feature["id"]
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=self._body(feature_id),
        )
        assert response.status_code == 200, response.json()
        doc = (
            firestore_client.collection(INVENTORIES_COLLECTION)
            .document(source_inventory["id"])
            .get()
            .to_dict()
        )
        condition = doc["pending_modifications"][-1]["conditions"][0]
        assert condition["feature_id"] == feature_id


REMOVE_BY_TREE_ID_BODY = {
    "modifications": [
        {
            "conditions": {"attribute": "tree_id", "operator": "eq", "value": [1, 5]},
            "actions": {"modifier": "remove"},
        }
    ],
}


class TestTreeIdConditions:
    """Modifications select trees by tree_id (#611)."""

    def route(self, domain_id, inventory_id):
        return f"/domains/{domain_id}/inventories/{inventory_id}/modifications"

    def test_tree_id_condition_accepted(
        self, client, domain_for_testing, source_inventory, firestore_client
    ):
        ref = firestore_client.collection(INVENTORIES_COLLECTION).document(
            source_inventory["id"]
        )
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]),
            json=REMOVE_BY_TREE_ID_BODY,
        )
        assert response.status_code == 200, response.json()
        condition = ref.get().to_dict()["pending_modifications"][-1]["conditions"][0]
        assert condition == {
            "attribute": "tree_id",
            "operator": "eq",
            "value": [1, 5],
            "unit": None,
        }

    def test_action_on_tree_id_rejected(
        self, client, domain_for_testing, source_inventory
    ):
        body = {
            "modifications": [
                {
                    "conditions": [],
                    "actions": {
                        "attribute": "tree_id",
                        "modifier": "replace",
                        "value": 0,
                    },
                }
            ],
        }
        response = client.post(
            self.route(domain_for_testing["id"], source_inventory["id"]), json=body
        )
        assert response.status_code == 422


class TestOpenApiExamples:
    """Every OpenAPI example body round-trips through ApplyModificationsRequest
    (issue #276, item 2)."""

    @pytest.mark.parametrize(
        "example", ALL_MODIFICATIONS_EXAMPLE_VALUES, ids=lambda e: e[0]
    )
    def test_example_validates(self, example):
        _name, value = example
        request = ApplyModificationsRequest(**value)
        assert len(request.modifications) >= 1
