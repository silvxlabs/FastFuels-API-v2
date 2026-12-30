"""Unit tests for api/resources/workflows/storage.py. No Firestore needed."""

import pytest
from api.resources.workflows.storage import node_changes

SENT = {
    "id": "a1",
    "name": "Trees",
    "group": "fuel.canopy",
    "method": "POST",
    "path": "/v2/domains/x/grids/resample",
    "body": {"seed": 1, "alignment": {"resolution": [2, 2.5]}, "month": None},
    "auto": True,
    "edges": [{"source_node_id": "b2", "field": "source_grid_id"}],
}
SAVED = {**SENT, "status": "completed", "resource_id": "r1", "modified_on": "today"}


class TestNodeChanges:
    def test_a_node_sent_again_has_no_changes(self):
        assert node_changes(SAVED, SENT) == {}

    @pytest.mark.parametrize(
        "changes",
        [
            {"name": "Tall trees"},
            {"auto": False},
            {"body": {}},
            {"edges": []},
            {"path": "/v2/domains/x/grids/uniform", "group": "topography"},
        ],
    )
    def test_only_the_fields_that_differ(self, changes):
        assert node_changes(SAVED, {**SENT, **changes}) == changes

    @pytest.mark.parametrize(
        "saved,sent",
        [
            ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
            # JavaScript reads 2.0 and writes 2.
            ({"a": [2.0]}, {"a": [2]}),
        ],
    )
    def test_the_same_json_is_not_a_change(self, saved, sent):
        assert node_changes({**SAVED, "body": saved}, {**SENT, "body": sent}) == {}

    @pytest.mark.parametrize(
        "saved,sent",
        [
            # Python says that 1 == True and 0 == False.
            ({"a": 1}, {"a": True}),
            ({"a": [{"b": False}]}, {"a": [{"b": 0}]}),
            ({"a": None}, {}),
            ({"a": [1, 2]}, {"a": [2, 1]}),
            ({"a": [1]}, {"a": [1, 1]}),
            ({"a": "1"}, {"a": 1}),
            ({"a": []}, {"a": {}}),
        ],
    )
    def test_other_json_is_a_change(self, saved, sent):
        changes = node_changes({**SAVED, "body": saved}, {**SENT, "body": sent})
        assert repr(changes) == repr({"body": sent})
