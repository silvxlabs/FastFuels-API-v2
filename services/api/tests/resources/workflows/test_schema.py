"""Unit tests for api/resources/workflows/schema.py. No server needed."""

import pytest
from api.resources.workflows.schema import (
    CreateWorkflowNode,
    CreateWorkflowNodeRequest,
    CreateWorkflowRequest,
    UpdateWorkflowNode,
    UpdateWorkflowNodeRequest,
    UpdateWorkflowRequest,
    WorkflowNodeGroup,
    WorkflowNodeStatus,
)
from api.schema import JobStatus
from pydantic import ValidationError

NODE = {"group": "fuel.canopy", "path": "/v2/domains/x/inventories/tree/chm"}


class TestCreateWorkflowRequest:
    def test_defaults(self):
        workflow = CreateWorkflowRequest()
        assert workflow.model_dump() == {
            "name": "",
            "description": "",
            "tags": [],
            "keep_old_results": False,
            "nodes": [],
        }

    def test_node_limit(self):
        assert len(CreateWorkflowRequest(nodes=[NODE] * 50).nodes) == 50
        with pytest.raises(ValidationError):
            CreateWorkflowRequest(nodes=[NODE] * 51)


class TestCreateWorkflowNode:
    def test_defaults(self):
        node = CreateWorkflowNode(**NODE)
        assert node.model_dump() == {
            "temp_id": None,
            "name": "",
            "group": "fuel.canopy",
            "method": "POST",
            "path": NODE["path"],
            "body": {},
            "auto": True,
            "edges": [],
        }

    def test_only_a_new_workflow_has_labels(self):
        assert "temp_id" not in CreateWorkflowNodeRequest.model_fields

    def test_groups(self):
        assert [g.value for g in WorkflowNodeGroup] == [
            "features",
            "fuel.surface",
            "fuel.canopy",
            "fuel_moisture",
            "topography",
            "output",
        ]

    @pytest.mark.parametrize(
        "field,value",
        [
            ("group", "weather"),
            ("method", "PATCH"),
            ("body", [1]),
            ("body", None),
            ("edges", [{"source_node_id": "a"}]),
            ("edges", [{"source_node_id": "a", "field": "f"}] * 101),
            ("name", "x" * 256),
        ],
    )
    def test_rejects(self, field, value):
        with pytest.raises(ValidationError) as exc:
            CreateWorkflowNode(**{**NODE, field: value})
        assert exc.value.errors()[0]["loc"][0] == field

    @pytest.mark.parametrize("field", ["group", "path"])
    def test_required(self, field):
        with pytest.raises(ValidationError):
            CreateWorkflowNode(**{k: v for k, v in NODE.items() if k != field})


class TestUpdateRequests:
    def test_method_cannot_change(self):
        assert "method" not in UpdateWorkflowNodeRequest.model_fields

    def test_a_null_inside_a_body_is_kept(self):
        """Routes drop fields that were not sent, never values of the body."""
        update = UpdateWorkflowNodeRequest(body={"a": None, "b": {"c": None}})
        assert update.model_dump(exclude_none=True) == {
            "body": {"a": None, "b": {"c": None}}
        }

    def test_all_fields_are_optional(self):
        assert UpdateWorkflowRequest().model_dump(exclude_none=True) == {}
        assert UpdateWorkflowNodeRequest().model_dump(exclude_none=True) == {}

    def test_a_node_in_the_list_is_a_create_node_with_an_id(self):
        new, kept = UpdateWorkflowRequest(nodes=[NODE, {**NODE, "id": "a1"}]).nodes
        assert new.model_dump() == {
            **CreateWorkflowNode(**NODE).model_dump(),
            "id": None,
        }
        assert kept.model_dump() == {**new.model_dump(), "id": "a1"}

    def test_node_limit(self):
        assert len(UpdateWorkflowRequest(nodes=[NODE] * 50).nodes) == 50
        with pytest.raises(ValidationError):
            UpdateWorkflowRequest(nodes=[NODE] * 51)

    def test_the_fields_of_the_server_are_dropped(self):
        """So a client can send back a node that it read."""
        node = UpdateWorkflowNode(**NODE, id="a1", status="completed", resource_id="r")
        assert node.model_dump().keys() == {"id", *CreateWorkflowNode.model_fields}


def test_node_status_extends_job_status():
    assert [s.value for s in WorkflowNodeStatus] == [
        "waiting",
        "paused",
        *[s.value for s in JobStatus],
    ]
