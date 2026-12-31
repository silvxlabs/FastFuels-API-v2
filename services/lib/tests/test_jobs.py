"""Unit tests for lib.jobs."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.api_core.exceptions import ServiceUnavailable
from google.cloud import tasks_v2

from lib import jobs
from lib.config import GCP_PROJECT, GCP_REGION, WORKFLOWS_QUEUE
from lib.jobs import retry_action, signal_workflow

STATUSES = ["pending", "running", "completed", "failed", None, "unknown"]


def _request(retry_count: str | None = None) -> SimpleNamespace:
    """A request with only the headers that retry_action reads."""
    if retry_count is None:
        return SimpleNamespace(headers={})
    return SimpleNamespace(headers={"X-CloudTasks-TaskRetryCount": retry_count})


@pytest.mark.parametrize("status", STATUSES)
@pytest.mark.parametrize("retry_count", [None, "0"])
def test_first_delivery_runs_whatever_the_status(retry_count, status):
    assert retry_action(_request(retry_count), status) == "run"


@pytest.mark.parametrize("retry_count", ["1", "5"])
@pytest.mark.parametrize(
    ("status", "action"),
    [
        ("pending", "run"),
        ("running", "fail"),
        ("completed", "skip"),
        ("failed", "skip"),
        (None, "run"),
        ("unknown", "run"),
    ],
)
def test_retry_follows_the_status(retry_count, status, action):
    assert retry_action(_request(retry_count), status) == action


@pytest.fixture
def tasks_client(monkeypatch):
    """A mocked Cloud Tasks client class. No test here calls Cloud Tasks."""
    monkeypatch.setattr(jobs, "API_URL", "https://api.example.com")
    queue_path = tasks_v2.CloudTasksClient.queue_path
    with patch.object(tasks_v2, "CloudTasksClient") as client_class:
        client = client_class.return_value.__enter__.return_value
        client.queue_path.side_effect = queue_path
        yield client_class


def _client(client_class: MagicMock) -> MagicMock:
    return client_class.return_value.__enter__.return_value


@pytest.mark.parametrize(
    "result", [{}, {"id": "abc"}, {"workflow_id": None}, {"workflow_id": ""}]
)
def test_signal_does_nothing_without_a_workflow_id(tasks_client, result):
    signal_workflow(result)

    tasks_client.assert_not_called()


def test_signal_adds_one_task_for_a_workflow(tasks_client):
    signal_workflow({"id": "abc", "workflow_id": "wf123"})

    tasks_client.assert_called_once_with()
    _client(tasks_client).create_task.assert_called_once()
    kwargs = _client(tasks_client).create_task.call_args.kwargs
    assert kwargs["parent"] == (
        f"projects/{GCP_PROJECT}/locations/{GCP_REGION}/queues/{WORKFLOWS_QUEUE}"
    )
    task = kwargs["task"]
    assert task.http_request.http_method == tasks_v2.HttpMethod.POST
    assert task.http_request.url == (
        "https://api.example.com/v2/workflows/wf123/advance"
    )
    assert task.http_request.body == b""
    # Cloud Tasks picks the name, so a later signal is never dropped as a copy.
    assert task.name == ""


def test_signal_strips_a_trailing_slash_from_the_api_url(tasks_client, monkeypatch):
    monkeypatch.setattr(jobs, "API_URL", "https://api.example.com/")

    signal_workflow({"workflow_id": "wf123"})

    task = _client(tasks_client).create_task.call_args.kwargs["task"]
    assert task.http_request.url == (
        "https://api.example.com/v2/workflows/wf123/advance"
    )


def test_signal_lets_a_cloud_tasks_error_out(tasks_client):
    _client(tasks_client).create_task.side_effect = ServiceUnavailable("down")

    with pytest.raises(ServiceUnavailable):
        signal_workflow({"workflow_id": "wf123"})


@pytest.mark.parametrize("api_url", ["", "/"])
def test_signal_needs_an_api_url(tasks_client, monkeypatch, api_url):
    monkeypatch.setattr(jobs, "API_URL", api_url)

    with pytest.raises(RuntimeError, match="API_URL"):
        signal_workflow({"workflow_id": "wf123"})

    tasks_client.assert_not_called()


def test_signal_ignores_the_api_url_without_a_workflow_id(tasks_client, monkeypatch):
    monkeypatch.setattr(jobs, "API_URL", "")

    signal_workflow({"id": "abc"})

    tasks_client.assert_not_called()
