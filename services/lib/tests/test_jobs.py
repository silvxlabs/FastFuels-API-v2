"""Unit tests for lib.jobs."""

from types import SimpleNamespace

import pytest

from lib.jobs import retry_action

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
