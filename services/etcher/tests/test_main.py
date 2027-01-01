"""Tests for features main orchestrator."""

from unittest.mock import MagicMock, patch

import pytest
from etcher.errors import CancelledException, ProcessingError


class MockRequest:
    def __init__(self, data, headers=None):
        self._json = data
        self.headers = headers or {}

    def get_json(self, silent=False):
        return self._json


@pytest.fixture
def mock_feature():
    return {
        "id": "test-feature-123",
        "domain_id": "test-domain-456",
        "type": "road",
        "source": {"product": "osm"},
        "status": "pending",
    }


@patch("etcher.main.feature_size")
@patch("etcher.main._load_domain")
@patch("etcher.main.dispatch_handler")
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_happy_path(
    mock_load,
    mock_status,
    mock_dispatch,
    mock_load_domain,
    mock_feature_size,
    mock_feature,
):
    from etcher.main import process_feature_request

    mock_load.return_value = mock_feature
    mock_load_domain.return_value = MagicMock()
    mock_dispatch.return_value = {
        "georeference": {"crs": "EPSG:32610", "bounds": [0, 0, 1000, 1000]},
        "attributions": [{"dataset": "OpenStreetMap"}],
    }
    mock_feature_size.return_value = 4096

    request = MockRequest({"id": "test-feature-123"})
    response, status_code = process_feature_request(request)

    assert status_code == 200
    assert response == "OK"
    mock_status.assert_any_call("test-feature-123", "running")
    # The feature's GeoParquet footprint is recorded on completion (#342).
    mock_feature_size.assert_called_once_with("test-domain-456", "test-feature-123")
    mock_status.assert_any_call(
        "test-feature-123",
        "completed",
        georeference={"crs": "EPSG:32610", "bounds": [0, 0, 1000, 1000]},
        size_bytes=4096,
        attributions=[{"dataset": "OpenStreetMap"}],
        release=None,
    )


@patch("etcher.main.feature_size")
@patch("etcher.main._load_domain")
@patch("etcher.main.dispatch_handler")
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_happy_path_passes_release(
    mock_load,
    mock_status,
    mock_dispatch,
    mock_load_domain,
    mock_feature_size,
    mock_feature,
):
    """A handler-returned release is recorded on completion."""
    from etcher.main import process_feature_request

    mock_load.return_value = mock_feature
    mock_load_domain.return_value = MagicMock()
    mock_dispatch.return_value = {
        "georeference": {"crs": "EPSG:32610", "bounds": [0, 0, 1000, 1000]},
        "attributions": [],
        "release": "2026-10-21.0",
    }
    mock_feature_size.return_value = 4096

    process_feature_request(MockRequest({"id": "test-feature-123"}))

    completed = [c for c in mock_status.call_args_list if c.args[1] == "completed"]
    assert completed[0].kwargs["release"] == "2026-10-21.0"


def test_missing_id():
    from etcher.main import process_feature_request

    request = MockRequest({})
    response, status_code = process_feature_request(request)
    assert status_code == 400


def test_missing_body():
    from etcher.main import process_feature_request

    request = MockRequest(None)
    response, status_code = process_feature_request(request)
    assert status_code == 400


@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_retry_of_running_feature_marks_it_failed(mock_load, mock_status):
    """A retry against a "running" feature means the previous attempt died."""
    from etcher.main import process_feature_request

    mock_load.return_value = {"status": "running", "domain_id": "d"}
    request = MockRequest(
        {"id": "test-123"},
        headers={"X-CloudTasks-TaskRetryCount": "1"},
    )
    response, status_code = process_feature_request(request)

    assert status_code == 200
    mock_status.assert_called_once()
    call_args = mock_status.call_args
    assert call_args[0][1] == "failed"
    assert call_args[1]["error"]["code"] == "UNEXPECTED_FAILURE"


@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_retry_of_pending_feature_is_processed(mock_load, mock_status):
    """A retry against a "pending" feature never ran (Cloud Run rejected the
    first dispatch before any container started, #664) and must be processed."""
    from etcher.main import process_feature_request

    mock_load.return_value = {"status": "pending", "domain_id": "d"}
    # Cancel at the "running" transition so the test stops before the handler
    # pipeline, which is covered elsewhere.
    mock_status.side_effect = CancelledException("stop here")
    request = MockRequest(
        {"id": "test-123"},
        headers={"X-CloudTasks-TaskRetryCount": "1"},
    )
    response, status_code = process_feature_request(request)

    assert status_code == 200
    mock_status.assert_called_once_with("test-123", "running")


@pytest.mark.parametrize("terminal", ["completed", "failed"])
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_retry_of_finished_feature_is_left_alone(mock_load, mock_status, terminal):
    """A retry against a terminal feature means the previous attempt finished
    but its response was lost; the recorded outcome must survive."""
    from etcher.main import process_feature_request

    mock_load.return_value = {"status": terminal, "domain_id": "d"}
    request = MockRequest(
        {"id": "test-123"},
        headers={"X-CloudTasks-TaskRetryCount": "1"},
    )
    response, status_code = process_feature_request(request)

    assert status_code == 200
    mock_status.assert_not_called()


@patch("etcher.main.load_feature")
def test_feature_not_found(mock_load):
    from etcher.main import process_feature_request

    from lib.firestore import DocumentNotFoundError

    mock_load.side_effect = DocumentNotFoundError("not found")

    request = MockRequest({"id": "test-123"})
    response, status_code = process_feature_request(request)

    assert status_code == 200


@patch("etcher.main._load_domain")
@patch("etcher.main.dispatch_handler")
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_processing_error(
    mock_load, mock_status, mock_dispatch, mock_load_domain, mock_feature
):
    from etcher.main import process_feature_request

    mock_load.return_value = mock_feature
    mock_load_domain.return_value = MagicMock()
    mock_dispatch.side_effect = ProcessingError(
        code="UNKNOWN_PRODUCT", message="Unknown product 'osm' for water features."
    )

    request = MockRequest({"id": "test-feature-123"})
    response, status_code = process_feature_request(request)

    assert status_code == 200
    # Should have called update_status with "failed"
    failed_calls = [c for c in mock_status.call_args_list if c[0][1] == "failed"]
    assert len(failed_calls) == 1


@patch("etcher.main.delete_features")
@patch("etcher.main._load_domain")
@patch("etcher.main.dispatch_handler")
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_cancelled_during_processing(
    mock_load, mock_status, mock_dispatch, mock_load_domain, mock_delete, mock_feature
):
    from etcher.main import process_feature_request

    mock_load.return_value = mock_feature
    mock_load_domain.return_value = MagicMock()
    mock_dispatch.side_effect = CancelledException("cancelled")

    request = MockRequest({"id": "test-feature-123"})
    response, status_code = process_feature_request(request)

    assert status_code == 200
    # Must assert with both domain_id and feature_id
    mock_delete.assert_called_once_with("test-domain-456", "test-feature-123")


@patch("etcher.main._load_domain")
@patch("etcher.main.dispatch_handler")
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_unexpected_error_records_failure(
    mock_load, mock_status, mock_dispatch, mock_load_domain, mock_feature
):
    """An unexpected error is recorded as failed immediately, not left to a
    retry that may not exist (#664)."""
    from etcher.main import process_feature_request

    mock_load.return_value = mock_feature
    mock_load_domain.return_value = MagicMock()
    mock_dispatch.side_effect = RuntimeError("unexpected")

    request = MockRequest({"id": "test-feature-123"})
    response, status_code = process_feature_request(request)

    assert status_code == 200
    assert mock_status.call_args[0] == ("test-feature-123", "failed")
    assert mock_status.call_args[1]["error"]["code"] == "UNEXPECTED_FAILURE"


@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_cancelled_before_processing(mock_load, mock_status, mock_feature):
    from etcher.main import process_feature_request

    mock_load.return_value = mock_feature
    mock_status.side_effect = CancelledException("cancelled")

    request = MockRequest({"id": "test-feature-123"})
    response, status_code = process_feature_request(request)

    assert status_code == 200


@patch("etcher.main.update_document")
def test_update_status_completed_writes_attributions(mock_update):
    from etcher.main import update_status

    attributions = [{"dataset": "OpenStreetMap"}]
    update_status("f-1", "completed", attributions=attributions)

    data = mock_update.call_args.args[2]
    assert data["status"] == "completed"
    assert data["attributions"] == attributions


@patch("etcher.main.update_document")
def test_update_status_completed_defaults_attributions_empty(mock_update):
    from etcher.main import update_status

    update_status("f-1", "completed")

    assert mock_update.call_args.args[2]["attributions"] == []


@patch("etcher.main.update_document")
def test_update_status_running_omits_attributions(mock_update):
    from etcher.main import update_status

    update_status("f-1", "running")

    assert "attributions" not in mock_update.call_args.args[2]


@patch("etcher.main.update_document")
def test_update_status_writes_release_as_nested_field(mock_update):
    """The release is a dotted-path update, so other source fields survive."""
    from etcher.main import update_status

    update_status("f-1", "completed", release="2026-10-21.0")

    data = mock_update.call_args.args[2]
    assert data["source.release"] == "2026-10-21.0"
    assert "source" not in data


@patch("etcher.main.update_document")
def test_update_status_without_release_leaves_source_alone(mock_update):
    from etcher.main import update_status

    update_status("f-1", "completed")

    data = mock_update.call_args.args[2]
    assert not any(key.startswith("source") for key in data)


@patch("etcher.main.signal_workflow")
@patch("etcher.main._load_domain")
@patch("etcher.main.dispatch_handler", side_effect=RuntimeError("boom"))
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_run_signals_workflow_after_final_status(
    mock_load, mock_status, _mock_dispatch, _mock_load_domain, mock_signal
):
    """A job of a workflow sends one signal, after it writes its final status."""
    from etcher.main import process_feature_request

    feature = {"status": "pending", "domain_id": "d", "workflow_id": "w1"}
    mock_load.return_value = feature
    events = []
    mock_status.side_effect = lambda _id, status, **_: events.append(status)
    mock_signal.side_effect = lambda _doc: events.append("signal")

    response, status_code = process_feature_request(MockRequest({"id": "test-123"}))

    assert status_code == 200
    assert events == ["running", "failed", "signal"]
    mock_signal.assert_called_once_with(feature)


@patch("etcher.main.signal_workflow")
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_retry_of_running_feature_signals_workflow(mock_load, mock_status, mock_signal):
    """The retry that marks a dead job failed also sends the signal."""
    from etcher.main import process_feature_request

    feature = {"status": "running", "domain_id": "d", "workflow_id": "w1"}
    mock_load.return_value = feature
    request = MockRequest(
        {"id": "test-123"},
        headers={"X-CloudTasks-TaskRetryCount": "1"},
    )
    response, status_code = process_feature_request(request)

    assert status_code == 200
    assert mock_status.call_args[0][:2] == ("test-123", "failed")
    mock_signal.assert_called_once_with(feature)


@patch("etcher.main.signal_workflow")
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_retry_of_finished_feature_signals_workflow(
    mock_load, mock_status, mock_signal
):
    """A retry of a finished job sends the signal again: the earlier attempt
    possibly failed to send it."""
    from etcher.main import process_feature_request

    feature = {"status": "completed", "domain_id": "d", "workflow_id": "w1"}
    mock_load.return_value = feature
    request = MockRequest(
        {"id": "test-123"},
        headers={"X-CloudTasks-TaskRetryCount": "1"},
    )
    response, status_code = process_feature_request(request)

    assert status_code == 200
    mock_status.assert_not_called()
    mock_signal.assert_called_once_with(feature)


@patch("etcher.main.signal_workflow", side_effect=ConnectionError("queue down"))
@patch("etcher.main.update_status")
@patch("etcher.main.load_feature")
def test_signal_error_escapes(mock_load, _mock_status, _mock_signal):
    """A signal that fails escapes as a 500, so Cloud Tasks delivers the job
    again."""
    from etcher.main import process_feature_request

    mock_load.return_value = {
        "status": "completed",
        "domain_id": "d",
        "workflow_id": "w1",
    }
    request = MockRequest(
        {"id": "test-123"},
        headers={"X-CloudTasks-TaskRetryCount": "1"},
    )
    with pytest.raises(ConnectionError):
        process_feature_request(request)
