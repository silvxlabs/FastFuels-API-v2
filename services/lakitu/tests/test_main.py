"""
Unit tests for lakitu.main, the Cloud Tasks entry point.

Everything below the entry point is mocked at the ``lakitu.main`` namespace, so
these exercise the request handling, status transitions, and the exception
ladder without touching Firestore, GCS, or the network.
"""

from unittest.mock import patch

import pytest
from lakitu.main import process_point_cloud_request

from lib.errors import CancelledException, ProcessingError
from lib.firestore import DocumentNotFoundError


class MockRequest:
    def __init__(self, data, headers=None):
        self._json = data
        self.headers = headers or {}

    def get_json(self, silent=False):
        return self._json


@pytest.fixture
def point_cloud():
    return {
        "id": "pc-1",
        "domain_id": "domain-1",
        "type": "als",
        "status": "pending",
        "source": {"name": "3dep"},
    }


@pytest.fixture
def handler_result():
    return {
        "size_bytes": 4096,
        "georeference": {
            "crs": "EPSG:32612",
            "bounds": [0, 0, 0, 1, 1, 1],
        },
        "summary": {"point_count": 10, "point_classes": [2], "density": 1.0},
        "source_extra": {"datasets": ["ACQ"], "coverage_fraction": 1.0},
    }


class TestRequestHandling:
    """Tests for the request envelope."""

    def test_missing_id_returns_400(self):
        assert process_point_cloud_request(MockRequest({}))[1] == 400

    def test_missing_body_returns_400(self):
        assert process_point_cloud_request(MockRequest(None))[1] == 400

    @patch("lakitu.main.delete_cloud")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_retry_of_running_cloud_marks_it_failed(
        self, mock_load, mock_status, mock_delete
    ):
        """A retry against a "running" point cloud means the previous attempt
        died mid-flight.

        Re-running could burn another long fetch, so the resource is failed and
        the task acknowledged.
        """
        mock_load.return_value = {"status": "running", "domain_id": "d"}
        response, code = process_point_cloud_request(
            MockRequest({"id": "pc-1"}, {"X-CloudTasks-TaskRetryCount": "1"})
        )
        assert code == 200
        assert mock_status.call_args[0][1] == "failed"
        assert mock_status.call_args[1]["error"]["code"] == "UNEXPECTED_FAILURE"
        mock_delete.assert_called_once_with("pc-1")

    @patch("lakitu.main.delete_cloud")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_retry_of_pending_cloud_is_processed(
        self, mock_load, mock_status, mock_delete
    ):
        """A retry against a "pending" point cloud never ran (Cloud Run rejected
        the first dispatch before any container started, #664) and must be
        processed, not failed."""
        mock_load.return_value = {"status": "pending", "domain_id": "d"}
        # Cancel at the "running" transition so the test stops before the
        # handler pipeline, which is covered elsewhere.
        mock_status.side_effect = CancelledException("stop here")
        response, code = process_point_cloud_request(
            MockRequest({"id": "pc-1"}, {"X-CloudTasks-TaskRetryCount": "1"})
        )
        assert code == 200
        mock_status.assert_called_once_with("pc-1", "running")
        mock_delete.assert_not_called()

    @pytest.mark.parametrize("terminal", ["completed", "failed"])
    @patch("lakitu.main.delete_cloud")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_retry_of_finished_cloud_is_left_alone(
        self, mock_load, mock_status, mock_delete, terminal
    ):
        """A retry against a terminal point cloud means the previous attempt
        finished but its response was lost; the data and outcome must survive."""
        mock_load.return_value = {"status": terminal, "domain_id": "d"}
        response, code = process_point_cloud_request(
            MockRequest({"id": "pc-1"}, {"X-CloudTasks-TaskRetryCount": "1"})
        )
        assert code == 200
        mock_status.assert_not_called()
        mock_delete.assert_not_called()

    @patch("lakitu.main.load_point_cloud", side_effect=DocumentNotFoundError("gone"))
    def test_deleted_point_cloud_is_acknowledged(self, _mock_load):
        assert process_point_cloud_request(MockRequest({"id": "pc-1"}))[1] == 200


class TestSuccess:
    """Tests for the completion path."""

    @patch("lakitu.main.update_progress")
    @patch("lakitu.main.dispatch_handler")
    @patch("lakitu.main._load_domain")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_happy_path_records_every_derived_field(
        self,
        mock_load,
        mock_status,
        _mock_domain,
        mock_dispatch,
        _mock_progress,
        point_cloud,
        handler_result,
    ):
        mock_load.return_value = point_cloud
        mock_dispatch.return_value = handler_result

        response, code = process_point_cloud_request(MockRequest({"id": "pc-1"}))
        assert code == 200

        statuses = [call[0][1] for call in mock_status.call_args_list]
        assert statuses == ["running", "completed"]

        completion = mock_status.call_args_list[-1][1]
        assert completion["georeference"] == handler_result["georeference"]
        assert completion["summary"] == handler_result["summary"]
        assert completion["source_extra"] == handler_result["source_extra"]
        # Storage quota aggregates size_bytes; without it the cloud is free.
        assert completion["size_bytes"] == 4096

    @patch("lakitu.main.update_progress")
    @patch("lakitu.main.dispatch_handler")
    @patch("lakitu.main._load_domain")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_checksum_is_never_written(
        self,
        mock_load,
        mock_status,
        _mock_domain,
        mock_dispatch,
        _mock_progress,
        point_cloud,
        handler_result,
    ):
        """The creation-time checksum must survive processing.

        Derived resources compare against it to detect staleness, so rewriting
        it here would make every derivative look stale.
        """
        mock_load.return_value = point_cloud
        mock_dispatch.return_value = handler_result

        process_point_cloud_request(MockRequest({"id": "pc-1"}))
        for call in mock_status.call_args_list:
            assert "checksum" not in call[1]


class TestFailurePaths:
    """Tests for the exception ladder."""

    @patch("lakitu.main.delete_cloud")
    @patch("lakitu.main.dispatch_handler")
    @patch("lakitu.main._load_domain")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_processing_error_is_terminal(
        self,
        mock_load,
        mock_status,
        _mock_domain,
        mock_dispatch,
        mock_delete,
        point_cloud,
    ):
        """A handled failure records itself and acknowledges the task."""
        mock_load.return_value = point_cloud
        mock_dispatch.side_effect = ProcessingError(
            code="COVERAGE_ERROR", message="no coverage"
        )

        response, code = process_point_cloud_request(MockRequest({"id": "pc-1"}))
        assert code == 200
        assert mock_status.call_args[0][1] == "failed"
        assert mock_status.call_args[1]["error"]["code"] == "COVERAGE_ERROR"
        mock_delete.assert_called_once_with("pc-1")

    @patch("lakitu.main.delete_cloud")
    @patch("lakitu.main.dispatch_handler")
    @patch("lakitu.main._load_domain")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_cancellation_cleans_up_and_acknowledges(
        self,
        mock_load,
        mock_status,
        _mock_domain,
        mock_dispatch,
        mock_delete,
        point_cloud,
    ):
        mock_load.return_value = point_cloud
        mock_dispatch.side_effect = CancelledException("deleted")

        response, code = process_point_cloud_request(MockRequest({"id": "pc-1"}))
        assert code == 200
        mock_delete.assert_called_once_with("pc-1")

    @patch("lakitu.main.update_status", side_effect=CancelledException("deleted"))
    @patch("lakitu.main.load_point_cloud")
    def test_cancelled_before_processing(self, mock_load, _mock_status, point_cloud):
        mock_load.return_value = point_cloud
        assert process_point_cloud_request(MockRequest({"id": "pc-1"}))[1] == 200

    @patch("lakitu.main.delete_cloud")
    @patch("lakitu.main.dispatch_handler")
    @patch("lakitu.main._load_domain")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_missing_input_is_terminal_not_retried(
        self,
        mock_load,
        mock_status,
        _mock_domain,
        mock_dispatch,
        _mock_delete,
        point_cloud,
    ):
        """A deleted input never reappears, so retrying only adds noise."""
        mock_load.return_value = point_cloud
        mock_dispatch.side_effect = FileNotFoundError("gone")

        response, code = process_point_cloud_request(MockRequest({"id": "pc-1"}))
        assert code == 200
        assert mock_status.call_args[1]["error"]["code"] == "SOURCE_NOT_FOUND"

    @patch("lakitu.main.dispatch_handler")
    @patch("lakitu.main._load_domain")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_unexpected_error_records_failure(
        self, mock_load, mock_status, _mock_domain, mock_dispatch, point_cloud
    ):
        """An unexpected fault is recorded as failed immediately, not left to a
        retry that may not exist (#664)."""
        mock_load.return_value = point_cloud
        mock_dispatch.side_effect = RuntimeError("boom")

        with patch("lakitu.main.delete_cloud") as mock_delete:
            response, code = process_point_cloud_request(MockRequest({"id": "pc-1"}))
        assert code == 200
        assert mock_status.call_args[0] == ("pc-1", "failed")
        assert mock_status.call_args[1]["error"]["code"] == "UNEXPECTED_FAILURE"
        mock_delete.assert_called_once_with("pc-1")

    @pytest.mark.parametrize(
        "error",
        [
            ProcessingError(code="COVERAGE_ERROR", message="no coverage"),
            FileNotFoundError("gone"),
            RuntimeError("boom"),
        ],
    )
    @patch("lakitu.main.delete_cloud", side_effect=OSError("storage down"))
    @patch("lakitu.main.dispatch_handler")
    @patch("lakitu.main._load_domain")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_failure_is_recorded_before_cleanup(
        self,
        mock_load,
        mock_status,
        _mock_domain,
        mock_dispatch,
        _mock_delete,
        error,
        point_cloud,
    ):
        """A cleanup that raises must not leave the point cloud "running"."""
        mock_load.return_value = point_cloud
        mock_dispatch.side_effect = error

        with pytest.raises(OSError):
            process_point_cloud_request(MockRequest({"id": "pc-1"}))
        assert mock_status.call_args[0][:2] == ("pc-1", "failed")


class TestWorkflowSignal:
    """Tests for the signal that a job of a workflow sends when it ends."""

    @patch("lakitu.main.signal_workflow")
    @patch("lakitu.main.delete_cloud")
    @patch("lakitu.main.dispatch_handler", side_effect=RuntimeError("boom"))
    @patch("lakitu.main._load_domain")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_run_signals_workflow_after_final_status(
        self,
        mock_load,
        mock_status,
        _mock_domain,
        _mock_dispatch,
        _mock_delete,
        mock_signal,
    ):
        """One signal goes out, after the job writes its final status."""
        point_cloud = {"status": "pending", "domain_id": "d", "workflow_id": "w1"}
        mock_load.return_value = point_cloud
        events = []
        mock_status.side_effect = lambda _id, status, **_: events.append(status)
        mock_signal.side_effect = lambda _doc: events.append("signal")

        response, code = process_point_cloud_request(MockRequest({"id": "pc-1"}))

        assert code == 200
        assert events == ["running", "failed", "signal"]
        mock_signal.assert_called_once_with(point_cloud)

    @patch("lakitu.main.signal_workflow")
    @patch("lakitu.main.delete_cloud")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_retry_of_running_cloud_signals_workflow(
        self, mock_load, mock_status, _mock_delete, mock_signal
    ):
        """The retry that marks a dead job failed also sends the signal."""
        point_cloud = {"status": "running", "domain_id": "d", "workflow_id": "w1"}
        mock_load.return_value = point_cloud
        response, code = process_point_cloud_request(
            MockRequest({"id": "pc-1"}, {"X-CloudTasks-TaskRetryCount": "1"})
        )
        assert code == 200
        assert mock_status.call_args[0][:2] == ("pc-1", "failed")
        mock_signal.assert_called_once_with(point_cloud)

    @patch("lakitu.main.signal_workflow")
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_retry_of_finished_cloud_signals_workflow(
        self, mock_load, mock_status, mock_signal
    ):
        """A retry of a finished job sends the signal again: the earlier
        attempt possibly failed to send it."""
        point_cloud = {"status": "completed", "domain_id": "d", "workflow_id": "w1"}
        mock_load.return_value = point_cloud
        response, code = process_point_cloud_request(
            MockRequest({"id": "pc-1"}, {"X-CloudTasks-TaskRetryCount": "1"})
        )
        assert code == 200
        mock_status.assert_not_called()
        mock_signal.assert_called_once_with(point_cloud)

    @patch("lakitu.main.signal_workflow", side_effect=ConnectionError("queue down"))
    @patch("lakitu.main.update_status")
    @patch("lakitu.main.load_point_cloud")
    def test_signal_error_escapes(self, mock_load, _mock_status, _mock_signal):
        """A signal that fails escapes as a 500, so Cloud Tasks delivers the
        job again."""
        mock_load.return_value = {
            "status": "completed",
            "domain_id": "d",
            "workflow_id": "w1",
        }
        with pytest.raises(ConnectionError):
            process_point_cloud_request(
                MockRequest({"id": "pc-1"}, {"X-CloudTasks-TaskRetryCount": "1"})
            )
