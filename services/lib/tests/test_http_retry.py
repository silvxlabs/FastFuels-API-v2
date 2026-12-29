"""Unit tests for lib.http_retry. No network access."""

from unittest.mock import MagicMock, patch

import pytest
import requests

from lib.http_retry import get_with_retries, retry_delay


def _response(status_code: int) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    return response


@patch("lib.http_retry.time.sleep")
@patch("lib.http_retry.requests.get")
class TestGetWithRetries:
    def test_returns_first_success(self, mock_get, mock_sleep):
        mock_get.return_value = _response(200)
        assert get_with_retries("https://x", timeout=5).status_code == 200
        mock_get.assert_called_once_with("https://x", timeout=5)
        mock_sleep.assert_not_called()

    def test_retries_timeout_then_succeeds(self, mock_get, mock_sleep):
        mock_get.side_effect = [requests.Timeout("slow"), _response(200)]
        assert get_with_retries("https://x", timeout=5).status_code == 200
        assert mock_get.call_count == 2
        mock_sleep.assert_called_once()

    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_retries_transient_status(self, mock_get, mock_sleep, status):
        mock_get.side_effect = [_response(status), _response(200)]
        assert get_with_retries("https://x", timeout=5).status_code == 200

    def test_returns_last_transient_status(self, mock_get, mock_sleep):
        mock_get.return_value = _response(503)
        assert get_with_retries("https://x", timeout=5, attempts=3).status_code == 503
        assert mock_get.call_count == 3

    @pytest.mark.parametrize("status", [400, 404])
    def test_does_not_retry_client_errors(self, mock_get, mock_sleep, status):
        mock_get.return_value = _response(status)
        assert get_with_retries("https://x", timeout=5).status_code == status
        mock_get.assert_called_once()

    def test_raises_last_connection_error(self, mock_get, mock_sleep):
        mock_get.side_effect = requests.ConnectionError("refused")
        with pytest.raises(requests.ConnectionError):
            get_with_retries("https://x", timeout=5)
        assert mock_get.call_count == 2


def test_retry_delay_doubles_with_jitter():
    for retry in (1, 2, 3):
        delay = retry_delay(retry)
        assert 0.5 * 2 ** (retry - 1) <= delay <= 1.5 * 2 ** (retry - 1)
