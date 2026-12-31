"""Unit tests for the API's structured log lines (#926)."""

import json
import logging
import runpy
import sys

from api.logs import StructuredLogHandler, configure_logging


def _entries(stream) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def test_warning_has_severity_and_message(structured_logs):
    logging.getLogger("api.quota").warning("Quota %s", "exceeded")

    assert _entries(structured_logs) == [
        {"severity": "WARNING", "message": "Quota exceeded"}
    ]


def test_lib_logger_is_written(structured_logs):
    logging.getLogger("lib.http_retry").error("Request timed out")

    assert _entries(structured_logs) == [
        {"severity": "ERROR", "message": "Request timed out"}
    ]


def test_newlines_and_quotes_stay_in_one_line(structured_logs):
    logging.getLogger("api.test").warning('line one\nline "two"')

    (entry,) = _entries(structured_logs)
    assert entry["message"] == 'line one\nline "two"'


def test_exception_keeps_traceback_in_the_same_line(structured_logs):
    try:
        raise ValueError("bad value")
    except ValueError:
        logging.getLogger("api.test").exception("Copy failed")

    (entry,) = _entries(structured_logs)
    assert entry["severity"] == "ERROR"
    assert entry["message"].startswith(
        "Copy failed\nTraceback (most recent call last):"
    )
    assert entry["message"].endswith("ValueError: bad value")


def test_info_is_not_written(structured_logs):
    logger = logging.getLogger("api.test_info")
    logger.setLevel(logging.DEBUG)

    logger.info("not written")

    assert structured_logs.getvalue() == ""


def test_configure_twice_adds_one_handler(structured_logs):
    configure_logging()

    handlers = logging.getLogger().handlers
    assert sum(isinstance(h, StructuredLogHandler) for h in handlers) == 1


def test_entry_point_configures_logging(monkeypatch):
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.delitem(sys.modules, "api.main", raising=False)

    runpy.run_module("api.main")

    assert [type(h) for h in root.handlers] == [StructuredLogHandler]
