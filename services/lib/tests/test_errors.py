"""Tests for structured worker errors."""

import pickle

from lib.errors import ProcessingError


def test_processing_error_survives_a_process_boundary():
    error = ProcessingError(
        code="EPT_FETCH_FAILED",
        message="Could not decode a node.",
        suggestion="Try again shortly.",
        traceback="https://example.test/node.laz: corrupt",
        retryable=True,
    )

    restored = pickle.loads(pickle.dumps(error))

    assert restored == error


def test_to_dict_always_carries_retryable():
    assert ProcessingError(code="COVERAGE_ERROR", message="m").to_dict() == {
        "code": "COVERAGE_ERROR",
        "message": "m",
        "retryable": False,
    }
    assert ProcessingError(code="LFPS_TIMEOUT", message="m", retryable=True).to_dict()[
        "retryable"
    ]
