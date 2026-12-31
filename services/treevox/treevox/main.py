"""Cloud Function entry for treevox.

Thin HTTP layer only. Source routing lives in `treevox.dispatch`; the
voxelization job in `treevox.handlers.voxelize`; Firestore reads/writes in
`treevox.firestore_io`; inventory parquet I/O in `lib.inventory_io`;
error types in `treevox.errors`.

Retry semantics (via `X-CloudTasks-TaskRetryCount`):
- First attempt processes normally.
- A retry of a grid still "pending" processes it: the first attempt never ran.
- A retry of a grid in "running" marks it failed: the first attempt died.
- A retry of a finished grid does nothing.

The rule is `lib.jobs.retry_action`.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import traceback

import functions_framework
from flask import Request

from lib.firestore import DocumentNotFoundError
from lib.grids import compute_chunks_doc
from lib.jobs import retry_action, signal_workflow
from treevox import storage
from treevox.dispatch import dispatch_handler
from treevox.errors import CancelledException, ProcessingError
from treevox.firestore_io import (
    load_domain,
    load_grid,
    make_progress_callback,
    update_metadata,
    update_status,
)

# GRPC_VERBOSITY and GRPC_ENABLE_FORK_SUPPORT are set before this module
# imports via the Dockerfile (production) and services/treevox/conftest.py
# (tests). They silence gRPC's atfork warnings that would otherwise spam
# "fork_posix.cc" / "ev_poll_posix.cc" when the multiprocessing Pool spawns.


class StructuredLogHandler(logging.Handler):
    """JSON log handler for Cloud Logging; carries grid_id / domain_id via extra."""

    def emit(self, record):
        log_entry = {
            "severity": record.levelname,
            "message": record.getMessage(),
        }
        for field in ("grid_id", "domain_id"):
            value = getattr(record, field, None)
            if value:
                log_entry[field] = value
        if record.exc_info:
            log_entry["traceback"] = "".join(
                traceback.format_exception(*record.exc_info)
            )
        print(json.dumps(log_entry), file=sys.stderr)


# Attach the handler to the package logger so descendant modules
# (treevox.handlers.voxelize, treevox.storage, …) inherit it without each
# needing its own handler.
_pkg_logger = logging.getLogger("treevox")
_pkg_logger.setLevel(logging.INFO)
if not any(isinstance(h, StructuredLogHandler) for h in _pkg_logger.handlers):
    _pkg_logger.addHandler(StructuredLogHandler())
_pkg_logger.propagate = False

logger = logging.getLogger(__name__)


UNEXPECTED_FAILURE_MESSAGE = (
    "Job failed unexpectedly. Please try again or contact the development team."
)

SOURCE_NOT_FOUND_MESSAGE = (
    "A required input resource was not found. It may have been deleted "
    "before processing completed."
)


@functions_framework.http
def process_grid_request(request: Request):
    """Cloud Tasks HTTP trigger — expects `{"id": grid_id}`."""
    data = request.get_json(silent=True)
    grid_id = data.get("id") if data else None

    if not grid_id:
        logger.error("No id in request body")
        return "Missing id", 400

    try:
        grid = load_grid(grid_id)
    except DocumentNotFoundError:
        logger.info("Grid not found (already deleted?)", extra={"grid_id": grid_id})
        return "OK", 200

    domain_id = grid.get("domain_id")
    ids = {"grid_id": grid_id, "domain_id": domain_id}

    action = retry_action(request, grid.get("status"))
    if action == "run":
        run_grid_job(grid_id, grid, ids)
    elif action == "fail":
        fail_grid_job(grid_id, ids)
    else:
        logger.info("Retry of a finished job, nothing to do", extra=ids)
    # An error here is not caught, so that Cloud Tasks delivers the job again.
    signal_workflow(grid)
    return "OK", 200


def fail_grid_job(grid_id: str, ids: dict) -> None:
    """Mark a grid failed whose earlier attempt died."""
    logger.warning("Failed on previous attempt, marking as failed", extra=ids)
    try:
        update_status(
            grid_id,
            "failed",
            error={
                "code": "UNEXPECTED_FAILURE",
                "message": UNEXPECTED_FAILURE_MESSAGE,
            },
        )
        storage.delete_zarr(storage.gcs_path(grid_id))
    except (CancelledException, DocumentNotFoundError):
        pass


def run_grid_job(grid_id: str, grid: dict, ids: dict) -> None:
    """Make the grid. When this returns, the grid is completed, failed or deleted."""
    logger.info("Processing started", extra=ids)

    try:
        update_status(grid_id, "running")
    except CancelledException:
        logger.info("Cancelled before processing started", extra=ids)
        return

    try:
        domain_gdf = load_domain(grid["domain_id"])
        progress_callback = make_progress_callback(grid_id)

        # This is where we run the actual process
        result = dispatch_handler(grid, domain_gdf, progress_callback)

        chunks_doc = compute_chunks_doc(
            result.georeference["shape"], result.chunk_shape
        )
        metadata = {"chunks": chunks_doc}
        # Dotted keys merge into the stored source map instead of replacing it.
        for key, value in (getattr(result, "source_updates", None) or {}).items():
            metadata[f"source.{key}"] = value
        update_metadata(grid_id, metadata)
        update_status(grid_id, "completed", georeference=result.georeference)

        logger.info("Processing complete", extra=ids)

    except CancelledException:
        logger.info("Cancelled during processing", extra=ids)
        storage.delete_zarr(storage.gcs_path(grid_id))

    except ProcessingError as e:
        # Expected, handled terminal outcome — log at WARNING, not ERROR.
        logger.warning(f"Processing failed: {e.code} - {e.message}", extra=ids)
        storage.delete_zarr(storage.gcs_path(grid_id))
        try:
            update_status(grid_id, "failed", error=e.to_dict())
        except CancelledException:
            pass

    except FileNotFoundError as e:
        # A referenced input was deleted while this job was queued or
        # running — a benign race (user deleted the resource, or test
        # teardown), not a system fault. zarr's GroupNotFoundError and the
        # GCS 404 both subclass FileNotFoundError. Record a terminal failure
        # and return 200: the object will never reappear, so a retry is
        # wasted and only amplifies log noise.
        logger.warning(f"Input not found (deleted during processing?): {e}", extra=ids)
        storage.delete_zarr(storage.gcs_path(grid_id))
        try:
            update_status(
                grid_id,
                "failed",
                error={"code": "SOURCE_NOT_FOUND", "message": SOURCE_NOT_FOUND_MESSAGE},
            )
        except CancelledException:
            pass

    except Exception as e:
        logger.exception(f"Unexpected error: {e}", extra=ids)
        # Record the failure now instead of leaving it to a retry: a retry
        # exists only while attempts remain, and without one the resource
        # would stay "running" forever (#664). If this write itself fails,
        # the exception escapes as a 500 and the retry marks it failed.
        storage.delete_zarr(storage.gcs_path(grid_id))
        try:
            update_status(
                grid_id,
                "failed",
                error={
                    "code": "UNEXPECTED_FAILURE",
                    "message": UNEXPECTED_FAILURE_MESSAGE,
                },
            )
        except CancelledException:
            pass


class MockRequest:
    """Simple mock request for local testing via `GRID_ID=... uv run treevox/main.py`."""

    def __init__(self, data: dict, headers: dict | None = None):
        self._json = data
        self.headers = headers or {}

    def get_json(self, silent: bool = False):
        return self._json


if __name__ == "__main__":
    grid_id = os.environ.get("GRID_ID")
    if grid_id:
        request = MockRequest({"id": grid_id})
        response, status_code = process_grid_request(request)
        print(f"Response: {response}, Status: {status_code}")
    else:
        print("Set GRID_ID environment variable for local testing")
