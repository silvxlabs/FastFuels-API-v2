"""
Griddle main entry point.

Cloud Function that processes grid requests via Cloud Tasks HTTP trigger.
All infrastructure concerns (Firestore, GCS, progress) are handled here.
Handlers are pure functions that just transform data.
"""

import json
import logging
import math
import sys
import traceback
from datetime import UTC, date, datetime

import functions_framework
from flask import Request

from griddle.attributions import add_attributions, source_attributions
from griddle.dispatch import dispatch_handler, update_grid_metadata
from griddle.handlers.landfire import scatter_fuel_model_dataset
from griddle.modifications import apply_modifications
from griddle.storage import delete_zarr, load_zarr, save_zarr
from griddle.summarize import summarize_dataset
from lib.config import DOMAINS_COLLECTION, GRIDS_COLLECTION
from lib.domain_utils import EmptyDomainError, InvalidGeometryError, parse_domain_gdf
from lib.errors import CancelledException, ProcessingError
from lib.firestore import (
    DocumentNotFoundError,
    get_document,
    update_document_or_cancel,
)
from lib.gcs import storage_size
from lib.grids import compute_chunks_doc
from lib.layerset_bands import split_legacy_layerset_key

CHUNK_SHAPE = (512, 512)


class StructuredLogHandler(logging.Handler):
    """Log handler that outputs JSON for Cloud Logging.

    Includes grid_id in log entries when set via `extra={'grid_id': ...}`.
    """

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


# Configure structured logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(StructuredLogHandler())


# Error message for unexpected failures (shown to users)
UNEXPECTED_FAILURE_MESSAGE = (
    "Job failed unexpectedly. Please try again or contact the development team."
)

SOURCE_NOT_FOUND_MESSAGE = (
    "A required input resource was not found. It may have been deleted "
    "before processing completed."
)


def _deferred_boundary_scatter(grid: dict) -> dict | None:
    """The boundary_scatter to run after modifications, if any.

    Order of operations for a LANDFIRE fuel model grid (fbfm13, fbfm40,
    fccs) with boundary_scatter (#861):

    - No modifications: the handler does everything, unchanged.
        fetch -> fill non-burnable -> scatter
    - With modifications: the handler skips its scatter, and
      process_grid_request runs it once on the modified grid.
        fetch -> fill non-burnable -> apply modifications -> scatter

    Either way the scatter runs exactly once. Scattering LANDFIRE first and
    then stamping the modifications on top (the old order) leaves modified
    areas with hard, straight edges. Scattering a second time after the
    modifications would feather LANDFIRE boundaries twice, so they would
    look different from the modified ones.

    Non-burnable codes (91-99 for FBFM, 0 for FCCS) are protected by the
    scatter, so non-burnable areas painted by a modification (roads,
    water) keep their exact shape and don't spread.

    Only grid creation goes through here. Modifying an existing grid (the
    pending_modifications path) applies no scatter: its stored data is
    already scattered, and scattering all of it again would also move
    boundaries the modifications didn't touch.

    Returns:
        The source's boundary_scatter dict when it must wait for the
        modifications, otherwise None (the handler scatters, if at all).
    """
    source = grid["source"]
    if not grid.get("modifications"):
        return None
    if source.get("name") != "landfire" or source.get("product") not in (
        "fbfm13",
        "fbfm40",
        "fccs",
    ):
        return None
    return source.get("boundary_scatter") or None


def load_grid(grid_id: str) -> dict:
    """Load grid document from Firestore.

    Args:
        grid_id: Grid document ID

    Returns:
        Grid document as dict

    Raises:
        DocumentNotFoundError: If grid not found
    """
    _, snapshot = get_document(GRIDS_COLLECTION, grid_id)
    return snapshot.to_dict()


def update_progress(
    grid_id: str,
    message: str,
    percent: int | None = None,
) -> None:
    """Update grid progress information.

    Args:
        grid_id: Grid document ID
        message: Progress message
        percent: Optional completion percentage (0-100)

    Raises:
        CancelledException: If grid was deleted (user cancelled)
    """
    progress = {"message": message}
    if percent is not None:
        progress["percent"] = percent

    update_document_or_cancel(
        GRIDS_COLLECTION,
        grid_id,
        {
            "progress": progress,
            "modified_on": datetime.now(UTC),
        },
    )


def update_status(
    grid_id: str,
    status: str,
    georeference: dict | None = None,
    chunks: dict | None = None,
    size_bytes: int | None = None,
    error: dict | None = None,
    extra: dict | None = None,
) -> None:
    """Update grid status.

    Args:
        grid_id: Grid document ID
        status: New status ("running", "completed", "failed")
        georeference: Optional georeference dict (for completed status)
        chunks: Optional chunks layout dict (for completed status)
        size_bytes: Optional GCS artifact footprint in bytes (for completed
            status), for per-owner storage quota accounting (#342)
        error: Optional error dict (for failed status)
        extra: Optional additional fields written in the same update, for
            changes that must land atomically with the status transition
            (e.g. merging pending_modifications into the ledger on completion)

    Raises:
        CancelledException: If grid was deleted (user cancelled)
    """
    data = {
        "status": status,
        "modified_on": datetime.now(UTC),
    }

    if extra:
        data.update(extra)

    if status == "completed":
        data["progress"] = {"message": "Complete", "percent": 100}
    elif status == "failed":
        data["progress"] = {"message": "Failed", "percent": 100}

    if georeference is not None:
        data["georeference"] = georeference

    if chunks is not None:
        data["chunks"] = chunks

    if size_bytes is not None:
        data["size_bytes"] = size_bytes

    if error is not None:
        data["error"] = error

    update_document_or_cancel(GRIDS_COLLECTION, grid_id, data)


def make_progress_callback(grid_id: str):
    """Create a progress callback bound to a grid_id.

    Args:
        grid_id: Grid document ID

    Returns:
        Callback function(message, percent)
    """

    def callback(message: str, percent: int | None = None):
        update_progress(grid_id, message, percent)

    return callback


def _load_domain(domain_id: str):
    """Load domain from Firestore and parse into GeoDataFrame.

    Raises ProcessingError for domain-related failures.
    """
    try:
        _, snapshot = get_document(DOMAINS_COLLECTION, domain_id)
        return parse_domain_gdf(snapshot.to_dict())
    except DocumentNotFoundError:
        raise ProcessingError(
            code="DOMAIN_NOT_FOUND",
            message=f"Domain {domain_id} not found.",
            suggestion="Ensure the domain exists before creating a grid.",
        )
    except EmptyDomainError:
        raise ProcessingError(
            code="EMPTY_DOMAIN",
            message="Domain has no geometry.",
            suggestion="Create a domain with at least one polygon feature.",
        )
    except InvalidGeometryError as e:
        raise ProcessingError(
            code="INVALID_GEOMETRY",
            message=str(e),
            suggestion="Ensure the domain has valid GeoJSON geometry.",
        )


def _band_nodata(result, key: str):
    """Resolve a band's nodata value from the produced Dataset for the resource.

    Reads the value the data actually carries (the source raster's nodata tag,
    or the fill a constructed band uses) — it is not invented. Layerset band
    keys from before #672 are ``<var>.<band>`` while nodata lives on the
    variable, so fall back to the variable name. Returns ``None`` when the
    band has no nodata, or when the sentinel is NaN (which has no JSON
    representation).
    """
    var = key if key in result.data_vars else split_legacy_layerset_key(key)[0]
    if var not in result.data_vars:
        return None
    nodata = result[var].rio.nodata
    if nodata is None:
        return None
    value = nodata.item() if hasattr(nodata, "item") else nodata
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


@functions_framework.http
def process_grid_request(request: Request):
    """Main entry point for grid processing.

    Triggered by Cloud Tasks HTTP request containing {"id": "..."}.

    Cloud Tasks retry behavior:
    - max_attempts=2: First attempt processes normally, second attempt marks as failed
    - X-CloudTasks-TaskRetryCount header indicates retry count (0 on first attempt)

    Flow:
    1. Check if this is a retry (previous attempt crashed)
    2. Parse request to get grid_id
    3. Load grid document from Firestore
    4. Update status to "running"
    5. Either dispatch to the source handler, or — when the doc carries
       pending_modifications (#277) — load the grid's own zarr and apply
       only that delta
    6. Compute band summaries and write back to Firestore
    7. Save result to Zarr
    8. Update status to "completed" with georeference (merging
       pending_modifications into the ledger for the in-place path)
    9. On error, update status to "failed" with error details

    Returns:
        Tuple of (response_body, status_code)
    """
    # Parse request body
    data = request.get_json(silent=True)
    grid_id = data.get("id") if data else None

    if not grid_id:
        logger.error("No id in request body")
        return "Missing id", 400

    # Check if this is a retry (previous attempt crashed without updating status)
    retry_count = int(request.headers.get("X-CloudTasks-TaskRetryCount", 0))
    if retry_count > 0:
        logger.error(
            "Failed on previous attempt, marking as failed",
            extra={"grid_id": grid_id},
        )
        try:
            update_status(
                grid_id,
                "failed",
                error={
                    "code": "UNEXPECTED_FAILURE",
                    "message": UNEXPECTED_FAILURE_MESSAGE,
                },
            )
        except (CancelledException, DocumentNotFoundError):
            pass  # Grid was deleted, nothing to update
        return "OK", 200  # Return 200 to prevent further retries

    logger.info("Processing started", extra={"grid_id": grid_id})

    # Load grid document
    try:
        grid = load_grid(grid_id)
    except DocumentNotFoundError:
        logger.info("Grid not found (already deleted?)", extra={"grid_id": grid_id})
        return "OK", 200  # Grid was deleted, nothing to do

    domain_id = grid.get("domain_id")
    ids = {"grid_id": grid_id, "domain_id": domain_id}

    # Update status to running
    try:
        update_status(grid_id, "running")
    except CancelledException:
        logger.info("Cancelled before processing started", extra=ids)
        return "OK", 200

    try:
        chunk_shape = tuple((grid.get("chunks") or {}).get("shape") or CHUNK_SHAPE)
        pending_modifications = grid.get("pending_modifications") or []
        completion_extra = None

        if pending_modifications:
            # In-place modification (#277): the grid already has rendered
            # data. Load its own zarr and apply only the queued delta —
            # never re-fetch from the upstream source, which may have
            # drifted and would silently change untouched cells.
            # No boundary_scatter here; see _deferred_boundary_scatter.
            update_progress(grid_id, "Applying modifications...", 40)
            result = load_zarr(grid_id)
            apply_modifications(result, pending_modifications, grid["domain_id"])

            # Merge the applied delta into the cumulative ledger atomically
            # with status=completed, so the ledger always equals the applied
            # data (#319). A failed run leaves pending_modifications intact,
            # keeping the grid retryable.
            completion_extra = {
                "modifications": (grid.get("modifications") or [])
                + pending_modifications,
                "pending_modifications": [],
            }
        else:
            # Load and parse domain
            domain_gdf = _load_domain(grid["domain_id"])

            # Dispatch to handler. A scatter that must wait for the
            # modifications is held back from the handler (#861).
            deferred_scatter = _deferred_boundary_scatter(grid)
            handler_grid = grid
            if deferred_scatter:
                handler_grid = {
                    **grid,
                    "source": {**grid["source"], "boundary_scatter": None},
                }
            progress_callback = make_progress_callback(grid_id)
            result = dispatch_handler(handler_grid, domain_gdf, progress_callback)

            # Write back enriched source metadata (e.g., 3DEP tile provenance)
            # with the source data's attributions, added to any already on the
            # grid.
            attributions = add_attributions(
                grid.get("attributions"),
                source_attributions(grid["source"], date.today()),
            )
            update_grid_metadata(
                grid_id, {"source": grid["source"], "attributions": attributions}
            )

            # Apply modifications if present
            if grid.get("modifications"):
                update_progress(grid_id, "Applying modifications...", 80)
                result = apply_modifications(
                    result, grid["modifications"], grid["domain_id"]
                )

            # Scatter the modified grid as one unit, so modified areas are
            # feathered like every other fuel boundary.
            if deferred_scatter:
                result = scatter_fuel_model_dataset(
                    result, grid["source"]["product"], deferred_scatter
                )

        # Compute band summaries and per-band nodata from the final data —
        # after modifications, so both describe what is actually stored —
        # and write back to Firestore (NaN-float nodata surfaces as null).
        summaries = summarize_dataset(result, grid["bands"], chunk_shape)
        bands_with_summaries = [
            {**band, "summary": summaries.get(band["key"])} for band in grid["bands"]
        ]
        for band in bands_with_summaries:
            band["nodata"] = _band_nodata(result, band["key"])
        update_grid_metadata(grid_id, {"bands": bands_with_summaries})

        # Save to Zarr
        update_progress(grid_id, "Saving...", 90)
        zarr_path = save_zarr(grid_id, result, chunk_shape=chunk_shape)

        # Update status to completed with georeference and chunks layout
        transform = result.rio.transform()
        grid_shape = (result.rio.height, result.rio.width)
        update_status(
            grid_id,
            "completed",
            georeference={
                "crs": str(result.rio.crs),
                "transform": list(transform)[:6],
                "shape": list(grid_shape),
            },
            chunks=compute_chunks_doc(grid_shape, chunk_shape),
            size_bytes=storage_size(zarr_path),
            extra=completion_extra,
        )

        logger.info("Processing complete", extra=ids)
        return "OK", 200

    except CancelledException:
        # Grid was deleted during processing - clean up
        logger.info("Cancelled during processing", extra=ids)
        delete_zarr(grid_id)
        return "OK", 200

    except ProcessingError as e:
        # Handler raised a structured error — an expected, handled terminal
        # outcome (bad input / missing precondition), not a system fault.
        # Log at WARNING so it stays out of the ERROR stream.
        logger.warning(f"Processing failed: {e.code} - {e.message}", extra=ids)
        try:
            update_status(grid_id, "failed", error=e.to_dict())
        except CancelledException:
            delete_zarr(grid_id)
        return "OK", 200  # Return 200 - error is recorded, no need to retry

    except FileNotFoundError as e:
        # A referenced input (source-grid zarr, feature parquet, ...) was
        # deleted while this job was queued or running — a benign race
        # (user deleted the resource, or test teardown), not a system fault.
        # zarr's GroupNotFoundError and the GCS 404 both subclass
        # FileNotFoundError. Record a clean terminal failure and return 200:
        # the object will never reappear, so a Cloud Tasks retry is wasted
        # and only triples the log noise (500 request-log + retry marker).
        logger.warning(f"Input not found (deleted during processing?): {e}", extra=ids)
        try:
            update_status(
                grid_id,
                "failed",
                error={"code": "SOURCE_NOT_FOUND", "message": SOURCE_NOT_FOUND_MESSAGE},
            )
        except CancelledException:
            delete_zarr(grid_id)
        return "OK", 200

    except Exception as e:
        # Unexpected error - let Cloud Tasks retry
        # On retry, the retry_count check above will mark it as failed
        logger.exception(f"Unexpected error: {e}", extra=ids)
        return "Internal error", 500  # Return 500 to trigger retry


# Local development entry point
if __name__ == "__main__":
    import os

    class MockRequest:
        """Simple mock request for local testing."""

        def __init__(self, data: dict, headers: dict | None = None):
            self._json = data
            self.headers = headers or {}

        def get_json(self, silent: bool = False):
            return self._json

    grid_id = os.environ.get("GRID_ID")
    if grid_id:
        request = MockRequest({"id": grid_id})
        response, status_code = process_grid_request(request)
        print(f"Response: {response}, Status: {status_code}")
    else:
        print("Set GRID_ID environment variable for local testing")
