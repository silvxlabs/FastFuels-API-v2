"""
Storage operations for exporter.

Handles loading grid data from Zarr and uploading export files to GCS.
"""

import logging
import mimetypes
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from typing import BinaryIO

import pandas as pd
import xarray as xr
from google.api_core.exceptions import GoogleAPIError, NotFound
from google.auth.exceptions import TransportError
from google.cloud import storage as gcs_storage
from google.cloud.storage.exceptions import DataCorruption, InvalidResponse
from requests.exceptions import RequestException

from exporter.errors import ProcessingError
from lib.config import EXPORTS_BUCKET, FEATURES_BUCKET, GRIDS_BUCKET, INVENTORIES_BUCKET
from lib.gcs import delete_directory
from lib.gcs.signed_urls import generate_download_signed_url
from lib.zarr_utils import load_zarr as _load_zarr

logger = logging.getLogger(__name__)


def load_grid_zarr(grid_id: str) -> xr.Dataset:
    """Load grid data from Zarr in Cloud Storage.

    Args:
        grid_id: The grid document ID

    Returns:
        Dataset with grid data
    """
    path = f"gs://{GRIDS_BUCKET}/{grid_id}"
    return _load_zarr(path)


def load_inventory_parquet(inventory_id: str) -> pd.DataFrame:
    """Load inventory data from partitioned Parquet in Cloud Storage.

    Args:
        inventory_id: The inventory document ID

    Returns:
        DataFrame with inventory data
    """
    path = f"gs://{INVENTORIES_BUCKET}/{inventory_id}"
    return pd.read_parquet(path)


def feature_blob_path(domain_id: str, feature_id: str) -> str:
    """GCS path of a feature's GeoParquet blob."""
    return f"gs://{FEATURES_BUCKET}/{domain_id}/{feature_id}.parquet"


def generate_signed_download(gcs_path: str, expiration_days: int) -> str:
    """Generate a signed download URL for an export file.

    Signs a ``Content-Disposition: attachment`` header so the file downloads
    instead of opening inline; without it, CSV and GeoJSON render in the browser
    tab (#603). The filename is the object basename, which already carries the
    correct per-format extension.

    Args:
        gcs_path: Full GCS path (gs://bucket/path/to/file)
        expiration_days: Number of days until the URL expires

    Returns:
        Signed URL string for GET request.
    """
    # Parse "gs://bucket-name/blob/path" into bucket and blob
    without_scheme = gcs_path.removeprefix("gs://")
    bucket_name, blob_path = without_scheme.split("/", 1)
    filename = blob_path.rsplit("/", 1)[-1]
    disposition = f'attachment; filename="{filename}"'
    return generate_download_signed_url(
        bucket_name,
        blob_path,
        expiration_days,
        response_disposition=disposition,
    )


def delete_export_files(export_id: str) -> None:
    """Delete export files from GCS.

    Used for cleanup during cancellation. Best-effort.

    Args:
        export_id: The export document ID
    """
    path = f"gs://{EXPORTS_BUCKET}/{export_id}"
    try:
        delete_directory(path)
        logger.info(f"Deleted export files at {path}")
    except Exception as e:
        logger.warning(f"Failed to delete export files at {path}: {e}")


# Resumable uploads hold each chunk in memory: up to two for a streamed write.
# The library defaults are 40 MiB (streamed) and 100 MiB (files over 8 MiB).
# GCS needs a multiple of 256 KiB.
UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024


def _blob(gcs_path: str) -> gcs_storage.Blob:
    """Return the GCS blob for a gs://bucket/path URI."""
    bucket_name, blob_path = gcs_path.removeprefix("gs://").split("/", 1)
    bucket = gcs_storage.Client().bucket(bucket_name)
    return bucket.blob(blob_path, chunk_size=UPLOAD_CHUNK_BYTES)


def _content_type(gcs_path: str) -> str:
    """Content type guessed from the file extension, as gcsfs does."""
    return mimetypes.guess_type(gcs_path)[0] or "application/octet-stream"


# What the GCS client raises once a request has failed past its own retries.
_UPLOAD_ERRORS = (
    GoogleAPIError,
    InvalidResponse,
    DataCorruption,
    RequestException,
    TransportError,
)


def _raise_if_upload_failed(exc: BaseException) -> None:
    """Raise UPLOAD_ERROR if a GCS error is behind ``exc``.

    A writer wrapped around the upload (zipfile, TextIOWrapper) writes again
    as it exits, after the upload failed, and that second error hides the
    first. So the earliest GCS error in the chain is reported.
    """
    cause = None
    while exc is not None:
        if isinstance(exc, _UPLOAD_ERRORS):
            cause = exc
        exc = exc.__cause__ or exc.__context__
    if cause is not None:
        raise ProcessingError(
            code="UPLOAD_ERROR",
            message=f"Failed to upload the export to storage: {cause}",
            suggestion="This is usually a temporary storage problem. Try the export again.",
            traceback=traceback.format_exc(),
        ) from cause


@contextmanager
def open_upload(gcs_path: str) -> Iterator[BinaryIO]:
    """Open a streaming, unseekable writer for a GCS object.

    An exception inside the block leaves the upload unfinished, so no object
    is created.

    Args:
        gcs_path: Full GCS path (gs://bucket/path/to/file)

    Raises:
        ProcessingError: UPLOAD_ERROR if the upload to GCS fails.
    """
    # zipfile and pandas call flush(); the GCS writer raises on flush()
    # unless told to ignore it.
    try:
        with _blob(gcs_path).open(
            "wb", content_type=_content_type(gcs_path), ignore_flush=True
        ) as f:
            yield f
    except Exception as e:
        _raise_if_upload_failed(e)
        raise


def upload_file(local_path: str, gcs_path: str) -> None:
    """Upload a local file to GCS.

    Args:
        local_path: Path of the file to upload
        gcs_path: Full GCS path (gs://bucket/path/to/file)

    Raises:
        ProcessingError: UPLOAD_ERROR if the upload to GCS fails.
    """
    try:
        _blob(gcs_path).upload_from_filename(
            local_path, content_type=_content_type(gcs_path)
        )
    except Exception as e:
        _raise_if_upload_failed(e)
        raise


def compose(sources: list[str], gcs_path: str) -> None:
    """Join GCS objects, in order, into one object inside GCS.

    Args:
        sources: Full GCS paths of the parts, in the same bucket
        gcs_path: Full GCS path of the joined object

    Raises:
        ProcessingError: UPLOAD_ERROR if GCS rejects the request.
    """
    try:
        target = _blob(gcs_path)
        target.content_type = _content_type(gcs_path)
        target.compose([_blob(p) for p in sources])
    except Exception as e:
        _raise_if_upload_failed(e)
        raise


def delete_objects(gcs_paths: list[str]) -> None:
    """Delete GCS objects, skipping any that do not exist. Best-effort."""
    for path in gcs_paths:
        try:
            _blob(path).delete()
        except Exception as e:
            if not isinstance(e, NotFound):
                logger.warning(f"Failed to delete {path}: {e}")
