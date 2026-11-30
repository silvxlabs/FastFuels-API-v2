"""Unit tests for exporter.storage."""

import io
import os
import zipfile
from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest
from exporter.errors import ProcessingError
from exporter.storage import (
    UPLOAD_CHUNK_BYTES,
    _blob,
    generate_signed_download,
    open_upload,
    upload_file,
)
from google.api_core.exceptions import ServiceUnavailable
from google.cloud.storage import Bucket
from google.cloud.storage.exceptions import InvalidResponse

from tests.fake_gcs import CONTENT_TYPES, UPLOADS, FakeBlob

MOCK_UPLOAD = patch("exporter.storage._blob", side_effect=FakeBlob)


class TestGenerateSignedDownload:
    """generate_signed_download signs an attachment Content-Disposition (#603).

    The signer is mocked; assertions are on the params passed to it.
    """

    @patch("exporter.storage.generate_download_signed_url")
    def test_inventory_csv_sets_attachment_disposition(self, mock_sign):
        gcs_path = "gs://exports-v2/exp123/My_Export.csv"

        generate_signed_download(gcs_path, expiration_days=7)

        _, kwargs = mock_sign.call_args
        assert kwargs["response_disposition"] == 'attachment; filename="My_Export.csv"'

    @patch("exporter.storage.generate_download_signed_url")
    def test_grid_geotiff_sets_attachment_disposition(self, mock_sign):
        gcs_path = "gs://exports-v2/exp123/My_Export.tif"

        generate_signed_download(gcs_path, expiration_days=7)

        _, kwargs = mock_sign.call_args
        assert kwargs["response_disposition"] == 'attachment; filename="My_Export.tif"'

    @patch("exporter.storage.generate_download_signed_url")
    def test_bucket_blob_and_expiration_still_forwarded(self, mock_sign):
        gcs_path = "gs://exports-v2/exp123/data/My_Export.zip"

        generate_signed_download(gcs_path, expiration_days=3)

        args, kwargs = mock_sign.call_args
        # bucket, blob path, and expiration are forwarded positionally.
        assert args[0] == "exports-v2"
        assert args[1] == "exp123/data/My_Export.zip"
        assert args[2] == 3
        # Filename is the object basename, not the full blob path.
        assert kwargs["response_disposition"] == (
            'attachment; filename="My_Export.zip"'
        )


class TestBlob:
    """Upload chunks are small enough to keep upload memory bounded (#608)."""

    @patch("exporter.storage.gcs_storage.Client")
    def test_blob_uses_upload_chunk_size(self, mock_client):
        mock_client.return_value.bucket.side_effect = lambda name: Bucket(
            client=None, name=name
        )

        blob = _blob("gs://exports/abc/export.tif")

        assert blob.bucket.name == "exports"
        assert blob.name == "abc/export.tif"
        assert blob.chunk_size == UPLOAD_CHUNK_BYTES
        assert UPLOAD_CHUNK_BYTES % (256 * 1024) == 0


class TestUploads:
    """Both upload paths set the content type, and a stream may not flush."""

    @pytest.mark.parametrize(
        "name, content_type",
        [
            ("export.tif", "image/tiff"),
            ("export.zip", "application/zip"),
            ("export.csv", "text/csv"),
            ("export.unknownext", "application/octet-stream"),
        ],
    )
    @MOCK_UPLOAD
    def test_content_type(self, _mock_blob, tmp_path, name, content_type):
        streamed, uploaded = f"gs://b/s/{name}", f"gs://b/f/{name}"
        with open_upload(streamed) as f:
            f.write(b"x")
        local = tmp_path / name
        local.write_bytes(b"x")
        upload_file(str(local), uploaded)

        assert CONTENT_TYPES == {streamed: content_type, uploaded: content_type}

    @MOCK_UPLOAD
    def test_stream_ignores_flush(self, _mock_blob):
        """zipfile and TextIOWrapper flush; the real BlobWriter raises on that
        unless it was opened with ignore_flush=True."""
        with open_upload("gs://b/e/export.csv") as f:
            text = io.TextIOWrapper(f, encoding="utf-8")
            text.write("a,b\n")
            text.flush()
            text.detach()

        assert UPLOADS["gs://b/e/export.csv"] == b"a,b\n"


class _FailingSink(io.RawIOBase):
    """Fails like a resumable upload whose chunk was rejected: the first write
    past ``limit`` bytes raises, and every later write raises "invalid state",
    as the real writer does."""

    limit = 1024

    def __init__(self):
        self.n = 0
        self.failed = False

    def writable(self):
        return True

    def tell(self):
        return self.n

    def write(self, b):
        if self.failed:
            raise ValueError("Upload is in an invalid state.")
        if self.n + len(b) > self.limit:
            self.failed = True
            raise InvalidResponse(Mock(status_code=410), "chunk rejected")
        self.n += len(b)
        return len(b)


class _FailingBlob:
    def __init__(self, gcs_path):
        pass

    @contextmanager
    def open(self, mode, **kwargs):
        yield _FailingSink()

    def upload_from_filename(self, local_path, **kwargs):
        raise ServiceUnavailable("GCS unavailable")


class TestUploadErrors:
    """A failed upload is reported as UPLOAD_ERROR with its real cause."""

    @patch("exporter.storage._blob", side_effect=_FailingBlob)
    def test_zip_stream_reports_the_first_upload_error(self, _mock_blob):
        with pytest.raises(ProcessingError) as info:
            with (
                open_upload("gs://b/e/export.zip") as f,
                zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as zf,
            ):
                zf.writestr("a.bin", os.urandom(4096))

        assert info.value.code == "UPLOAD_ERROR"
        assert isinstance(info.value.__cause__, InvalidResponse)
        assert "chunk rejected" in info.value.message

    @patch("exporter.storage._blob", side_effect=_FailingBlob)
    def test_file_upload_error(self, _mock_blob, tmp_path):
        local = tmp_path / "export.tif"
        local.write_bytes(b"x")

        with pytest.raises(ProcessingError) as info:
            upload_file(str(local), "gs://b/e/export.tif")

        assert info.value.code == "UPLOAD_ERROR"
        assert isinstance(info.value.__cause__, ServiceUnavailable)

    @MOCK_UPLOAD
    def test_other_errors_pass_through(self, _mock_blob):
        with pytest.raises(RuntimeError, match="bad data"):
            with open_upload("gs://b/e/export.csv"):
                raise RuntimeError("bad data")
        assert UPLOADS == {}
