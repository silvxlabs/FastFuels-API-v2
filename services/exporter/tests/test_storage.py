"""Unit tests for exporter.storage."""

import io
from unittest.mock import patch

import pytest
from exporter.storage import (
    UPLOAD_CHUNK_BYTES,
    _blob,
    generate_signed_download,
    open_upload,
    upload_file,
)
from google.cloud.storage import Bucket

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
