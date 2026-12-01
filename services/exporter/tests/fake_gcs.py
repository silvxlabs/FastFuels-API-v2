"""In-memory stand-in for ``exporter.storage._blob``.

Writes go to an unseekable sink, like the GCS ``BlobWriter``: ``tell()`` works,
``flush()`` raises unless the writer was opened with ``ignore_flush=True``, and
an exception inside ``open()`` stores nothing, like ``BlobWriter.terminate()``.
Patch with ``patch("exporter.storage._blob", side_effect=FakeBlob)`` and read
the uploaded bytes from ``UPLOADS[gcs_path]`` and the content type from
``CONTENT_TYPES[gcs_path]``. The autouse fixture in ``conftest.py`` clears both
before each test. ``FailingBlob`` is a blob whose uploads fail like GCS does.
"""

import io
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

from google.api_core.exceptions import NotFound, ServiceUnavailable
from google.cloud.storage.exceptions import InvalidResponse

UPLOADS: dict[str, bytes] = {}
CONTENT_TYPES: dict[str, str | None] = {}


class _Sink(io.RawIOBase):
    def __init__(self, ignore_flush: bool):
        self.data = bytearray()
        self.ignore_flush = ignore_flush

    def writable(self):
        return True

    def write(self, b):
        self.data += bytes(b)
        return len(b)

    def tell(self):
        return len(self.data)

    def flush(self):
        if not self.ignore_flush:
            raise io.UnsupportedOperation(
                "Cannot flush without finalizing upload. Use close() instead."
            )


class FakeBlob:
    def __init__(self, gcs_path: str):
        self.gcs_path = gcs_path

    @contextmanager
    def open(self, mode, content_type=None, ignore_flush=False, **kwargs):
        sink = _Sink(ignore_flush)
        yield sink
        UPLOADS[self.gcs_path] = bytes(sink.data)
        CONTENT_TYPES[self.gcs_path] = content_type

    def upload_from_filename(self, local_path, content_type=None, **kwargs):
        UPLOADS[self.gcs_path] = Path(local_path).read_bytes()
        CONTENT_TYPES[self.gcs_path] = content_type

    def compose(self, sources, **kwargs):
        UPLOADS[self.gcs_path] = b"".join(UPLOADS[s.gcs_path] for s in sources)
        CONTENT_TYPES[self.gcs_path] = getattr(self, "content_type", None)

    def delete(self, **kwargs):
        if self.gcs_path not in UPLOADS:
            raise NotFound(self.gcs_path)
        del UPLOADS[self.gcs_path]


class FailingSink(io.RawIOBase):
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


class FailingBlob:
    def __init__(self, gcs_path):
        pass

    @contextmanager
    def open(self, mode, **kwargs):
        yield FailingSink()

    def upload_from_filename(self, local_path, **kwargs):
        raise ServiceUnavailable("GCS unavailable")

    def delete(self, **kwargs):
        raise NotFound("nothing was stored")
