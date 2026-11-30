"""In-memory stand-in for ``exporter.storage._blob``.

Writes go to an unseekable sink, like the GCS ``BlobWriter``: ``tell()`` works,
``flush()`` raises unless the writer was opened with ``ignore_flush=True``, and
an exception inside ``open()`` stores nothing, like ``BlobWriter.terminate()``.
Patch with ``patch("exporter.storage._blob", side_effect=FakeBlob)`` and read
the uploaded bytes from ``UPLOADS[gcs_path]`` and the content type from
``CONTENT_TYPES[gcs_path]``. The autouse fixture in ``conftest.py`` clears both
before each test.
"""

import io
from contextlib import contextmanager
from pathlib import Path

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
