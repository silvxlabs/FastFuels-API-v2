"""Logging setup for the API: one JSON line on stderr for each log record."""

import json
import logging


class StructuredLogHandler(logging.StreamHandler):
    """Write each record as one JSON line that Cloud Logging can parse.

    A traceback stays inside ``message``. The ``code`` and ``source`` fields of a
    record, set with ``extra=``, become fields of ``jsonPayload``.
    """

    def format(self, record: logging.LogRecord) -> str:
        entry = {"severity": record.levelname, "message": super().format(record)}
        for field in ("code", "source"):
            value = getattr(record, field, None)
            if value is not None:
                entry[field] = value
        return json.dumps(entry)


def configure_logging() -> None:
    """Send WARNING and higher from all loggers to one ``StructuredLogHandler``."""
    root = logging.getLogger()
    if any(isinstance(h, StructuredLogHandler) for h in root.handlers):
        return
    handler = StructuredLogHandler()
    handler.setLevel(logging.WARNING)
    root.addHandler(handler)
