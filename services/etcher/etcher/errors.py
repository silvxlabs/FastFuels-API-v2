"""Error types for Features processing."""

from dataclasses import dataclass


class CancelledException(Exception):
    """Raised when a feature document is deleted during processing (user cancelled)."""

    pass


@dataclass
class ProcessingError(Exception):
    """Structured error with user-friendly message.

    Attributes:
        code: Machine-readable error code (e.g., "UNKNOWN_PRODUCT")
        message: User-friendly explanation of what went wrong
        suggestion: Actionable advice for the user
        traceback: Full Python stack trace for debugging (not exposed in API)
        retryable: True when an outside data service failed, so the same
            request can succeed later. False for every other failure.
    """

    code: str
    message: str
    suggestion: str | None = None
    traceback: str | None = None
    retryable: bool = False

    def to_dict(self) -> dict:
        result = {"code": self.code, "message": self.message}
        if self.suggestion:
            result["suggestion"] = self.suggestion
        if self.traceback:
            result["traceback"] = self.traceback
        result["retryable"] = self.retryable
        return result
