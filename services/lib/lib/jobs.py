"""Rules that every job worker follows."""

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from flask import Request


def retry_action(
    request: "Request", status: str | None
) -> Literal["run", "fail", "skip"]:
    """What a worker does with a delivery from Cloud Tasks.

    Cloud Tasks delivers a job again when it got no success answer. The status
    of the resource says what the earlier delivery did:

    - "pending": it never reached a worker, so run the job.
    - "running": a worker started and died, so mark the resource failed.
    - "completed" or "failed": the job ended, so do nothing.
    """
    if int(request.headers.get("X-CloudTasks-TaskRetryCount", 0)) == 0:
        return "run"
    if status == "running":
        return "fail"
    if status in ("completed", "failed"):
        return "skip"
    return "run"
