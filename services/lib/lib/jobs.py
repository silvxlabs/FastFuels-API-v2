"""Rules that every job worker follows."""

from typing import TYPE_CHECKING, Literal

from google.cloud import tasks_v2

from lib.config import API_URL, GCP_PROJECT, GCP_REGION, WORKFLOWS_QUEUE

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


def signal_workflow(result: dict) -> None:
    """Tell the API that a job of a workflow ended.

    `result` is the document of the resource that the job made. If it has no
    workflow ID, nothing happens. An error from Cloud Tasks is not caught, so
    the worker answers with an error and Cloud Tasks delivers the job again.
    """
    workflow_id = result.get("workflow_id")
    if not workflow_id:
        return
    api_url = API_URL.rstrip("/")
    if not api_url:
        raise RuntimeError(
            f"API_URL is not set, so workflow {workflow_id} cannot get its signal."
        )
    # The task has no name. Cloud Tasks remembers a named task after it ends
    # and drops a later task with the same name.
    task = tasks_v2.Task(
        http_request={
            "http_method": tasks_v2.HttpMethod.POST,
            "url": f"{api_url}/v2/workflows/{workflow_id}/advance",
        }
    )
    with tasks_v2.CloudTasksClient() as client:
        parent = client.queue_path(GCP_PROJECT, GCP_REGION, WORKFLOWS_QUEUE)
        client.create_task(parent=parent, task=task)
