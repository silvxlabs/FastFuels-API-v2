# Spec: Run a workflow (#872)

Status: for review (2026-12-30). Delete this file before the PR of #872 merges.

## Objective

A user presses Run, and the server makes every result of the workflow, in order, with no client connected.

The rules for statuses, edits, hand edits, deleted results and the check before a run are in issue #872. This spec does not repeat them. It says how the server does the work.

## Agreed (2026-12-30)

1. When a job ends, the worker adds one task to a new Cloud Tasks queue. The task is the signal. It holds only the ID of the workflow.
2. The task calls one path on the API. The code there reads one workflow and starts every node that is ready.
3. The path is under `/v2`. It does not check a key, because a worker has none. It takes only a workflow ID and returns no data.
4. The API makes each create call inside its own process, as the owner of the workflow. No key is needed.
5. There is no timer. There is one retry, 60 s after the API answers "too many jobs".

## How it works

### Run

`POST /v2/domains/{domain_id}/workflows/{workflow_id}/run`, with no body.

1. The API checks the workflow. If it finds problems, it answers 422 with the list and changes nothing.
2. The API sets the workflow to `started` and marks every node that is not `completed` as "Run asked for this node".
3. The API adds one signal to the queue and answers with the workflow.

### The signal

`POST /v2/workflows/{workflow_id}/continue`, with no body. It is not in the API docs.

1. The API reads the workflow and its nodes.
2. For each node with a job in progress, the API reads the result. If the job ended, it copies the final status to the node.
3. A node is ready when Run asked for it, it is `waiting`, and every node that it needs is `completed`. If its auto is off, it becomes `paused`.
4. For each ready node, one Firestore transaction changes it from `waiting` to `pending`. If two signals arrive together, only one of them makes the change.
5. The API fills the edges with the IDs of the needed results. Then it makes the create call inside its own process, as the owner.
6. The API saves the ID of the new result on the node. If the endpoint rejects the call, the node is `failed` with the reason.
7. If a create call answers "too many jobs", the node goes back to `waiting` and the path answers 429. The queue then sends the signal again after 60 s.

### When a job ends

1. The worker writes `completed` or `failed` on the result, as today.
2. If the result has a workflow ID, the worker adds a signal for that workflow.
3. If the worker cannot add the signal, it returns an error, and Cloud Tasks delivers the job again. The worker then sees that the result is finished, does no work, and adds the signal. The retry rule of PR #683 does this.

## What is saved

These four values are new. None of them is in an API response.

| Where | Value |
|---|---|
| Result | The ID of the workflow that made it |
| Workflow | Whether the owner is a user or an application. Quotas need it. It is saved at Run. |
| Node | Whether Run asked for this node |
| Node | The ID of the result that is still being made |

## When things go wrong

| Case | What happens |
|---|---|
| The same signal arrives twice | The second one finds nothing to start. |
| A signal is lost | The next signal, or the next Run, reads the whole workflow and continues from there. |
| The API stops between step 4 and step 6 of the signal | The node stays `pending` with no result. The next Run puts it back to `waiting`. |
| A node is edited while its job runs | The edit sets the node back to `waiting` and deletes the unfinished result. That stops the job. |
| The workflow is deleted during a run | The next signal finds no workflow and does nothing. The results are kept. |
| All tries of the retry are used | The node stays `waiting`. The next signal or the next Run starts it. |
| Someone else calls the signal path | The API does what the next signal does. A wrong ID costs one Firestore read. |

## Changes outside the API code

- FastFuels-IaC: one new queue, with the same retry values as the worker queues (4 tries, 60 s). Two new environment values: the name of the queue, and the address of the API for the workers.
- The six workers: each calls `signal_workflow` one time, before the last `return` of its entry function. The function is in `services/lib/lib/jobs.py`, next to `retry_action`.
- The API: one new run-time dependency, `httpx`, for the calls inside the process.

## Depends on

- PR #876 (issue #867), for the end-to-end test with the default QUIC-Fire workflow. It is open.

## Done when

The "Done when" list of #872 holds. Two more checks:

- [ ] Pressing Run twice starts no node twice.
- [ ] A request with no key to any other `/v2` path still gets 401.

## Not included

- Cancelling a running workflow.
- A change to the ingress of the API.
- Results that stay unfinished after a worker stops on its last try (#688).

## Open questions

The maintainer did not decide these.

| # | Question | Recommended answer |
|---|---|---|
| 1 | A hand edit of a finished result is unfinished or failed when Run is pressed. Does Run reject the whole workflow, as #872 says, or hold back only the nodes after it? | Hold back only the nodes after it. |
| 2 | When a rerun replaces a result that was edited by hand, is the old result kept? | No special rule. "Keep old results" decides. |
| 3 | Can a grid copy or an inventory copy be a node? #871 allows it today. | Leave copies out of the first version. |
| 4 | A node is removed while its job runs. What happens to the job? | Nothing. The job finishes, and the result is kept, as the API docs say today. |
| 5 | The owner's API key is revoked or expires during a run. Does the run continue? | Yes, like any job that is already queued. |
| 6 | What is the format of the list of problems that Run returns? | The list format of FastAPI (`loc`, `msg`, `type`). The webapp reads it today. |
| 7 | How does a client tell a `waiting` node that needs Run from one that starts by itself? | Show the "Run asked for this node" value on each node. |
