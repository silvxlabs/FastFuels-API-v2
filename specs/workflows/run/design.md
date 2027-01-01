# Spec: Run a workflow (#872)

Status: for review (2026-12-30). Delete this file before the PR of #872 merges.

## Objective

A user presses Run, and the server makes every result of the workflow, in order, with no client connected.

The rules for statuses, edits, hand edits, deleted results and the check before a run are in issue #872. This spec does not repeat them. It says how the server does the work.

## Agreed (2026-12-30 and 2026-12-31)

1. When a job ends, the worker adds one task to a new Cloud Tasks queue. The task is the signal. It holds only the ID of the workflow.
2. The task calls one path on the API. The code there reads one workflow and starts every node that is ready.
3. The path is under `/v2`. It does not check a key, because a worker has none. It takes only a workflow ID and returns no data.
4. The API makes each create call inside its own process, as the owner of the workflow. No key is needed.
5. There is no timer. When the API answers "too many jobs", the queue sends the signal again, for 1 hour at most.
6. Run is accepted while a hand edit of a result is still in progress. The nodes after that result wait for the edit, then start. If the edit fails, the node of that result is `failed`. This replaces the last item of "The check before a run" in #872.
7. A rerun that replaces a result that was edited by hand has no special rule. The setting `keep_old_results` decides whether the old result is kept.
8. A copy of a grid or of an inventory cannot be a node in the first version. The API makes a copy in the background, after it answers the create call, so no worker sends a signal when the copy ends. A copy also has no retry. Saving a workflow with a copy node is rejected. This changes what #871 accepts today.
9. A finished result is always kept. When a node started a job and that job did not end, the result of that job is deleted in three cases: the node is removed, the node goes back to `waiting`, or the workflow is deleted. Deleting the result stops the job. A result under a hand edit counts as finished. A rename does not set a node back to `waiting`, so it deletes nothing.
10. A run continues when the key that pressed Run is revoked or expires. The server acts for the owner, not for the key.
11. When Run finds problems, it lists all of them in the list format that every endpoint already uses for a bad request: `detail` is a list, and each problem has `loc`, `msg` and `type`. The `loc` starts with `"nodes"` and the ID of the node. The rest is the `loc` that the endpoint of the node gives, for example `["nodes", "<node id>", "body", "resolution"]`.
12. `waiting` means that the node waits for Run. `pending` means that Run accepted the node, and it starts by itself: its turn did not come yet, or its job is in the queue. No field and no status is added. This changes the meaning of the two statuses in #872 and in the API docs.
13. If a create call answers with a result that is already finished, the API sets the node to that status and looks for ready nodes again. No signal is needed. The three concatenate calls for features (roads, water, buildings) answer like this, because no worker makes their result.
14. The saved status of a node stays `pending` while its job works, because a worker sends a signal only when the job ends. So when a client reads one workflow, the API reads the results of the nodes that have a job in progress, all in one Firestore request. For each of them, the answer shows the status and the progress of the result, for example `running` and 40%. The API does not save these values. The counts of nodes in the same answer agree with the nodes.

## How it works

### Run

`POST /v2/domains/{domain_id}/workflows/{workflow_id}/run`, with no body.

1. The API checks the workflow. If it finds problems, it answers 422 with the list and changes nothing.
2. The API sets the workflow to `started` and sets every node that is `waiting`, `paused` or `failed` to `pending`.
3. The API adds one signal to the queue and answers with the workflow.

### The signal

`POST /v2/workflows/{workflow_id}/advance`, with no body. It is not in the API docs.

1. The API reads the workflow and its nodes.
2. For each node with a job in progress, the API reads the result. If the job ended, it copies the final status to the node.
3. A node is ready when it is `pending`, its call was not started yet, and every node that it needs is `completed`. If its auto is off, it becomes `paused`.
4. For each ready node, one Firestore transaction marks the node as started. If two signals arrive together, only one of them makes the mark.
5. The API fills the edges with the IDs of the needed results. Then it makes the create call inside its own process, as the owner.
6. The API saves the ID of the new result on the node. If the endpoint rejects the call, the node is `failed` with the reason.
7. If the new result is already finished, the API sets the node to its status and goes back to step 3.
8. If a create call answers "too many jobs", the API removes the mark, the node stays `pending`, and the path answers 409. The queue then sends the signal again. The answer is not 429, because Cloud Tasks then slows the queue for every workflow. The first wait is 60 s, and the waits grow to 5 minutes. After 1 hour the queue stops.

### When a job ends

A job always ends with the worker writing a final status on the result, `completed` or `failed`. The signal is the next line.

1. The worker writes the final status, as today.
2. If the result has a workflow ID, the worker adds a signal for that workflow.

A job that fails reaches both lines: the worker catches the error, writes `failed`, and adds the signal.

If the process of the worker dies, for example out of memory, it reaches neither line. Cloud Tasks got no answer, so it calls the worker again, as it does today. The second call finds the result still `running`. It does not do the job again. It writes `failed` and adds the signal. This is the retry rule of PR #683.

If the worker cannot add the signal, it answers with an error. Cloud Tasks calls again. That call finds the result finished, does no work, and adds the signal.

Cloud Tasks calls a worker 4 times at most. If the fourth call dies, nothing writes `failed` and nothing adds the signal (#688).

## What is saved

These four values are new. None of them is in an API response.

| Where | Value |
|---|---|
| Result | The ID of the workflow that made it |
| Workflow | Whether the owner is a user or an application. Quotas need it. It is saved at Run. |
| Node | The mark that the call of this node was started |
| Node | The ID of the result that is still being made |

## When things go wrong

The server works only when Run is pressed or a signal arrives. So a workflow with no job in progress and no signal in the queue does not move until someone presses Run. Nothing tells the user.

These cases need nothing:

| Case | What happens |
|---|---|
| The same signal arrives twice | The second one finds nothing to start. |
| A node is removed or goes back to `waiting` while its job runs, or the workflow is deleted during a run | The API deletes the result of each job that did not end, and that stops the job. Finished results are kept. If a delete fails, the job finishes, and no node points to its result. |
| Someone else calls the signal path | The API does what a signal does. A wrong ID costs one Firestore read. |

These cases stop the workflow until Run is pressed:

| Case | What happens |
|---|---|
| A signal fails for more than 1 hour, because of "too many jobs" or because the API has an error | The queue stops sending it. The ready nodes stay `pending` and do not start. |
| A worker cannot add the signal in any of its 4 calls | The result is finished, but its node is not updated, and the nodes after it stay `pending` and do not start. |

Run does not repair these cases:

| Case | What happens |
|---|---|
| A worker dies on its fourth call (#688) | The result and its node stay `running`. The user must delete the result and press Run. |
| The API stops after it marks a node as started and before it saves the ID of the result | The node keeps its mark, stays `pending` and does not start. Run never removes a mark: it cannot tell this case from a call in progress, and a removed mark lets a second press of Run start the node twice. The user must change the node, which sets it back to `waiting`, and press Run. If the first call made a result, no node points to it, and the user deletes it by hand. |

## Changes outside the API code

- FastFuels-IaC#44: one new queue, `workflows-v2-queue`. It sends a failed signal again for about 1 hour: 15 tries, with waits from 60 s to 5 minutes. Two new environment values on every v2 service: `WORKFLOWS_QUEUE`, the name of the queue, and `API_URL`, the address of the API.
- The six workers: each calls `signal_workflow` one time, before the last `return` of its entry function. The function is in `services/lib/lib/jobs.py`, next to `retry_action`.
- The API: `httpx` is listed as a run-time dependency, for the calls inside the process. It is already installed, because `firebase-admin` needs it.

## Depends on

- PR #876 (issue #867), for the end-to-end test with the default QUIC-Fire workflow. It is open.

## Done when

The "Done when" list of #872 holds. Two more checks:

- [ ] Pressing Run twice starts no node twice.
- [ ] While a job works, `GET` of the workflow shows its node as `running` with the progress of the job.
- [ ] A request with no key to any other `/v2` path still gets 401.

## Not included

- Cancelling a running workflow.
- A change to the ingress of the API.
- Results that stay unfinished after a worker stops on its last try (#688).

## Open questions

None. The maintainer decided all of them on 2026-12-31.
