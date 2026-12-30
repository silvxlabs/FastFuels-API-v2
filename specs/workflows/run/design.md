# Spec: Run a workflow (#872), V1

Status: for review (2026-12-30). Delete this file before the PR of #872 merges.

This spec covers issue #872 only. It has three kinds of content, and it keeps them apart:

- "Agreed" holds decisions that the maintainer made, each with its date.
- "Engineering defaults" holds choices that follow from the agreed design. The maintainer did not review them one by one.
- "Open questions" holds choices that the maintainer did not make. Each has a recommended answer. Nothing that depends on an open question is built before the maintainer answers it.

The build plan is in `plan.md`, next to this file.

## Objective

A saved workflow does nothing today. After this issue, a user presses Run and the server makes every result of the workflow, in order, with no client connected.

A workflow is a saved graph of up to 50 nodes. About 15 nodes is typical. Each node is one `POST` create call to this API. An edge says that a node needs the result of an earlier node.

The user is anyone who can create a workflow: a signed-in person in the webapp, a script, or the SDK. Guest accounts cannot create workflows, so they cannot run one.

Success is the "Done when" list of #872, in "Success criteria" below.

## Agreed

### Rules from the workflow design

These rules were agreed before this spec. The dates are the dates of the decisions.

| Rule | Date |
|---|---|
| The server runs the workflow. If the user closes the browser, the work continues. | 2026-12-11 |
| Nothing runs while a workflow waits. A short server function starts the nodes that are ready, records what it started, and exits. It runs only when an event occurs. | 2026-12-11 |
| A failed node blocks only the nodes that depend on it. The other branches continue. | 2026-12-11 |
| The server makes each node call as the owner of the workflow. The call gets the same validation, quotas and weekly budgets as a direct call from that owner. | 2026-12-14 |
| A node starts only when every node that it needs is `completed`. | 2026-12-14 |
| A rerun of a node makes a new resource with a new ID. The nodes after it then take the new ID. | 2026-12-14 |
| V1 has no cancel. | 2026-12-14 |
| A workflow cannot run until it has every required input: each value with no default, and each uploaded file with the status `completed`. If an input is missing, the server rejects Run and lists what is missing. | 2026-12-16 |
| Edits only save. Only Run starts work. | 2026-12-28 |
| Run is `POST /v2/domains/{domain_id}/workflows/{workflow_id}/run`, with no body. It is safe to call twice. | 2026-12-28 |
| Run first checks the whole graph. Then it runs every node that is not `completed`. So Run also retries a failed node. | 2026-12-28 |
| A node has one of six statuses: `waiting`, `paused`, `pending`, `running`, `completed`, `failed`. | 2026-12-28 |
| A node with auto off becomes `paused` when its inputs are ready. To continue, the user turns auto on and presses Run. | 2026-12-28 |
| The workflow `status` is `draft` until someone presses Run, and then it is `started`. It changes only that once. | 2026-12-28 |
| A change to the request or the edges of a node sets that node and every node after it back to `waiting`. A new name does not. The node stays `waiting` until the next Run, even when its inputs are ready. | 2026-12-28 |
| A hand edit of a finished result keeps the edit. The edited node stays `completed`, and every node after it goes back to `waiting`. | 2026-12-28 |
| When a result is deleted or expires, its node and every node after it go back to `waiting`. | 2026-12-28 |
| The old result of a node stays visible until its replacement is `completed`. Then it is deleted, unless the workflow has "keep old results" on. | 2026-12-28 |
| Deleting a workflow keeps its results. | 2026-12-28 |

### How the server runs a workflow

The maintainer agreed to these five choices on 2026-12-30.

1. Signal. When a job ends, the worker adds one task to a new Cloud Tasks queue. This replaces the Firestore trigger of the earlier design.
2. Where the code runs. The task calls a private path on the API. The code there reads one workflow and starts every node that is ready.
3. Protection. The private path is on the API now, with no extra guard. It is outside `/v2`, so the load balancer does not forward to it. The ingress lock of the API (FastFuels-IaC#2) closes the run.app address later, on the maintainer's schedule. This issue does not wait for it.
4. Owner. The API makes each create call inside its own process, as the owner of the workflow. No key is needed.
5. Safety check. There is no periodic check. There is one timed retry, 60 s after the API answers "too many jobs".

The maintainer rejected two things on 2026-12-30: a second private service for the private path, and a token check on it.

## How it works

The maintainer saw these steps on 2026-12-30 with the five choices. The names of fields and functions are engineering defaults.

### Words

- Signal: a task in the queue that holds only a workflow ID. It means "look at this workflow now".
- Start code: one function that reads a workflow and its nodes, and starts every node that is ready. It gives the same result if it runs once or many times.
- Claim: a Firestore transaction that moves one node from `waiting` to `pending`. If two calls try together, only one wins.
- Stamp: three hidden IDs on a result (workflow, node, attempt). They say which node made the result.

### Run

1. The API finds the workflow of the caller. If there is none, it answers 404.
2. The API checks the whole graph. If it finds problems, it answers 422 with the list and changes nothing.
3. In one transaction, the API sets the workflow to `started` and saves whether the owner is a user or an application. It marks every node that is not `completed` as "Run asked for this node". A `failed` node goes back to `waiting`. A `paused` node goes back to `waiting` if its auto is on.
4. The API runs the start code, in the same request.
5. The API answers with the workflow. The first nodes are `pending`.

### From "job finished" to "next job started"

1. The worker writes `completed` or `failed` on the result, as today.
2. If the result has a stamp, the worker adds a signal for that workflow to the queue.
3. If the worker cannot add the signal, it returns an error. Cloud Tasks then delivers the job again. The worker sees that the result is finished, does no work, and adds the signal again. This needs PR #683.
4. Cloud Tasks calls the private path on the run.app address of the API.
5. The start code reads the workflow and its nodes. It trusts nothing in the call except the workflow ID.
6. For each node with a job in progress, the start code reads the result. If the job ended, it copies the final status to the node.
7. For each node that Run asked for, whose needed nodes are all `completed`, the start code makes a claim. If auto is off, the node becomes `paused` and is not claimed.
8. The winner of a claim fills the edges with the IDs of the needed results. Then it makes the create call inside the API process, as the owner.
9. The start code saves the ID of the new result on the node. If the endpoint rejects the call, the node is `failed` with the reason.
10. If the API answers "too many jobs", the node goes back to `waiting`, and the start code adds a signal with a 60 s delay.
11. If a result finished inside the create call, the start code repeats from step 6. Then it stops.

### What is saved

None of these fields is in an API response, except where an open question says so.

| Where | Field | Meaning |
|---|---|---|
| Workflow | `owner_access` | Whether the owner is a user or an application. Quotas need it. Saved at Run. |
| Node | `run_requested` | Run asked for this node, and no edit set it back since then. |
| Node | `attempt_id` | The ID of the current claim. |
| Node | `claimed_on` | The time of the current claim. |
| Node | `pending_resource_id`, `pending_resource_type` | The result that is still being made. |
| Node | `result_checksum` | The checksum of the result when the node finished. |
| Result | `workflow_run` | The stamp: `workflow_id`, `node_id`, `attempt_id`. Written in the same write that creates the result. |

### When things go wrong

| Case | What happens |
|---|---|
| The same signal arrives twice | The second call finds nothing to claim. |
| A signal is lost | The next signal, or the next Run, reads the whole workflow, so it repairs the gap. |
| Two needed nodes finish together | Both signals run the start code. Only one claim wins. |
| The API stops between a claim and its create call | The node has a claim and no result. After 60 s, the start code looks for a result with that attempt ID. If it finds one, it uses it. If not, it puts the node back to `waiting`. |
| An edit arrives while a create call is in progress | The edit clears the attempt ID in its own transaction. The save step sees that, and deletes the new result. |
| The workflow is deleted during a run | The next call finds no workflow and stops. Results are kept. |
| A node is removed during a run | The start code finds no node for that result and leaves the result alone. |
| The job slots are held by jobs outside the workflow | No signal will come from those jobs. The 60 s retry covers this case. |
| A worker stops on its last attempt and writes no status | The result stays unfinished, as it does today for a direct call. Issue #688 fixes that for all resources. The code of #688 must also send the signal. |
| Someone calls the private path with a workflow ID | The start code does what the next signal does. It returns no data. A wrong ID costs one Firestore read. |

## API contract

### New

| Call | Answer |
|---|---|
| `POST /v2/domains/{domain_id}/workflows/{workflow_id}/run`, no body | 200 with the workflow and all its nodes. 404 if the workflow is not the caller's. 422 with the list of problems. |
| `POST /internal/workflows/{workflow_id}/advance`, no body | 204 in every case, also for an unknown ID. Not in the API docs. Not under `/v2`. |

### Changed

| Call | Change |
|---|---|
| `PATCH .../workflows/{workflow_id}` with `nodes` | Applies the reset rules to each changed node, each removed node, and the nodes after them. A node that is sent again with no change keeps its status and its result. |
| `PATCH .../workflows/{workflow_id}/nodes/{node_id}` | Applies the reset rules when `path`, `body` or `edges` change. |
| `DELETE .../workflows/{workflow_id}/nodes/{node_id}` | Sets the nodes after the removed node back to `waiting`. |
| `GET .../workflows/{workflow_id}` | For a node with a job in progress, `status` and `progress` come from the result. |
| `DELETE /v2/domains/{domain_id}?force=true` | Deletes workflows first, so a running workflow cannot start a job in a domain that is being deleted. |
| Node in every response | New field `edited`. It is true after a hand edit of the result. |

### The check before a run

Run lists all of these problems and starts nothing until they are fixed:

- A required value is missing, or a value has the wrong type. The API validates each body with the request model of its endpoint.
- An edge names a field that the endpoint does not have. 38 of the 43 calls that can be nodes ignore unknown fields, so the ID is lost with no message.
- An edge points past the end of a list in the body.
- A name in braces in the path has no edge.
- An edge comes from a node that was removed.
- The export format in a path does not exist.
- A resource that a node uses by a plain ID does not exist or is not `completed`. This covers uploaded files.

## Engineering defaults

The maintainer did not review these one by one. Each stands unless the maintainer objects.

| Topic | Default |
|---|---|
| Queue | `workflows-v2-queue`, with 4 attempts and a 60 s wait between them, as the worker queues have. |
| How a worker sends the signal | A small wrapper around the entry function of each worker. After the handler returns, the wrapper reads the result once. If the result is finished and has a stamp, it adds the signal. |
| How the stamp is written | The API holds the stamp in the same request context as the owner. The one function that writes a new result document adds it. All 43 calls use that function. |
| Stored status of a node | The node is stored as `pending` from the claim until the job ends. A `GET` of one workflow reads the result and shows `running` and the progress. A list of workflows counts the stored statuses. |
| A failed result | It is kept, as normal data. The next Run makes a new result. |
| Retry after "too many jobs" | At most one delayed signal for each workflow in each minute. After one hour, the node is `failed` with the reason. |
| A claim with no result | The start code waits 60 s before it treats the claim as lost. |
| Deleted, expired and hand-edited results | The start code finds them at Run and at each signal. A `GET` does not change anything. |
| Hand edits | Found only for grids, inventories and point clouds, because only they have a `checksum`. |
| Answer of the private path | 204 for every call, so that Cloud Tasks does not send a signal again without need. |

## Tech stack

- Python 3.13, FastAPI, Pydantic, Firestore, Cloud Tasks, Cloud Run. No new service and no new product.
- New run-time dependency of the API: `httpx`, for calls inside the process. It has no GDAL dependency.
- The six workers already depend on `google-cloud-tasks`.

## Commands

Run each command from the directory that it names.

```bash
# services/api: start the local server that router tests need
uv run python -m api.main

# services/api: workflow tests
uv run pytest tests/resources/workflows -v

# services/api: all API tests before the PR
uv run pytest tests -v

# services/griddle (and each other worker): worker tests
uv run pytest tests/ -v

# repository root: lint and format, as the pre-commit hooks do
pre-commit run --all-files
```

## Project structure

```
services/api/api/acting.py                       new: the acting owner and the stamp of one call
services/api/api/auth.py                         reads the acting owner first
services/api/api/db/documents.py                 the stamp on a new result
services/api/api/app.py                          the private router, outside /v2
services/api/api/resources/workflows/run.py      new: Run, the start code, the claim
services/api/api/resources/workflows/validate.py the check before a run
services/api/api/resources/workflows/router.py   the Run endpoint and the reset rules
services/api/api/resources/workflows/storage.py  node writes with no workflow lock
services/api/api/resources/domains/router.py     workflows first in a forced delete
services/api/tests/resources/workflows/          tests
services/lib/lib/workflow_signal.py              new: the signal, for the workers
services/<worker>/<worker>/main.py               the wrapper, in six workers
FastFuels-IaC stacks/v2/locals.tf                the queue and two environment names
```

## Code style

The repository rules in `CLAUDE.md` apply: direct imports, no comment banners, configuration from `lib.config`, terse docstrings. The owner mechanism follows the pattern of `skip_dispatch` in `api/tasks.py`:

```python
acting_owner: ContextVar[ActingOwner | None] = ContextVar("acting_owner", default=None)


async def authenticate_user(request: Request, api_key=..., bearer=...) -> Request:
    owner = acting_owner.get()
    if owner is not None:
        request.state.id = owner.id
        request.state.access = owner.access
        request.state.is_guest = False
        return request
    ...


async def call_as_owner(
    app: ASGIApp, owner: ActingOwner, path: str, body: dict
) -> httpx.Response:
    """Make one create call inside this process, as ``owner``."""
    token = acting_owner.set(owner)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://api") as client:
            return await client.post(path, json=body)
    finally:
        acting_owner.reset(token)
```

A toy test on 2026-12-30 showed that this pattern works: 100 calls at the same time did not mix owners, and a call with no key still got 401.

## Testing strategy

- Unit tests, with no server: the check before a run, filling edges, the reset rules, and which nodes are ready.
- Integration tests, with Firestore: the claim with two calls at the same time, and the lost claim.
- Router tests, against the local server: Run, the private path, and the four edit calls. They send the skip-dispatch header, so no worker runs. A test ends a job by writing the status on the result, and then calls the private path.
- Worker tests: the wrapper sends a signal only for a finished result with a stamp, and returns an error if it cannot.
- End to end, after deploy: the default QUIC-Fire workflow with no client connected.
- The full API suite runs locally before merge, because CI deploys before it tests.

## Boundaries

Always:

- Write node statuses to the node documents only, not through `edit_nodes`. `edit_nodes` locks the whole workflow.
- Keep each create call on the same endpoint code as a direct call.
- Run the full API test suite locally before merge.

Ask first:

- Any change to the ingress of the API.
- Any new dependency other than `httpx`.
- Any change to `services/lib` beyond the signal helper, because a change there redeploys every service.
- Any change to a create endpoint itself.

Never:

- Use the `X-CloudTasks-*` headers as proof of the caller. Anyone can set them.
- Put a key or a secret in a task or in a workflow document.
- Add a timer, a poll loop or a second service.
- Import a `lib` module that needs GDAL into the API.

## Success criteria

From #872:

- [ ] The default QUIC-Fire workflow runs from start to finish with no client connected.
- [ ] It works with default settings on a domain that is not padded. This needs #867.
- [ ] After a change to one finished node, Run makes only that node and the nodes after it again.
- [ ] When one node fails, the other branches finish, and a second Run finishes the rest.
- [ ] Two nodes that finish at the same moment start the next node once.
- [ ] A node with auto off pauses, and continues after auto is turned on and Run is pressed.

Added by this spec:

- [ ] Pressing Run twice starts no node twice.
- [ ] A result that a workflow made has the same owner, quotas and weekly budget count as a direct call.
- [ ] A request with no key to any `/v2` path still gets 401.
- [ ] A direct call to a create endpoint, outside a workflow, sends no signal.
- [ ] When all job slots are held by jobs outside the workflow, the waiting node starts within about 60 s after a slot is free.

## Out of scope

- Cancelling a running workflow.
- Nodes that change an existing result in place.
- The ingress lock of the API (FastFuels-IaC#2).
- Results that stay unfinished after a worker stops on its last attempt (#688).
- A check that the data exists at the location of the domain. The endpoint rejects the node at its turn.

## Open questions

The maintainer did not decide these. The plan names the slices that wait for each answer.

| # | Question | Recommended answer |
|---|---|---|
| 1 | A node is `completed`, but a hand edit of its result is unfinished or failed when Run is pressed. Does Run reject the whole workflow, as #872 says, or hold back only the nodes after it? | Hold back only the nodes after it. The node takes the status of its result. This fits "a failed node blocks only the nodes that depend on it". |
| 2 | When a rerun replaces a result that was edited by hand, is the old result kept? | No special rule. "Keep old results" decides, and the webapp warns first, as agreed on 2026-12-14. |
| 3 | Can a grid copy or an inventory copy be a node? #871 allows it today. | Leave copies out of V1. A copy runs inside the API, so the start code waits for the whole copy. A copy has little use until edit nodes exist. |
| 4 | A node is removed while its job runs. What happens to the job? | Nothing. The job finishes, and the result is kept as normal data. The API docs say that today. |
| 5 | The owner's API key is revoked or expires during a run. Does the run continue? | Yes, like any job that is already queued. Suspending the account still stops it, because each create call checks quotas. |
| 6 | A node is edited while its job runs. The accepted default says that the job finishes and its result is thrown away. The API can also delete the unfinished result at the edit, which stops the job and frees its job slot. | Delete the unfinished result at the edit. It costs less, and the rerun does not wait for a job whose result nobody will use. |
| 7 | What is the format of the list of problems that Run returns? | The list format of FastAPI: each problem has `loc`, `msg` and `type`. `loc` starts with `nodes` and the node ID. The webapp reads this format today. |
| 8 | How does a client tell a `waiting` node that needs Run from one that starts by itself? | Show `run_requested` on each node, as a field that only the server sets. |
| 9 | What is the tag that a workflow puts on its results? | `workflow:{workflow_id}`, added to the `tags` of each create call. |
| 10 | Does PR #683 merge before this work? | Yes. The signal changes the same lines in all six workers, and step 3 of the signal needs it. |
