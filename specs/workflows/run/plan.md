# Plan: run a workflow (#872)

Source spec: `specs/workflows/run/design.md`. Delete this file before the PR of #872 merges.

Paths are relative to the repository root. `A/` means `services/api/api/`. `T/` means `services/api/tests/`. "Inferred" marks a claim that I did not read in code or run. The tasks are the slices in this file. They are not copied to separate issues.

## Read this first

- The spec and this plan are for review. No slice starts before the maintainer approves them.
- Ten questions are open (spec, "Open questions"). Each slice names the questions that it waits for. Slices 0, 2, 3a and 3b wait for none.
- PR #683 is still open. The worker signal (slices 6a and 6b) changes the same lines in all six workers, and it needs the retry rule of #683. See question 10.
- The end-to-end test (slice 9) needs #876 (alignment, issue #867) and #899 (live fuel moisture, issue #870) deployed. Both PRs are open today.
- This issue needs one FastFuels-IaC change: one queue and two environment names (slice 0).
- The ingress lock of the API is not part of this plan. The private path is reachable on the run.app address until FastFuels-IaC#2 is done. The maintainer accepted that on 2026-12-30.
- The local workflow design (`specs/workflows/design.md` in the main checkout, not tracked) and the body of #872 still describe a Firestore trigger. I did not change them.

## 1. Summary

Run arms the nodes of a workflow and calls one function, the start code. The start code reads the workflow, claims every node that is ready, and makes each create call inside the API process as the owner. When a job ends, its worker adds a task that calls the start code again through a private path. Nothing runs between those events.

There are 14 slices: 1 in FastFuels-IaC, 1 that is another PR (#683), and 12 here.

### Decisions that shape the slices

| Topic | Decision | Reason |
|---|---|---|
| Where the start code lives | New module `A/resources/workflows/run.py` | `router.py` has 733 lines and only saves. `validate.py` keeps the checks. |
| Who writes statuses | The start code writes node documents only, with no workflow lock | A test in #871 showed edits of 3.0 to 4.6 s with the lock, and 0.4 to 0.7 s without it. |
| Start once | One transaction for each node. It reads the node and the nodes that it needs, then writes `pending` and a new `attempt_id` | The database is `PESSIMISTIC` (FastFuels-IaC `stacks/data/firestore.tf`), so one of two claims waits and then sees `pending`. |
| Calls as the owner | `httpx.ASGITransport` on the running app, with the owner in a `ContextVar` | Same endpoint code, checks and quotas as a direct call. No key exists. Same style as `skip_dispatch` (`A/tasks.py:30`). |
| The app object | Passed in from `request.app` | `run.py` cannot import `api.app`, because `api.app` imports the workflow router. |
| Home of the `ContextVar` | New module `A/acting.py` | `A/auth.py` and `A/db/documents.py` both read it. A small module avoids an import loop. |
| Stamp | `set_document_async` adds `workflow_run` when a call acts as an owner | It is the one function that writes a new result. 40 of the 43 node calls use it in the handler, and the 3 concatenate calls use it in `A/resources/features/concatenate.py:204`. |
| Worker signal | A wrapper around the entry function, in `services/lib/lib/workflow_signal.py` | Griddle has 4 places that write a final status (`services/griddle/griddle/main.py`). Inferred: the other five workers are similar. One wrapper covers all of them, and the retry path of #683. |
| Address of the API for workers | Environment name `API_URL`, set by Terraform on the six workers | The workers have no code that looks up a service address. Inferred: Terraform can read the address of the API service for this. |
| Address of the API for the API | `_get_service_target` (`A/tasks.py:55`) | The API already uses it for the workers. |
| Tests of the private path | Router tests call it on the local server | Patches do not reach the server in router tests. |

### What I measured on 2026-12-30

| Fact | Value |
|---|---|
| Calls that can be nodes | 43. All accept `tags`. None has a dependency beyond auth and the domain check. |
| Time of a create call on the live API | Median 0.07 s, 90th percentile 0.15 s, 99th percentile 0.41 s (3,000 requests) |
| Time from "task added" to "task delivered" | Median 8 ms, 90th percentile 0.86 s, 99th percentile 3.0 s (1,613 tasks) |
| ID fields in the 43 request models | 14 names. Each ends in `grid_id`, `inventory_id`, `feature_id`, `feature_ids`, `layerset_id` or `point_cloud_id`. |
| Toy test of the owner mechanism | Passed: 100 calls at once did not mix owners, a call with no key got 401, and background work finished before the call returned. |

Not measured: the whole path from "job finished" to "next job started", and the owner mechanism on the real endpoints. Slice 2 measures the second one.

## 2. Slices

Order: 0 and 1 first, at the same time. Then 2, 3a, 3b, 4a, 4b, 5 in that order. Then 6a and 6b. Then 7a, 7b and 7c in any order. Then 8 and 9.

Setup: the worktree has no `.env`. Add one at its root. Start the server from `services/api` with `uv run python -m api.main`. Router tests need it.

All slices from 2 to 8 go in one PR from this branch. The branch merges once, when the feature is complete.

### Slice 0: queue and environment names (FastFuels-IaC)

- Goal: the queue exists, and every service knows its name before the API code deploys.
- Files: `stacks/v2/locals.tf`. Add a `queue` block to the `api` workload, named `workflows-v2-queue`, with the values of the worker queues (4 attempts, 60 s). Add `WORKFLOWS_QUEUE = "api"` to `queue_env`. Add `API_URL` to the six workers.
- Acceptance:
  - `terraform plan` shows one new queue and new environment values, and no other change.
  - `API_URL` is not set on the API itself. Inferred: that makes a loop in Terraform.
- Verify: after apply, `gcloud tasks queues describe workflows-v2-queue --location us-west1` shows 4 attempts.
- Note: new environment values make a new revision of every v2 service.
- Depends on: nothing. Size: S. Safe alone: yes. Merge first.

### Slice 1: PR #683 merges (not on this branch)

- Goal: a Cloud Tasks retry of a finished job does no work and returns 200.
- Acceptance: #683 is in `main`, and this branch is rebased on it.
- Waits for: question 10.

### Slice 2: calls as the owner (riskiest)

- Goal: code inside the API makes a create call as a named owner, with no key, and the new result carries the stamp.
- Files:
  - `A/acting.py` (new): `ActingOwner` (owner ID, access, stamp) and the `acting_owner` variable.
  - `A/auth.py`: `authenticate_user` reads `acting_owner` first.
  - `A/db/documents.py`: `set_document_async` adds `workflow_run` from the stamp.
  - `A/resources/workflows/run.py` (new): `call_as_owner(app, owner, path, body)`. It forwards the skip-dispatch header when the outer request has it.
  - `services/api/pyproject.toml` and `uv.lock`: `httpx` as a run-time dependency.
  - `T/resources/workflows/test_run_calls_integration.py` (new).
- Acceptance:
  - A call as an owner makes a result with that `owner_id`, and counts against that owner's limits and weekly budget.
  - Exactly one document carries the stamp of one call. A direct call writes no stamp.
  - A rejected call (422, 429) comes back as a response, not as an exception.
  - On the live local server, a request with no key still gets 401, also while calls as an owner run.
- Verify:
  - `uv run pytest tests/resources/workflows/test_run_calls_integration.py -v` with one call for each result type (grid, inventory, feature, point cloud, export).
  - `uv sync --frozen --no-dev` and then `uv run --no-sync python -c "import api.app"`. This proves that `httpx` is not only a dev dependency.
- Depends on: nothing. Size: M.

### Checkpoint A: after slice 2

- [ ] The tests of slice 2 pass, and the full API suite passes.
- [ ] The maintainer sees the result before the start code is built on it.

### Slice 3a: ready nodes, edges and the claim (no endpoint)

- Goal: the pure rules and the one transaction, with tests.
- Files:
  - `A/resources/workflows/run.py`: `ready_nodes(nodes)`, `fill_edges(node, results)`, `nodes_after(nodes, ids)`.
  - `A/resources/workflows/storage.py`: `claim_node(ref, node_id)` and `write_node(ref, node_id, changes, attempt_id)`. Neither reads the workflow document.
  - `A/resources/workflows/validate.py`: the result type of a route, from its response model.
  - `T/resources/workflows/test_run.py` (new), `T/resources/workflows/test_storage_integration.py`.
- Acceptance:
  - A node is ready only if Run asked for it, it is `waiting`, and every node that it needs is `completed` with a result.
  - `fill_edges` fills body fields, nested fields and names in braces in the path.
  - Twenty claims of one node at the same time give one winner.
- Verify: `uv run pytest tests/resources/workflows/test_run.py tests/resources/workflows/test_storage_integration.py -v`.
- Depends on: 2. Size: M.

### Slice 3b: the start code and the private path

- Goal: one call to the private path starts every ready node of a workflow, once.
- Files:
  - `A/resources/workflows/run.py`: `advance(app, workflow_id)`: read, copy final statuses, claim, call, save, repeat.
  - `A/resources/workflows/router.py`: `internal_router` with `POST /workflows/{workflow_id}/advance`.
  - `A/app.py`: include `internal_router` under `/internal`, with no auth dependency and `include_in_schema=False`.
  - `T/resources/workflows/test_advance_router.py` (new).
- Acceptance:
  - A call for an unknown ID, or for a `draft` workflow, answers 204 and writes nothing.
  - Two calls at the same time start each ready node once.
  - A rejected create call sets the node to `failed` with the reason of the endpoint.
  - A claim that is older than 60 s with no result is found again: the start code uses the result with that attempt ID, or puts the node back to `waiting`.
  - The path is not in `/v2/openapi.json`.
- Verify: router tests set up a workflow in Firestore, send the skip-dispatch header, end a job by writing the status on the result, and call the private path.
- Depends on: 3a. Size: M.

### Slice 4a: the check before a run

- Goal: one function returns every problem of a workflow as a list.
- Files: `A/resources/workflows/validate.py` (`check_run`), `T/resources/workflows/test_validate.py`.
- Acceptance:
  - Each of the seven problems in the spec ("The check before a run") is found, and each names its node and field.
  - Body validation uses the request model of the route, with a stand-in ID in each field that an edge fills.
  - The check of plain IDs uses the name of the field to find the collection. A test pins the 14 names, so a new name fails the test.
  - A workflow with no problem returns an empty list.
- Verify: `uv run pytest tests/resources/workflows/test_validate.py -v`.
- Depends on: 3a. Size: M.
- Waits for: question 1 (a hand edit that is not finished) and question 7 (the format).

### Slice 4b: the Run endpoint

- Goal: `POST .../run` checks, arms the nodes, and starts the first ones.
- Files: `A/resources/workflows/router.py`, `A/resources/workflows/schema.py`, `A/resources/workflows/examples.py`, `T/resources/workflows/test_run_router.py` (new).
- Acceptance:
  - Run on a workflow with problems answers 422 with the list, and changes nothing.
  - Run sets `started`, saves `owner_access`, marks the nodes, and answers 200 with the first nodes `pending`.
  - A second Run starts nothing twice.
  - A node with auto off becomes `paused`. After auto is on and Run is pressed, it starts.
- Verify: `uv run pytest tests/resources/workflows/test_run_router.py -v`, and `T/test_openapi.py`.
- Depends on: 3b, 4a. Size: M.
- Waits for: question 8 (whether `run_requested` is shown).

### Checkpoint B: after slice 4b

- [ ] On the local server, a three-node workflow runs to the end when the test ends each job by hand.
- [ ] The full API suite passes.
- [ ] The maintainer reviews the Run response and the list of problems.

### Slice 5: reset rules in the edit calls

- Goal: an edit sets the right nodes back to `waiting`, in the same transaction as the edit.
- Files: `A/resources/workflows/router.py` (`replace`, `change`, `remove`), `A/resources/workflows/run.py` (`reset(nodes, changed_ids)`), `T/resources/workflows/test_nodes_router.py`, `T/resources/workflows/test_router.py`.
- Acceptance:
  - A change of `path`, `body` or `edges` resets that node and every node after it. A change of `name`, `group` or `auto` resets nothing.
  - A removed node resets the nodes after it.
  - In `PATCH .../workflows/{workflow_id}` with `nodes`, a node that is sent again with no change keeps its status and its result.
  - A reset clears `run_requested` and `attempt_id`, and keeps `resource_id`.
- Verify: the two router test files, with one test for each of the four edit calls.
- Depends on: 4b. Size: M.
- Waits for: question 6 (the unfinished result of an edited node) and question 4 (the job of a removed node).

### Slice 6a: the signal helper

- Goal: one function sends the signal for a finished result with a stamp.
- Files: `services/lib/lib/workflow_signal.py` (new), `services/lib/lib/config.py` (`WORKFLOWS_QUEUE`, `API_URL`), `services/lib/pyproject.toml` (an extra for `google-cloud-tasks`), `.env.example`, a test next to the other lib tests.
- Acceptance:
  - No signal for a result with no stamp, an unfinished result, or a missing result.
  - One task for a finished result with a stamp. Its address is `{API_URL}/internal/workflows/{workflow_id}/advance`.
  - If the task cannot be added, the helper raises.
- Verify: the lib tests of this file.
- Depends on: 0. Size: S.
- Note: a change in `services/lib` redeploys every service once.

### Slice 6b: the wrapper in six workers

- Goal: every worker sends the signal after its handler returns.
- Files: `main.py` of etcher, exporter, griddle, lakitu, standgen and treevox, and the `pyproject.toml` and `uv.lock` of each. The change is the same in each worker.
- Acceptance:
  - A job with no stamp behaves as today, with one extra document read.
  - A finished job with a stamp sends one signal. If the signal fails, the worker returns 500, and the retry sends it again and does no other work.
  - An unexpected error still returns 500 and sends no signal.
- Verify: `uv run pytest tests/ -v` in each worker.
- Depends on: 1, 6a. Size: L in files, S in logic.

### Checkpoint C: after slice 6b

- [ ] All worker suites pass.
- [ ] The branch is checked with real signals before merge. This needs a deployed test service. Ask the maintainer first.

### Slice 7a: the new result replaces the old one

- Goal: when a rerun finishes, the node points to the new result.
- Files: `A/resources/workflows/run.py`, `A/resources/workflows/router.py` (`get_workflow`), tests.
- Acceptance:
  - The node keeps the old `resource_id` until the new result is `completed`.
  - Then the old result is deleted, unless `keep_old_results` is true.
  - Each result has the tag of the workflow.
  - `GET` of one workflow shows the live `status` and `progress` of a node with a job in progress.
- Depends on: 5. Size: M.
- Waits for: question 2 and question 9.

### Slice 7b: hand edits, deleted results and expired results

- Goal: the start code sees a result that changed or went away after its node finished.
- Files: `A/resources/workflows/run.py`, `A/resources/workflows/schema.py` (`edited`), tests.
- Acceptance:
  - A missing result sets its node and the nodes after it back to `waiting`.
  - A new `checksum` on a grid, an inventory or a point cloud sets `edited` to true, keeps the node `completed`, and sets the nodes after it back to `waiting`.
  - Both are found at Run and at each signal. A `GET` changes nothing.
- Depends on: 5. Size: M.
- Waits for: question 1.

### Slice 7c: the retry after "too many jobs"

- Goal: a node that found no free job slot starts later with no client.
- Files: `A/resources/workflows/run.py`, `A/tasks.py` (a task with a delay and a name), tests.
- Acceptance:
  - A 429 with `Retry-After` puts the node back to `waiting` and adds one task with a 60 s delay.
  - A workflow has at most one such task for each minute.
  - After one hour without a slot, the node is `failed` with the reason.
  - Any other 429 sets the node to `failed` at once.
- Depends on: 3b. Size: S.

### Slice 8: domain delete, copies and docs

- Goal: the small rules that are left, and the API docs.
- Files: `A/resources/domains/router.py` (`CHILD_RESOURCES` order), `A/resources/workflows/validate.py` (`can_be_node`), docstrings in `A/resources/workflows/router.py`, tests.
- Acceptance:
  - A forced domain delete removes workflows before results.
  - If question 3 is answered "leave copies out", the two `/duplicate` routes cannot be nodes, and the test that pins the routes changes with it.
  - The docstrings no longer say that nothing starts a job.
- Depends on: 4b. Size: S.
- Waits for: question 3.

### Slice 9: end to end

- Goal: the "Done when" list of #872 holds on a deployed service.
- Acceptance: the default QUIC-Fire workflow runs from start to finish with no client connected, on a domain that is not padded.
- Verify: a script creates the workflow, presses Run, disconnects, and reads the workflow later.
- Depends on: all slices, #876 and #899.

## 3. "Done when" map

| "Done when" of #872 | Slices |
|---|---|
| The default QUIC-Fire workflow runs with no client connected | 6b, 9 |
| It works on a domain that is not padded | 9, with #876 |
| A change to one finished node reruns only that node and the nodes after it | 5, 7a |
| One node fails, the other branches finish, and a second Run finishes the rest | 3b, 4b |
| Two nodes that finish at the same moment start the next node once | 3a, 3b |
| A node with auto off pauses, and continues after auto is on and Run is pressed | 4b |

## 4. Risks

| Risk | Evidence | Handling |
|---|---|---|
| The owner mechanism fails on a real endpoint | Only a toy test passed | Slice 2 is first, with one call for each result type |
| `httpx` is missing in the production image | PR #235 failed that way with another package | The `--no-dev` import check in slice 2 |
| A create call writes two documents, and both get the stamp | 40 handlers call `set_document_async` directly. I did not read all 43 handlers line by line | The "exactly one document" test in slice 2 |
| A signal is lost after the status is written | Two writes in order, with no transaction across them | The worker returns 500, and #683 makes the retry safe. The next Run also repairs it |
| A claim is lost when the API stops | A window of about 0.1 s for each node | The 60 s rule in slice 3b |
| A slow create call makes the 60 s rule start a second result | Copies run inside the request. I did not measure how long a large copy takes | Question 3. The result with the attempt ID is used if it exists |
| A workflow tag makes a body go over 50 tags | `tags` has `max_length=50` | The check before a run reports it |
| The private path is open on the run.app address | Ingress is `all` today | Accepted on 2026-12-30. The path takes only an ID and returns no data |
| CI deploys before tests run | `.github/workflows/api.yml`, job `test` needs `deploy` | Run the full suites locally. Use checkpoint C |
| One lib edit redeploys all services | `services/lib/**` is in every service workflow | One small file, in slice 6a only |
| Local tests reach the production queue | Inferred: `.env` names the production project | Router tests send the skip-dispatch header. The helper of slice 6a is tested with a fake client |

## 5. Effects on other repositories (findings only)

These are for the maintainer to decide. I opened no issue.

- Breaking changes to the API contract: none for calls that exist. The workflow endpoints are marked "preview". Two behaviors change: an edit of a node now sets nodes back to `waiting`, and question 3 can remove copies from the calls that can be nodes.
- FastFuels-IaC: slice 0 is required. FastFuels-IaC#2 (the ingress lock) can later note that it also closes the private path.
- Docs (FastFuels-Web): the workflow pages planned in FastFuels-Web#481 need Run, the six statuses, the list of problems and `edited`. No page that exists becomes wrong.
- Python SDK: needs a method for Run, planned in fastfuels-sdk-python#291. The new node field `edited` is an addition.
- Webapp client: needs a new build for Run and the new field. The webapp work is FastFuels-Web#480.

## 6. Questions for the maintainer

The ten open questions are in the spec, with a recommended answer for each. Two more are about this plan:

1. Is `API_URL` an acceptable environment name for the address of the API on the workers?
2. For checkpoint C, can I deploy a test copy of the API and one worker, and remove them after the check?

### Critical files

- `services/api/api/resources/workflows/router.py`
- `services/api/api/resources/workflows/storage.py`
- `services/api/api/resources/workflows/validate.py`
- `services/api/api/auth.py`
- `services/api/api/tasks.py`
- `services/api/api/db/documents.py`
- `services/griddle/griddle/main.py` (the pattern for the other five workers)
