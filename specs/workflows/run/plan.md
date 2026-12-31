# Plan: Run a workflow (#872)

Source spec: [design.md](design.md), approved on 2026-12-31. Delete this file before the PR of #872 merges.

## Summary

Ten tasks on one branch and one PR (#920). Tasks 1 to 7 are API code. Task 8 is the six workers. Task 0 is in FastFuels-IaC and must be live before the PR merges.

Before task 1, merge `main` into the branch. The branch is behind `main`, and it needs `retry_action` from #683.

## Choices that shape the tasks

The spec says what the server does. These five points say how the code does it. Each one follows a pattern that the code has today.

1. A call "as the owner" uses a context value, like `skip_dispatch` in `api/tasks.py`. The start code sets the owner in the value and calls the app inside the process with `httpx`. `authenticate_user` reads the value first. A request from outside cannot set it.
2. The workflow ID gets on a new result in the same way. `set_document_async` adds `workflow_id` when the context value is set. No create endpoint changes.
3. Before the start code starts a node, it reads the results that the node needs. A result that is not `completed` holds the node back. This one read covers a hand edit in progress, a failed hand edit and a result that is gone.
4. A deleted or expired result is noticed at Run and at point 3, not at the moment of the delete. Until then its node says `completed`.
5. The tests need no worker and no queue. They use the skip header that exists (`X-FastFuels-Skip-Dispatch`), write the status of a result by hand, and call `advance` themselves.

## Tasks

### Task 0: queue and environment values (FastFuels-IaC)

FastFuels-IaC#44. One new queue for signals, `workflows-v2-queue`: 15 tries, with waits from 60 s to 5 minutes, which is about 1 hour. Two new values on every v2 service: `WORKFLOWS_QUEUE` and `API_URL`.

- [x] The queue exists with these values.
- [x] The seven services have the two values.

Check: `gcloud tasks queues describe` shows the retry values. The maintainer merges the PR, and the merge applies it.

### Task 1: a create call as the owner, inside the API

This is the part with the most risk, so it is first. Add the two context values of choices 1 and 2, and one function that makes a call inside the process as a given owner. List `httpx` in the run-time dependencies. It is already installed, because `firebase-admin` needs it, so no new package enters the image.

- [x] A test makes one grid with no key. The grid has the right `owner_id` and the `workflow_id`.
- [x] The call counts toward the quotas of the owner, and answers 429 when the owner is over a job limit.
- [x] A request from outside with no key still gets 401.

Check: `uv run pytest tests/resources/workflows/test_calls.py -v`
Files: `api/auth.py`, `api/db/documents.py`, `api/resources/workflows/calls.py` (new), `pyproject.toml`, tests. Size: M.

### Task 2: the signal function

`signal_workflow(result)` in `services/lib/lib/jobs.py`, next to `retry_action`. If the result has no `workflow_id`, it does nothing. If it has one, it adds one task to the queue. The task calls `POST {API_URL}/v2/workflows/{workflow_id}/advance`. Two new names in `lib/config.py`. No worker calls it yet.

- [x] No workflow ID: no task. A workflow ID: one task with the right address.
- [x] An error from Cloud Tasks leaves the function as an error.

Check: `cd services/lib && uv run pytest tests/test_jobs.py -v`
The six worker images do not have `google-cloud-tasks` today: each worker lists it only for tests. So `lib` gets an extra named `tasks`, and each worker adds it to its `lib[...]` line.

Files: `lib/jobs.py`, `lib/config.py`, `.env.example`, tests, and `pyproject.toml` with `uv.lock` of `lib` and of the six workers. Size: M.

### Task 3: the start code and the `advance` path

`advance(workflow_id)` does the steps of "The signal" in the spec. The path `POST /v2/workflows/{workflow_id}/advance` is on a router with no key check, and it is not in the API docs. The start code writes to the node documents only, not through `edit_nodes`, which locks the whole workflow.

- [x] A node starts when the nodes that it needs are `completed`. With auto off, it becomes `paused`. A rejected call makes it `failed` with the reason.
- [x] Two `advance` calls at the same time start a node one time.
- [x] "Too many jobs" answers 429 and the node stays `pending`. A concatenate node finishes in the same call, and the node after it starts.

Check: `uv run pytest tests/resources/workflows/test_advance.py -v` (local API server running)
Files: `api/resources/workflows/run.py` (new), `storage.py`, `router.py`, `api/app.py`, tests. Size: M. Needs: 1.

### Task 4: the check before a run

One function that returns every problem of a workflow in the `loc`, `msg`, `type` format. It checks each body against the model of its endpoint, and it checks the items in "The check before a run" of #872.

- [x] Each item of the list in #872 has a test that gives a problem with the node ID in `loc`.
- [x] A workflow with three problems returns three problems.
- [x] The default QUIC-Fire workflow returns none.

Check: `uv run pytest tests/resources/workflows/test_check.py -v`
Files: `api/resources/workflows/check.py` (new), tests. Size: M.

### Task 5: the Run endpoint

`POST /v2/domains/{domain_id}/workflows/{workflow_id}/run`. It runs the check, sets a node whose result is gone back to `waiting` with the nodes after it, saves the kind of owner, sets the nodes to `pending`, adds one signal and answers with the workflow.

- [ ] Problems give 422 with the list, and nothing changes.
- [ ] Run twice starts no node twice.
- [ ] After a result is deleted, Run makes it again.

Check: `uv run pytest tests/resources/workflows/test_run.py -v`
Files: `run.py`, `router.py`, `schema.py`, tests. Size: M. Needs: 2, 3, 4.

### Task 5b: `running` and progress when a workflow is read

Agreed point 14 of the spec. `GET` of one workflow reads the results of the nodes that have a job in progress, with one `get_all` call, and shows their status and progress on the nodes of the answer. Nothing is saved.

- [ ] A node whose result says `running` with a progress value shows both in `GET` of the workflow. The saved node still says `pending`.
- [ ] The counts of nodes in the answer agree with the nodes.
- [ ] A workflow with no job in progress makes no extra read.

Check: `uv run pytest tests/resources/workflows/test_run.py -v`
Files: `router.py`, `storage.py` or `run.py`, tests. Size: S. Needs: 3.

### Checkpoint A: after tasks 5 and 5b

- [ ] A test runs a workflow of three nodes from Run to the end, with the test in the place of the workers.
- [ ] All workflow tests of #871 still pass.
- [ ] The maintainer looks at the code before the next tasks.

### Task 6: changes after a run

A change of the path, the body or the edges of a node sets it and the nodes after it back to `waiting`. Removing a node sets the nodes after it back. A rename sets nothing back. A hand edit (three calls: grid modifications, inventory modifications, inventory treatments) sets `edited` on the node and sets the nodes after it back.

- [ ] Each of the four cases has a test.
- [ ] Changing one finished node and pressing Run makes only that node and the nodes after it again.
- [ ] Run during a hand edit is accepted, and the nodes after it start when the edit ends.

Check: `uv run pytest tests/resources/workflows -v`
Files: `run.py`, `router.py`, `schema.py`, the three edit routers, tests. Size: M. Needs: 5.

### Task 7: deleted results

One function deletes a result as the owner, through the delete endpoint of its type. Three uses: the old result when the new one is ready (unless `keep_old_results`), the result of a job that did not end when its node is removed or goes back to `waiting`, and the same when the workflow is deleted.

- [ ] Each of the three uses has a test.
- [ ] A finished result is kept in every case, and so is a result under a hand edit.
- [ ] A delete that fails does not fail the request.

Check: `uv run pytest tests/resources/workflows -v`
Files: `calls.py`, `run.py`, `router.py`, tests. Size: M. Needs: 6.

### Task 8: the six workers

Each worker calls `signal_workflow` one time, before the last `return` of its entry function.

- [x] In each worker, a result with a workflow ID gives one signal on the "run", "fail" and "skip" paths.
- [x] In each worker, an error from the signal gives an answer that is not 200.

Check: `uv run pytest tests/ -v` in each of the six worker folders.
Files: six `main.py` files and their tests. Size: M (the same two lines six times). Needs: 2.

### Task 9: copies, domain delete and docs

- [ ] Saving a workflow with a copy node is rejected. The copy code does not carry the `workflow_id` of its source to the copy.
- [ ] A forced domain delete deletes the workflows first.
- [ ] The API docs say the new meaning of `waiting` and `pending`, describe Run, and say that a removed node or a deleted workflow keeps finished results only. The README of the workflow code has the reasons.

Check: `uv run pytest tests/resources/workflows tests/resources/domains -v`
Files: `validate.py`, the two copy routers, `domains/router.py`, `schema.py`, `README.md`. Size: M.

### Checkpoint B: before the merge

- [ ] All tests of the API, of `lib` and of the six workers pass.
- [ ] Task 0 is live.
- [ ] The spec and this plan are deleted from the branch.
- [ ] The maintainer answers the four checks of the development workflow (breaking changes, docs, SDK, webapp) and asks for the merge.

### Task 10: end to end, after the deploy

One new test in `tests/e2e`: the default QUIC-Fire workflow runs from Run to the last export, and the test only reads. It needs #876.

- [ ] The test passes on the deployed API.
- [ ] The queue log shows one signal for each job.

## The "Done when" list of #872

| Check | Task |
|---|---|
| The default workflow runs with no client connected | 10 |
| It works on a domain that is not padded | 10, needs #876 |
| One changed node: only it and the nodes after it are made again | 6 |
| One node fails, the other branches finish, a second Run finishes the rest | 3, 5 |
| Two nodes finish together and start the next node once | 3 |
| A node with auto off pauses, and continues after auto on and Run | 3, 5 |
| Run twice starts no node twice | 5 |
| No key on another `/v2` path still gets 401 | 1 |

## Risks

| Risk | What I do about it |
|---|---|
| The call inside the process does not act like a call from outside (quotas, rate limits, background work) | Task 1 is first and tests it against real endpoints. |
| The first run on the real queue happens only after the merge, because a merge is a deploy | Checkpoint A tests the whole chain without the queue. See question 1. |
| A call inside the process waits for the background work of the endpoint | Measure it in task 1. Every create call has such work. |
| A workflow that runs from a local server is continued by the deployed API, because both use one database | The tests use the skip header. The README says it. |
| The workers deploy before the API has the new values | `signal_workflow` does nothing for a result with no workflow ID, and no result has one before the API deploys. |

## Effects on other repositories (findings only)

- FastFuels-IaC: task 0.
- FastFuels-Web#480: the new meaning of `waiting` and `pending`, the new `edited` value of a node, the Run call, and the list of problems.
- FastFuels-Web#481 (docs) and fastfuels-sdk-python#291: the Run call and the status meanings.

## Questions for the maintainer

1. The real queue can be tested only on a deployed service. Do you want a test on revisions with no traffic before the merge, or is checkpoint A enough?
2. Choice 4: a node keeps `completed` after its result is deleted, until the next Run. Is that acceptable? The other way is one more call in each of the five delete endpoints, and an expired result is still noticed only at Run.
