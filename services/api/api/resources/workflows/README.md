# V2 Workflow Resource

A workflow is a saved set of connected API calls for one domain. Each node is one call that makes one resource. An
edge says which field of a call the result of an earlier node fills. The workflow and node endpoints only save. Run
and the signal path start the jobs.

What each field and endpoint does is in the OpenAPI text (`schema.py` and `router.py`). This file holds the reasons
behind the code.

## Design Decisions

- **Nodes are documents of their own**, in the `nodes` subcollection of the workflow document. A change to one node
  does not rewrite the others. Firestore does not delete a subcollection with its parent, so every delete of a
  workflow must go through `delete_workflow_documents` in `storage.py`. Domain deletion does that too. Walle, which
  deletes workflows whose domain is gone, has its own code for it.
- **The body of a node is stored as JSON text.** Firestore cannot store every JSON value, such as a list inside a
  list.
- **The workflow document is the lock.** Each change to a node runs in a transaction (`edit_nodes`) that reads the
  workflow document and updates its `modified_on`. Changes to one workflow therefore happen one after another. Without
  the lock, two changes that are each valid could together make a loop.
- **A list of nodes replaces the saved nodes.** `PATCH` of a workflow takes the complete new list, so one change of the
  user that touches several nodes is one request, and it is saved as a whole or not at all. Nodes are matched by `id`.
  Only the fields that differ are written (`node_changes` in `storage.py`), so a node that is sent again with no change
  keeps its document, its status and its result. The last of two lists wins: there is no check that the client read the
  newest version.
- **A lost transaction is tried again.** When changes arrive together, Firestore stops some of them. The client library
  repeats only the ones that lose at the commit, and without a pause, so `_run_transaction` adds a retry with a pause.
- **The routes of the app decide which calls can be nodes** (`can_be_node` in `validate.py`), not a list. A new `POST`
  in a domain that returns 201 and one grid, inventory, feature, point cloud or export can be a node at once. Two kinds
  of calls fit that rule and are rejected by their path: the GeoJSON uploads and the copies. A test pins the calls
  that cannot be nodes, so a new one of those needs a decision.
- **Bodies are not checked against their endpoints when a workflow is saved.** A user can save an incomplete workflow.
  Only problems of the graph itself are rejected, such as a wrong path, an edge from a node that does not exist, or a
  loop. The check before a run (`check.py`) finds the other problems.
- **Removing a node leaves the edges of other nodes.** The user can then see what is missing. For the same reason, a
  change checks the sources of the edges only if it sends edges. A list of nodes sends every edge, so there each edge
  must name a node in the list.

## Running a Workflow

The code is in `run.py`, `check.py` and `calls.py`.

### How a run moves

1. Run (`start_run`) checks the workflow. If it finds problems, it answers 422 with all of them and changes nothing.
2. Run sets the workflow to `started`, and each node that is `waiting`, `paused` or `failed` to `pending`. Then it
   adds one signal to the queue that `WORKFLOWS_QUEUE` names.
3. A signal is a Cloud Tasks task that calls `POST /v2/workflows/{workflow_id}/advance`. It holds only the ID of the
   workflow.
4. `advance` reads the workflow and starts each node that is ready. A node is ready when it is `pending`, it has no
   call and no job in progress, and each node that it needs is `completed`. If `auto` is off, the node becomes
   `paused`.
5. To start a node, `advance` fills the edges with the IDs of the needed results and makes the create call of the
   node.
6. When the job ends, the worker writes the final status on the result and adds the next signal. `advance` then
   copies the final status to the node and looks for ready nodes again.

`advance` makes each create call inside the API process, as the owner of the workflow (`call_as_owner`). The endpoint
does the same checks as for a direct call, quotas included. The call uses no key, so a run continues when the key
that pressed Run is revoked. Two context values carry the owner and the workflow ID. No header sets them, so a request
from outside cannot use them.

Some create calls answer with a result that is already finished, for example the concatenate calls of features. No
worker makes such a result, so no signal comes. `advance` takes the final status from the answer and looks for ready
nodes again in the same request.

Before `advance` starts a node, it also reads the results that the node needs. A hand edit puts a finished result back
in work, and a user can delete a result. A needed result that is not `completed` holds the node back.

### Why workers send a signal

The API has no timer and no process that works between requests. Only the worker knows the moment that its job ends,
so the worker tells the API. Each of the six workers calls `signal_workflow` (`lib/jobs.py`) at the end of its entry
function, after the final status is on the result. A result with no `workflow_id` gives no signal.

If a worker cannot add the signal, it answers with an error, and Cloud Tasks delivers the job again. That delivery
finds the result finished, does no work, and adds the signal.

A signal holds no state. `advance` reads the state from Firestore each time, so the same signal twice starts nothing
twice. The cost is that the server works only when someone presses Run or a signal arrives. A workflow with no job in
progress and no signal in the queue does not move until someone presses Run. Nothing tells the user.

### The signal path has no key check

A worker has no API key, so `api/app.py` includes the signal router without the key check. The path takes only the ID
of a workflow and answers with no data. It acts for the owner that Run saved on the workflow, not for the caller. A
caller from outside can thus do only what a signal does. An ID of no workflow costs one Firestore read.

During the move to `/v2`, each older path also answers at the root, without `/v2`, for clients from before the move.
The signal path is new and no old client calls it, so it is only under `/v2`.

### Values that only the run code uses

No response has these values.

- `owner_access`, on the workflow: whether the owner is a user or an application. Run saves it, because `advance`
  acts for the owner and the quotas need the kind of owner. A workflow without it did not run yet, and `advance` does
  nothing for it.
- `call_started`, on a node: the mark that the create call of the node was started. One transaction tests the node and
  sets the mark (`update_node_if`), so of two signals that arrive together, only one starts the node. The mark stays
  until the job ends.
- `job_resource_id` and `job_resource_type`, on a node: the result that the job still makes. `resource_id` keeps the
  old result until the job completes, so the old result stays usable while the node is made again.
- `workflow_id`, on a result: the workflow whose node made it. `set_document_async` adds it when the create call comes
  from `advance`. The worker reads it to send the signal, and the hand-edit endpoints read it to find the node.

### A saved node stays `pending` while its job works

A worker sends a signal only when its job ends. So nothing writes `running` or the progress on the node, and the
saved status stays `pending` from Run until the job ends. `GET` of one workflow reads the results of the nodes that
have a job, in one Firestore request (`show_jobs`). The answer shows their status and progress. Nothing is saved. The
other answers do not make this read, so they show `pending`.

### `advance` does not lock the workflow

`advance` writes each node in a small transaction of its own, not through `edit_nodes`. A user can thus change a node
while a create call is in progress. Each write tests the saved node first, so a node that the user removed or set back
to `waiting` is not written. Run locks the workflow, as an edit of a user does. It reads and writes the nodes in one
transaction, so a write of `advance` in between is not lost.

### Run never removes a mark

A node with the mark and no job is in one of two states: its create call is in progress, or the API stopped during
that call. Run cannot tell the two apart. A removed mark lets the next signal start the node a second time while the
first call is still in progress. So Run leaves such a node as it is.

### A copy cannot be a node

The two copy calls (`.../duplicate`) make the copy in a background task of the API, after the API answers. No worker
takes part, so nothing sends a signal when the copy ends, and the node stays `pending`. `can_be_node` rejects the two
paths. A workflow that was saved with a copy node, before the paths were rejected, gets a problem from the check
before a run.

The copy code also drops `workflow_id`. A direct call makes the copy, so the copy belongs to no workflow. With the
ID, each hand edit of the copy sends a signal to a workflow that does not use the copy.

### When a run stops

Run adds a new signal each time, and `advance` continues from the saved state. So Run repairs these two cases:

- The queue stopped sending a signal. It tries a signal 15 times, for about 1 hour (the values are in FastFuels-IaC).
  This happens when the owner has too many jobs in progress for that long, because `advance` then answers 429. It also
  happens when the API has an error for that long. The ready nodes stay `pending`.
- A worker did not add the signal in any of its deliveries. The result is finished, but its node is not updated.

Run does not repair these two cases:

- A worker dies on its last delivery (#688). Nothing writes `failed` on the result, so the result stays `running` and
  the node keeps its job. The user must delete the result and press Run. Run finds that the result is gone and makes it
  again.
- The API stops after it marks a node and before it saves the ID of the result. The node keeps its mark, stays
  `pending` and does not start. The user must change the path, the body or the edges of the node. That sets the node
  back to `waiting` and removes the mark. Then the user presses Run. If the first call made a result, no node points to
  it, and the user deletes it by hand.

### Domain delete and local servers

A forced delete of a domain deletes the workflows first (`CHILD_RESOURCES` in `domains/router.py`). After that,
`advance` finds no workflow and starts nothing. In the other order, a workflow that still runs can start a new result
after the results are deleted.

A local server uses the Firestore database, the queues and the workers that its `.env` file names. The workers send
their signals to the API at their own `API_URL`. So a run that starts on a local server continues on that API, with
the code that is deployed there. The tests avoid this with the header `X-FastFuels-Skip-Dispatch`: Run then adds no
signal and a create call starts no worker. A test writes the status of each result and calls the signal path itself.
