# V2 Workflow Resource

A workflow is a saved set of connected API calls for one domain. Each node is one call that makes one resource. An
edge says which field of a call the result of an earlier node fills. These endpoints only save: they never start a job.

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
  in a domain that returns 201 and one grid, inventory, feature, point cloud or export can be a node at once. A test
  pins the calls that cannot, so a new one of those needs a decision.
- **Bodies are not checked against their endpoints.** A user can save an incomplete workflow. Only problems of
  the graph itself are rejected, such as a wrong path, an edge from a node that does not exist, or a loop.
- **Removing a node leaves the edges of other nodes.** The user can then see what is missing. For the same reason, a
  change checks the sources of the edges only if it sends edges. A list of nodes sends every edge, so there each edge
  must name a node in the list.
