# Design: Workflows (V1)

Status: in discussion (2026-12-28)

This document is the shared design for the workflow feature in the API and the webapp. It has three parts. "Agreed" holds only the decisions that the maintainer accepted. "Accepted Defaults" holds recommended answers that stand unless the maintainer objects (2026-12-28). "Open Questions" holds everything else, with no answers filled in. A question moves to "Agreed" only after the maintainer decides it.

## Objective

A user picks a location, sees which fuel workflows the data there supports, and runs one to get a complete fuelbed and fire model inputs. The user does not need to know which resources to create, in which order, or with which inputs.

Today the user must be an expert. The QUIC-Fire tutorial (FastFuels-Web, `v2/api/tutorials/quicfire_simulation_inputs.mdx`) creates about 10 resources in a fixed order across 8 steps. Each step needs the ID of a resource from an earlier step.

The users are fire scientists, fuel managers, and their managers. Most of them do not know the API or the resource model. The sandbox (the current create forms) stays as it is.

The canvas shows the workflow as nodes in boxes that follow FR3D. Each node is one API call that creates a resource. A node shows its progress and lets the user view and edit its data. The maintainer set these limits on the boxes:

- FR3D is guidance, not a set of rules. (2026-12-14)
- Fuel moisture is not weather. (2026-12-14)
- Features, such as roads, water and buildings, are their own resource and not fuel. Removing fuel inside them is one use of a feature, not what a feature is. (2026-12-17)

Discovery means that a user sees which workflows fit the data at a location. It can be a separate feature, but the design must keep room for it. (2026-12-14)

## Agreed

### Overview

The maintainer confirmed this overview on 2026-12-28.

1. A workflow is a set of nodes. Each node is one API call.
2. Each node lists the nodes it needs. Those are the arrows on the canvas.
3. A user can add, change or remove nodes at any time. That only saves.
4. Pressing Run starts the work. Each node starts when the nodes it needs are finished. If its auto is off, it pauses for the user first.
5. If a user edits a finished node, it and the nodes after it go back to `waiting`. Pressing Run updates them.

The sections below hold the exact rules. In point 5, an edit is a change to the request or the edges of a node, or a hand edit to its result ("Saving and Running Changes", point 9). After a hand edit, the edited node keeps the edit and stays `completed`, and only the nodes after it go back to `waiting`. (2026-12-28)

### Scope

1. A workflow adds no new fuel science and no new processing. Each node calls an endpoint that exists today, with one exception: the Live fuel moisture node needs a new endpoint (see "Endpoints That Workflows Need"). (2026-12-14, exception 2026-12-28)
2. The domain exists before the workflow. Creating a domain is not a node. (2026-12-14)
3. A domain can hold many workflows. Each one is independent of the others. (2026-12-14)
4. A resource that a workflow creates is a normal resource. It appears in the sandbox lists, counts against quotas, and works outside the workflow. (2026-12-14)
5. The workflow endpoints are public API. A script or the SDK can create and run a workflow, not only the webapp. (2026-12-14)
6. Only signed-in users create workflows. The guest account does not. (2026-12-14)

### Running a Workflow

1. The server runs the workflow. If the user closes the browser, the work continues. (2026-12-11)
2. Nothing runs while a workflow waits. A short server function starts the nodes that are ready, records what it started, and exits. It runs only when an event occurs. (2026-12-11)
3. A failed node blocks only its descendants. The other branches continue. (2026-12-11)
4. The server makes each node call as the workflow owner. The call gets the same validation, quotas and weekly budgets as a direct call from that user. (2026-12-14)
5. A node starts only when every parent is `completed`. The create endpoints enforce this rule today. (2026-12-14)
6. A rerun of a node creates a new resource with a new ID. The calls of its children then take the new ID. (2026-12-14, exception removed 2026-12-28)
7. V1 has no cancel. The API cannot stop a running job today. (2026-12-14)

### Approval

1. Each node has an auto checkbox, on by default. (2026-12-11)
2. If auto is off, the node does not start before the user approves it. (2026-12-11)
3. To approve a node, the user turns its auto checkbox on. There is no separate approve action. A `paused` node starts at the next Run, not when auto turns on. In the webapp, one click can turn auto on and press Run. If the parent is still running, the node starts when the parent completes, because the workflow is already running. (2026-12-11, changed 2026-12-28)

### Edits and Updates

1. There are two kinds of edits. (2026-12-11, changed 2026-12-28)
   - An edit at create time is part of the node's request body.
   - A hand edit is a change that the user makes to a finished node's data, outside the plan.

   A planned edit after create, as its own node, is out of the first version ("The Node", rule 2).
2. A change to a finished node updates the nodes after it, but only when someone presses Run (see "Saving and Running Changes"). The update stops at each node whose auto checkbox is off. (2026-12-11, Run 2026-12-28)
3. Before an update starts, one dialog lists the nodes that the update will change. The webapp works out the list from the edges, so Run needs no dry run (the default "Confirming an edit" in "Accepted Defaults"). Before the webapp saves an edit that sets finished nodes back to `waiting`, it asks the user to confirm ("Saving and Running Changes", point 13). In the webapp, "Apply and update" can be one click that saves and then runs. (2026-12-11, changed 2026-12-28)
4. The old result of a node stays visible until its replacement completes. (2026-12-11)
5. A replaced result is deleted by default. "Keep the old results" is a saved setting of the workflow, off by default, so Run keeps no body. The edit dialog shows it under Advanced options. The name of its field is open ("Resource Shape", question 1). (2026-12-11, setting 2026-12-28)
6. If a rerun would discard a hand edit, the user gets a warning first. The node does not rerun on its own. (2026-12-14)
7. "A change to a finished node" means a change to its request (`method`, `path` or `body`) or to its edges. Other changes, such as a new name, are not. A node can change its `path`, `body` and edges ("Accepted Defaults"). Whether `method` can change is open ("Changing a Workflow", question 1). (2026-12-14, widened 2026-12-28)
8. A hand edit is a call to an in-place endpoint, such as modifications or treatments, on the resource of a node, made outside the workflow. The sandbox is one place to make that call. (2026-12-14)

### Saving and Running Changes

These decisions are from 2026-12-28.

1. A client changes the graph of a workflow with standard methods only, one node for each call: `POST .../nodes` adds a node, `PATCH .../nodes/{node_id}` changes a node, and `DELETE .../nodes/{node_id}` removes a node.
2. These calls only save. They never start work. Only Run starts work. Geewax says that standard methods must not have side effects, and work that a call starts is such a side effect (Chapter 7, section 7.3.2, pages 107 to 108, and Chapter 13, page 204).
3. Run is `POST /v2/domains/{domain_id}/workflows/{workflow_id}/run`, with no body, because the server already has the saved workflow. The path has the style of existing v2 calls, such as `POST .../grids/{grid_id}/duplicate`. Geewax writes such a call as `:run` (Chapter 11), but no v2 path has a colon today.
4. Run is safe to call twice. It starts only the nodes that are ready and did not start yet.
5. If an input is missing, the server rejects Run and lists what is missing ("Inputs", point 2).
6. Run first checks the whole graph. Then it runs the nodes of point 10. A failed node is not `completed`, so Run also retries it, and no separate retry call is necessary.
7. A change of auto to on is an edit like the others: it only saves. A `paused` node starts at the next Run ("Approval", point 3).
8. If the connection drops between two calls, the workflow stays partly edited until someone finishes the edit. No work starts from it.
9. An edit to the request or to the edges of a node sets that node, and every node after it, back to `waiting`. A hand edit to the result of a finished node sets every node after it back to `waiting`, and the edited node keeps the edit and stays `completed`. Other edits, such as a new name, do not.
10. Run then runs every node that is not `completed`. A node with auto off becomes `paused` when its inputs are ready ("Node Statuses", point 1).
11. The old result stays visible until the new result is `completed`, because the node keeps its `resource_id` ("Fields That the Server Fills").
12. There is no `out_of_date` field. The maintainer rejected it as confusing.
13. Note for the webapp: before the webapp saves an edit that sets finished nodes back to `waiting`, it asks the user to confirm.

For example, in canvas version 11 a change of the surface fuel from LANDFIRE to DUET is 1 `POST`, 3 `PATCH` and 2 `DELETE` calls, and then Run.

### The Workflow

1. A workflow lives under a domain: `/v2/domains/{domain_id}/workflows/{workflow_id}`. It passes the three parent tests of Geewax Chapter 4 (pages 57 to 58). A domain delete removes it, access to the domain gives access to it, and it has only one domain. (2026-12-14)
2. To list workflows across domains, a client uses the `-` wildcard, `/v2/domains/-/workflows`, as grids and inventories do. (2026-12-14)
3. A workflow has its own `status` field. The server can then tell whether someone pressed Run, and a client can show the progress of each workflow in a list without a request for its nodes (see point 6). (2026-12-28)
4. The `status` of a workflow describes only the workflow itself: whether someone pressed Run. It does not summarize the nodes, because one word cannot describe nodes in different states without a contradiction of some of them. (2026-12-28)
5. The server stores that `status`. It is `draft` until someone presses Run, and then it is `started`. It changes only that once. (2026-12-28)
6. The response for a workflow, in a `GET` and in a list, also holds the number of its nodes in each state, in `node_counts`. The server counts the nodes for each response and does not store the counts. There is no separate status endpoint. (2026-12-28)
7. A workflow has these fields: `id`, `domain_id`, `name`, `description`, `tags`, `status`, `node_counts`, `created_on`, `modified_on` and `nodes`. (2026-12-28)
8. A workflow also has the saved setting "Keep the old results", off by default ("Edits and Updates", point 5). The name of its field is open. (2026-12-28)

"The Whole Structure" shows an example of a workflow with all its fields.

### The Node

A node holds everything that is necessary to make its API call. These fields are agreed (2026-12-14):

| Field | Meaning |
|---|---|
| `id` | An ID that the server chooses, in the format of `uuid.uuid4().hex`: 32 hex characters with no hyphens |
| `name` | A readable name, for example `trees` |
| `group` | The FR3D group of the node, which sets its box on the canvas |
| `method` | The HTTP method of the call |
| `path` | The path of the call |
| `body` | The request body of the call |
| `auto` | The auto checkbox |
| `edges` | The incoming edges of the node (2026-12-28) |

Example, without the fields in "Fields That the Server Fills":

```json
{
  "id": "5d0c9e2a41f74c3e9a6b2f0d8e7c1b55",
  "name": "trees",
  "group": "fuel.canopy",
  "method": "POST",
  "path": "/v2/domains/9f2c41d07e8b4a6c93d15e2f80b7a4c1/inventories/tree/chm",
  "body": {"name": "Tree inventory from CHM"},
  "auto": true,
  "edges": [{"source_node_id": "8b1e04c27d3a4f1eb6a90c5d2e8f4a17", "field": "source_chm_grid_id"}]
}
```

The value `fuel.canopy` in the example only shows the format. The allowed `group` values are an open question. When the node runs, the server puts the resource ID of the parent node into `source_chm_grid_id` (see "Nodes in the API and in Firestore", point 9). A test on 2026-12-28 showed that this body, with that field filled in, passes validation by `CreateChmInventoryRequest` on `origin/main`.

These rules are also agreed:

1. One node makes one call, and the call gives one resource. That resource is the result of the node. (2026-12-14)
2. A node that changes an existing result in place (a planned edit node, which calls an endpoint such as `POST .../grids/{grid_id}/modifications`) is out of the first version. A later version can add it. (2026-12-14, out of the first version 2026-12-28)
3. The only value that a child takes from a parent is the resource ID of the parent. A child can need it more than once, and deep in the body. For example, the QUIC-Fire export can use one grid ID for several roles, and a resample call can use a road feature ID inside `modifications[].conditions[]`. (2026-12-14)
4. A node can use a resource that exists before the workflow. Its ID is a plain value in the body or in the path, with no edge. (2026-12-14)
5. An export is a node. Its resource lives at `/v2/exports/{export_id}`, outside the domain, and a domain delete does not remove it. (2026-12-14)
6. Relationships between nodes are explicit edges. A node does not find its parents by parsing its body or by matching names. (2026-12-14)

### Nodes in the API and in Firestore

These decisions are from 2026-12-28.

1. A node is a resource that belongs to its workflow: `/v2/domains/{domain_id}/workflows/{workflow_id}/nodes/{node_id}`.
2. In Firestore, the nodes are a subcollection of the workflow document, with one document for each node. Firestore does not delete a subcollection when it deletes the parent document, so the API must delete the node documents when it deletes a workflow.
3. One `POST` to the workflows collection creates the whole graph, with all its nodes and edges.
4. A `GET` of a workflow returns every node of it.
5. A `PATCH` of a node changes that node only. For example, a check in one auto checkbox sends `{"auto": true}` to `PATCH /v2/domains/{domain_id}/workflows/{workflow_id}/nodes/{node_id}`.
6. After the workflow is created, no call replaces the whole list of nodes. Each change names the nodes that it changes. Geewax warns against data that can change from two places, such as one list that a client can replace whole and also change one item at a time (Chapter 5, section 5.6.1, pages 77 to 78).
7. After the workflow is created, a client changes its nodes one node at a time, with `POST`, `PATCH` and `DELETE` (see "Saving and Running Changes"). This replaces the call of 2026-12-28 that added, changed and removed several nodes together.
8. A node stores its own incoming edges. The workflow has no separate list of edges.
9. Each edge names the field that the resource ID of the parent fills, in the form `{"source_node_id": "...", "field": "source_chm_grid_id"}`. The stored body leaves that field out and has no placeholders for parent IDs. Only a path holds the place of a parent ID, in braces (point 14). If one parent fills several fields, the node has one edge for each field.
10. In an edge, `field` names a nested field of the body with a dotted path. List positions count from 0, for example `{"source_node_id": "...", "field": "modifications.0.conditions.0.feature_id"}`. If a change puts a list in a new order, the same `PATCH` must update the edges.
11. In the request that creates a workflow, each node can carry a temporary label, and `source_node_id` in an edge holds that label. The server replaces each label with the real node ID and does not save the labels, so saved edges always hold real IDs. A label is a plain string with no `${...}` marks. This is not a match by name, because a label exists only inside that one request. JSON:API uses the same idea in its `lid` member (https://jsonapi.org/format/).
12. The labels in our examples are plain, readable words, such as `canopy_height` and `individual_trees`. They are not abbreviations, such as `chm`.

```json
{
  "name": "QUIC-Fire inputs",
  "nodes": [
    {"temp_id": "canopy_height", "name": "Canopy height", "...": "..."},
    {"temp_id": "individual_trees", "name": "Individual trees", "...": "...",
     "edges": [{"source_node_id": "canopy_height", "field": "source_chm_grid_id"}]}
  ]
}
```

The field that holds the temporary label is `temp_id`.

13. The path of a node holds real IDs, the domain ID included, for example `/v2/domains/9f2c41d07e8b4a6c93d15e2f80b7a4c1/inventories/tree/chm`. There is no placeholder for the domain.
14. Braces mark only the ID of a result that does not exist yet. An edge fills it, and its `field` names the parameter:

```json
{
  "path": "/v2/domains/9f2c41d07e8b4a6c93d15e2f80b7a4c1/inventories/{inventory_id}/exports/csv",
  "edges": [{"source_node_id": "b2e7d4a19c3f48e5a06b71d2c8f9e340", "field": "inventory_id"}]
}
```

15. To reuse a workflow in another domain, the client replaces the domain ID in each path. The server rejects a node path that points to a domain other than the domain of the workflow.

### Fields That the Server Fills

The server fills these fields of a node. A client cannot set them. (2026-12-28)

| Field | Meaning |
|---|---|
| `status` | `waiting`, `paused`, `pending`, `running`, `completed` or `failed` (see "Node Statuses"). The last four are the values of the existing `JobStatus`, so a node needs its own enum with two more values. |
| `progress` | The percentage and the message while the node runs: the existing `JobProgress` |
| `error` | What went wrong, if the node failed: the existing `JobError` |
| `resource_id` | The ID of the result of the node |
| `resource_type` | What the result is, such as `grid` or `inventory` |
| `created_on` | The time that the server created the node, as on every other v2 resource |
| `modified_on` | The time of the last change to the node, as on every other v2 resource |

During a rerun, `resource_id` keeps the ID of the old result until the new result is `completed` (see "Edits and Updates", point 4).

A node needs `resource_type` because an ID alone does not say which collection holds the resource. Geewax gives a reference that can point to more than one type of resource a separate type field (Chapter 13, section 13.3.1, page 202).

### Node Statuses

These decisions are from 2026-12-28. They replace the four values that "Fields That the Server Fills" first gave to `status`.

1. A node has one of six statuses, and each status has one meaning:

| Status | Meaning |
|---|---|
| `waiting` | It is not the turn of this node yet: a node before it has not finished, or nobody pressed Run after this node was created or changed. |
| `paused` | Its inputs are ready, but someone must press play. To press play is to turn auto on and press Run ("Approval", point 3). There is no new action. |
| `pending` | The server sent the request, and the job is in the queue. |
| `running` | The job is working. |
| `completed` | The job finished. |
| `failed` | The job failed, or the request itself failed. |

2. Before the server sends the request, a node is `waiting` or `paused`. After that, the node has the same status as the resource that it makes, so the two cannot contradict each other. There are three exceptions:
   - If the endpoint rejects the request, the node is `failed`, and there is no resource.
   - An edit sets a node and the nodes after it back to `waiting`, although their old resources can be `completed` ("Saving and Running Changes", point 9). The edited node stays `waiting` until the next Run, even when its inputs are ready. After a hand edit, only the nodes after the edited node go back to `waiting`.
   - When a result is deleted or expires, its node and the nodes after it go back to `waiting` ("Deleting and Expiring", point 2).
3. While the `status` of the workflow is `draft`, every node is `waiting`.
4. The node counts in the workflow response use these six names, so they add up to the number of nodes.
5. The six statuses are API words. The webapp can show other words to users, such as "not started" and "waiting for you".

### The Whole Structure

The maintainer confirmed this example of a workflow response on 2026-12-28. It shows 1 of the 15 nodes of the workflow. The value of `group` only shows the format (see "The Node").

```json
{
  "id": "e5a83f1c29d04e7b8c6f2a91d0b4e367",
  "domain_id": "9f2c41d07e8b4a6c93d15e2f80b7a4c1",
  "name": "QUIC-Fire inputs",
  "description": "",
  "tags": [],
  "status": "started",
  "node_counts": {"waiting": 4, "paused": 1, "pending": 1, "running": 1, "completed": 8, "failed": 0},
  "created_on": "2026-12-28T19:00:00Z",
  "modified_on": "2026-12-28T19:05:00Z",
  "nodes": [
    {
      "id": "b2e7d4a19c3f48e5a06b71d2c8f9e340",
      "name": "Individual trees",
      "group": "fuel.canopy",
      "method": "POST",
      "path": "/v2/domains/9f2c41d07e8b4a6c93d15e2f80b7a4c1/inventories/tree/chm",
      "body": {"name": "Individual trees"},
      "edges": [{"source_node_id": "a1c95e2f07d84b3a96e01f4d7b28c653", "field": "source_chm_grid_id"}],
      "auto": true,
      "status": "running",
      "progress": {"percent": 40, "message": "Detecting tree tops"},
      "error": null,
      "resource_id": null,
      "resource_type": null,
      "created_on": "2026-12-28T19:00:00Z",
      "modified_on": "2026-12-28T19:05:00Z"
    }
  ]
}
```

### Inputs

1. An uploaded file is an input to the workflow, not a node that the workflow runs. (2026-12-16)
2. A workflow cannot run until it has every required input: each value that has no default, and each uploaded file with the status `completed`. If an input is missing, the server rejects the run request and lists what is missing. (2026-12-16)

### Endpoints That Workflows Need

1. Live fuel moisture is its own node. It is not a setting of the Canopy fuel node. (2026-12-17)
2. The Live fuel moisture node does not call tree voxelization a second time, because that builds every crown again to fill in one number. (2026-12-17)
3. The Live fuel moisture node calls `POST /v2/domains/{domain_id}/grids/fuel-condition/canopy/lfmc`, which reads the finished canopy grid. The spec of that endpoint is `specs/fuel-moisture/design.md`. (2026-12-28)
4. A change of the Live fuel moisture node does not build the trees again. With DUET, the Canopy fuel node keeps the band `fuel_moisture.live` but sends no `moisture_model`, so the API fills its default of 100 %. The Canopy fuel node then does not depend on the moisture value, and a change of the Live fuel moisture node updates only that node and the nodes after it. This rule is only about the Live fuel moisture node. An edit of the tree inventory node, or a hand edit of its result, still sets the Canopy fuel node back to `waiting`, as every edit does. (2026-12-28)

   A test on 2026-12-28 confirmed that DUET ignores canopy moisture. It ran the DUET build that FastFuels-IaC names for production five times, with different canopy moisture, and all 8 output files were byte-identical. A control run with half of the foliage mass changed 7 of the 8 files, so the comparison detects a change.

### Deleting and Expiring

These decisions are from 2026-12-28.

1. Deleting a workflow keeps its results. They are normal data, and they keep the tag of the workflow. A user deletes them separately.
2. When a result of a node is deleted or expires, that node and every node after it go back to `waiting`, and Run makes them again. So a delete of an early result to save space also sets the later nodes back.

### Documents

1. This document is in `specs/workflows/` in FastFuels-API-v2 and is committed through a PR. (2026-12-14)

### Work Plan

1. The work is split into the seven issues that the epic (#868) lists, in its order. (2026-12-28)

## Accepted Defaults

On 2026-12-28 the maintainer answered "yes to all" to a page of recommended answers. The maintainer reviewed the five choices in its first section, "Needs you", one by one. Those choices are the decisions of 2026-12-28 in the sections above about hand edits, deleting and expiring, "Keep the old results", and planned edit nodes.

This section holds the answers of the other two parts of that page, "Follows the canvas you approved" and "Engineering answers". The page said that each answer stands unless the maintainer objects, and the maintainer was told that only the first section needed reading. So these answers are defaults to build with, not decisions that the maintainer reviewed one by one. Each row names the open question that it answers.

Follows the canvas that the maintainer approved:

| Topic | Default | Answers |
|---|---|---|
| Uploaded files | An upload makes a normal grid, inventory, feature or point cloud. The node that uses it holds that ID. The webapp draws the card, and the workflow stores nothing extra. | Inputs 1 and 2 |
| Date and time | The user types them once. The webapp saves them in each node that needs them (option A of 2026-12-15). | Inputs 3 |
| Nodes after a failed node | They stay `waiting` in the API. The webapp shows "blocked", which it works out from the edges. | Node States 2 |
| Other labels, such as "will update" | The webapp works them out. The API keeps its six statuses. | Node States 1 |
| Confirming an edit | One dialog lists the nodes that will update. The webapp gets the list from the edges, so Run needs no dry run. | Changing a Workflow 1 and 7 |
| Turning auto on for a paused node | No dialog. One click turns auto on and runs. | Changing a Workflow 3 |
| Switching a method | The same node can change its `path`, `body` and edges. | Changing a Workflow 2, except `method` |
| Workflow status after an edit | It stays `started`. The webapp shows "ready to run". | Changing a Workflow 8 |
| Groups | `features`, `fuel.surface`, `fuel.canopy`, `fuel_moisture`, `topography` and `output` | Resource Shape 5 |
| Uploaded 3D canopy | Live fuel moisture comes from the file, so there is no separate node. | Endpoints That Workflows Need 3 |
| Live fuel moisture methods | This default is about the webapp. The first canvas offers one value everywhere, so Canopy fuel asks for no extra bands now. The endpoint has all three methods (`uniform`, `species` and `inventory_column`) in its first version (`specs/fuel-moisture/design.md`). | Endpoints That Workflows Need 2 |
| Ready-made workflows | They live in the webapp, as saved create requests. | Templates and Data 1 |
| Data available at a location | The webapp calls the coverage endpoints that exist today. | Templates and Data 2 |

Engineering answers:

| Topic | Default | Answers |
|---|---|---|
| When the server looks for work | When someone presses Run, and when a result completes or fails. No timer. | Running 1 |
| How the server learns that a result is done | A Firestore trigger on the document of the result, so the workers need no change. Progress updates fire it too, so the cost is measured first. | Running 2 |
| Two parents finish at once | A Firestore transaction makes sure that the node starts only once. | Running 3 |
| Too many jobs running | The node stays `waiting` and starts by itself when a job finishes. | Running 4 |
| Weekly, storage or count limit reached | The node is `failed`, with the reason. Run tries it again later. | Running 4 |
| How the server makes each call | Through the same endpoint code as a direct call, so the checks and limits are the same. | Running 5 |
| Progress | Read from the running result when a client asks, not copied to the node. | Resource Shape 3 |
| ID of a result that is still being made | Kept on the server and hidden from clients until the result completes. | Resource Shape 4 |
| Spotting a hand edit | The server compares the checksum of the result with the one from when the node finished. The node then shows `edited: true`, so the webapp can warn before a rerun. | Resource Shape 1 |
| Old results that were kept | No extra field. They are normal data with the tag of the workflow. | Resource Shape 2 |
| List of workflows | Returns the counts, not the nodes. | Resource Shape 6 |
| Editing during a run | Running jobs finish, but the result of an edited node is thrown away. Branches that nobody edited continue. | Changing a Workflow 4 |
| Removing a node that others use | Allowed. The nodes after it go back to `waiting`, and Run refuses until their edges are fixed. | Changing a Workflow 5 |
| DUET and live fuel moisture | No change to DUET in the first version. Canopy fuel sends the standard 100 % to DUET, not the value of the Live fuel moisture node ("Endpoints That Workflows Need", point 4, changed 2026-12-28). | Endpoints That Workflows Need 1 |
| Calls that can be nodes | Any `POST` that makes one result in this domain. Not uploads, and not creating a domain. | Lifecycle 4 |
| Preview label in the API docs | Yes, until the feature is complete. | Process 2 |

The question numbers in the "Answers" column are the numbers that the open questions had on 2026-12-28, before this section moved them out of "Open Questions".

## Open Questions

On 2026-12-28 the decisions and the "Accepted Defaults" answered most of the earlier questions. The decisions closed Lifecycle 1 to 3 ("Deleting and Expiring"), Changing a Workflow 6 ("The Node", rule 2), Changing a Workflow 9 ("Edits and Updates", point 5) and Process 1 ("Work Plan"). These questions are still open.

### Resource Shape

1. What is the name of the field of the workflow that holds the saved setting "Keep the old results" ("The Workflow", point 8)?

### Changing a Workflow

1. Can `method` change after a node is created? The accepted default lets a node change its `path`, `body` and edges, but it does not name `method`.

### Quotas

1. Does an account get a limit on the number of workflows? Accounts have count limits for other resources today, such as `max_domains` and `max_grids` (`services/api/api/quota.py`). The draft of the workflow API issue suggests a limit. The maintainer has not discussed it.

## Change Log

| Date | Change |
|---|---|
| 2026-12-14 | First draft, with undiscussed design filled in |
| 2026-12-14 | Rewrite: agreed decisions only, and everything else as open questions |
| 2026-12-16 | Uploaded files are inputs, not nodes. A workflow runs only when it has every required input |
| 2026-12-17 | Open questions on endpoints that workflows need: live fuel moisture as its own node, and DUET |
| 2026-12-28 | Recorded assumptions 1 to 18 of 2026-12-14, explicit edges, the limits on the FR3D boxes, and the LFMC endpoint. Moved placeholders and the one-at-a-time rule to open questions. IDs have no hyphens. New open questions on uploads, shared dates, canopy bands, expiry and updates after approval |
| 2026-12-28 | A node is a resource of its workflow, stored in a subcollection. One request creates the whole graph, and no call replaces the whole node list. Open: the call that changes several nodes, and how a node refers to another node in the create request |
| 2026-12-28 | A node stores its own incoming edges, and the workflow has no list of edges. `source_node_ids` is no longer a candidate server field. Open: the format of an edge (one candidate recorded), adding one node, and whether an added node starts at once |
| 2026-12-28 | Each edge names the field that the parent's resource ID fills, and the stored body leaves it out. No placeholders for parent IDs. Open: how `field` names a nested field and a path parameter, and `${domain_id}` against `{domain_id}` |
| 2026-12-28 | The server fills `status`, `progress`, `error`, `resource_id` and `resource_type` on each node. Open: how it fills `progress`, and where it keeps the ID of a new result during a rerun |
| 2026-12-28 | `field` names a nested field with a dotted path, and list positions count from 0 |
| 2026-12-28 | In the create request, edges point to nodes by plain temporary labels, and the server saves only real IDs. Example labels are readable words. Open: the name `temp_id` |
| 2026-12-28 | Node paths hold real IDs, the domain ID included. Braces mark only a result that does not exist yet, and an edge names that parameter. This replaces the `${domain_id}` placeholder ("The Workflow", point 2 of 2026-12-14), which is removed. Closed the last two edge questions, and with them the open section "Edges and Parent Values" |
| 2026-12-28 | A workflow has its own `status` field. Open: its values, whether it is stored or computed, and the other fields of a workflow |
| 2026-12-28 | The workflow `status` says only whether someone pressed Run, and the server stores it. Each workflow response holds node counts by state, computed for each response, with no separate status endpoint. Fixed the reason in "The Workflow", point 3. Open: the names |
| 2026-12-28 | A node has six statuses: `waiting`, `paused`, `pending`, `running`, `completed` and `failed`. They replace the four `JobStatus` values, and the node counts use them. Narrowed "Node States". Open: a node after a failed node, a quota rejection, the list of workflows, and the names `draft` and `started` |
| 2026-12-28 | Confirmed the whole structure: the fields of a workflow, `created_on` and `modified_on` on a node, the workflow `status` `draft` and then `started`, and the label field `temp_id`. Added one full example in "The Whole Structure". Fixed older sentences that these decisions made false or unclear: "Approval", points 2 and 3 (the word "waiting"), the lead-in to the node example, "The Node", rule 4 (an existing ID can be in the path), and "Nodes in the API and in Firestore", point 9 (braces in the path). Removed the short status example under "The Workflow" |
| 2026-12-28 | Edits only save, and only Run starts work. A client changes nodes with `POST`, `PATCH` and `DELETE`, one node for each call. This replaces "Nodes in the API and in Firestore", point 7 (one call for several nodes), and changes "Edits and Updates", points 2 and 3: an update runs only on Run, and the list of nodes comes from Run. Closed the questions on the call for several nodes, `POST` of one node, and an added node that starts at once. Also: a cross reference in "Running a Workflow", point 6, a wider "Resource Shape", question 4, and new open questions on Run, edits and planned edit nodes |
| 2026-12-28 | An edit to the request or the edges of a node sets it and the nodes after it back to `waiting`, and Run runs every node that is not `completed`. No `out_of_date` field. The webapp asks the user to confirm before such an edit. Changed the meaning of `waiting` and "Node Statuses", point 2, and widened "Edits and Updates", points 3 and 7 |
| 2026-12-28 | Only Run starts work: a change of auto to on only saves, and a `paused` node starts at the next Run. This replaces part of "Approval", point 3, of 2026-12-11 (the node started when auto turned on) and removes the auto exception of "Saving and Running Changes" |
| 2026-12-28 | Run is `POST .../workflows/{workflow_id}/run`, with no body, safe to call twice. Open: where the "Keep the old results" choice goes, because Run has no body |
| 2026-12-28 | Added the overview of five points that the maintainer confirmed, at the start of "Agreed" |
| 2026-12-28 | "Saving and Running Changes", point 6, now follows point 10: Run runs every node that is not `completed`, so it also retries a failed node. This follows from the sentence that the maintainer accepted, "The server runs every node that isn't completed". Closed the question on a retry call |
| 2026-12-28 | The six node statuses are API words, and the webapp can show other words to users |
| 2026-12-28 | The maintainer approved the design canvas as a whole at version `1798488249-b392` (https://claude.ai/artifact/9v8n6SoeGkmiYBdKFKnfGp). That version is the base, and later versions change only what the maintainer asks for. The approval does not decide the open questions |
| 2026-12-28 | The maintainer said "yes to all" to the five choices of the page of recommended answers. Deleting a workflow keeps its results. A hand edit sets the nodes after it back to `waiting`. A deleted or expired result sets its node and the nodes after it back to `waiting`. "Keep the old results" is a saved setting of the workflow. Planned edit nodes are out of the first version. Added "Deleting and Expiring" |
| 2026-12-28 | Added "Accepted Defaults" with the two other parts of that page, as defaults that stand unless the maintainer objects, and moved the open questions that they answer there. Still open: the field name for "Keep the old results", whether `method` can change, and the split into issues |
| 2026-12-28 | "Edits and Updates", point 3, now follows the default "Confirming an edit": the webapp works out the list from the edges, and Run needs no dry run |
| 2026-12-28 | A change of the live fuel moisture does not build the trees again: with DUET, Canopy fuel sends no `moisture_model`, so the API fills 100 % ("Endpoints That Workflows Need", point 4). The DUET test that confirms it is not finished. Changed the default "DUET and live fuel moisture" to match |
| 2026-12-28 | The maintainer approved the epic (#868), with its seven issues and their order. Added "Work Plan" and closed Process question 1 |
| 2026-12-28 | The DUET test finished: five runs with different canopy moisture gave byte-identical output, so the rule of "Endpoints That Workflows Need", point 4, holds. Point 4 now says that the rule is only about the Live fuel moisture node. The default "Live fuel moisture methods" now says that it is about the webapp |
| 2026-12-28 | Added the open question about a limit on the number of workflows |
