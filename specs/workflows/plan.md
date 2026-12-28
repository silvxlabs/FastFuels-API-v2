# Plan: workflow API, create, read, edit and delete (#871)

Paths are relative to the repository root. `A/` means `services/api/api/`. `T/` means `services/api/tests/`. "Inferred" marks a claim that I did not read in code or run.

## Read this first

- **The default QUIC-Fire workflow cannot be saved until #870 is deployed.** Its Live fuel moisture node calls `POST .../grids/fuel-condition/canopy/lfmc` (spec line 283). That route does not exist on this branch: I matched the path against the app's routes and nothing matched. The epic says #871 depends on nothing. See question 1.
- **#871 also needs a FastFuels-IaC change**, for the indexes of the sorted list. The epic lists only FastFuels-API-v2 for this issue.
- **I found no place where the spec is wrong about the code.** I checked the wildcard lists, `JobStatus`, export survival, the subcollection rule, and that no v2 path has a colon.
- **The spec disagrees with itself in one place.** Line 140 says the `group` values are open. Line 318 answers them. The issue follows line 318, and so does this plan.
- **Not verified:** the "23 edges" is in neither the spec nor the issue. I did not open the canvas, so I have not seen the real 15 nodes.

## 1. Summary

A workflow is a document in a new `workflows-v2` collection. Its nodes are a `nodes` subcollection. Each node body is stored as one JSON string. Every edit of a graph is a Firestore transaction that reads and updates the workflow document, so two edits of one workflow cannot cross. The app's own routes decide which calls can be nodes. Nothing in this issue imports `api.tasks`. There are 8 slices: 1 in FastFuels-IaC and 7 here.

### Decisions that shape the slices

| Topic | Decision | Reason |
|---|---|---|
| Body storage | `json.dumps(body, allow_nan=False)` in one string field | Firestore rejects arrays inside arrays. The repo already stores coordinates this way (`A/resources/domains/schema.py:70-89`). It also avoids problems with dotted keys, map depth and very large integers. |
| Which calls can be nodes | Match the path against `request.app.routes` | See "Routes or a list". |
| Body against its endpoint schema | Not checked at save | See "Save time or Run". |
| Lock | Each node write reads the workflow document in the transaction, then updates its `modified_on` | Stops two edits that together make a loop. Also stops a node being added to a workflow that is being deleted. |
| `node_counts` | Counted from node documents for each response | The spec says counts are not stored (line 104). |
| Label to ID | The create response returns the nodes in request order | Labels are not saved, so order is how a client maps `temp_id` to `id`. Say so in the API docs. |

### The three points to settle

| Point | Plan | Cost in the code |
|---|---|---|
| `keep_old_results` | Boolean, default `false` | One field in create, update and response. Nothing reads it before #872. |
| `method` | Accept only `POST` | A one-value enum, default `POST`. The update model has no `method`. A later value is an addition, not a break. |
| Workflow limit | `max_workflows` | One `Quotas` field, `0` in the guest preset, one `_RESOURCE_QUOTAS` row, one usage entry. The `suspended` tier picks it up by its `max_` prefix (`A/quota.py:178-180`). |

The code gives no reason against any of the three.

### Routes or a list

I ran the rule on this branch. It is: `POST`, under `/v2/domains/{domain_id}/`, `status_code == 201`, and `response_model` is `Grid`, `Inventory`, `Feature`, `PointCloud` or `Export`.

- 55 `POST` routes sit under a domain. 48 pass.
- The 7 that fail are the right ones: 3 in-place calls (they return 200) and 4 file uploads (they return `...UploadCreatedResponse`).
- 5 `/geojson` routes pass, but their OpenAPI summaries say "Upload". One extra condition rejects paths that end in `/geojson`. That leaves 43.

| | App routes (chosen) | Explicit list |
|---|---|---|
| New endpoint, such as #870 | Works with no edit | Rejected until someone adds it |
| Main risk | A future in-place call that returns 201 and a `Grid` would be accepted | The list goes stale silently |
| Guard | A test pins the exact set of 12 excluded routes | A test must compare the list to the routes anyway |

The app mounts every router twice, under `/v2` and at the root (`A/app.py:333-342`). The rule must look only at `/v2` routes.

### Save time or Run

| Checked at save (#871) | Waits for Run (#872) |
|---|---|
| Path matches an allowed route and uses this domain's ID | Missing required fields |
| Path has only letters, digits, `-`, `_`, `/` and brace names | Value types, enums, export `{format}` |
| A brace name equals the route's own parameter and ends in `_id` | A brace with no edge |
| An edge field is not already in the body | An edge to a removed node |
| No two edges fill one field | An edge field that the endpoint does not know |
| A dotted path fits the body: no gap in a list, no step into a plain value | Whether existing IDs exist and are `completed` |
| Each `source_node_id` exists; labels are known and unique; no loop | Quotas of the call itself |
| Body is a JSON object within the size limit | |

Why the schema check waits: the spec lets a user save an incomplete workflow. A check that ignores only "missing" errors is not reliable, because some validators report a missing value as a plain value error. Examples are `A/resources/features/layerset/schema.py:87` and `A/resources/grids/duet/schema.py:256`.

A brace with no edge is saved, not rejected. It is an input that is still missing, the same as a missing body field.

## 2. Slices

Slices 1 to 7 go in one API PR from the issue branch, one commit or more each. If you split the PR, branch the parts from `main`, so the spec and plan never reach `main`.

**Order:** 0, 1 and 2 can be built at the same time. Then 3 and 4 at the same time. Then 5, 6, 7.

**Setup:** the worktree has no `.env`. Add one at its root. Start the server from `services/api` with `uv run python -m api.main`. Router tests need it.

### Slice 0: indexes (FastFuels-IaC)

- **Goal:** sorted workflow lists work on the day the API deploys.
- **Files:** `stacks/data/firestore_indexes.tf`: add `workflows-v2` to the first block only (owner, and domain plus owner; 3 sort fields; 2 directions = 12 indexes). Do not add it to `firestore_v2_children`, because that also makes an unused `size_bytes` index (lines 22-25). Optional: `WORKFLOWS_COLLECTION` in `stacks/v2/locals.tf:12-23`. The code default is enough, and this edit changes the environment of every workload.
- **Verify:** `terraform plan` shows 12 new indexes and no other change. After apply, all 12 are `READY`.
- **Depends on:** nothing. **Safe alone:** yes. **Merge first.**

### Slice 1: collection name, quota and usage

- **Files:**
  - `services/lib/lib/config.py`: `WORKFLOWS_COLLECTION`, default `workflows-v2`. The API and walle both need it at run time, so lib is allowed. It redeploys every service once.
  - `.env.example`: the same name.
  - `A/quota.py`: `max_workflows: int = 200`; guest preset `0`; a count-only row in `_RESOURCE_QUOTAS`; an entry in `_USAGE_COLLECTIONS`.
  - `A/resources/users/schema.py`: `workflows: CountUsage` on `Usage`.
- **Tests first:** `T/test_quota.py` (default, guest `0`, count-only row); `T/test_users_integration.py` (usage shows `workflows` with only `total`).
- **Verify:** `cd services/api && uv run pytest tests/test_quota.py tests/test_users_integration.py -v`
- **Depends on:** nothing. **Safe alone:** yes. Usage reads 0.

### Slice 2: models and graph checks (no endpoint)

- **Files to create:** `A/resources/workflows/__init__.py`, `schema.py` (section 3), `validate.py`, `examples.py`.
- **`validate.py`:** plain functions on plain data that raise `HTTPException(422)` with a text that names the node. This follows `A/resources/domains/validate.py`.
  - `check_path(path, domain_id, routes)`
  - `check_edge_fields(path, body, edges)`: fills a copy of the body with a stand-in value, in field order. An occupied place, a gap or a plain value on the way is an error. If the field is a brace name in the path, it fills the path instead.
  - `check_loops(nodes)`: use `graphlib.TopologicalSorter` from the standard library. It catches a self-edge and accepts an edge to a removed node (I ran both).
  - `resolve_labels(nodes)`: swaps `temp_id` for real IDs; rejects unknown and duplicate labels.
- **Tests first:** `T/resources/workflows/__init__.py`, `test_validate.py`, `test_schema.py`. Cover: other domain; missing `/v2`; unknown route; `{foo}` brace; `{domain_id}` and `{format}` braces; `?` in the path; trailing slash; field already set (also when it is `null`); two edges on one field; one parent on several fields; `modifications.0.conditions.0.feature_id`; two edges that build `source_feature_ids`; a list gap; a loop of 2 and of 3; self-edge; `NaN` in the body; body too large. One test pins the 12 excluded routes.
- **Verify:** `uv run pytest tests/resources/workflows/test_validate.py tests/resources/workflows/test_schema.py -v`
- **Depends on:** nothing. **Safe alone:** yes, nothing calls it.

### Slice 3: storage and the domain cascade

This ships before any endpoint can create a workflow. Otherwise a forced domain delete would leave node documents.

- **Files:**
  - Create `A/resources/workflows/storage.py`: write a workflow and its nodes in one batch; read nodes, optionally with only some fields; delete a workflow and its nodes in one transaction; encode and decode the body string.
  - `A/resources/domains/router.py`: add workflows to `CHILD_RESOURCES` (62-67). In the force branch (838-850), delete each workflow through `storage.py`, not the plain batch. Update the docstring.
  - `T/fixtures.py`: `make_workflow_data`, `make_workflow_node_data`.
- **Behavior:** a workflow counts as a child, so a delete without `force` returns 412.
- **Tests first:** `T/resources/workflows/test_storage_integration.py` (nested arrays survive a round trip; the delete removes every node). In `T/resources/domains/test_router.py`: 412 with only a workflow; `force=true` leaves no node documents; a grid in the same domain is still deleted.
- **Verify:** `uv run pytest tests/resources/workflows/test_storage_integration.py tests/resources/domains/test_router.py -k "workflow or Delete" -v`
- **Depends on:** 1. **Safe alone:** yes.

### Slice 4: walle

- **Files:** `services/walle/walle/cleanup.py`, `services/walle/README.md`.
- **What changes:** one extra pass for workflows after the layout loop (579-654). Do not add a `ResourceLayout`: it requires a bucket (`layouts.py:58-63`), and workflows have none. Split `scan_collection` (264-284) so its body takes a collection name. Reuse `find_orphan_docs`, `confirm_orphan_docs` and `find_stale_test`, with the existing dry-run switches. Delete the node documents first, then the workflow documents, so a crash never hides nodes under a missing parent.
- **Why it is needed:** the domain lookup is cached for 5 minutes in each process (`A/dependencies.py:19-33`). A workflow can therefore be created just after its domain was deleted. CI test data also needs a sweep.
- **Tests first:** `services/walle/tests/test_cleanup.py` (orphan, recent workflow spared, `static-test-` spared, nodes before parents, no TTL); `tests/integration/test_walle_integration.py` (a seeded workflow with nodes is fully removed).
- **Verify:** `cd services/walle && uv run pytest tests/ -v`
- **Depends on:** 1. **Safe alone:** yes. The collection is empty.

### Slice 5: workflow endpoints

- **Files:**
  - Create `A/resources/workflows/router.py` with `wildcard_router` and `router`, as in `A/resources/features/router.py:53-54`.
  - `A/app.py`: include the wildcard router before the domain router (pattern at 243-248); add the `Workflows` tag to `OPENAPI_TAGS`, with "Preview" in its description.
- **Endpoints:** `POST`, `GET` list, `GET` one, `PATCH` and `DELETE` on workflows, plus `GET /domains/-/workflows`. Each summary ends with "(preview)".
- **Create, in order:** guest check (403, as in `A/resources/keys/router.py:83-87`), `enforce_create_quotas(..., dispatch=False)`, labels, checks, one batch. Status is `draft`; every node is `waiting`.
- **List:** `list_documents_async` as it is, then one query for each workflow that reads only `status`, run together. Page size: default 100, maximum 100 (other lists allow 1000).
- **Not included:** a `tag` filter on the list. The issue does not ask for it. A tag filter with a sort needs indexes that no resource has today (inferred from the Terraform).
- **Tests first:** `T/resources/workflows/test_router.py`. Create 15 nodes and read them back; response order equals request order; each rejection; wrong owner and wrong domain give 404; all 6 sorts on both lists; counts in the list; `PATCH` keeps the nodes; `DELETE` keeps a seeded grid; 429 with `quota_overrides: {"max_workflows": 1}`. Guest 403 calls the handler directly, as in `T/resources/keys/test_router.py:21-28`, because patches do not reach the live server. Every test deletes its workflows through the API.
- **Verify:** `uv run pytest tests/resources/workflows tests/test_openapi.py tests/test_v2_prefix.py -v`
- **Depends on:** 0, 1, 2, 3. Merge 4 before it or with it. **Safe alone:** yes. If slice 0 is missing, only sorted lists fail, with a 500 (`A/db/documents.py:214-236`).

### Slice 6: node endpoints

- **Files:** `A/resources/workflows/router.py`, `storage.py`.
- **`POST .../nodes`:** in a transaction, check that each source exists and the node limit holds. No loop check: nothing can point at a new node yet.
- **`PATCH .../nodes/{node_id}`:**
  - Only the sent fields change. `body` and `edges` are replaced whole.
  - If `path`, `body` or `edges` is sent, check the merged node.
  - Check that sources exist, and check for loops, only if `edges` is sent. A rename must still work on a node with an edge to a removed node.
- **`DELETE .../nodes/{node_id}`:** deletes the document. Edges in other nodes stay as they are.
- **Status:** none of the three changes a status here, because every node is already `waiting`.
- **Contention:** use `firestore_client.transaction(max_attempts=10)`. The default is 5, and the library then raises `ValueError`, which becomes a 500.
- **Tests first:** other nodes are byte-identical after a `PATCH`; two parallel `PATCH` calls that make a loop give one 200 and one 422; 6 parallel `PATCH` calls all succeed; removing a used node gives 204 and the child keeps its edge; renaming that child gives 200; resending the dead edge gives 422; the node limit.
- **Verify:** `uv run pytest tests/resources/workflows -v`
- **Depends on:** 5. **Safe alone:** yes.

### Slice 7: docs and cleanup

- **Files:** create a short `A/resources/workflows/README.md` with the lasting reasons (JSON body, workflow document as lock, route rule). Update the directory list in `T/README.md`. **Delete `specs/workflows/design.md` and `specs/workflows/plan.md`.**
- **Before the PR:** report section 7 to the maintainer, as the project rules ask.
- **Verify:** `git diff --stat origin/main -- specs` prints nothing; `uv run pytest tests/ -v`; `pre-commit run --all-files`.
- **Depends on:** all others. **Safe alone:** yes.

## 3. Models

**CreateWorkflowRequest**

| Field | Type | Rule |
|---|---|---|
| `name` | string | default `""`, max 255 |
| `description` | string | default `""`, max 2000 |
| `tags` | list of strings | max 50 |
| `keep_old_results` | boolean | default `false` |
| `nodes` | list of CreateWorkflowNode | default empty, max 50 |

**CreateWorkflowNode** (in the create request). `POST .../nodes` takes the same fields without `temp_id`, and its edges hold real node IDs.

| Field | Type | Rule |
|---|---|---|
| `temp_id` | string or null | unique in the request, not saved |
| `name` | string | default `""`, max 255 |
| `group` | enum | `features`, `fuel.surface`, `fuel.canopy`, `fuel_moisture`, `topography`, `output` |
| `method` | enum | only `POST`, the default |
| `path` | string | required |
| `body` | object | default `{}`, max 150,000 characters as JSON |
| `auto` | boolean | default `true` |
| `edges` | list of WorkflowEdge | default empty, max 100 |

**WorkflowEdge:** `source_node_id` (string), `field` (string, max 255).

**UpdateWorkflowRequest:** `name`, `description`, `tags`, `keep_old_results`, all optional.

**UpdateWorkflowNodeRequest:** `name`, `group`, `path`, `body`, `auto`, `edges`, all optional.

**WorkflowNode** (response): the node fields without `temp_id`, plus:

| Field | Type | In #871 |
|---|---|---|
| `id` | string | 32 hex characters |
| `status` | enum of six | always `waiting` |
| `progress`, `error` | `JobProgress`, `JobError`, or null | always null |
| `resource_id` | string or null | always null |
| `resource_type` | enum or null: `grid`, `inventory`, `feature`, `pointcloud`, `export` | always null |
| `created_on`, `modified_on` | datetime | set |

**WorkflowSummary** (list items): `id`, `domain_id`, `name`, `description`, `tags`, `keep_old_results`, `status` (`draft` or `started`), `node_counts` (six integers), `created_on`, `modified_on`.

**Workflow** (create, get, patch): WorkflowSummary plus `nodes`. **ListWorkflowsResponse:** `PaginatedResponse` plus `workflows`.

A node edit also updates the `modified_on` of its workflow.

### Size and cost of the default workflow

Sizes are estimates, based on the tutorial's request files (240 to 960 bytes each, headers included). Request: about 10 KB. Response: about 15 KB. All limits are far away.

| Call (15 nodes) | Reads | Writes |
|---|---|---|
| Create | about 1, plus cached domain and quota | 16 |
| Get | 16 | 0 |
| List of 100 workflows | about 1,600 | 0 |
| Patch workflow | about 17 | 1 |
| Add a node | about 17 | 2 |
| Patch a node, no edges | about 3 | 2 |
| Patch a node, with edges | about 18 | 2 |
| Delete a node | about 3 | 2 |
| Delete a workflow | about 17 | 16 deletes |

The largest allowed create is under 10 MB. Firestore allows 1 MiB for each document. The Firestore quota page now says 18 MiB for each request; a comment in walle says 10 MiB (`cleanup.py:93-97`). The plan stays under both.

## 4. "Done when" map

| Item | Slice | Test |
|---|---|---|
| 15 nodes in one request, read back with real IDs | 5 | `test_create_default_quicfire_workflow`. Uses a stand-in path for the live fuel moisture node until #870 is deployed |
| Changing one node leaves the others | 6 | `test_patch_node_leaves_other_nodes_unchanged` |
| Rejects an unknown node, a loop, another domain | 2, 5, 6 | `test_validate.py`; router tests on create, add and patch; `test_parallel_patches_cannot_make_a_loop` |
| Removing a used node is allowed | 6 | `test_delete_node_that_others_use` |
| Deleting a workflow removes nodes, keeps results | 3, 5 | `test_delete_workflow_keeps_grid` |
| Forced domain delete leaves no node documents | 3, 4 | `test_force_delete_removes_workflow_nodes`; walle orphan test |
| No call starts a job | 5, 6 | `test_workflow_calls_create_no_resources`: after every call, the domain has no grids, inventories, features, point clouds or exports, and every node is `waiting` |

### What happens to a workflow on delete or expiry

| Place | Today | With this plan |
|---|---|---|
| Domain delete, no `force` | 412 if a child exists | A workflow counts as a child |
| Domain delete, `force` | Batch delete per collection (`domains/router.py:838-850`) | Workflows and nodes deleted; results that are domain children go too; exports stay |
| Account cleanup | No such code found. Deleting an application removes only its keys (`applications/router.py`) | Same: its workflows stay, as its domains do |
| Guests | walle reaps guest data, dry-run by default (`walle/config.py:52`) | Guests cannot create workflows |
| walle, orphan and test data | Runs on the five layouts | Extra pass, nodes included |
| walle, expiry | Domains never expire; other resources do | Workflows do not expire (question 2) |
| Quota | Live counts, no stored counter (`quota.py:754-763`) | A delete frees the slot at once |

## 5. Risks

| Risk | Evidence | Handling |
|---|---|---|
| Default workflow rejected before #870 | Spec line 283; no such route | Question 1; stand-in path in the test |
| Two edits make a loop | Database is `PESSIMISTIC` (IaC `stacks/data/firestore.tf`) | Workflow document as lock; parallel test |
| Parallel edits run out of retries and return 500 | Library default is 5 attempts | 10 attempts; tell the webapp to send edits one after another |
| Workflow created after its domain is deleted | `A/dependencies.py:19-33` | walle, slice 4 |
| Sorted list returns 500 | `A/db/documents.py:214-236` | Slice 0 merges first |
| CI deploys before tests run | `.github/workflows/api.yml`, job `test` needs `deploy` | Run live tests locally first; keep slice order |
| Shared test owner reaches 200 workflows | walle clears test data only after 2 days (`walle/config.py:39`); I did not check that owner's limits | Tests delete what they create |
| Misspelled edge field is saved | `CreateChmInventoryRequest` ignores unknown fields (I ran it) | Passed to #872, below |
| One lib edit redeploys all services | `services/lib/**` is in every service workflow | One small edit, slice 1 only |
| OpenAPI tests fail on names or tags | `T/test_openapi.py:9-44` | Names start with `Workflow`; new tag declared |

## 6. Left for #872

- `POST .../run`, `started`, and every status other than `waiting`.
- Setting nodes back to `waiting` after a patch, a delete, a hand edit, or an expired result. Slice 6 is where the patch and delete parts go.
- The full check before a run, with a list of problems: missing values, braces with no edge, edges to removed nodes, uploads that are not `completed`. It must also reject an edge field that the endpoint does not know. Otherwise the ID is dropped silently.
- Filling the edges with real IDs. `check_edge_fields` already walks the same paths.
- Mapping a route to its `resource_type`.
- Calling as the owner. A workflow stores `owner_id`, but not whether the owner is a user or an application. walle works this out by looking in `applications-v2` first (`cleanup.py:175-196`).
- Hidden IDs of results in progress, live `progress`, `edited`, the workflow tag on results, and the effect of `keep_old_results`.
- Finding a node from its result. No field or index for this is added now.

## 7. Effects on other repositories (findings only)

- **FastFuels-IaC:** slice 0 is required. The trigger belongs to #872.
- **Docs (FastFuels-Web):** `v2/api/explanation/quotas.mdx` and `v2/api/how-to-guides/users/check_usage_and_limits/` (response examples) become stale. Workflow pages are already planned in FastFuels-Web#481.
- **Python SDK:** the generated client needs a new build for the new endpoints, `max_workflows` and `usage.workflows`. Nothing is removed. I did not check how older SDK versions treat the new fields. Planned in fastfuels-sdk-python#291.
- **Webapp client:** needs a new build. Its two domain delete calls already send `force: true`, so the new 412 case does not affect them.
- **Breaking changes:** one small one. A domain that holds only workflows now needs `force=true`.

## 8. Questions for the maintainer

The build uses the recommended answers unless the maintainer changes them.

1. **Must #870 be deployed before the default workflow can be saved?** Recommended: yes. Keep the strict path check, build #871 now, and test with a stand-in path. The other option is to accept unknown paths, which lets typing errors through until Run.
2. **Do workflows expire?** Other resources expire 180 days after their last change; domains do not. Recommended: no. A workflow is saved work and holds no files. If yes, slice 4 also applies the TTL.
3. **Are these limits right?** Recommended: 200 workflows for each account, 50 nodes for each workflow, 150,000 characters for each body.
4. **Do the five `/geojson` calls count as uploads?** Recommended: yes, so they cannot be nodes. The API docs already call them uploads. If no, remove one condition and one test case.

### Critical Files for Implementation

- services/api/api/resources/domains/router.py
- services/api/api/resources/features/router.py (the pattern to follow)
- services/api/api/quota.py
- services/api/api/app.py
- services/walle/walle/cleanup.py
