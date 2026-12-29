# Plan: Live Fuel Moisture for the Canopy (#870)

All paths are relative to the repository root. Code is at `c326ce7b` (the spec commit on top of `591df21d`). "Inferred" means the code was not read or the behavior was not run.

No project test was run for this plan. Some library behavior was checked in memory with the service environments of the main checkout, marked "checked in memory".

## Corrections to the spec and the issue

The spec is right about the code in every place that changes the design. Six points matter:

1. **The spec understates the standgen work.** An edit cannot fill a missing column correctly today. `apply_action` writes the column into the parquet (`services/standgen/standgen/modifications.py:204`), but the handler returns only columns that the document already lists (`services/standgen/standgen/handlers/modifications.py:70-72`). The API would then say the column is missing. A condition on a missing column raises `KeyError` (`modifications.py:133`). An empty partition returns early without the column (`:89-90`). Slice 3 fixes this.
2. **There is no union of source types.** The grid response has `source: dict` (`services/api/api/resources/grids/schema.py:321`), so there is nothing to extend. LFMC source fields will not appear in OpenAPI, like every other grid source.
3. **`treesmoist.dat` holds a fraction, not percent.** 90 % is stored as 0.9 (`services/exporter/tests/integration/test_quicfire.py:120-123`). Read criterion 8 this way.
4. **Two rules can conflict.** The label must ship with the endpoint (spec default 8), and it must wait for #867 (issue, "Order"). #867 is still open. See Question 1.
5. **The issue omits some criteria.** Its checklist lacks three spec criteria: a request without `date`, an uploaded source grid, and filling the column by upload and by edit. The issue text does describe all three.
6. **The issue labels name only API and Treevox.** The uploader and standgen change too.

## 1. Summary

- Treevox gets a small array-only handler. It reads the canopy grid lazily and writes one band on the same voxels.
- The uploader and standgen learn the column `live_fuel_moisture`.
- The API gets the column, the endpoint, the export pair check and the deprecation label.
- There are 8 slices in **two pull requests**: workers first (slices 1-3), then the API (slices 4-8).
- One pull request is not safe. Each service has its own workflow, started by path filters (`.github/workflows/api.yml:9-17`), and nothing orders them.
- `services/lib` and the exporter do not change.

**Treevox holds up as the choice.** The code shows no real reason against it.

- LeafLux is already an array-only 3D grid-to-grid job there (`services/treevox/treevox/dispatch.py:34-35`).
- `main.py` needs only `gcs_path`, `georeference` and `chunk_shape` from a handler (`main.py:137-147`).
- DUET already uses `load_zarr` and `save_zarr` there (`handlers/duet.py:50`).
- Memory is about one `(nz, 500, 500)` chunk per band for each dask thread. It does not grow with the domain area. `inventory_column` adds a small tree table.

## 2. Slices

| Slice | Service | Pull request | Can be built at the same time as |
|---|---|---|---|
| 1 LFMC handler | Treevox | A | 2, 3 |
| 2 Column in uploads | Uploader | A | 1, 3 |
| 3 Column in edits | Standgen | A | 1, 2 |
| 4 Column in the API | API | B | 5, 6 |
| 5 Endpoint | API | B | 4, 6 |
| 6 Export pair check | API | B | 4, 5 |
| 7 Deprecation label | API | B | none, after #867 |
| 8 End-to-end test and cleanup | API tests | B | none, last |

Pull request A uses its own branch from `main`, so it does not carry `specs/` to `main`. Merge B only after the three worker workflows of A are green. Then update the issue branch from `main`.

### Contract between slices 1, 5 and 6

Fix this first, so the slices can be built in parallel. The stored `source` is:

```json
{
  "operation": "lfmc", "input": "grid", "entity": "canopy",
  "source_canopy_grid_id": "...", "source_canopy_grid_checksum": "...",
  "source_inventory_id": "...", "source_inventory_checksum": "...",
  "date": "2026-08-28",
  "lfmc": {"method": "species", "values": [{"fia_species_code": 122, "value": 95}], "default": 100}
}
```

The two inventory fields exist only for `inventory_column`. `date` exists only if the user sent it.

### Slice 1: Treevox computes the grid

**Goal:** an LFMC grid document completes for all three methods.

**Files**
- Create `services/treevox/treevox/handlers/lfmc.py`
- Change `services/treevox/treevox/dispatch.py`: a `case ("lfmc", "grid", "canopy")`, the `HandlerResult` type (line 18) and the "Supported sources" text (lines 40-45)
- Change `services/treevox/TREEVOX.md`: one line in "Layout"
- Create `services/treevox/tests/handlers/test_lfmc.py` and `services/treevox/tests/integration/test_lfmc.py`
- Change `services/treevox/tests/test_dispatch.py`

**What the handler does**
1. Load the canopy grid document. Take CRS, transform, shape, `z_resolution` and `z_origin` from its `georeference`, not from the zarr attributes. Uploaded grids have no such attributes (`handlers/leaflux.py:74-93`). Take the chunk shape from the document's `chunks`.
2. Open the bands with `load_zarr`. Fail with a clear `ProcessingError` if a band is missing.
3. Build the foliage mask: `bulk_density.foliage.live > 0`, and not the band's `rio.nodata`. The exporter excludes nodata in the same way (`services/exporter/exporter/handlers/quicfire.py:130-136`).
4. Outside the mask, write 0. Inside, write the value:
   - `uniform`: the one value.
   - `species`: look up `spcd` in the list, else `default`.
   - `inventory_column`: look up `tree_id` in the inventory, else 100.
5. Use one shared function for both lookups: a pandas `Series`, `reindex` on the masked labels, then `fillna`. Run it per chunk with `xr.apply_ufunc(..., dask="parallelized")`.
6. Read the inventory with `read_inventory(id, required_columns=["live_fuel_moisture"], include_tree_id=True, domain_id=...)` (`services/lib/lib/inventory_io.py:130-139`).
7. Write float32 with `save_zarr`. Copy the coordinates. Write the three lattice attributes as `init_store` does (`storage.py:139-144`). Set `var.encoding["fill_value"] = 0.0` before the call, to match voxelized grids. Without it the fill value is NaN (checked in memory). Do not pass `encoding=` (`services/lib/lib/zarr_utils.py:13-23`).

**How empty voxels are told apart:** only the foliage mask decides. The fill value of `spcd` and `tree_id` is 0 (`storage.py:47-48`), but the handler never uses 0 to detect "no foliage". A foliage voxel with label 0 gets the default.

**Tests first**
- Small grid with two species, one shared voxel, an empty voxel, a NaN voxel and a nodata voxel
- `uniform` 90; `species` with and without `default`; `inventory_column` with a null value and with a removed tree
- Lattice, coordinates, dtype, fill value and chunk shape equal the canopy grid's
- Lattice comes from the document when the zarr has no attributes
- Missing band and missing georeference fail clearly; dispatch routes the triple
- Integration: voxelize the Blue Mountain inventory with `treevox_runner`, run each method, check that the canopy data did not change

**Verify** (from `services/treevox`): `uv run pytest tests/ --ignore=tests/integration -v`, then `uv run pytest tests/integration/test_lfmc.py -v`

**Depends on:** nothing. **Safe alone:** yes. No API sends this source yet.

### Slice 2: The uploader accepts the column

**Goal:** a file with live fuel moisture values keeps them.

**Files**
- Change `services/uploader/uploader/handlers/inventory.py`: `_V2_COLUMNS` (37-49), `_COLUMN_METADATA` (56-68, continuous, `%`), `_InventorySchema` (96-122), `_PARQUET_SCHEMA` (131-148, float64)
- Change `services/uploader/tests/unit/handlers/test_inventory.py` and `test_inventory_streaming.py`, and `services/uploader/tests/integration/test_inventory_upload.py`

Follow `crown_radius` in each place. The rule is `gt=0`, nullable, no upper limit. Reject infinity.

**Tests first:** copy `TestCrownRadius` (`test_inventory.py:645-695`). Mapped values are kept, nulls are allowed, 0, negative and infinite values fail, 250 passes, and an absent column is not listed in the document.

**Verify** (from `services/uploader`): `uv run pytest tests/unit -v`, then `uv run pytest tests/integration/test_inventory_upload.py -v`

**Depends on:** nothing. **Safe alone:** yes. It must deploy before slice 4, because unknown columns are dropped without an error (`services/uploader/uploader/handlers/inventory_reader.py:69`).

### Slice 3: Standgen can add the column in an edit

**Goal:** an edit fills `live_fuel_moisture` even if the inventory does not have it.

**Files**
- Change `services/standgen/standgen/modifications.py`: one small function that takes the dataframe, the column list and the rules
- Call it before `map_partitions` in `services/standgen/standgen/handlers/modifications.py:58`, `handlers/pim.py:237` and `handlers/chm.py:200`
- Tests: `services/standgen/tests/test_modifications_dask.py`, `tests/handlers/test_modifications.py`, `tests/handlers/test_pim.py`, `tests/handlers/test_chm.py`

**What the function does**
1. If no condition or action names `live_fuel_moisture`, return both inputs unchanged.
2. If the dataframe lacks the column, add it as float64 with NaN. Every partition then has the same columns.
3. If the column list lacks it, append `{"key": "live_fuel_moisture", "type": "continuous", "unit": "%"}`.
4. The handler uses the returned list both for the summary and for the result.

`pim.py` and `chm.py` need it because creation requests take the same rules (`services/api/api/resources/inventories/tree/pim/schema.py:71`, `tree/chm/schema.py:177`). The fusion handler is covered through `expand_plots` (`handlers/pim_chm_fusion.py:190`).

The worker adds the column to the document, not the API. If the job fails, the document stays true.

**Tests first**
- Edit an inventory without the column: values are set, other trees are null, the document lists the column with a summary
- An empty partition gets the same columns as the others
- A condition on the missing column matches no tree and does not raise
- The column is in the parquet but not in the document (uploads pad it): the document lists it after the edit
- Rules that do not name the column give the same output as today

**Verify** (from `services/standgen`): `uv run pytest tests/ --ignore=tests/integration -v`

**Depends on:** nothing. **Safe alone:** yes. It must deploy before slice 4.

### Slice 4: The API knows the column

**Goal:** users can map the column in an upload and set it in an edit.

**Files**
- Change `services/api/api/resources/inventories/schema.py`: `LIVE_FUEL_MOISTURE_COLUMN` beside `CROWN_RADIUS_COLUMN` (line 154). Do not add it to `BASE_INVENTORY_COLUMNS`.
- Change `services/api/api/resources/inventories/tree/upload/schema.py`: a field beside `crown_radius` (76-82)
- Change `services/api/api/resources/inventories/modification_models.py`: the enum (30-37), `ATTRIBUTE_UNITS` with `None` (41-47), the module docstring
- Change `services/api/api/resources/inventories/modifications/router.py`: the attribute list in the docs (82-94)
- Tests: `services/api/tests/resources/inventories/test_modification_models.py`, `test_modifications_router.py`, `tree/upload/test_schema.py`

**Rule for actions on this column:** only `replace`, with a number above 0. The action model accepts text and any number today (`modification_models.py:231`), and standgen can only clamp at 0 or more (`standgen/modifications.py:54-58`). This rule keeps values above 0. More modifiers can come later without a break. Leave the column out of expressions.

**Tests first:** mapping accepted; `replace` with 90 accepted; 0, negative, text, infinity, `add` and a `unit` rejected; conditions accepted; existing attributes unchanged.

**Verify** (from `services/api`): `uv run pytest tests/resources/inventories/ -v`

**Depends on:** slices 2 and 3 deployed. **Safe alone:** yes, after them.

### Slice 5: The endpoint

**Goal:** `POST /v2/domains/{domain_id}/grids/fuel-condition/canopy/lfmc` returns 201 and queues the job.

**Files**
- Create `services/api/api/resources/grids/fuel_condition/{__init__,router}.py`, `fuel_condition/canopy/{__init__,router}.py`, `fuel_condition/canopy/lfmc/{__init__,router,schema,examples}.py`. The nesting follows `grids/fuel_moisture/router.py`.
- Change `services/api/api/resources/grids/router.py`: one import and one `include_router(..., prefix="/fuel-condition")`
- Create `services/api/tests/resources/grids/fuel_condition/canopy/lfmc/{test_schema,test_router}.py`, with `__init__.py` at each level

**Schema**
- Three method models with `extra="forbid"`, selected by `method`, as in the spec.
- `value` and `default`: `gt=0, allow_inf_nan=False`. `default` is 100.
- `values`: at least one entry. Reject a species code that appears twice.
- `column`: `Literal["live_fuel_moisture"]`. This stops `dbh` from being read as moisture.
- `date`: write `import datetime` and `datetime.date | None`. With `from datetime import date`, a field named `date` fails at class creation (checked in memory).
- Do not extend `CreateGridRequestBase`. 3D grids take no modifications (`solar/irradiance/leaflux/schema.py:103-105`).
- Band: reuse `TREE_BAND_DEFS[TreeBand.fuel_moisture_live]`. A new band enum needs its own published metadata.
- Requirements: foliage and `dims=3` always; `spcd` when `lfmc.method` is `species`; `tree_id` when it is `inventory_column`. The inventory column can only be described in text, because the request has no inventory field.

**Router:** copy the order of the LeafLux router (`leaflux/router.py:70-133`).
1. Quota check, then load the completed canopy grid, then `validate_grid_input`. This gives the 422 that names the band (`grids/utils.py:339-363`).
2. For `inventory_column`:
   - No `source_inventory_id` in the canopy `source`: 422 that says an uploaded grid has no inventory.
   - Inventory deleted: 422, not 404, as for a deleted CHM (`voxelize/inventory/tree/router.py:286-298`).
   - Inventory not completed: 422.
   - Column missing: 422 that names it. Use `incomplete_inventory_columns` with the column in `nullable` (`grids/utils.py:318-336`).
   - Do not compare the inventory checksum with the canopy grid's record. An edited inventory must work.
3. Dump the source with `mode="json", exclude_none=True`, so `date` is stored as text. Store it, queue it to Treevox, register the dispatch.

An LFMC grid as the source fails by itself: it has no `bulk_density.foliage.live`. Add a test, not a check.

**Tests first**
- Schema: each method accepts its own fields and rejects the others; `date` optional; bad values; duplicate species
- Router: 201 for each method and the full stored source; 201 without `date`; 201 for an uploaded 3D grid with `uniform`
- Router 422: each missing band, 2D grid, LFMC source, upload with `inventory_column`, missing column, deleted or pending inventory
- Router: 201 with an inventory whose checksum changed; canopy document unchanged after the call
- `tests/test_openapi.py` passes without a change

**Verify** (from `services/api`, with the server at `http://127.0.0.1:8080`): `uv run pytest tests/resources/grids/fuel_condition tests/test_openapi.py -v`

**Depends on:** slice 1 deployed. Otherwise Treevox fails the grid with `UNKNOWN_SOURCE` (`dispatch.py:36-46`). **Safe alone:** yes, after slice 1.

### Slice 6: The export pair check

**Goal:** QUIC-Fire rejects LFMC from another canopy grid.

**Files**
- Change `services/api/api/resources/grids/exports/quicfire/validators.py`: one function, called in `validate_quicfire_request` after the role contract loop (253-254)
- Change `services/api/tests/resources/grids/exports/quicfire/test_validators.py` and `test_router.py`

**Rule:** run only if the `canopy_moisture` grid has `source.operation == "lfmc"`. Compare its `source_canopy_grid_checksum` with the `checksum` of the `canopy_bulk_density` grid. If no checksum was recorded, compare the IDs. On a mismatch, return 422 with both grid IDs and what to do. Both documents are already loaded (`validators.py:85-110`), so no extra read is needed. Use `.get("source") or {}`, because test documents have no `source`.

| Case | Result |
|---|---|
| Same canopy grid | Passes |
| Duplicate of the canopy grid or of the LFMC grid | Passes. A duplicate keeps checksum and source (`grids/duplicate/router.py:137,186-190`). |
| Canopy grid voxelized again | Rejected. It has a new checksum. |
| Canopy grid edited later | Cannot happen: 3D grids reject edits (`grids/modifications/router.py:210-215`). If allowed later, the checksum changes and the export is rejected. |
| Original canopy grid deleted, duplicate used | Passes. The check never loads the original. |
| Moisture from voxelization or an upload | Not checked. Works as today. |

**Tests first:** one test for each row that can occur, plus the missing checksum. All existing export tests stay unchanged.

**Verify** (from `services/api`): `uv run pytest tests/resources/grids/exports/quicfire/ -v`

**Depends on:** the source contract only. **Safe alone:** yes. It must not deploy later than slice 5.

### Slice 7: The deprecation label

**Goal:** OpenAPI shows `deprecated: true` on `moisture_model.live`.

**Files**
- Change `services/api/api/resources/grids/voxelize/inventory/tree/schema.py:464`
- Change `services/api/tests/resources/grids/voxelize/inventory/tree/test_schema.py`

Use `Field(default=None, json_schema_extra={"deprecated": True}, description=...)`. The description names the new endpoint. Do not use `Field(deprecated=True)`: it gives the same schema but warns each time code reads the field (checked in memory), and line 720 reads it on requests with a live band. The API has no earlier precedent for a deprecated field.

**Tests first:** the schema shows the label on `live` and not on `dead`; `{"live": {"value": 80}}` without `method` gives 80. Change no existing moisture assertion.

**Verify** (from `services/api`): `uv run pytest tests/resources/grids/voxelize tests/test_openapi.py -v`

**Depends on:** #867, unless Question 1 says otherwise. **Safe alone:** yes.

**Overlap with #867:** only this file and its test file, as a text conflict. The LFMC grid copies the canopy lattice, so slices 1 and 5 do not depend on the new origin. #867 may also edit `TREEVOX.md` (inferred).

### Slice 8: End-to-end test and cleanup

**Goal:** prove the whole chain, then remove the planning files.

**Files**
- Create `services/api/tests/e2e/test_lfmc.py`
- Delete `specs/fuel-moisture/design.md` and `specs/fuel-moisture/plan.md` in the last commit before the merge

**The test**
1. Voxelize the session's Blue Mountain inventory with foliage, `spcd` and `tree_id`. Make a new grid. Do not change the shared static fixture, which lacks both label bands (`tests/e2e/test_create_fixtures.py:69-74`).
2. Record the canopy checksum and data. Run `uniform` 90 and `species`.
3. Edit the inventory: set `live_fuel_moisture` for one species. Run `inventory_column` on the same canopy grid.
4. Export to QUIC-Fire with density from the canopy grid and moisture from the LFMC grid. Above layer 0, `treesmoist.dat` is 0.9 where there is foliage and 0 elsewhere. It is y-flipped.
5. Check that the canopy checksum and data did not change.

The e2e client runs real worker jobs. The normal router tests skip them (`tests/e2e/conftest.py`, `client`).

**Verify**
- `uv run pytest tests/e2e/ -v` from `services/api`. Run the folder, not one file: chained tests need their upstream test in the same session.
- `uv run pytest tests/ -v` in the API, Treevox, uploader and standgen
- `pre-commit run --all-files` from the root
- `git diff --stat origin/main -- specs/` shows nothing before the merge

**Depends on:** all other slices.

## 3. Success criteria

| # | Criterion | Slice | Test |
|---|---|---|---|
| 1 | 201, pending, completes | 5, 1, 8 | `lfmc/test_router.py`; `test_lfmc.py` (Treevox integration, e2e) |
| 2 | Same lattice | 1 | `tests/handlers/test_lfmc.py`, lattice test |
| 3 | `uniform` 90 | 1 | `test_lfmc.py`, uniform test |
| 4 | `species` and default | 1 | `test_lfmc.py`, species with and without `default` |
| 5 | `inventory_column`, null, removed tree | 1 | `test_lfmc.py`, inventory tests |
| 6 | Canopy unchanged | 1, 5, 8 | Treevox integration, `test_router.py`, e2e step 5 |
| 7 | No `date` | 5 | `test_schema.py`, `test_router.py` |
| 8 | QUIC-Fire uses both grids | 8 | e2e step 4 |
| 9 | 422 names band or column | 5 | `test_router.py`, one test per band and one for the column |
| 10 | Voxelization unchanged | 7 | Existing tests unedited, plus the `{"value": 80}` test |
| 11 | `deprecated: true` | 7 | Voxelization `test_schema.py` |
| 12 | Uploaded 3D grid | 5, 1 | `test_router.py` upload source; `test_lfmc.py` without zarr attributes |
| 13 | LFMC source rejected | 5 | `test_router.py` |
| 14 | Fill by upload and by edit | 2, 3, 4, 8 | `test_inventory_upload.py`; `test_modifications.py`; e2e step 3 for the edit |
| 15 | Wrong pair rejected | 6 | `test_validators.py`, `test_router.py` |

## 4. Risks

| Risk | Evidence | Handling |
|---|---|---|
| The API deploys before the workers | Separate workflows, `.github/workflows/api.yml:9-17` | Two pull requests. Wait for green worker runs. |
| An API rollback breaks reads of inventories with the new rule | The stored rules use the closed enum, `modification_models.py:30-37`; response field `inventories/schema.py:240` | After release, fix forward. Do not roll back past slice 4. |
| New uploads get an extra empty column in full CSV and Parquet exports | The uploader pads optional columns, `uploader/handlers/inventory.py:471-480` | Accept. `crown_radius` does this today. Say it in the pull request. |
| A file that already has a `live_fuel_moisture` header was ignored before and is now checked | `services/uploader/uploader/handlers/inventory_reader.py:69` | Accept. A bad value now fails the upload. Say it in the pull request. |
| Uploaded nodata counts as foliage (a large positive fill value) | The uploader opens with default decoding, `uploader/handlers/grid.py:346-351`; `load_zarr` returns raw values, `lib/zarr_utils.py:121-141`. The combined effect is inferred. | The mask excludes `rio.nodata`. A unit test covers it. |
| An old canopy grid has row numbers in `tree_id`, not inventory IDs | Commits `7ae98379` and `f0f39f18` (2026-09-23) changed the source of the band | Values could go to the wrong tree. A grid from before that date must be voxelized again. State it in the endpoint docs. How many such grids exist was not checked. |
| The inventory changes after the request and before the job | The checksum is recorded at request time, as in `voxelize/inventory/tree/router.py:304-306` | Accept. Same as voxelization today. |
| A column with only nulls gives 100 everywhere | The column is nullable by decision | Accept. It follows "a tree with no value gets 100". Say it in the docs. |
| Dead trees are filtered out on read, so they count as "not in the inventory" | `lib/inventory_io.py:243-244` | Voxelization uses the same reader. Only a tree whose status differs between the two reads is affected; it gets 100. |

## 5. Effects on other repositories

Findings only. No issue was created.

- **Documentation (FastFuels-Web, `documentation/src/content/docs/v2/api/`).** A new how-to guide is needed. These teach or show `moisture_model`: `explanation/voxelization.mdx:384`, `how-to-guides/grids/voxelize_inventory.mdx:372` and its two `create_quicfire_bands` examples. Stored responses of the QUIC-Fire tutorial and the DUET guide also show it. The upload and edit guides need the new column (inferred).
- **Python SDK.** The client must be generated again. It needs one new function and a deprecation note on `moisture_model` (`fastfuels_sdk/v2/inventories.py:667,703,821`). `crown_radius` appears in the hand-written `fastfuels_sdk/v2` modules, so the new column may need the same treatment (inferred).
- **Webapp.** The client must be generated again. The voxelization form shows `moisture_model`. Decide how to show the deprecated field. The new endpoint needs a form.

These checkouts were on other branches, so line numbers can differ from `main`.

## 6. Questions for the maintainer

The plan uses the recommended answers unless the maintainer changes them.

1. **If #867 is not merged when the endpoint is ready, what gives?** Recommended: ship the label with the endpoint and do not wait. It changes one line, far from where `alignment` goes, so the #867 branch has at most a small text conflict. The other choice is to hold pull request B.
2. **Is it right that an edit of `live_fuel_moisture` accepts only `replace` with a value above 0?** Recommended: yes. It guarantees the "above 0" rule, and more modifiers can be added later without a break. If you want `multiply` and the others now, slices 3 and 4 need a rule for results of 0 or less.

## 7. Notes from the worker build, for the API pull request

- **A rule that reads a missing column is already rejected with a 422.** PR #878 (issue #320) was merged on 2026-12-29. `validate_modification_columns` in `inventories/utils.py` checks every column against the inventory's `columns`, so slice 4 only adds the attribute. Add a test that a condition on `live_fuel_moisture` is rejected when the column is missing, and accepted after a rule that sets it.
- #878 also replaced `add_live_fuel_moisture` in Standgen with `add_replaced_columns`. Slice 3 above describes the older version.
- When the inventory has the column, a "not equal" condition still matches trees with no value, as it does for other columns. State this in the API docs of the condition.
- Standgen does not enforce "above 0". The API must allow only `replace` with a value above 0.
- The job needs `chunks.shape` and a 3D `georeference` in the canopy grid's document.
- Old canopy grids need no special check. On 2026-12-29 the database had 25 completed 3D grids from before the tree numbering fix (2026-09-24). None has a `tree_id` band, and all have `chunks.shape`.
- Never send `default: null`.
- Open question: the design says "no upper limit", but a value too large for a 32-bit float, such as 1e39, breaks every voxel. Ask the maintainer if the API should reject those.
- Packed canopy uploads no longer get 0%: PR #880 (issue #875) was merged on 2026-12-29.
- PRs #889 and #890 (open on 2026-12-29) change `modification_models.py` and `modifications/router.py`, as slice 4 does. Expect small text conflicts.

### Critical Files for Implementation
- `services/treevox/treevox/handlers/leaflux.py` (pattern for the new `lfmc.py` beside it)
- `services/api/api/resources/grids/solar/irradiance/leaflux/router.py` (pattern for the new endpoint)
- `services/standgen/standgen/handlers/modifications.py`
- `services/uploader/uploader/handlers/inventory.py`
- `services/api/api/resources/grids/exports/quicfire/validators.py`
