# Design: Live Fuel Moisture for the Canopy (V1)

Status: in review (2026-12-28)

This document is the spec for the first fuel condition endpoint. "Agreed" holds only the decisions that the maintainer accepted. "Open Questions" holds everything else, with no answers filled in. A question moves to "Agreed" only after the maintainer decides it.

Code facts are from `origin/main` at commit `591df21d`.

## Objective

A user sets the live fuel moisture content (LFMC) of the canopy fuel after the trees are voxelized. The user can do that many times for one set of trees. LFMC is the mass of water in live foliage divided by the dry mass of that foliage, in percent.

Today a user can set only one value for all trees, and only while the crowns are built. A new value means a new voxelization. After V1, each new value, species table or set of tree values is one call on the finished canopy grid.

The users are fire scientists and fuel managers who prepare inputs for QUIC-Fire. In a workflow, LFMC is its own node with its own inputs.

## Agreed

All decisions are from 2026-12-28.

### The Pattern

1. Tree voxelization makes the canopy grid. This call exists.
2. The LFMC endpoint reads the finished canopy grid and makes a new 3D grid on the same voxels. The new grid holds only what changed. The canopy grid does not change.
3. The export takes each input from the grid that holds it. This works today.

### The Endpoint

1. The path is `POST /v2/domains/{domain_id}/grids/fuel-condition/canopy/lfmc`.
2. The last segment of the path says what the endpoint changes. `lfmc` changes moisture only.
3. A model that changes moisture and dry mass together gets its own endpoint beside `lfmc`. FastFuels does not couple the two by a rule of its own.
4. The result has one band, `fuel_moisture.live`, in `%`.

### The Request

```json
{
  "source_canopy_grid_id": "7c1f0a52d9e44b6c8a3e5f2b91d0c7aa",
  "date": "2026-08-28",
  "lfmc": {"method": "uniform", "value": 90}
}
```

| Field | Required | Meaning |
|---|---|---|
| `source_canopy_grid_id` | Yes | The finished canopy grid from tree voxelization |
| `lfmc` | Yes | How to get the values. `method` selects the other fields. |
| `date` | No | The day that the values describe. No V1 method computes with it. |

### The Methods

V1 has three methods:

| Method | What the user gives | What it reads |
|---|---|---|
| `uniform` | One value for all live foliage | The live foliage band |
| `species` | One value for each species, and an optional default for the others | The `spcd` band |
| `inventory_column` | One value for each tree, in a column of the source inventory | The `tree_id` band and the inventory |

```json
{"method": "uniform", "value": 90}
```

```json
{
  "method": "species",
  "values": [
    {"fia_species_code": 122, "value": 95},
    {"fia_species_code": 202, "value": 110}
  ],
  "default": 100
}
```

```json
{"method": "inventory_column", "column": "live_fuel_moisture"}
```

The new inventory column is `live_fuel_moisture`. It is optional.

### Compatibility

1. V1 makes no breaking change. Each request that works today works the same after V1, with the same defaults.
2. The live moisture setting of tree voxelization, `moisture_model.live`, gets a deprecation label and keeps its behavior.

### Moisture Values and Sources

1. A change of the Live fuel moisture node never rebuilds the trees. Only that node and the steps that read it run again.
2. In a DUET workflow, the Canopy fuel node asks for the band `fuel_moisture.live` and sends no `moisture_model`. The band then holds 100 %. DUET ignores this value (see "DUET Test").
3. A user can fill `live_fuel_moisture` by upload and by an edit of the inventory.
4. In `inventory_column`, a tree with no value gets 100 %. The call does not fail.
5. The source can be an uploaded 3D canopy grid that has the bands that the method needs.
6. If the inventory changed after the canopy grid was made, `inventory_column` continues. An edit keeps each `tree_id` (`services/standgen/standgen/modifications.py:77`, `services/standgen/tests/test_tree_ids.py:455`).

## Accepted Defaults

These are defaults to build with, from 2026-12-28. The maintainer did not review them one by one. Each one stands until the maintainer changes it.

1. In `species`, `default` is optional and is 100 %.
2. The source cannot be another LFMC grid.
3. Values are above 0, with no upper limit.
4. Voxels without live foliage hold 0.
5. Treevox computes the grid.
6. The `source` record holds the ID and the checksum of the canopy grid, the date, the method and its values. For `inventory_column` it also holds the checksum of the inventory.
7. The QUIC-Fire export rejects an LFMC grid that was made from a different canopy grid.
8. The deprecation label goes on `moisture_model.live` only, in the same release as the endpoint.
9. DUET keeps its required bands in V1.
10. The guest limit of 8 grids does not change.
11. If the inventory has no `live_fuel_moisture` column, `inventory_column` fails with status 422 and names the column.
12. If a tree is in the canopy grid but no longer in the inventory, its voxels get 100 %.

## Success Criteria

These conditions follow from the agreed decisions and the defaults. V1 is done when all of them are true:

1. For each of the three methods, a request returns status 201 and a pending grid, and the grid completes.
2. The new grid has the CRS, transform, shape, vertical resolution and vertical origin of its canopy grid.
3. `uniform` with 90 gives 90 in each voxel with live foliage.
4. `species` gives each listed species its value, and gives each other species the default. Without `default`, each other species gets 100.
5. `inventory_column` gives each voxel the value of the tree that its `tree_id` names. A tree with no value, or a tree that is no longer in the inventory, gives 100.
6. The checksum and the data of the canopy grid are the same before and after the call.
7. A request without `date` succeeds.
8. A QUIC-Fire export accepts `canopy_bulk_density` from the canopy grid and `canopy_moisture` from the new grid. `treesmoist.dat` holds the new values above the surface layer.
9. If the canopy grid lacks a band that the method reads, the request fails with status 422 and names the band. A missing `live_fuel_moisture` column fails in the same way. Other grid endpoints do this today (`services/api/api/resources/grids/utils.py:428`).
10. V1 changes no assertion about moisture in the voxelization tests of today. `{"live": {"value": 80}}` without `method` still works. Issue #867 can change the assertions about the origin and the shape of the grid.
11. OpenAPI shows `deprecated: true` on `moisture_model.live`.
12. `uniform` works on an uploaded 3D grid with `bulk_density.foliage.live`.
13. A request with an LFMC grid as the source fails with status 422.
14. A user can fill `live_fuel_moisture` by upload and by an inventory edit, and `inventory_column` then uses the values with the canopy grid that exists.
15. A QUIC-Fire export with an LFMC grid from a different canopy grid fails with a clear message. Each export request without an LFMC grid works as it does today.

## Known Limits

- In a voxel that two crowns share, the canopy grid adds the dry mass but keeps the label of one tree (`services/treevox/treevox/voxelize.py:972-994`). `species` and `inventory_column` give that voxel the value of the labeled tree only.
- Tree voxelization does not write `spcd` or `tree_id` unless the user asks for them. `species` needs the first and `inventory_column` needs the second. To add a band later, the user must voxelize the trees again.
- The default workflow asks for `bulk_density.foliage.live`, `savr.foliage` and `leaf_area_density`, and adds `spcd` and `fuel_moisture.live` only for DUET. It never asks for `tree_id`. So `inventory_column` never works on its canopy grid, and `species` works only in a DUET workflow.
- DUET requires `fuel_moisture.live` in the canopy grid itself (`services/api/api/resources/grids/duet/schema.py:299`). A user of DUET must still ask voxelization for that band. The request can omit `moisture_model`, so it does not use the deprecated field. The band then holds 100 %, and the stored `source` of the grid still shows `moisture_model.live` with that value.
- In a workflow, an edit of the tree inventory sets the nodes after it back to waiting, and Canopy fuel is one of them. So an edit of only the moisture column builds the crowns again. The first version of the webapp offers only `uniform` in the Live fuel moisture node, so the case does not occur there. A direct API call on the finished canopy grid builds nothing again.
- An uploaded grid records no inventory, so `inventory_column` cannot find its trees.
- An inventory edit sets one value for all trees that match its conditions. To give many trees different values, an upload is the practical way.
- One workflow can hold three times: `date` here, `date_time` in LeafLux (UTC), and `month` and `time` in Fosberg (local time). No code makes sure that they agree.

## DUET Test

DUET gives the same result for each canopy moisture. The test ran locally on 2026-12-28 with the program that production is set to use, built from commit `aab00da` of `lanl/Trees`.

The input was the foliage of a real test canopy (150 by 150 by 37 voxels at 2 m) for 5 years. That grid has no species band, so the test assigned three species (122, 202 and 746) in a pattern of tiles. Only the canopy moisture differed between the first five runs:

| Run | Canopy moisture | Output files against the first run |
|---|---|---|
| 1 | 100 % | Reference |
| 2 | 100 %, repeated | All 8 identical |
| 3 | 60 % | All 8 identical |
| 4 | Random, 30 % to 200 % for each voxel | All 8 identical |
| 5 | 0 % | All 8 identical |
| 6, control | 100 %, with half of the foliage mass | 7 of 8 differ |

The source code agrees. DUET reads the canopy moisture and copies it to its tree arrays. It computes litter and grass moisture from its own species and grass values.

## Tech Stack and Structure

V1 uses the stack that exists: Python 3.13, FastAPI, Pydantic, Zarr, pytest and uv. It needs no new dependency. The API package follows the path, as the Fosberg and LeafLux packages do:

```text
services/api/api/resources/grids/fuel_condition/canopy/lfmc/        router.py, schema.py, examples.py
services/api/tests/resources/grids/fuel_condition/canopy/lfmc/      test_schema.py, test_router.py
services/api/api/resources/grids/voxelize/inventory/tree/schema.py  the deprecation label
```

Issue #867 also changes the voxelization `schema.py`, because it adds an `alignment` field. It moves the default origin of the voxel grid to the corner of the domain. The LFMC grid copies the lattice of its canopy grid, so criterion 2 holds before and after that change.

Treevox computes the grid. Its handler goes into `services/treevox/treevox/handlers/`, and `services/treevox/treevox/dispatch.py` selects it. The new inventory column also changes the upload and edit models of the API, the uploader and standgen.

## Code Style

The `lfmc` field follows the form of the canopy inventory request (`services/api/api/resources/grids/canopy/inventory/schema.py:298-461`). Each method is one model, and `method` selects it:

```python
class UniformLfmc(BaseModel):
    """One live fuel moisture value for all live foliage."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["uniform"]
    value: float = Field(description="Live fuel moisture content (%).")


Lfmc = Annotated[
    UniformLfmc | SpeciesLfmc | InventoryColumnLfmc,
    Field(discriminator="method"),
]
```

The request model publishes its input bands with `input_requirements`, with a `when` on `lfmc.method` for the bands that only one method reads.

## Commands

Run each command from the directory of the service. The router tests need the API server at `http://127.0.0.1:8080`.

```bash
uv run pytest tests/resources/grids/fuel_condition/canopy/lfmc/test_schema.py -v
uv run pytest tests/resources/grids/fuel_condition/canopy/lfmc/test_router.py -v
uv run pytest tests/ -v
```

Run `pre-commit run --all-files` from the root of the repository. It runs ruff.

## Testing Strategy

| Level | What it proves |
|---|---|
| Schema tests | Each method accepts its own fields and rejects the others. `date` is optional. |
| Router tests on the live server | Status 201 for each method, and status 422 for a missing band or a wrong grid |
| Worker unit tests | Criteria 2 to 5, on a small canopy grid with two species and one shared voxel |
| Integration test | Voxelization, LFMC and QUIC-Fire export in order (criteria 6 and 8) |
| Voxelization tests of today | No change of behavior (criterion 10) |

## Boundaries

- Always: run the full test suite before a merge, because a merge to `main` deploys the services. Use the unit `%`.
- Ask first: a new dependency, a change of a stored document, a change to a shared module in `services/lib`, an issue in another repository.
- Never: change `moist_merge` or another default, change the canopy grid, add GDAL to the API, remove `moisture_model.live` in v2.

## Out of Scope (Deferred)

- The method `grid`, which reads a moisture map. No open and maintained LFMC raster exists for the United States.
- A model that changes moisture and dry mass together. It needs a known season for the reference dry mass.
- Live moisture of surface fuel. It is a 2D band of another family of endpoints.
- Moisture of dead foliage in crowns. No export reads it today.
- Different moisture for new and old foliage in one voxel.

## Effects on Other Repositories

No issue was created. Each effect needs a decision from the maintainer.

- FastFuels-Web documentation: a new how-to guide for the endpoint. The voxelization guide and the QUIC-Fire tutorial teach the deprecated field.
- `fastfuels-sdk-python`: new models, one new function, and a deprecation note on `moisture_model`.
- Webapp client (FastFuels-Web): a new client build, a form for the endpoint, and a decision on how to show the deprecated field.

## Open Questions

No question is open before the work starts.

### After V1

1. Does DUET stop requiring `fuel_moisture.live`? The test shows that the band has no effect.

## Change Log

- 2026-12-28: First version, from version 3 of the proposal. `date` is optional, and the inventory column is `live_fuel_moisture`.
- 2026-12-28: Facts checked against the code: issue #867, uploaded canopy grids, the bands of the default workflow, DUET without `moisture_model`, and the three times. No decision changed.
- 2026-12-28: Six decisions and ten defaults. DUET test added. Open questions reduced from 14 to 4.
- 2026-12-28: The last three questions became two defaults and one known limit.
