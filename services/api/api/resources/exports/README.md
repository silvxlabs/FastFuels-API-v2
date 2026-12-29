# V2 Export Resource

Exports let users download v2 data in usable formats (GeoTIFF, QUIC-Fire, etc.).

## Design Decisions

- **Format in URL**: `/exports/geotiff`, not a discriminator field in body
- **Two creation endpoints**: Domain-level for one or more grids, per-grid for single grid convenience
- **Lifecycle CRUD is top-level**: `GET /v2/exports/{id}`, `DELETE /v2/exports/{id}`
- **Exports survive domain deletion**: No cascade delete; exports are standalone artifacts
- **Separate exporter-v2 backend service**: Not griddle — different concerns (read + convert + upload vs fetch +
  compute + store)

## Endpoints

### Creation (domain-scoped, under grids)

| Endpoint                                                       | Body field for grid(s)    | Use case                                    |
|----------------------------------------------------------------|---------------------------|---------------------------------------------|
| `POST /v2/domains/{domain_id}/grids/exports/geotiff`           | `grid_ids: list[str]`     | Export one or more grids                    |
| `POST /v2/domains/{domain_id}/grids/{grid_id}/exports/geotiff` | *(none — grid_id in URL)* | Export a single grid                        |
| `POST /v2/domains/{domain_id}/grids/exports/quicfire`          | typed roles (see below)   | Combined surface + canopy fuel (+ terrain)  |

### Creation (feature)

`POST /v2/domains/{domain_id}/features/{feature_id}/exports/{format}`, with `format` one of `parquet`,
`geopackage`, `geodatabase`, `shapefile`. The body holds only `name`, `description`, `tags` and
`expiration_days`. The router also checks that the feature's GeoParquet blob exists (422 if not).

### Lifecycle (top-level)

```
GET    /v2/exports                     # List exports (filter by domain_id, source_name, tag)
GET    /v2/exports/{export_id}         # Get status + signed URL + curl
PATCH  /v2/exports/{export_id}         # Update name/description/tags
DELETE /v2/exports/{export_id}         # Delete export + GCS files
```

## Request Examples

### Export a single grid (per-grid endpoint)

```
POST /v2/domains/{domain_id}/grids/{grid_id}/exports/geotiff
```

```json
{
    "bands": ["fuel_load.1hr", "fuel_load.10hr"],
    "name": "Fuel loads only",
    "tags": ["surface-fuel"]
}
```

The body is optional — send `{}` to export all bands with no metadata.

### Export multiple grids (domain-level endpoint)

```
POST /v2/domains/{domain_id}/grids/exports/geotiff
```

```json
{
    "grid_ids": ["abc123def456", "ghi789jkl012"],
    "name": "Surface fuels + topography",
    "tags": ["combined"]
}
```

### QUIC-Fire combined export (typed roles)

```
POST /v2/domains/{domain_id}/grids/exports/quicfire
```

Each role is `{grid_id, band}`. Three roles are required (`surface_fuel_load`,
`surface_fuel_depth`, `surface_moisture`). The canopy roles (`canopy_bulk_density`,
`canopy_moisture`) are paired — supply both or neither. `topography`,
`canopy_savr`, and `surface_savr` are optional. With canopy roles, the SAVR
roles are paired too.

Omit both canopy roles for a surface-only export. The fire grid is then one
layer (`nz = 1`, `z_origin = 0`), and each `.dat` file holds only the surface
fuel: `treesrhof = fuel_load / dz`, `treesmoist = moisture / 100`,
`treesfueldepth = depth`, and `treesss = 2 / surface_savr` when
`surface_savr` is given. `canopy_savr` is rejected. The merge fields have no
effect. This matches the v1 surface-only QUIC-Fire export.

```json
{
    "canopy_bulk_density": {"grid_id": "tree_xyz",    "band": "bulk_density.foliage.live"},
    "canopy_moisture":     {"grid_id": "tree_xyz",    "band": "fuel_moisture.live"},
    "surface_fuel_load":   {"grid_id": "lookup_abc",  "band": "fuel_load.1hr"},
    "surface_fuel_depth":  {"grid_id": "lookup_abc",  "band": "fuel_depth"},
    "surface_moisture":    {"grid_id": "uniform_def", "band": "fuel_moisture.1hr"},
    "topography":          {"grid_id": "topo_xyz",    "band": "elevation"},
    "rhof_merge":          "sum",
    "moist_merge":         "weighted_avg",
    "savr_merge":          "weighted_avg"
}
```

### Surface and canopy stitching

The `rhof_merge`, `moist_merge`, and `savr_merge` fields control how
the bottom slab (k=0) is computed when both canopy and surface roles
contribute. All three default to additive semantics:

- `rhof_merge: "sum"` — `merged[0] = canopy_rhof[0] + surface_load / dz`.
  Mass-additive (the canopy's bottom slab and the surface fuel layer
  occupy the same fire-grid voxel).
- `moist_merge: "weighted_avg"` — moisture is mass-weighted by
  `canopy_rhof[0]` and `surface_load / dz` (surface bulk density),
  then written as a fraction (input `%` divided by 100).
- `savr_merge: "weighted_avg"` — SAVR is mass-weighted the same way,
  then converted to particle size scale (`2/SAVR`, in meters) before
  being written to `treesss.dat`.

Surface bulk density is computed as `fuel_load / dz` (kg/m**3 averaged
over the fire-grid cell volume), per QUIC-Fire convention. The actual
surface fuel layer thickness is encoded separately in
`treesfueldepth.dat`.

Today the merge fields accept only the values shown above. The fields
exist so future strategies (e.g. `"overwrite"`, `"max"`) become
backwards-compatible additions to the `Literal` type.

Validation (router pre-write):
- Every grid exists, is owned by the user, lives in this domain, has `status="completed"`.
- Every named band exists on its grid and carries the role-required unit
  (`canopy_bulk_density` → `kg/m**3`, moisture → `%`, fuel_load → `kg/m**2`,
  depth/elevation → `m`, SAVR → `1/m`).
- Canopy roles are 3D, surface and topography roles are 2D.
- Every grid's cell size matches the canopy grid's `dx`. On mismatch the
  router returns 422 with a pointer to `POST .../grids/{id}/resample`; the
  exporter never resamples silently.

Output zip contains `treesrhof.dat`, `treesmoist.dat`, `treesfueldepth.dat`,
`metadata.json`, `domain.geojson`; plus `topo.dat` when `topography` is set,
plus `treesss.dat` when both SAVR roles are set.

## Export Schema

```python
class Export(BaseModel):
    id: str
    domain_id: str              # provenance, not lifecycle dependency
    name: str
    description: str
    tags: list[str]
    status: JobStatus           # pending -> running -> completed | failed
    progress: Optional[JobProgress]
    error: Optional[JobError]
    source: dict                # format-specific (same pattern as Grid.source)
    signed_url: Optional[str]   # signed GCS URL, populated on completion
    curl: Optional[str]         # curl command for download, populated on completion
    expires_on: Optional[datetime]
    created_on: datetime
    modified_on: datetime
    owner_id: str
```

## Source Schema

Each export format has its own source schema with `name` identifying the format:

### GeoTIFF

```json
{
    "source": {
        "name": "geotiff",
        "grid_ids": ["abc123"],
        "bands": ["fuel_load.1hr", "fuel_load.10hr"]
    }
}
```

- `grid_ids` is always a list, even for single-grid exports via the per-grid endpoint
- `bands` is optional — `null` means all bands from the grid(s)

### QUIC-Fire

```json
{
    "source": {
        "name": "quicfire",
        "domain_id": "abc123",
        "canopy_bulk_density": {"grid_id": "tree_xyz",    "band": "bulk_density.foliage.live"},
        "canopy_moisture":     {"grid_id": "tree_xyz",    "band": "fuel_moisture.live"},
        "canopy_savr":         null,
        "surface_fuel_load":   {"grid_id": "lookup_abc",  "band": "fuel_load.1hr"},
        "surface_fuel_depth":  {"grid_id": "lookup_abc",  "band": "fuel_depth"},
        "surface_moisture":    {"grid_id": "uniform_def", "band": "fuel_moisture.1hr"},
        "surface_savr":        null,
        "topography":          {"grid_id": "topo_xyz",    "band": "elevation"},
        "georeference": {
            "crs": "EPSG:32611",
            "transform": [2.0, 0.0, 720226.0, 0.0, -2.0, 5190646.0],
            "shape": [37, 442, 654],
            "z_resolution": 1.0,
            "z_origin": 0.0
        }
    }
}
```

`georeference` is the fire grid, resolved from `alignment` and the canopy grid
at request time, in the same `Georeference3D` shape grids use. It snapshots the
output lattice so the exporter consumes pre-validated data and the export
remains reproducible if a source grid is later modified or deleted. `shape` is
`(nz, ny, nx)`; `dx` / `dy` are `transform[0]` / `-transform[4]` and `dz` is
`z_resolution`.

The exporter writes an expanded `fire_grid` block (explicit `nx`/`ny`/`nz` and
`dx`/`dy`/`dz`) into the output zip's `metadata.json`. That sidecar is a file
format for whoever unzips the export, not the API contract, and keeps its shape
independently of this schema.

Forward extensibility for `nfuel>1` (when QUIC-Fire's multi-fuel-type
capability becomes relevant): each per-fuel-type role accepts
`FieldSource | dict[FuelType, FieldSource]` keyed by the canonical names
(`dead_thin`, `live_thin`, `dead_thick`, `unburnable`). Today's scalar
requests keep working unchanged.

### Feature

```json
{
    "source": {
        "name": "geodatabase",
        "feature_id": "abc123"
    }
}
```

Feature and inventory exports share the `parquet` and `geopackage` names; the exporter routes on
whether the source has `feature_id` or `inventory_id`. The exporter reads the stored blob at
`gs://{FEATURES_BUCKET}/{domain_id}/{feature_id}.parquet`:

- `parquet` rewrites the blob row group by row group into a zip (`ZIP_STORED`; zstd inside). The
  geometry keeps its GeoParquet `geo` metadata and also gets Parquet's native GEOMETRY type with
  the CRS. GDAL 3.12 (QGIS 4.2) ignores the GeoParquet CRS of a geopandas-written file, so without
  the native type QGIS loads the layer with no CRS. pyarrow 20 and geopandas read both forms.
  1,000,000 synthetic crowns: 0.9 s locally.
- `geopackage`, `geodatabase` and `shapefile` read it with geopandas and write with GDAL
  (`to_file`) to tmpfs, then upload; the last two are zipped. The geodatabase keeps int64
  (`TARGET_ARCGIS_VERSION=ARCGIS_PRO_3_2_OR_LATER`) and promotes Polygon to MultiPolygon. Shapefile
  column names are cut to 10 characters. An empty feature is written as a MultiPolygon layer.
- Measured on Cloud Run (1 vCPU, 4 GiB, 2026-12-02) with 1,000,000 synthetic crown polygons
  (175 MiB GeoParquet, heavier than real crowns): GeoPackage 45 s, peak about 2 GiB; file
  geodatabase 24 s; Shapefile 38 s.

## Lifecycle

1. User creates export via either creation endpoint
2. API validates each grid (exists, owned by user, in this domain, status `completed`)
3. API validates requested bands exist in the grid(s)
4. API creates Export doc in Firestore (status: `pending`)
5. API enqueues Cloud Task to `exporter-v2-queue`
6. exporter-v2 loads grid Zarr, converts to GeoTIFF, uploads to GCS
7. exporter-v2 generates a signed download URL and curl command
8. exporter-v2 updates Export doc (status: `completed`, `signed_url` and `curl` populated)
9. User polls `GET /exports/{id}` until `completed`, then downloads via `signed_url`

## No Cascade Delete

Exports are standalone artifacts. Deleting a domain does NOT delete its exports. The `domain_id` in the export is
provenance metadata, not a lifecycle dependency. This allows users to:

- Delete a domain while keeping generated exports
- Clean up input data without losing output files

## Backend Service

Exports are processed by **exporter-v2**, a separate Cloud Run service from griddle.
See [services/exporter-v2/README.md](../../../../../exporter-v2/README.md).

## Future Work

- **Multi-grid alignment**: Truth grid concept for CRS/resolution matching across grids
- **Signed URL regeneration**: Endpoint to regenerate expired signed URLs
- **FDS/FIRETEC formats**: Additional fire model input formats
- **QUIC-Fire `nfuel>1`**: Multi-fuel-type slabs in `treesrhof.dat` / `treesmoist.dat` / `treesfueldepth.dat` / `treesss.dat`, additive to today's per-role schema
