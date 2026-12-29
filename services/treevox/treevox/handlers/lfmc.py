"""Live fuel moisture handler: write a canopy grid's live fuel moisture.

Routed to by `treevox.dispatch.dispatch_handler` on the
(operation='lfmc', input='grid', entity='canopy') source triple.

Reads a finished 3D canopy grid and writes a new grid with one band,
`fuel_moisture.live`, on the same voxels. The canopy grid is only read. The
work is one lazy dask graph on the canopy grid's chunks, so memory does not
grow with the domain.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from lib.firestore import DocumentNotFoundError
from lib.inventory_io import read_inventory
from lib.zarr_utils import load_zarr, save_zarr
from treevox import storage
from treevox.errors import ProcessingError
from treevox.firestore_io import load_grid

FOLIAGE_BAND = "bulk_density.foliage.live"
SPCD_BAND = "spcd"
TREE_ID_BAND = "tree_id"
MOISTURE_BAND = "fuel_moisture.live"

# Percent, for foliage whose species or tree has no value.
DEFAULT_LFMC = 100.0

_LATTICE_FIELDS = ("crs", "transform", "shape", "z_resolution", "z_origin")


@dataclass
class LfmcResult:
    """Returned by the LFMC job for persistence in Firestore."""

    gcs_path: str
    georeference: dict
    chunk_shape: list[int]


def _load_canopy_document(grid_id: str) -> dict:
    """Load the canopy grid's document and check that it has a 3D lattice.

    The lattice comes from the document, not from the zarr attributes, because
    uploaded grids have no such attributes (#580).
    """
    try:
        canopy = load_grid(grid_id)
    except DocumentNotFoundError:
        raise ProcessingError(
            code="SOURCE_NOT_FOUND",
            message=f"Source canopy grid {grid_id} no longer exists.",
            suggestion="Create the grid again with an existing canopy grid.",
        )
    georeference = canopy.get("georeference") or {}
    missing = [k for k in _LATTICE_FIELDS if k not in georeference]
    if missing:
        raise ProcessingError(
            code="MISSING_GEOREFERENCE",
            message=(
                f"Source canopy grid {grid_id} is missing georeference lattice "
                f"fields: {', '.join(missing)}."
            ),
            suggestion="The source must be a completed 3D canopy grid.",
        )
    return canopy


def _band(ds: xr.Dataset, key: str, grid_id: str) -> xr.DataArray:
    if key not in ds.data_vars:
        raise ProcessingError(
            code="SOURCE_GRID_MISSING_BANDS",
            message=f"Source canopy grid {grid_id} is missing the band {key!r}.",
            suggestion=f"Voxelize the tree inventory again and request {key!r}.",
        )
    return ds[key]


def _look_up(
    labels: np.ndarray, foliage: np.ndarray, values: pd.Series, default: float
) -> np.ndarray:
    """The value of each foliage voxel's label, and 0 outside the foliage.

    `values` is indexed by label. A label with no value gets `default`.
    """
    out = np.zeros(labels.shape, dtype=np.float32)
    out[foliage] = values.reindex(labels[foliage]).fillna(default)
    return out


def _moisture(ds: xr.Dataset, source: dict, domain_id: str) -> xr.DataArray:
    """Lazy live fuel moisture (%) of the canopy grid `ds`.

    Only the foliage decides which voxels get a value: a foliage voxel whose
    label is 0 gets the default, like any other label without a value.
    """
    grid_id = source["source_canopy_grid_id"]
    lfmc = source["lfmc"]

    foliage = _band(ds, FOLIAGE_BAND, grid_id)
    # `load_zarr` keeps nodata as stored, and an uploaded grid's is often a
    # large positive number.
    has_foliage = (foliage > 0) & (foliage != foliage.rio.nodata)

    default = DEFAULT_LFMC
    match lfmc["method"]:
        case "uniform":
            return has_foliage * np.float32(lfmc["value"])
        case "species":
            labels = _band(ds, SPCD_BAND, grid_id)
            values = pd.Series(
                {v["fia_species_code"]: v["value"] for v in lfmc["values"]},
                dtype="float64",
            )
            default = lfmc.get("default", DEFAULT_LFMC)
        case "inventory_column":
            labels = _band(ds, TREE_ID_BAND, grid_id)
            column = lfmc["column"]
            values = read_inventory(
                source["source_inventory_id"],
                required_columns=[column],
                include_tree_id=True,
                domain_id=domain_id,
            ).set_index("tree_id")[column]
        case method:
            raise ProcessingError(
                code="UNKNOWN_LFMC_METHOD",
                message=f"Unknown live fuel moisture method: {method!r}.",
                suggestion="Use 'uniform', 'species' or 'inventory_column'.",
            )
    return xr.apply_ufunc(
        _look_up,
        labels,
        has_foliage,
        kwargs={"values": values, "default": default},
        dask="parallelized",
        output_dtypes=[np.float32],
    )


def compute_lfmc(
    grid: dict,
    domain_gdf,
    progress: Callable[[str, int | None], None],
) -> LfmcResult:
    """Write the live fuel moisture of a canopy grid as a new grid.

    `domain_gdf` is unused: the canopy grid carries the lattice. It stays in
    the signature to match the handler contract `dispatch_handler` calls.
    """
    source = grid["source"]
    path = storage.gcs_path(grid["id"])

    progress("Loading canopy grid...", 10)
    canopy = _load_canopy_document(source["source_canopy_grid_id"])
    georeference = canopy["georeference"]
    chunk_shape = list(canopy["chunks"]["shape"])
    ds = load_zarr(storage.gcs_path(source["source_canopy_grid_id"]))
    moisture = _moisture(ds, source, grid["domain_id"])

    progress("Writing live fuel moisture...", 30)
    # A new Dataset, so no attribute or encoding of the canopy bands carries
    # over to the moisture band.
    out = xr.Dataset(
        {MOISTURE_BAND: (("z", "y", "x"), moisture.data)},
        coords={"z": ds.z, "y": ds.y, "x": ds.x},
    ).rio.write_crs(georeference["crs"])
    for key in ("transform", "z_origin", "z_resolution"):
        out.attrs[key] = georeference[key]
    out[MOISTURE_BAND].encoding["fill_value"] = 0.0
    save_zarr(path, out, chunk_shape=tuple(chunk_shape))

    return LfmcResult(path, georeference, chunk_shape)
