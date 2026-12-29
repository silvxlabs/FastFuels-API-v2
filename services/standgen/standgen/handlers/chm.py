"""
CHM (Canopy Height Model) extraction handler.

Generates tree inventories by applying stem isolation algorithms (LMF or VWF)
to Canopy Height Model grids, optionally followed by crown segmentation to
measure each tree's crown radius.
"""

import logging
import math

import dask
import dask.array as da
import dask.dataframe as dd
import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

# --- FASTFUELS CORE IMPORTS ---
from fastfuels_core.itd.crown_segmentation import dalponte2016
from fastfuels_core.itd.local_maxima_filter import (
    fixed_window_filter,
    variable_window_filter,
)

from lib.config import GRIDS_COLLECTION
from lib.errors import ProcessingError
from lib.firestore import DocumentNotFoundError, get_document
from standgen.columns import generate_tree_ids
from standgen.modifications import (
    _has_spatial_condition,
    add_live_fuel_moisture,
    apply_modifications,
    resolve_spatial_conditions,
)
from standgen.storage import count_inventory_rows, load_grid, save_parquet_with_summary
from standgen.treatments import apply_treatments

logger = logging.getLogger(__name__)


def handle_chm(
    inventory: dict, source: dict, domain_gdf: gpd.GeoDataFrame, progress
) -> dict:
    """Process a CHM extraction inventory request.

    Args:
        inventory: Full inventory document from Firestore
        source: Source dict with chm-specific fields
        domain_gdf: Domain geometry as GeoDataFrame
        progress: Callback for progress reporting

    Returns:
        Dict with 'georeference', 'columns' with per-column summary statistics,
        and 'forestry_metrics' with stand-level forestry scalars or None.
    """
    inventory_id = inventory["id"]

    source_chm_grid_id = source["source_chm_grid_id"]
    algorithm_config = source.get("algorithm", {})

    # --- 1. DATA LOADING ---
    try:
        _, grid_snapshot = get_document(GRIDS_COLLECTION, source_chm_grid_id)
    except DocumentNotFoundError:
        raise ProcessingError(
            code="SOURCE_GRID_NOT_FOUND",
            message=f"Source CHM grid '{source_chm_grid_id}' not found.",
            suggestion="Ensure the source CHM grid exists and has been processed.",
        )

    progress("Loading CHM grid data...", 10)
    grid_ds = load_grid(source_chm_grid_id)

    if "chm" not in grid_ds.data_vars:
        raise ProcessingError(
            code="MISSING_BAND",
            message="Source grid is missing the required 'chm' band.",
        )

    chm_da = grid_ds["chm"]
    # Crown segmentation reads the unfilled band: its own height range excludes
    # NaN nodata and over-max returns.
    raw_chm_da = chm_da

    # Neutralize invalid CHM pixels (nodata = NaN, the continuous-grid convention)
    # to a deterministic sub-min_height value before detection. scipy's maximum_filter
    # is nondeterministic on NaN: a real treetop whose search window overlaps nodata
    # gets a NaN filtered-max, fails the core's `chm == chm_max_filtered` test, and is
    # silently dropped — under-detecting trees along every nodata boundary (#430). 0 is
    # below min_height (never a treetop), sits below the canopy (never wins a window
    # max, so never suppresses a real neighbor), and casts cleanly to int for VWF's
    # window-size math. The stored grid keeps NaN nodata; this only touches the
    # transient detection copy.
    chm_da = chm_da.fillna(0.0)

    # Dynamically extract spatial resolution if not explicitly provided
    spatial_res = algorithm_config.get("spatial_resolution")
    if spatial_res is None:
        spatial_res = abs(chm_da.rio.resolution()[0])

    # Drop implausibly tall CHM returns (e.g. LiDAR noise spikes) before detection
    # so they can't seed a treetop or, via VWF's height-scaled search window,
    # suppress real nearby maxima. Only over-max pixels are zeroed — below
    # min_height, so never a treetop — leaving every valid pixel and existing
    # nodata untouched; 0 (not NaN) keeps the window-size math finite.
    max_height = algorithm_config.get("max_height")
    if max_height is not None:
        chm_da = chm_da.where(~(chm_da > max_height), 0.0)

    # --- 2. ALGORITHM ROUTING ---
    alg_name = algorithm_config.get("name", "lmf")
    progress(f"Running {alg_name.upper()} stem isolation...", 30)

    if alg_name == "lmf":
        try:
            # Safely convert API schema pixel parameters to meter parameters for the core logic
            footprint_pixels = algorithm_config.get("footprint_size", 3)
            window_meters = footprint_pixels * spatial_res

            ddf = fixed_window_filter(
                chm_da=chm_da,
                min_height=algorithm_config.get("min_height", 2.0),
                spatial_resolution=spatial_res,
                window_size_meters=window_meters,
            )
        except ValueError as e:
            raise ProcessingError(code="INVALID_ALGORITHM_PARAMS", message=str(e))

    elif alg_name == "vwf":
        try:
            # VWF runs one bounded `da.unique(...).compute()` internally to discover
            # the window sizes present in the CHM. That is an intentional one-time
            # scan of a small derived array during graph construction — it is not the
            # treetop graph, so it doesn't break the single-compute guarantee below.
            # Don't precompute `unique_windows` to avoid it: that just moves the scan.
            ddf = variable_window_filter(
                chm_da=chm_da,
                min_height=algorithm_config.get("min_height", 2.0),
                spatial_resolution=spatial_res,
                crown_ratio=algorithm_config.get("crown_ratio", 0.05),
                crown_offset=algorithm_config.get("crown_offset", 3.0),
            )
        except ValueError as e:
            raise ProcessingError(code="INVALID_ALGORITHM_PARAMS", message=str(e))

    else:
        raise ProcessingError(
            code="UNSUPPORTED_ALGORITHM",
            message=f"Algorithm '{alg_name}' is not supported.",
        )

    crown_segmentation = source.get("crown_segmentation")
    if crown_segmentation:
        progress("Segmenting crowns...", 50)
        ddf = _measure_crown_radii(
            ddf, raw_chm_da, algorithm_config, crown_segmentation
        )

    # --- 3. DISTRIBUTED SPATIAL PROCESSING ---
    progress("Checking spatial reference systems...", 60)
    source_crs = chm_da.rio.crs
    target_crs = domain_gdf.crs

    # Only reproject if necessary, and do it safely across Dask workers
    if source_crs != target_crs:
        # Convert CRSs to strings so they safely serialize via pickle to worker nodes
        source_crs_str = source_crs.to_string()
        target_crs_str = str(target_crs)

        def reproject_partition(df: pd.DataFrame) -> pd.DataFrame:
            import pyproj

            # Instantiate the C-bindings inside the worker to prevent crashes
            transformer = pyproj.Transformer.from_crs(
                source_crs_str, target_crs_str, always_xy=True
            )
            df["x"], df["y"] = transformer.transform(df["x"].values, df["y"].values)
            return df

        meta = {"x": "f8", "y": "f8", "height": "f8"}
        if crown_segmentation:
            meta["crown_radius"] = "f8"
        ddf = ddf.map_partitions(reproject_partition, meta=meta)

    # --- 4. FORMATTING & STORAGE ---
    # Number the trees before modifications, so a tree removed at creation
    # leaves a gap in tree_id like one removed later.
    ddf = generate_tree_ids(ddf)

    # Apply modifications (lazily) before the single write. Resolve spatial-condition
    # geometries once here, off the per-partition path, when any are present.
    modifications = inventory.get("modifications", [])
    ddf, columns = add_live_fuel_moisture(ddf, inventory["columns"], modifications)
    if modifications:
        progress("Applying modifications...", 80)
        if _has_spatial_condition(modifications):
            modifications = resolve_spatial_conditions(
                modifications, inventory["domain_id"], domain_gdf.crs
            )
        ddf = ddf.map_partitions(apply_modifications, modifications)

    # CHM extraction has no dbh or species, so the only treatment that applies
    # is crown spacing ranked by height on the segmented crown_radius column;
    # apply_treatments rejects any other before computing. Crown segmentation
    # has already materialized the treetops, so the computes a crown-spacing
    # thin runs read the in-memory table, not the ITD graph.
    treatments = inventory.get("treatments", [])
    if treatments:
        progress("Applying treatments...", 85)
        if _has_spatial_condition(treatments):
            treatments = resolve_spatial_conditions(
                treatments, inventory["domain_id"], domain_gdf.crs
            )
        ddf = apply_treatments(ddf, treatments, domain_gdf)

    # save_parquet_with_summary is the single execution of the lazy ITD graph.
    # Both the parquet write and the summary reductions are fused into one
    # dask.compute call — don't trigger any separate compute (e.g. `len(ddf)`)
    # as that would run the entire local-maxima graph an extra time over the
    # full CHM.
    progress("Writing inventory data...", 90)
    _, stats, forestry_metrics = save_parquet_with_summary(
        inventory_id, ddf, columns, inventory["type"], domain_gdf
    )

    # Read the tree count from the written Parquet footer (footer-only, no recompute).
    # This reflects rows actually persisted (after modifications and treatments),
    # which is the meaningful figure to report.
    tree_count = count_inventory_rows(inventory_id)
    if tree_count is not None:
        logger.info(
            f"Extracted {tree_count} trees from CHM",
            extra={"inventory_id": inventory_id},
        )

    progress("Computing georeference...", 95)
    bounds = domain_gdf.total_bounds
    georeference = {
        "crs": str(domain_gdf.crs),
        "bounds": [float(b) for b in bounds],
    }

    progress("Complete", 100)
    return {
        "georeference": georeference,
        "columns": [{**col, "summary": stats.get(col["key"])} for col in columns],
        "forestry_metrics": forestry_metrics,
    }


def _measure_crown_radii(
    ddf: dd.DataFrame,
    chm_da: xr.DataArray,
    algorithm_config: dict,
    crown_segmentation: dict,
) -> dd.DataFrame:
    """Segment crowns around the detected treetops and add ``crown_radius``.

    Materializes the treetop table (the detection graph's only compute), grows
    ``dalponte2016`` crowns on the CHM, and sets each tree's radius to
    sqrt(area / pi) of its crown. Treetops stay in the CHM's CRS.

    Where several treetops share a CHM cell, the tallest seeds the crown (ties
    go to the first) and the others keep a one-cell crown.
    """
    npartitions = ddf.npartitions
    treetops = ddf.compute().reset_index(drop=True)
    transform = chm_da.rio.transform()
    seeds = _seed_mask(treetops, transform)

    try:
        labels = dalponte2016(
            chm_da,
            treetops[seeds],
            min_height=algorithm_config.get("min_height", 2.0),
            max_height=algorithm_config.get("max_height"),
            min_relative_height=crown_segmentation["min_relative_height"],
            min_relative_crown_height=crown_segmentation["min_relative_crown_height"],
            max_crown_radius=crown_segmentation["max_crown_radius"],
        )
    except ValueError as e:
        raise ProcessingError(code="INVALID_SEGMENTATION_PARAMS", message=str(e))

    cell_counts = np.ones(len(treetops))
    cell_counts[seeds] = _count_labels(labels.data, int(seeds.sum()))[1:]
    a, b, _, d, e, _ = transform[:6]
    cell_area = abs(a * e - b * d)
    # A crown's whole cells can cover slightly more than pi * max_crown_radius**2.
    treetops["crown_radius"] = np.minimum(
        np.sqrt(cell_counts * cell_area / math.pi),
        crown_segmentation["max_crown_radius"],
    )
    return dd.from_pandas(treetops, npartitions=max(1, npartitions))


def _seed_mask(treetops: pd.DataFrame, transform) -> np.ndarray:
    """True for the tallest treetop in each CHM cell, ties to the first."""
    inv = ~transform
    x = treetops["x"].to_numpy(dtype=np.float64)
    y = treetops["y"].to_numpy(dtype=np.float64)
    cells = pd.DataFrame(
        {
            "row": np.floor(inv.d * x + inv.e * y + inv.f),
            "col": np.floor(inv.a * x + inv.b * y + inv.c),
            "height": treetops["height"].to_numpy(),
        }
    )
    kept = cells.sort_values("height", ascending=False, kind="stable")
    kept = kept.drop_duplicates(["row", "col"])
    mask = np.zeros(len(treetops), dtype=bool)
    mask[kept.index] = True
    return mask


def _count_labels(labels, n: int) -> np.ndarray:
    """Cells per label 0 … n, counted block by block for dask arrays.

    Each block reports only the labels it contains, so memory scales with the
    labels per block rather than blocks × trees.
    """
    if not isinstance(labels, da.Array):
        return np.bincount(np.asarray(labels).ravel(), minlength=n + 1)
    parts = [
        dask.delayed(np.unique)(block, return_counts=True)
        for block in labels.to_delayed().ravel()
    ]
    counts = np.zeros(n + 1, dtype=np.int64)
    for values, block_counts in dask.compute(*parts):
        counts[values] += block_counts
    return counts
