"""
Generate grid handler.

Creates grids where each band is filled from a statistical distribution, with
optional patches and correlations between bands. The values come from
fastfuels-core; "constant" bands are filled here.
"""

import warnings
from collections.abc import Callable

import geopandas as gpd
import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from fastfuels_core.surface_fuel.distribution_grids import build_distribution_grids

from lib.alignment import lattice_from_bounds
from lib.errors import ProcessingError


def generate_from_specs(
    domain_gdf: gpd.GeoDataFrame,
    bands: list[dict],
    resolution: float,
    progress: Callable[[str, int | None], None],
    correlations: list[dict] | None = None,
    seed: int | None = None,
) -> tuple[xr.Dataset, list[str]]:
    """Generate a grid for the given domain.

    Args:
        domain_gdf: GeoDataFrame defining the region of interest. Must be
            in a projected CRS (domains are always projected at creation).
        bands: List of band dicts from the source, each with "key",
            "distribution" and optionally "patch_size" and "speckle". The
            band's key is used as the Dataset variable name.
        resolution: Grid cell size in the domain's CRS units.
        progress: Progress callback (message, percent).
        correlations: Pairs of {"bands": [a, b], "coefficient": x}.
        seed: Makes the result repeatable.

    Returns:
        The Dataset, with one variable per band in the order listed, and the
        warnings raised while building it.

    Raises:
        ProcessingError: If a band or correlation setting is invalid.
    """
    progress("Preparing generated grid...", 10)

    minx, miny, _, _ = domain_gdf.total_bounds
    transform, (height, width) = lattice_from_bounds(
        tuple(domain_gdf.total_bounds), resolution
    )

    progress("Generating grid...", 40)

    # A null setting is left out, so core applies its default.
    sampled_bands = {
        band["key"]: {k: v for k, v in band.items() if k != "key" and v is not None}
        for band in bands
        if band["distribution"]["type"] != "constant"
    }

    arrays = {}
    core_warnings = []
    if sampled_bands:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                arrays = build_distribution_grids(
                    (height, width),
                    resolution,
                    sampled_bands,
                    correlations=correlations,
                    seed=seed,
                )
        except ValueError as e:
            raise ProcessingError(
                code="INVALID_GENERATE_GRID",
                message=str(e),
                suggestion="Check the band distributions and correlations.",
            )
        core_warnings = [
            str(w.message) for w in caught if issubclass(w.category, UserWarning)
        ]

    # Add the constant bands
    for band in bands:
        spec = band["distribution"]
        if spec["type"] == "constant":
            dtype = np.int32 if isinstance(spec["value"], int) else np.float32
            arrays[band["key"]] = np.full((height, width), spec["value"], dtype=dtype)

    progress("Building dataset...", 80)

    y_coords = (
        np.arange(height) * (-resolution)
        + (miny + height * resolution)
        - resolution / 2
    )
    x_coords = np.arange(width) * resolution + minx + resolution / 2

    variables = {}
    for band in bands:
        key = band["key"]
        data = arrays[key]
        nodata_value = np.iinfo(np.int32).max if data.dtype == np.int32 else np.nan

        da = xr.DataArray(
            data,
            dims=["y", "x"],
            coords={"y": y_coords, "x": x_coords},
        )
        variables[key] = da.rio.write_nodata(nodata_value)

    ds = xr.Dataset(variables)
    ds = ds.rio.write_crs(domain_gdf.crs)
    ds = ds.rio.write_transform(transform)

    return ds, core_warnings
