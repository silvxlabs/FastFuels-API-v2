"""
Example request bodies for FBFM40 endpoints.

These examples are used in:
1. OpenAPI/Swagger documentation - Users see these as example payloads
2. Integration tests - Each example is tested to ensure documentation stays accurate

domain_id comes from the URL path parameter, not the request body.
"""

from api.resources.grids.providers.landfire import LANDFIRE_DISTURBANCE_RELEASES
from lib.landfire import LANDFIRE_VERSIONS

EXAMPLE_FBFM40_MINIMAL = {}

EXAMPLE_FBFM40_WITH_METADATA = {
    "name": "FBFM40 fuel model codes",
    "description": "Baseline fuel model codes for scenario comparison",
    "tags": ["baseline", "surface-fuel"],
    "version": "2022",
}

EXAMPLE_FBFM40_REMOVE_NON_BURNABLE = {
    "name": "FBFM40 with non-burnable removal",
    "remove_non_burnable": ["NB1", "NB2", "NB8", "NB9"],
}

EXAMPLE_FBFM40_WITH_BUFFER = {
    "name": "FBFM40 with buffer",
    "extent_buffer_cells": 8,
}

EXAMPLE_FBFM40_DOMAIN_2M = {
    "name": "FBFM40 at 2m on domain origin",
    "alignment": {"target": "domain", "resolution": 2.0, "method": "mode"},
}

EXAMPLE_FBFM40_BOUNDARY_SCATTER = {
    "name": "FBFM40 at 2m with boundary scatter",
    "alignment": {"target": "domain", "resolution": 2.0},
    "boundary_scatter": {},
}

EXAMPLE_FBFM40_NATIVE = {
    "name": "FBFM40 at native source pixel anchor",
    "alignment": {"target": "native"},
}

EXAMPLE_FBFM40_SEASONAL = {
    "name": "FBFM40 early spring seasonal fuels",
    "version": LANDFIRE_VERSIONS["fbfm40"]["lfps_available"][0],
    "season": "ES",
}

EXAMPLE_FBFM40_LATEST_RELEASE = {
    "name": "FBFM40 latest release",
    "version": LANDFIRE_VERSIONS["fbfm40"]["lfps_available"][0],
}

EXAMPLE_FBFM40_DISTURBANCE = {
    "name": "FBFM40 with recent disturbance",
    "disturbance": {"source": "landfire"},
}

EXAMPLE_FBFM40_DISTURBANCE_LDIST_GRID = {
    "name": "FBFM40 with an edited LDist grid",
    "version": LANDFIRE_DISTURBANCE_RELEASES["fbfm40"]["baseline"],
    "disturbance": {
        "source": "grid",
        "grid_id": "REPLACE_WITH_GRID_ID",
        "band": "annual_disturbance",
    },
}

EXAMPLE_FBFM40_DISTURBANCE_FDIST_GRID = {
    "name": "FBFM40 with an FDist grid",
    "version": LANDFIRE_DISTURBANCE_RELEASES["fbfm40"]["baseline"],
    "disturbance": {
        "source": "grid",
        "grid_id": "REPLACE_WITH_GRID_ID",
        "band": "fdist",
        "include_landfire": False,
    },
}

EXAMPLE_FBFM40_DISTURBANCE_FEATURE = {
    "name": "FBFM40 with disturbance polygons",
    "version": LANDFIRE_DISTURBANCE_RELEASES["fbfm40"]["newest"],
    "disturbance": {"source": "feature", "feature_id": "REPLACE_WITH_FEATURE_ID"},
}

CREATE_LANDFIRE_FBFM40_OPENAPI_EXAMPLES = {
    "minimal": {
        "value": EXAMPLE_FBFM40_MINIMAL,
        "summary": "Minimal request",
        "description": (
            "Creates a grid with default settings. Returns FBFM40 fuel model codes "
            "at 30m resolution. Use /grids/lookup/fbfm40 to convert codes to "
            "fuel parameters."
        ),
    },
    "with_metadata": {
        "value": EXAMPLE_FBFM40_WITH_METADATA,
        "summary": "With name and tags",
        "description": (
            "Creates a named grid with tags for organization. Useful when "
            "maintaining multiple grids for scenario comparison."
        ),
    },
    "remove_non_burnable": {
        "value": EXAMPLE_FBFM40_REMOVE_NON_BURNABLE,
        "summary": "Remove non-burnable blocks",
        "description": (
            "Removes coarse 30m-resolution non-burnable blocks (urban, snow/ice, "
            "water, bare ground) by replacing them with the most frequent "
            "neighboring burnable fuel model. This clears the way for masking "
            "in high-resolution 1-2m road, water, and building features from "
            "sources such as OpenStreetMap."
        ),
    },
    "with_buffer": {
        "value": EXAMPLE_FBFM40_WITH_BUFFER,
        "summary": "With output buffer",
        "description": (
            "Includes 8 result-grid cells of buffer beyond the domain extent. "
            "Useful when the grid will later be resampled, reprojected, or "
            "processed by focal filters / derivative calculations that are "
            "sensitive to edges."
        ),
    },
    "domain_aligned_2m": {
        "value": EXAMPLE_FBFM40_DOMAIN_2M,
        "summary": "2m output anchored to the domain origin",
        "description": (
            "Reprojects the 30m source FBFM40 to a 2m grid anchored at the "
            "domain origin using mode aggregation. Composes with other 2m "
            "domain-anchored grids."
        ),
    },
    "boundary_scatter": {
        "value": EXAMPLE_FBFM40_BOUNDARY_SCATTER,
        "summary": "2m output with boundary scatter",
        "description": (
            "Reprojects to 2m and applies stochastic boundary scattering. "
            "Creates ragged, natural-looking transitions between fuel model "
            "types instead of staircase edges. Non-burnable codes are "
            "protected. Pass depth and seed inside boundary_scatter for "
            "fine-grained control."
        ),
    },
    "native_anchor": {
        "value": EXAMPLE_FBFM40_NATIVE,
        "summary": "Preserve source pixel anchor",
        "description": (
            "Disables the default domain anchor. Output preserves the "
            "source raster's pixel grid; will not compose with "
            "domain-anchored grids without further alignment."
        ),
    },
    "seasonal": {
        "value": EXAMPLE_FBFM40_SEASONAL,
        "summary": "Seasonal Fuels release",
        "description": (
            "Fetches an on-demand Seasonal Fuels FBFM40 layer from LANDFIRE "
            "Product Service for the given season, instead of the staged "
            "annual release. `version` must be one of the versions LFPS "
            "currently serves on-demand."
        ),
    },
    "latest_release": {
        "value": EXAMPLE_FBFM40_LATEST_RELEASE,
        "summary": "Latest release",
        "description": (
            "Fetches the latest FBFM40 release on demand from LANDFIRE "
            "Product Service as it becomes available region by region — "
            "more current landscape conditions than the staged national release. "
            "See https://landfire.gov/data for the delivery schedule."
        ),
    },
    "with_disturbance": {
        "value": EXAMPLE_FBFM40_DISTURBANCE,
        "summary": "Updated for LANDFIRE disturbance",
        "description": (
            "For domains where the newest LANDFIRE release isn't fully available "
            "yet, update the previous release's fuel model for recent LANDFIRE "
            "disturbance. Check coverage first with "
            "/grids/fbfm40/landfire/coverage."
        ),
    },
    "with_disturbance_ldist_grid": {
        "value": EXAMPLE_FBFM40_DISTURBANCE_LDIST_GRID,
        "summary": "Updated with an edited LDist grid",
        "description": (
            "Like the LANDFIRE disturbance example, but uses an edited LDist "
            "grid in place of LANDFIRE's. Create an LDist grid to edit with "
            "/grids/disturbance/annual/landfire."
        ),
    },
    "with_disturbance_fdist_grid": {
        "value": EXAMPLE_FBFM40_DISTURBANCE_FDIST_GRID,
        "summary": "Updated with an FDist grid only",
        "description": (
            "Updates the fuel model with a user's FDist grid. With "
            "`include_landfire` false, only that grid is applied. With it "
            "true, LANDFIRE's disturbance is applied too, and the user's FDist "
            "grid replaces it wherever it marks a disturbance."
        ),
    },
    "with_disturbance_feature": {
        "value": EXAMPLE_FBFM40_DISTURBANCE_FEATURE,
        "summary": "Updated with disturbance polygons",
        "description": (
            "Updates LANDFIRE fuels with uploaded disturbance polygons. Where "
            "the newest LANDFIRE release is available, only the polygons are "
            "applied to it. Where it isn't fully available yet, set `version` "
            "to the previous release; LANDFIRE's disturbance is then applied "
            "too, and the polygons replace it where they overlap. Upload "
            "polygons with /features/disturbance/geojson."
        ),
    },
}

STAGED_FBFM40_EXAMPLE_VALUES = [
    ("minimal", EXAMPLE_FBFM40_MINIMAL),
    ("with_metadata", EXAMPLE_FBFM40_WITH_METADATA),
    ("remove_non_burnable", EXAMPLE_FBFM40_REMOVE_NON_BURNABLE),
    ("with_buffer", EXAMPLE_FBFM40_WITH_BUFFER),
    ("domain_aligned_2m", EXAMPLE_FBFM40_DOMAIN_2M),
    ("boundary_scatter", EXAMPLE_FBFM40_BOUNDARY_SCATTER),
    ("native_anchor", EXAMPLE_FBFM40_NATIVE),
]

LFPS_FBFM40_EXAMPLE_VALUES = [
    ("seasonal", EXAMPLE_FBFM40_SEASONAL),
    ("latest_release", EXAMPLE_FBFM40_LATEST_RELEASE),
]
