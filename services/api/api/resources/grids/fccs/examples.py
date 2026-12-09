"""
Example request bodies for FCCS endpoints.

These examples are used in:
1. OpenAPI/Swagger documentation - Users see these as example payloads
2. Integration tests - Each example is tested to ensure documentation stays accurate

domain_id comes from the URL path parameter, not the request body.
"""

from api.resources.grids.providers.landfire import LANDFIRE_DISTURBANCE_RELEASES
from lib.landfire import LANDFIRE_VERSIONS

EXAMPLE_FCCS_MINIMAL = {}

EXAMPLE_FCCS_WITH_METADATA = {
    "name": "FCCS fuelbed IDs",
    "description": "Baseline fuelbed IDs for scenario comparison",
    "tags": ["baseline", "surface-fuel"],
    "version": "2023",
}

EXAMPLE_FCCS_REMOVE_BARE_GROUND = {
    "name": "FCCS with bare ground removal",
    "remove_bare_ground": True,
}

EXAMPLE_FCCS_WITH_BUFFER = {
    "name": "FCCS with buffer",
    "extent_buffer_cells": 8,
}

EXAMPLE_FCCS_DOMAIN_2M = {
    "name": "FCCS at 2m on domain origin",
    "alignment": {"target": "domain", "resolution": 2.0, "method": "mode"},
}

EXAMPLE_FCCS_NATIVE = {
    "name": "FCCS at native source pixel anchor",
    "alignment": {"target": "native"},
}

EXAMPLE_FCCS_LATEST_RELEASE = {
    "name": "FCCS latest release",
    "version": LANDFIRE_VERSIONS["fccs"]["lfps_available"][0],
}

EXAMPLE_FCCS_DISTURBANCE = {
    "name": "FCCS with recent disturbance",
    "disturbance": {"source": "landfire"},
}

EXAMPLE_FCCS_DISTURBANCE_LDIST_GRID = {
    "name": "FCCS with an edited LDist grid",
    "version": LANDFIRE_DISTURBANCE_RELEASES["fccs"]["baseline"],
    "disturbance": {
        "source": "grid",
        "grid_id": "REPLACE_WITH_GRID_ID",
        "band": "annual_disturbance",
    },
}

EXAMPLE_FCCS_DISTURBANCE_FDIST_GRID = {
    "name": "FCCS with an FDist grid",
    "version": LANDFIRE_DISTURBANCE_RELEASES["fccs"]["baseline"],
    "disturbance": {
        "source": "grid",
        "grid_id": "REPLACE_WITH_GRID_ID",
        "band": "fdist",
        "include_landfire": False,
    },
}

EXAMPLE_FCCS_DISTURBANCE_FEATURE = {
    "name": "FCCS with disturbance polygons",
    "version": LANDFIRE_DISTURBANCE_RELEASES["fccs"]["newest"],
    "disturbance": {"source": "feature", "feature_id": "REPLACE_WITH_FEATURE_ID"},
}

CREATE_LANDFIRE_FCCS_OPENAPI_EXAMPLES = {
    "minimal": {
        "value": EXAMPLE_FCCS_MINIMAL,
        "summary": "Minimal request",
        "description": (
            "Creates a grid with default settings. Returns FCCS fuelbed IDs "
            "at 30m resolution. Use /grids/lookup/fccs to convert codes to "
            "fuel parameters."
        ),
    },
    "with_metadata": {
        "value": EXAMPLE_FCCS_WITH_METADATA,
        "summary": "With name and tags",
        "description": (
            "Creates a named grid with tags for organization. Useful when "
            "maintaining multiple grids for scenario comparison."
        ),
    },
    "remove_bare_ground": {
        "value": EXAMPLE_FCCS_REMOVE_BARE_GROUND,
        "summary": "Remove bare ground blocks",
        "description": (
            "Removes coarse 30m-resolution bare ground blocks by replacing "
            "them with the most frequent neighboring burnable fuel model. "
            "This clears the way for masking in high-resolution 1-2m road, "
            "water, and building features from sources such as OpenStreetMap."
        ),
    },
    "with_buffer": {
        "value": EXAMPLE_FCCS_WITH_BUFFER,
        "summary": "With output buffer",
        "description": (
            "Includes 8 result-grid cells of buffer beyond the domain extent. "
            "Useful when the grid will later be resampled, reprojected, or "
            "processed by focal filters / derivative calculations that are "
            "sensitive to edges."
        ),
    },
    "domain_aligned_2m": {
        "value": EXAMPLE_FCCS_DOMAIN_2M,
        "summary": "2m output anchored to the domain origin",
        "description": (
            "Reprojects the 30m source FCCS to a 2m grid anchored at the "
            "domain origin using mode aggregation. Composes with other 2m "
            "domain-anchored grids."
        ),
    },
    "native_anchor": {
        "value": EXAMPLE_FCCS_NATIVE,
        "summary": "Preserve source pixel anchor",
        "description": (
            "Disables the default domain anchor. Output preserves the "
            "source raster's pixel grid; will not compose with "
            "domain-anchored grids without further alignment."
        ),
    },
    "latest_release": {
        "value": EXAMPLE_FCCS_LATEST_RELEASE,
        "summary": "Latest release",
        "description": (
            "Fetches the latest FCCS release on demand from LANDFIRE "
            "Product Service as it becomes available region by region — "
            "more current landscape conditions than the staged national release. "
            "See https://landfire.gov/data for the delivery schedule."
        ),
    },
    "with_disturbance": {
        "value": EXAMPLE_FCCS_DISTURBANCE,
        "summary": "Updated for LANDFIRE disturbance",
        "description": (
            "For domains where the newest LANDFIRE release isn't fully available "
            "yet, update the previous release's fuelbed IDs for recent LANDFIRE "
            "disturbance. Check coverage first with "
            "/grids/fccs/landfire/coverage."
        ),
    },
    "with_disturbance_ldist_grid": {
        "value": EXAMPLE_FCCS_DISTURBANCE_LDIST_GRID,
        "summary": "Updated with an edited LDist grid",
        "description": (
            "Like the LANDFIRE disturbance example, but uses an edited LDist "
            "grid in place of LANDFIRE's. Create an LDist grid to edit with "
            "/grids/disturbance/annual/landfire."
        ),
    },
    "with_disturbance_fdist_grid": {
        "value": EXAMPLE_FCCS_DISTURBANCE_FDIST_GRID,
        "summary": "Updated with an FDist grid only",
        "description": (
            "Updates the fuelbed IDs with a user's FDist grid. With "
            "`include_landfire` false, only that grid is applied. With it "
            "true, LANDFIRE's disturbance is applied too, and the user's FDist "
            "grid replaces it wherever it marks a disturbance."
        ),
    },
    "with_disturbance_feature": {
        "value": EXAMPLE_FCCS_DISTURBANCE_FEATURE,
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

STAGED_FCCS_EXAMPLE_VALUES = [
    ("minimal", EXAMPLE_FCCS_MINIMAL),
    ("with_metadata", EXAMPLE_FCCS_WITH_METADATA),
    ("remove_bare_ground", EXAMPLE_FCCS_REMOVE_BARE_GROUND),
    ("with_buffer", EXAMPLE_FCCS_WITH_BUFFER),
    ("domain_aligned_2m", EXAMPLE_FCCS_DOMAIN_2M),
    ("native_anchor", EXAMPLE_FCCS_NATIVE),
]

LFPS_FCCS_EXAMPLE_VALUES = [
    ("latest_release", EXAMPLE_FCCS_LATEST_RELEASE),
]
