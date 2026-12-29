"""
Integration tests for LANDFIRE grid processing.

Tests the full griddle pipeline: Firestore setup -> process_grid_request ->
verify GCS output. Uses the Blue Mountain domain (~1 sq km in Montana).

These tests hit real LANDFIRE COGs and write to real GCS/Firestore,
so they require valid credentials and may take a few minutes.
"""

import json

import numpy as np
import shapely
from griddle.handlers.landfire import FBFM_NON_BURNABLE
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from lib.testing import load_json

from .conftest import DOMAINS_DIR


def test_fbfm13(griddle_runner):
    """LANDFIRE FBFM13 grid should produce a zarr with an fbfm13 variable."""
    result = griddle_runner("blue_mtn.json", "landfire_fbfm13.json")

    assert "fbfm13" in result.ds.data_vars
    assert result.ds["fbfm13"].dims == ("y", "x")
    assert "32611" in str(result.ds.rio.crs)
    assert result.ds.rio.height > 10
    assert result.ds.rio.width > 10
    assert result.ds["fbfm13"].rio.nodata is not None


def test_fbfm40(griddle_runner):
    """LANDFIRE FBFM40 grid should produce a zarr with an fbfm variable."""
    result = griddle_runner("blue_mtn.json", "landfire_fbfm40.json")

    assert "fbfm" in result.ds.data_vars
    assert result.ds["fbfm"].dims == ("y", "x")
    assert "32611" in str(result.ds.rio.crs)
    assert result.ds.rio.height > 10
    assert result.ds.rio.width > 10
    assert result.ds["fbfm"].rio.nodata is not None


def test_topography(griddle_runner):
    """LANDFIRE topography grid should produce elevation, slope, aspect variables."""
    result = griddle_runner("blue_mtn.json", "landfire_topography.json")
    ds = result.ds

    for var_name in ["elevation", "slope", "aspect"]:
        assert var_name in ds.data_vars, f"Missing variable: {var_name}"
        assert ds[var_name].dims == ("y", "x")
        assert ds[var_name].rio.nodata is not None

    assert "32611" in str(ds.rio.crs)

    # All bands should have the same shape
    shapes = {(ds[v].sizes["y"], ds[v].sizes["x"]) for v in ds.data_vars}
    assert len(shapes) == 1, f"Inconsistent shapes: {shapes}"


def test_canopy_landfire_all_bands(griddle_runner):
    """LANDFIRE canopy with all four bands produces chm, cbd, cbh, cc as floats."""
    result = griddle_runner("blue_mtn.json", "canopy_landfire_all.json")
    ds = result.ds

    for var_name in ["chm", "cbd", "cbh", "cc"]:
        assert var_name in ds.data_vars, f"Missing variable: {var_name}"
        assert ds[var_name].dims == ("y", "x")
        assert ds[var_name].dtype.kind == "f"  # post-scaling float
        assert ds[var_name].rio.nodata is not None

    assert "32611" in str(ds.rio.crs)
    shapes = {(ds[v].sizes["y"], ds[v].sizes["x"]) for v in ds.data_vars}
    assert len(shapes) == 1, f"Inconsistent shapes: {shapes}"


def test_canopy_landfire_crown_inputs(griddle_runner):
    """LANDFIRE canopy crown subset returns just cbd and cbh."""
    result = griddle_runner("blue_mtn.json", "canopy_landfire_crown.json")
    ds = result.ds
    assert set(ds.data_vars) == {"cbd", "cbh"}


def test_canopy_landfire_chm_only(griddle_runner):
    """LANDFIRE canopy single-band path returns only chm."""
    result = griddle_runner("blue_mtn.json", "canopy_landfire_chm_only.json")
    ds = result.ds
    assert set(ds.data_vars) == {"chm"}


def _blue_mtn_core(fraction: float):
    """A rectangle over the central ``fraction`` of the Blue Mountain domain's
    bounding box, in the domain's CRS (EPSG:32611)."""
    domain = load_json(DOMAINS_DIR / "blue_mtn.json")
    footprint = unary_union([shape(f["geometry"]) for f in domain["features"]])
    minx, miny, maxx, maxy = footprint.bounds
    dx = (maxx - minx) * (1 - fraction) / 2
    dy = (maxy - miny) * (1 - fraction) / 2
    return box(minx + dx, miny + dy, maxx - dx, maxy - dy)


def test_boundary_scatter_feathers_modified_areas(griddle_runner):
    """With modifications and boundary_scatter, the modified area's edges are
    scattered too (#861).

    Two runs of the same grid: with a painted rectangle, and with the painted
    rectangle plus scatter. The paint is a burnable code the grid does not
    already contain, so every cell holding it afterward was either painted or
    scattered from the paint.
    """
    scatter = {"depth": 10, "seed": 42}
    code = 204
    rectangle = _blue_mtn_core(0.4)
    modifications = [
        {
            "conditions": [
                {
                    "source": "geometry",
                    "operator": "within",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": json.dumps(mapping(rectangle)["coordinates"]),
                    },
                    "crs": {"type": "name", "properties": {"name": "EPSG:32611"}},
                }
            ],
            "actions": [{"band": "fbfm", "modifier": "replace", "value": code}],
        }
    ]

    modified_ds = griddle_runner(
        "blue_mtn.json", "landfire_fbfm40.json", modifications=modifications
    ).ds
    scattered = (
        griddle_runner(
            "blue_mtn.json",
            "landfire_fbfm40.json",
            modifications=modifications,
            source_overrides={"boundary_scatter": scatter},
        )
        .ds["fbfm"]
        .values
    )

    # The cells the rule paints: those whose centers fall inside the rectangle.
    modified = modified_ds["fbfm"].values
    xx, yy = np.meshgrid(modified_ds["x"].values, modified_ds["y"].values)
    painted = shapely.contains_xy(rectangle, xx, yy)
    assert (modified[painted] == code).any(), "the modification painted no cells"
    assert code not in modified[~painted], f"the grid already contains code {code}"

    # The painted rectangle's edge is ragged: the paint spread past the
    # rectangle, and some painted cells were scattered away.
    assert (scattered[~painted] == code).any()
    assert (scattered[painted] != code).any()

    # Non-burnable cells never move: none changed, and none were created.
    non_burnable = list(FBFM_NON_BURNABLE)
    protected = np.isin(modified, non_burnable)
    np.testing.assert_array_equal(scattered[protected], modified[protected])
    assert not (np.isin(scattered, non_burnable) & ~protected).any()
