"""
Integration tests for generate grid processing.

Tests the full griddle pipeline with generated grids. No remote data is
fetched, so these are fast.
"""

import numpy as np
from scipy.stats import spearmanr

BAND_ORDER = ["fuel_load.1hr", "fuel_load.10hr", "fuel_depth", "fuel_moisture.1hr"]


def test_generate_bands_and_layout(griddle_runner):
    """Generated grid has every band on the domain's lattice."""
    ds = griddle_runner("blue_mtn.json", "generate.json", timeout=120).ds

    # Zarr returns variables alphabetically, so the listed order isn't kept
    # here. The handler's own tests check that order.
    assert sorted(ds.data_vars) == sorted(BAND_ORDER)
    for name in BAND_ORDER:
        assert ds[name].dims == ("y", "x")
    assert "32611" in str(ds.rio.crs)

    # ~1300m / 2m = ~650 cells per side
    assert ds.rio.height > 100
    assert ds.rio.width > 100


def test_generate_constant_band(griddle_runner):
    """The constant band is a whole-number int32 band holding the value."""
    ds = griddle_runner("blue_mtn.json", "generate.json", timeout=120).ds

    band = ds["fuel_moisture.1hr"]
    assert band.dtype == np.int32
    assert band.rio.nodata == np.iinfo(np.int32).max
    assert (band.values == 8).all()


def test_generate_sampled_bands_follow_their_distributions(griddle_runner):
    """Sampled bands are float32 with values near the requested distribution."""
    ds = griddle_runner("blue_mtn.json", "generate.json", timeout=120).ds

    for name in ("fuel_load.1hr", "fuel_load.10hr", "fuel_depth"):
        assert ds[name].dtype == np.float32
        assert np.isnan(ds[name].rio.nodata)
        assert np.isfinite(ds[name].values).all()

    np.testing.assert_allclose(float(ds["fuel_load.1hr"].mean()), 0.3, atol=0.05)
    np.testing.assert_allclose(float(ds["fuel_load.10hr"].mean()), 0.5, atol=0.05)
    assert float(ds["fuel_depth"].min()) >= 0.1
    assert float(ds["fuel_depth"].max()) <= 0.6


def test_generate_correlations_have_the_requested_sign(griddle_runner):
    """Correlated bands move together (or apart) roughly as requested."""
    ds = griddle_runner("blue_mtn.json", "generate.json", timeout=120).ds

    load_1hr = ds["fuel_load.1hr"].values.ravel()
    load_10hr = ds["fuel_load.10hr"].values.ravel()
    depth = ds["fuel_depth"].values.ravel()

    # Requested 0.8 and -0.4. Correlations are averages, so the bounds are loose.
    assert spearmanr(load_1hr, load_10hr).statistic > 0.5
    assert spearmanr(load_1hr, depth).statistic < -0.1
