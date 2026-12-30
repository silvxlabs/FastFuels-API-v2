"""Tests for griddle.nodata."""

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from griddle.nodata import missing_cells

from lib.zarr_utils import load_zarr, save_zarr


@pytest.mark.parametrize(
    ("dtype", "nodata", "third", "fourth", "expected"),
    [
        pytest.param(np.float32, np.nan, np.nan, 0, [True, False], id="float32-nan"),
        pytest.param(np.float32, None, np.nan, 0, [True, False], id="float32-none"),
        pytest.param(np.float32, -9999, -9999, np.nan, [True, True], id="float32"),
        pytest.param(np.float64, -9999, -9999, np.nan, [True, True], id="float64"),
        # 0.1 has a different value in float32 than in float64.
        pytest.param(np.float32, 0.1, 0.1, 0, [True, False], id="float32-inexact"),
        pytest.param(np.float32, -9999, np.inf, -np.inf, [False, False], id="inf"),
        pytest.param(np.int16, -9999, -9999, 0, [True, False], id="int16"),
        pytest.param(np.uint8, 0, 0, 255, [True, False], id="uint8-zero"),
        pytest.param(np.int16, None, -9999, 0, [False, False], id="int16-none"),
    ],
)
def test_missing_cells_of_a_stored_band(
    dtype, nodata, third, fourth, expected, tmp_path
):
    band = xr.DataArray(np.array([[1, 2], [third, fourth]], dtype), dims=("y", "x"))
    if nodata is not None:
        band = band.rio.write_nodata(nodata)
    save_zarr(str(tmp_path / "grid"), xr.Dataset({"k": band}), (512, 512))
    stored = load_zarr(str(tmp_path / "grid"))["k"]

    missing = missing_cells(stored.values, stored.rio.nodata)

    assert missing.dtype == bool
    np.testing.assert_array_equal(missing, [[False, False], expected])


def test_nan_is_missing_in_a_band_that_declares_no_nodata():
    """A handler can return such a band; saving it would declare NaN."""
    values = np.array([1.0, np.nan], dtype=np.float32)
    np.testing.assert_array_equal(missing_cells(values, None), [False, True])


def test_lazy_band_stays_lazy():
    band = xr.DataArray(np.array([[1.0, np.nan], [-9999.0, 4.0]]), dims=("y", "x"))
    missing = missing_cells(band.chunk({"y": 1}), -9999)
    assert missing.chunks is not None
    np.testing.assert_array_equal(missing, [[False, True], [True, False]])
