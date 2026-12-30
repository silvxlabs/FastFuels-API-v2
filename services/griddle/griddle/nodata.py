"""Which cells of a band hold no data."""

import numpy as np
import xarray as xr


def missing_cells(
    values: np.ndarray | xr.DataArray | float, nodata: float | None
) -> np.ndarray | xr.DataArray:
    """Mask of the cells that are NaN or equal to the band's nodata value.

    A band can hold NaN whatever its nodata value is. Call this before a type
    conversion: converting NaN to an integer gives a number.
    """
    missing = np.isnan(values)
    if nodata is not None:
        missing |= values == nodata
    return missing
