"""
Unit tests for uploader/handlers/grid.py — netCDF handler.

Tests _build_netcdf_dataset in isolation using local netCDF files written to
tmp_path. No GCP I/O — the function accepts any file-like or path that
xr.open_dataset can open.
"""

import numpy as np
import pytest
import rioxarray  # noqa: F401  registers .rio accessor
import xarray as xr
from uploader.handlers.grid import _build_netcdf_dataset

from lib.errors import ProcessingError
from lib.zarr_utils import load_zarr, save_zarr

# Blue Mountain domain bounds (EPSG:32611) — same as the geotiff unit tests.
DOMAIN_CRS = "EPSG:32611"
DOMAIN_BOUNDS = (720228, 5189763, 721534, 5190645)  # xmin, ymin, xmax, ymax


class _FakeDomainGdf:
    def __init__(self, xmin, ymin, xmax, ymax):
        self.total_bounds = (xmin, ymin, xmax, ymax)


DOMAIN_GDF = _FakeDomainGdf(*DOMAIN_BOUNDS)

# Dataset bounds — small window inside the domain.
_DEFAULT_BOUNDS = (720400.0, 5190000.0, 721200.0, 5190400.0)


def _build_2d_dataset(
    bands: dict[str, np.ndarray] | None = None,
    crs: str | None = DOMAIN_CRS,
    bounds: tuple[float, float, float, float] = _DEFAULT_BOUNDS,
    shape: tuple[int, int] = (20, 40),
    units: dict[str, str] | None = None,
) -> xr.Dataset:
    """Build a small 2D dataset with named (y, x) data variables."""
    ny, nx = shape
    xmin, ymin, xmax, ymax = bounds
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny
    x = xmin + dx / 2 + np.arange(nx) * dx
    y = ymax - dy / 2 - np.arange(ny) * dy

    if bands is None:
        bands = {"fbfm": np.full((ny, nx), 101, dtype=np.int32)}

    ds = xr.Dataset(
        {
            name: xr.DataArray(data, dims=("y", "x"), coords={"y": y, "x": x})
            for name, data in bands.items()
        }
    )
    if units:
        for name, unit in units.items():
            ds[name].attrs["units"] = unit
    if crs is not None:
        ds = ds.rio.write_crs(crs)
    return ds


def _build_3d_dataset(
    band_name: str = "bulk_density.foliage",
    crs: str | None = DOMAIN_CRS,
    bounds: tuple[float, float, float, float] = _DEFAULT_BOUNDS,
    shape: tuple[int, int, int] = (5, 20, 40),
    z_coords: np.ndarray | None = None,
    z_positive: str | None = "up",
    units: str | None = "kg/m**3",
) -> xr.Dataset:
    """Build a small 3D dataset with one (z, y, x) data variable."""
    nz, ny, nx = shape
    xmin, ymin, xmax, ymax = bounds
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny
    x = xmin + dx / 2 + np.arange(nx) * dx
    y = ymax - dy / 2 - np.arange(ny) * dy
    if z_coords is None:
        z_coords = np.arange(nz, dtype=np.float64)

    da = xr.DataArray(
        np.random.rand(nz, ny, nx).astype(np.float32),
        dims=("z", "y", "x"),
        coords={"z": z_coords, "y": y, "x": x},
    )
    ds = xr.Dataset({band_name: da})
    if z_positive is not None:
        ds["z"].attrs["positive"] = z_positive
    if units is not None:
        ds[band_name].attrs["units"] = units
    if crs is not None:
        ds = ds.rio.write_crs(crs)
    return ds


def _write_nc(ds: xr.Dataset, path) -> str:
    """Serialize a Dataset to a .nc file via h5netcdf, return path as str."""
    ds.to_netcdf(path, engine="h5netcdf")
    return str(path)


class TestBuildNetcdfDataset2D:
    def test_happy_path(self, tmp_path):
        ds = _build_2d_dataset()
        path = _write_nc(ds, tmp_path / "ok.nc")

        out = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)

        assert "fbfm" in out.data_vars
        assert out["fbfm"].dims == ("y", "x")
        assert out.rio.crs is not None
        assert out["fbfm"].encoding.get("grid_mapping") == "spatial_ref"

    def test_unit_passthrough(self, tmp_path):
        ds = _build_2d_dataset(
            bands={"cbd": np.zeros((20, 40), dtype=np.float32)},
            units={"cbd": "kg/m**3"},
        )
        path = _write_nc(ds, tmp_path / "unit.nc")

        out = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert out["cbd"].attrs["units"] == "kg/m**3"


class TestBuildNetcdfDataset3D:
    def test_happy_path(self, tmp_path):
        ds = _build_3d_dataset()
        path = _write_nc(ds, tmp_path / "ok3d.nc")

        out = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)

        assert "z" in out.sizes
        assert out["bulk_density.foliage"].dims == ("z", "y", "x")
        assert out["bulk_density.foliage"].encoding.get("grid_mapping") == "spatial_ref"


class TestWrongDims:
    def test_xy_order_swapped(self, tmp_path):
        # WRONG_DIMS is checked before CRS, so we skip write_crs entirely —
        # avoids xarray's auto grid_mapping stamping which conflicts with our
        # explicit attrs-based stamping.
        da = xr.DataArray(
            np.zeros((40, 20), dtype=np.float32),
            dims=("x", "y"),
            coords={"x": np.arange(40), "y": np.arange(20)},
        )
        ds = xr.Dataset({"swapped": da})
        path = _write_nc(ds, tmp_path / "swapped.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "WRONG_DIMS"

    def test_mixed_rank_rejected(self, tmp_path):
        ny, nx, nz = 20, 40, 5
        ds = xr.Dataset(
            {
                "var_2d": xr.DataArray(
                    np.zeros((ny, nx), dtype=np.float32), dims=("y", "x")
                ),
                "var_3d": xr.DataArray(
                    np.zeros((nz, ny, nx), dtype=np.float32),
                    dims=("z", "y", "x"),
                ),
            }
        )
        path = _write_nc(ds, tmp_path / "mixed.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "WRONG_DIMS"

    def test_empty_dataset(self, tmp_path):
        ds = xr.Dataset()
        path = _write_nc(ds, tmp_path / "empty.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "WRONG_DIMS"


class TestCrs:
    def test_missing_crs(self, tmp_path):
        ds = _build_2d_dataset(crs=None)
        path = _write_nc(ds, tmp_path / "nocrs.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "MISSING_CRS"

    def test_crs_mismatch(self, tmp_path):
        ds = _build_2d_dataset(
            crs="EPSG:4326", bounds=(-114.11, 46.825, -114.07, 46.845)
        )
        path = _write_nc(ds, tmp_path / "wrongcrs.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "CRS_MISMATCH"

    def test_equivalent_crs_spelling_passes(self, tmp_path):
        # netCDF in the domain CRS passes even when the domain CRS is stored in
        # OGC URN form rather than the file's EPSG spelling (regression).
        ds = _build_2d_dataset(crs=DOMAIN_CRS)
        path = _write_nc(ds, tmp_path / "urn_domain.nc")

        result = _build_netcdf_dataset(
            path, "urn:ogc:def:crs:EPSG::32611", DOMAIN_GDF, 0
        )
        assert len(result.data_vars) > 0


class TestUnits:
    def test_invalid_units(self, tmp_path):
        ds = _build_2d_dataset(
            bands={"cbd": np.zeros((20, 40), dtype=np.float32)},
            units={"cbd": "kg/m3"},  # non-canonical: bare numeric exponent
        )
        path = _write_nc(ds, tmp_path / "badunits.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "INVALID_UNITS"

    def test_no_units_allowed(self, tmp_path):
        ds = _build_2d_dataset()  # no units set
        path = _write_nc(ds, tmp_path / "nounits.nc")

        out = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert "units" not in out["fbfm"].attrs


class TestZ:
    def test_positive_down_rejected(self, tmp_path):
        ds = _build_3d_dataset(z_positive="down")
        path = _write_nc(ds, tmp_path / "zdown.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "MISSING_Z_POSITIVE"

    def test_positive_unset_rejected(self, tmp_path):
        ds = _build_3d_dataset(z_positive=None)
        path = _write_nc(ds, tmp_path / "zunset.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "MISSING_Z_POSITIVE"

    def test_nonuniform_z_rejected(self, tmp_path):
        ds = _build_3d_dataset(
            shape=(4, 20, 40),
            z_coords=np.array([0.0, 1.0, 3.0, 7.0]),  # non-uniform spacing
        )
        path = _write_nc(ds, tmp_path / "nonuniformz.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "NONUNIFORM_Z"

    def test_single_z_layer_rejected(self, tmp_path):
        """nz=1 must be rejected — z_resolution cannot be derived from one level.

        Without this check, _build_netcdf_dataset returns successfully and
        handle_grid_netcdf later crashes with IndexError on z_vals[1].
        """
        ds = _build_3d_dataset(shape=(1, 20, 40), z_coords=np.array([0.0]))
        path = _write_nc(ds, tmp_path / "nz1.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "SINGLE_Z_LAYER"


class TestPixelGeometry:
    def test_non_square_pixels_rejected(self, tmp_path):
        """dx != dy must be rejected — the contract assumes square pixels."""
        # bounds=800x400, shape=(40, 40) → dx=20, dy=10 → non-square
        ds = _build_2d_dataset(bounds=_DEFAULT_BOUNDS, shape=(40, 40))
        path = _write_nc(ds, tmp_path / "nonsquare.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "NON_SQUARE_PIXELS"


class TestOverlap:
    def test_no_overlap(self, tmp_path):
        # Place the dataset far north of the domain.
        ds = _build_2d_dataset(bounds=(720400.0, 5300000.0, 721200.0, 5300400.0))
        path = _write_nc(ds, tmp_path / "north.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "NO_OVERLAP"


class TestBuffer:
    def test_buffer_expands_clip(self, tmp_path):
        """num_buffer_cells > 0 retains more pixels around the domain."""
        # 2000m x 1500m bounds with shape=(150, 200) → 10m square pixels.
        extended_bounds = (
            DOMAIN_BOUNDS[0] - 200,
            DOMAIN_BOUNDS[1] - 200,
            DOMAIN_BOUNDS[0] - 200 + 2000,
            DOMAIN_BOUNDS[1] - 200 + 1500,
        )
        ds = _build_2d_dataset(bounds=extended_bounds, shape=(150, 200))
        path = _write_nc(ds, tmp_path / "padded.nc")

        out0 = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out3 = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 3)

        assert out3.rio.width > out0.rio.width
        assert out3.rio.height > out0.rio.height


class TestBandKeys:
    @pytest.mark.parametrize(
        "bands,units,code",
        [
            ({"Band1": np.zeros((20, 40), dtype=np.float32)}, None, "INVALID_BAND_KEY"),
            (
                {"fuel_load.1hr": np.zeros((20, 40), dtype=np.float32)},
                {"fuel_load.1hr": "m"},
                "INVALID_BAND_UNITS",
            ),
            (
                {"fbfm": np.zeros((20, 40), dtype=np.float32)},
                None,
                "INVALID_BAND_DTYPE",
            ),
        ],
    )
    def test_variable_must_fit_its_band_key(self, tmp_path, bands, units, code):
        ds = _build_2d_dataset(bands=bands, units=units)
        path = _write_nc(ds, tmp_path / "bad.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == code

    def test_integer_elevation_is_accepted(self, tmp_path):
        ds = _build_2d_dataset(bands={"elevation": np.ones((20, 40), dtype=np.int16)})
        path = _write_nc(ds, tmp_path / "elev.nc")

        _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)


def _store_and_load(ds: xr.Dataset, tmp_path) -> xr.Dataset:
    """Write a built Dataset as the handler does and read it as the services do."""
    path = str(tmp_path / "grid.zarr")
    chunk_shape = (ds.sizes["z"], 512, 512) if "z" in ds.sizes else (512, 512)
    save_zarr(path, ds, chunk_shape=chunk_shape)
    return load_zarr(path)


class TestPacked:
    """Packed variables hold (real - add_offset) / scale_factor as integers (#875)."""

    BAND = "bulk_density.foliage.live"

    def _write_packed(self, tmp_path, stored: np.ndarray, attrs: dict) -> str:
        ds = _build_3d_dataset(band_name=self.BAND, shape=stored.shape)
        ds[self.BAND] = ds[self.BAND].copy(data=stored)
        ds[self.BAND].attrs.update(attrs)
        return _write_nc(ds, tmp_path / "packed.nc")

    @pytest.mark.parametrize(
        "values,scale,offset,fill",
        [
            ([0.0, 0.5, 1.234], 0.001, 0.0, -32768),
            ([0.0, 0.5, 1.234], 0.001, 5.0, -32768),
            ([0.0, 0.5, 1.234], 0.001, 5.0, 0),  # 0 is nodata and a real value
            ([0.0, 2.0, 4.0], 1.0, 5.0, -32768),
        ],
    )
    def test_real_values_are_stored(self, tmp_path, values, scale, offset, fill):
        real = np.resize(values, (3, 20, 40)).astype(np.float32)
        stored = np.round((real - offset) / scale).astype(np.int16)
        stored[0, 0, 0] = fill
        attrs = {
            "scale_factor": scale,
            "add_offset": offset,
            "_FillValue": np.int16(fill),
            "missing_value": np.int16(fill),
        }
        path = self._write_packed(tmp_path, stored, attrs)

        ds = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(ds, tmp_path)

        band = out[self.BAND]
        real[0, 0, 0] = np.nan
        np.testing.assert_array_equal(band.values, real)
        # A reader that decodes by default (LeafLux) must not scale again.
        np.testing.assert_array_equal(xr.decode_cf(out)[self.BAND].values, real)
        assert np.isnan(band.rio.nodata)
        assert band.dtype == np.float32
        assert band.attrs["units"] == "kg/m**3"
        assert out.rio.crs.to_epsg() == 32611

    def test_packed_unsigned_bytes(self, tmp_path):
        """Classic netCDF has no uint8, so files store int8 with _Unsigned."""
        real = np.resize([0.0, 0.5, 1.25], (3, 20, 40))
        stored = np.round(real / 0.005).astype(np.uint8).view(np.int8)
        path = self._write_packed(
            tmp_path, stored, {"scale_factor": 0.005, "_Unsigned": "true"}
        )

        ds = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(ds, tmp_path)

        np.testing.assert_allclose(out[self.BAND].values, real, atol=1e-6)

    @pytest.mark.parametrize(
        "dtype,attrs,expected",
        [
            # Rows of the table in #894.
            (np.uint8, {"missing_value": np.uint8(255)}, [np.nan, 50, 100, 127]),
            (np.int8, {"_FillValue": np.int8(-1)}, [np.nan, 50, 100, 127]),
            (
                np.int8,
                {"_FillValue": np.int8(-1), "missing_value": np.int8(-1)},
                [np.nan, 50, 100, 127],
            ),
            (np.int8, {"missing_value": np.int8(-1)}, [np.nan, 50, 100, 127]),
            # Writers often give missing_value a wider type than the band.
            (np.int8, {"missing_value": np.int32(-1)}, [np.nan, 50, 100, 127]),
            (
                np.int8,
                {"_FillValue": np.int8(-1), "missing_value": np.int8(-2)},
                [np.nan, 50, 100, np.nan],
            ),
            (np.int8, {}, [127.5, 50, 100, 127]),
        ],
        ids=["uint8", "fill", "both", "missing", "missing_int32", "differ", "none"],
    )
    def test_packed_unsigned_nodata(self, tmp_path, dtype, attrs, expected):
        """As int8, the bytes of 255, 200 and 254 read as -1, -56 and -2."""
        stored = np.array([255, 100, 200, 254], dtype=np.uint8).view(dtype)
        ds = _build_2d_dataset(bands={"cbh": np.resize(stored, (20, 40))})
        ds["cbh"].attrs.update({"scale_factor": 0.5, **attrs})
        if dtype == np.int8:
            ds["cbh"].attrs["_Unsigned"] = "true"
        path = _write_nc(ds, tmp_path / "packed.nc")
        with xr.open_dataset(path, engine="h5netcdf", decode_cf=False) as raw:
            assert raw["cbh"].dtype == dtype
            assert {"missing_value", "_FillValue"} & raw["cbh"].attrs.keys() == set(
                attrs
            )

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)["cbh"]

        np.testing.assert_array_equal(out.values, np.resize(expected, (20, 40)))
        assert out.dtype == np.float32
        assert np.isnan(out.rio.nodata)

    @pytest.mark.parametrize(
        "attrs,expected",
        [
            # Rows of the table in #902.
            (
                {"scale_factor": np.int64(2), "_FillValue": np.int16(-9999)},
                [0, 200, 6, np.nan],
            ),
            ({"scale_factor": np.int16(1000)}, [0, 100000, 3000, -9999000]),
            ({"add_offset": np.int16(32700)}, [32700, 32800, 32703, 22701]),
        ],
        ids=["scale_and_nodata", "scale", "offset"],
    )
    def test_whole_number_packing(self, tmp_path, attrs, expected):
        """The real values can be too large for the band's integer type."""
        stored = np.array([0, 100, 3, -9999], dtype=np.int16)
        ds = _build_2d_dataset(bands={"elevation": np.resize(stored, (20, 40))})
        ds["elevation"].attrs.update(attrs)
        path = _write_nc(ds, tmp_path / "whole.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)["elevation"]

        np.testing.assert_array_equal(out.values, np.resize(expected, (20, 40)))
        assert out.dtype == np.float32
        assert np.isnan(out.rio.nodata)

    def test_packed_unsigned_actual_range_is_dropped(self, tmp_path):
        stored = np.resize(np.array([0, 100, -52], dtype=np.int8), (20, 40))
        ds = _build_2d_dataset(bands={"elevation": stored})
        ds["elevation"].attrs.update(
            {
                "_Unsigned": "true",
                "scale_factor": 0.5,
                "add_offset": -2.0,
                "actual_range": np.array([-2.0, 100.0]),
            }
        )
        path = _write_nc(ds, tmp_path / "range.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)["elevation"]

        np.testing.assert_array_equal(out.values, np.resize([-2, 48, 100], (20, 40)))
        assert "actual_range" not in out.attrs

    def test_packed_valid_range_is_dropped(self, tmp_path):
        """valid_* are in packed units, so GDAL would mask the real values."""
        stored = np.full((3, 20, 40), 500, dtype=np.int16)
        attrs = {
            "scale_factor": 0.001,
            "valid_range": np.array([100, 30000], dtype=np.int16),
            "valid_min": np.int16(100),
            "valid_max": np.int16(30000),
            "actual_range": np.array([0.5, 0.5]),
        }
        path = self._write_packed(tmp_path, stored, attrs)

        ds = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(ds, tmp_path)

        assert not attrs.keys() & out[self.BAND].attrs.keys()

    def test_unpacked_valid_range_is_kept(self, tmp_path):
        ds = _build_3d_dataset(band_name=self.BAND)
        ds[self.BAND].attrs["valid_range"] = np.array([0, 1], dtype=np.float32)
        path = _write_nc(ds, tmp_path / "plain.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        assert list(out[self.BAND].attrs["valid_range"]) == [0, 1]

    def test_packed_coordinates_are_unpacked(self, tmp_path):
        """x, y and z can be packed too; packed again, they move the grid."""
        ds = _build_3d_dataset()
        expected = {c: ds[c].values for c in ("x", "y", "z")}
        for c, scale, offset in (("x", 10.0, 720400.0), ("y", 10.0, 5190000.0)):
            stored = np.round((ds[c].values - offset) / scale).astype(np.int16)
            attrs = {"scale_factor": scale, "add_offset": offset}
            ds = ds.assign_coords({c: (c, stored, attrs)})
        z = np.round(ds["z"].values / 0.5).astype(np.int16)
        z_attrs = {"scale_factor": 0.5, "positive": "up"}
        ds = ds.assign_coords(z=("z", z, z_attrs))
        path = _write_nc(ds, tmp_path / "packed_coords.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        for c, values in expected.items():
            np.testing.assert_array_equal(out[c].values, values)
            assert out[c].dtype == np.float64  # float32 is 0.5 m at UTM northings
        assert tuple(out.rio.transform())[:6] == (20, 0, 720400, 0, -20, 5190400)

    def test_packed_extra_coordinate_is_unpacked(self, tmp_path):
        """A file can also carry 2D lat and lon, next to a packed x and y."""
        ds = _build_2d_dataset()
        lat = np.resize([46.0, 46.5, 47.25], (20, 40))
        ds = ds.assign_coords(lat=(("y", "x"), lat))
        path = str(tmp_path / "lat.nc")
        ds.to_netcdf(
            path,
            engine="h5netcdf",
            encoding={
                "lat": {"dtype": "int16", "scale_factor": 0.25, "add_offset": 46.0},
                "x": {"dtype": "int16", "scale_factor": 10.0, "add_offset": 720400.0},
            },
        )

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        np.testing.assert_array_equal(out["lat"].values, lat)
        np.testing.assert_array_equal(out["x"].values, ds["x"].values)
        assert (out["fbfm"] == 101).all()

    def test_unpacked_bands_keep_dtype_and_nodata(self, tmp_path):
        ds = _build_2d_dataset(
            bands={
                "fbfm": np.full((20, 40), 101, dtype=np.int16),
                "cbd": np.full((20, 40), 0.5, dtype=np.float32),
            }
        )
        ds["cbd"][0, 0] = -9999.0
        ds["cbd"].attrs["_FillValue"] = np.float32(-9999.0)
        path = _write_nc(ds, tmp_path / "plain.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        assert out["fbfm"].dtype == np.int16
        assert (out["fbfm"] == 101).all()
        assert out["cbd"].dtype == np.float32
        assert out["cbd"].rio.nodata == -9999.0
        assert out["cbd"].values[0, 0] == -9999.0


INT64_MAX = np.iinfo(np.int64).max


class TestUnsignedBytes:
    """Files without a uint8 type store int8 with _Unsigned = "true" (#885).

    As int8, the bytes of 141, 204 and 255 read as -115, -52 and -1.
    """

    @pytest.mark.parametrize("band,units", [("fbfm", None), ("elevation", "m")])
    @pytest.mark.parametrize(
        "stored,attrs",
        [
            (np.array([101, -115, -52], dtype=np.int8), {"_Unsigned": "true"}),
            (np.array([101, 141, 204], dtype=np.uint8), {}),
        ],
        ids=["int8_unsigned", "native_uint8"],
    )
    def test_values_are_stored_as_uint8(self, tmp_path, band, units, stored, attrs):
        ds = _build_2d_dataset(
            bands={band: np.resize(stored, (20, 40))},
            units={band: units} if units else None,
        )
        ds[band].attrs.update(attrs)
        path = _write_nc(ds, tmp_path / "bytes.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        assert out[band].dtype == np.uint8
        np.testing.assert_array_equal(
            out[band].values, np.resize([101, 141, 204], (20, 40))
        )
        assert out[band].rio.nodata is None
        assert out[band].attrs.get("units") == units
        assert "_Unsigned" not in out[band].attrs
        assert out.rio.crs.to_epsg() == 32611

    @pytest.mark.parametrize("band", ["fbfm", "elevation"])
    @pytest.mark.parametrize(
        "nodata",
        [
            {"_FillValue": np.int8(-1)},
            {"missing_value": np.int8(-1)},
            {"_FillValue": np.int8(-1), "missing_value": np.int8(-1)},
            # Writers often give missing_value a wider type than the band.
            {"missing_value": np.int32(-1)},
            {"missing_value": np.int16(255)},
        ],
        ids=["fill", "missing", "both", "missing_int32", "missing_int16_255"],
    )
    def test_nodata_is_unsigned_too(self, tmp_path, band, nodata):
        stored = np.resize(np.array([-1, 101, -115, -52], dtype=np.int8), (20, 40))
        ds = _build_2d_dataset(bands={band: stored})
        ds[band].attrs.update({"_Unsigned": "true", **nodata})
        path = _write_nc(ds, tmp_path / "nodata.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        assert out[band].dtype == np.uint8
        np.testing.assert_array_equal(
            out[band].values, np.resize([255, 101, 141, 204], (20, 40))
        )
        assert out[band].rio.nodata == 255

    def test_3d_band(self, tmp_path):
        band = "bulk_density.foliage.live"
        ds = _build_3d_dataset(band_name=band, shape=(3, 20, 40))
        stored = np.resize(np.array([-1, 0, 2, -56], dtype=np.int8), (3, 20, 40))
        ds[band] = ds[band].copy(data=stored)
        ds[band].attrs.update({"_Unsigned": "true", "_FillValue": np.int8(-1)})
        path = _write_nc(ds, tmp_path / "bytes3d.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert built[band].encoding["grid_mapping"] == "spatial_ref"
        out = _store_and_load(built, tmp_path)

        assert out[band].dims == ("z", "y", "x")
        assert out[band].dtype == np.uint8
        np.testing.assert_array_equal(
            out[band].values, np.resize([255, 0, 2, 200], (3, 20, 40))
        )
        assert out[band].rio.nodata == 255
        assert out[band].attrs["units"] == "kg/m**3"
        assert out.rio.crs.to_epsg() == 32611

    def test_wider_integers(self, tmp_path):
        stored = np.resize(np.array([1, -25536, -1], dtype=np.int16), (20, 40))
        ds = _build_2d_dataset(bands={"elevation": stored})
        ds["elevation"].attrs.update({"_Unsigned": "true", "_FillValue": np.int16(-1)})
        path = _write_nc(ds, tmp_path / "shorts.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        assert out["elevation"].dtype == np.uint16
        np.testing.assert_array_equal(
            out["elevation"].values, np.resize([1, 40000, 65535], (20, 40))
        )
        assert out["elevation"].rio.nodata == 65535

    @pytest.mark.parametrize(
        "attrs,nodata",
        [
            ({}, None),
            ({"_FillValue": np.uint8(255)}, -1),
            ({"missing_value": np.int16(-1)}, -1),
        ],
        ids=["none", "fill", "missing_int16"],
    )
    def test_false_marks_signed_bytes(self, tmp_path, attrs, nodata):
        """The reverse: files without an int8 type store uint8 (#902)."""
        stored = np.resize(np.array([5, 255, 254], dtype=np.uint8), (20, 40))
        ds = _build_2d_dataset(bands={"elevation": stored})
        ds["elevation"].attrs.update({"_Unsigned": "false", **attrs})
        path = _write_nc(ds, tmp_path / "signed.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)["elevation"]

        assert out.dtype == np.int8
        np.testing.assert_array_equal(out.values, np.resize([5, -1, -2], (20, 40)))
        assert out.rio.nodata == nodata

    def test_attributes_in_the_signed_type_are_dropped(self, tmp_path):
        """A signed valid_range of 91 to -52 would mask every cell."""
        stored = np.resize(np.array([101, -115, -52], dtype=np.int8), (20, 40))
        ds = _build_2d_dataset(bands={"fbfm": stored})
        ds["fbfm"].attrs.update(
            {
                "_Unsigned": "true",
                "valid_range": np.array([91, -52], dtype=np.int8),
                "valid_max": np.int16(1000),  # not a byte, so it can't wrap to 232
                "flag_values": np.array([101, -115, -52], dtype=np.int8),
                "flag_meanings": "GR1 SH1 SB4",
            }
        )
        path = _write_nc(ds, tmp_path / "flags.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        attrs = _store_and_load(built, tmp_path)["fbfm"].attrs

        assert not {"valid_range", "valid_max", "flag_values"} & attrs.keys()
        assert attrs["flag_meanings"] == "GR1 SH1 SB4"

    def test_z_coordinate(self, tmp_path):
        ds = _build_3d_dataset(shape=(130, 20, 40))
        z = np.array([*range(128), -128, -127], dtype=np.int8)
        attrs = {"positive": "up", "_Unsigned": "true"}
        ds = ds.assign_coords(z=("z", z, attrs))
        path = _write_nc(ds, tmp_path / "z.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        np.testing.assert_array_equal(out["z"].values, np.arange(130))

    def test_other_bands_and_band_order_are_unchanged(self, tmp_path):
        ds = _build_2d_dataset(
            bands={
                "elevation": np.full((20, 40), 1500, dtype=np.int16),
                "fbfm": np.full((20, 40), -52, dtype=np.int8),
                "cbd": np.full((20, 40), 0.5, dtype=np.float32),
            }
        )
        ds["fbfm"].attrs["_Unsigned"] = "true"
        path = _write_nc(ds, tmp_path / "mixed.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        assert list(built.data_vars) == ["elevation", "fbfm", "cbd"]
        assert {name: da.dtype for name, da in out.items()} == {
            "elevation": np.int16,
            "fbfm": np.uint8,
            "cbd": np.float32,
        }
        assert (out["elevation"] == 1500).all()
        assert (out["fbfm"] == 204).all()
        assert (out["cbd"] == 0.5).all()


class TestIntegerCodes:
    """Integer codes can carry a nodata value (#881)."""

    @pytest.mark.parametrize(
        "band,codes,dtype,nodata,attrs",
        [
            ("fbfm", [101, 141, 204], np.int16, -9999, ["_FillValue"]),
            ("fbfm", [101, 141, 204], np.int16, -9999, ["missing_value"]),
            ("fbfm", [101, 141, 204], np.int16, -9999, ["_FillValue", "missing_value"]),
            ("fbfm", [101, 141, 204], np.uint8, 255, ["_FillValue"]),
            ("fccs", [1, 1201, 1322701], np.int32, -9999, ["_FillValue"]),
            ("tm_id", [1, 70000, 2**24 + 1], np.int32, -1, ["_FillValue"]),
            # Griddle's plt_cn nodata. A float64 holds neither it nor 2**53 + 1.
            (
                "plt_cn",
                [188784045020004, 2**53 + 1],
                np.int64,
                INT64_MAX,
                ["_FillValue"],
            ),
        ],
    )
    def test_codes_and_nodata_are_stored_unchanged(
        self, tmp_path, band, codes, dtype, nodata, attrs
    ):
        stored = np.resize(np.array(codes, dtype=dtype), (20, 40))
        stored[0, 0] = nodata
        ds = _build_2d_dataset(bands={band: stored})
        ds[band].attrs.update({key: dtype(nodata) for key in attrs})
        path = _write_nc(ds, tmp_path / "codes.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)

        assert out[band].dtype == dtype
        np.testing.assert_array_equal(out[band].values, stored)
        assert out[band].rio.nodata == nodata
        assert out.rio.crs.to_epsg() == 32611

    @pytest.mark.parametrize(
        "band,dtype,fill,missing",
        [
            ("fbfm", np.int16, -32768, -9999),
            ("plt_cn", np.int64, INT64_MAX, -1),
        ],
    )
    def test_two_nodata_values_are_stored_as_one(
        self, tmp_path, band, dtype, fill, missing
    ):
        """A stored grid has one nodata value; the other would read as a code."""
        codes = [101, 2**53 + 1 if dtype == np.int64 else 204]
        stored = np.resize(np.array([*codes, fill, missing], dtype=dtype), (20, 40))
        ds = _build_2d_dataset(bands={band: stored})
        ds[band].attrs.update(_FillValue=dtype(fill), missing_value=dtype(missing))
        path = _write_nc(ds, tmp_path / "two.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)[band]

        assert out.dtype == dtype
        assert out.rio.nodata == fill
        np.testing.assert_array_equal(
            out.values, np.resize(np.array([*codes, fill, fill], dtype), (20, 40))
        )

    @pytest.mark.parametrize(
        "dtype,attrs",
        [
            (np.float32, {"_FillValue": np.float32(-9999)}),
            (np.int16, {"scale_factor": 2.0}),
            (np.int16, {"add_offset": 100.0, "_FillValue": np.int16(-9999)}),
        ],
    )
    def test_other_codes_are_rejected(self, tmp_path, dtype, attrs):
        ds = _build_2d_dataset(bands={"fbfm": np.full((20, 40), 101, dtype=dtype)})
        ds["fbfm"].attrs.update(attrs)
        path = _write_nc(ds, tmp_path / "bad.nc")

        with pytest.raises(ProcessingError) as exc:
            _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        assert exc.value.code == "INVALID_BAND_DTYPE"


class TestMissingValue:
    """Missing cells can hold `missing_value`, `_FillValue` or both (#886)."""

    @pytest.mark.parametrize(
        "band,dtype,attrs,missing,nodata",
        [
            # Rows of the table in #886.
            (
                "cbd",
                np.float32,
                {"missing_value": np.float32(-9999), "_FillValue": np.float32(-9999)},
                [-9999],
                -9999,
            ),
            ("cbd", np.float32, {"missing_value": np.float32(-9999)}, [-9999], -9999),
            (
                "cbd",
                np.float32,
                {"missing_value": np.float32(-9999), "_FillValue": np.float32(np.nan)},
                [-9999, np.nan],
                np.nan,
            ),
            (
                "cbd",
                np.float32,
                {"missing_value": np.float32(-9999), "_FillValue": np.float32(-1)},
                [-9999, -1],
                -1,
            ),
            (
                "elevation",
                np.int16,
                {"missing_value": np.int16(-9999), "_FillValue": np.int16(-32768)},
                [-9999, -32768],
                -32768,
            ),
            ("cbd", np.float32, {"_FillValue": np.float32(-9999)}, [-9999], -9999),
            # A Python float is written as a double, which float32 rounds.
            (
                "cbd",
                np.float32,
                {"missing_value": 1e20, "_FillValue": np.float32(np.nan)},
                [1e20, np.nan],
                np.nan,
            ),
            # CF lets missing_value hold several values.
            (
                "elevation",
                np.int16,
                {"missing_value": np.array([-9999, -8888], dtype=np.int16)},
                [-9999, -8888],
                -9999,
            ),
        ],
    )
    def test_missing_cells_are_stored_as_the_nodata_value(
        self, tmp_path, band, dtype, attrs, missing, nodata
    ):
        stored = np.resize(np.array([0, 2, 5], dtype=dtype), (20, 40))
        expected = stored.copy()
        stored[0, : len(missing)] = missing
        expected[0, : len(missing)] = nodata
        ds = _build_2d_dataset(bands={band: stored})
        ds[band].attrs.update(attrs)
        if "_FillValue" not in attrs:
            ds[band].encoding["_FillValue"] = None  # else xarray writes NaN
        path = _write_nc(ds, tmp_path / "missing.nc")
        with xr.open_dataset(path, engine="h5netcdf", decode_cf=False) as raw:
            assert {"missing_value", "_FillValue"} & raw[band].attrs.keys() == set(
                attrs
            )

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)[band]

        assert out.dtype == dtype
        np.testing.assert_array_equal(out.rio.nodata, nodata)
        np.testing.assert_array_equal(out.values, expected)

    @pytest.mark.parametrize("band", ["fbfm", "elevation"])
    @pytest.mark.parametrize(
        "dtype,value",
        [(np.uint8, np.int16(-9999)), (np.int16, 1e20), (np.int16, np.nan)],
    )
    def test_a_value_the_integer_type_cannot_hold_is_ignored(
        self, tmp_path, band, dtype, value
    ):
        """No cell can hold it, so no cell is missing."""
        stored = np.resize(np.array([1, 101, 241], dtype=dtype), (20, 40))
        ds = _build_2d_dataset(bands={band: stored})
        ds[band].attrs["missing_value"] = value
        path = _write_nc(ds, tmp_path / "unfit.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)[band]

        assert out.dtype == dtype
        assert out.rio.nodata is None
        np.testing.assert_array_equal(out.values, stored)

    def test_a_rounded_int64_nodata_value_is_ignored(self, tmp_path):
        """As a double, the largest int64 becomes 2**63, which no cell holds."""
        stored = np.resize(np.array([101, INT64_MAX]), (20, 40))
        ds = _build_2d_dataset(bands={"plt_cn": stored})
        ds["plt_cn"].attrs["missing_value"] = np.float64(INT64_MAX)
        path = _write_nc(ds, tmp_path / "rounded.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)["plt_cn"]

        assert out.rio.nodata is None
        np.testing.assert_array_equal(out.values, stored)

    @pytest.mark.parametrize("text", ["none", ""])
    @pytest.mark.parametrize("band,dtype", [("cbd", np.float32), ("fbfm", np.int16)])
    def test_text_is_ignored(self, tmp_path, band, dtype, text):
        stored = np.resize(np.array([0, 2, 5], dtype=dtype), (20, 40))
        ds = _build_2d_dataset(bands={band: stored})
        ds[band].attrs["missing_value"] = text
        path = _write_nc(ds, tmp_path / "text.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)[band]

        assert out.dtype == dtype
        np.testing.assert_array_equal(out.values, stored)
        assert "missing_value" not in out.attrs

    def test_the_other_nodata_value_still_counts(self, tmp_path):
        stored = np.full((20, 40), 101, dtype=np.int16)
        stored[0, 0] = -9999
        ds = _build_2d_dataset(bands={"fbfm": stored})
        ds["fbfm"].attrs.update(_FillValue=np.int16(-9999), missing_value=np.nan)
        path = _write_nc(ds, tmp_path / "unfit.nc")

        built = _build_netcdf_dataset(path, DOMAIN_CRS, DOMAIN_GDF, 0)
        out = _store_and_load(built, tmp_path)["fbfm"]

        assert out.rio.nodata == -9999
        np.testing.assert_array_equal(out.values, stored)
