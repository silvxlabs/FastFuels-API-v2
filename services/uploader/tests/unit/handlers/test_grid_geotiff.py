"""
Unit tests for uploader/handlers/grid.py

Tests _build_dataset in isolation using local GeoTIFF files written to tmp_path.
No GCP I/O — the handler accepts any path that rioxarray/GDAL can open.
"""

import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from uploader.handlers.grid import _build_dataset

from lib.errors import ProcessingError
from lib.zarr_utils import load_zarr, save_zarr

# Blue Mountain domain bounds (EPSG:32611)
DOMAIN_CRS = "EPSG:32611"
DOMAIN_BOUNDS = (720228, 5189763, 721534, 5190645)  # xmin, ymin, xmax, ymax


class _FakeDomainGdf:
    """Minimal stand-in for the domain GeoDataFrame (only total_bounds used)."""

    def __init__(self, xmin, ymin, xmax, ymax):
        self.total_bounds = (xmin, ymin, xmax, ymax)


DOMAIN_GDF = _FakeDomainGdf(*DOMAIN_BOUNDS)


_DEFAULT_BOUNDS = (
    720400,
    5190000,
    721200,
    5190400,
)  # sub-window inside blue_mtn domain
_WGS84_BOUNDS = (-114.11, 46.825, -114.07, 46.845)  # same area in EPSG:4326


def _write_geotiff(
    path,
    n_bands=1,
    crs=DOMAIN_CRS,
    set_crs=True,
    width=40,
    height=20,
    bounds=_DEFAULT_BOUNDS,
):
    """Defaults produce square pixels: bounds=800x400m, 40x20 cells → 20m square."""
    """Write a small GeoTIFF to path. Each band has constant value equal to the band index."""
    xmin, ymin, xmax, ymax = bounds
    transform = from_bounds(xmin, ymin, xmax, ymax, width, height)
    epsg = int(crs.split(":")[1]) if set_crs else None
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=n_bands,
        crs=CRS.from_epsg(epsg) if set_crs else None,
        transform=transform,
        dtype="float32",
    ) as dst:
        for b in range(1, n_bands + 1):
            dst.write(np.full((height, width), float(b), dtype="float32"), b)


class TestBuildDataset:
    def test_single_band_correct_variable_name(self, tmp_path):
        """1-band GeoTIFF produces Dataset with the key from bands_spec."""
        path = str(tmp_path / "single.tif")
        _write_geotiff(path, n_bands=1)

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]
        ds = _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert "fbfm" in ds.data_vars
        assert len(ds.data_vars) == 1

    def test_multi_band_correct_variable_names(self, tmp_path):
        """2-band GeoTIFF produces Dataset with two variables in order."""
        path = str(tmp_path / "multi.tif")
        _write_geotiff(path, n_bands=2)

        bands_spec = [
            {"key": "bulk_density.foliage", "type": "continuous", "unit": "kg/m**3"},
            {"key": "bulk_density.branchwood", "type": "continuous", "unit": "kg/m**3"},
        ]
        ds = _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert "bulk_density.foliage" in ds.data_vars
        assert "bulk_density.branchwood" in ds.data_vars
        assert len(ds.data_vars) == 2

    def test_unit_stored_as_attribute(self, tmp_path):
        """Band unit is stored in DataArray attrs."""
        path = str(tmp_path / "unit.tif")
        _write_geotiff(path, n_bands=1)

        bands_spec = [
            {"key": "bulk_density.foliage", "type": "continuous", "unit": "kg/m**3"}
        ]
        ds = _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert ds["bulk_density.foliage"].attrs.get("units") == "kg/m**3"

    def test_no_unit_no_attribute(self, tmp_path):
        """Band without unit does not set attrs['units']."""
        path = str(tmp_path / "nounit.tif")
        _write_geotiff(path, n_bands=1)

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]
        ds = _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert "units" not in ds["fbfm"].attrs

    def test_band_count_mismatch_raises(self, tmp_path):
        """1-band GeoTIFF with 2-band spec raises BAND_COUNT_MISMATCH."""
        path = str(tmp_path / "mismatch.tif")
        _write_geotiff(path, n_bands=1)

        bands_spec = [
            {"key": "bulk_density.foliage", "type": "continuous", "unit": None},
            {"key": "bulk_density.branchwood", "type": "continuous", "unit": None},
        ]
        with pytest.raises(ProcessingError) as exc_info:
            _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert exc_info.value.code == "BAND_COUNT_MISMATCH"

    def test_missing_crs_raises(self, tmp_path):
        """GeoTIFF without CRS raises MISSING_CRS."""
        path = str(tmp_path / "nocrs.tif")
        _write_geotiff(path, n_bands=1, set_crs=False)

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]
        with pytest.raises(ProcessingError) as exc_info:
            _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert exc_info.value.code == "MISSING_CRS"

    def test_crs_mismatch_raises(self, tmp_path):
        """GeoTIFF in a different CRS than the domain raises CRS_MISMATCH."""
        path = str(tmp_path / "wrong_crs.tif")
        _write_geotiff(path, n_bands=1, crs="EPSG:4326", bounds=_WGS84_BOUNDS)

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]
        with pytest.raises(ProcessingError) as exc_info:
            _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert exc_info.value.code == "CRS_MISMATCH"

    def test_equivalent_crs_spelling_passes(self, tmp_path):
        """A GeoTIFF in the domain CRS passes even when the domain CRS is stored
        in OGC URN form rather than the GeoTIFF's EPSG spelling (regression)."""
        path = str(tmp_path / "urn_domain.tif")
        _write_geotiff(path, n_bands=1)  # written in EPSG:32611

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]
        ds = _build_dataset(path, bands_spec, "urn:ogc:def:crs:EPSG::32611", DOMAIN_GDF)

        assert "fbfm" in ds.data_vars

    def test_no_overlap_with_domain_raises(self, tmp_path):
        """GeoTIFF entirely outside domain bounds raises NO_OVERLAP."""
        path = str(tmp_path / "outside.tif")
        # Place the GeoTIFF far north of the blue_mtn domain
        _write_geotiff(path, n_bands=1, bounds=(720400, 5300000, 721200, 5300400))

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]
        with pytest.raises(ProcessingError) as exc_info:
            _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert exc_info.value.code == "NO_OVERLAP"

    def test_num_buffer_cells_expands_clip_bounds(self, tmp_path):
        """num_buffer_cells > 0 keeps extra pixels outside the domain bounds."""
        path = str(tmp_path / "with_buffer.tif")
        # GeoTIFF that extends beyond the domain with square 10m pixels.
        # Domain ~1306m x 882m; pad to clean multiples for square pixels.
        extended_bounds = (
            DOMAIN_BOUNDS[0] - 200,
            DOMAIN_BOUNDS[1] - 200,
            DOMAIN_BOUNDS[0] - 200 + 2000,
            DOMAIN_BOUNDS[1] - 200 + 1500,
        )
        # 2000m / 200 cells = 10m dx; 1500m / 150 cells = 10m dy → square.
        _write_geotiff(path, n_bands=1, bounds=extended_bounds, width=200, height=150)

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]

        ds_no_buffer = _build_dataset(
            path, bands_spec, DOMAIN_CRS, DOMAIN_GDF, num_buffer_cells=0
        )
        ds_with_buffer = _build_dataset(
            path, bands_spec, DOMAIN_CRS, DOMAIN_GDF, num_buffer_cells=3
        )

        assert ds_with_buffer.rio.width > ds_no_buffer.rio.width
        assert ds_with_buffer.rio.height > ds_no_buffer.rio.height

    def test_num_buffer_cells_zero_matches_default(self, tmp_path):
        """num_buffer_cells=0 produces the same dataset shape as omitting the param."""
        path = str(tmp_path / "default_buffer.tif")
        _write_geotiff(path, n_bands=1)

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]

        ds_default = _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)
        ds_zero = _build_dataset(
            path, bands_spec, DOMAIN_CRS, DOMAIN_GDF, num_buffer_cells=0
        )

        assert ds_default.rio.width == ds_zero.rio.width
        assert ds_default.rio.height == ds_zero.rio.height

    def test_non_square_pixels_rejected(self, tmp_path):
        """dx != dy must be rejected — the contract assumes square pixels."""
        path = str(tmp_path / "nonsquare.tif")
        # bounds=800x400, width=40, height=40 → dx=20, dy=10 → non-square
        _write_geotiff(path, n_bands=1, width=40, height=40, bounds=_DEFAULT_BOUNDS)

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]
        with pytest.raises(ProcessingError) as exc_info:
            _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert exc_info.value.code == "NON_SQUARE_PIXELS"

    def test_result_has_spatial_metadata(self, tmp_path):
        """Output Dataset has CRS and transform accessible via .rio."""
        path = str(tmp_path / "spatial.tif")
        _write_geotiff(path, n_bands=1)

        bands_spec = [{"key": "fbfm", "type": "categorical", "unit": None}]
        ds = _build_dataset(path, bands_spec, DOMAIN_CRS, DOMAIN_GDF)

        assert ds.rio.crs is not None
        assert ds.rio.transform() is not None
        assert ds.rio.height > 0
        assert ds.rio.width > 0


INT64_MAX = np.iinfo(np.int64).max


class TestPacked:
    """Packed bands hold (real - offset) / scale as integers (#875)."""

    def _build_and_load(
        self,
        tmp_path,
        stored,
        scales,
        offsets,
        nodata,
        bands_spec,
        band_1_tags=None,
        mask=None,
    ):
        """Write a GeoTIFF, store it as the handler does, read it as services do."""
        count, height, width = stored.shape
        tif = str(tmp_path / "packed.tif")
        with (
            rasterio.Env(GDAL_TIFF_INTERNAL_MASK="YES"),
            rasterio.open(
                tif,
                "w",
                driver="GTiff",
                width=width,
                height=height,
                count=count,
                crs=CRS.from_epsg(32611),
                transform=from_bounds(*_DEFAULT_BOUNDS, width, height),
                dtype=stored.dtype,
                nodata=nodata,
            ) as dst,
        ):
            dst.write(stored)
            dst.scales = scales
            dst.offsets = offsets
            dst.update_tags(1, **(band_1_tags or {}))
            if mask is not None:
                dst.write_mask(mask)

        ds = _build_dataset(tif, bands_spec, DOMAIN_CRS, DOMAIN_GDF)
        zarr_path = str(tmp_path / "grid.zarr")
        save_zarr(zarr_path, ds, chunk_shape=(512, 512))
        return load_zarr(zarr_path)

    @pytest.mark.parametrize(
        "values,scale,offset,nodata",
        [
            ([0.0, 0.5, 1.234], 0.001, 0.0, -32768),
            ([0.0, 0.5, 1.234], 0.001, 5.0, -32768),
            ([0.0, 0.5, 1.234], 0.001, 5.0, 0),  # 0 is nodata and a real value
            ([0.0, 2.0, 4.0], 1.0, 5.0, -32768),
        ],
    )
    def test_real_values_are_stored(self, tmp_path, values, scale, offset, nodata):
        real = np.resize(values, (1, 20, 40)).astype(np.float32)
        stored = np.round((real - offset) / scale).astype(np.int16)
        stored[0, 0, 0] = nodata

        out = self._build_and_load(
            tmp_path,
            stored,
            scales=(scale,),
            offsets=(offset,),
            nodata=nodata,
            bands_spec=[{"key": "fuel_load.1hr", "unit": "kg/m**2"}],
        )

        band = out["fuel_load.1hr"]
        real[0, 0, 0] = np.nan
        np.testing.assert_array_equal(band.values, real[0])
        # A reader that decodes by default (LeafLux) must not scale again.
        decoded = xr.decode_cf(out)["fuel_load.1hr"]
        np.testing.assert_array_equal(decoded.values, real[0])
        assert np.isnan(band.rio.nodata)
        assert band.dtype == np.float32
        assert band.attrs["units"] == "kg/m**2"
        assert out.rio.crs.to_epsg() == 32611

    def test_each_band_uses_its_own_scale_and_offset(self, tmp_path):
        """An unpacked band in the same file keeps its integer codes."""
        real = np.resize([0.0, 0.5, 1.25], (20, 40))
        codes = np.full((20, 40), 101)
        stored = np.stack([codes, real / 0.001, (real - 5) / 0.01])

        out = self._build_and_load(
            tmp_path,
            np.round(stored).astype(np.int16),
            scales=(1.0, 0.001, 0.01),
            offsets=(0.0, 0.0, 5.0),
            nodata=-32768,
            bands_spec=[
                {"key": "fbfm", "unit": None},
                {"key": "fuel_load.1hr", "unit": "kg/m**2"},
                {"key": "fuel_load.10hr", "unit": "kg/m**2"},
            ],
        )

        assert out["fbfm"].dtype == np.int16
        assert (out["fbfm"] == 101).all()
        assert out["fbfm"].rio.nodata == -32768
        for key in ("fuel_load.1hr", "fuel_load.10hr"):
            np.testing.assert_allclose(out[key].values, real, atol=1e-6)
        for band in out.data_vars.values():
            assert not {"scales", "offsets"} & band.attrs.keys()

    @pytest.mark.parametrize(
        "scales,offsets",
        [
            ((0.001, 0.01), (5.0, 5.0)),
            ((0.001, 0.001), (0.0, 5.0)),
        ],
    )
    def test_only_scales_or_only_offsets_differ(self, tmp_path, scales, offsets):
        real = np.resize([0.0, 0.5, 1.25], (20, 40))
        stored = np.stack([(real - o) / s for s, o in zip(scales, offsets)])

        out = self._build_and_load(
            tmp_path,
            np.round(stored).astype(np.int16),
            scales=scales,
            offsets=offsets,
            nodata=-32768,
            bands_spec=[
                {"key": "fuel_load.1hr", "unit": "kg/m**2"},
                {"key": "fuel_load.10hr", "unit": "kg/m**2"},
            ],
        )

        for band in out.data_vars.values():
            np.testing.assert_allclose(band.values, real, atol=1e-6)

    def test_band_1_scale_tags_do_not_reach_an_unpacked_band(self, tmp_path):
        """GDAL writes these tags when it converts a packed netCDF.

        rioxarray copies band 1's tags to every band.
        """
        out = self._build_and_load(
            tmp_path,
            np.stack([np.full((20, 40), 500), np.full((20, 40), 101)]).astype(np.int16),
            scales=(0.001, 1.0),
            offsets=(5.0, 0.0),
            nodata=-32768,
            bands_spec=[
                {"key": "fuel_load.1hr", "unit": "kg/m**2"},
                {"key": "fbfm", "unit": None},
            ],
            band_1_tags={"scale_factor": "0.001", "add_offset": "5"},
        )

        decoded = xr.decode_cf(out)
        assert (decoded["fbfm"] == 101).all()
        np.testing.assert_allclose(decoded["fuel_load.1hr"].values, 5.5)

    def test_unpacked_band_keeps_dtype_and_nodata(self, tmp_path):
        stored = np.full((1, 20, 40), 101, dtype=np.int16)
        stored[0, 0, 0] = -9999

        out = self._build_and_load(
            tmp_path,
            stored,
            scales=(1.0,),
            offsets=(0.0,),
            nodata=-9999,
            bands_spec=[{"key": "fbfm", "unit": None}],
        )

        assert out["fbfm"].dtype == np.int16
        assert out["fbfm"].rio.nodata == -9999
        np.testing.assert_array_equal(out["fbfm"].values, stored[0])

    @pytest.mark.parametrize(
        "scale,nodata,expected",
        [
            (2.0, -9999, [0, 200, 6, np.nan]),
            (1000.0, None, [0, 100000, 3000, -9999000]),
        ],
    )
    def test_whole_number_scale(self, tmp_path, scale, nodata, expected):
        """The real values can be too large for the band's integer type."""
        stored = np.resize(np.array([0, 100, 3, -9999], dtype=np.int16), (1, 20, 40))

        out = self._build_and_load(
            tmp_path,
            stored,
            scales=(scale,),
            offsets=(0.0,),
            nodata=nodata,
            bands_spec=[{"key": "elevation", "unit": "m"}],
        )["elevation"]

        np.testing.assert_array_equal(out.values, np.resize(expected, (20, 40)))
        assert out.dtype == np.float32
        assert np.isnan(out.rio.nodata)

    @pytest.mark.parametrize("nodata", [-1, None])
    def test_int64_codes_are_stored_exactly(self, tmp_path, nodata):
        """A float64 holds neither 2**53 + 1 nor the largest int64."""
        codes = [188784045020004, 2**53 + 1, INT64_MAX]
        stored = np.resize(np.array(codes), (1, 20, 40))
        stored[0, 0, 0] = 5 if nodata is None else nodata

        out = self._build_and_load(
            tmp_path,
            stored,
            scales=(1.0,),
            offsets=(0.0,),
            nodata=nodata,
            bands_spec=[{"key": "plt_cn", "unit": None}],
        )["plt_cn"]

        assert out.dtype == np.int64
        assert out.rio.nodata == nodata
        np.testing.assert_array_equal(out.values, stored[0])

    def test_text_tags_are_ignored(self, tmp_path):
        """GDAL copies a netCDF band's attributes to tags, which are always text."""
        stored = np.resize(np.array([101, 204, 255], dtype=np.uint8), (1, 20, 40))

        out = self._build_and_load(
            tmp_path,
            stored,
            scales=(1.0,),
            offsets=(0.0,),
            nodata=255,
            bands_spec=[{"key": "fbfm", "unit": None}],
            band_1_tags={"missing_value": "none", "_Unsigned": "true", "scales": "a"},
        )["fbfm"]

        assert out.dtype == np.uint8
        assert out.rio.nodata == 255
        np.testing.assert_array_equal(out.values, stored[0])

    @pytest.mark.parametrize(
        "dtype,scale,nodata,expected",
        [
            (np.float32, 1.0, None, [101, 204, np.nan]),
            (np.float32, 1.0, 204, [101, np.nan, np.nan]),
            (np.int16, 1.0, None, [101, 204, np.nan]),
            (np.int16, 0.5, None, [50.5, 102, np.nan]),
        ],
    )
    def test_internal_mask(self, tmp_path, dtype, scale, nodata, expected):
        """No cell value marks a cell that only the mask band hides."""
        stored = np.resize(np.array([101, 204, 91], dtype=dtype), (1, 20, 40))

        out = self._build_and_load(
            tmp_path,
            stored,
            scales=(scale,),
            offsets=(0.0,),
            nodata=nodata,
            bands_spec=[{"key": "fbfm", "unit": None}],
            mask=(stored[0] != 91) & (stored[0] != nodata),
        )["fbfm"]

        real = out.where(out != out.rio.nodata)
        np.testing.assert_array_equal(real.values, np.resize(expected, (20, 40)))
