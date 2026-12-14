"""
Tests for the generate handler.
"""

from unittest.mock import MagicMock, patch
from warnings import warn

import geopandas as gpd
import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from griddle.handlers.generate import generate_from_specs
from pyproj import CRS
from shapely.geometry import box

from lib.errors import ProcessingError


@pytest.fixture
def domain():
    """A small domain in UTM (EPSG:32611), 100 m wide and 200 m tall."""
    geom = box(300000, 4100000, 300100, 4100200)
    return gpd.GeoDataFrame(geometry=[geom], crs="EPSG:32611")


def constant_band(key, value):
    return {"key": key, "distribution": {"type": "constant", "value": value}}


class TestConstantBands:
    """Constant bands are filled by griddle, never sent to core."""

    def test_returns_dataset_and_no_warnings(self, domain):
        bands = [constant_band("fuel_moisture.1hr", 8)]

        result, warnings = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert isinstance(result, xr.Dataset)
        assert warnings == []

    def test_core_not_called_when_all_bands_constant(self, domain):
        bands = [constant_band("fuel_moisture.1hr", 8)]

        with patch("griddle.handlers.generate.build_distribution_grids") as core:
            generate_from_specs(domain, bands, 10.0, MagicMock())

        core.assert_not_called()

    def test_variables_follow_band_order(self, domain):
        bands = [
            constant_band("fuel_moisture.10hr", 9),
            constant_band("fuel_depth", 0.3),
            constant_band("fuel_moisture.1hr", 8),
        ]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert list(result.data_vars) == [
            "fuel_moisture.10hr",
            "fuel_depth",
            "fuel_moisture.1hr",
        ]

    def test_every_cell_holds_the_value(self, domain):
        bands = [constant_band("fuel_depth", 0.3)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        np.testing.assert_allclose(result["fuel_depth"].values, 0.3, rtol=1e-6)

    def test_int_value_is_int32_with_int_nodata(self, domain):
        bands = [constant_band("fuel_moisture.1hr", 8)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert result["fuel_moisture.1hr"].dtype == np.int32
        assert result["fuel_moisture.1hr"].rio.nodata == np.iinfo(np.int32).max

    def test_float_value_is_float32_with_nan_nodata(self, domain):
        bands = [constant_band("fuel_depth", 0.3)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert result["fuel_depth"].dtype == np.float32
        assert np.isnan(result["fuel_depth"].rio.nodata)


class TestGridLayout:
    """Shape, CRS and transform come from the domain and resolution."""

    def test_shape_matches_domain_and_resolution(self, domain):
        bands = [constant_band("fuel_depth", 0.3)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        # 100 m x 200 m at 10 m cells
        assert result.rio.width == 10
        assert result.rio.height == 20

    def test_crs_matches_domain(self, domain):
        bands = [constant_band("fuel_depth", 0.3)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert result.rio.crs == CRS.from_epsg(32611)

    def test_transform_has_the_resolution(self, domain):
        bands = [constant_band("fuel_depth", 0.3)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        transform = result["fuel_depth"].rio.transform()
        assert abs(transform.a) == pytest.approx(10.0)
        assert abs(transform.e) == pytest.approx(10.0)

    def test_reports_progress(self, domain):
        bands = [constant_band("fuel_depth", 0.3)]
        progress = MagicMock()

        generate_from_specs(domain, bands, 10.0, progress)

        assert progress.call_count >= 2


def uniform_band(key, low, high, **settings):
    return {
        "key": key,
        "distribution": {"type": "uniform", "low": low, "high": high},
        **settings,
    }


class TestSampledBands:
    """Sampled bands get their values from core."""

    def test_is_float32_with_nan_nodata(self, domain):
        bands = [uniform_band("fuel_depth", 0.2, 0.4)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert result["fuel_depth"].dtype == np.float32
        assert np.isnan(result["fuel_depth"].rio.nodata)

    def test_has_the_grid_shape(self, domain):
        bands = [uniform_band("fuel_depth", 0.2, 0.4)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert result["fuel_depth"].shape == (20, 10)

    def test_values_stay_within_the_distribution(self, domain):
        bands = [uniform_band("fuel_depth", 2.0, 3.0)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert result["fuel_depth"].min() >= 2.0
        assert result["fuel_depth"].max() <= 3.0

    def test_mixed_bands_keep_the_listed_order(self, domain):
        bands = [
            uniform_band("fuel_depth", 0.2, 0.4),
            constant_band("fuel_moisture.1hr", 8),
            uniform_band("fuel_load.1hr", 0.1, 0.5),
        ]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert list(result.data_vars) == [
            "fuel_depth",
            "fuel_moisture.1hr",
            "fuel_load.1hr",
        ]

    def test_same_seed_gives_the_same_grid(self, domain):
        bands = [uniform_band("fuel_depth", 0.2, 0.4, patch_size=30)]

        first, _ = generate_from_specs(domain, bands, 10.0, MagicMock(), seed=42)
        second, _ = generate_from_specs(domain, bands, 10.0, MagicMock(), seed=42)

        np.testing.assert_array_equal(
            first["fuel_depth"].values, second["fuel_depth"].values
        )

    def test_different_seed_gives_a_different_grid(self, domain):
        bands = [uniform_band("fuel_depth", 0.2, 0.4, patch_size=30)]

        first, _ = generate_from_specs(domain, bands, 10.0, MagicMock(), seed=1)
        second, _ = generate_from_specs(domain, bands, 10.0, MagicMock(), seed=2)

        assert not np.array_equal(
            first["fuel_depth"].values, second["fuel_depth"].values
        )


class TestCoreCall:
    """What griddle sends to core, with core faked."""

    @pytest.fixture
    def core(self):
        """Fake core that returns a grid of ones for each band it is given."""

        def fake(shape, resolution, bands, correlations=None, seed=None):
            return {key: np.ones(shape, dtype=np.float32) for key in bands}

        with patch(
            "griddle.handlers.generate.build_distribution_grids", side_effect=fake
        ) as mock:
            yield mock

    def test_sends_shape_resolution_correlations_and_seed(self, domain, core):
        bands = [uniform_band("a", 0, 1), uniform_band("b", 0, 1)]
        correlations = [{"bands": ["a", "b"], "coefficient": 0.5}]

        generate_from_specs(
            domain, bands, 10.0, MagicMock(), correlations=correlations, seed=42
        )

        args, kwargs = core.call_args
        assert args[0] == (20, 10)
        assert args[1] == 10.0
        assert kwargs == {"correlations": correlations, "seed": 42}

    def test_sends_bands_keyed_without_the_key_setting(self, domain, core):
        bands = [uniform_band("a", 0, 1, patch_size=20, speckle=0.1)]

        generate_from_specs(domain, bands, 10.0, MagicMock())

        assert core.call_args.args[2] == {
            "a": {
                "distribution": {"type": "uniform", "low": 0, "high": 1},
                "patch_size": 20,
                "speckle": 0.1,
            }
        }

    def test_absent_settings_stay_absent(self, domain, core):
        bands = [uniform_band("a", 0, 1)]

        generate_from_specs(domain, bands, 10.0, MagicMock())

        assert set(core.call_args.args[2]["a"]) == {"distribution"}

    def test_null_settings_are_dropped(self, domain, core):
        bands = [uniform_band("a", 0, 1, patch_size=None, speckle=None)]

        generate_from_specs(domain, bands, 10.0, MagicMock())

        assert set(core.call_args.args[2]["a"]) == {"distribution"}

    def test_constant_bands_are_not_sent(self, domain, core):
        bands = [uniform_band("a", 0, 1), constant_band("c", 8)]

        generate_from_specs(domain, bands, 10.0, MagicMock())

        assert list(core.call_args.args[2]) == ["a"]

    def test_dataset_holds_the_grids_core_returned(self, domain, core):
        bands = [uniform_band("a", 0, 1)]

        result, _ = generate_from_specs(domain, bands, 10.0, MagicMock())

        np.testing.assert_array_equal(result["a"].values, np.ones((20, 10)))


class TestCoreFailures:
    """A ValueError from core fails the grid with a ProcessingError."""

    def test_core_message_is_kept(self, domain):
        bands = [uniform_band("a", 0, 1)]

        with patch(
            "griddle.handlers.generate.build_distribution_grids",
            side_effect=ValueError("boom"),
        ):
            with pytest.raises(ProcessingError) as error:
                generate_from_specs(domain, bands, 10.0, MagicMock())

        assert error.value.code == "INVALID_GENERATE_GRID"
        assert error.value.message == "boom"

    def test_invalid_distribution_fails(self, domain):
        bands = [uniform_band("a", 3, 1)]

        with pytest.raises(ProcessingError) as error:
            generate_from_specs(domain, bands, 10.0, MagicMock())

        assert error.value.code == "INVALID_GENERATE_GRID"

    def test_correlation_naming_a_constant_band_fails(self, domain):
        bands = [uniform_band("a", 0, 1), constant_band("c", 8)]
        correlations = [{"bands": ["a", "c"], "coefficient": 0.5}]

        with pytest.raises(ProcessingError) as error:
            generate_from_specs(
                domain, bands, 10.0, MagicMock(), correlations=correlations
            )

        assert "unknown band" in error.value.message


class TestCoreWarnings:
    """Warnings raised by core come back with the dataset."""

    @staticmethod
    def core_that_warns(*warnings_to_raise):
        def fake(shape, resolution, bands, correlations=None, seed=None):
            for message, category in warnings_to_raise:
                warn(message, category)
            return {key: np.ones(shape, dtype=np.float32) for key in bands}

        return patch(
            "griddle.handlers.generate.build_distribution_grids", side_effect=fake
        )

    def test_warning_messages_are_returned(self, domain):
        bands = [uniform_band("a", 0, 1)]

        with self.core_that_warns(("drifted", UserWarning)):
            _, warnings = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert warnings == ["drifted"]

    def test_repeated_warning_is_returned_each_time(self, domain):
        bands = [uniform_band("a", 0, 1)]

        with self.core_that_warns(("drifted", UserWarning)):
            generate_from_specs(domain, bands, 10.0, MagicMock())
            _, warnings = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert warnings == ["drifted"]

    def test_other_warning_kinds_are_not_returned(self, domain):
        bands = [uniform_band("a", 0, 1)]

        with self.core_that_warns(("old api", DeprecationWarning)):
            _, warnings = generate_from_specs(domain, bands, 10.0, MagicMock())

        assert warnings == []
