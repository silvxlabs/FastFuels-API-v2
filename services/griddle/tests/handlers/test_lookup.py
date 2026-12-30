"""
Tests for the FBFM40 lookup handler.

Tests cover:
- SB40 table loading and completeness
- Imperial-to-metric unit conversions with spot-checks
- Single and multi-band lookups with mock source grids
- Non-burnable and out-of-range code handling
- Spatial metadata propagation
- Missing cells in codes stored as integers and as floats
"""

from functools import partial
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pint
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from griddle.handlers.lookup import (
    FBFM13_BAND_KEY_TO_COLUMN,
    FBFM40_BAND_KEY_TO_COLUMN,
    FBFM40_TABLE_COLUMNS,
    FCCS_BAND_KEY_TO_COLUMN,
    FCCS_QUANTITY_COLUMNS,
    UNIT_CONVERSIONS,
    _convert_to_metric,
    _cure_sb40_table,
    _get_conversion_key,
    _load_fbfm13_table,
    _load_fccs_table,
    _load_sb40_dynamic,
    _load_sb40_table,
    fbfm13_lookup,
    fbfm40_lookup,
    fccs_lookup,
)

from lib.errors import ProcessingError
from lib.zarr_utils import load_zarr, save_zarr

ALL_FBFM13_KEYS = [91, 92, 93, 98, 99] + list(range(1, 14))

# Anderson (1982) GTR INT-122 Table 1 (loads t/ac, depth ft), with SAVR (1/ft)
# from Albini (1976) GTR INT-30 Table 7. Anderson's printed Table 1 drops the decimal
# point on model 9's 10-hr load ("41"); Albini gives 0.019 lb/ft**2 = 0.41 t/ac, and
# Anderson's model 9 description gives a < 3-inch total of 3.5 t/ac (2.92 + 0.41 + 0.15).
# None = no live fuel in the source; the CSV carries BEHAVE's filler SAVR there
# (see TestNoLoadSavrFillers).
ANDERSON_13_REFERENCE = {
    key: dict(
        zip(
            [
                "fuel_load_1hr",
                "fuel_load_10hr",
                "fuel_load_100hr",
                "fuel_load_live_foliage",
                "savr_1hr",
                "savr_live_foliage",
                "fuel_depth",
            ],
            values,
        )
    )
    for key, values in {
        1: (0.74, 0.00, 0.00, 0.00, 3500, None, 1.0),
        2: (2.00, 1.00, 0.50, 0.50, 3000, 1500, 1.0),
        3: (3.01, 0.00, 0.00, 0.00, 1500, None, 2.5),
        4: (5.01, 4.01, 2.00, 5.01, 2000, 1500, 6.0),
        5: (1.00, 0.50, 0.00, 2.00, 2000, 1500, 2.0),
        6: (1.50, 2.50, 2.00, 0.00, 1750, None, 2.5),
        7: (1.13, 1.87, 1.50, 0.37, 1750, 1550, 2.5),
        8: (1.50, 1.00, 2.50, 0.00, 2000, None, 0.2),
        9: (2.92, 0.41, 0.15, 0.00, 2500, None, 0.2),
        10: (3.01, 2.00, 5.01, 2.00, 2000, 1500, 1.0),
        11: (1.50, 4.51, 5.51, 0.00, 1500, None, 1.0),
        12: (4.01, 14.03, 16.53, 0.00, 1500, None, 2.3),
        13: (7.01, 23.04, 28.05, 0.00, 1500, None, 3.0),
    }.items()
}

ALL_FBFM40_KEYS = [
    91,
    92,
    93,
    98,
    99,  # NB
    101,
    102,
    103,
    104,
    105,
    106,
    107,
    108,
    109,  # GR
    121,
    122,
    123,
    124,  # GS
    141,
    142,
    143,
    144,
    145,
    146,
    147,
    148,
    149,  # SH
    161,
    162,
    163,
    164,
    165,  # TU
    181,
    182,
    183,
    184,
    185,
    186,
    187,
    188,
    189,  # TL
    201,
    202,
    203,
    204,  # SB
]

FBFM13_BAND_KEYS = list(FBFM13_BAND_KEY_TO_COLUMN.keys())
FBFM40_BAND_KEYS = list(FBFM40_BAND_KEY_TO_COLUMN.keys())
# Bands read straight from the SB40 table (no herbaceous curing applied).
FBFM40_TABLE_BAND_KEYS = [
    k for k, col in FBFM40_BAND_KEY_TO_COLUMN.items() if col in FBFM40_TABLE_COLUMNS
]
FCCS_BAND_KEYS = list(FCCS_BAND_KEY_TO_COLUMN.keys())

ureg = pint.UnitRegistry()
Q_ = ureg.Quantity


def _make_fccs_df(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal fake FCCS parameter table for mocking pd.read_parquet."""
    return pd.DataFrame(rows)


class TestFbfm13TableLoading:
    """Tests for FBFM13 CSV loading."""

    def test_table_loads_all_18_models(self):
        """FBFM13 table has all 18 fuel models (5 NB + 13 Anderson models)."""
        table = _load_fbfm13_table()
        for key in range(1, 14):
            assert (
                table["fuel_load_1hr"][key] > 0 or table["fuel_load_10hr"][key] > 0
            ), f"Burnable model {key} should have some fuel load"

    def test_table_has_all_columns(self):
        """Table contains all expected quantity columns."""
        table = _load_fbfm13_table()
        expected_columns = list(FBFM13_BAND_KEY_TO_COLUMN.values())
        for col in expected_columns:
            assert col in table, f"Missing column: {col}"

    def test_nb_models_are_zeros(self):
        """Non-burnable models (91/92/93/98/99) have all zero values."""
        table = _load_fbfm13_table()
        nb_keys = [91, 92, 93, 98, 99]
        for key in nb_keys:
            for col in table:
                assert table[col][key] == 0.0, (
                    f"NB model {key} should have zero for {col}, got {table[col][key]}"
                )

    def test_model1_values_match_source(self):
        """Model 1 (short grass) values match fbfm13_lookup.csv."""
        table = _load_fbfm13_table()
        assert table["fuel_load_1hr"][1] == pytest.approx(0.74)
        assert table["fuel_load_10hr"][1] == pytest.approx(0.0)
        assert table["fuel_load_100hr"][1] == pytest.approx(0.0)
        assert table["fuel_load_live_foliage"][1] == pytest.approx(0.0)
        assert table["savr_1hr"][1] == pytest.approx(3500)
        assert table["savr_10hr"][1] == pytest.approx(109)
        assert table["savr_100hr"][1] == pytest.approx(30)
        assert table["savr_live_foliage"][1] == pytest.approx(1500)
        assert table["fuel_depth"][1] == pytest.approx(1.0)

    def test_model2_values_match_source(self):
        """Model 2 (has a live-herb component) values match fbfm13_lookup.csv."""
        table = _load_fbfm13_table()
        assert table["fuel_load_1hr"][2] == pytest.approx(2.00)
        assert table["fuel_load_10hr"][2] == pytest.approx(1.00)
        assert table["fuel_load_100hr"][2] == pytest.approx(0.50)
        assert table["fuel_load_live_foliage"][2] == pytest.approx(0.50)
        assert table["savr_live_foliage"][2] == pytest.approx(1500)
        assert table["fuel_depth"][2] == pytest.approx(1.0)

    @pytest.mark.parametrize("key", sorted(ANDERSON_13_REFERENCE))
    def test_burnable_models_match_anderson_1982(self, key):
        """Burnable model parameters match Anderson (1982) Table 1 / Albini (1976) Table 7."""
        table = _load_fbfm13_table()
        for column, expected in ANDERSON_13_REFERENCE[key].items():
            if expected is None:
                continue
            assert table[column][key] == pytest.approx(expected), (
                f"Model {key} {column}: expected {expected}, got {table[column][key]}"
            )

    def test_savr_10hr_constant_109(self):
        """All burnable models have savr_10hr = 109 1/ft."""
        table = _load_fbfm13_table()
        for key in range(1, 14):
            assert table["savr_10hr"][key] == pytest.approx(109), (
                f"Model {key} savr_10hr should be 109, got {table['savr_10hr'][key]}"
            )

    def test_savr_100hr_constant_30(self):
        """All burnable models have savr_100hr = 30 1/ft."""
        table = _load_fbfm13_table()
        for key in range(1, 14):
            assert table["savr_100hr"][key] == pytest.approx(30), (
                f"Model {key} savr_100hr should be 30, got {table['savr_100hr'][key]}"
            )


class TestNoLoadSavrFillers:
    """Live classes a model carries no load in use BEHAVE's SAVR, not 9999.

    Scott & Burgan (2005) Table 7 prints 9999 1/ft where a class has no load,
    which the lookup converted to a real-looking ~32,805 1/m (#635). BEHAVE
    (firelab/behave src/behave/fuelModels.cpp) fills those cells with 1500
    (GR live woody, all FBFM13), 1800 (live herb) and 1600 (TL/SB live woody).
    """

    SB40_FILLERS = {
        "savr_live_herb": (
            [142, 143, 145, 146, 147, 148, 162, 164, 165]
            + list(range(181, 190))
            + [201, 202, 203, 204],
            1800,
        ),
        "savr_live_woody_gr": (list(range(101, 110)), 1500),
        "savr_live_woody_tl_sb": (
            [181, 182, 183, 184, 186, 187, 188, 201, 202, 203, 204],
            1600,
        ),
    }

    def test_no_table_carries_9999(self):
        for table in (_load_sb40_table(), _load_fbfm13_table()):
            for col, values in table.items():
                assert not np.any(values == 9999), f"{col} carries 9999"

    def test_sb40_fillers_match_behave(self):
        table = _load_sb40_table()
        for name, (keys, expected) in self.SB40_FILLERS.items():
            col = "savr_live_herb" if "herb" in name else "savr_live_woody"
            load_col = col.replace("savr", "fuel_load")
            for key in keys:
                assert table[load_col][key] == 0, f"{key} {load_col} not 0"
                assert table[col][key] == pytest.approx(expected), f"{key} {col}"

    def test_fbfm13_fillers_match_behave(self):
        table = _load_fbfm13_table()
        for key in [1, 3, 6, 8, 9, 11, 12, 13]:
            assert table["fuel_load_live_foliage"][key] == 0
            assert table["savr_live_foliage"][key] == pytest.approx(1500)


class TestSb40TableLoading:
    """Tests for SB40 CSV loading."""

    def test_table_loads_all_46_models(self):
        """SB40 table has all 46 fuel models (5 NB + 41 burnable)."""
        table = _load_sb40_table()
        # Check that non-zero values exist for burnable models
        for key in ALL_FBFM40_KEYS[5:]:  # Skip NB models
            assert (
                table["fuel_load_1hr"][key] > 0 or table["fuel_load_10hr"][key] > 0
            ), f"Burnable model {key} should have some fuel load"

    def test_table_has_all_columns(self):
        """Table contains every column read from the SB40 CSV."""
        table = _load_sb40_table()
        for col in FBFM40_TABLE_COLUMNS:
            assert col in table, f"Missing column: {col}"

    def test_nb_models_are_zeros(self):
        """Non-burnable models (NB1-NB9) have all zero values."""
        table = _load_sb40_table()
        nb_keys = [91, 92, 93, 98, 99]
        for key in nb_keys:
            for col in table:
                assert table[col][key] == 0.0, (
                    f"NB model {key} should have zero for {col}, got {table[col][key]}"
                )

    def test_gr1_values_match_sb40(self):
        """GR1 (key=101) values match Scott-Burgan 40 reference for all 11 columns."""
        table = _load_sb40_table()
        assert table["fuel_load_1hr"][101] == pytest.approx(0.10)
        assert table["fuel_load_10hr"][101] == pytest.approx(0.0)
        assert table["fuel_load_100hr"][101] == pytest.approx(0.0)
        assert table["fuel_load_live_herb"][101] == pytest.approx(0.30)
        assert table["fuel_load_live_woody"][101] == pytest.approx(0.0)
        assert table["savr_1hr"][101] == pytest.approx(2200)
        assert table["savr_10hr"][101] == pytest.approx(109)
        assert table["savr_100hr"][101] == pytest.approx(30)
        assert table["savr_live_herb"][101] == pytest.approx(2000)
        assert table["savr_live_woody"][101] == pytest.approx(1500)
        assert table["fuel_depth"][101] == pytest.approx(0.4)

    def test_savr_10hr_constant_109(self):
        """All burnable models have savr_10hr = 109 1/ft."""
        table = _load_sb40_table()
        burnable_keys = (
            list(range(101, 110))
            + list(range(121, 125))
            + list(range(141, 150))
            + list(range(161, 166))
            + list(range(181, 190))
            + list(range(201, 205))
        )
        for key in burnable_keys:
            assert table["savr_10hr"][key] == pytest.approx(109), (
                f"Model {key} savr_10hr should be 109, got {table['savr_10hr'][key]}"
            )

    def test_savr_100hr_constant_30(self):
        """All burnable models have savr_100hr = 30 1/ft."""
        table = _load_sb40_table()
        burnable_keys = (
            list(range(101, 110))
            + list(range(121, 125))
            + list(range(141, 150))
            + list(range(161, 166))
            + list(range(181, 190))
            + list(range(201, 205))
        )
        for key in burnable_keys:
            assert table["savr_100hr"][key] == pytest.approx(30), (
                f"Model {key} savr_100hr should be 30, got {table['savr_100hr'][key]}"
            )


class TestFccsTableLoading:
    """Tests for FCCS parameter table loading."""

    @patch("griddle.handlers.lookup.pd.read_parquet")
    def test_table_has_all_columns(self, mock_read_parquet):
        """Table contains all expected quantity columns."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        table = _load_fccs_table()
        expected_columns = list(FCCS_BAND_KEY_TO_COLUMN.values())
        for col in expected_columns:
            assert col in table, f"Missing column: {col}"

    @patch("griddle.handlers.lookup.pd.read_parquet")
    def test_codes_are_sorted(self, mock_read_parquet):
        """Codes array is sorted ascending, required for searchsorted."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 5, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
                {"fccs_id": 3, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        table = _load_fccs_table()
        codes = table["codes"]
        assert np.all(codes[:-1] <= codes[1:])

    @patch("griddle.handlers.lookup.pd.read_parquet")
    def test_bare_ground_is_zero(self, mock_read_parquet):
        """FCCS code 0 (Bare Ground) has zero for every quantity column."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
                {"fccs_id": 1, **{col: 1.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        table = _load_fccs_table()
        idx = np.searchsorted(table["codes"], 0)
        assert table["codes"][idx] == 0
        for col in FCCS_QUANTITY_COLUMNS:
            assert table[col][idx] == pytest.approx(0.0)

    @patch("griddle.handlers.lookup.pd.read_parquet")
    def test_base_codes_include_bare_ground(self, mock_read_parquet):
        """base_codes always includes 0, even though 0 // 10000 == 0 anyway."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        table = _load_fccs_table()
        assert 0 in table["base_codes"]

    @patch("griddle.handlers.lookup.pd.read_parquet")
    def test_valid_codes_matches_table_size(self, mock_read_parquet):
        """table['codes'] has exactly one entry per input row."""
        rows = [
            {"fccs_id": i, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}}
            for i in range(5)
        ]
        mock_read_parquet.return_value = _make_fccs_df(rows)
        table = _load_fccs_table()
        assert len(table["codes"]) == len(rows)

    @patch("griddle.handlers.lookup.pd.read_parquet")
    def test_known_gap_code_not_in_table(self, mock_read_parquet):
        """A code with a valid base but no matching row isn't in codes,
        but its base is still in base_codes."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                # 1700111 // 10_000 == 170, giving base_codes = {0, 170}
                {"fccs_id": 1_700_111, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        table = _load_fccs_table()
        assert 1_700_211 not in table["codes"]
        assert (1_700_211 // 10_000) in table["base_codes"]


class TestUnitConversion:
    """Tests for imperial-to-metric unit conversion."""

    def test_fuel_load_conversion(self):
        """Fuel load: tons/acre → kg/m**2."""
        # GR1: 0.10 t/ac
        imperial = np.array([0.10])
        metric = _convert_to_metric(imperial, "fuel_load_1hr")
        expected = Q_(0.10, "short_ton / acre").to("kg / m**2").magnitude
        assert metric[0] == pytest.approx(expected, rel=1e-6)

    def test_savr_conversion(self):
        """SAVR: 1/ft → 1/m."""
        imperial = np.array([2200.0])
        metric = _convert_to_metric(imperial, "savr_1hr")
        expected = Q_(2200.0, "1 / ft").to("1 / m").magnitude
        assert metric[0] == pytest.approx(expected, rel=1e-6)

    def test_fuel_depth_conversion(self):
        """Fuel depth: ft → m."""
        imperial = np.array([0.4])
        metric = _convert_to_metric(imperial, "fuel_depth")
        expected = Q_(0.4, "ft").to("m").magnitude
        assert metric[0] == pytest.approx(expected, rel=1e-6)

    def test_duff_depth_conversion(self):
        """Duff depth: in → m."""
        imperial = np.array([2.0])
        metric = _convert_to_metric(imperial, "duff_depth")
        expected = Q_(2.0, "in").to("m").magnitude
        assert metric[0] == pytest.approx(expected, rel=1e-6)


def _make_mock_source_ds(
    fbfm_codes, y_coords=None, x_coords=None, crs="EPSG:32610", var_name="fbfm"
):
    """Create a mock xarray Dataset that mimics load_zarr output."""
    if y_coords is None:
        y_coords = np.arange(fbfm_codes.shape[0], dtype=np.float64) * 30.0
    if x_coords is None:
        x_coords = np.arange(fbfm_codes.shape[1], dtype=np.float64) * 30.0

    da = xr.DataArray(
        data=fbfm_codes.astype(np.int32),
        dims=("y", "x"),
        coords={"y": y_coords, "x": x_coords},
    )
    da = da.rio.write_crs(crs)
    da = da.rio.write_transform()
    ds = da.to_dataset(name=var_name)
    return ds


class TestFbfm13Lookup:
    """Tests for the fbfm13_lookup function."""

    @patch("griddle.handlers.lookup.load_zarr")
    def test_nodata_cells_pass_through_as_nan(self, mock_load_zarr):
        """Nodata cells become NaN in every output band, real codes are looked up."""
        codes = np.array([[1, 2], [3, 32767]], dtype=np.int16)
        ds = _make_mock_source_ds(codes, var_name="fbfm13")
        ds["fbfm13"] = ds["fbfm13"].rio.write_nodata(32767)
        mock_load_zarr.return_value = ds

        result = fbfm13_lookup("g", [{"key": "fuel_load.1hr"}], MagicMock())

        vals = result["fuel_load.1hr"].values
        assert np.isnan(vals[1, 1])
        assert not np.isnan(vals[0, 0])
        assert np.isnan(result["fuel_load.1hr"].rio.nodata)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_returns_dataset(self, mock_load_zarr):
        """Returns a Dataset, not a DataArray."""
        codes = np.array([[1, 2]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fbfm13")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}, {"key": "fuel_depth"}]
        result = fbfm13_lookup("test-grid-id", bands, progress)

        assert isinstance(result, xr.Dataset)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_dataset_variables_match_band_keys(self, mock_load_zarr):
        """Each band key becomes a named variable in the Dataset."""
        codes = np.array([[1, 2]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fbfm13")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}, {"key": "fuel_depth"}]
        result = fbfm13_lookup("test-grid-id", bands, progress)

        assert set(result.data_vars) == {"fuel_load.1hr", "fuel_depth"}
        for var in result.data_vars:
            assert result[var].dims == ("y", "x")

    @patch("griddle.handlers.lookup.load_zarr")
    def test_all_codes_all_bands(self, mock_load_zarr):
        """Every FBFM13 code produces the correct metric value for every band."""
        table = _load_fbfm13_table()
        codes = np.array([ALL_FBFM13_KEYS])  # shape (1, 18)
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fbfm13")
        progress = MagicMock()

        bands = [{"key": k} for k in FBFM13_BAND_KEYS]
        result = fbfm13_lookup("test-grid-id", bands, progress)

        assert isinstance(result, xr.Dataset)
        assert set(result.data_vars) == set(FBFM13_BAND_KEYS)

        for band_key in FBFM13_BAND_KEYS:
            column = FBFM13_BAND_KEY_TO_COLUMN[band_key]
            conv_key = _get_conversion_key(column)
            src_unit, dst_unit = UNIT_CONVERSIONS[conv_key]

            for col_idx, fbfm_key in enumerate(ALL_FBFM13_KEYS):
                imperial_val = table[column][fbfm_key]

                if src_unit is None:
                    expected = imperial_val
                else:
                    expected = Q_(imperial_val, src_unit).to(dst_unit).magnitude

                actual = result[band_key].values[0, col_idx]
                assert actual == pytest.approx(expected, rel=1e-6, abs=1e-12), (
                    f"Mismatch for code {fbfm_key}, band {band_key}: "
                    f"expected {expected}, got {actual}"
                )

    @patch("griddle.handlers.lookup.load_zarr")
    def test_single_band(self, mock_load_zarr):
        """Single band lookup produces correct shape and values."""
        codes = np.array([[1, 2], [3, 91]])  # models 1, 2, 3, NB1
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fbfm13")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        result = fbfm13_lookup("test-grid-id", bands, progress)

        assert set(result.data_vars) == {"fuel_load.1hr"}
        assert result["fuel_load.1hr"].dims == ("y", "x")
        assert result["fuel_load.1hr"].shape == (2, 2)

        expected_model1 = Q_(0.74, "short_ton / acre").to("kg / m**2").magnitude
        assert result["fuel_load.1hr"].values[0, 0] == pytest.approx(
            expected_model1, rel=1e-6
        )
        assert result["fuel_load.1hr"].values[1, 1] == 0.0  # NB1

    @patch("griddle.handlers.lookup.load_zarr")
    def test_multi_band_output(self, mock_load_zarr):
        """Multiple bands produce one variable per band."""
        codes = np.array([[1, 2], [3, 4]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fbfm13")
        progress = MagicMock()

        bands = [
            {"key": "fuel_load.1hr"},
            {"key": "savr.1hr"},
            {"key": "fuel_depth"},
        ]
        result = fbfm13_lookup("test-grid-id", bands, progress)

        assert set(result.data_vars) == {
            "fuel_load.1hr",
            "savr.1hr",
            "fuel_depth",
        }
        for var in result.data_vars:
            assert result[var].shape == (2, 2)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_nonburnable_codes_produce_zeros(self, mock_load_zarr):
        """NB codes (91-99) produce zero values for all bands."""
        codes = np.array([[91, 92], [93, 99]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fbfm13")
        progress = MagicMock()

        bands = [
            {"key": "fuel_load.1hr"},
            {"key": "savr.1hr"},
            {"key": "fuel_depth"},
        ]
        result = fbfm13_lookup("test-grid-id", bands, progress)

        for var in result.data_vars:
            np.testing.assert_array_equal(result[var].values, 0.0)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_invalid_codes_raise_error(self, mock_load_zarr):
        """Out-of-range or unknown FBFM13 codes fail with a descriptive error."""
        codes = np.array([[1, 14], [255, -1]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fbfm13")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        with pytest.raises(ProcessingError) as exc_info:
            fbfm13_lookup("test-grid-id", bands, progress)

        assert exc_info.value.code == "INVALID_FBFM_CODES"
        assert "-1" in exc_info.value.message
        assert "14" in exc_info.value.message
        assert "255" in exc_info.value.message

    @patch("griddle.handlers.lookup.load_zarr")
    def test_zero_nodata_codes_raise_error(self, mock_load_zarr):
        """Code 0 (nodata) is not a valid FBFM13 code and raises an error."""
        codes = np.array([[0, 1]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fbfm13")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        with pytest.raises(ProcessingError) as exc_info:
            fbfm13_lookup("test-grid-id", bands, progress)

        assert exc_info.value.code == "INVALID_FBFM_CODES"
        assert "0" in exc_info.value.message

    @patch("griddle.handlers.lookup.load_zarr")
    def test_spatial_metadata_inherited(self, mock_load_zarr):
        """Output inherits CRS from source grid."""
        codes = np.array([[1, 2], [3, 4]])
        mock_load_zarr.return_value = _make_mock_source_ds(
            codes, crs="EPSG:32610", var_name="fbfm13"
        )
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        result = fbfm13_lookup("test-grid-id", bands, progress)

        assert result.rio.crs is not None
        assert result.rio.crs.to_epsg() == 32610

    @patch("griddle.handlers.lookup.load_zarr")
    def test_y_x_coordinates_preserved(self, mock_load_zarr):
        """Output preserves y and x coordinates from source grid."""
        codes = np.array([[1, 2], [3, 4]])
        y = np.array([5000000.0, 4999970.0])
        x = np.array([500000.0, 500030.0])
        mock_load_zarr.return_value = _make_mock_source_ds(
            codes, y_coords=y, x_coords=x, var_name="fbfm13"
        )
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        result = fbfm13_lookup("test-grid-id", bands, progress)

        np.testing.assert_array_equal(result.coords["y"].values, y)
        np.testing.assert_array_equal(result.coords["x"].values, x)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_progress_callbacks(self, mock_load_zarr):
        """Handler calls progress at expected stages."""
        codes = np.array([[1]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fbfm13")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        fbfm13_lookup("test-grid-id", bands, progress)

        assert progress.call_count >= 3
        messages = [call[0][0] for call in progress.call_args_list]
        assert any("Loading" in m for m in messages)
        assert any("Looking up" in m or "Lookup" in m for m in messages)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_source_grid_not_found_raises(self, mock_load_zarr):
        """Missing source grid raises ProcessingError."""
        mock_load_zarr.side_effect = FileNotFoundError("not found")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        with pytest.raises(ProcessingError) as exc_info:
            fbfm13_lookup("missing-grid", bands, progress)

        assert exc_info.value.code == "SOURCE_GRID_NOT_FOUND"


def _t_ac(value):
    """Scott & Burgan load (t/ac) in kg/m**2."""
    return Q_(value, "short_ton / acre").to("kg / m**2").magnitude


def _per_ft(value):
    """Scott & Burgan SAVR (1/ft) in 1/m."""
    return Q_(value, "1 / ft").to("1 / m").magnitude


CURED_BANDS = [
    {"key": "fuel_load.1hr"},
    {"key": "fuel_load.live_herb"},
    {"key": "fuel_load.dead_herb"},
    {"key": "fuel_load.fine_dead"},
    {"key": "fuel_load.live_woody"},
    {"key": "savr.dead_herb"},
    {"key": "savr.fine_dead"},
]


class TestFbfm40HerbaceousCuring:
    """Herbaceous curing in dynamic fuel models (Scott & Burgan 2005, p. 6).

    Expected values are hand-computed from Scott & Burgan Table 7.
    """

    def test_dynamic_flags_match_table_7(self):
        """Models with live herbaceous load are dynamic; all others are not."""
        is_dynamic = _load_sb40_dynamic()
        expected = {101, 102, 103, 104, 105, 106, 107, 108, 109}
        expected |= {121, 122, 123, 124, 141, 149, 161, 163}
        assert {k for k in ALL_FBFM40_KEYS if is_dynamic[k]} == expected

    @patch("griddle.handlers.lookup.load_zarr")
    def test_gr2_two_thirds_cured(self, mock_load_zarr):
        """GR2: 1-hr 0.10, herb 1.00 t/ac; SAVR 1-hr 2000, herb 1800 1/ft."""
        mock_load_zarr.return_value = _make_mock_source_ds(np.array([[102]]))

        result = fbfm40_lookup("g", CURED_BANDS, MagicMock(), herbaceous_curing=0.67)

        def val(k):
            return result[k].values[0, 0]

        assert val("fuel_load.1hr") == pytest.approx(_t_ac(0.10), rel=1e-6)
        assert val("fuel_load.live_herb") == pytest.approx(_t_ac(0.33), rel=1e-5)
        assert val("fuel_load.dead_herb") == pytest.approx(_t_ac(0.67), rel=1e-5)
        assert val("fuel_load.fine_dead") == pytest.approx(_t_ac(0.77), rel=1e-5)
        assert val("savr.dead_herb") == pytest.approx(_per_ft(1800), rel=1e-6)
        expected_savr = (0.10 * 2000 + 0.67 * 1800) / 0.77
        assert val("savr.fine_dead") == pytest.approx(_per_ft(expected_savr), rel=1e-5)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_sh9_fully_cured_leaves_woody_live(self, mock_load_zarr):
        """SH9: 1-hr 4.50, herb 1.55, woody 7.00 t/ac. Woody never cures."""
        mock_load_zarr.return_value = _make_mock_source_ds(np.array([[149]]))

        result = fbfm40_lookup("g", CURED_BANDS, MagicMock(), herbaceous_curing=1.0)

        def val(k):
            return result[k].values[0, 0]

        assert val("fuel_load.live_herb") == 0.0
        assert val("fuel_load.dead_herb") == pytest.approx(_t_ac(1.55), rel=1e-5)
        assert val("fuel_load.fine_dead") == pytest.approx(_t_ac(6.05), rel=1e-5)
        assert val("fuel_load.live_woody") == pytest.approx(_t_ac(7.00), rel=1e-5)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_no_herb_model_fine_dead_is_1hr(self, mock_load_zarr):
        """SH2 has no herbaceous load: fine_dead is the 1-hr load and SAVR."""
        mock_load_zarr.return_value = _make_mock_source_ds(np.array([[142]]))

        result = fbfm40_lookup("g", CURED_BANDS, MagicMock(), herbaceous_curing=1.0)

        assert result["fuel_load.dead_herb"].values[0, 0] == 0.0
        assert result["fuel_load.fine_dead"].values[0, 0] == pytest.approx(
            _t_ac(1.35), rel=1e-5
        )
        assert result["savr.fine_dead"].values[0, 0] == pytest.approx(
            _per_ft(2000), rel=1e-6
        )

    @patch("griddle.handlers.lookup.load_zarr")
    def test_uncured_matches_table(self, mock_load_zarr):
        """With no curing, herbaceous load stays live and fine_dead is 1-hr."""
        mock_load_zarr.return_value = _make_mock_source_ds(np.array([[102]]))

        result = fbfm40_lookup("g", CURED_BANDS, MagicMock(), herbaceous_curing=0.0)

        assert result["fuel_load.live_herb"].values[0, 0] == pytest.approx(
            _t_ac(1.00), rel=1e-6
        )
        assert result["fuel_load.dead_herb"].values[0, 0] == 0.0
        assert result["fuel_load.fine_dead"].values[0, 0] == pytest.approx(
            _t_ac(0.10), rel=1e-6
        )
        assert result["savr.fine_dead"].values[0, 0] == pytest.approx(
            _per_ft(2000), rel=1e-6
        )

    @patch("griddle.handlers.lookup.load_zarr")
    def test_nonburnable_cured_bands_are_zero(self, mock_load_zarr):
        """NB codes have no load, so every cured band, SAVR included, is 0."""
        mock_load_zarr.return_value = _make_mock_source_ds(np.array([[91, 99]]))

        result = fbfm40_lookup("g", CURED_BANDS, MagicMock(), herbaceous_curing=0.67)

        for var in result.data_vars:
            np.testing.assert_array_equal(result[var].values, 0.0)

    def test_static_model_keeps_herb_live(self):
        """A static model with herbaceous load does not transfer it to dead."""
        table = _load_sb40_table()
        is_dynamic = _load_sb40_dynamic()
        is_dynamic[102] = False

        cured = _cure_sb40_table(table, is_dynamic, 1.0)

        assert cured["fuel_load_live_herb"][102] == pytest.approx(1.00)
        assert cured["fuel_load_dead_herb"][102] == 0.0
        assert cured["fuel_load_fine_dead"][102] == pytest.approx(0.10)

    def test_does_not_mutate_table(self):
        """Curing returns new arrays and leaves the module table untouched."""
        table = _load_sb40_table()
        before = table["fuel_load_live_herb"].copy()

        _cure_sb40_table(table, _load_sb40_dynamic(), 1.0)

        np.testing.assert_array_equal(table["fuel_load_live_herb"], before)


class TestFbfm40Lookup:
    """Tests for the fbfm40_lookup function."""

    @patch("griddle.handlers.lookup.load_zarr")
    def test_nodata_cells_pass_through_as_nan(self, mock_load_zarr):
        """A source grid with nodata pixels is looked up, not rejected; the
        nodata cells become NaN in every output band (issue #290)."""
        codes = np.array([[101, 102], [103, 32767]], dtype=np.int16)
        ds = _make_mock_source_ds(codes)
        ds["fbfm"] = ds["fbfm"].rio.write_nodata(32767)
        mock_load_zarr.return_value = ds

        result = fbfm40_lookup("g", [{"key": "fuel_load.1hr"}], MagicMock())

        vals = result["fuel_load.1hr"].values
        assert np.isnan(vals[1, 1])  # nodata cell -> NaN
        assert not np.isnan(vals[0, 0])  # real fuel code -> looked up
        assert np.isnan(result["fuel_load.1hr"].rio.nodata)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_returns_dataset(self, mock_load_zarr):
        """Returns a Dataset, not a DataArray."""
        codes = np.array([[101, 102]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}, {"key": "fuel_depth"}]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        assert isinstance(result, xr.Dataset)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_dataset_variables_match_band_keys(self, mock_load_zarr):
        """Each band key becomes a named variable in the Dataset."""
        codes = np.array([[101, 102]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}, {"key": "fuel_depth"}]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        assert set(result.data_vars) == {"fuel_load.1hr", "fuel_depth"}
        for var in result.data_vars:
            assert result[var].dims == ("y", "x")

    @patch("griddle.handlers.lookup.load_zarr")
    def test_all_codes_all_bands(self, mock_load_zarr):
        """Every FBFM40 code produces the correct metric value for every table band.

        Feeds all 46 codes through the full pipeline (no curing) requesting
        all 11 table bands, then independently computes the expected metric
        value from the raw SB40 table + pint conversion and compares every cell.
        """
        table = _load_sb40_table()
        codes = np.array([ALL_FBFM40_KEYS])  # shape (1, 46)
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [{"key": k} for k in FBFM40_TABLE_BAND_KEYS]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        assert isinstance(result, xr.Dataset)
        assert set(result.data_vars) == set(FBFM40_TABLE_BAND_KEYS)

        for band_key in FBFM40_TABLE_BAND_KEYS:
            column = FBFM40_BAND_KEY_TO_COLUMN[band_key]
            conv_key = _get_conversion_key(column)
            src_unit, dst_unit = UNIT_CONVERSIONS[conv_key]

            for col_idx, fbfm_key in enumerate(ALL_FBFM40_KEYS):
                imperial_val = table[column][fbfm_key]

                if src_unit is None:
                    expected = imperial_val
                else:
                    expected = Q_(imperial_val, src_unit).to(dst_unit).magnitude

                actual = result[band_key].values[0, col_idx]
                assert actual == pytest.approx(expected, rel=1e-6, abs=1e-12), (
                    f"Mismatch for code {fbfm_key}, band {band_key}: "
                    f"expected {expected}, got {actual}"
                )

    @patch("griddle.handlers.lookup.load_zarr")
    def test_single_band(self, mock_load_zarr):
        """Single band lookup produces correct shape and values."""
        codes = np.array([[101, 102], [103, 91]])  # GR1, GR2, GR3, NB1
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        assert set(result.data_vars) == {"fuel_load.1hr"}
        assert result["fuel_load.1hr"].dims == ("y", "x")
        assert result["fuel_load.1hr"].shape == (2, 2)

        # GR1 fuel_load_1hr = 0.10 t/ac converted to metric
        expected_gr1 = Q_(0.10, "short_ton / acre").to("kg / m**2").magnitude
        assert result["fuel_load.1hr"].values[0, 0] == pytest.approx(
            expected_gr1, rel=1e-6
        )

        # NB1 should be zero
        assert result["fuel_load.1hr"].values[1, 1] == 0.0

    @patch("griddle.handlers.lookup.load_zarr")
    def test_multi_band_output(self, mock_load_zarr):
        """Multiple bands produce one variable per band."""
        codes = np.array([[101, 102], [103, 104]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [
            {"key": "fuel_load.1hr"},
            {"key": "savr.1hr"},
            {"key": "fuel_depth"},
        ]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        assert set(result.data_vars) == {
            "fuel_load.1hr",
            "savr.1hr",
            "fuel_depth",
        }
        for var in result.data_vars:
            assert result[var].shape == (2, 2)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_nonburnable_codes_produce_zeros(self, mock_load_zarr):
        """NB codes (91-99) produce zero values for all bands."""
        codes = np.array([[91, 92], [93, 99]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [
            {"key": "fuel_load.1hr"},
            {"key": "savr.1hr"},
            {"key": "fuel_depth"},
        ]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        for var in result.data_vars:
            np.testing.assert_array_equal(result[var].values, 0.0)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_invalid_codes_raise_error(self, mock_load_zarr):
        """Out-of-range or unknown FBFM codes fail with a descriptive error."""
        codes = np.array([[101, 255], [999, -1]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        with pytest.raises(ProcessingError) as exc_info:
            fbfm40_lookup("test-grid-id", bands, progress)

        assert exc_info.value.code == "INVALID_FBFM_CODES"
        assert "-1" in exc_info.value.message
        assert "255" in exc_info.value.message
        assert "999" in exc_info.value.message

    @patch("griddle.handlers.lookup.load_zarr")
    def test_zero_nodata_codes_raise_error(self, mock_load_zarr):
        """Code 0 (nodata) is not a valid FBFM40 code and raises an error."""
        codes = np.array([[0, 101]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        with pytest.raises(ProcessingError) as exc_info:
            fbfm40_lookup("test-grid-id", bands, progress)

        assert exc_info.value.code == "INVALID_FBFM_CODES"
        assert "0" in exc_info.value.message

    @patch("griddle.handlers.lookup.load_zarr")
    def test_spatial_metadata_inherited(self, mock_load_zarr):
        """Output inherits CRS from source grid."""
        codes = np.array([[101, 102], [103, 104]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, crs="EPSG:32610")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        assert result.rio.crs is not None
        assert result.rio.crs.to_epsg() == 32610

    @patch("griddle.handlers.lookup.load_zarr")
    def test_y_x_coordinates_preserved(self, mock_load_zarr):
        """Output preserves y and x coordinates from source grid."""
        codes = np.array([[101, 102], [103, 104]])
        y = np.array([5000000.0, 4999970.0])
        x = np.array([500000.0, 500030.0])
        mock_load_zarr.return_value = _make_mock_source_ds(
            codes, y_coords=y, x_coords=x
        )
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        np.testing.assert_array_equal(result.coords["y"].values, y)
        np.testing.assert_array_equal(result.coords["x"].values, x)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_progress_callbacks(self, mock_load_zarr):
        """Handler calls progress at expected stages."""
        codes = np.array([[101]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        fbfm40_lookup("test-grid-id", bands, progress)

        assert progress.call_count >= 3
        messages = [call[0][0] for call in progress.call_args_list]
        assert any("Loading" in m for m in messages)
        assert any("Looking up" in m or "Lookup" in m for m in messages)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_source_grid_not_found_raises(self, mock_load_zarr):
        """Missing source grid raises ProcessingError."""
        mock_load_zarr.side_effect = FileNotFoundError("not found")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        with pytest.raises(ProcessingError) as exc_info:
            fbfm40_lookup("missing-grid", bands, progress)

        assert exc_info.value.code == "SOURCE_GRID_NOT_FOUND"


class TestFccsLookup:
    """Tests for the fccs_lookup function."""

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_nodata_cells_pass_through_as_nan(self, mock_load_zarr, mock_read_parquet):
        """Nodata cells become NaN in every output band.

        Uses 2147483647 (int32 max) — the nodata value FCCS source grids declare.
        """
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
                {"fccs_id": 1, **{col: 1.0 for col in FCCS_QUANTITY_COLUMNS}},
                {"fccs_id": 2, **{col: 2.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        NODATA = 2_147_483_647
        codes = np.array([[0, 1], [2, NODATA]], dtype=np.int64)
        ds = _make_mock_source_ds(codes, var_name="fccs")
        ds["fccs"] = ds["fccs"].rio.write_nodata(NODATA)
        mock_load_zarr.return_value = ds

        result = fccs_lookup("g", [{"key": "fuel_load.litter"}], MagicMock())

        vals = result["fuel_load.litter"].values
        assert np.isnan(vals[1, 1])
        assert not np.isnan(vals[0, 0])
        assert np.isnan(result["fuel_load.litter"].rio.nodata)

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_returns_dataset(self, mock_load_zarr, mock_read_parquet):
        """Returns a Dataset, not a DataArray."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
                {"fccs_id": 1, **{col: 1.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        codes = np.array([[0, 1]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fccs")
        progress = MagicMock()

        bands = [{"key": "fuel_load.litter"}, {"key": "duff_depth"}]
        result = fccs_lookup("test-grid-id", bands, progress)

        assert isinstance(result, xr.Dataset)

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_dataset_variables_match_band_keys(self, mock_load_zarr, mock_read_parquet):
        """Each band key becomes a named variable in the Dataset."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
                {"fccs_id": 1, **{col: 1.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        codes = np.array([[0, 1]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fccs")
        progress = MagicMock()

        bands = [{"key": "fuel_load.litter"}, {"key": "duff_depth"}]
        result = fccs_lookup("test-grid-id", bands, progress)

        assert set(result.data_vars) == {"fuel_load.litter", "duff_depth"}
        for var in result.data_vars:
            assert result[var].dims == ("y", "x")

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_sample_codes_all_bands(self, mock_load_zarr, mock_read_parquet):
        """A sample of FCCS codes produce the correct metric value for every band.

        Builds a small fake table with known values so the expected metric
        value can be independently recomputed via pint, rather than
        depending on real table content.
        """
        fake_rows = [
            {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
            {"fccs_id": 1, **{col: 1.5 for col in FCCS_QUANTITY_COLUMNS}},
            {"fccs_id": 2, **{col: 3.25 for col in FCCS_QUANTITY_COLUMNS}},
        ]
        mock_read_parquet.return_value = _make_fccs_df(fake_rows)
        sample_codes = [0, 1, 2]
        codes = np.array([sample_codes])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fccs")
        progress = MagicMock()

        bands = [{"key": k} for k in FCCS_BAND_KEYS]
        result = fccs_lookup("test-grid-id", bands, progress)

        assert set(result.data_vars) == set(FCCS_BAND_KEYS)

        row_by_code = {row["fccs_id"]: row for row in fake_rows}

        for band_key in FCCS_BAND_KEYS:
            column = FCCS_BAND_KEY_TO_COLUMN[band_key]
            conv_key = _get_conversion_key(column)
            src_unit, dst_unit = UNIT_CONVERSIONS[conv_key]

            for col_idx, code in enumerate(sample_codes):
                imperial_val = row_by_code[code][column]

                if src_unit is None:
                    expected = imperial_val
                else:
                    expected = Q_(imperial_val, src_unit).to(dst_unit).magnitude

                actual = result[band_key].values[0, col_idx]
                assert actual == pytest.approx(expected, rel=1e-6, abs=1e-12), (
                    f"Mismatch for code {code}, band {band_key}: "
                    f"expected {expected}, got {actual}"
                )

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_multi_band_output(self, mock_load_zarr, mock_read_parquet):
        """Multiple bands produce one variable per band."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": i, **{col: float(i) for col in FCCS_QUANTITY_COLUMNS}}
                for i in range(4)
            ]
        )
        codes = np.array([[0, 1], [2, 3]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fccs")
        progress = MagicMock()

        bands = [
            {"key": "fuel_load.litter"},
            {"key": "fuel_load.duff"},
            {"key": "duff_depth"},
        ]
        result = fccs_lookup("test-grid-id", bands, progress)

        assert set(result.data_vars) == {
            "fuel_load.litter",
            "fuel_load.duff",
            "duff_depth",
        }
        for var in result.data_vars:
            assert result[var].shape == (2, 2)

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_bare_ground_produces_zeros(self, mock_load_zarr, mock_read_parquet):
        """FCCS code 0 (Bare Ground) produces zero values for all bands."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        codes = np.array([[0, 0]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fccs")
        progress = MagicMock()

        bands = [{"key": k} for k in FCCS_BAND_KEYS]
        result = fccs_lookup("test-grid-id", bands, progress)

        for var in result.data_vars:
            np.testing.assert_array_equal(result[var].values, 0.0)

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_invalid_codes_raise_error(self, mock_load_zarr, mock_read_parquet):
        """A code whose base isn't a real FCCSID raises INVALID_FCCS_CODES."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        # base = 123456789 // 10_000 = 12345, not present in the fake table
        codes = np.array([[0, 123456789]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fccs")
        progress = MagicMock()

        bands = [{"key": "fuel_load.litter"}]
        with pytest.raises(ProcessingError) as exc_info:
            fccs_lookup("test-grid-id", bands, progress)

        assert exc_info.value.code == "INVALID_FCCS_CODES"
        assert "123456789" in exc_info.value.message

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_missing_from_table_codes_output_nan_not_error(
        self, mock_load_zarr, mock_read_parquet
    ):
        """A real code (valid base) with no table row outputs NaN and warns
        via progress, rather than raising."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
                # base 170 present via this row, but not the exact code 1700211
                {"fccs_id": 1700111, **{col: 1.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        codes = np.array([[0, 1_700_211]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fccs")
        progress = MagicMock()

        bands = [{"key": "fuel_load.litter"}]
        result = fccs_lookup("test-grid-id", bands, progress)

        vals = result["fuel_load.litter"].values
        assert np.isnan(vals[0, 1])
        assert not np.isnan(vals[0, 0])

        messages = [call[0][0] for call in progress.call_args_list]
        assert any("1700211" in m for m in messages)

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_spatial_metadata_inherited(self, mock_load_zarr, mock_read_parquet):
        """Output inherits CRS from source grid."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": i, **{col: float(i) for col in FCCS_QUANTITY_COLUMNS}}
                for i in range(4)
            ]
        )
        codes = np.array([[0, 1], [2, 3]])
        mock_load_zarr.return_value = _make_mock_source_ds(
            codes, crs="EPSG:32610", var_name="fccs"
        )
        progress = MagicMock()

        bands = [{"key": "fuel_load.litter"}]
        result = fccs_lookup("test-grid-id", bands, progress)

        assert result.rio.crs is not None
        assert result.rio.crs.to_epsg() == 32610

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_y_x_coordinates_preserved(self, mock_load_zarr, mock_read_parquet):
        """Output preserves y and x coordinates from source grid."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": i, **{col: float(i) for col in FCCS_QUANTITY_COLUMNS}}
                for i in range(4)
            ]
        )
        codes = np.array([[0, 1], [2, 3]])
        y = np.array([5000000.0, 4999970.0])
        x = np.array([500000.0, 500030.0])
        mock_load_zarr.return_value = _make_mock_source_ds(
            codes, y_coords=y, x_coords=x, var_name="fccs"
        )
        progress = MagicMock()

        bands = [{"key": "fuel_load.litter"}]
        result = fccs_lookup("test-grid-id", bands, progress)

        np.testing.assert_array_equal(result.coords["y"].values, y)
        np.testing.assert_array_equal(result.coords["x"].values, x)

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_progress_callbacks(self, mock_load_zarr, mock_read_parquet):
        """Handler calls progress at expected stages."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        codes = np.array([[0]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, var_name="fccs")
        progress = MagicMock()

        bands = [{"key": "fuel_load.litter"}]
        fccs_lookup("test-grid-id", bands, progress)

        assert progress.call_count >= 3
        messages = [call[0][0] for call in progress.call_args_list]
        assert any("Loading" in m for m in messages)
        assert any("Looking up" in m or "Lookup" in m for m in messages)

    @patch("griddle.handlers.lookup.load_zarr")
    def test_source_grid_not_found_raises(self, mock_load_zarr):
        """Missing source grid raises ProcessingError.

        No pd.read_parquet mock needed — load_zarr fails before
        _load_fccs_table is ever called.
        """
        mock_load_zarr.side_effect = FileNotFoundError("not found")
        progress = MagicMock()

        bands = [{"key": "fuel_load.litter"}]
        with pytest.raises(ProcessingError) as exc_info:
            fccs_lookup("missing-grid", bands, progress)

        assert exc_info.value.code == "SOURCE_GRID_NOT_FOUND"


class TestLookupZarrRoundTrip:
    """Verify lookup output survives a zarr save/load cycle.

    This is the exact test that would have caught both production bugs:
    1. spatial_ref demotion (decode_coords regression)
    2. DataArray saved as __xarray_dataarray_variable__
    """

    @patch("griddle.handlers.lookup.load_zarr")
    def test_round_trip_preserves_named_variables(self, mock_load_zarr, tmp_path):
        """Each band is a separate data_var after round-trip, not __xarray_dataarray_variable__."""
        codes = np.array([[101, 102], [103, 104]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [
            {"key": "fuel_load.1hr"},
            {"key": "fuel_depth"},
            {"key": "savr.1hr"},
        ]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        save_zarr(str(tmp_path / "lookup.zarr"), result, chunk_shape=(512, 512))
        loaded = load_zarr(str(tmp_path / "lookup.zarr"))

        assert set(loaded.data_vars) == {"fuel_load.1hr", "fuel_depth", "savr.1hr"}
        assert "__xarray_dataarray_variable__" not in loaded.data_vars

    @patch("griddle.handlers.lookup.load_zarr")
    def test_round_trip_spatial_ref_is_coordinate(self, mock_load_zarr, tmp_path):
        """spatial_ref is a coordinate after round-trip, not a data variable."""
        codes = np.array([[101, 102]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        save_zarr(str(tmp_path / "lookup.zarr"), result, chunk_shape=(512, 512))
        loaded = load_zarr(str(tmp_path / "lookup.zarr"))

        assert "spatial_ref" in loaded.coords
        assert "spatial_ref" not in loaded.data_vars

    @patch("griddle.handlers.lookup.load_zarr")
    def test_round_trip_crs_preserved(self, mock_load_zarr, tmp_path):
        """CRS survives save/load cycle."""
        codes = np.array([[101, 102]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes, crs="EPSG:32610")
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        save_zarr(str(tmp_path / "lookup.zarr"), result, chunk_shape=(512, 512))
        loaded = load_zarr(str(tmp_path / "lookup.zarr"))

        assert loaded.rio.crs is not None
        assert loaded.rio.crs.to_epsg() == 32610

    @patch("griddle.handlers.lookup.load_zarr")
    def test_round_trip_to_raster_succeeds(self, mock_load_zarr, tmp_path):
        """Dataset.rio.to_raster() works after round-trip — the exact operation the exporter performs."""
        codes = np.array([[101, 102], [103, 104]])
        mock_load_zarr.return_value = _make_mock_source_ds(codes)
        progress = MagicMock()

        bands = [{"key": "fuel_load.1hr"}, {"key": "fuel_depth"}]
        result = fbfm40_lookup("test-grid-id", bands, progress)

        save_zarr(str(tmp_path / "lookup.zarr"), result, chunk_shape=(512, 512))
        loaded = load_zarr(str(tmp_path / "lookup.zarr"))

        # Full Dataset to_raster — the exact operation the exporter performs
        out_path = str(tmp_path / "multiband.tif")
        loaded.rio.to_raster(out_path)
        assert (tmp_path / "multiband.tif").exists()

    @patch("griddle.handlers.lookup.pd.read_parquet")
    @patch("griddle.handlers.lookup.load_zarr")
    def test_fccs_round_trip_preserves_named_variables_and_metadata(
        self, mock_load_zarr, mock_read_parquet, tmp_path
    ):
        """FCCS lookup output survives a zarr round-trip."""
        mock_read_parquet.return_value = _make_fccs_df(
            [
                {"fccs_id": 0, **{col: 0.0 for col in FCCS_QUANTITY_COLUMNS}},
                {"fccs_id": 1, **{col: 1.0 for col in FCCS_QUANTITY_COLUMNS}},
            ]
        )
        codes = np.array([[0, 1], [1, 0]])
        mock_load_zarr.return_value = _make_mock_source_ds(
            codes, var_name="fccs", crs="EPSG:32610"
        )
        progress = MagicMock()

        bands = [{"key": "fuel_load.litter"}, {"key": "duff_depth"}]
        result = fccs_lookup("test-grid-id", bands, progress)

        save_zarr(str(tmp_path / "lookup.zarr"), result, chunk_shape=(512, 512))
        loaded = load_zarr(str(tmp_path / "lookup.zarr"))

        assert set(loaded.data_vars) == {"fuel_load.litter", "duff_depth"}
        assert "__xarray_dataarray_variable__" not in loaded.data_vars
        assert "spatial_ref" in loaded.coords
        assert "spatial_ref" not in loaded.data_vars
        assert loaded.rio.crs is not None
        assert loaded.rio.crs.to_epsg() == 32610

        out_path = str(tmp_path / "fccs.tif")
        loaded.rio.to_raster(out_path)
        assert (tmp_path / "fccs.tif").exists()


class TestSourceLoadErrors:
    @pytest.mark.parametrize("lookup", [fbfm13_lookup, fbfm40_lookup, fccs_lookup])
    @patch("griddle.handlers.lookup.load_zarr")
    def test_missing_source_is_terminal(self, mock_load_zarr, lookup):
        mock_load_zarr.side_effect = FileNotFoundError("gone")
        with pytest.raises(ProcessingError) as exc_info:
            lookup("missing-grid", [], MagicMock())
        assert exc_info.value.code == "SOURCE_GRID_NOT_FOUND"

    @pytest.mark.parametrize("lookup", [fbfm13_lookup, fbfm40_lookup, fccs_lookup])
    @patch("griddle.handlers.lookup.load_zarr")
    def test_other_load_errors_propagate(self, mock_load_zarr, lookup):
        mock_load_zarr.side_effect = OSError("transient")
        with pytest.raises(OSError, match="transient") as exc_info:
            lookup("grid", [], MagicMock())
        assert not isinstance(exc_info.value, ProcessingError)


class TestSourceBand:
    """The lookup reads the requested band, not the first variable."""

    @patch("griddle.handlers.lookup.load_zarr")
    def test_reads_source_band_when_another_band_sorts_first(self, mock_load_zarr):
        ds = _make_mock_source_ds(np.array([[102, 102]]))
        ds["chm"] = ds["fbfm"] * 0 + 12.5
        mock_load_zarr.return_value = ds

        result = fbfm40_lookup("g", [{"key": "fuel_depth"}], MagicMock())

        assert np.all(np.isfinite(result["fuel_depth"].values))

    @patch("griddle.handlers.lookup.load_zarr")
    def test_missing_source_band_raises(self, mock_load_zarr):
        mock_load_zarr.return_value = _make_mock_source_ds(np.array([[102]]))

        with pytest.raises(ProcessingError) as exc_info:
            fbfm40_lookup("g", [{"key": "fuel_depth"}], MagicMock(), source_band="x")
        assert exc_info.value.code == "SOURCE_GRID_READ_ERROR"


# The nodata value a stored codes band declares, and what its missing cell holds.
STORED_CODES = [
    pytest.param(np.float32, np.nan, np.nan, id="float32-nan"),
    pytest.param(np.float64, np.nan, np.nan, id="float64-nan"),
    # Compose can put NaN cells in a band that keeps its numeric nodata value.
    pytest.param(np.float32, -9999, np.nan, id="float32-nan-cell-sentinel-nodata"),
    pytest.param(np.float32, -9999, -9999, id="float32-sentinel"),
    pytest.param(np.float64, -9999, -9999, id="float64-sentinel"),
    pytest.param(np.int16, -9999, -9999, id="int16-sentinel"),
    # A common float nodata value that no integer type can hold.
    pytest.param(
        np.float32,
        np.finfo(np.float32).min,
        np.finfo(np.float32).min,
        id="float32-lowest",
    ),
]

# Each lookup with its codes band, its output bands and three valid codes.
STORED_LOOKUPS = [
    pytest.param(fbfm13_lookup, "fbfm13", FBFM13_BAND_KEYS, (1, 2, 3), id="fbfm13"),
    pytest.param(fbfm40_lookup, "fbfm", FBFM40_BAND_KEYS, (101, 102, 121), id="fbfm40"),
    pytest.param(
        partial(fbfm40_lookup, herbaceous_curing=0.67),
        "fbfm",
        FBFM40_BAND_KEYS,
        (101, 102, 121),
        id="fbfm40-cured",
    ),
    pytest.param(fccs_lookup, "fccs", FCCS_BAND_KEYS, (0, 1, 2), id="fccs"),
]


@pytest.mark.parametrize(("lookup", "band", "band_keys", "codes"), STORED_LOOKUPS)
@patch("griddle.handlers.lookup.pd.read_parquet")
@patch("griddle.handlers.lookup.load_zarr")
class TestStoredNodata:
    """Missing cells in codes that went through save_zarr and load_zarr."""

    @staticmethod
    def _stored(codes, dtype, nodata, band, path) -> xr.Dataset:
        ds = _make_mock_source_ds(np.zeros((2, 2)), var_name=band)
        ds[band] = ds[band].copy(data=np.array(codes, dtype=dtype))
        ds[band] = ds[band].rio.write_nodata(nodata)
        save_zarr(str(path), ds, (512, 512))
        return load_zarr(str(path))

    @staticmethod
    def _fccs_table() -> pd.DataFrame:
        return _make_fccs_df(
            [
                {"fccs_id": i, **{col: float(i) for col in FCCS_QUANTITY_COLUMNS}}
                for i in range(3)
            ]
        )

    @pytest.mark.parametrize(("dtype", "nodata", "missing"), STORED_CODES)
    def test_only_missing_cell_is_nan(
        self,
        mock_load_zarr,
        mock_read_parquet,
        lookup,
        band,
        band_keys,
        codes,
        dtype,
        nodata,
        missing,
        tmp_path,
    ):
        """The missing cell is NaN in every output band; the others match a
        lookup on integer codes with nothing missing."""
        a, b, c = codes
        bands = [{"key": key} for key in band_keys]
        mock_read_parquet.return_value = self._fccs_table()

        mock_load_zarr.return_value = _make_mock_source_ds(
            np.array([[a, b], [c, a]]), var_name=band
        )
        complete = lookup("g", bands, MagicMock())
        mock_load_zarr.return_value = self._stored(
            [[a, b], [c, missing]], dtype, nodata, band, tmp_path / "codes"
        )
        result = lookup("g", bands, MagicMock())

        for key in band_keys:
            expected = complete[key].values.copy()
            assert np.isfinite(expected).all()
            expected[1, 1] = np.nan
            np.testing.assert_array_equal(result[key].values, expected, err_msg=key)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_invalid_code_beside_nan_is_rejected(
        self,
        mock_load_zarr,
        mock_read_parquet,
        lookup,
        band,
        band_keys,
        codes,
        dtype,
        tmp_path,
    ):
        """The error names the invalid code and nothing for the missing cell."""
        mock_read_parquet.return_value = self._fccs_table()
        mock_load_zarr.return_value = self._stored(
            [[codes[0], codes[1]], [55555, np.nan]],
            dtype,
            np.nan,
            band,
            tmp_path / "codes",
        )

        with pytest.raises(ProcessingError) as exc_info:
            lookup("g", [{"key": band_keys[0]}], MagicMock())

        assert exc_info.value.code in {"INVALID_FBFM_CODES", "INVALID_FCCS_CODES"}
        assert exc_info.value.message.endswith("code(s): [55555]")
