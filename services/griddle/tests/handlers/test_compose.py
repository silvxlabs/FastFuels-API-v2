"""Tests for the compose handler."""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from griddle.handlers.compose import compose_grid

from lib.errors import ProcessingError
from lib.zarr_utils import load_zarr, save_zarr


def _make_ds(values: dict[str, np.ndarray], nodata: dict[str, float] | None = None):
    first = next(iter(values.values()))
    height, width = first.shape
    y = 30.0 - np.arange(height, dtype=float) * 10.0
    x = 10.0 + np.arange(width, dtype=float) * 10.0
    data_vars = {}
    for key, arr in values.items():
        da = xr.DataArray(arr, dims=("y", "x"), coords={"y": y, "x": x})
        if nodata and key in nodata:
            da = da.rio.write_nodata(nodata[key])
        data_vars[key] = da
    ds = xr.Dataset(data_vars)
    ds = ds.rio.write_crs("EPSG:32611")
    ds = ds.rio.write_transform()
    return ds


def _stored(ds: xr.Dataset, tmp_path) -> xr.Dataset:
    """Return ds as a handler sees it: saved to a Zarr store and read back."""
    path = str(tmp_path / "grid")
    save_zarr(path, ds, (512, 512))
    return load_zarr(path)


def _make_3d_ds(values: dict[str, np.ndarray]):
    first = next(iter(values.values()))
    depth, height, width = first.shape
    z = np.arange(depth, dtype=float)
    y = 30.0 - np.arange(height, dtype=float) * 10.0
    x = 10.0 + np.arange(width, dtype=float) * 10.0
    data_vars = {
        key: xr.DataArray(arr, dims=("z", "y", "x"), coords={"z": z, "y": y, "x": x})
        for key, arr in values.items()
    }
    ds = xr.Dataset(data_vars)
    ds = ds.rio.write_crs("EPSG:32611")
    ds = ds.rio.write_transform()
    return ds


def _source(inputs, select=None, compute=None):
    return {
        "name": "compose",
        "inputs": inputs,
        "operations": [{**op, "type": "select"} for op in select or []]
        + [{**op, "type": "compute"} for op in compute or []],
    }


def _grid(*bands):
    band_defs = []
    for i, band in enumerate(bands):
        if isinstance(band, dict):
            band_defs.append({"index": i, **band})
        else:
            band_defs.append(
                {"key": band, "type": "continuous", "unit": "kg/m**2", "index": i}
            )
    return {
        "id": "grid_out",
        "domain_id": "domain-a",
        "owner_id": "owner-a",
        "bands": band_defs,
    }


def _snapshot(data=None):
    snap = MagicMock()
    snap.to_dict.return_value = data or {
        "id": "unused",
        "status": "completed",
        "domain_id": "domain-a",
        "owner_id": "owner-a",
        "checksum": "checksum-a",
        "bands": [
            {"key": "fbfm", "type": "categorical", "unit": None, "index": 0},
            {
                "key": "fuel_load.1hr",
                "type": "continuous",
                "unit": "kg/m**2",
                "index": 1,
            },
            {
                "key": "fuel_load.10hr",
                "type": "continuous",
                "unit": "kg/m**2",
                "index": 2,
            },
            {"key": "fuel_depth", "type": "continuous", "unit": "m", "index": 3},
            {"key": "savr.1hr", "type": "continuous", "unit": "1/m", "index": 4},
            {
                "key": "moisture_of_extinction",
                "type": "continuous",
                "unit": "%",
                "index": 5,
            },
            {"key": "dead_grass", "type": "continuous", "unit": "kg/m**2", "index": 6},
            {"key": "litter", "type": "continuous", "unit": "kg/m**2", "index": 7},
            {"key": "elevation", "type": "continuous", "unit": "m", "index": 8},
            {"key": "height", "type": "continuous", "unit": "m", "index": 9},
        ],
    }
    return snap


def _grid_doc(*bands, checksum="checksum-a", status="completed", domain_id="domain-a"):
    return {
        "id": "grid-a",
        "status": status,
        "domain_id": domain_id,
        "owner_id": "owner-a",
        "checksum": checksum,
        "bands": [{"index": i, **band} for i, band in enumerate(bands)],
    }


class TestComposeGrid:
    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_select_band(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds({"fuel_load.1hr": np.full((3, 3), 2.0)})

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                select=[{"output": "fuel_load.1hr", "from": "a.fuel_load.1hr"}],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.full((3, 3), 2.0)
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_multi_grid_add(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.side_effect = [
            _make_ds({"fuel_load.1hr": np.full((3, 3), 2.0)}),
            _make_ds({"fuel_load.1hr": np.full((3, 3), 3.0)}),
        ]

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [
                    {"grid_id": "grid_a", "alias": "a"},
                    {"grid_id": "grid_b", "alias": "b"},
                ],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "add",
                        "operands": ["a.fuel_load.1hr", "b.fuel_load.1hr"],
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.full((3, 3), 5.0)
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_selective_compose_with_max_output_order(
        self, mock_load_zarr, mock_get_document
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.side_effect = [
            _make_ds(
                {
                    "fbfm": np.array([[1, 2], [3, 4]]),
                    "fuel_depth": np.full((2, 2), 0.3),
                    "savr.1hr": np.full((2, 2), 1800.0),
                    "fuel_load.1hr": np.full((2, 2), 2.0),
                    "fuel_load.10hr": np.array([[1.0, 4.0], [2.0, 6.0]]),
                }
            ),
            _make_ds(
                {
                    "fuel_load.1hr": np.full((2, 2), 3.0),
                    "fuel_load.10hr": np.array([[5.0, 3.0], [7.0, 1.0]]),
                }
            ),
        ]

        result = compose_grid(
            _grid("fbfm", "fuel_depth", "savr.1hr", "fuel_load.1hr", "fuel_load.10hr"),
            _source(
                [
                    {"grid_id": "grid_a", "alias": "a"},
                    {"grid_id": "grid_b", "alias": "b"},
                ],
                select=[
                    {"output": "fbfm", "from": "a.fbfm"},
                    {"output": "fuel_depth", "from": "a.fuel_depth"},
                    {"output": "savr.1hr", "from": "a.savr.1hr"},
                ],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "add",
                        "operands": ["a.fuel_load.1hr", "b.fuel_load.1hr"],
                    },
                    {
                        "output": "fuel_load.10hr",
                        "operator": "max",
                        "operands": ["a.fuel_load.10hr", "b.fuel_load.10hr"],
                    },
                ],
            ),
            MagicMock(),
        )

        assert list(result.data_vars) == [
            "fbfm",
            "fuel_depth",
            "savr.1hr",
            "fuel_load.1hr",
            "fuel_load.10hr",
        ]
        np.testing.assert_array_equal(result["fbfm"].values, np.array([[1, 2], [3, 4]]))
        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.full((2, 2), 5.0)
        )
        np.testing.assert_array_equal(
            result["fuel_load.10hr"].values,
            np.array([[5.0, 4.0], [7.0, 6.0]]),
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_compute_before_select_in_operations(
        self, mock_load_zarr, mock_get_document
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {"fbfm": np.array([[1, 2], [3, 4]]), "fuel_load.1hr": np.full((2, 2), 2.0)}
        )
        source = {
            "name": "compose",
            "inputs": [{"grid_id": "grid_a", "alias": "a"}],
            "operations": [
                {
                    "type": "compute",
                    "output": "fuel_load.1hr",
                    "operator": "multiply",
                    "operands": ["a.fuel_load.1hr", 2],
                },
                {"type": "select", "output": "fbfm", "from": "a.fbfm"},
            ],
        }

        result = compose_grid(_grid("fuel_load.1hr", "fbfm"), source, MagicMock())

        assert list(result.data_vars) == ["fuel_load.1hr", "fbfm"]
        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.full((2, 2), 4.0)
        )
        np.testing.assert_array_equal(result["fbfm"].values, np.array([[1, 2], [3, 4]]))

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_legacy_select_compute_source(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {"fbfm": np.array([[1, 2], [3, 4]]), "fuel_load.1hr": np.full((2, 2), 2.0)}
        )
        source = {
            "name": "compose",
            "inputs": [{"grid_id": "grid_a", "alias": "a"}],
            "select": [{"output": "fbfm", "from": "a.fbfm"}],
            "compute": [
                {
                    "output": "fuel_load.1hr",
                    "operator": "multiply",
                    "operands": ["a.fuel_load.1hr", 2],
                }
            ],
        }

        result = compose_grid(_grid("fbfm", "fuel_load.1hr"), source, MagicMock())

        assert list(result.data_vars) == ["fbfm", "fuel_load.1hr"]
        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.full((2, 2), 4.0)
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_single_grid_intra_grid_band_math(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {
                "fuel_depth": np.full((2, 2), 0.4),
                "moisture_of_extinction": np.full((2, 2), 25.0),
                "dead_grass": np.array([[0.1, 0.2], [0.3, 0.4]]),
                "litter": np.array([[0.5, 0.6], [0.7, 0.8]]),
            }
        )

        result = compose_grid(
            _grid("fuel_depth", "moisture_of_extinction", "fuel_load.1hr"),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                select=[
                    {"output": "fuel_depth", "from": "a.fuel_depth"},
                    {
                        "output": "moisture_of_extinction",
                        "from": "a.moisture_of_extinction",
                    },
                ],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "add",
                        "operands": ["a.dead_grass", "a.litter"],
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_allclose(
            result["fuel_load.1hr"].values,
            np.array([[0.6, 0.8], [1.0, 1.2]]),
        )
        np.testing.assert_array_equal(
            result["moisture_of_extinction"].values, np.full((2, 2), 25.0)
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_compute_with_literal(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds({"fuel_load.1hr": np.full((3, 3), 2.0)})

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "multiply",
                        "operands": [
                            "a.fuel_load.1hr",
                            {"type": "literal", "value": 0.5},
                        ],
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.full((3, 3), 1.0)
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_add_converts_typed_literal_unit(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (
            None,
            _snapshot(
                _grid_doc({"key": "elevation", "type": "continuous", "unit": "m"})
            ),
        )
        mock_load_zarr.return_value = _make_ds({"elevation": np.full((2, 2), 1.0)})

        result = compose_grid(
            _grid({"key": "elevation", "type": "continuous", "unit": "m"}),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                compute=[
                    {
                        "output": "elevation",
                        "operator": "add",
                        "operands": [
                            "a.elevation",
                            {"type": "literal", "value": 100, "unit": "cm"},
                        ],
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(result["elevation"].values, np.full((2, 2), 2.0))

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_divide_converts_dimensionless_unit_factor(
        self, mock_load_zarr, mock_get_document
    ):
        mock_get_document.return_value = (
            None,
            _snapshot(_grid_doc({"key": "height", "type": "continuous", "unit": "m"})),
        )
        mock_load_zarr.return_value = _make_ds({"height": np.full((2, 2), 1.0)})

        result = compose_grid(
            _grid({"key": "height_ratio", "type": "continuous", "unit": None}),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                compute=[
                    {
                        "output": "height_ratio",
                        "operator": "divide",
                        "operands": [
                            "a.height",
                            {"type": "literal", "value": 100, "unit": "cm"},
                        ],
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["height_ratio"].values, np.full((2, 2), 1.0)
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_conditional_literal_fallback(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {
                "fbfm": np.array([[91, 91, 1], [1, 1, 1], [91, 1, 1]]),
                "fuel_load.1hr": np.full((3, 3), 2.0),
            }
        )

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                select=[
                    {
                        "output": "fuel_load.1hr",
                        "from": "a.fuel_load.1hr",
                        "conditions": [
                            {"band": "a.fbfm", "operator": "eq", "value": 91}
                        ],
                        "else": 0,
                    }
                ],
            ),
            MagicMock(),
        )

        expected = np.array([[2.0, 2.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        np.testing.assert_array_equal(result["fuel_load.1hr"].values, expected)

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_conditional_compute_fallback_to_band(
        self, mock_load_zarr, mock_get_document
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.side_effect = [
            _make_ds({"fuel_load.1hr": np.array([[2.0, 0.0], [4.0, 6.0]])}),
            _make_ds({"fuel_load.1hr": np.array([[6.0, 8.0], [0.0, -1.0]])}),
        ]

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [
                    {"grid_id": "grid_a", "alias": "a"},
                    {"grid_id": "grid_b", "alias": "b"},
                ],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "average",
                        "operands": ["a.fuel_load.1hr", "b.fuel_load.1hr"],
                        "conditions": [
                            {"band": "a.fuel_load.1hr", "operator": "gt", "value": 0},
                            {"band": "b.fuel_load.1hr", "operator": "gt", "value": 0},
                        ],
                        "else": "a.fuel_load.1hr",
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values,
            np.array([[4.0, 0.0], [4.0, 6.0]]),
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_set_membership_selects_between_sources(
        self, mock_load_zarr, mock_get_document
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.side_effect = [
            _make_ds(
                {
                    "fbfm": np.array([[101, 102, 201], [103, 202, 104]]),
                    "fuel_load.1hr": np.full((2, 3), 1.0),
                }
            ),
            _make_ds({"fuel_load.1hr": np.full((2, 3), 9.0)}),
        ]

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [
                    {"grid_id": "grid_a", "alias": "a"},
                    {"grid_id": "grid_b", "alias": "b"},
                ],
                select=[
                    {
                        "output": "fuel_load.1hr",
                        "from": "b.fuel_load.1hr",
                        "conditions": [
                            {
                                "band": "a.fbfm",
                                "operator": "in",
                                "value": [101, 102, 103, 104],
                            }
                        ],
                        "else": "a.fuel_load.1hr",
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values,
            np.array([[9.0, 9.0, 1.0], [9.0, 1.0, 9.0]]),
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_categorical_string_condition_raises(
        self, mock_load_zarr, mock_get_document
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {
                "fbfm": np.array([[101, 102], [103, 104]]),
                "fuel_load.1hr": np.full((2, 2), 1.0),
            }
        )

        with pytest.raises(ProcessingError) as exc_info:
            compose_grid(
                _grid("fuel_load.1hr"),
                _source(
                    [{"grid_id": "grid_a", "alias": "a"}],
                    select=[
                        {
                            "output": "fuel_load.1hr",
                            "from": "a.fuel_load.1hr",
                            "conditions": [
                                {"band": "a.fbfm", "operator": "eq", "value": "GR1"}
                            ],
                            "else": 0,
                        }
                    ],
                ),
                MagicMock(),
            )

        assert exc_info.value.code == "COMPOSE_INVALID_CONDITION"

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_inline_compute_fallback(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.side_effect = [
            _make_ds({"fuel_load.1hr": np.array([[2.0, 4.0], [6.0, 8.0]])}),
            _make_ds({"fuel_load.1hr": np.array([[0.0, 10.0], [0.0, 12.0]])}),
        ]

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [
                    {"grid_id": "grid_a", "alias": "a"},
                    {"grid_id": "grid_b", "alias": "b"},
                ],
                select=[
                    {
                        "output": "fuel_load.1hr",
                        "from": "a.fuel_load.1hr",
                        "conditions": [
                            {"band": "b.fuel_load.1hr", "operator": "eq", "value": 0}
                        ],
                        "else": {
                            "operator": "average",
                            "operands": ["a.fuel_load.1hr", "b.fuel_load.1hr"],
                        },
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values,
            np.array([[2.0, 7.0], [6.0, 10.0]]),
        )

    @patch("griddle.handlers.compose._evaluate_spatial_condition")
    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_mixed_attribute_and_spatial_conditions_are_anded(
        self, mock_load_zarr, mock_get_document, mock_spatial_condition
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_spatial_condition.return_value = np.array(
            [[True, False], [True, True]], dtype=bool
        )
        mock_load_zarr.side_effect = [
            _make_ds(
                {
                    "fuel_load.1hr": np.array([[2.0, 2.0], [0.0, 4.0]]),
                    "fbfm": np.array([[1, 2], [3, 4]]),
                    "fuel_depth": np.full((2, 2), 0.3),
                }
            ),
            _make_ds({"fuel_load.1hr": np.array([[6.0, 6.0], [6.0, 8.0]])}),
        ]

        result = compose_grid(
            _grid("fbfm", "fuel_depth", "fuel_load.1hr"),
            _source(
                [
                    {"grid_id": "grid_a", "alias": "a"},
                    {"grid_id": "grid_b", "alias": "b"},
                ],
                select=[
                    {"output": "fbfm", "from": "a.fbfm"},
                    {"output": "fuel_depth", "from": "a.fuel_depth"},
                ],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "average",
                        "operands": ["a.fuel_load.1hr", "b.fuel_load.1hr"],
                        "conditions": [
                            {"band": "a.fuel_load.1hr", "operator": "gt", "value": 0},
                            {"band": "b.fuel_load.1hr", "operator": "gt", "value": 0},
                            {
                                "source": "geometry",
                                "operator": "within",
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": [
                                        [
                                            [0.0, 0.0],
                                            [1.0, 0.0],
                                            [1.0, 1.0],
                                            [0.0, 1.0],
                                            [0.0, 0.0],
                                        ]
                                    ],
                                },
                            },
                        ],
                        "else": "a.fuel_load.1hr",
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values,
            np.array([[4.0, 2.0], [0.0, 6.0]]),
        )
        mock_spatial_condition.assert_called_once()

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_inline_spatial_condition_decodes_stringified_coordinates(
        self, mock_load_zarr, mock_get_document
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {"fuel_load.1hr": np.array([[1.0, 2.0], [3.0, 4.0]])}
        )
        coords = [
            [
                [-100.0, -100.0],
                [100.0, -100.0],
                [100.0, 100.0],
                [-100.0, 100.0],
                [-100.0, -100.0],
            ]
        ]

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                select=[
                    {
                        "output": "fuel_load.1hr",
                        "from": "a.fuel_load.1hr",
                        "conditions": [
                            {
                                "source": "geometry",
                                "operator": "within",
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": json.dumps(coords),
                                },
                            }
                        ],
                        "else": 0,
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.array([[1.0, 2.0], [3.0, 4.0]])
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_compute_nodata_propagates_to_nan(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {
                "fuel_load.1hr": np.array(
                    [[1.0, -9999.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
                )
            },
            nodata={"fuel_load.1hr": -9999.0},
        )

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "multiply",
                        "operands": ["a.fuel_load.1hr", 2],
                    }
                ],
            ),
            MagicMock(),
        )

        assert np.isnan(result["fuel_load.1hr"].values[0, 1])
        assert result["fuel_load.1hr"].values[0, 0] == 2.0

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_nodata_detected_before_unit_scaling(
        self, mock_load_zarr, mock_get_document
    ):
        # The nodata sentinel must be read from the raw band — before astype
        # and before the cm->m factor would scale -9999 to -99.99 and hide it.
        mock_get_document.return_value = (
            None,
            _snapshot(
                _grid_doc({"key": "depth_cm", "type": "continuous", "unit": "cm"})
            ),
        )
        mock_load_zarr.return_value = _make_ds(
            {"depth_cm": np.array([[100.0, -9999.0], [200.0, 300.0]])},
            nodata={"depth_cm": -9999.0},
        )

        result = compose_grid(
            _grid({"key": "depth_out", "type": "continuous", "unit": "m"}),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                compute=[
                    {
                        "output": "depth_out",
                        "operator": "add",
                        "operands": [
                            "a.depth_cm",
                            {"type": "literal", "value": 0, "unit": "cm"},
                        ],
                    }
                ],
            ),
            MagicMock(),
        )

        values = result["depth_out"].values
        assert np.isnan(values[0, 1])
        np.testing.assert_array_equal(
            values[[0, 1, 1], [0, 0, 1]], np.array([1.0, 2.0, 3.0])
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_divide_by_zero_raises(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {
                "fuel_load.1hr": np.array([[1.0, 2.0], [3.0, 4.0]]),
                "fuel_depth": np.array([[1.0, 0.0], [2.0, 2.0]]),
            }
        )

        with pytest.raises(ProcessingError) as exc_info:
            compose_grid(
                _grid({"key": "fuel_ratio", "type": "continuous", "unit": "kg/m**3"}),
                _source(
                    [{"grid_id": "grid_a", "alias": "a"}],
                    compute=[
                        {
                            "output": "fuel_ratio",
                            "operator": "divide",
                            "operands": ["a.fuel_load.1hr", "a.fuel_depth"],
                        }
                    ],
                ),
                MagicMock(),
            )

        assert exc_info.value.code == "COMPOSE_NON_FINITE_RESULT"

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_divide_by_zero_excluded_by_condition_does_not_raise(
        self, mock_load_zarr, mock_get_document
    ):
        # The zero denominator at [0, 1] makes the divide produce inf, but the
        # condition routes that cell to the fallback, so the job must succeed.
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {
                "fuel_load.1hr": np.array([[1.0, 2.0], [3.0, 4.0]]),
                "fuel_depth": np.array([[1.0, 0.0], [2.0, 2.0]]),
            }
        )

        result = compose_grid(
            _grid({"key": "fuel_ratio", "type": "continuous", "unit": "kg/m**3"}),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                compute=[
                    {
                        "output": "fuel_ratio",
                        "operator": "divide",
                        "operands": ["a.fuel_load.1hr", "a.fuel_depth"],
                        "conditions": [
                            {"band": "a.fuel_depth", "operator": "gt", "value": 0}
                        ],
                        "else": 0,
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_ratio"].values,
            np.array([[1.0, 0.0], [1.5, 2.0]]),
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_alignment_mismatch_raises(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        first = _make_ds({"fuel_load.1hr": np.ones((3, 3))})
        second = _make_ds({"fuel_load.1hr": np.ones((2, 2))})
        mock_load_zarr.side_effect = [first, second]

        with pytest.raises(ProcessingError) as exc_info:
            compose_grid(
                _grid("fuel_load.1hr"),
                _source(
                    [
                        {"grid_id": "grid_a", "alias": "a"},
                        {"grid_id": "grid_b", "alias": "b"},
                    ],
                    compute=[
                        {
                            "output": "fuel_load.1hr",
                            "operator": "add",
                            "operands": ["a.fuel_load.1hr", "b.fuel_load.1hr"],
                        }
                    ],
                ),
                MagicMock(),
            )

        assert exc_info.value.code == "COMPOSE_ALIGNMENT_MISMATCH"

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_checksum_mismatch_raises_before_loading_zarr(
        self, mock_load_zarr, mock_get_document
    ):
        mock_get_document.return_value = (
            None,
            _snapshot(_grid_doc(checksum="new-checksum")),
        )

        with pytest.raises(ProcessingError) as exc_info:
            compose_grid(
                _grid("fuel_load.1hr"),
                _source(
                    [
                        {
                            "grid_id": "grid_a",
                            "alias": "a",
                            "source_grid_checksum": "old-checksum",
                        }
                    ],
                    select=[{"output": "fuel_load.1hr", "from": "a.fuel_load.1hr"}],
                ),
                MagicMock(),
            )

        assert exc_info.value.code == "COMPOSE_INPUT_CHANGED"
        mock_load_zarr.assert_not_called()

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_incomplete_input_raises_before_loading_zarr(
        self, mock_load_zarr, mock_get_document
    ):
        mock_get_document.return_value = (
            None,
            _snapshot(_grid_doc(status="running")),
        )

        with pytest.raises(ProcessingError) as exc_info:
            compose_grid(
                _grid("fuel_load.1hr"),
                _source(
                    [{"grid_id": "grid_a", "alias": "a"}],
                    select=[{"output": "fuel_load.1hr", "from": "a.fuel_load.1hr"}],
                ),
                MagicMock(),
            )

        assert exc_info.value.code == "COMPOSE_INPUT_NOT_COMPLETED"
        mock_load_zarr.assert_not_called()

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_subnanometer_coord_drift_still_aligns(
        self, mock_load_zarr, mock_get_document
    ):
        # Sub-nanometer coordinate drift passes the 1e-9 transform tolerance but
        # would make xarray's label-based arithmetic inner-join to an empty
        # result without coordinate normalization.
        mock_get_document.return_value = (None, _snapshot())
        first = _make_ds({"fuel_load.1hr": np.full((3, 3), 2.0)})
        drifted = _make_ds({"fuel_load.1hr": np.full((3, 3), 3.0)})
        drifted = drifted.assign_coords(x=drifted["x"] + 1e-10, y=drifted["y"] + 1e-10)
        mock_load_zarr.side_effect = [first, drifted]

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [
                    {"grid_id": "grid_a", "alias": "a"},
                    {"grid_id": "grid_b", "alias": "b"},
                ],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "add",
                        "operands": ["a.fuel_load.1hr", "b.fuel_load.1hr"],
                    }
                ],
            ),
            MagicMock(),
        )

        assert result["fuel_load.1hr"].shape == (3, 3)
        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.full((3, 3), 5.0)
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_3d_input_raises(self, mock_load_zarr, mock_get_document):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_3d_ds({"bulk_density": np.ones((2, 3, 3))})

        with pytest.raises(ProcessingError) as exc_info:
            compose_grid(
                _grid("bulk_density"),
                _source(
                    [{"grid_id": "grid_a", "alias": "a"}],
                    select=[{"output": "bulk_density", "from": "a.bulk_density"}],
                ),
                MagicMock(),
            )

        assert exc_info.value.code == "COMPOSE_UNSUPPORTED_DIMENSIONALITY"


# (dtype, declared nodata value, value stored in the missing cell)
STORED_BANDS = [
    pytest.param(np.float32, np.nan, np.nan, id="float32-nan"),
    pytest.param(np.float64, np.nan, np.nan, id="float64-nan"),
    pytest.param(np.float32, -9999, -9999, id="float32-sentinel"),
    pytest.param(np.float64, -9999, -9999, id="float64-sentinel"),
    pytest.param(np.int16, -9999, -9999, id="int16-sentinel"),
    pytest.param(np.uint8, 255, 255, id="uint8-sentinel"),
    # Saving gives a float band without a nodata value a NaN one.
    pytest.param(np.float32, None, np.nan, id="float32-undeclared"),
    pytest.param(np.float32, -9999, np.nan, id="float32-nan-cell-sentinel-nodata"),
]


class TestStoredNodata:
    """Missing cells in bands that went through save_zarr and load_zarr."""

    @pytest.mark.parametrize(("dtype", "nodata", "missing"), STORED_BANDS)
    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_compute_keeps_missing_cell_missing(
        self, mock_load_zarr, mock_get_document, dtype, nodata, missing, tmp_path
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _stored(
            _make_ds(
                {"fuel_load.1hr": np.array([[1, 2], [3, missing]], dtype=dtype)},
                nodata={"fuel_load.1hr": nodata},
            ),
            tmp_path,
        )

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "add",
                        "operands": ["a.fuel_load.1hr", "a.fuel_load.1hr"],
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.array([[2.0, 4.0], [6.0, np.nan]])
        )
        assert np.isnan(result["fuel_load.1hr"].rio.nodata)

    @pytest.mark.parametrize(("dtype", "nodata", "missing"), STORED_BANDS)
    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_condition_is_false_on_missing_cell(
        self, mock_load_zarr, mock_get_document, dtype, nodata, missing, tmp_path
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _stored(
            _make_ds(
                {
                    "fuel_load.1hr": np.full((2, 2), 5.0),
                    "fuel_depth": np.array([[1, 2], [3, missing]], dtype=dtype),
                },
                nodata={"fuel_depth": nodata},
            ),
            tmp_path,
        )

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                select=[
                    {
                        "output": "fuel_load.1hr",
                        "from": "a.fuel_load.1hr",
                        "conditions": [
                            {"band": "a.fuel_depth", "operator": "ne", "value": 1}
                        ],
                        "else": 0,
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.array([[0.0, 5.0], [5.0, 0.0]])
        )

    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_integer_band_without_nodata_keeps_every_cell(
        self, mock_load_zarr, mock_get_document, tmp_path
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _stored(
            _make_ds({"fuel_load.1hr": np.array([[1, 2], [3, -9999]], dtype=np.int16)}),
            tmp_path,
        )

        result = compose_grid(
            _grid("fuel_load.1hr"),
            _source(
                [{"grid_id": "grid_a", "alias": "a"}],
                compute=[
                    {
                        "output": "fuel_load.1hr",
                        "operator": "add",
                        "operands": ["a.fuel_load.1hr", "a.fuel_load.1hr"],
                    }
                ],
            ),
            MagicMock(),
        )

        np.testing.assert_array_equal(
            result["fuel_load.1hr"].values, np.array([[2.0, 4.0], [6.0, -19998.0]])
        )


# (dtype, declared nodata value, value stored in the missing cells)
F32_NAN = (np.float32, np.nan, np.nan)
F32 = (np.float32, -9999, -9999)
I16 = (np.int16, -9999, -9999)
U8 = (np.uint8, 255, 255)
# An integer band without a nodata value has no missing cells; 7 is data.
I16_NONE = (np.int16, None, 7)

ADD_B = {"operator": "add", "operands": ["b.fuel_load.1hr", "b.fuel_load.1hr"]}


def _join(tmp_path, first, other=None, *, else_="b.fuel_load.1hr", operator=None):
    """Compose, store and read back a band that joins two sources.

    The top row comes from ``first`` and the bottom row from ``else_``. A band
    is (dtype, nodata, 2 x 3 values). ``operator`` computes on ``first``.
    """
    key = "fuel_load.1hr"
    top = np.array([[1, 1, 1], [0, 0, 0]], dtype=np.int16)
    datasets = {}
    for alias, (dtype, nodata, values) in {
        "a": first,
        "b": other or first,
    }.items():
        ds = _make_ds(
            {key: np.array(values, dtype=dtype), "fbfm": top},
            nodata=None if nodata is None else {key: nodata},
        )
        datasets[alias] = _stored(ds, tmp_path / alias)

    operation = {
        "output": key,
        "conditions": [{"band": "a.fbfm", "operator": "eq", "value": 1}],
        "else": else_,
    }
    if operator is None:
        operations = {"select": [{**operation, "from": f"a.{key}"}]}
    else:
        operands = [f"a.{key}", f"a.{key}"]
        operations = {
            "compute": [{**operation, "operator": operator, "operands": operands}]
        }

    with (
        patch(
            "griddle.handlers.compose.get_document", return_value=(None, _snapshot())
        ),
        patch("griddle.handlers.compose.load_zarr", side_effect=datasets.get),
    ):
        result = compose_grid(
            _grid(key),
            _source([{"grid_id": g, "alias": g} for g in datasets], **operations),
            MagicMock(),
        )
    return _stored(result, tmp_path / "out")[key]


def _assert_band(band, values, nodata, dtype):
    np.testing.assert_array_equal(band.values, values)
    np.testing.assert_array_equal(band.rio.nodata, nodata)
    assert band.dtype == dtype


class TestJoinedNodata:
    """Bands joined from two sources, after saving and reading back."""

    @pytest.mark.parametrize(
        ("first", "other", "nodata", "dtype"),
        [
            pytest.param(F32_NAN, F32, np.nan, np.float32, id="f32nan-f32"),
            pytest.param(F32_NAN, I16, np.nan, np.float32, id="f32nan-i16"),
            pytest.param(F32, F32_NAN, np.nan, np.float32, id="f32-f32nan"),
            pytest.param(I16, F32_NAN, np.nan, np.float32, id="i16-f32nan"),
            pytest.param(I16_NONE, F32, np.nan, np.float32, id="i16none-f32"),
            pytest.param(I16_NONE, I16, -9999, np.int16, id="i16none-i16"),
            pytest.param(U8, I16, 255, np.int16, id="u8-i16"),
            pytest.param(I16, U8, -9999, np.int16, id="i16-u8"),
            pytest.param(F32_NAN, F32_NAN, np.nan, np.float32, id="f32nan-f32nan"),
            pytest.param(F32, F32, -9999, np.float32, id="f32-f32"),
            pytest.param(F32, I16, -9999, np.float32, id="f32-i16"),
            pytest.param(I16, F32, -9999, np.float32, id="i16-f32"),
            pytest.param(I16, I16, -9999, np.int16, id="i16-i16"),
            pytest.param(F32_NAN, I16_NONE, np.nan, np.float32, id="f32nan-i16none"),
            pytest.param(F32, I16_NONE, np.nan, np.float32, id="f32-i16none"),
            pytest.param(I16_NONE, F32_NAN, np.nan, np.float32, id="i16none-f32nan"),
            pytest.param(I16, I16_NONE, -9999, np.int16, id="i16-i16none"),
        ],
    )
    def test_select_marks_missing_cells_of_both_bands(
        self, first, other, nodata, dtype, tmp_path
    ):
        a, b = first[2], other[2]
        result = _join(
            tmp_path,
            (*first[:2], [[1, 2, a], [a, 5, 6]]),
            (*other[:2], [[b, 20, 30], [40, 50, b]]),
        )

        top = 7 if first is I16_NONE else nodata
        bottom = 7 if other is I16_NONE else nodata
        _assert_band(result, [[1, 2, top], [40, 50, bottom]], nodata, dtype)

    def test_integer_bands_without_nodata_stay_without(self, tmp_path):
        result = _join(
            tmp_path,
            (np.int16, None, [[1, 2, 3], [4, 5, 6]]),
            (np.int16, None, [[10, 20, 30], [40, 50, -9999]]),
        )
        np.testing.assert_array_equal(result.values, [[1, 2, 3], [40, 50, -9999]])
        assert result.rio.nodata is None
        assert result.dtype == np.int16

    @pytest.mark.parametrize("other", [F32_NAN, F32, I16], ids=["f32nan", "f32", "i16"])
    def test_compute_marks_missing_cells_of_the_else_band(self, other, tmp_path):
        b = other[2]
        result = _join(
            tmp_path,
            (np.float32, np.nan, [[1, 2, np.nan], [np.nan, 5, 6]]),
            (*other[:2], [[b, 20, 30], [40, 50, b]]),
            operator="add",
        )
        _assert_band(result, [[2, 4, np.nan], [40, 50, np.nan]], np.nan, np.float64)

    @pytest.mark.parametrize(
        "first", [F32_NAN, F32, I16, U8], ids=["f32nan", "f32", "i16", "u8"]
    )
    def test_select_with_inline_compute_else(self, first, tmp_path):
        a = first[2]
        result = _join(
            tmp_path,
            (*first[:2], [[1, 2, a], [a, 5, 6]]),
            (np.int16, -9999, [[10, 20, 30], [40, 50, -9999]]),
            else_=ADD_B,
        )
        _assert_band(result, [[1, 2, np.nan], [80, 100, np.nan]], np.nan, np.float64)

    @pytest.mark.parametrize(
        ("first", "number", "dtype"),
        [
            pytest.param(F32_NAN, 0, np.float32, id="f32nan-0"),
            pytest.param(F32_NAN, 0.5, np.float32, id="f32nan-0.5"),
            pytest.param(F32, 0, np.float32, id="f32-0"),
            pytest.param(F32, 0.5, np.float32, id="f32-0.5"),
            pytest.param(I16, 0, np.int16, id="i16-0"),
            pytest.param(I16, 0.5, np.float64, id="i16-0.5"),
            pytest.param(U8, 0, np.uint8, id="u8-0"),
            pytest.param(U8, 0.5, np.float64, id="u8-0.5"),
            # The user marks cells missing with the band's own nodata value.
            pytest.param(F32, -9999, np.float32, id="f32-nodata"),
            pytest.param(I16, -9999, np.int16, id="i16-nodata"),
        ],
    )
    def test_select_with_number_else_keeps_the_band_nodata(
        self, first, number, dtype, tmp_path
    ):
        a = first[2]
        result = _join(tmp_path, (*first[:2], [[1, 2, a], [a, 5, 6]]), else_=number)
        _assert_band(result, [[1, 2, a], [number] * 3], first[1], dtype)

    @pytest.mark.parametrize(
        ("number", "dtype"), [(0, np.int16), (0.5, np.float64)], ids=["0", "0.5"]
    )
    def test_number_else_on_a_band_without_nodata(self, number, dtype, tmp_path):
        result = _join(tmp_path, (np.int16, None, [[1, 2, 3], [4, 5, 6]]), else_=number)
        np.testing.assert_array_equal(result.values, [[1, 2, 3], [number] * 3])
        assert result.dtype == dtype

    def test_nan_cell_of_a_sentinel_band_gets_the_output_nodata(self, tmp_path):
        result = _join(
            tmp_path,
            (np.float32, -9999, [[1, np.nan, -9999], [4, 5, 6]]),
            (np.float32, -9999, [[10, 20, 30], [40, np.nan, -9999]]),
        )
        _assert_band(result, [[1, -9999, -9999], [40, -9999, -9999]], -9999, np.float32)

    @pytest.mark.parametrize(
        ("dtype", "nodata"), [(np.uint8, 255), (np.float32, 0)], ids=["u8-255", "f32-0"]
    )
    def test_float_else_keeps_a_real_value_equal_to_the_first_nodata(
        self, dtype, nodata, tmp_path
    ):
        result = _join(
            tmp_path,
            (dtype, nodata, [[1, 2, nodata], [4, 5, 6]]),
            (np.float32, -9999, [[10, 20, 30], [40, nodata, -9999]]),
        )
        _assert_band(result, [[1, 2, np.nan], [40, nodata, np.nan]], np.nan, np.float32)

    @pytest.mark.parametrize(
        ("first", "other"),
        [
            pytest.param(
                (np.int16, 0, [[1, 2, 0], [4, 5, 6]]),
                (np.int16, -9999, [[10, 20, 30], [40, 0, -9999]]),
                id="else-holds-first-nodata",
            ),
            pytest.param(
                (np.int16, None, [[1, 2, -9999], [4, 5, 6]]),
                (np.int16, -9999, [[10, 20, 30], [40, 50, -9999]]),
                id="first-holds-else-nodata",
            ),
        ],
    )
    def test_integer_value_equal_to_the_output_nodata_raises(
        self, first, other, tmp_path
    ):
        with pytest.raises(ProcessingError) as exc_info:
            _join(tmp_path, first, other)
        assert exc_info.value.code == "COMPOSE_NODATA_CONFLICT"

    def test_unused_integer_value_equal_to_the_output_nodata_is_ignored(self, tmp_path):
        result = _join(
            tmp_path,
            (np.int16, 0, [[1, 2, 0], [4, 5, 6]]),
            (np.int16, -9999, [[0, 0, 0], [40, 50, -9999]]),
        )
        _assert_band(result, [[1, 2, 0], [40, 50, 0]], 0, np.int16)


class TestElseNumberRange:
    """An `else` number outside the range of an integer source band."""

    @pytest.mark.parametrize(
        ("dtype", "nodata", "number"),
        [
            (np.uint8, 255, 300),
            (np.uint8, 255, 256),
            (np.uint8, 255, -1),
            (np.uint8, None, -9999),
            (np.int16, -9999, 40000),
            (np.int16, None, 32768),
            (np.int16, None, -32769),
            (np.int32, None, 2**31),
            (np.int64, None, 2**63),
        ],
    )
    def test_number_outside_the_band_range_raises(
        self, dtype, nodata, number, tmp_path
    ):
        with pytest.raises(ProcessingError) as exc_info:
            _join(tmp_path, (dtype, nodata, [[1, 2, 3], [4, 5, 6]]), else_=number)

        error = exc_info.value
        assert error.code == "BAND_VALUE_OUT_OF_RANGE"
        band_range = f"from {np.iinfo(dtype).min} to {np.iinfo(dtype).max}"
        assert "'fuel_load.1hr'" in error.message
        assert f"cannot store {number:.15g}." in error.message
        assert band_range in error.message
        assert band_range in error.suggestion

    def test_typed_literal_outside_the_band_range_raises(self, tmp_path):
        with pytest.raises(ProcessingError) as exc_info:
            _join(
                tmp_path,
                (np.uint8, 255, [[1, 2, 3], [4, 5, 6]]),
                else_={"type": "literal", "value": 300, "unit": "kg/m**2"},
            )
        assert exc_info.value.code == "BAND_VALUE_OUT_OF_RANGE"

    @pytest.mark.parametrize(
        "threshold", [0, 2, 9], ids=["no-cell", "some-cells", "every-cell"]
    )
    @patch("griddle.handlers.compose.get_document")
    @patch("griddle.handlers.compose.load_zarr")
    def test_raises_whichever_cells_use_the_number(
        self, mock_load_zarr, mock_get_document, threshold
    ):
        mock_get_document.return_value = (None, _snapshot())
        mock_load_zarr.return_value = _make_ds(
            {
                "fbfm": np.array([[101, 102], [103, 104]], dtype=np.uint8),
                "fuel_load.1hr": np.array([[1.0, 2.0], [3.0, 4.0]]),
            }
        )

        with pytest.raises(ProcessingError) as exc_info:
            compose_grid(
                _grid({"key": "fbfm", "type": "categorical", "unit": None}),
                _source(
                    [{"grid_id": "grid_a", "alias": "a"}],
                    select=[
                        {
                            "output": "fbfm",
                            "from": "a.fbfm",
                            "conditions": [
                                {
                                    "band": "a.fuel_load.1hr",
                                    "operator": "gt",
                                    "value": threshold,
                                }
                            ],
                            "else": -9999,
                        }
                    ],
                ),
                MagicMock(),
            )
        assert exc_info.value.code == "BAND_VALUE_OUT_OF_RANGE"

    @pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32, np.int64])
    @pytest.mark.parametrize("end", ["min", "max"])
    def test_both_ends_of_the_band_range_are_kept(self, dtype, end, tmp_path):
        number = getattr(np.iinfo(dtype), end)
        result = _join(tmp_path, (dtype, None, [[1, 2, 3], [4, 5, 6]]), else_=number)
        np.testing.assert_array_equal(result.values, [[1, 2, 3], [number] * 3])
        assert result.rio.nodata is None
        assert result.dtype == dtype

    @pytest.mark.parametrize("number", [300.0, 300.5, -9999.0])
    def test_float_outside_the_band_range_gives_a_float_band(self, number, tmp_path):
        result = _join(
            tmp_path, (np.uint8, 255, [[1, 2, 255], [4, 5, 6]]), else_=number
        )
        _assert_band(result, [[1, 2, 255], [number] * 3], 255, np.float64)

    @pytest.mark.parametrize("number", [300, -9999])
    def test_compute_on_an_integer_band_keeps_the_number(self, number, tmp_path):
        result = _join(
            tmp_path,
            (np.uint8, 255, [[1, 2, 255], [4, 5, 6]]),
            else_=number,
            operator="add",
        )
        _assert_band(result, [[2, 4, np.nan], [number] * 3], np.nan, np.float64)
