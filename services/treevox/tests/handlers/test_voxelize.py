"""Unit tests for treevox.handlers.voxelize — voxelize_inventory + its stages.

Each stage of `voxelize_inventory` is testable in isolation thanks to the
decomposition (_load_inventory_dataframe, _plan_grid_layout,
_prepare_tree_chunks, _build_payloads, _process_batch, _run_voxelization_batches,
_build_voxelization_result). Full-flow tests additionally verify the stages
wire together correctly with all I/O + mp mocked out.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from treevox._worker import run as worker_run
from treevox.errors import ProcessingError
from treevox.handlers import voxelize as handler
from treevox.handlers.voxelize import (
    DEFAULT_MAX_WORKERS,
    GridLayout,
    VoxelizationResult,
    _pick_worker_count,
    voxelize_inventory,
)

# Fixtures


def _fake_domain():
    return SimpleNamespace(
        total_bounds=np.array([0.0, 0.0, 100.0, 100.0]),
        crs="EPSG:32610",
    )


def _base_grid(bands=None, seed=42):
    return {
        "id": "g1",
        "domain_id": "d1",
        "source": {
            "operation": "voxelize",
            "input": "inventory",
            "entity": "tree",
            "source_inventory_id": "inv1",
            "resolution": (1.0, 1.0, 1.0),
            "crown_profile_model": "purves",
            "biomass_source": {
                "type": "allometry",
                "equations": "nsvb",
                "components": ["foliage"],
                "component_states": {"foliage": {"live": 1.0, "dead": 0.0}},
            },
            "moisture_model": {"live": {"method": "uniform", "value": 100.0}},
            "seed": seed,
        },
        "bands": bands or [{"key": "volume_fraction"}],
    }


def _sample_df(n=1, height=5.0):
    return pd.DataFrame(
        {
            "x": [50.0] * n,
            "y": [50.0] * n,
            "fia_species_code": [131] * n,
            "fia_status_code": [1] * n,
            "dbh": [20.0] * n,
            "height": [height] * n,
            "crown_base_height": [0.5 * height] * n,
        }
    )


# _pick_worker_count


class TestPickWorkerCount:
    def test_returns_at_least_one(self):
        assert _pick_worker_count() >= 1

    def test_capped_at_default_max(self, monkeypatch):
        # Pretend we have many CPUs and tons of memory.
        monkeypatch.setattr(
            os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False
        )

        class FakeFile:
            def __enter__(self):
                return iter(["MemAvailable: 10485760 kB\n"])  # 10 GB

            def __exit__(self, *a):
                pass

        monkeypatch.setattr("builtins.open", lambda *a, **kw: FakeFile())
        assert _pick_worker_count() <= DEFAULT_MAX_WORKERS


# Individual stage tests — these are the main payoff of the decomposition:
# each stage is a small, pure-ish function we can exercise directly.


class TestLoadInventoryDataframe:
    """`read_inventory` pushes `fia_status_code == 1` into the parquet read,
    so the mocked return values here already contain only live trees."""

    @patch("treevox.handlers.voxelize.read_inventory")
    def test_keeps_inventory_tree_ids(self, mock_read):
        """The inventory's tree_id is kept unchanged, not renumbered (#611)."""
        mock_read.return_value = pd.DataFrame(
            {
                "tree_id": np.array([3, 17, 42], dtype="int32"),
                "x": [1.0, 2.0, 3.0],
                "y": [1.0, 2.0, 3.0],
                "fia_species_code": [131, 131, 131],
                "fia_status_code": [1, 1, 1],
                "dbh": [20.0, 22.0, 25.0],
                "height": [15.0, 15.0, 15.0],
                "crown_base_height": [9.0, 9.0, 9.0],
            }
        )
        source = _base_grid()["source"]
        df = handler._load_inventory_dataframe(source, lambda *a, **k: None)
        assert mock_read.call_args.kwargs["include_tree_id"] is True
        assert list(df["tree_id"]) == [3, 17, 42]
        assert df["tree_id"].dtype == np.int32

    @patch("treevox.handlers.voxelize.read_inventory")
    def test_no_live_trees_raises_empty_inventory(self, mock_read):
        mock_read.return_value = _sample_df().iloc[0:0]
        with pytest.raises(ProcessingError) as exc:
            handler._load_inventory_dataframe(
                _base_grid()["source"], lambda *a, **k: None
            )
        assert exc.value.code == "EMPTY_INVENTORY"


class TestPlanGridLayout:
    def test_builds_chunk_locations_in_block_order(self):
        layout = handler._plan_grid_layout(
            _base_grid(), _fake_domain(), _sample_df(height=5.0)
        )
        assert isinstance(layout, GridLayout)
        assert layout.chunk_xy > 0
        assert layout.chunk_shape == (
            layout.dims["nz"],
            layout.chunk_xy,
            layout.chunk_xy,
        )
        assert all(isinstance(loc, tuple) for loc in layout.chunk_locations)

    def test_chunk_xy_clamped_to_grid_when_domain_tiny(self):
        """A small domain with a larger nominal chunk should clamp to nx/ny."""
        tiny_domain = SimpleNamespace(
            total_bounds=np.array([0.0, 0.0, 10.0, 10.0]),
            crs="EPSG:32610",
        )
        layout = handler._plan_grid_layout(
            _base_grid(), tiny_domain, _sample_df(height=5.0)
        )
        assert layout.chunk_xy <= layout.dims["nx"]
        assert layout.chunk_xy <= layout.dims["ny"]

    def test_invalid_resolution_maps_to_processing_error(self):
        grid = _base_grid()
        grid["source"]["resolution"] = (0.0, 0.0, 1.0)
        with pytest.raises(ProcessingError) as exc:
            handler._plan_grid_layout(grid, _fake_domain(), _sample_df())
        assert exc.value.code == "INVALID_RESOLUTION"

    def test_crown_wider_than_max_halo_raises(self):
        grid = _base_grid()
        grid["source"]["max_crown_radius_source"] = {
            "type": "inventory_column",
            "column": "crown_radius",
        }
        df = _sample_df().assign(crown_radius=1e6)
        with pytest.raises(ProcessingError) as exc:
            handler._plan_grid_layout(grid, _fake_domain(), df)
        assert exc.value.code == "CROWN_TOO_WIDE"

    def test_crown_at_max_halo_is_allowed(self):
        grid = _base_grid()
        grid["source"]["max_crown_radius_source"] = {
            "type": "inventory_column",
            "column": "crown_radius",
        }
        df = _sample_df().assign(crown_radius=float(handler.voxelize.MAX_HALO_CELLS))
        layout = handler._plan_grid_layout(grid, _fake_domain(), df)
        assert layout.halo_cells == handler.voxelize.MAX_HALO_CELLS


class TestPrepareTreeChunks:
    def test_attaches_cache_key_and_chunk_columns(self):
        df = _sample_df(n=3, height=10.0)
        layout = handler._plan_grid_layout(_base_grid(), _fake_domain(), df)
        out = handler._prepare_tree_chunks(df, layout)
        assert "_cache_key" in out.columns
        assert "row_chunk" in out.columns
        assert "col_chunk" in out.columns
        assert len(out) == 3

    def test_does_not_mutate_input(self):
        df = _sample_df(n=2)
        layout = handler._plan_grid_layout(_base_grid(), _fake_domain(), df)
        _ = handler._prepare_tree_chunks(df, layout)
        assert "_cache_key" not in df.columns


class TestBuildVoxelizationResult:
    def test_shape_and_georeference_populated(self):
        df = _sample_df(height=5.0)
        layout = handler._plan_grid_layout(_base_grid(), _fake_domain(), df)
        result = handler._build_voxelization_result(layout, "gs://x/g1")
        assert isinstance(result, VoxelizationResult)
        assert result.gcs_path == "gs://x/g1"
        assert result.georeference["shape"] == [
            layout.dims["nz"],
            layout.dims["ny"],
            layout.dims["nx"],
        ]
        assert result.chunk_shape == list(layout.chunk_shape)


class TestBuildPayloads:
    def test_payload_per_chunk_with_expected_keys(self):
        df = _sample_df(n=4, height=5.0)
        grid = _base_grid()
        layout = handler._plan_grid_layout(grid, _fake_domain(), df)
        df_prepared = handler._prepare_tree_chunks(df, layout)

        batch = layout.chunk_locations[:1]
        dims = layout.dims
        union_y, union_x = (
            slice(0, dims["ny"]),
            slice(0, dims["nx"]),
        )
        union_ds = xr.Dataset(
            {
                "volume_fraction": (
                    ("z", "y", "x"),
                    np.zeros((dims["nz"], dims["ny"], dims["nx"]), dtype="float32"),
                )
            }
        )

        chunk_indices = df_prepared.groupby(
            ["row_chunk", "col_chunk"], sort=False
        ).indices
        payloads = handler._build_payloads(
            batch,
            union_ds,
            union_y,
            union_x,
            df_prepared,
            chunk_indices,
            layout,
            grid["source"],
            "g1",
        )
        assert len(payloads) == 1
        p = payloads[0]
        for key in (
            "chunk_location",
            "buffers",
            "trees",
            "hr",
            "vr",
            "x_origin",
            "y_origin",
            "source_config",
            "chunk_y_start",
            "chunk_x_start",
            "y_slice",
            "x_slice",
            "rng_seed",
        ):
            assert key in p, f"missing key {key}"
        assert "volume_fraction" in p["buffers"]


# _chunk_relative_slices, _materialize_chunk_buffer, _chunk_rng_seed


class TestChunkRelativeSlices:
    def test_single_chunk_union_matches_chunk(self):
        """Union equals chunk halo → rel slices start at 0."""
        rel_y, rel_x = handler._chunk_relative_slices(
            slice(990, 2010),
            slice(990, 2010),
            slice(990, 2010),
            slice(990, 2010),
        )
        assert (rel_y.start, rel_y.stop) == (0, 1020)
        assert (rel_x.start, rel_x.stop) == (0, 1020)

    def test_second_chunk_offset_from_union_origin(self):
        """A chunk whose halo starts 1000 cells into the union → rel.start=1000."""
        rel_y, rel_x = handler._chunk_relative_slices(
            chunk_y=slice(1000, 2010),
            chunk_x=slice(0, 1010),
            union_y=slice(0, 2010),
            union_x=slice(0, 1010),
        )
        assert (rel_y.start, rel_y.stop) == (1000, 2010)
        assert (rel_x.start, rel_x.stop) == (0, 1010)

    def test_chunk_span_preserved(self):
        """rel.stop - rel.start == chunk.stop - chunk.start on each axis."""
        rel_y, rel_x = handler._chunk_relative_slices(
            slice(500, 750),
            slice(100, 200),
            slice(0, 1000),
            slice(0, 500),
        )
        assert rel_y.stop - rel_y.start == 250
        assert rel_x.stop - rel_x.start == 100

    def test_chunk_y_before_union_raises(self):
        with pytest.raises(ProcessingError) as exc:
            handler._chunk_relative_slices(
                slice(-5, 100),
                slice(0, 100),
                slice(0, 200),
                slice(0, 200),
            )
        assert exc.value.code == "BATCH_SLICE_MISMATCH"
        assert "y-slice" in exc.value.message

    def test_chunk_y_extends_past_union_raises(self):
        with pytest.raises(ProcessingError) as exc:
            handler._chunk_relative_slices(
                slice(0, 300),
                slice(0, 100),
                slice(0, 200),
                slice(0, 200),
            )
        assert exc.value.code == "BATCH_SLICE_MISMATCH"

    def test_chunk_x_out_of_bounds_raises(self):
        """Containment is enforced on x-axis too."""
        with pytest.raises(ProcessingError) as exc:
            handler._chunk_relative_slices(
                slice(0, 100),
                slice(-1, 100),
                slice(0, 200),
                slice(0, 200),
            )
        assert exc.value.code == "BATCH_SLICE_MISMATCH"
        assert "x-slice" in exc.value.message


class TestMaterializeChunkBuffer:
    def _union(self, shape=(2, 20, 20), keys=("volume_fraction", "tree_id")):
        data_vars = {}
        for k in keys:
            dtype, fill = handler.storage.BAND_SPECS[k]
            data_vars[k] = (("z", "y", "x"), np.full(shape, fill, dtype=dtype))
        return xr.Dataset(data_vars)

    def test_shape_match_returns_coerced_copy(self):
        """Slice matches expected_shape → plain copy with band dtype."""
        union = self._union()
        buf = handler._materialize_chunk_buffer(
            union,
            "volume_fraction",
            rel_y=slice(5, 15),
            rel_x=slice(5, 15),
            expected_shape=(2, 10, 10),
        )
        assert buf.shape == (2, 10, 10)
        assert buf.dtype == np.float32
        # Independent buffer — mutations do not propagate back to union.
        buf[0, 0, 0] = 1.0
        assert union["volume_fraction"].values[0, 5, 5] == 0.0

    def test_band_dtype_takes_precedence(self):
        """Output dtype comes from BAND_SPECS, not from the union variable."""
        union = xr.Dataset(
            {
                "tree_id": (
                    ("z", "y", "x"),
                    np.full((2, 10, 10), -1, dtype="int64"),  # mismatched dtype
                )
            }
        )
        buf = handler._materialize_chunk_buffer(
            union,
            "tree_id",
            rel_y=slice(0, 10),
            rel_x=slice(0, 10),
            expected_shape=(2, 10, 10),
        )
        assert buf.dtype == np.int32
        assert (buf == -1).all()

    def test_fill_values_preserved_on_slice(self):
        """tree_id cells carry fill=0 after slice/copy."""
        union = self._union(keys=("tree_id",))
        buf = handler._materialize_chunk_buffer(
            union,
            "tree_id",
            rel_y=slice(0, 5),
            rel_x=slice(0, 5),
            expected_shape=(2, 5, 5),
        )
        assert (buf == 0).all()

    def test_smaller_slice_pads_with_fill_and_warns(self):
        """Union slice smaller than expected → trailing cells filled, warning logged.

        Uses a direct logger mock rather than caplog because the treevox
        package logger sets `propagate=False` in main.py, so warnings don't
        bubble to pytest's root-level caplog handler once main is imported.
        """
        union = self._union(shape=(2, 10, 10), keys=("volume_fraction",))
        with patch.object(handler, "logger") as mock_logger:
            buf = handler._materialize_chunk_buffer(
                union,
                "volume_fraction",
                rel_y=slice(0, 10),
                rel_x=slice(0, 10),
                expected_shape=(2, 12, 12),
            )
        assert buf.shape == (2, 12, 12)
        # Leading cells copied; trailing cells filled with 0.0.
        assert (buf[:, :10, :10] == 0.0).all()
        assert (buf[:, 10:, :] == 0.0).all()
        mock_logger.warning.assert_called_once()
        assert "smaller than expected" in mock_logger.warning.call_args[0][0]

    def test_padding_uses_band_specific_fill(self):
        """Irradiance pads with NaN, not 0."""
        key = "irradiance.canopy.relative"
        union = self._union(shape=(2, 10, 10), keys=(key,))
        buf = handler._materialize_chunk_buffer(
            union,
            key,
            rel_y=slice(0, 10),
            rel_x=slice(0, 10),
            expected_shape=(2, 12, 12),
        )
        assert np.isnan(buf[:, 10:, :]).all()
        assert np.isnan(buf[:, :, 10:]).all()

    def test_larger_slice_raises_union_shape_mismatch(self):
        """Union slice larger than expected → refuse to truncate."""
        union = self._union(shape=(2, 20, 20), keys=("volume_fraction",))
        with pytest.raises(ProcessingError) as exc:
            handler._materialize_chunk_buffer(
                union,
                "volume_fraction",
                rel_y=slice(0, 15),
                rel_x=slice(0, 15),
                expected_shape=(2, 10, 10),
            )
        assert exc.value.code == "UNION_SHAPE_MISMATCH"
        assert "refusing to truncate" in exc.value.message


class TestChunkRngSeed:
    def test_same_inputs_produce_same_seed(self):
        a = handler._chunk_rng_seed(42, 3, 7)
        b = handler._chunk_rng_seed(42, 3, 7)
        assert a == b

    def test_different_row_col_produce_different_seeds(self):
        base = handler._chunk_rng_seed(42, 0, 0)
        assert base != handler._chunk_rng_seed(42, 0, 1)
        assert base != handler._chunk_rng_seed(42, 1, 0)

    def test_different_base_seed_produces_different_seed(self):
        """Same (row, col), different base seeds → different chunk seeds."""
        assert handler._chunk_rng_seed(42, 0, 0) != (handler._chunk_rng_seed(43, 0, 0))

    def test_seed_is_uint32_range(self):
        for r, c in [(0, 0), (999, 999), (-1, -1)]:
            seed = handler._chunk_rng_seed(12345, r, c)
            assert 0 <= seed < 2**32

    def test_deterministic_across_python_processes(self):
        """CRC32-based seed must NOT depend on PYTHONHASHSEED.

        Spawns a fresh Python process with a random hash seed and checks
        that it computes the same value. Guards against regressing to
        `hash()`-based derivation.
        """
        import subprocess
        import sys

        expected = handler._chunk_rng_seed(42, 3, 7)
        script = (
            "from treevox.handlers.voxelize import _chunk_rng_seed; "
            "print(_chunk_rng_seed(42, 3, 7))"
        )
        env = dict(os.environ, PYTHONHASHSEED="random")
        out = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        assert int(out.stdout.strip()) == expected

    def test_feeds_default_rng_without_error(self):
        """The seed is accepted by `np.random.default_rng`."""
        seed = handler._chunk_rng_seed(42, 3, 7)
        rng = np.random.default_rng(seed)
        assert rng.random() is not None


class TestResolveBaseSeed:
    def test_uses_source_seed_when_present(self):
        source = {"seed": 12345}
        assert handler._resolve_base_seed(source, "grid-abc") == 12345

    def test_accepts_large_seed_values(self):
        """API allows any int; _resolve_base_seed must pass it through as int."""
        source = {"seed": 999_999_999}
        assert handler._resolve_base_seed(source, "grid-abc") == 999_999_999

    def test_coerces_to_int(self):
        """String seed (e.g. from a JSON-without-type-coercion source) → int."""
        source = {"seed": "42"}
        assert handler._resolve_base_seed(source, "grid-abc") == 42

    def test_missing_seed_falls_back_to_grid_id_hash(self):
        """Legacy grids pre-dating the seed field still work."""
        with patch.object(handler, "logger") as mock_logger:
            result = handler._resolve_base_seed({}, "legacy-grid-id")
        expected = handler.zlib.crc32(b"legacy-grid-id")
        assert result == expected
        mock_logger.warning.assert_called_once()
        assert "no `seed` field" in mock_logger.warning.call_args[0][0]

    def test_null_seed_also_falls_back(self):
        """Explicit null (JSON → Python None) takes the fallback path, not a crash."""
        with patch.object(handler, "logger"):
            result = handler._resolve_base_seed({"seed": None}, "legacy-grid-id")
        assert result == handler.zlib.crc32(b"legacy-grid-id")

    def test_fallback_is_deterministic_for_same_grid_id(self):
        """Legacy grids still re-run reproducibly against their own grid_id."""
        with patch.object(handler, "logger"):
            a = handler._resolve_base_seed({}, "g1")
            b = handler._resolve_base_seed({}, "g1")
        assert a == b


# _build_payloads (integration with helpers)


class TestBuildPayloadsZeroTrees:
    def test_chunk_with_no_trees_gets_empty_frame_with_schema(self):
        """groupby().indices omits empty chunks → df.iloc[0:0] preserves columns."""
        df = _sample_df(n=1, height=5.0)
        grid = _base_grid()
        layout = handler._plan_grid_layout(grid, _fake_domain(), df)
        # Real inventories carry tree_id; give the test frame the same schema.
        df = df.assign(tree_id=np.arange(len(df), dtype="int32"))
        df_prepared = handler._prepare_tree_chunks(df, layout)

        batch = [layout.chunk_locations[0]]
        dims = layout.dims
        chunk_y, chunk_x = handler.voxelize.chunk_slice(
            batch[0],
            dims["ny"],
            dims["nx"],
            layout.chunk_xy,
            overlap_cells=layout.halo_cells,
        )
        union_ds = xr.Dataset(
            {
                "volume_fraction": (
                    ("z", "y", "x"),
                    np.zeros(
                        (
                            dims["nz"],
                            chunk_y.stop - chunk_y.start,
                            chunk_x.stop - chunk_x.start,
                        ),
                        dtype="float32",
                    ),
                )
            }
        )
        # Empty chunk_indices dict — simulates a chunk whose (row, col) has no
        # trees, which is the `chunk_indices.get(...) is None` branch.
        chunk_indices: dict = {}

        payloads = handler._build_payloads(
            batch,
            union_ds,
            chunk_y,
            chunk_x,
            df_prepared,
            chunk_indices,
            layout,
            grid["source"],
            "g1",
        )
        assert len(payloads) == 1
        assert len(payloads[0]["trees"]) == 0
        for col in ("fia_species_code", "dbh", "height", "tree_id", "_cache_key"):
            assert col in payloads[0]["trees"].columns


# Full-flow integration tests for voxelize_inventory with mocks.


class TestVoxelizeInventoryFlow:
    @patch("treevox.handlers.voxelize.storage.consolidate_metadata")
    @patch("treevox.handlers.voxelize.storage.write_union")
    @patch("treevox.handlers.voxelize.storage.masked_merge")
    @patch("treevox.handlers.voxelize.storage.read_union")
    @patch("treevox.handlers.voxelize.storage.init_store")
    @patch("treevox.handlers.voxelize.read_inventory")
    def test_happy_path_calls_expected_stages(
        self,
        mock_read_inv,
        mock_init,
        mock_read,
        mock_merge,
        mock_write,
        mock_consolidate,
    ):
        mock_read_inv.return_value = _sample_df(height=5.0)
        ds = xr.Dataset(
            {
                "volume_fraction": (
                    ("z", "y", "x"),
                    np.zeros((5, 100, 100), dtype="float32"),
                )
            }
        )
        mock_read.return_value = ds
        mock_merge.return_value = ds

        with (
            patch("treevox.handlers.voxelize.voxelize.CHUNK_SIZE_HORIZONTAL", 20),
            patch(
                "treevox.handlers.voxelize.multiprocessing.get_context"
            ) as mock_get_ctx,
        ):
            fake_pool = MagicMock()
            fake_pool.__enter__.return_value = fake_pool
            fake_pool.__exit__.return_value = False

            def fake_map(fn, payloads):
                return [
                    {
                        "chunk_location": p["chunk_location"],
                        "buffers": p["buffers"],
                        "y_slice": p["y_slice"],
                        "x_slice": p["x_slice"],
                    }
                    for p in payloads
                ]

            fake_pool.map.side_effect = fake_map
            fake_ctx = MagicMock()
            fake_ctx.Pool.return_value = fake_pool
            mock_get_ctx.return_value = fake_ctx

            progress_calls = []

            def progress(msg, pct=None):
                progress_calls.append((msg, pct))

            result = voxelize_inventory(_base_grid(), _fake_domain(), progress)

        assert isinstance(result, VoxelizationResult)
        assert len(result.chunk_shape) == 3
        assert mock_init.call_count == 1
        # init_store writes consolidated metadata directly (via
        # to_zarr(consolidated=True)); no separate end-of-job call.
        mock_consolidate.assert_not_called()
        msgs = [m for m, _ in progress_calls]
        assert any("Loading" in m for m in msgs)
        assert any("Initializing" in m for m in msgs)
        assert any("Finalizing" in m for m in msgs)

    @patch("lib.inventory_io._inventory_column_names", return_value=None)
    @patch("treevox.handlers.voxelize.read_inventory")
    def test_null_morphology_fails_instead_of_thinning(self, mock_read_inv, _schema):
        df = _sample_df()
        df.loc[df.index[0], "dbh"] = None
        mock_read_inv.return_value = df
        with pytest.raises(ProcessingError) as exc:
            voxelize_inventory(_base_grid(), _fake_domain(), lambda *a, **k: None)
        assert exc.value.code == "INCOMPLETE_INVENTORY"
        assert (
            "POST /domains/d1/inventories/tree/allometry/gdam with body "
            '{"source_tree_inventory_id": "inv1", "impute_columns": ["dbh"]}'
        ) in exc.value.suggestion
        assert mock_read_inv.call_args.kwargs["domain_id"] == "d1"

    @patch("treevox.handlers.voxelize.storage.consolidate_metadata")
    @patch("treevox.handlers.voxelize.storage.write_union")
    @patch("treevox.handlers.voxelize.storage.masked_merge")
    @patch("treevox.handlers.voxelize.storage.read_union")
    @patch("treevox.handlers.voxelize.storage.init_store")
    @patch("treevox.handlers.voxelize.read_inventory")
    def test_worker_error_surfaces_as_voxelization_failed(
        self,
        mock_read_inv,
        mock_init,
        mock_read,
        mock_merge,
        mock_write,
        mock_consolidate,
    ):
        mock_read_inv.return_value = _sample_df(height=5.0)
        mock_read.return_value = xr.Dataset(
            {
                "volume_fraction": (
                    ("z", "y", "x"),
                    np.zeros((5, 100, 100), dtype="float32"),
                )
            }
        )

        with patch(
            "treevox.handlers.voxelize.multiprocessing.get_context"
        ) as mock_get_ctx:
            fake_pool = MagicMock()
            fake_pool.__enter__.return_value = fake_pool
            fake_pool.__exit__.return_value = False
            fake_pool.map.return_value = [{"chunk_location": (0, 0), "error": "boom"}]
            fake_ctx = MagicMock()
            fake_ctx.Pool.return_value = fake_pool
            mock_get_ctx.return_value = fake_ctx

            with pytest.raises(ProcessingError) as exc:
                voxelize_inventory(_base_grid(), _fake_domain(), lambda *a, **k: None)
        assert exc.value.code == "VOXELIZATION_FAILED"

    @patch("treevox.handlers.voxelize.storage.consolidate_metadata")
    @patch("treevox.handlers.voxelize.storage.write_union")
    @patch("treevox.handlers.voxelize.storage.masked_merge")
    @patch("treevox.handlers.voxelize.storage.read_union")
    @patch("treevox.handlers.voxelize.storage.init_store")
    @patch("treevox.handlers.voxelize.read_inventory")
    def test_worker_not_implemented_error_preserves_code(
        self,
        mock_read_inv,
        mock_init,
        mock_read,
        mock_merge,
        mock_write,
        mock_consolidate,
    ):
        mock_read_inv.return_value = _sample_df(height=5.0)
        mock_read.return_value = xr.Dataset(
            {
                "bulk_density.fine.live": (
                    ("z", "y", "x"),
                    np.zeros((5, 100, 100), dtype="float32"),
                )
            }
        )

        with (
            patch("treevox.handlers.voxelize.voxelize.CHUNK_SIZE_HORIZONTAL", 20),
            patch(
                "treevox.handlers.voxelize.multiprocessing.get_context"
            ) as mock_get_ctx,
        ):
            fake_pool = MagicMock()
            fake_pool.__enter__.return_value = fake_pool
            fake_pool.__exit__.return_value = False
            fake_pool.map.return_value = [
                {
                    "chunk_location": (0, 0),
                    "error_code": "BIOMASS_COMPONENT_NOT_IMPLEMENTED",
                    "error_message": "Treevox does not yet support fine biomass distribution.",
                    "error": "NotImplementedError: fine",
                }
            ]
            fake_ctx = MagicMock()
            fake_ctx.Pool.return_value = fake_pool
            mock_get_ctx.return_value = fake_ctx

            grid = _base_grid(bands=[{"key": "bulk_density.fine.live"}])
            with pytest.raises(ProcessingError) as exc:
                voxelize_inventory(grid, _fake_domain(), lambda *a, **k: None)

        assert exc.value.code == "BIOMASS_COMPONENT_NOT_IMPLEMENTED"
        assert "fine" in exc.value.message


class TestPersistentPool:
    @patch("treevox.handlers.voxelize.storage.consolidate_metadata")
    @patch("treevox.handlers.voxelize.storage.write_union")
    @patch("treevox.handlers.voxelize.storage.masked_merge")
    @patch("treevox.handlers.voxelize.storage.read_union")
    @patch("treevox.handlers.voxelize.storage.init_store")
    @patch("treevox.handlers.voxelize.read_inventory")
    def test_pool_instantiated_exactly_once(
        self,
        mock_download,
        mock_init,
        mock_read,
        mock_merge,
        mock_write,
        mock_consolidate,
    ):
        """A job with multiple batches must create Pool only once."""
        mock_download.return_value = _sample_df(height=5.0)
        mock_read.return_value = xr.Dataset(
            {
                "volume_fraction": (
                    ("z", "y", "x"),
                    np.zeros((5, 100, 100), dtype="float32"),
                )
            }
        )
        mock_merge.side_effect = lambda union_ds, *a, **kw: union_ds

        with (
            patch("treevox.handlers.voxelize.voxelize.CHUNK_SIZE_HORIZONTAL", 20),
            patch(
                "treevox.handlers.voxelize.multiprocessing.get_context"
            ) as mock_get_ctx,
        ):
            fake_pool = MagicMock()
            fake_pool.__enter__.return_value = fake_pool
            fake_pool.__exit__.return_value = False

            def fake_map(fn, payloads):
                return [
                    {
                        "chunk_location": p["chunk_location"],
                        "buffers": p["buffers"],
                        "y_slice": p["y_slice"],
                        "x_slice": p["x_slice"],
                    }
                    for p in payloads
                ]

            fake_pool.map.side_effect = fake_map
            fake_ctx = MagicMock()
            fake_ctx.Pool.return_value = fake_pool
            mock_get_ctx.return_value = fake_ctx

            voxelize_inventory(_base_grid(), _fake_domain(), lambda *a, **k: None)

            assert fake_ctx.Pool.call_count == 1
            assert fake_pool.map.call_count > 1


# End-to-end halo + masked_merge exercise for one batch.
#
# Runs the per-batch pipeline _build_payloads → _worker.run → masked_merge
# in-process (no Pool, no GCS). This is the main architectural invariant
# of v2 — trees near a chunk seam must render into the neighbor's halo
# and the merge must stitch those halo cells back into the union so the
# eventual zarr write covers both chunks. Unit-level because pure compute.


class TestHaloMergeAcrossChunks:
    def _patch_fastfuels(self, monkeypatch, biomass_shape=(2, 5, 5), biomass_value=1.0):
        """Replace fastfuels-core with deterministic stand-ins.

        Same pattern as TestBuildChunkCache — we care about the halo
        plumbing, not fastfuels internals.
        """
        from treevox import voxelize as vmod

        mask = np.ones(biomass_shape, dtype="float32")

        def fake_build_tree(row, source_config):
            return SimpleNamespace(
                crown_base_height=1.0,
                foliage_sav=2000.0,
                specific_leaf_area=5.0,
                species_code=131,
            )

        class FakeVT:
            def __init__(self, tree, sampled, hr, vr):
                self._mask = sampled

            def distribute_biomass(self):
                return self._mask * biomass_value

        monkeypatch.setattr(vmod, "build_tree", fake_build_tree)
        monkeypatch.setattr(
            vmod, "discretize_crown_profile", lambda *a, **kw: mask.copy()
        )
        monkeypatch.setattr(
            vmod,
            "compute_crown_probability_field",
            lambda m, **kw: (m, int(np.count_nonzero(m))),
        )
        monkeypatch.setattr(
            vmod, "sample_occupancy", lambda m, field, n, **kw: m.copy()
        )
        monkeypatch.setattr(vmod, "VoxelizedTree", FakeVT)

    def _build_union(self, layout, batch, keys):
        """Build an all-fill union Dataset covering the batch's halo."""
        from treevox import storage

        union_y, union_x = handler.voxelize.batch_union_slices(
            batch,
            layout.dims["ny"],
            layout.dims["nx"],
            layout.chunk_xy,
            overlap_cells=layout.halo_cells,
        )
        span_y = union_y.stop - union_y.start
        span_x = union_x.stop - union_x.start
        data_vars = {}
        for k in keys:
            dtype, fill = storage.BAND_SPECS[k]
            data_vars[k] = (
                ("z", "y", "x"),
                np.full((layout.dims["nz"], span_y, span_x), fill, dtype=dtype),
            )
        return xr.Dataset(data_vars), union_y, union_x

    def _tiny_domain(self, nx=40, ny=20):
        return SimpleNamespace(
            total_bounds=np.array([0.0, 0.0, float(nx), float(ny)]),
            crs="EPSG:32610",
        )

    def _grid(self, bands, seed=42):
        return {
            "id": "g-halo",
            "domain_id": "d1",
            "source": {
                "name": "inventory",
                "source_inventory_id": "inv1",
                "resolution": (1.0, 1.0, 1.0),
                "crown_profile_model": "purves",
                "biomass_source": {
                    "type": "allometry",
                    "equations": "nsvb",
                    "components": ["foliage"],
                    "component_states": {"foliage": {"live": 1.0, "dead": 0.0}},
                },
                "moisture_model": {"live": {"method": "uniform", "value": 100.0}},
                "seed": seed,
            },
            "bands": [{"key": k} for k in bands],
        }

    def _force_chunk_xy(self, monkeypatch, chunk_xy=20):
        """Shrink CHUNK_SIZE_HORIZONTAL so the planner picks the size we want.

        `_plan_grid_layout` clamps chunk_xy to min(CHUNK_SIZE_HORIZONTAL, nx, ny).
        Setting it to 20 → two chunks on a 40-wide grid.
        """
        monkeypatch.setattr(handler.voxelize, "CHUNK_SIZE_HORIZONTAL", chunk_xy)

    def test_tree_at_seam_writes_into_neighbor_halo_and_merges(self, monkeypatch):
        """Tree stem in chunk (0,0), crown spills east across the seam at col=20.

        With biomass_shape=(2, 5, 5), a stem at col=19 fills cols [17, 22).
        Cols [20, 22) lie in chunk (0,1)'s native territory but are written
        by chunk (0,0)'s halo-extended buffer. After masked_merge, the union
        must carry biomass continuously across the seam.
        """
        self._patch_fastfuels(monkeypatch, biomass_shape=(2, 5, 5), biomass_value=1.0)
        self._force_chunk_xy(monkeypatch, chunk_xy=20)

        # One tree at x=19.5 → cell col=19 → col_chunk=0 (west of seam).
        df = pd.DataFrame(
            {
                "x": [19.5],
                "y": [10.0],
                "fia_species_code": [131],
                "fia_status_code": [1],
                "dbh": [20.0],
                "height": [5.0],
                "crown_base_height": [2.5],
            }
        )
        grid = self._grid(bands=["volume_fraction"])
        layout = handler._plan_grid_layout(grid, self._tiny_domain(), df)
        assert layout.chunk_xy == 20
        assert len(layout.chunk_locations) == 2  # (0,0) and (0,1)

        df = df.assign(tree_id=np.arange(len(df), dtype="int32"))
        df = handler._prepare_tree_chunks(df, layout)
        assert df["col_chunk"].iloc[0] == 0  # stem firmly in chunk (0,0)

        batch = [(0, 0), (0, 1)]
        union_ds, union_y, union_x = self._build_union(
            layout, batch, ["volume_fraction"]
        )
        chunk_indices = df.groupby(["row_chunk", "col_chunk"], sort=False).indices

        payloads = handler._build_payloads(
            batch,
            union_ds,
            union_y,
            union_x,
            df,
            chunk_indices,
            layout,
            grid["source"],
            grid["id"],
        )
        assert len(payloads) == 2
        payload_by_loc = {p["chunk_location"]: p for p in payloads}
        # Chunk (0,0) gets the tree; chunk (0,1) gets nothing.
        assert len(payload_by_loc[(0, 0)]["trees"]) == 1
        assert len(payload_by_loc[(0, 1)]["trees"]) == 0

        results = [worker_run(p) for p in payloads]
        assert all("error" not in r for r in results), [
            r.get("error") for r in results if "error" in r
        ]

        # Chunk (0,0)'s buffer: cols 17..22 in absolute coords. chunk_x_start=0
        # (no western halo at the grid edge), so buffer-local cols match absolute.
        vf_00 = results[0]["buffers"]["volume_fraction"]
        # Writes into the native region.
        assert vf_00[:, :, 17:20].sum() > 0
        # Writes into the east halo (absolute cols 20, 21 lie in chunk (0,1)'s
        # native territory but we expect them here thanks to the halo).
        assert vf_00[:, :, 20:22].sum() > 0, (
            "Tree's crown did not render into chunk (0,0)'s east halo — "
            "either the halo isn't being honored or _place_biomass clipped it."
        )

        # Chunk (0,1)'s buffer is empty because it had no trees assigned.
        vf_01 = results[1]["buffers"]["volume_fraction"]
        assert vf_01.sum() == 0

        # Masked merge stitches chunk (0,0)'s halo cells into the union.
        merged = handler.storage.masked_merge(union_ds, results, union_y, union_x)
        vf_merged = merged["volume_fraction"].values
        # Continuous biomass across the seam at col=20 — no zero column.
        for col in range(17, 22):
            assert vf_merged[:, :, col].sum() > 0, (
                f"Column {col} is zero in the merged union — the halo/merge "
                f"path dropped cells that chunk (0,0) wrote."
            )
        # And only those columns were touched.
        assert vf_merged[:, :, :17].sum() == 0
        assert vf_merged[:, :, 22:].sum() == 0

    def test_halo_carries_overwrite_band_across_seam(self, monkeypatch):
        """Same geometry, checking an overwrite band (spcd).

        Catches any regression where overwrite-band halo cells get lost by a
        mask that only triggers on accumulate-band values.
        """
        self._patch_fastfuels(monkeypatch, biomass_shape=(2, 5, 5), biomass_value=1.0)
        self._force_chunk_xy(monkeypatch, chunk_xy=20)

        df = pd.DataFrame(
            {
                "x": [19.5],
                "y": [10.0],
                "fia_species_code": [131],
                "fia_status_code": [1],
                "dbh": [20.0],
                "height": [5.0],
                "crown_base_height": [2.5],
            }
        )
        grid = self._grid(bands=["spcd"])
        layout = handler._plan_grid_layout(grid, self._tiny_domain(), df)
        df = df.assign(tree_id=np.arange(len(df), dtype="int32"))
        df = handler._prepare_tree_chunks(df, layout)

        batch = [(0, 0), (0, 1)]
        union_ds, union_y, union_x = self._build_union(layout, batch, ["spcd"])
        chunk_indices = df.groupby(["row_chunk", "col_chunk"], sort=False).indices
        payloads = handler._build_payloads(
            batch,
            union_ds,
            union_y,
            union_x,
            df,
            chunk_indices,
            layout,
            grid["source"],
            grid["id"],
        )
        results = [worker_run(p) for p in payloads]
        merged = handler.storage.masked_merge(union_ds, results, union_y, union_x)
        spcd = merged["spcd"].values
        # Species code present on both sides of the seam.
        assert (spcd[:, :, 17:20] == 131).any()
        assert (spcd[:, :, 20:22] == 131).any()


class TestHaloCoversWideCrowns:
    """#666: crowns wider than the halo must not lose foliage at chunk edges.

    Runs the real handler batch path (`_process_batch` -> `_build_payloads` ->
    `worker_run` -> `masked_merge`) with real fastfuels-core against an
    in-memory store, one chunk per batch. The same tree rendered with its stem
    one cell inside a chunk edge must match the mid-chunk render, shifted.
    """

    CHUNK_XY = 60

    def _render(self, monkeypatch, df, source, hr, bands):
        from treevox import storage

        monkeypatch.setattr(handler.voxelize, "CHUNK_SIZE_HORIZONTAL", self.CHUNK_XY)
        # Same RNG in every chunk so both placements draw the same realization.
        monkeypatch.setattr(handler, "_chunk_rng_seed", lambda *a: 7)

        domain = SimpleNamespace(
            total_bounds=np.array(
                [0.0, 0.0, 2 * self.CHUNK_XY * hr, self.CHUNK_XY * hr]
            ),
            crs="EPSG:32610",
        )
        grid = {"id": "g-666", "source": source, "bands": [{"key": k} for k in bands]}
        layout = handler._plan_grid_layout(grid, domain, df)
        assert layout.chunk_xy == self.CHUNK_XY
        assert len(layout.chunk_locations) == 2

        dims = layout.dims
        shape = (dims["nz"], dims["ny"], dims["nx"])
        store = xr.Dataset(
            {
                k: (
                    ("z", "y", "x"),
                    np.full(shape, storage.BAND_SPECS[k][1], storage.BAND_SPECS[k][0]),
                )
                for k in bands
            }
        )

        def read_union(path, y, x):
            return store.isel(y=y, x=x).copy(deep=True)

        def write_union(path, merged, y, x):
            for k in bands:
                store[k].values[:, y, x] = merged[k].values

        monkeypatch.setattr(handler.storage, "read_union", read_union)
        monkeypatch.setattr(handler.storage, "write_union", write_union)

        df = df.assign(tree_id=np.arange(1, len(df) + 1, dtype="int32"))
        df = handler._prepare_tree_chunks(df, layout, source)
        chunk_indices = df.groupby(["row_chunk", "col_chunk"], sort=False).indices
        pool = SimpleNamespace(map=lambda fn, payloads: [fn(p) for p in payloads])
        for i, loc in enumerate(layout.chunk_locations):
            handler._process_batch(
                pool,
                [loc],
                i + 1,
                len(layout.chunk_locations),
                df,
                chunk_indices,
                layout,
                source,
                grid["id"],
                "mem://g-666",
            )
        return {k: store[k].values for k in bands}

    def _tree(self, col, row, hr, **extra):
        y_max = self.CHUNK_XY * hr
        return pd.DataFrame(
            {
                "x": [(col + 0.5) * hr],
                "y": [y_max - (row + 0.5) * hr],
                "fia_species_code": [131],
                "fia_status_code": [1],
                "dbh": [80.0],
                "height": [20.0],
                "crown_base_height": [8.0],
                **{k: [v] for k, v in extra.items()},
            }
        )

    def _assert_edge_matches_mid(self, monkeypatch, source, hr, reach_cells, **extra):
        assert reach_cells > handler.voxelize.OVERLAP_CELLS
        bands = ["volume_fraction", "bulk_density.foliage.live", "spcd", "tree_id"]
        mid_col = self.CHUNK_XY // 2
        row = self.CHUNK_XY // 2

        mid = self._render(
            monkeypatch, self._tree(mid_col, row, hr, **extra), source, hr, bands
        )
        vf = mid["volume_fraction"]
        occupied = np.nonzero(vf.any(axis=(0, 1)))[0]
        # The crown reaches past the default halo on both sides, and exactly
        # `reach_cells` west (east may be a cell shorter).
        assert mid_col - occupied.min() == reach_cells
        assert occupied.max() - mid_col > handler.voxelize.OVERLAP_CELLS

        # First cell of chunk (0, 1), overhanging west into chunk (0, 0), and
        # last cell of chunk (0, 0), overhanging east into chunk (0, 1). With
        # the stem on the chunk's outermost cell, a halo one cell short of the
        # crown's reach loses foliage.
        for edge_col in (self.CHUNK_XY, self.CHUNK_XY - 1):
            edge = self._render(
                monkeypatch, self._tree(edge_col, row, hr, **extra), source, hr, bands
            )
            shift = edge_col - mid_col
            assert not vf[:, :, -shift:].any()
            for key in bands:
                expected = np.zeros_like(mid[key])
                expected[:, :, shift:] = mid[key][:, :, :-shift]
                np.testing.assert_array_equal(
                    edge[key],
                    expected,
                    err_msg=f"band {key} lost crown overhang (stem col {edge_col})",
                )

    def test_allometric_crown_wider_than_default_halo(self, monkeypatch):
        """Purves radius ~5.5 m at 0.25 m resolution reaches 22 cells."""
        source = _base_grid()["source"]
        source["resolution"] = (0.25, 0.25, 1.0)
        self._assert_edge_matches_mid(monkeypatch, source, hr=0.25, reach_cells=22)

    def test_inventory_crown_radius_10m_at_half_meter(self, monkeypatch):
        """10 m `crown_radius` column at 0.5 m resolution reaches 20 cells."""
        source = _base_grid()["source"]
        source["resolution"] = (0.5, 0.5, 1.0)
        source["max_crown_radius_source"] = {
            "type": "inventory_column",
            "column": "crown_radius",
        }
        self._assert_edge_matches_mid(
            monkeypatch, source, hr=0.5, reach_cells=20, crown_radius=10.0
        )


class TestMaxBulkDensity:
    """`max_bulk_density` caps each voxel after every chunk is merged."""

    def _run(self, tmp_path, monkeypatch, cap):
        from treevox import storage

        halo = TestHaloMergeAcrossChunks()
        halo._patch_fastfuels(monkeypatch, biomass_shape=(2, 5, 5), biomass_value=1.0)
        halo._force_chunk_xy(monkeypatch, chunk_xy=20)

        # Stems either side of the seam at col 20; crowns overlap at cols 19-20.
        df = pd.DataFrame(
            {
                "x": [18.5, 21.5],
                "y": [10.0, 10.0],
                "fia_species_code": [131, 131],
                "fia_status_code": [1, 1],
                "dbh": [20.0, 20.0],
                "height": [5.0, 5.0],
                "crown_base_height": [2.5, 2.5],
                "tree_id": np.array([1, 2], dtype="int32"),
            }
        )
        keys = [
            "volume_fraction",
            "bulk_density.foliage.live",
            "bulk_density.foliage.dead",
            "leaf_area_density",
        ]
        grid = halo._grid(bands=keys)
        grid["source"]["biomass_source"]["component_states"] = {
            "foliage": {"live": 0.6, "dead": 0.4}
        }
        grid["source"]["max_bulk_density"] = cap
        layout = handler._plan_grid_layout(grid, halo._tiny_domain(), df)
        assert handler.voxelize.BULK_DENSITY_TOTAL_KEY in layout.requested_keys

        path = str(tmp_path / "grid.zarr")
        storage.init_store(
            path,
            x_coords=layout.dims["x_coords"],
            y_coords=layout.dims["y_coords"],
            z_coords=layout.dims["z_coords"],
            hr=layout.dims["hr"],
            vr=layout.dims["vr"],
            crs=layout.dims["crs"],
            z_origin=layout.dims["z_origin"],
            requested_keys=layout.requested_keys,
            chunk_shape=layout.chunk_shape,
        )
        df = handler._prepare_tree_chunks(df, layout, grid["source"])
        chunk_indices = df.groupby(["row_chunk", "col_chunk"], sort=False).indices

        class SerialPool:
            def map(self, fn, items):
                return [fn(item) for item in items]

        # One chunk per batch, so the overlap is summed across batches.
        for i, loc in enumerate(layout.chunk_locations):
            handler._process_batch(
                SerialPool(),
                [loc],
                i + 1,
                len(layout.chunk_locations),
                df,
                chunk_indices,
                layout,
                grid["source"],
                grid["id"],
                path,
            )
        storage.cap_bulk_density(path, cap)
        return xr.open_zarr(path, consolidated=True).load()

    def test_caps_overlap_summed_across_chunks(self, tmp_path, monkeypatch):
        ds = self._run(tmp_path, monkeypatch, cap=1.5)
        live = ds["bulk_density.foliage.live"].values
        dead = ds["bulk_density.foliage.dead"].values
        total = live + dead
        assert total.max() == pytest.approx(1.5)
        # Overlap columns are scaled to the cap with the live/dead split kept.
        assert np.allclose(live[:, :, 19:21][total[:, :, 19:21] > 0], 0.9)
        assert np.allclose(dead[:, :, 19:21][total[:, :, 19:21] > 0], 0.6)
        # Voxels under the cap are untouched.
        assert np.allclose(total[:, :, 16:19][total[:, :, 16:19] > 0], 1.0)
        # Leaf area density keeps its ratio to foliage.
        occupied = total > 0
        assert np.allclose(
            ds["leaf_area_density"].values[occupied], 5.0 * total[occupied]
        )
        # Occupancy is not a bulk density, so it is not scaled.
        assert ds["volume_fraction"].values.max() == 2.0

    def test_no_scratch_band_without_a_band_to_cap(self):
        grid = _base_grid(bands=[{"key": "volume_fraction"}, {"key": "spcd"}])
        grid["source"]["max_bulk_density"] = 1.5
        layout = handler._plan_grid_layout(grid, _fake_domain(), _sample_df())
        assert handler.voxelize.BULK_DENSITY_TOTAL_KEY not in layout.requested_keys

    def test_scratch_band_is_removed(self, tmp_path, monkeypatch):
        ds = self._run(tmp_path, monkeypatch, cap=1.5)
        assert handler.voxelize.BULK_DENSITY_TOTAL_KEY not in ds.data_vars

    def test_cap_above_every_voxel_changes_nothing(self, tmp_path, monkeypatch):
        ds = self._run(tmp_path, monkeypatch, cap=10.0)
        total = (
            ds["bulk_density.foliage.live"].values
            + ds["bulk_density.foliage.dead"].values
        )
        assert total.max() == pytest.approx(2.0)


# One-chunk jobs run in the handler process instead of a Pool (#834).

SINGLE_CHUNK_BANDS = [
    "volume_fraction",
    "bulk_density.foliage.live",
    "leaf_area_density",
    "savr.foliage",
    "fuel_moisture.live",
    "spcd",
    "tree_id",
]


def _stand(n=27, size=40.0, seed=3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.uniform(1.0, size - 1.0, n),
            "y": rng.uniform(1.0, size - 1.0, n),
            "fia_species_code": rng.choice([122, 131], n),
            "fia_status_code": np.ones(n, dtype=int),
            "dbh": rng.uniform(15.0, 45.0, n),
            "height": rng.uniform(8.0, 22.0, n),
            "crown_base_height": rng.uniform(2.0, 6.0, n),
            "tree_id": np.arange(1, n + 1, dtype="int32"),
        }
    )


def _start_single_chunk_job(tmp_path, df, source, size=40.0, **layout_kwargs):
    """Plan and init a one-chunk local zarr store."""
    layout, path, prepared = _start_job(tmp_path, df, source, size, **layout_kwargs)
    assert len(layout.chunk_locations) == 1
    return layout, path, prepared


def _start_job(tmp_path, df, source, size=40.0, **layout_kwargs):
    """Plan and init a local zarr store; return what a batch run needs."""
    from treevox import storage

    domain = SimpleNamespace(
        total_bounds=np.array([0.0, 0.0, size, size]), crs="EPSG:32610"
    )
    grid = {
        "id": "g-834",
        "source": source,
        "bands": [{"key": k} for k in SINGLE_CHUNK_BANDS],
    }
    layout = handler._plan_grid_layout(grid, domain, df, **layout_kwargs)
    path = str(tmp_path / "grid.zarr")
    storage.init_store(
        path,
        x_coords=layout.dims["x_coords"],
        y_coords=layout.dims["y_coords"],
        z_coords=layout.dims["z_coords"],
        hr=layout.dims["hr"],
        vr=layout.dims["vr"],
        crs=layout.dims["crs"],
        z_origin=layout.dims["z_origin"],
        requested_keys=layout.requested_keys,
        chunk_shape=layout.chunk_shape,
    )
    prepared = handler._prepare_tree_chunks(df, layout, source)
    return layout, path, prepared


def _read_store(path):
    return xr.open_zarr(path, consolidated=True).load()


class TestSingleChunkInProcess:
    def _both_paths(self, tmp_path, df, source, footprints=None, **layout_kwargs):
        """Run one chunk in-process, then through a real spawn Pool."""
        import multiprocessing

        before_df = df.copy(deep=True)
        before_source = copy.deepcopy(source)

        layout, path, prepared = _start_single_chunk_job(
            tmp_path / "inproc", df, source, footprints=footprints, **layout_kwargs
        )
        handler._run_voxelization_batches(
            prepared,
            layout,
            source,
            "g-834",
            path,
            lambda *a, **k: None,
            footprints,
        )
        in_process = _read_store(path)
        # The handler's own data survives the in-process run untouched.
        pd.testing.assert_frame_equal(df, before_df)
        assert source == before_source

        layout, path, prepared = _start_single_chunk_job(
            tmp_path / "pool", df, source, footprints=footprints, **layout_kwargs
        )
        chunk_indices = prepared.groupby(["row_chunk", "col_chunk"], sort=False).indices
        with multiprocessing.get_context("spawn").Pool(processes=1) as pool:
            handler._process_batch(
                pool,
                layout.chunk_locations,
                1,
                1,
                prepared,
                chunk_indices,
                layout,
                source,
                "g-834",
                path,
                footprints,
            )
        return in_process, _read_store(path)

    def _assert_identical(self, a, b):
        for key in SINGLE_CHUNK_BANDS:
            x, y = a[key].values, b[key].values
            assert x.dtype == y.dtype and x.shape == y.shape, key
            assert np.array_equal(x, y), key
        assert a["volume_fraction"].values.any()

    @pytest.mark.parametrize("hr", [1.0, 2.0])
    def test_matches_the_pool_for_an_allometry_grid(self, tmp_path, hr):
        source = _base_grid()["source"]
        source["resolution"] = (hr, hr, 1.0)
        in_process, pooled = self._both_paths(tmp_path, _stand(), source)
        self._assert_identical(in_process, pooled)

    def _job_with_a_stub_layout(self, chunk_locations):
        df = pd.DataFrame({"row_chunk": [0], "col_chunk": [0]})
        layout = SimpleNamespace(chunk_locations=chunk_locations)
        stats = {
            "read_time": 0.0,
            "process_time": 0.0,
            "write_time": 0.0,
            "num_trees": 0,
            "empty_chunks": 0,
            "num_chunks": 1,
        }
        return df, layout, stats

    def test_one_chunk_creates_no_pool(self):
        df, layout, stats = self._job_with_a_stub_layout([(0, 0)])
        seen = []
        with (
            patch.object(handler.multiprocessing, "get_context") as get_context,
            patch.object(
                handler,
                "_process_batch",
                side_effect=lambda pool, *a, **k: seen.append(pool) or stats,
            ),
        ):
            handler._run_voxelization_batches(
                df, layout, {}, "g1", "p", lambda *a, **k: None
            )
        get_context.return_value.Pool.assert_not_called()
        assert len(seen) == 1 and isinstance(seen[0], handler._InProcessPool)

    def test_several_chunks_still_create_a_pool(self):
        df, layout, stats = self._job_with_a_stub_layout([(0, 0), (0, 1), (1, 0)])
        with (
            patch.object(handler.multiprocessing, "get_context") as get_context,
            patch.object(handler, "_process_batch", return_value=stats) as process,
        ):
            pool = get_context.return_value.Pool.return_value
            handler._run_voxelization_batches(
                df, layout, {}, "g1", "p", lambda *a, **k: None
            )
        get_context.return_value.Pool.assert_called_once()
        assert process.call_args.args[0] is pool.__enter__.return_value

    def test_log_line_keeps_its_shape(self, caplog, monkeypatch):
        df, layout, stats = self._job_with_a_stub_layout([(0, 0)])
        monkeypatch.setattr(handler, "_process_batch", lambda *a, **k: stats)
        # treevox.main stops the package logger propagating to caplog's handler.
        monkeypatch.setattr(logging.getLogger("treevox"), "propagate", True)
        with caplog.at_level("INFO", logger=handler.logger.name):
            handler._run_voxelization_batches(
                df, layout, {}, "g1", "p", lambda *a, **k: None
            )
        assert (
            "Processing 1 chunks in 1 batches with 1 parallel workers (batch_size=1)"
            in caplog.text
        )

    def _run_flow(self, mock_read, bands=None):
        mock_read.return_value = xr.Dataset(
            {
                (bands or [{"key": "volume_fraction"}])[0]["key"]: (
                    ("z", "y", "x"),
                    np.zeros((5, 100, 100), dtype="float32"),
                )
            }
        )
        return voxelize_inventory(
            _base_grid(bands=bands), _fake_domain(), lambda *a, **k: None
        )

    @patch("treevox.handlers.voxelize.storage.consolidate_metadata")
    @patch("treevox.handlers.voxelize.storage.write_union")
    @patch("treevox.handlers.voxelize.storage.masked_merge")
    @patch("treevox.handlers.voxelize.storage.read_union")
    @patch("treevox.handlers.voxelize.storage.init_store")
    @patch("treevox.handlers.voxelize.read_inventory")
    def test_worker_error_is_voxelization_failed(
        self, mock_read_inv, mock_init, mock_read, *_
    ):
        mock_read_inv.return_value = _sample_df(height=5.0)
        with (
            patch.object(handler.multiprocessing, "get_context") as get_context,
            patch(
                "treevox._worker.build_chunk_cache", side_effect=RuntimeError("boom")
            ),
            pytest.raises(ProcessingError) as exc,
        ):
            self._run_flow(mock_read)
        get_context.return_value.Pool.assert_not_called()
        assert exc.value.code == "VOXELIZATION_FAILED"
        assert "RuntimeError: boom" in exc.value.traceback

    @patch("treevox.handlers.voxelize.storage.consolidate_metadata")
    @patch("treevox.handlers.voxelize.storage.write_union")
    @patch("treevox.handlers.voxelize.storage.masked_merge")
    @patch("treevox.handlers.voxelize.storage.read_union")
    @patch("treevox.handlers.voxelize.storage.init_store")
    @patch("treevox.handlers.voxelize.read_inventory")
    def test_not_implemented_component_keeps_its_code(
        self, mock_read_inv, mock_init, mock_read, *_
    ):
        mock_read_inv.return_value = _sample_df(height=5.0)
        bands = [{"key": "bulk_density.fine.live"}]
        with (
            patch.object(handler.multiprocessing, "get_context") as get_context,
            patch(
                "treevox._worker.build_chunk_cache",
                side_effect=NotImplementedError("fine biomass"),
            ),
            pytest.raises(ProcessingError) as exc,
        ):
            self._run_flow(mock_read, bands)
        get_context.return_value.Pool.assert_not_called()
        assert exc.value.code == "BIOMASS_COMPONENT_NOT_IMPLEMENTED"
        assert "fine biomass" in exc.value.message


# Multi-batch jobs carry halo overlaps in memory and write in the background (#839).


class TestMultiBatchCarryAndBackgroundWrites:
    CHUNK_XY = 20

    @pytest.fixture
    def job(self, tmp_path, monkeypatch):
        """A 4 x 4 chunk job, two chunks per batch, run in this process."""
        monkeypatch.setattr(handler.voxelize, "CHUNK_SIZE_HORIZONTAL", self.CHUNK_XY)
        monkeypatch.setattr(handler, "_pick_worker_count", lambda: 2)
        monkeypatch.setattr(
            handler.multiprocessing,
            "get_context",
            lambda _: SimpleNamespace(
                Pool=lambda processes: contextlib.nullcontext(handler._InProcessPool())
            ),
        )
        source = _base_grid()["source"]
        df = _stand(n=60, size=80.0)

        def start(name):
            return _start_job(tmp_path / name, df, source, size=80.0)

        return source, start

    def _run_sequential(self, layout, path, prepared, source, carried=None):
        """The read-merge-write loop without carry or background writes."""
        chunk_indices = prepared.groupby(["row_chunk", "col_chunk"], sort=False).indices
        batches = handler.voxelize.chunk_batches(layout.chunk_locations, 2)
        for i, batch in enumerate(batches):
            handler._process_batch(
                handler._InProcessPool(),
                batch,
                i + 1,
                len(batches),
                prepared,
                chunk_indices,
                layout,
                source,
                "g-839",
                path,
                carried=carried,
            )
        return batches

    def _unions(self, layout, batches):
        dims = layout.dims
        return [
            handler.voxelize.batch_union_slices(
                b, dims["ny"], dims["nx"], layout.chunk_xy, layout.halo_cells
            )
            for b in batches
        ]

    def test_matches_the_sequential_loop(self, job):
        source, start = job
        layout, path, prepared = start("new")
        stats = handler._run_voxelization_batches(
            prepared, layout, source, "g-839", path, lambda *a, **k: None
        )
        assert len(stats.per_batch) == 8
        assert stats.read_time < 1.0

        layout, base_path, prepared = start("old")
        self._run_sequential(layout, base_path, prepared, source)

        new, old = _read_store(path), _read_store(base_path)
        for key in SINGLE_CHUNK_BANDS:
            a, b = new[key].values, old[key].values
            assert a.dtype == b.dtype and np.array_equal(a, b), key
        assert new["volume_fraction"].values.any()

    def test_carried_union_equals_a_store_read(self, job, monkeypatch):
        from treevox import storage

        source, start = job
        layout, path, prepared = start("carry")
        batches = handler.voxelize.chunk_batches(layout.chunk_locations, 2)
        carried = handler._CarriedUnions(
            self._unions(layout, batches), layout.dims["nz"], layout.requested_keys
        )
        built = carried.union
        checked = []

        def union(union_y, union_x):
            ds = built(union_y, union_x)
            read = storage.read_union(path, union_y, union_x)
            for key in layout.requested_keys:
                a, b = ds[key].values, read[key].values
                assert a.dtype == b.dtype and np.array_equal(a, b), key
            checked.append(union_y)
            return ds

        monkeypatch.setattr(carried, "union", union)
        self._run_sequential(layout, path, prepared, source, carried=carried)
        assert len(checked) == len(batches) == 8

    def test_failed_background_write_fails_the_job(self, job, monkeypatch):
        source, start = job
        layout, path, prepared = start("fail")
        calls = []

        def write_union(*args):
            calls.append(args)
            if len(calls) == 2:
                raise OSError("GCS write failed")

        monkeypatch.setattr(handler.storage, "write_union", write_union)
        with pytest.raises(OSError, match="GCS write failed"):
            handler._run_voxelization_batches(
                prepared, layout, source, "g-839", path, lambda *a, **k: None
            )
        # The loop stops at the next write, not at the end of the job.
        assert len(calls) == 2

    def test_one_batch_job_creates_no_writer(self, monkeypatch):
        df = pd.DataFrame({"row_chunk": [0], "col_chunk": [0]})
        layout = SimpleNamespace(chunk_locations=[(0, 0)])
        stats = {
            "read_time": 0.0,
            "process_time": 0.0,
            "write_time": 0.0,
            "num_trees": 0,
            "empty_chunks": 0,
            "num_chunks": 1,
        }
        seen = []
        monkeypatch.setattr(
            handler, "_process_batch", lambda *a: seen.append(a[-2:]) or stats
        )
        with patch.object(handler, "_BackgroundWriter") as writer:
            handler._run_voxelization_batches(
                df, layout, {}, "g1", "p", lambda *a, **k: None
            )
        writer.assert_not_called()
        assert seen == [(None, None)]


class TestAlignmentTarget:
    ALIGNMENT = {"target": "grid", "grid_id": "target"}

    def test_trees_outside_a_smaller_target_are_not_drawn(self, tmp_path):
        """The target covers the lower-left 20 m of the 40 m domain."""
        target = {
            "georeference": {
                "crs": "EPSG:32610",
                "transform": [1.0, 0.0, 0.0, 0.0, -1.0, 20.0],
                "shape": [20, 20],
            }
        }
        source = {**_base_grid()["source"], "alignment": self.ALIGNMENT}
        df = _sample_df(n=3, height=15.0).assign(
            x=[10.0, 38.0, 10.0],
            y=[10.0, 10.0, 38.0],
            tree_id=np.array([1, 2, 3], dtype="int32"),
        )
        layout, path, prepared = _start_single_chunk_job(
            tmp_path, df, source, target_grid_doc=target
        )
        handler._run_voxelization_batches(
            prepared, layout, source, "g-834", path, lambda *a, **k: None
        )
        ds = _read_store(path)

        assert ds["tree_id"].shape[1:] == (20, 20)
        assert set(np.unique(ds["tree_id"].values)) == {0, 1}

    @patch("treevox.handlers.voxelize.read_inventory")
    @patch("treevox.handlers.voxelize.load_target_grid_doc")
    def test_deleted_target_fails_before_reading_trees(self, mock_load, mock_read):
        mock_load.side_effect = ProcessingError(
            code="TARGET_GRID_NOT_FOUND", message="gone"
        )
        grid = _base_grid()
        grid["source"]["alignment"] = self.ALIGNMENT
        with pytest.raises(ProcessingError) as exc:
            voxelize_inventory(grid, _fake_domain(), lambda *a, **k: None)
        assert exc.value.code == "TARGET_GRID_NOT_FOUND"
        mock_load.assert_called_once_with(self.ALIGNMENT)
        mock_read.assert_not_called()
