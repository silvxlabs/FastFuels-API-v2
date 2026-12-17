"""
Tests for dispatch module.
"""

from unittest.mock import MagicMock, patch

import geopandas as gpd
import pytest
from griddle.dispatch import (
    dispatch_handler,
    handle_3dep,
    handle_canopy,
    handle_compose,
    handle_fosberg,
    handle_landfire,
    handle_lookup,
    handle_pim,
    handle_resample,
    handle_sample,
    handle_uniform,
    update_grid_metadata,
)

from lib.config import GRIDS_COLLECTION
from lib.errors import CancelledException, ProcessingError
from lib.firestore import DocumentNotFoundError


class TestUpdateGridMetadata:
    """The guarded own-doc write-back helper (#593)."""

    @patch("griddle.dispatch.update_document_or_cancel")
    def test_success_writes_to_grids_collection(self, mock_update):
        update_grid_metadata("g1", {"bands": [{"key": "fbfm"}]})
        mock_update.assert_called_once_with(
            GRIDS_COLLECTION, "g1", {"bands": [{"key": "fbfm"}]}
        )

    @patch("griddle.dispatch.update_document_or_cancel")
    def test_deleted_doc_raises_cancelled(self, mock_update):
        """A mid-run delete becomes CancelledException, not an unhandled 500."""
        mock_update.side_effect = CancelledException("Resource g1 was cancelled")
        with pytest.raises(CancelledException):
            update_grid_metadata("g1", {"bands": []})


class TestHandleLandfire:
    """Tests for handle_landfire function."""

    def test_unknown_product_raises(self):
        """handle_landfire raises ProcessingError for unknown product."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "unknown_product"}

        with pytest.raises(ProcessingError) as exc_info:
            handle_landfire(mock_gdf, source, progress)

        assert exc_info.value.code == "UNKNOWN_PRODUCT"
        assert "unknown_product" in exc_info.value.message

    @patch("griddle.dispatch.landfire.fetch_annual_disturbance")
    def test_routes_annual_disturbance_to_handler(self, mock_fetch):
        """handle_landfire routes annual_disturbance product to fetch_annual_disturbance."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_result = MagicMock()
        mock_fetch.return_value = mock_result
        progress = MagicMock()

        source = {"product": "annual_disturbance", "version": "2025"}

        result = handle_landfire(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            progress,
            "2025",
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result == mock_result

    @patch("griddle.dispatch.landfire.fetch_annual_disturbance")
    def test_annual_disturbance_default_version(self, mock_fetch):
        """handle_landfire uses 2025 as default version for annual_disturbance."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = MagicMock()
        progress = MagicMock()

        source = {"product": "annual_disturbance"}  # No version specified

        handle_landfire(mock_gdf, source, progress)

        call_args = mock_fetch.call_args[0]
        assert call_args[2] == "2025"

    @patch("griddle.dispatch.landfire.fetch_annual_disturbance")
    def test_annual_disturbance_calls_progress(self, mock_fetch):
        """handle_landfire reports progress for annual_disturbance."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = MagicMock()
        progress = MagicMock()

        source = {"product": "annual_disturbance", "version": "2025"}

        handle_landfire(mock_gdf, source, progress)

        progress.assert_called_once()
        call_args = progress.call_args[0]
        assert "LANDFIRE" in call_args[0]
        assert "annual_disturbance" in call_args[0]

    @patch("griddle.dispatch.landfire.fetch_fbfm13")
    def test_routes_fbfm13_to_handler(self, mock_fetch):
        """handle_landfire routes fbfm13 product to fetch_fbfm13."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_result = MagicMock()
        mock_fetch.return_value = mock_result
        progress = MagicMock()

        source = {"product": "fbfm13", "version": "2023"}

        result = handle_landfire(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            progress,
            "2023",
            remove_non_burnable=None,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result == mock_result

    @patch("griddle.dispatch.landfire.fetch_fbfm13")
    def test_fbfm13_default_version(self, mock_fetch):
        """handle_landfire uses 2024 as default version for fbfm13."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "fbfm13"}  # No version specified

        handle_landfire(mock_gdf, source, progress)

        _, call_kwargs = mock_fetch.call_args
        assert call_kwargs == {} or mock_fetch.call_args[0][2] == "2024"

    @patch("griddle.dispatch.landfire.fetch_fbfm13")
    def test_fbfm13_calls_progress_callback(self, mock_fetch):
        """handle_landfire reports progress."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "fbfm13", "version": "2023"}

        handle_landfire(mock_gdf, source, progress)

        progress.assert_called_once()
        call_args = progress.call_args[0]
        assert "LANDFIRE" in call_args[0]
        assert "fbfm13" in call_args[0]

    @patch("griddle.dispatch.landfire.fetch_fbfm40")
    def test_routes_fbfm40_to_handler(self, mock_fetch):
        """handle_landfire routes fbfm40 product to fetch_fbfm40."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_result = MagicMock()
        mock_fetch.return_value = mock_result
        progress = MagicMock()

        source = {"product": "fbfm40", "version": "2022"}

        result = handle_landfire(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            progress,
            "2022",
            remove_non_burnable=None,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
            season=None,
        )
        assert result == mock_result

    @patch("griddle.dispatch.landfire.fetch_fbfm40")
    def test_fbfm40_default_version(self, mock_fetch):
        """handle_landfire uses 2024 as default version for fbfm40."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "fbfm40"}  # No version specified

        handle_landfire(mock_gdf, source, progress)

        assert mock_fetch.call_args[0][2] == "2024"

    @patch("griddle.dispatch.landfire.fetch_fbfm40")
    def test_fbfm40_calls_progress_callback(self, mock_fetch):
        """handle_landfire reports progress."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "fbfm40", "version": "2022"}

        handle_landfire(mock_gdf, source, progress)

        progress.assert_called_once()
        call_args = progress.call_args[0]
        assert "LANDFIRE" in call_args[0]
        assert "fbfm40" in call_args[0]

    @patch("griddle.dispatch.landfire.fetch_fbfm40")
    def test_fbfm40_threads_season_and_progress(self, mock_fetch):
        """A source with a season passes it (and progress) to fetch_fbfm40."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "fbfm40", "version": "2025", "season": "SP"}

        handle_landfire(mock_gdf, source, progress)

        call_kwargs = mock_fetch.call_args[1]
        assert call_kwargs["season"] == "SP"
        assert mock_fetch.call_args[0][1] is progress

    @patch("griddle.dispatch.landfire.fetch_fccs")
    def test_routes_fccs_to_handler(self, mock_fetch):
        """handle_landfire routes fccs product to fetch_fccs."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_result = MagicMock()
        mock_fetch.return_value = mock_result
        progress = MagicMock()

        source = {"product": "fccs", "version": "2023"}

        result = handle_landfire(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            progress,
            "2023",
            remove_bare_ground=False,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result == mock_result

    @patch("griddle.dispatch.landfire.fetch_fccs")
    def test_routes_fccs_with_remove_bare_ground(self, mock_fetch):
        """handle_landfire passes remove_bare_ground=True to fetch_fccs."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_result = MagicMock()
        mock_fetch.return_value = mock_result
        progress = MagicMock()

        source = {"product": "fccs", "version": "2023", "remove_bare_ground": True}

        result = handle_landfire(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            progress,
            "2023",
            remove_bare_ground=True,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result == mock_result

    @patch("griddle.dispatch.landfire.fetch_fccs")
    def test_fccs_default_version(self, mock_fetch):
        """handle_landfire uses 2023 as default version for fccs."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = MagicMock()
        progress = MagicMock()

        source = {"product": "fccs"}  # No version specified

        handle_landfire(mock_gdf, source, progress)

        call_args = mock_fetch.call_args[0]
        assert call_args[2] == "2023"

    @patch("griddle.dispatch.landfire.fetch_fccs")
    def test_fccs_calls_progress(self, mock_fetch):
        """handle_landfire reports progress for fccs."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = MagicMock()
        progress = MagicMock()

        source = {"product": "fccs", "version": "2023"}

        handle_landfire(mock_gdf, source, progress)

        progress.assert_called_once()
        call_args = progress.call_args[0]
        assert "LANDFIRE" in call_args[0]
        assert "fccs" in call_args[0]

    @pytest.mark.parametrize(
        ("product", "options", "expected"),
        [
            ("fbfm13", {}, {"remove_non_burnable": None, "remove_bare_ground": False}),
            (
                "fbfm40",
                {"remove_non_burnable": ["NB9"]},
                {"remove_non_burnable": ["NB9"], "remove_bare_ground": False},
            ),
            (
                "fccs",
                {"remove_bare_ground": True},
                {"remove_non_burnable": None, "remove_bare_ground": True},
            ),
        ],
    )
    @patch("griddle.dispatch.landfire.fetch_fccs")
    @patch("griddle.dispatch.landfire.fetch_fbfm40")
    @patch("griddle.dispatch.landfire.fetch_fbfm13")
    @patch("griddle.dispatch.landfire.fetch_disturbed_fuel")
    def test_disturbance_routes_to_fetch_disturbed_fuel(
        self,
        mock_disturbed,
        mock_fbfm13,
        mock_fbfm40,
        mock_fccs,
        product,
        options,
        expected,
    ):
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()
        plan = {
            "source": "landfire",
            "mode": "ldist_and_last_year_fdist",
            "ldist_version": "2025",
            "fdist_version": "2024",
        }
        source = {
            "product": product,
            "version": "2024",
            "disturbance": plan,
            **options,
        }

        result = handle_landfire(mock_gdf, source, progress)

        mock_disturbed.assert_called_once_with(
            mock_gdf,
            product,
            "2024",
            plan,
            progress,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
            **expected,
        )
        assert result == mock_disturbed.return_value
        mock_fbfm13.assert_not_called()
        mock_fbfm40.assert_not_called()
        mock_fccs.assert_not_called()

    @patch("griddle.dispatch.landfire.fetch_disturbed_fuel")
    @patch("griddle.dispatch.landfire.fetch_fbfm13")
    def test_null_disturbance_is_a_plain_fetch(self, mock_fetch, mock_disturbed):
        source = {"product": "fbfm13", "version": "2024", "disturbance": None}

        handle_landfire(MagicMock(spec=gpd.GeoDataFrame), source, MagicMock())

        mock_fetch.assert_called_once()
        mock_disturbed.assert_not_called()

    @patch("griddle.dispatch.landfire.fetch_topography")
    def test_routes_topography_to_handler(self, mock_fetch):
        """handle_landfire routes topography product to fetch_topography."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_result = MagicMock()
        mock_fetch.return_value = mock_result
        progress = MagicMock()

        source = {
            "product": "topography",
            "version": "2020",
            "bands": ["elevation", "slope", "aspect"],
        }

        result = handle_landfire(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            "2020",
            ["elevation", "slope", "aspect"],
            progress,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result == mock_result

    @patch("griddle.dispatch.landfire.fetch_topography")
    def test_topography_passes_bands(self, mock_fetch):
        """handle_landfire passes band list to topography handler."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {
            "product": "topography",
            "version": "2020",
            "bands": ["elevation"],
        }

        handle_landfire(mock_gdf, source, progress)

        call_args = mock_fetch.call_args[0]
        assert call_args[2] == ["elevation"]

    @patch("griddle.dispatch.landfire.fetch_topography")
    def test_topography_calls_progress(self, mock_fetch):
        """handle_landfire reports progress for topography."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {
            "product": "topography",
            "version": "2020",
            "bands": ["elevation"],
        }

        handle_landfire(mock_gdf, source, progress)

        progress.assert_called_once()
        call_args = progress.call_args[0]
        assert "LANDFIRE" in call_args[0]
        assert "topography" in call_args[0]


class TestDispatchHandler:
    """Tests for dispatch_handler function."""

    @patch("griddle.dispatch.handle_landfire")
    def test_routes_landfire_source(self, mock_handle_landfire):
        """dispatch_handler routes landfire source to handle_landfire."""
        mock_result = MagicMock()
        mock_handle_landfire.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {"name": "landfire", "product": "fbfm40"},
            "domain_id": "test-domain-id",
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_landfire.assert_called_once_with(mock_gdf, grid["source"], progress)
        assert result == mock_result

    def test_unknown_source_raises(self):
        """dispatch_handler raises ProcessingError for unknown source."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {"name": "unknown_source"},
            "domain_id": "test-domain-id",
        }

        with pytest.raises(ProcessingError) as exc_info:
            dispatch_handler(grid, mock_gdf, progress)

        assert exc_info.value.code == "UNKNOWN_SOURCE"
        assert "unknown_source" in exc_info.value.message

    @patch("griddle.dispatch.handle_compose")
    def test_routes_compose_source(self, mock_handle_compose):
        """dispatch_handler routes compose source to handle_compose."""
        mock_result = MagicMock()
        mock_handle_compose.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {"name": "compose", "inputs": []},
            "domain_id": "test-domain-id",
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_compose.assert_called_once_with(grid, grid["source"], progress)
        assert result == mock_result

    @patch("griddle.dispatch.handle_fosberg")
    def test_routes_fosberg_source(self, mock_handle_fosberg):
        """dispatch_handler routes fosberg source to handle_fosberg."""
        mock_result = MagicMock()
        mock_handle_fosberg.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {"name": "fosberg"},
            "domain_id": "test-domain-id",
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_fosberg.assert_called_once_with(grid, grid["source"], progress)
        assert result == mock_result

    @patch("griddle.dispatch.handle_lookup")
    def test_routes_lookup_source(self, mock_handle_lookup):
        """dispatch_handler routes lookup source to handle_lookup."""
        mock_result = MagicMock()
        mock_handle_lookup.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {"name": "lookup", "table": "fbfm40", "source_grid_id": "src-id"},
            "bands": [{"key": "fuel_load.1hr"}],
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_lookup.assert_called_once_with(grid, grid["source"], progress)
        assert result == mock_result


class TestDispatchHandlerModificationsAndScatter:
    """dispatch_handler applies modifications, then scatters once, so modified
    areas get the same ragged edges as the rest of the grid (#861)."""

    SCATTER = {"depth": 10, "seed": 42}
    MODIFICATIONS = [
        {
            "conditions": [{"source": "geometry", "operator": "within"}],
            "actions": [{"attribute": "fbfm", "modifier": "replace", "value": 165}],
        }
    ]

    def _run(self, modifications=None, boundary_scatter=None):
        """Run dispatch_handler with each step mocked.

        Each step returns a different value, so the result shows which steps
        ran and in what order. Returns (result, calls), where ``calls``
        records the steps as source_handler, modify and scatter.
        """
        source = {"name": "landfire", "product": "fbfm40"}
        if boundary_scatter:
            source["boundary_scatter"] = boundary_scatter
        grid = {"source": source, "domain_id": "test-domain-id"}
        if modifications:
            grid["modifications"] = modifications

        calls = MagicMock()
        calls.source_handler.return_value = "fetched"
        calls.modify.return_value = "modified"
        calls.scatter.return_value = "scattered"
        with (
            patch("griddle.dispatch._run_source_handler", calls.source_handler),
            patch("griddle.dispatch.apply_modifications", calls.modify),
            patch(
                "griddle.dispatch.landfire.scatter_fuel_model_dataset", calls.scatter
            ),
        ):
            result = dispatch_handler(
                grid, MagicMock(spec=gpd.GeoDataFrame), MagicMock()
            )
        return result, calls

    def test_modifications_run_before_the_scatter(self):
        result, calls = self._run(self.MODIFICATIONS, self.SCATTER)

        assert [c[0] for c in calls.mock_calls] == [
            "source_handler",
            "modify",
            "scatter",
        ]
        calls.modify.assert_called_once_with(
            "fetched", self.MODIFICATIONS, "test-domain-id"
        )
        calls.scatter.assert_called_once_with("modified", "fbfm40", self.SCATTER)
        assert result == "scattered"

    def test_modifications_without_scatter(self):
        result, calls = self._run(self.MODIFICATIONS)

        assert [c[0] for c in calls.mock_calls] == ["source_handler", "modify"]
        assert result == "modified"

    def test_scatter_without_modifications(self):
        result, calls = self._run(boundary_scatter=self.SCATTER)

        assert [c[0] for c in calls.mock_calls] == ["source_handler", "scatter"]
        calls.scatter.assert_called_once_with("fetched", "fbfm40", self.SCATTER)
        assert result == "scattered"

    def test_neither_returns_the_source_handler_result(self):
        result, calls = self._run()

        assert [c[0] for c in calls.mock_calls] == ["source_handler"]
        assert result == "fetched"


class TestHandleCompose:
    """Tests for handle_compose function."""

    @patch("griddle.dispatch.compose.compose_grid")
    def test_handle_compose_delegates_to_handler(self, mock_compose_grid):
        mock_result = MagicMock()
        mock_compose_grid.return_value = mock_result
        grid = {"id": "grid-id", "source": {"name": "compose"}}
        source = grid["source"]
        progress = MagicMock()

        result = handle_compose(grid, source, progress)

        mock_compose_grid.assert_called_once_with(grid, source, progress)
        assert result == mock_result


class TestHandleFosberg:
    """Tests for handle_fosberg function."""

    @patch("griddle.dispatch.fosberg.fosberg_grid")
    def test_handle_fosberg_delegates_to_handler(self, mock_fosberg_grid):
        mock_result = MagicMock()
        mock_fosberg_grid.return_value = mock_result
        grid = {"id": "grid-id", "source": {"name": "fosberg"}}
        source = grid["source"]
        progress = MagicMock()

        result = handle_fosberg(grid, source, progress)

        mock_fosberg_grid.assert_called_once_with(grid, source, progress)
        assert result == mock_result


class TestDispatchHandlerPim:
    """Tests for dispatch_handler routing to pim."""

    @patch("griddle.dispatch.handle_pim")
    def test_routes_pim_source(self, mock_handle_pim):
        """dispatch_handler routes pim source to handle_pim."""
        mock_result = MagicMock()
        mock_handle_pim.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {
                "name": "pim",
                "product": "treemap",
                "version": "2022",
                "bands": ["tm_id"],
            },
            "domain_id": "test-domain-id",
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_pim.assert_called_once_with(mock_gdf, grid["source"], progress)
        assert result == mock_result


class TestHandlePim:
    """Tests for handle_pim function."""

    @patch("griddle.dispatch.pim.fetch_treemap")
    def test_routes_treemap_to_handler(self, mock_fetch):
        """handle_pim routes treemap product to fetch_treemap."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_result = MagicMock()
        mock_fetch.return_value = mock_result
        progress = MagicMock()

        source = {
            "product": "treemap",
            "version": "2022",
            "bands": ["tm_id", "plt_cn"],
        }

        result = handle_pim(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            "2022",
            ["tm_id", "plt_cn"],
            progress,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result == mock_result

    @patch("griddle.dispatch.pim.fetch_treemap")
    def test_default_version(self, mock_fetch):
        """handle_pim uses 2022 as default version."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "treemap", "bands": ["tm_id"]}

        handle_pim(mock_gdf, source, progress)

        call_args = mock_fetch.call_args[0]
        assert call_args[1] == "2022"

    @patch("griddle.dispatch.pim.fetch_treemap")
    def test_passes_bands_list(self, mock_fetch):
        """handle_pim passes bands list to treemap handler."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {
            "product": "treemap",
            "version": "2022",
            "bands": ["tm_id"],
        }

        handle_pim(mock_gdf, source, progress)

        call_args = mock_fetch.call_args[0]
        assert call_args[2] == ["tm_id"]

    @patch("griddle.dispatch.pim.fetch_treemap")
    def test_default_bands_when_missing(self, mock_fetch):
        """handle_pim defaults to tm_id band when bands key is missing."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "treemap", "version": "2022"}

        handle_pim(mock_gdf, source, progress)

        call_args = mock_fetch.call_args[0]
        assert call_args[2] == ["tm_id"]

    def test_unknown_product_raises(self):
        """handle_pim raises ProcessingError for unknown product."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "unknown_product"}

        with pytest.raises(ProcessingError) as exc_info:
            handle_pim(mock_gdf, source, progress)

        assert exc_info.value.code == "UNKNOWN_PRODUCT"
        assert "unknown_product" in exc_info.value.message

    @patch("griddle.dispatch.pim.fetch_treemap")
    def test_calls_progress_callback(self, mock_fetch):
        """handle_pim reports progress."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "treemap", "version": "2022", "bands": ["tm_id"]}

        handle_pim(mock_gdf, source, progress)

        progress.assert_called()
        call_args = progress.call_args_list[0][0]
        assert "PIM" in call_args[0]
        assert "treemap" in call_args[0]


class TestHandleLookup:
    """Tests for handle_lookup function."""

    @patch("griddle.dispatch.lookup.fbfm13_lookup")
    def test_routes_fbfm13_table(self, mock_fbfm13_lookup):
        """handle_lookup routes fbfm13 table to fbfm13_lookup."""
        mock_result = MagicMock()
        mock_fbfm13_lookup.return_value = mock_result
        progress = MagicMock()

        grid = {
            "bands": [{"key": "fuel_load.1hr"}, {"key": "fuel_depth"}],
        }
        source = {
            "table": "fbfm13",
            "source_grid_id": "test-source-grid-id",
            "source_band": "fbfm13",
        }

        result = handle_lookup(grid, source, progress)

        mock_fbfm13_lookup.assert_called_once_with(
            source_grid_id="test-source-grid-id",
            source_band=source["source_band"],
            bands=grid["bands"],
            progress=progress,
        )
        assert result == mock_result

    @patch("griddle.dispatch.lookup.fbfm40_lookup")
    def test_routes_fbfm40_table(self, mock_fbfm40_lookup):
        """handle_lookup routes fbfm40 table to fbfm40_lookup."""
        mock_result = MagicMock()
        mock_fbfm40_lookup.return_value = mock_result
        progress = MagicMock()

        grid = {
            "bands": [{"key": "fuel_load.1hr"}, {"key": "fuel_depth"}],
        }
        source = {
            "table": "fbfm40",
            "source_grid_id": "test-source-grid-id",
            "source_band": "fbfm",
            "herbaceous_curing": 0.5,
        }

        result = handle_lookup(grid, source, progress)

        mock_fbfm40_lookup.assert_called_once_with(
            source_grid_id="test-source-grid-id",
            source_band=source["source_band"],
            bands=grid["bands"],
            progress=progress,
            herbaceous_curing=0.5,
        )
        assert result == mock_result

    @patch("griddle.dispatch.lookup.fbfm40_lookup")
    def test_fbfm40_without_curing_keeps_herb_live(self, mock_fbfm40_lookup):
        """A pre-#675 fbfm40 source (no herbaceous_curing) runs with no curing."""
        grid = {"bands": [{"key": "fuel_load.live_herb"}]}
        source = {
            "table": "fbfm40",
            "source_grid_id": "test-source-grid-id",
            "source_band": "fbfm",
        }

        handle_lookup(grid, source, MagicMock())

        assert mock_fbfm40_lookup.call_args.kwargs["herbaceous_curing"] == 0.0

    @patch("griddle.dispatch.lookup.fccs_lookup")
    def test_routes_fccs_table(self, mock_fccs_lookup):
        """handle_lookup routes fccs table to fccs_lookup."""
        mock_result = MagicMock()
        mock_fccs_lookup.return_value = mock_result
        progress = MagicMock()

        grid = {
            "bands": [{"key": "fuel_load.litter"}, {"key": "duff_depth"}],
        }
        source = {
            "table": "fccs",
            "source_grid_id": "test-source-grid-id",
            "source_band": "fccs",
        }

        result = handle_lookup(grid, source, progress)

        mock_fccs_lookup.assert_called_once_with(
            source_grid_id="test-source-grid-id",
            source_band=source["source_band"],
            bands=grid["bands"],
            progress=progress,
        )
        assert result == mock_result

    def test_unknown_table_raises(self):
        """handle_lookup raises ProcessingError for unknown table."""
        progress = MagicMock()

        grid = {"bands": []}
        source = {"table": "unknown_table", "source_grid_id": "id"}

        with pytest.raises(ProcessingError) as exc_info:
            handle_lookup(grid, source, progress)

        assert exc_info.value.code == "UNKNOWN_TABLE"
        assert "unknown_table" in exc_info.value.message

    @patch("griddle.dispatch.lookup.fbfm40_lookup")
    def test_calls_progress_callback(self, mock_fbfm40_lookup):
        """handle_lookup reports progress."""
        progress = MagicMock()

        grid = {"bands": [{"key": "fuel_load.1hr"}]}
        source = {"table": "fbfm40", "source_grid_id": "id", "source_band": "fbfm"}

        handle_lookup(grid, source, progress)

        progress.assert_called()
        call_args = progress.call_args_list[0][0]
        assert "fbfm40" in call_args[0]


def _stub_source_grid_doc():
    """Snapshot returned by the patched ``get_document`` lookup that
    ``handle_resample`` performs on the source grid."""
    snapshot = MagicMock()
    snapshot.to_dict.return_value = {
        "bands": [{"key": "elevation", "type": "continuous", "index": 0}],
    }
    return snapshot


class TestDispatchHandlerResample:
    """Tests for dispatch_handler routing to resample."""

    @patch("griddle.dispatch.get_document")
    @patch("griddle.dispatch.handle_resample")
    def test_routes_resample_source(self, mock_handle_resample, mock_get_doc):
        """dispatch_handler routes resample source to handle_resample."""
        mock_result = MagicMock()
        mock_handle_resample.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()
        mock_get_doc.return_value = (MagicMock(), _stub_source_grid_doc())

        grid = {
            "source": {
                "name": "resample",
                "source_grid_id": "src-id",
                "alignment": {"target": "domain", "resolution": 10.0},
                "method_overrides": {},
            },
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_resample.assert_called_once_with(
            grid, mock_gdf, grid["source"], progress
        )
        assert result == mock_result


class TestHandleResample:
    """Tests for handle_resample function."""

    @patch("griddle.dispatch.update_grid_metadata")
    @patch("griddle.dispatch.get_document")
    @patch("griddle.dispatch.resample.resample_grid")
    def test_routes_to_resample_handler(
        self, mock_resample_grid, mock_get_doc, mock_update_metadata
    ):
        """handle_resample calls resample.resample_grid with correct params."""
        mock_result = MagicMock()
        mock_resample_grid.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()
        mock_get_doc.return_value = (MagicMock(), _stub_source_grid_doc())

        source = {
            "source_grid_id": "test-source-grid-id",
            "alignment": {"target": "domain", "resolution": 10.0, "method": "bilinear"},
            "method_overrides": {"fbfm": "nearest"},
        }

        grid = {"id": "test-grid-id", "source": source}
        result = handle_resample(grid, mock_gdf, source, progress)

        mock_resample_grid.assert_called_once_with(
            source_grid_id="test-source-grid-id",
            alignment={
                "target": "domain",
                "resolution": 10.0,
                "method": "bilinear",
            },
            method_overrides={"fbfm": "nearest"},
            domain_gdf=mock_gdf,
            target_grid_doc=None,
            band_types={"elevation": "continuous"},
            progress=progress,
        )
        assert result == mock_result

    @patch("griddle.dispatch.update_grid_metadata")
    @patch("griddle.dispatch.get_document")
    @patch("griddle.dispatch.resample.resample_grid")
    def test_calls_progress_callback(
        self, mock_resample_grid, mock_get_doc, mock_update_metadata
    ):
        """handle_resample reports progress."""
        progress = MagicMock()
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_get_doc.return_value = (MagicMock(), _stub_source_grid_doc())

        source = {
            "source_grid_id": "id",
            "alignment": {"target": "domain", "resolution": 10.0},
        }

        grid = {"id": "test-grid-id", "source": source}
        handle_resample(grid, mock_gdf, source, progress)

        progress.assert_called()

    @patch("griddle.dispatch.update_grid_metadata")
    @patch("griddle.dispatch.get_document")
    @patch("griddle.dispatch.resample.resample_grid")
    def test_passes_empty_overrides_when_missing(
        self, mock_resample_grid, mock_get_doc, mock_update_metadata
    ):
        """When source has no method_overrides key, passes empty dict."""
        progress = MagicMock()
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_get_doc.return_value = (MagicMock(), _stub_source_grid_doc())

        source = {
            "source_grid_id": "id",
            "alignment": {"target": "domain", "resolution": 10.0},
            # No method_overrides key
        }

        grid = {"id": "test-grid-id", "source": source}
        handle_resample(grid, mock_gdf, source, progress)

        call_kwargs = mock_resample_grid.call_args[1]
        assert call_kwargs["method_overrides"] == {}

    @patch("griddle.dispatch.update_grid_metadata")
    @patch("griddle.dispatch.get_document")
    @patch("griddle.dispatch.resample.resample_grid")
    def test_preserves_source_band_metadata(
        self, mock_resample_grid, mock_get_doc, mock_update_metadata
    ):
        """Resampled bands keep the source's name/description (#637); summary
        and nodata are left for main.py to recompute from the resampled data."""
        snapshot = MagicMock()
        snapshot.to_dict.return_value = {
            "bands": [
                {
                    "key": "fbfm",
                    "name": "Fire Behavior Fuel Model 40",
                    "description": "Scott and Burgan fuel model code.",
                    "type": "categorical",
                    "unit": None,
                    "index": 0,
                    "nodata": 32767,
                    "summary": {"min": 91, "max": 204},
                }
            ],
        }
        mock_get_doc.return_value = (MagicMock(), snapshot)
        source = {
            "source_grid_id": "src-id",
            "alignment": {"target": "domain", "resolution": 10.0},
        }
        grid = {"id": "test-grid-id", "source": source}

        handle_resample(grid, MagicMock(spec=gpd.GeoDataFrame), source, MagicMock())

        expected = [
            {
                "key": "fbfm",
                "name": "Fire Behavior Fuel Model 40",
                "description": "Scott and Burgan fuel model code.",
                "type": "categorical",
                "unit": None,
                "index": 0,
            }
        ]
        mock_update_metadata.assert_called_once_with(
            "test-grid-id", {"bands": expected}
        )
        assert grid["bands"] == expected


class TestDispatchHandlerUniform:
    """Tests for dispatch_handler routing to uniform."""

    @patch("griddle.dispatch.handle_uniform")
    def test_routes_uniform_source(self, mock_handle_uniform):
        """dispatch_handler routes uniform source to handle_uniform."""
        mock_result = MagicMock()
        mock_handle_uniform.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {
                "name": "uniform",
                "bands": [{"key": "fuel_moisture.1hr", "value": 6.0}],
                "resolution": 2.0,
            },
            "domain_id": "test-domain-id",
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_uniform.assert_called_once_with(mock_gdf, grid["source"], progress)
        assert result == mock_result


class TestHandleUniform:
    """Tests for handle_uniform function."""

    @patch("griddle.dispatch.uniform.create_uniform_grid")
    def test_routes_to_handler(self, mock_create):
        """handle_uniform calls create_uniform_grid with correct params."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_result = MagicMock()
        mock_create.return_value = mock_result
        progress = MagicMock()

        source = {
            "bands": [{"key": "fuel_moisture.1hr", "value": 6.0}],
            "resolution": 2.0,
        }

        result = handle_uniform(mock_gdf, source, progress)

        mock_create.assert_called_once_with(
            domain_gdf=mock_gdf,
            bands=source["bands"],
            resolution=2.0,
            progress=progress,
        )
        assert result == mock_result

    @patch("griddle.dispatch.uniform.create_uniform_grid")
    def test_calls_progress_callback(self, mock_create):
        """handle_uniform reports progress."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {
            "bands": [{"key": "fuel_moisture.1hr", "value": 6.0}],
            "resolution": 2.0,
        }

        handle_uniform(mock_gdf, source, progress)

        progress.assert_called()
        call_args = progress.call_args_list[0][0]
        assert "uniform" in call_args[0].lower()


class TestDispatchHandlerSample:
    """Tests for dispatch_handler routing to sample."""

    @patch("griddle.dispatch.handle_sample")
    def test_routes_sample_source(self, mock_handle_sample):
        """dispatch_handler routes sample source to handle_sample."""
        mock_result = MagicMock()
        mock_handle_sample.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {
                "name": "sample",
                "bands": [
                    {"key": "fuel_moisture.1hr", "distribution": {"type": "constant"}}
                ],
                "resolution": 2.0,
            },
            "domain_id": "test-domain-id",
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_sample.assert_called_once_with(mock_gdf, grid["source"], progress)
        assert result == mock_result


class TestHandleSample:
    """Tests for handle_sample function."""

    @pytest.fixture
    def source(self):
        return {
            "bands": [
                {
                    "key": "fuel_depth",
                    "distribution": {"type": "uniform", "low": 0.1, "high": 0.5},
                }
            ],
            "resolution": 2.0,
            "seed": 42,
            "correlations": [{"bands": ["a", "b"], "coefficient": 0.5}],
        }

    @patch("griddle.dispatch.sample.sample_from_specs")
    def test_routes_to_handler(self, mock_sample, source):
        """handle_sample calls sample_from_specs with correct params."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_result = MagicMock()
        mock_sample.return_value = (mock_result, [])
        progress = MagicMock()

        result = handle_sample(mock_gdf, source, progress)

        mock_sample.assert_called_once_with(
            domain_gdf=mock_gdf,
            bands=source["bands"],
            resolution=2.0,
            progress=progress,
            correlations=source["correlations"],
            seed=42,
        )
        assert result == mock_result

    @patch("griddle.dispatch.sample.sample_from_specs")
    def test_correlations_and_seed_are_optional(self, mock_sample, source):
        """A source without correlations or seed passes None for both."""
        mock_sample.return_value = (MagicMock(), [])
        del source["correlations"]
        del source["seed"]

        handle_sample(MagicMock(spec=gpd.GeoDataFrame), source, MagicMock())

        kwargs = mock_sample.call_args.kwargs
        assert kwargs["correlations"] is None
        assert kwargs["seed"] is None

    @patch("griddle.dispatch.sample.sample_from_specs")
    def test_warnings_are_stored_on_the_source(self, mock_sample, source):
        """Warnings from the handler end up in source["warnings"]."""
        mock_sample.return_value = (MagicMock(), ["drifted"])

        handle_sample(MagicMock(spec=gpd.GeoDataFrame), source, MagicMock())

        assert source["warnings"] == ["drifted"]

    @patch("griddle.dispatch.sample.sample_from_specs")
    def test_no_warnings_key_when_there_are_none(self, mock_sample, source):
        """A clean run leaves the source without a warnings key."""
        mock_sample.return_value = (MagicMock(), [])

        handle_sample(MagicMock(spec=gpd.GeoDataFrame), source, MagicMock())

        assert "warnings" not in source

    @patch("griddle.dispatch.sample.sample_from_specs")
    def test_calls_progress_callback(self, mock_sample, source):
        """handle_sample reports progress."""
        mock_sample.return_value = (MagicMock(), [])
        progress = MagicMock()

        handle_sample(MagicMock(spec=gpd.GeoDataFrame), source, progress)

        progress.assert_called()
        assert "sampl" in progress.call_args_list[0][0][0].lower()


class TestDispatchHandlerCanopy:
    """Tests for dispatch_handler routing to canopy."""

    @patch("griddle.dispatch.handle_canopy")
    def test_routes_canopy_source(self, mock_handle_canopy):
        """dispatch_handler routes canopy source to handle_canopy."""
        mock_result = MagicMock()
        mock_handle_canopy.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {
                "name": "canopy",
                "product": "meta",
                "version": "2",
            },
            "domain_id": "test-domain-id",
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_canopy.assert_called_once_with(
            mock_gdf, grid["source"], progress, domain_id="test-domain-id"
        )
        assert result == mock_result


class TestHandleCanopy:
    """Tests for handle_canopy function."""

    @patch("griddle.dispatch.chm.fetch_meta_chm")
    def test_routes_meta_to_handler(self, mock_fetch):
        """handle_canopy routes meta product to fetch_meta_chm."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_dataset = MagicMock()
        mock_metadata = {
            "tiles": ["url"],
            "tile_source": None,
            "tile_count": 1,
            "native_crs": "EPSG:32611",
            "acquisition_dates": None,
        }
        mock_fetch.return_value = (mock_dataset, mock_metadata)
        progress = MagicMock()

        source = {
            "product": "meta",
            "version": "2",
        }

        result = handle_canopy(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            "2",
            progress,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result == mock_dataset
        assert source["tile_metadata"] == mock_metadata

    @patch("griddle.dispatch.chm.fetch_meta_chm")
    def test_default_version(self, mock_fetch):
        """handle_canopy uses 2 as default version."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = (MagicMock(), {})
        progress = MagicMock()

        source = {"product": "meta"}  # No version specified

        handle_canopy(mock_gdf, source, progress)

        call_args = mock_fetch.call_args[0]
        assert call_args[1] == "2"

    def test_unknown_product_raises(self):
        """handle_canopy raises ProcessingError for unknown product."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "unknown_product"}

        with pytest.raises(ProcessingError) as exc_info:
            handle_canopy(mock_gdf, source, progress)

        assert exc_info.value.code == "UNKNOWN_PRODUCT"
        assert "unknown_product" in exc_info.value.message

    @patch("griddle.dispatch.chm.fetch_naip_chm")
    def test_routes_naip_to_handler(self, mock_fetch):
        """handle_canopy routes naip product to fetch_naip_chm."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_dataset = MagicMock()
        mock_metadata = {
            "tiles": ["url"],
            "tile_source": None,
            "tile_count": 1,
            "native_crs": "EPSG:32611",
            "acquisition_dates": None,
        }
        mock_fetch.return_value = (mock_dataset, mock_metadata, 2023)
        progress = MagicMock()

        source = {
            "product": "naip",
            "version": "2020",
        }

        result = handle_canopy(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            None,
            progress,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result == mock_dataset
        assert source["tile_metadata"] == mock_metadata
        assert source["year"] == 2023

    @pytest.mark.parametrize("resolved", [2019, None])
    @patch("griddle.dispatch.chm.fetch_naip_chm")
    def test_naip_writes_back_resolved_year(self, mock_fetch, resolved):
        """The requested year goes to the handler; the resolved one is stored."""
        mock_fetch.return_value = (MagicMock(), {}, resolved)
        source = {"product": "naip", "year": 2019 if resolved else None}

        handle_canopy(MagicMock(spec=gpd.GeoDataFrame), source, MagicMock())

        assert mock_fetch.call_args.args[1] == (2019 if resolved else None)
        assert source["year"] == resolved

    @patch("griddle.dispatch.chm.fetch_meta_chm")
    def test_calls_progress_callback(self, mock_fetch):
        """handle_canopy reports progress."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = (MagicMock(), {})
        progress = MagicMock()

        source = {"product": "meta", "version": "2"}

        handle_canopy(mock_gdf, source, progress)

        progress.assert_called()
        call_args = progress.call_args_list[0][0]
        assert "canopy" in call_args[0]
        assert "meta" in call_args[0]

    @patch("griddle.dispatch.chm.fetch_meta_chm")
    @pytest.mark.parametrize(
        "version,expected_license,expected_license_url",
        [
            ("1", "CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
            (
                "2",
                "DINOv3",
                "https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md",
            ),
        ],
    )
    def test_meta_populates_attribution(
        self, mock_fetch, version, expected_license, expected_license_url
    ):
        """handle_canopy populates attribution for each meta version."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = (MagicMock(), {})
        progress = MagicMock()

        source = {"product": "meta", "version": version}

        handle_canopy(mock_gdf, source, progress)

        assert "attribution" in source
        attr = source["attribution"]
        assert attr["license_name"] == expected_license
        assert attr["license_url"] == expected_license_url
        assert "registry.opendata.aws" in attr["access_url"]
        assert attr["accessed_on"]  # ISO date string
        assert (
            "arXiv:2603.06382" in attr["citation"]
            if version == "2"
            else "High Resolution Canopy Height Maps" in attr["citation"]
        )

    @patch("griddle.dispatch.chm.fetch_naip_chm")
    def test_naip_does_not_populate_attribution(self, mock_fetch):
        """handle_canopy does not populate attribution for naip product."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = (MagicMock(), {}, 2023)
        progress = MagicMock()

        source = {"product": "naip", "version": "2020"}

        handle_canopy(mock_gdf, source, progress)

        assert "attribution" not in source

    @patch("griddle.dispatch.landfire.fetch_canopy_landfire")
    def test_routes_landfire_to_handler(self, mock_fetch):
        """handle_canopy routes landfire product to fetch_canopy_landfire."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_dataset = MagicMock()
        mock_fetch.return_value = mock_dataset
        progress = MagicMock()

        source = {
            "product": "landfire",
            "version": "2024",
            "bands": ["cbd", "cbh"],
        }

        result = handle_canopy(mock_gdf, source, progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            "2024",
            ["cbd", "cbh"],
            progress,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result is mock_dataset

    @patch("griddle.dispatch.landfire.fetch_canopy_landfire")
    def test_landfire_default_version_2024(self, mock_fetch):
        """When source omits version, dispatch defaults to "2024"."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = MagicMock()
        progress = MagicMock()

        source = {"product": "landfire", "bands": ["chm"]}

        handle_canopy(mock_gdf, source, progress)

        assert mock_fetch.call_args[0][1] == "2024"

    @patch("griddle.dispatch.landfire.fetch_canopy_landfire")
    def test_landfire_does_not_populate_attribution_or_tile_metadata(self, mock_fetch):
        """LANDFIRE canopy has no per-grid attribution or tile_metadata."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = MagicMock()
        progress = MagicMock()

        source = {"product": "landfire", "version": "2024", "bands": ["chm"]}

        handle_canopy(mock_gdf, source, progress)

        assert "attribution" not in source
        assert "tile_metadata" not in source

    @patch("griddle.dispatch.landfire.fetch_canopy_landfire")
    def test_landfire_threads_extent_buffer_and_alignment(self, mock_fetch):
        """extent_buffer_cells and alignment from source reach the handler."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = MagicMock()
        progress = MagicMock()

        source = {
            "product": "landfire",
            "version": "2024",
            "bands": ["chm", "cc"],
            "extent_buffer_cells": 5,
            "alignment": {"target": "native"},
        }

        handle_canopy(mock_gdf, source, progress)

        kwargs = mock_fetch.call_args.kwargs
        assert kwargs["extent_buffer_cells"] == 5
        assert kwargs["alignment"] == {"target": "native"}


class TestDispatchHandler3dep:
    """Tests for dispatch_handler routing to 3dep."""

    @patch("griddle.dispatch.handle_3dep")
    def test_routes_3dep_source(self, mock_handle_3dep):
        """dispatch_handler routes 3dep source to handle_3dep."""
        mock_result = MagicMock()
        mock_handle_3dep.return_value = mock_result
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        grid = {
            "source": {
                "name": "3dep",
                "product": "topography",
                "source_resolution": 10,
                "bands": ["elevation"],
            },
            "domain_id": "test-domain-id",
        }

        result = dispatch_handler(grid, mock_gdf, progress)

        mock_handle_3dep.assert_called_once_with(mock_gdf, grid["source"], progress)
        assert result == mock_result


class TestHandle3dep:
    """Tests for handle_3dep function."""

    @patch("griddle.dispatch.threedep.fetch_topography")
    def test_routes_topography_to_handler(self, mock_fetch):
        """handle_3dep routes topography product to fetch_topography."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_dataset = MagicMock()
        mock_metadata = {"tiles": ["url"], "tile_count": 1}
        mock_fetch.return_value = (mock_dataset, mock_metadata)
        progress = MagicMock()

        grid = {
            "source": {
                "name": "3dep",
                "product": "topography",
                "source_resolution": 10,
                "bands": ["elevation", "slope", "aspect"],
            },
        }

        result = handle_3dep(mock_gdf, grid["source"], progress)

        mock_fetch.assert_called_once_with(
            mock_gdf,
            10,
            ["elevation", "slope", "aspect"],
            progress,
            extent_buffer_cells=0,
            alignment={"target": "domain"},
            target_grid_doc=None,
        )
        assert result == mock_dataset

    @patch("griddle.dispatch.threedep.fetch_topography")
    def test_nests_tile_metadata_in_source(self, mock_fetch):
        """handle_3dep stores tile metadata under source['tile_metadata']."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_dataset = MagicMock()
        mock_metadata = {
            "tiles": ["https://example.com/tile.tif"],
            "tile_source": None,
            "tile_count": 1,
            "native_crs": "EPSG:4326",
            "acquisition_dates": None,
        }
        mock_fetch.return_value = (mock_dataset, mock_metadata)
        progress = MagicMock()

        source = {
            "name": "3dep",
            "product": "topography",
            "source_resolution": 10,
            "bands": ["elevation"],
        }

        handle_3dep(mock_gdf, source, progress)

        assert source["tile_metadata"] == mock_metadata
        assert source["tile_metadata"]["tile_count"] == 1
        assert source["tile_metadata"]["tiles"] == ["https://example.com/tile.tif"]
        assert source["tile_metadata"]["native_crs"] == "EPSG:4326"

    @patch("griddle.dispatch.threedep.fetch_topography")
    def test_default_source_resolution(self, mock_fetch):
        """handle_3dep uses 10 as default source_resolution."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = (MagicMock(), {})
        progress = MagicMock()

        source = {"product": "topography", "bands": ["elevation"]}

        handle_3dep(mock_gdf, source, progress)

        call_args = mock_fetch.call_args[0]
        assert call_args[1] == 10

    def test_unknown_product_raises(self):
        """handle_3dep raises ProcessingError for unknown product."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        progress = MagicMock()

        source = {"product": "unknown_product", "source_resolution": 10}

        with pytest.raises(ProcessingError) as exc_info:
            handle_3dep(mock_gdf, source, progress)

        assert exc_info.value.code == "UNKNOWN_PRODUCT"
        assert "unknown_product" in exc_info.value.message

    @patch("griddle.dispatch.threedep.fetch_topography")
    def test_calls_progress_callback(self, mock_fetch):
        """handle_3dep reports progress."""
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)
        mock_fetch.return_value = (MagicMock(), {})
        progress = MagicMock()

        source = {
            "product": "topography",
            "source_resolution": 10,
            "bands": ["elevation"],
        }

        handle_3dep(mock_gdf, source, progress)

        progress.assert_called()
        call_args = progress.call_args_list[0][0]
        assert "3DEP" in call_args[0]
        assert "topography" in call_args[0]


class TestHandleCanopyPointCloud:
    """handle_canopy routing for the point-cloud CHM product."""

    def _source(self, **overrides):
        # The API always writes a resolved resolution — a point cloud has no
        # native cell size for a null to defer to — so every stored source has
        # one and the worker never defaults.
        source = {
            "product": "point_cloud",
            "source_point_cloud_id": "pc-1",
            "alignment": {"target": "domain", "resolution": 1.0},
        }
        source.update(overrides)
        return source

    @patch("griddle.dispatch.chm_point_cloud.fetch_point_cloud_chm")
    @patch("griddle.dispatch._load_point_cloud_doc")
    def test_reads_point_classes_from_the_cloud_document(self, mock_load, mock_fetch):
        """The ground path is chosen from the cloud's own class census."""
        mock_load.return_value = {"summary": {"point_classes": [1, 2, 7]}}
        mock_fetch.return_value = (MagicMock(), {"ground_source": "classification"})
        mock_gdf = MagicMock(spec=gpd.GeoDataFrame)

        handle_canopy(mock_gdf, self._source(), MagicMock())

        assert mock_fetch.call_args.kwargs["point_classes"] == [1, 2, 7]
        assert mock_fetch.call_args.kwargs["point_cloud_id"] == "pc-1"

    @patch("griddle.dispatch.chm_point_cloud.fetch_point_cloud_chm")
    @patch("griddle.dispatch._load_point_cloud_doc")
    def test_records_ground_provenance_on_the_source(self, mock_load, mock_fetch):
        """Provenance is written back so main.py persists it on the grid."""
        mock_load.return_value = {"summary": {"point_classes": [1]}}
        ground = {"ground_source": "derived", "ground_coverage": 0.4}
        mock_fetch.return_value = (MagicMock(), ground)
        source = self._source()

        handle_canopy(MagicMock(spec=gpd.GeoDataFrame), source, MagicMock())

        assert source["ground"] == ground

    @patch("griddle.dispatch.chm_point_cloud.fetch_point_cloud_chm")
    @patch("griddle.dispatch._load_point_cloud_doc")
    def test_threads_the_stored_alignment_to_the_handler(self, mock_load, mock_fetch):
        mock_load.return_value = {"summary": {"point_classes": [2]}}
        mock_fetch.return_value = (MagicMock(), {})
        alignment = {"target": "domain", "resolution": 5.0}

        handle_canopy(
            MagicMock(spec=gpd.GeoDataFrame),
            self._source(alignment=alignment),
            MagicMock(),
        )

        assert mock_fetch.call_args.kwargs["alignment"] == alignment

    @patch("griddle.dispatch.chm_point_cloud.fetch_point_cloud_chm")
    @patch("griddle.dispatch._load_point_cloud_doc")
    @patch("griddle.dispatch._load_target_grid_doc")
    def test_threads_the_target_grid_document_to_the_handler(
        self, mock_target, mock_load, mock_fetch
    ):
        """`target='grid'` needs the target's lattice, which only the document
        carries — dropping it is what made grid alignment silently a no-op."""
        target_doc = {"georeference": {"crs": "EPSG:32612"}}
        mock_target.return_value = target_doc
        mock_load.return_value = {"summary": {"point_classes": [2]}}
        mock_fetch.return_value = (MagicMock(), {})
        alignment = {"target": "grid", "grid_id": "g-1", "resolution": None}

        handle_canopy(
            MagicMock(spec=gpd.GeoDataFrame),
            self._source(alignment=alignment),
            MagicMock(),
        )

        assert mock_fetch.call_args.kwargs["target_grid_doc"] is target_doc

    @patch("griddle.dispatch.chm_point_cloud.fetch_point_cloud_chm")
    @patch("griddle.dispatch._load_point_cloud_doc")
    def test_threads_the_extent_buffer_to_the_handler(self, mock_load, mock_fetch):
        mock_load.return_value = {"summary": {"point_classes": [2]}}
        mock_fetch.return_value = (MagicMock(), {})

        handle_canopy(
            MagicMock(spec=gpd.GeoDataFrame),
            self._source(extent_buffer_cells=3),
            MagicMock(),
        )

        assert mock_fetch.call_args.kwargs["extent_buffer_cells"] == 3

    @patch("griddle.dispatch.chm_point_cloud.fetch_point_cloud_chm")
    @patch("griddle.dispatch._load_point_cloud_doc")
    def test_missing_summary_falls_back_to_no_known_classes(
        self, mock_load, mock_fetch
    ):
        """A cloud with no summary yields the derived-ground path, not a crash."""
        mock_load.return_value = {}
        mock_fetch.return_value = (MagicMock(), {})

        handle_canopy(MagicMock(spec=gpd.GeoDataFrame), self._source(), MagicMock())

        assert mock_fetch.call_args.kwargs["point_classes"] == []

    def test_deleted_point_cloud_raises_source_not_found(self):
        """A cloud deleted between enqueue and execution is a clean failure."""
        with patch("griddle.dispatch.get_document") as mock_get:
            mock_get.side_effect = DocumentNotFoundError("pointclouds-v2", "pc-1")

            with pytest.raises(ProcessingError) as excinfo:
                handle_canopy(
                    MagicMock(spec=gpd.GeoDataFrame), self._source(), MagicMock()
                )

        assert excinfo.value.code == "SOURCE_NOT_FOUND"
