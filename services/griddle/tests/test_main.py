"""
Tests for Griddle main module.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from affine import Affine
from griddle.main import _band_nodata, process_grid_request

from lib.config import GRIDS_COLLECTION


def _ds_with_band(name, data, nodata):
    """Build a single-variable Dataset with optional nodata for _band_nodata."""
    da = xr.DataArray(data, dims=("y", "x"), coords={"y": [1.0, 0.0], "x": [0.0, 1.0]})
    da = da.rio.write_crs("EPSG:5070").rio.write_transform(Affine(10, 0, 0, 0, -10, 0))
    if nodata is not None:
        da = da.rio.write_nodata(nodata)
    return xr.Dataset({name: da})


class TestBandNodata:
    """_band_nodata reads a band's nodata for propagation onto the resource."""

    def test_integer_sentinel_returned_as_int(self):
        ds = _ds_with_band(
            "fbfm", np.array([[101, 102], [103, 32767]], np.int16), 32767
        )
        result = _band_nodata(ds, "fbfm")
        assert result == 32767
        assert isinstance(result, int)

    def test_nan_nodata_returns_none(self):
        ds = _ds_with_band(
            "elev", np.array([[1.0, 2.0], [3.0, np.nan]], np.float32), np.float32("nan")
        )
        assert _band_nodata(ds, "elev") is None

    def test_no_nodata_returns_none(self):
        ds = _ds_with_band("cc", np.array([[1.0, 2.0], [3.0, 4.0]], np.float32), None)
        assert _band_nodata(ds, "cc") is None

    def test_dotted_layerset_key_resolves_to_variable(self):
        ds = _ds_with_band("loading", np.array([[1, 32767], [3, 4]], np.int16), 32767)
        assert _band_nodata(ds, "loading.litter") == 32767

    def test_missing_variable_returns_none(self):
        ds = _ds_with_band("fbfm", np.array([[1, 2], [3, 4]], np.int16), 32767)
        assert _band_nodata(ds, "nonexistent") is None


class MockRequest:
    """Mock Flask request object."""

    def __init__(self, json_data=None, headers=None):
        self._json = json_data
        self.headers = headers or {}

    def get_json(self, silent=False):
        return self._json


class TestProcessGridRequest:
    """Tests for process_grid_request HTTP handler."""

    def test_missing_grid_id_returns_400(self):
        """Return 400 when grid_id is missing."""
        request = MockRequest(json_data={})

        response, status_code = process_grid_request(request)

        assert status_code == 400
        assert "id" in response.lower()

    def test_empty_body_returns_400(self):
        """Return 400 when request body is empty."""
        request = MockRequest(json_data=None)

        response, status_code = process_grid_request(request)

        assert status_code == 400

    @patch("griddle.main.update_status")
    def test_retry_marks_job_failed(self, mock_update_status):
        """On retry (retry_count > 0), mark job as failed and return 200."""
        request = MockRequest(
            json_data={"id": "test-grid-id"},
            headers={"X-CloudTasks-TaskRetryCount": "1"},
        )

        response, status_code = process_grid_request(request)

        assert status_code == 200
        mock_update_status.assert_called_once()
        call_args = mock_update_status.call_args
        assert call_args[0][0] == "test-grid-id"
        assert call_args[0][1] == "failed"
        assert "UNEXPECTED_FAILURE" in call_args[1]["error"]["code"]

    @patch("griddle.main.load_grid")
    def test_grid_not_found_returns_200(self, mock_load_grid):
        """Return 200 when grid is not found (already deleted)."""
        from lib.firestore import DocumentNotFoundError

        mock_load_grid.side_effect = DocumentNotFoundError(
            GRIDS_COLLECTION, "missing-id"
        )
        request = MockRequest(json_data={"id": "missing-id"})

        response, status_code = process_grid_request(request)

        assert status_code == 200

    @patch("griddle.main.storage_size")
    @patch("griddle.main.summarize_dataset")
    @patch("griddle.main.update_grid_metadata")
    @patch("griddle.main.save_zarr")
    @patch("griddle.main.dispatch_handler")
    @patch("griddle.main._load_domain")
    @patch("griddle.main.update_status")
    @patch("griddle.main.update_progress")
    @patch("griddle.main.load_grid")
    def test_successful_processing(
        self,
        mock_load_grid,
        mock_update_progress,
        mock_update_status,
        mock_load_domain,
        mock_dispatch,
        mock_save_zarr,
        mock_update_grid_metadata,
        mock_summarize,
        mock_storage_size,
    ):
        """Successful processing returns 200 and updates status to complete."""
        mock_load_grid.return_value = {
            "id": "test-grid-id",
            "source": {"name": "landfire", "product": "fbfm40"},
            "domain_id": "test-domain-id",
            "bands": [{"key": "fbfm", "type": "categorical"}],
        }
        mock_load_domain.return_value = MagicMock()
        mock_summarize.return_value = {
            "fbfm": {
                "type": "categorical",
                "count": 100,
                "nodata_count": 0,
                "unique_count": 11,
            }
        }

        mock_result = MagicMock()
        mock_result.rio.crs = "EPSG:32610"
        mock_result.rio.transform.return_value = [1, 0, 0, 0, -1, 0]
        mock_result.shape = (100, 100)
        mock_dispatch.return_value = mock_result
        mock_storage_size.return_value = 4096

        request = MockRequest(json_data={"id": "test-grid-id"})

        response, status_code = process_grid_request(request)

        assert status_code == 200
        assert mock_update_status.call_count == 2
        first_call = mock_update_status.call_args_list[0]
        second_call = mock_update_status.call_args_list[1]
        assert first_call[0] == ("test-grid-id", "running")
        assert second_call[0][1] == "completed"
        # The zarr store's GCS footprint is recorded on completion (#342).
        mock_storage_size.assert_called_once_with(mock_save_zarr.return_value)
        assert second_call.kwargs["size_bytes"] == 4096

    @patch("griddle.main.storage_size")
    @patch("griddle.main.summarize_dataset")
    @patch("griddle.main.update_grid_metadata")
    @patch("griddle.main.save_zarr")
    @patch("griddle.main.dispatch_handler")
    @patch("griddle.main._load_domain")
    @patch("griddle.main.update_status")
    @patch("griddle.main.update_progress")
    @patch("griddle.main.load_grid")
    def test_chunk_shape_passed_to_save_zarr(
        self,
        mock_load_grid,
        mock_update_progress,
        mock_update_status,
        mock_load_domain,
        mock_dispatch,
        mock_save_zarr,
        mock_update_grid_metadata,
        mock_summarize,
        mock_storage_size,
    ):
        """chunks.shape from grid doc is passed to save_zarr."""
        mock_load_grid.return_value = {
            "id": "test-grid-id",
            "source": {"name": "landfire", "product": "fbfm40"},
            "domain_id": "test-domain-id",
            "chunks": {"shape": [256, 256], "count": None, "count_by_axis": None},
            "bands": [{"key": "fbfm", "type": "categorical"}],
        }
        mock_load_domain.return_value = MagicMock()
        mock_summarize.return_value = {
            "fbfm": {
                "type": "categorical",
                "count": 100,
                "nodata_count": 0,
                "unique_count": 11,
            }
        }

        mock_result = MagicMock()
        mock_result.rio.crs = "EPSG:32610"
        mock_result.rio.transform.return_value = [1, 0, 0, 0, -1, 0]
        mock_result.rio.height = 100
        mock_result.rio.width = 100
        mock_result.shape = (100, 100)
        mock_dispatch.return_value = mock_result

        request = MockRequest(json_data={"id": "test-grid-id"})
        process_grid_request(request)

        mock_save_zarr.assert_called_once_with(
            "test-grid-id", mock_result, chunk_shape=(256, 256)
        )

        completion_call = next(
            c for c in mock_update_status.call_args_list if c.args[1] == "completed"
        )
        assert completion_call.kwargs["chunks"] == {
            "shape": [256, 256],
            "count": 1,
            "count_by_axis": {"y": 1, "x": 1},
        }

    @patch("griddle.main.storage_size")
    @patch("griddle.main.summarize_dataset")
    @patch("griddle.main.update_grid_metadata")
    @patch("griddle.main.save_zarr")
    @patch("griddle.main.dispatch_handler")
    @patch("griddle.main._load_domain")
    @patch("griddle.main.update_status")
    @patch("griddle.main.update_progress")
    @patch("griddle.main.load_grid")
    def test_chunk_shape_defaults_when_missing(
        self,
        mock_load_grid,
        mock_update_progress,
        mock_update_status,
        mock_load_domain,
        mock_dispatch,
        mock_save_zarr,
        mock_update_grid_metadata,
        mock_summarize,
        mock_storage_size,
    ):
        """chunk shape defaults to (512, 512) for grids without chunks set."""
        mock_load_grid.return_value = {
            "id": "test-grid-id",
            "source": {"name": "landfire", "product": "fbfm40"},
            "domain_id": "test-domain-id",
            "bands": [{"key": "fbfm", "type": "categorical"}],
        }
        mock_load_domain.return_value = MagicMock()
        mock_summarize.return_value = {
            "fbfm": {
                "type": "categorical",
                "count": 100,
                "nodata_count": 0,
                "unique_count": 11,
            }
        }

        mock_result = MagicMock()
        mock_result.rio.crs = "EPSG:32610"
        mock_result.rio.transform.return_value = [1, 0, 0, 0, -1, 0]
        mock_result.rio.height = 100
        mock_result.rio.width = 100
        mock_result.shape = (100, 100)
        mock_dispatch.return_value = mock_result

        request = MockRequest(json_data={"id": "test-grid-id"})
        process_grid_request(request)

        mock_save_zarr.assert_called_once_with(
            "test-grid-id", mock_result, chunk_shape=(512, 512)
        )

    @patch("griddle.main.storage_size")
    @patch("griddle.main.summarize_dataset")
    @patch("griddle.main.update_grid_metadata")
    @patch("griddle.main.save_zarr")
    @patch("griddle.main.dispatch_handler")
    @patch("griddle.main._load_domain")
    @patch("griddle.main.update_status")
    @patch("griddle.main.update_progress")
    @patch("griddle.main.load_grid")
    def test_source_attributions_written_with_source(
        self,
        mock_load_grid,
        mock_update_progress,
        mock_update_status,
        mock_load_domain,
        mock_dispatch,
        mock_save_zarr,
        mock_update_grid_metadata,
        mock_summarize,
        mock_storage_size,
    ):
        """The source's attributions join any already on the grid, in one write (#790)."""
        osm = {
            "dataset": "OpenStreetMap",
            "license_name": "ODbL-1.0",
            "license_url": "https://opendatacommons.org/licenses/odbl/1-0/",
            "citation": "© OpenStreetMap contributors",
            "access_url": "https://www.openstreetmap.org/copyright",
            "accessed_on": "2026-11-05",
        }
        source = {"name": "landfire", "product": "fbfm40", "version": "2024"}
        mock_load_grid.return_value = {
            "id": "test-grid-id",
            "source": source,
            "domain_id": "test-domain-id",
            "bands": [{"key": "fbfm", "type": "categorical"}],
            "attributions": [osm],
        }
        mock_load_domain.return_value = MagicMock()
        mock_summarize.return_value = {}
        mock_result = MagicMock()
        mock_result.rio.crs = "EPSG:32610"
        mock_result.rio.transform.return_value = [1, 0, 0, 0, -1, 0]
        mock_result.rio.height = 100
        mock_result.rio.width = 100
        mock_dispatch.return_value = mock_result

        process_grid_request(MockRequest(json_data={"id": "test-grid-id"}))

        source_write = next(
            c.args[1]
            for c in mock_update_grid_metadata.call_args_list
            if "source" in c.args[1]
        )
        assert source_write["source"] == source
        assert [a["dataset"] for a in source_write["attributions"]] == [
            "LANDFIRE 40 Scott and Burgan Fire Behavior Fuel Models (LF 2024)",
            "OpenStreetMap",
        ]
        assert osm in source_write["attributions"]

    @patch("griddle.main._load_domain")
    @patch("griddle.main.dispatch_handler")
    @patch("griddle.main.update_status")
    @patch("griddle.main.load_grid")
    def test_unexpected_error_returns_500(
        self, mock_load_grid, mock_update_status, mock_dispatch, mock_load_domain
    ):
        """Unexpected error returns 500 to trigger Cloud Tasks retry."""
        mock_load_grid.return_value = {
            "id": "test-grid-id",
            "source": {"name": "landfire", "product": "fbfm40"},
            "domain_id": "test-domain-id",
            "bands": [{"key": "fbfm", "type": "categorical"}],
        }
        mock_load_domain.return_value = MagicMock()
        mock_dispatch.side_effect = RuntimeError("Unexpected error")

        request = MockRequest(json_data={"id": "test-grid-id"})

        response, status_code = process_grid_request(request)

        assert status_code == 500

    @patch("griddle.main._load_domain")
    @patch("griddle.main.dispatch_handler")
    @patch("griddle.main.update_status")
    @patch("griddle.main.load_grid")
    def test_processing_error_returns_200(
        self, mock_load_grid, mock_update_status, mock_dispatch, mock_load_domain
    ):
        """ProcessingError returns 200 (error recorded, no retry needed)."""
        from lib.errors import ProcessingError

        mock_load_grid.return_value = {
            "id": "test-grid-id",
            "source": {"name": "landfire", "product": "fbfm40"},
            "domain_id": "test-domain-id",
            "bands": [{"key": "fbfm", "type": "categorical"}],
        }
        mock_load_domain.return_value = MagicMock()
        mock_dispatch.side_effect = ProcessingError(
            code="TEST_ERROR",
            message="Test error message",
        )

        request = MockRequest(json_data={"id": "test-grid-id"})

        response, status_code = process_grid_request(request)

        assert status_code == 200
        last_call = mock_update_status.call_args_list[-1]
        assert last_call[0][1] == "failed"

    @patch("griddle.main.delete_zarr")
    @patch("griddle.main.update_grid_metadata")
    @patch("griddle.main._load_domain")
    @patch("griddle.main.dispatch_handler")
    @patch("griddle.main.update_progress")
    @patch("griddle.main.update_status")
    @patch("griddle.main.load_grid")
    def test_own_doc_deleted_midrun_cancels_gracefully(
        self,
        mock_load_grid,
        mock_update_status,
        mock_update_progress,
        mock_dispatch,
        mock_load_domain,
        mock_update_grid_metadata,
        mock_delete_zarr,
    ):
        """Deleting the grid mid-run makes the own-doc write-back surface as
        CancelledException — the job ends at 200 and cleans up its zarr, with
        no unhandled 500 / Cloud Tasks retry (#593)."""
        from lib.errors import CancelledException

        mock_load_grid.return_value = {
            "id": "test-grid-id",
            "source": {"name": "landfire", "product": "fbfm40"},
            "domain_id": "test-domain-id",
            "bands": [{"key": "fbfm", "type": "categorical"}],
        }
        mock_load_domain.return_value = MagicMock()
        # The source write-back (first own-doc metadata write) hits a deleted doc.
        mock_update_grid_metadata.side_effect = CancelledException("cancelled")

        request = MockRequest(json_data={"id": "test-grid-id"})
        response, status_code = process_grid_request(request)

        assert status_code == 200
        mock_delete_zarr.assert_called_once_with("test-grid-id")
        # Never reaches the completed transition.
        assert not any(
            c[0][1] == "completed" for c in mock_update_status.call_args_list
        )

    @patch("griddle.main._load_domain")
    @patch("griddle.main.dispatch_handler")
    @patch("griddle.main.update_status")
    @patch("griddle.main.load_grid")
    def test_missing_source_returns_200_not_retried(
        self, mock_load_grid, mock_update_status, mock_dispatch, mock_load_domain
    ):
        """A deleted input surfaces as FileNotFoundError (zarr

        GroupNotFoundError / GCS 404). It is a terminal not-found, not a
        transient fault: mark failed with SOURCE_NOT_FOUND and return 200 so
        Cloud Tasks does not retry a permanently-missing object.
        """
        mock_load_grid.return_value = {
            "id": "test-grid-id",
            "source": {"name": "landfire", "product": "fbfm40"},
            "domain_id": "test-domain-id",
            "bands": [{"key": "fbfm", "type": "categorical"}],
        }
        mock_load_domain.return_value = MagicMock()
        mock_dispatch.side_effect = FileNotFoundError(
            "No group found in store 'gs://bucket/test-grid-id' at path ''"
        )

        request = MockRequest(json_data={"id": "test-grid-id"})

        response, status_code = process_grid_request(request)

        assert status_code == 200
        last_call = mock_update_status.call_args_list[-1]
        assert last_call[0][1] == "failed"
        assert last_call[1]["error"]["code"] == "SOURCE_NOT_FOUND"


class TestBoundaryScatterAfterModifications:
    """A grid with boundary_scatter and modifications scatters once, after
    the modifications are applied, so modified areas get feathered edges
    too (#861)."""

    SCATTER = {"depth": 10, "seed": 42}
    MODIFICATIONS = [
        {
            "conditions": [{"source": "geometry", "operator": "within"}],
            "actions": [{"attribute": "fbfm", "modifier": "replace", "value": 165}],
        }
    ]

    def _run(self, grid):
        """Process ``grid`` with infrastructure mocked out.

        Returns (dispatch mock, a mock whose method calls record the order
        of apply_modifications and the scatter, the source written back).
        """
        order = MagicMock()
        with (
            patch("griddle.main.load_grid", return_value=grid),
            patch("griddle.main.update_status"),
            patch("griddle.main.update_progress"),
            patch("griddle.main._load_domain"),
            patch("griddle.main.dispatch_handler") as mock_dispatch,
            patch("griddle.main.apply_modifications") as mock_modify,
            patch("griddle.main.scatter_fuel_model_dataset") as mock_scatter,
            patch("griddle.main.update_grid_metadata") as mock_metadata,
            patch("griddle.main.summarize_dataset", return_value={}),
            patch("griddle.main.save_zarr"),
            patch("griddle.main.storage_size", return_value=0),
        ):
            mock_modify.side_effect = lambda ds, *a: ds
            mock_scatter.side_effect = lambda ds, *a: ds
            order.attach_mock(mock_modify, "apply_modifications")
            order.attach_mock(mock_scatter, "scatter")
            _, status = process_grid_request(MockRequest(json_data={"id": "g"}))
            assert status == 200
            source_write = next(
                c.args[1]["source"]
                for c in mock_metadata.call_args_list
                if "source" in c.args[1]
            )
        return mock_dispatch, order, source_write

    def _grid(self, product="fbfm40", modifications=MODIFICATIONS):
        grid = {
            "id": "g",
            "domain_id": "d",
            "source": {
                "name": "landfire",
                "product": product,
                "boundary_scatter": dict(self.SCATTER),
            },
            "bands": [{"key": "fbfm", "type": "categorical"}],
        }
        if modifications:
            grid["modifications"] = modifications
        return grid

    def test_with_modifications_scatter_runs_once_after_them(self):
        mock_dispatch, order, _ = self._run(self._grid())

        handler_source = mock_dispatch.call_args.args[0]["source"]
        assert handler_source["boundary_scatter"] is None
        assert [c[0] for c in order.mock_calls] == ["apply_modifications", "scatter"]
        scatter_call = order.mock_calls[1]
        assert scatter_call.args[1:] == ("fbfm40", self.SCATTER)

    def test_without_modifications_handler_scatters_as_usual(self):
        mock_dispatch, order, _ = self._run(self._grid(modifications=None))

        handler_source = mock_dispatch.call_args.args[0]["source"]
        assert handler_source["boundary_scatter"] == self.SCATTER
        assert order.mock_calls == []

    def test_stored_source_keeps_its_boundary_scatter(self):
        """Holding the scatter back from the handler must not change the
        source written back to the grid document."""
        grid = self._grid()
        _, _, source_write = self._run(grid)

        assert source_write["boundary_scatter"] == self.SCATTER

    def test_other_fuel_model_products_defer_too(self):
        for product in ("fbfm13", "fccs"):
            mock_dispatch, order, _ = self._run(self._grid(product=product))

            assert mock_dispatch.call_args.args[0]["source"]["boundary_scatter"] is None
            assert order.mock_calls[1].args[1:] == (product, self.SCATTER)
