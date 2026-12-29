"""
Unit tests for exporter dispatch module.

Tests routing logic without external dependencies.
"""

from unittest.mock import patch

import pytest
from exporter.dispatch import dispatch_handler
from exporter.errors import ProcessingError


class TestDispatchHandler:
    """Tests for dispatch_handler routing."""

    def _noop_progress(self, message: str, percent: int | None = None):
        pass

    def test_unknown_format_raises_processing_error(self):
        """Unknown source name raises ProcessingError with UNKNOWN_FORMAT code."""
        export = {
            "id": "test-export",
            "source": {"name": "pdf"},
        }

        with pytest.raises(ProcessingError) as exc_info:
            dispatch_handler(export, self._noop_progress)

        assert exc_info.value.code == "UNKNOWN_FORMAT"
        assert "pdf" in exc_info.value.message

    def test_zarr_source_name_recognized(self):
        """zarr source name is dispatched (will fail on missing grid, but not UNKNOWN_FORMAT)."""
        export = {
            "id": "test-export",
            "source": {
                "name": "zarr",
                "grid_id": "nonexistent",
            },
        }

        with pytest.raises(Exception) as exc_info:
            dispatch_handler(export, self._noop_progress)

        if isinstance(exc_info.value, ProcessingError):
            assert exc_info.value.code != "UNKNOWN_FORMAT"

    def test_netcdf_source_name_recognized(self):
        """netcdf source name is dispatched (will fail on missing grid, but not UNKNOWN_FORMAT)."""
        export = {
            "id": "test-export",
            "source": {
                "name": "netcdf",
                "grid_id": "nonexistent",
            },
        }

        with pytest.raises(Exception) as exc_info:
            dispatch_handler(export, self._noop_progress)

        if isinstance(exc_info.value, ProcessingError):
            assert exc_info.value.code != "UNKNOWN_FORMAT"

    def test_geotiff_source_name_recognized(self):
        """geotiff source name is dispatched (will fail on missing grid, but not UNKNOWN_FORMAT)."""
        export = {
            "id": "test-export",
            "source": {
                "name": "geotiff",
                "grid_id": "nonexistent",
            },
        }

        # This will fail because the grid doesn't exist in GCS,
        # but it should NOT raise UNKNOWN_FORMAT
        with pytest.raises(Exception) as exc_info:
            dispatch_handler(export, self._noop_progress)

        # It should be a ProcessingError about loading the grid, not about format
        if isinstance(exc_info.value, ProcessingError):
            assert exc_info.value.code != "UNKNOWN_FORMAT"

    def test_quicfire_source_name_recognized(self):
        """quicfire source name is dispatched (will fail on missing grid, but not UNKNOWN_FORMAT)."""
        export = {
            "id": "test-export",
            "source": {
                "name": "quicfire",
                "domain_id": "nonexistent",
                "canopy_bulk_density": {"grid_id": "x", "band": "b"},
                "canopy_moisture": {"grid_id": "x", "band": "b"},
                "surface_fuel_load": {"grid_id": "y", "band": "b"},
                "surface_fuel_depth": {"grid_id": "y", "band": "b"},
                "surface_moisture": {"grid_id": "z", "band": "b"},
                "georeference": {
                    "crs": "EPSG:32611",
                    "transform": [2.0, 0.0, 0.0, 0.0, -2.0, 0.0],
                    "shape": [1, 1, 1],
                    "z_resolution": 1.0,
                    "z_origin": 0.0,
                },
            },
        }

        with pytest.raises(Exception) as exc_info:
            dispatch_handler(export, self._noop_progress)

        if isinstance(exc_info.value, ProcessingError):
            assert exc_info.value.code != "UNKNOWN_FORMAT"

    @pytest.mark.parametrize("fmt", ["parquet", "csv", "geojson", "geopackage"])
    def test_inventory_format_recognized(self, fmt):
        """Inventory format names are dispatched (will fail on missing inventory, but not UNKNOWN_FORMAT)."""
        export = {
            "id": "test-export",
            "source": {
                "name": fmt,
                "inventory_id": "nonexistent",
            },
        }

        with pytest.raises(Exception) as exc_info:
            dispatch_handler(export, self._noop_progress)

        if isinstance(exc_info.value, ProcessingError):
            assert exc_info.value.code != "UNKNOWN_FORMAT"

    @pytest.mark.parametrize(
        "fmt", ["parquet", "geopackage", "geodatabase", "shapefile"]
    )
    def test_feature_source_routes_to_feature_handler(self, fmt):
        """A source with feature_id goes to the feature handler, even for
        format names inventories also use."""
        export = {"id": "e", "source": {"name": fmt, "feature_id": "f"}}
        with patch(f"exporter.handlers.feature.export_{fmt}") as handler:
            dispatch_handler(export, self._noop_progress)
        handler.assert_called_once()

    @pytest.mark.parametrize("fmt", ["parquet", "geopackage"])
    def test_inventory_source_routes_to_inventory_handler(self, fmt):
        export = {"id": "e", "source": {"name": fmt, "inventory_id": "i"}}
        with patch(f"exporter.handlers.inventory.export_{fmt}") as handler:
            dispatch_handler(export, self._noop_progress)
        handler.assert_called_once()

    def test_missing_source_raises(self):
        """Export without source field raises KeyError."""
        export = {"id": "test-export"}

        with pytest.raises(KeyError):
            dispatch_handler(export, self._noop_progress)
