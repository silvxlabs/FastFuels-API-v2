"""Unit tests for treevox.dispatch — source routing only.

The voxelization job itself (and its stages) is covered by
tests/handlers/test_voxelize.py; here we only assert that each source
routes to the right handler.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from treevox.dispatch import dispatch_handler
from treevox.errors import ProcessingError


class TestDispatchHandler:
    @pytest.mark.parametrize(
        ("name", "handler"),
        [
            ("voxelize", "treevox.handlers.voxelize.voxelize_inventory"),
            ("duet", "treevox.handlers.duet.duet_grid"),
            ("irradiance", "treevox.handlers.leaflux.run_leaflux"),
            ("lfmc", "treevox.handlers.lfmc.compute_lfmc"),
        ],
    )
    def test_source_name_routes_to_its_handler(self, name, handler):
        grid = {"source": {"name": name}}
        with patch(handler, return_value="result") as mock_handler:
            result = dispatch_handler(grid, MagicMock(), lambda *a, **k: None)
        assert result == "result"
        mock_handler.assert_called_once()

    @pytest.mark.parametrize("source", [{"name": "lidar"}, {"operation": "voxelize"}])
    def test_unknown_source_raises_processing_error(self, source):
        with pytest.raises(ProcessingError) as exc:
            dispatch_handler({"source": source}, MagicMock(), lambda *a, **k: None)
        assert exc.value.code == "UNKNOWN_SOURCE"
