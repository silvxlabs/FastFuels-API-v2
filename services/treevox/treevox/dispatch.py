"""Handler dispatch for treevox.

Routes grid processing requests to the appropriate handler based on the source's
name.
"""

from __future__ import annotations

from collections.abc import Callable

from treevox.errors import ProcessingError
from treevox.handlers import duet, leaflux, lfmc, voxelize

# Every handler returns an object carrying `gcs_path`, `georeference`, and
# `chunk_shape`; main.py needs nothing else. Voxelize's, leaflux's and lfmc's
# georeferences are 3D and DUET's is 2D, since DUET reads a canopy and writes a
# surface.
HandlerResult = (
    voxelize.VoxelizationResult
    | duet.DuetResult
    | leaflux.LeafluxResult
    | lfmc.LfmcResult
)


def dispatch_handler(
    grid: dict,
    domain_gdf,
    progress: Callable[[str, int | None], None],
) -> HandlerResult:
    """Route on the source's name."""
    name = grid["source"].get("name")
    match name:
        case "voxelize":
            return voxelize.voxelize_inventory(grid, domain_gdf, progress)
        case "duet":
            return duet.duet_grid(grid, domain_gdf, progress)
        case "irradiance":
            return leaflux.run_leaflux(grid, domain_gdf, progress)
        case "lfmc":
            return lfmc.compute_lfmc(grid, domain_gdf, progress)
        case _:
            raise ProcessingError(
                code="UNKNOWN_SOURCE",
                message=f"Unknown source: {name!r}",
                suggestion="Supported sources: voxelize, duet, irradiance, lfmc.",
            )
