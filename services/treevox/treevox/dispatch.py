"""Handler dispatch for treevox.

Routes grid processing requests to the appropriate handler based on the source's
(name, product), or its (operation, input, entity) for the grid types that have
no name.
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
    """Route on the source's (name, product), else (operation, input, entity)."""
    source = grid["source"]
    fields = (
        ("name", "product") if "name" in source else ("operation", "input", "entity")
    )
    key = tuple(source.get(field) for field in fields)
    match key:
        case ("voxelize", "inventory", "tree"):
            return voxelize.voxelize_inventory(grid, domain_gdf, progress)
        case ("duet", "grid", "tree"):
            return duet.duet_grid(grid, domain_gdf, progress)
        case ("irradiance", "grid", "solar"):
            return leaflux.run_leaflux(grid, domain_gdf, progress)
        case ("lfmc", "canopy"):
            return lfmc.compute_lfmc(grid, domain_gdf, progress)
        case _:
            raise ProcessingError(
                code="UNKNOWN_SOURCE",
                message=f"Unknown tree grid source: {key!r}",
                suggestion=(
                    "Supported sources today: "
                    "(operation='voxelize', input='inventory', entity='tree'), "
                    "(operation='duet', input='grid', entity='tree'), "
                    "(operation='irradiance', input='grid', entity='solar'), and "
                    "(name='lfmc', product='canopy')."
                ),
            )
