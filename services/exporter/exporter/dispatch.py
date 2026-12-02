"""
Handler dispatch for exporter.

Routes export requests to the appropriate handler based on source format.
"""

from collections.abc import Callable

from exporter.errors import ProcessingError
from exporter.handlers import feature, grid, inventory, landscape, netcdf, quicfire


def dispatch_handler(
    export: dict,
    progress: Callable[[str, int | None], None],
) -> str:
    """Route to appropriate handler based on source format.

    Args:
        export: Export document from Firestore
        progress: Function to report progress (message, percent)

    Returns:
        GCS path to the exported file

    Raises:
        ProcessingError: If source format is unknown or processing fails
    """
    source = export["source"]
    source_name = source["name"]

    match source_name:
        case "geotiff":
            return grid.export_geotiff(export, source, progress)
        case "zarr":
            return grid.export_zarr(export, source, progress)
        case "netcdf":
            return netcdf.export_netcdf(export, source, progress)
        # Inventory and feature exports share format names; the source's id
        # field says which one it is.
        case "parquet" if "feature_id" in source:
            return feature.export_parquet(export, source, progress)
        case "geopackage" if "feature_id" in source:
            return feature.export_geopackage(export, source, progress)
        case "geodatabase":
            return feature.export_geodatabase(export, source, progress)
        case "shapefile":
            return feature.export_shapefile(export, source, progress)
        case "parquet":
            return inventory.export_parquet(export, source, progress)
        case "csv":
            return inventory.export_csv(export, source, progress)
        case "geojson":
            return inventory.export_geojson(export, source, progress)
        case "geopackage":
            return inventory.export_geopackage(export, source, progress)
        case "quicfire":
            return quicfire.export_quicfire(export, source, progress)
        case "landscape":
            return landscape.export_landscape(export, source, progress)
        case _:
            raise ProcessingError(
                code="UNKNOWN_FORMAT",
                message=f"Unknown export format: {source_name}",
                suggestion="Supported formats: geotiff, zarr, netcdf, parquet, csv, geojson, geopackage, geodatabase, shapefile, quicfire, landscape",
            )
