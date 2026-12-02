"""
CHM (Canopy Height Model) source handlers.

Pure functions that fetch CHM data for a domain extent.
All handlers return xr.Dataset where each variable name is a band name.
"""

import io
import logging
import socket
import ssl
import traceback
from collections.abc import Callable
from urllib.parse import urlparse

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

# GDAL surfaces a remote-read failure as two unrelated exception types:
# rioxarray's open() wraps it in RasterioIOError, while reads issued during
# reprojection let the raw CPLE_* error through. Neither subclasses the other,
# and the CPLE hierarchy has no public import path, so both must be named.
from rasterio._err import CPLE_BaseError
from rasterio.errors import RasterioIOError
from rioxarray.exceptions import NoDataInBounds
from rioxarray.merge import merge_arrays
from shapely.geometry import box

from griddle.handlers.tiles import TileMetadata
from lib.alignment import (
    RESAMPLING_METHOD_MAP,
    resolve_alignment_destination,
    target_grid_bounds,
)
from lib.config import TABLES_BUCKET
from lib.errors import ProcessingError
from lib.gcs import get_gcsfs_client
from lib.naip_chm import select_naip_chm_tiles
from lib.raster import RasterConnection, cog_env

META_VERSION_CONFIG = {
    "1": {
        "s3_base": "s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm",
        "tile_index": f"{TABLES_BUCKET}/Meta2024_chm_index_optimized.parquet",
    },
    "2": {
        "s3_base": "s3://dataforgood-fb-data/forests/v2/global/dinov3_global_chm_v2_ml3/chm",
        "tile_index": f"{TABLES_BUCKET}/Meta_chmv2_index_optimized.parquet",
    },
}
NAIP_TILE_SOURCE = "naip-chm-v1"
# NAIP-CHM stores UInt16 centimeters with no scale tag on disk.
NAIP_SCALE_FACTOR = 100.0
NAIP_NATIVE_RESOLUTION = 0.6

TILE_READ_ERRORS = (RasterioIOError, CPLE_BaseError)

# OpenSSL's X509_V_ERR_CERT_HAS_EXPIRED.
CERT_HAS_EXPIRED = 10


def _certificate_expired(url: str) -> bool:
    """Is this host failing TLS verification purely because its cert lapsed?

    GDAL's own error text is not a usable signal. It varies across builds, and
    once its /vsicurl cache holds a failed read for a URL, a repeat open in the
    same process reports "not recognized as being in a supported file format"
    with no mention of TLS at all — so a griddle container that already served
    one such request would misread the next one.

    Asking the host directly is stable, and OpenSSL's numeric verify code
    distinguishes a merely-expired certificate from an untrusted, self-signed,
    or hostname-mismatched one. Only the first is worth working around.
    """
    parsed = urlparse(url)
    if parsed.scheme != "https":
        return False
    try:
        with socket.create_connection(
            (parsed.hostname, parsed.port or 443), timeout=10
        ) as sock:
            context = ssl.create_default_context()
            with context.wrap_socket(sock, server_hostname=parsed.hostname):
                return False
    except ssl.SSLCertVerificationError as e:
        return e.verify_code == CERT_HAS_EXPIRED
    except OSError:
        return False


def _query_tile_index(index_path: str, roi: gpd.GeoDataFrame) -> pd.DataFrame:
    """Download a tile index and return rows whose bbox intersects the ROI.

    The index is a plain parquet with flat bbox columns (bbox_xmin, bbox_ymin,
    bbox_xmax, bbox_ymax) produced by scripts/optimize_tile_index.py.
    """
    roi_4326 = roi.to_crs("EPSG:4326")
    xmin_q, ymin_q, xmax_q, ymax_q = roi_4326.total_bounds

    fs = get_gcsfs_client()
    raw = fs.cat(index_path)
    df = pd.read_parquet(io.BytesIO(raw))
    mask = (
        (df["bbox_xmax"] >= xmin_q)
        & (df["bbox_xmin"] <= xmax_q)
        & (df["bbox_ymax"] >= ymin_q)
        & (df["bbox_ymin"] <= ymax_q)
    )
    return df[mask]


def _process_intersecting_tiles(
    roi: gpd.GeoDataFrame,
    fetch_urls: list[str],
    scale_factors: list[float],
    gdal_env: dict[str, str],
    progress: Callable[[str, int | None], None],
    extent_buffer_cells: int,
    alignment: dict,
    target_grid_doc: dict | None,
) -> tuple[xr.Dataset, TileMetadata]:
    """Shared core processing logic for CHM extractions.

    Each tile's ``extract_window`` is called with the alignment destination
    so all tiles share the same output transform/shape; ``merge_arrays``
    then mosaics them with nodata-aware compositing.
    """
    n_tiles = len(fetch_urls)
    method_name = alignment.get("method") or "bilinear"
    # All tiles in a single fetch share the same scale (Meta = 1.0,
    # NAIP = 100.0). The scale is applied once after merging.
    if len(set(scale_factors)) != 1:
        raise ProcessingError(
            code="INTERNAL_ERROR",
            message="Mixed scale factors across tiles are not supported.",
        )

    def read_tiles(env: dict[str, str]) -> tuple[list[str], list[xr.DataArray]]:
        """Open and window every tile under one GDAL environment.

        Returns the URLs of the tiles actually read alongside their arrays.
        The index matches on EPSG:4326 bboxes, which are wider than the
        tiles themselves, so a matched tile may not reach the ROI; those
        are skipped.
        """
        used_urls = []
        arrays = []
        with cog_env(**env):
            for i, url in enumerate(fetch_urls):
                progress(
                    f"Fetching CHM tile {i + 1}/{n_tiles}...",
                    10 + int(60 * (i + 1) / n_tiles),
                )

                raster = RasterConnection(url, connection_type="rioxarray", cache=True)
                dest = resolve_alignment_destination(
                    alignment,
                    roi,
                    target_grid_doc,
                    raster.target_native_resolution(roi)[0],
                    extent_buffer_cells=extent_buffer_cells,
                )
                try:
                    data = raster.extract_window(
                        roi=roi,
                        interpolation_padding_cells=extent_buffer_cells,
                        resampling=RESAMPLING_METHOD_MAP[method_name],
                        destination_resolution=alignment.get("resolution")
                        if alignment["target"] == "native"
                        else None,
                        **dest,
                    )
                except NoDataInBounds:
                    logging.getLogger(__name__).info(
                        "CHM tile %s does not overlap the ROI; skipping.", url
                    )
                    continue

                # Squeeze band dimension to satisfy strict 2D requirements.
                # Keep the tile in its native dtype so merge_arrays can compose
                # with the source nodata sentinel — applying the scale factor
                # here would convert the sentinel into an indistinguishable
                # float value (e.g. NAIP 65535/100 = 655.35) and merge_arrays
                # would then overwrite valid pixels with scaled-nodata garbage
                # across tile boundaries.
                used_urls.append(url)
                arrays.append(data.squeeze("band", drop=True))
        return used_urls, arrays

    def unavailable() -> ProcessingError:
        """Upstream tile host is unreachable — expected and retryable.

        Called from inside an ``except`` block so ``format_exc`` captures the
        originating GDAL error for the log, not this frame.
        """
        return ProcessingError(
            code="TILE_SOURCE_UNAVAILABLE",
            message=(
                "The canopy height tile server could not be reached. Please "
                "try again shortly."
            ),
            suggestion="Retry the request in a few minutes.",
            traceback=traceback.format_exc(),
            retryable=True,
        )

    try:
        tile_urls, tile_arrays = read_tiles(gdal_env)
    except TILE_READ_ERRORS as e:
        # Every tile in one fetch comes from a single index, so they share a
        # host; the first URL answers for all of them.
        if not _certificate_expired(fetch_urls[0]):
            raise unavailable() from e

        # The tile host's certificate has lapsed (#478). The bytes are still
        # served correctly and the data is public and read-only, so retry once
        # with peer verification off rather than failing the job over someone
        # else's expired certificate. Deliberately narrow: only when the host
        # is confirmed expired-but-otherwise-valid, only on the retry, and only
        # for the tile reads in this call — every other TLS failure (untrusted
        # issuer, hostname mismatch, self-signed) still hard-fails.
        logging.getLogger(__name__).warning(
            "CHM tile host %s has an expired certificate; retrying with peer "
            "verification disabled (see issue #478). Original error: %s",
            urlparse(fetch_urls[0]).hostname,
            e,
        )
        try:
            tile_urls, tile_arrays = read_tiles(
                {**gdal_env, "GDAL_HTTP_UNSAFESSL": "YES"}
            )
        except TILE_READ_ERRORS as retry_error:
            raise unavailable() from retry_error

    if not tile_arrays:
        raise ProcessingError(
            code="COVERAGE_ERROR",
            message="No canopy height tiles cover the given domain extent.",
            suggestion="The domain may be outside the dataset coverage area.",
        )

    progress("Building dataset...", 80)

    # Mosaic if the ROI spanned multiple tiles. Where tiles overlap, the first
    # valid pixel in list order wins, so callers pass tiles in priority order.
    if len(tile_arrays) == 1:
        chm_da = tile_arrays[0]
    else:
        chm_da = merge_arrays(tile_arrays, method="first")

    # Now that compositing is done, mask the source nodata sentinel to NaN
    # and apply the scale factor (e.g. NAIP UInt16 -> float meters). Both
    # happen post-merge so the sentinel never survives into output pixels.
    nodata = chm_da.rio.nodata
    chm_da = chm_da.astype("float32")
    if nodata is not None:
        chm_da = chm_da.where(chm_da != np.float32(nodata))
    scale = scale_factors[0]
    if scale != 1.0:
        chm_da = chm_da / np.float32(scale)
    chm_da = chm_da.rio.write_nodata(np.float32("nan"))

    # Wrap in xr.Dataset with strict variable naming
    ds = xr.Dataset({"chm": chm_da})
    ds = ds.rio.write_crs(chm_da.rio.crs)
    ds = ds.rio.write_transform(chm_da.rio.transform())

    tile_metadata: TileMetadata = {
        "tiles": tile_urls,
        "tile_source": None,
        "tile_count": len(tile_urls),
        "native_crs": str(chm_da.rio.crs) if chm_da.rio.crs else None,
        "acquisition_dates": None,
    }

    return ds, tile_metadata


def fetch_meta_chm(
    roi: gpd.GeoDataFrame,
    version: str,
    progress: Callable[[str, int | None], None],
    extent_buffer_cells: int = 0,
    alignment: dict | None = None,
    target_grid_doc: dict | None = None,
) -> tuple[xr.Dataset, TileMetadata]:
    """Fetch Meta global canopy height model data.

    Args:
        roi: GeoDataFrame defining the region of interest
        version: Meta CHM version ("1" or "2")
        progress: Progress callback
        extent_buffer_cells: Result-grid cells of buffer around the ROI
        alignment: Alignment specification dict. Defaults to
            ``{"target": "domain"}`` when omitted.
        target_grid_doc: Loaded grid document used when
            ``alignment["target"] == "grid"``.

    Returns:
        Tuple of (Dataset with the ``chm`` variable, tile metadata dict).
    """
    alignment = alignment or {"target": "domain"}
    progress("Loading Meta CHM parquet index...", 10)

    config = META_VERSION_CONFIG[version]
    try:
        intersecting = _query_tile_index(config["tile_index"], roi)
    except Exception as e:
        tb = traceback.format_exc()
        logging.getLogger(__name__).error("Meta CHM index lookup failed: %s\n%s", e, tb)
        raise ProcessingError(
            code="INDEX_FETCH_FAILED",
            message="Failed to load Meta CHM file index.",
            traceback=tb,
        )

    if intersecting.empty:
        raise ProcessingError(
            code="COVERAGE_ERROR",
            message="No Meta CHM tiles found for the given domain extent.",
            suggestion="The domain may be outside the dataset coverage area.",
        )

    fetch_urls = [f"{config['s3_base']}/{tile}.tif" for tile in intersecting["tile"]]
    scale_factors = [1.0] * len(fetch_urls)

    return _process_intersecting_tiles(
        roi=roi,
        fetch_urls=fetch_urls,
        scale_factors=scale_factors,
        gdal_env={"AWS_NO_SIGN_REQUEST": "YES"},
        progress=progress,
        extent_buffer_cells=extent_buffer_cells,
        alignment=alignment,
        target_grid_doc=target_grid_doc,
    )


def _output_extent(
    roi: gpd.GeoDataFrame,
    alignment: dict,
    target_grid_doc: dict | None,
    extent_buffer_cells: int,
):
    """Box the output lattice covers, buffer included, and its CRS."""
    if alignment["target"] == "grid":
        georef = target_grid_doc["georeference"]
        xmin, ymin, xmax, ymax = target_grid_bounds(georef)
        crs = georef["crs"]
        resolution = alignment.get("resolution") or abs(georef["transform"][0])
    else:
        xmin, ymin, xmax, ymax = roi.total_bounds
        crs = roi.crs
        resolution = alignment.get("resolution") or NAIP_NATIVE_RESOLUTION
    pad = extent_buffer_cells * resolution
    return box(xmin - pad, ymin - pad, xmax + pad, ymax + pad), crs


def fetch_naip_chm(
    roi: gpd.GeoDataFrame,
    year: int | None,
    progress: Callable[[str, int | None], None],
    extent_buffer_cells: int = 0,
    alignment: dict | None = None,
    target_grid_doc: dict | None = None,
) -> tuple[xr.Dataset, TileMetadata, int | None]:
    """Fetch NAIP-CHM v1 canopy height model data.

    Args:
        roi: GeoDataFrame defining the region of interest
        year: NAIP year to read. ``None`` selects the latest year that fully
            covers the ROI, or the newest tile per footprint if none does.
        progress: Progress callback
        extent_buffer_cells: Result-grid cells of buffer around the ROI
        alignment: Alignment specification dict. Defaults to
            ``{"target": "domain"}`` when omitted.
        target_grid_doc: Loaded grid document used when
            ``alignment["target"] == "grid"``.

    Returns:
        Tuple of (Dataset with the ``chm`` variable, tile metadata dict,
        resolved year). The resolved year is ``None`` when the per-footprint
        fallback was used.
    """
    alignment = alignment or {"target": "domain"}
    progress("Loading NAIP CHM tile index...", 10)

    try:
        # The year resolves against the domain, as the API's coverage check
        # does; the tiles are then chosen over the whole output extent.
        tiles, resolved_year = select_naip_chm_tiles(
            roi.geometry.union_all(), roi.crs, year
        )
        if tiles and (extent_buffer_cells or alignment["target"] == "grid"):
            extent, extent_crs = _output_extent(
                roi, alignment, target_grid_doc, extent_buffer_cells
            )
            tiles, _ = select_naip_chm_tiles(extent, extent_crs, resolved_year)
    except Exception as e:
        tb = traceback.format_exc()
        logging.getLogger(__name__).error("NAIP CHM index lookup failed: %s\n%s", e, tb)
        raise ProcessingError(
            code="INDEX_FETCH_FAILED",
            message="Failed to load NAIP CHM file index.",
            traceback=tb,
        )

    if not tiles:
        if year is None:
            message = "No NAIP CHM tiles found for the given domain extent."
        else:
            message = (
                f"No NAIP CHM tiles from {year} found for the given domain extent."
            )
        raise ProcessingError(
            code="COVERAGE_ERROR",
            message=message,
            suggestion="The domain may be outside the CONUS coverage area.",
        )

    # Newest first, so newer tiles win where tiles overlap.
    fetch_urls = [tile.url for tile in tiles]
    dataset, tile_metadata = _process_intersecting_tiles(
        roi=roi,
        fetch_urls=fetch_urls,
        scale_factors=[NAIP_SCALE_FACTOR] * len(fetch_urls),
        gdal_env={},  # Standard HTTP requests require no auth config
        progress=progress,
        extent_buffer_cells=extent_buffer_cells,
        alignment=alignment,
        target_grid_doc=target_grid_doc,
    )

    by_url = {tile.url: tile for tile in tiles}
    used = [by_url[url] for url in tile_metadata["tiles"]]
    tile_metadata["tile_source"] = NAIP_TILE_SOURCE
    tile_metadata["acquisition_dates"] = [t.datetime.date().isoformat() for t in used]
    tile_metadata["tile_years"] = [t.year for t in used]
    tile_metadata["tile_source_gsds"] = [t.source_gsd for t in used]
    tile_metadata["tile_models"] = [t.model for t in used]
    return dataset, tile_metadata, resolved_year
