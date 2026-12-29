"""
Uploader handlers for grid uploads.

Reads uploaded grid files directly from GCS (no local download), validates
structure and CRS against the domain, clips to domain bounds, and writes a Zarr
store to GRIDS_BUCKET. Fires on google.cloud.storage.object.v1.finalized for
grids/. One function per supported input format:

- ``handle_grid_geotiff``: 2D GeoTIFF (`.tif`). Band metadata comes from the
  request body.
- ``handle_grid_netcdf``: CF-conformant 2D or 3D netCDF (`.nc`). Band metadata
  is derived from the file's data variables.
"""

from datetime import UTC, datetime

import numpy as np
import rioxarray  # noqa: F401 — registers .rio accessor on xarray objects
import xarray as xr
from rioxarray.exceptions import NoDataInBounds

from lib.band_quantities import band_mismatch, check_band_key
from lib.config import DOMAINS_COLLECTION, GRIDS_BUCKET, GRIDS_COLLECTION
from lib.crs import crs_equal
from lib.domain_utils import parse_domain_gdf
from lib.errors import ProcessingError
from lib.firestore import get_document
from lib.gcs import get_gcsfs_client, storage_size
from lib.grids import compute_chunks_doc
from lib.units import validate_unit
from lib.zarr_utils import save_zarr
from uploader.main import update_resource

_CHUNK_SHAPE = (512, 512)
_ALLOWED_NETCDF_DIMS = {("y", "x"), ("z", "y", "x")}
# Encoding keys that make save_zarr pack a variable again.
_PACKING_KEYS = (
    "scale_factor",
    "add_offset",
    "dtype",
    "_FillValue",
    "missing_value",
)
# CF gives these attributes in packed units (but actual_range in real units).
_PACKED_RANGE_ATTRS = ("valid_range", "valid_min", "valid_max")
# CF gives these attributes the type of an unpacked variable.
_SAME_TYPE_ATTRS = (
    "_FillValue",
    "missing_value",
    "actual_range",
    "flag_values",
    "flag_masks",
    *_PACKED_RANGE_ATTRS,
)


def handle_grid_geotiff(
    resource_id: str, bucket: str, object_name: str, doc: dict
) -> None:
    """Process an uploaded GeoTIFF and write it as a Zarr store.

    Args:
        resource_id: Grid document ID in Firestore.
        bucket: GCS bucket containing the uploaded file (UPLOADS_BUCKET).
        object_name: Full GCS object path, e.g. "grids/{id}/fuel_load.tif".
        doc: Grid document loaded from Firestore.
    """
    source = doc["source"]
    domain_id = doc["domain_id"]
    bands_spec = source["bands"]
    num_buffer_cells = source.get("num_buffer_cells", 0)

    gcs_path = f"gs://{bucket}/{object_name}"

    _, domain_snap = get_document(DOMAINS_COLLECTION, domain_id)
    domain_data = domain_snap.to_dict()
    domain_gdf = parse_domain_gdf(domain_data)
    domain_crs_str = domain_data["crs"]["properties"]["name"]

    dataset = _build_dataset(
        gcs_path,
        bands_spec,
        domain_crs_str,
        domain_gdf,
        num_buffer_cells=num_buffer_cells,
    )

    output_path = f"gs://{GRIDS_BUCKET}/{resource_id}"
    save_zarr(output_path, dataset, chunk_shape=_CHUNK_SHAPE)

    transform = dataset.rio.transform()
    grid_shape = (dataset.rio.height, dataset.rio.width)

    update_resource(
        GRIDS_COLLECTION,
        resource_id,
        {
            "status": "completed",
            "modified_on": datetime.now(UTC),
            "georeference": {
                "crs": str(dataset.rio.crs),
                "transform": list(transform)[:6],
                "shape": list(grid_shape),
            },
            "chunks": compute_chunks_doc(grid_shape, _CHUNK_SHAPE),
            "size_bytes": storage_size(output_path),
            "progress": {"message": "Complete", "percent": 100},
        },
    )


def _is_packed(metadata: dict) -> bool:
    """Whether a variable's attrs (or encoding, once decoded) pack its values."""
    return metadata.get("scale_factor", 1) != 1 or metadata.get("add_offset", 0) != 0


def _convert_unsigned(ds: xr.Dataset) -> xr.Dataset:
    """Give undecoded `_Unsigned` integers the unsigned type they stand for.

    load_zarr ignores `_Unsigned`, and xarray doesn't convert `missing_value`.
    """
    converted = {}
    for name, variable in ds.variables.items():
        signed = variable.dtype
        if variable.attrs.get("_Unsigned") != "true" or not np.issubdtype(
            signed, np.integer
        ):
            continue
        unsigned = np.dtype(f"u{signed.itemsize}")
        variable = variable.astype(unsigned)
        del variable.attrs["_Unsigned"]
        # A packed variable's other attributes can be in real units.
        packed = _is_packed(variable.attrs)
        keys = ("_FillValue", "missing_value") if packed else _SAME_TYPE_ATTRS
        for key in keys:
            value = np.asarray(variable.attrs.get(key, []))
            stored = value.astype(signed)
            # A value the type can't hold, e.g. -9999, would wrap to a real one.
            if value.size and (stored == value).all():
                variable.attrs[key] = stored.astype(unsigned)[()]
        converted[name] = variable
    return ds.assign(converted)


def _store_unpacked(ds: xr.Dataset) -> None:
    """Make packed variables save as their real values, with NaN nodata.

    xarray decodes a packed variable on open but keeps its packing in
    `encoding`. The packed nodata can equal a real value, so it goes too.
    Bands save as float32; coordinates keep their decoded dtype, because
    float32 is too coarse for UTM.
    """
    for name, variable in ds.variables.items():
        encoding = variable.encoding
        if _is_packed(encoding):
            for key in _PACKING_KEYS:
                encoding.pop(key, None)
            for key in _PACKED_RANGE_ATTRS:
                variable.attrs.pop(key, None)
            if name in ds.data_vars:
                encoding["dtype"] = "float32"


def _decode_band(band: xr.DataArray, index: int) -> None:
    """Apply a GeoTIFF band's scale and offset, as xarray does for a netCDF.

    `masked=True` doesn't scale; it leaves the packing in `attrs`. When bands
    differ, rioxarray gives every band a tuple of `scales` or `offsets`, plus
    any `scale_factor` or `add_offset` tag of band 1, which is overwritten here.
    """
    attrs = band.attrs
    if "scales" in attrs:
        attrs["scale_factor"] = attrs.pop("scales")[index]
    if "offsets" in attrs:
        attrs["add_offset"] = attrs.pop("offsets")[index]
    scale = attrs.get("scale_factor", 1)
    offset = attrs.get("add_offset", 0)
    if scale != 1 or offset != 0:
        band.data = band.data.astype("float64") * scale + offset
        attrs.pop("scale_factor", None)
        attrs.pop("add_offset", None)
        band.encoding.update(scale_factor=scale, add_offset=offset)


def _build_dataset(
    gcs_path: str,
    bands_spec: list[dict],
    domain_crs_str: str,
    domain_gdf,
    num_buffer_cells: int = 0,
) -> xr.Dataset:
    """Open a GeoTIFF from GCS and return a clipped, reprojected xarray Dataset.

    Reads lazily — pixel data is not loaded until save_zarr triggers dask computation.
    CRS and band count come from file header metadata only.

    Args:
        gcs_path: Full GCS path, e.g. "gs://bucket/grids/{id}/file.tif".
        bands_spec: List of band definitions from the Firestore source doc.
            Each entry has at least {"key": str, "unit": str | None}.
        domain_crs_str: Target CRS string, e.g. "EPSG:32611".
        domain_gdf: Domain GeoDataFrame used for bounds clipping.
        num_buffer_cells: Number of native-resolution cells to keep around the
            domain extent. The clip bounds are expanded by
            ``num_buffer_cells * native_pixel_size`` meters on each side.

    Returns:
        xr.Dataset with one variable per band, clipped to domain bounds.

    Raises:
        ProcessingError: MISSING_CRS if the GeoTIFF has no CRS.
        ProcessingError: BAND_COUNT_MISMATCH if band count doesn't match spec.
        ProcessingError: CRS_MISMATCH if the GeoTIFF CRS does not match the domain CRS.
        ProcessingError: NON_SQUARE_PIXELS if the GeoTIFF has dx != dy.
        ProcessingError: NO_OVERLAP if the GeoTIFF does not intersect the domain.
    """
    # chunks={"x":512,"y":512} → dask-backed lazy arrays; pixel data deferred until compute.
    # lock=False → parallel chunk reads (safe for GCS with GDAL's /vsigs/).
    da = rioxarray.open_rasterio(
        gcs_path, chunks={"x": 512, "y": 512}, lock=False, masked=True
    )

    if da.rio.crs is None:
        raise ProcessingError(
            code="MISSING_CRS",
            message="GeoTIFF has no CRS. Set a coordinate reference system before uploading.",
            suggestion="Use gdalwarp -t_srs EPSG:<code> to assign a CRS to your GeoTIFF.",
        )

    if da.shape[0] != len(bands_spec):
        raise ProcessingError(
            code="BAND_COUNT_MISMATCH",
            message=(
                f"GeoTIFF has {da.shape[0]} band(s) but request defines {len(bands_spec)}. "
                "bands[i] must correspond to GeoTIFF band i+1."
            ),
        )

    if not crs_equal(str(da.rio.crs), domain_crs_str):
        raise ProcessingError(
            code="CRS_MISMATCH",
            message=(
                f"GeoTIFF CRS ({da.rio.crs}) does not match the domain CRS ({domain_crs_str}). "
                "Reproject your file before uploading."
            ),
            suggestion=f"Use gdalwarp -t_srs {domain_crs_str} input.tif output.tif to reproject.",
        )

    transform = da.rio.transform()
    dx = abs(float(transform.a))
    dy = abs(float(transform.e))
    if not np.isclose(dx, dy):
        raise ProcessingError(
            code="NON_SQUARE_PIXELS",
            message=(
                f"GeoTIFF has non-square pixels (dx={dx}, dy={dy}). "
                "Grid uploads require square pixels."
            ),
            suggestion="Use gdalwarp -tr <res> <res> to resample to square pixels.",
        )

    xmin, ymin, xmax, ymax = domain_gdf.total_bounds
    if num_buffer_cells > 0:
        padding = num_buffer_cells * dx
        xmin -= padding
        ymin -= padding
        xmax += padding
        ymax += padding
    try:
        da = da.rio.clip_box(minx=xmin, miny=ymin, maxx=xmax, maxy=ymax)
    except NoDataInBounds:
        raise ProcessingError(
            code="NO_OVERLAP",
            message="The uploaded GeoTIFF does not overlap the domain extent.",
            suggestion="Verify the GeoTIFF covers the domain region.",
        )

    data_vars = {}
    for i, band_spec in enumerate(bands_spec):
        band_da = da.sel(band=i + 1).drop_vars("band")
        _decode_band(band_da, i)
        if band_spec.get("unit"):
            band_da.attrs["units"] = band_spec["unit"]
        data_vars[band_spec["key"]] = band_da

    ds = xr.Dataset(data_vars)
    _store_unpacked(ds)
    return ds


def handle_grid_netcdf(
    resource_id: str, bucket: str, object_name: str, doc: dict
) -> None:
    """Process an uploaded CF-conformant netCDF and write it as a Zarr store.

    Supports 2D ``(y, x)`` and 3D ``(z, y, x)`` data variables. Variable names
    in the file become the band keys; units come from each variable's ``units``
    attribute. Z-chunking is intentionally absent — chunks tile only ``(y, x)``
    so QF-style column reads load one vertical profile per chunk.

    Args:
        resource_id: Grid document ID in Firestore.
        bucket: GCS bucket containing the uploaded file (UPLOADS_BUCKET).
        object_name: Full GCS object path, e.g. "grids/{id}/upload.nc".
        doc: Grid document loaded from Firestore.
    """
    source = doc["source"]
    domain_id = doc["domain_id"]
    num_buffer_cells = source.get("num_buffer_cells", 0)

    gcs_path = f"gs://{bucket}/{object_name}"

    _, domain_snap = get_document(DOMAINS_COLLECTION, domain_id)
    domain_data = domain_snap.to_dict()
    domain_gdf = parse_domain_gdf(domain_data)
    domain_crs_str = domain_data["crs"]["properties"]["name"]

    # gcsfs file-like read avoids /tmp staging (Cloud Run has no local
    # disk). The dataset is dask-backed by this file handle, so everything
    # that touches it must run inside the with-block.
    fs = get_gcsfs_client()
    with fs.open(gcs_path, "rb") as f:
        dataset = _build_netcdf_dataset(f, domain_crs_str, domain_gdf, num_buffer_cells)

        output_path = f"gs://{GRIDS_BUCKET}/{resource_id}"
        is_3d = "z" in dataset.sizes

        ny = dataset.sizes["y"]
        nx = dataset.sizes["x"]
        transform = list(dataset.rio.transform())[:6]

        if is_3d:
            nz = dataset.sizes["z"]
            z_vals = dataset["z"].values
            dz = float(z_vals[1] - z_vals[0])
            georeference = {
                "crs": str(dataset.rio.crs),
                "transform": transform,
                "shape": [nz, ny, nx],
                "z_resolution": dz,
                "z_origin": float(z_vals[0]) - dz / 2,
            }
            grid_shape = (nz, ny, nx)
            chunk_shape = (nz, _CHUNK_SHAPE[0], _CHUNK_SHAPE[1])
        else:
            georeference = {
                "crs": str(dataset.rio.crs),
                "transform": transform,
                "shape": [ny, nx],
            }
            grid_shape = (ny, nx)
            chunk_shape = _CHUNK_SHAPE

        save_zarr(output_path, dataset, chunk_shape=chunk_shape)

        bands = []
        for i, var_name in enumerate(dataset.data_vars):
            quantity = check_band_key(str(var_name))
            bands.append(
                {
                    "key": str(var_name),
                    "type": quantity.type,
                    "unit": quantity.unit,
                    "index": i,
                }
            )

        update_resource(
            GRIDS_COLLECTION,
            resource_id,
            {
                "status": "completed",
                "modified_on": datetime.now(UTC),
                "bands": bands,
                "georeference": georeference,
                "chunks": compute_chunks_doc(grid_shape, chunk_shape),
                "size_bytes": storage_size(output_path),
                "progress": {"message": "Complete", "percent": 100},
            },
        )


def _is_plain_integer(da: xr.DataArray) -> bool:
    """Whether an undecoded variable is integers with at most one nodata value."""
    nodata = {
        value
        for key in ("_FillValue", "missing_value")
        for value in np.ravel(da.attrs.get(key, []))
    }
    return (
        np.issubdtype(da.dtype, np.integer)
        and "_Unsigned" not in da.attrs
        and not _is_packed(da.attrs)
        and len(nodata) <= 1
    )


def _fit_missing_value(ds: xr.Dataset) -> None:
    """Make each undecoded band's `missing_value` one that its cells can hold.

    Decoding compares exactly, so a double 1e20 doesn't match float32 cells. No
    integer cell can hold a value like NaN, so an integer band drops it.
    """
    for da in ds.values():
        if "missing_value" not in da.attrs or "_Unsigned" in da.attrs:
            continue
        value = np.asarray(da.attrs["missing_value"])
        with np.errstate(invalid="ignore"):
            fitted = value.astype(da.dtype)
        if np.issubdtype(da.dtype, np.floating):
            da.attrs["missing_value"] = fitted[()]
        elif not (fitted == value).any():
            del da.attrs["missing_value"]


def _merge_nodata(ds: xr.Dataset) -> None:
    """Make decoded variables save all their missing cells as one nodata value.

    Decoding turns `missing_value` and `_FillValue` cells into NaN but keeps both
    in `encoding`. save_zarr can't write two values, and load_zarr reads only
    `_FillValue`.
    """
    for variable in ds.variables.values():
        encoding = variable.encoding
        if "missing_value" in encoding:
            first = np.ravel(encoding["missing_value"])[0]
            encoding["missing_value"] = encoding.setdefault("_FillValue", first)


def _check_netcdf_band(var_name: str, da: xr.DataArray) -> None:
    """Fail unless the variable name is a band key its data and units fit.

    The key's quantity sets the band's type and unit (lib.band_quantities). A
    `units` attribute is optional but must match; categorical codes must be
    stored as integers.
    """
    try:
        quantity = check_band_key(var_name)
    except ValueError as e:
        raise ProcessingError(
            code="INVALID_BAND_KEY",
            message=f"Variable {var_name!r}: {e}",
            suggestion="Rename the variable to a band key, e.g. 'fuel_load.1hr'.",
        )
    unit = da.attrs.get("units", quantity.unit)
    if reason := band_mismatch(var_name, quantity.type, unit):
        raise ProcessingError(
            code="INVALID_BAND_UNITS", message=f"Variable {var_name!r}: {reason}."
        )
    if quantity.type == "categorical" and not np.issubdtype(da.dtype, np.integer):
        raise ProcessingError(
            code="INVALID_BAND_DTYPE",
            message=(
                f"Variable {var_name!r} holds categorical codes. Store it as an "
                "integer type, with no scale_factor or add_offset and at most one "
                "nodata value."
            ),
        )


def _build_netcdf_dataset(
    source,
    domain_crs_str: str,
    domain_gdf,
    num_buffer_cells: int,
) -> xr.Dataset:
    """Open a netCDF from a file-like or path, validate, and clip to the domain.

    The returned Dataset is dask-backed by ``source``. Callers must keep the
    underlying file open until all reads (e.g. ``save_zarr``) complete.

    Args:
        source: File-like or path argument accepted by ``xr.open_dataset``.
        domain_crs_str: Target CRS string, e.g. "EPSG:32611".
        domain_gdf: Domain GeoDataFrame used for bounds clipping.
        num_buffer_cells: Native-resolution cells to keep around the domain
            extent. Bounds expand by ``num_buffer_cells * pixel_size`` per side.

    Returns:
        Validated, clipped xr.Dataset stamped with ``grid_mapping="spatial_ref"``.

    Raises:
        ProcessingError: WRONG_DIMS, MISSING_CRS, CRS_MISMATCH, INVALID_UNITS,
            INVALID_BAND_KEY, INVALID_BAND_UNITS, INVALID_BAND_DTYPE,
            MISSING_Z_POSITIVE, SINGLE_Z_LAYER, NONUNIFORM_Z, NON_SQUARE_PIXELS,
            or NO_OVERLAP per spec.
    """
    ds = xr.open_dataset(
        source,
        engine="h5netcdf",
        decode_cf=False,
        chunks={"y": _CHUNK_SHAPE[0], "x": _CHUNK_SHAPE[1]},
    )
    ds = _convert_unsigned(ds)
    _fit_missing_value(ds)
    # Decoding a nodata value turns integers into floats, which can't hold every
    # int64. Keep integer bands as stored, as load_zarr reads them.
    as_stored = {name: False for name, da in ds.items() if _is_plain_integer(da)}
    ds = xr.decode_cf(ds, mask_and_scale=as_stored, decode_coords="all")

    dim_sets = {da.dims for da in ds.data_vars.values()}
    if not dim_sets:
        raise ProcessingError(
            code="WRONG_DIMS",
            message="netCDF has no data variables.",
        )
    invalid = dim_sets - _ALLOWED_NETCDF_DIMS
    if invalid:
        raise ProcessingError(
            code="WRONG_DIMS",
            message=(
                f"netCDF data variables must have dims ('y','x') or "
                f"('z','y','x') in that order; got {sorted(invalid)}."
            ),
        )
    if len(dim_sets) > 1:
        raise ProcessingError(
            code="WRONG_DIMS",
            message=(
                "netCDF data variables must all have the same rank; "
                f"got mixed ranks {sorted(dim_sets)}."
            ),
        )

    if ds.rio.crs is None:
        raise ProcessingError(
            code="MISSING_CRS",
            message=(
                "netCDF has no CRS. Set a CF grid_mapping (typically "
                "'spatial_ref') on each data variable."
            ),
        )
    if not crs_equal(str(ds.rio.crs), domain_crs_str):
        raise ProcessingError(
            code="CRS_MISMATCH",
            message=(
                f"netCDF CRS ({ds.rio.crs}) does not match the domain CRS "
                f"({domain_crs_str}). Reproject your file before uploading."
            ),
        )

    for var_name, da in ds.data_vars.items():
        unit = da.attrs.get("units")
        if unit is not None:
            try:
                validate_unit(unit)
            except ValueError as e:
                raise ProcessingError(
                    code="INVALID_UNITS",
                    message=f"Variable {var_name!r} has invalid unit {unit!r}: {e}",
                )
        _check_netcdf_band(str(var_name), da)

    is_3d = "z" in ds.sizes
    if is_3d:
        positive = ds["z"].attrs.get("positive")
        if positive != "up":
            raise ProcessingError(
                code="MISSING_Z_POSITIVE",
                message=(
                    f"netCDF z-coord must have attr positive='up'; got {positive!r}."
                ),
            )
        z_vals = ds["z"].values
        if len(z_vals) < 2:
            raise ProcessingError(
                code="SINGLE_Z_LAYER",
                message=(
                    "netCDF 3D variable has only one z level; z_resolution "
                    "(cell thickness) cannot be derived from a single coordinate. "
                    "Upload as 2D (drop the z dim) or include at least two z levels."
                ),
            )
        diffs = np.diff(z_vals)
        if not np.allclose(diffs, diffs[0]):
            raise ProcessingError(
                code="NONUNIFORM_Z",
                message=(
                    "netCDF z-coord must be uniformly spaced (z_resolution is scalar)."
                ),
            )

    transform = ds.rio.transform()
    dx = abs(float(transform.a))
    dy = abs(float(transform.e))
    if not np.isclose(dx, dy):
        raise ProcessingError(
            code="NON_SQUARE_PIXELS",
            message=(
                f"netCDF has non-square pixels (dx={dx}, dy={dy}). "
                "Grid uploads require square pixels."
            ),
        )

    xmin, ymin, xmax, ymax = domain_gdf.total_bounds
    if num_buffer_cells > 0:
        padding = num_buffer_cells * dx
        xmin -= padding
        ymin -= padding
        xmax += padding
        ymax += padding
    try:
        ds = ds.rio.clip_box(minx=xmin, miny=ymin, maxx=xmax, maxy=ymax)
    except NoDataInBounds:
        raise ProcessingError(
            code="NO_OVERLAP",
            message="The uploaded netCDF does not overlap the domain extent.",
        )

    _store_unpacked(ds)
    _merge_nodata(ds)

    # Don't stamp grid_mapping into var.attrs. decode_coords="all" above put
    # it in var.encoding already; xarray's CF encoder migrates it to the
    # zarr's on-disk attrs at to_zarr time via pop_to(encoding, attrs, ...).
    # Stamping attrs ourselves makes that pop_to raise.

    return ds
