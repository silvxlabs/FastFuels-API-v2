"""
Grid export handlers.

Loads a grid from Zarr, optionally selects a band subset,
and writes the requested format to GCS.
"""

import asyncio
import logging
import math
import struct
import threading
import traceback
import zipfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from rasterio.io import MemoryFile
from xarray.conventions import encode_cf_variable
from zarr.codecs import ZstdCodec
from zarr.storage import MemoryStore

from exporter.errors import ProcessingError
from exporter.filename import sanitize_filename
from exporter.storage import compose, delete_objects, load_grid_zarr, open_upload
from lib.config import EXPORTS_BUCKET

logger = logging.getLogger(__name__)

# Shared GeoTIFF nodata for integer bands whose own nodata values disagree.
_SHARED_NODATA = -9999

# GeoTIFF tile edge.
_TILE = 512

# Chunk codec of the exported Zarr store, pinned like zarr_format so a library
# default change can't alter what users receive.
_ZARR_COMPRESSORS = (ZstdCodec(level=0, checksum=False),)


class _ZipStreamStore(MemoryStore):
    """Zarr store that writes each chunk straight into a zip as Zarr makes it.

    Zarr writes every chunk once and rewrites the ``zarr.json`` metadata
    documents as it goes, so only the metadata stays in memory until
    ``write_metadata``. A chunk in the zip cannot be read back or replaced, so
    a second write of one raises instead of adding a duplicate entry.
    """

    def __init__(self, zf: zipfile.ZipFile, prefix: str):
        super().__init__()
        self._zf = zf
        self._prefix = prefix
        self._lock = threading.Lock()
        self._chunks: set[str] = set()

    def with_read_only(self, read_only: bool = False) -> "_ZipStreamStore":
        if read_only:
            raise NotImplementedError("_ZipStreamStore is write-only")
        return self

    @staticmethod
    def _is_metadata(key: str) -> bool:
        return key == "zarr.json" or key.endswith("/zarr.json")

    def _write_chunk(self, key: str, data: bytes) -> None:
        with self._lock:
            if key in self._chunks:
                raise RuntimeError(f"Zarr wrote chunk {key} twice")
            self._chunks.add(key)
            self._zf.writestr(self._prefix + key, data)

    async def set(self, key, value, byte_range=None) -> None:
        if self._is_metadata(key):
            return await super().set(key, value, byte_range)
        if byte_range is not None:
            raise NotImplementedError("_ZipStreamStore cannot write a byte range")
        # Off the event loop: the zip write can block on the upload, and Zarr
        # reads the source chunks on the same loop.
        await asyncio.to_thread(self._write_chunk, key, value.to_bytes())

    async def get(self, key, prototype=None, byte_range=None):
        if key in self._chunks:
            raise RuntimeError(f"Chunk {key} is already in the zip")
        return await super().get(key, prototype, byte_range)

    async def exists(self, key: str) -> bool:
        return key in self._chunks or await super().exists(key)

    async def delete(self, key: str) -> None:
        if key in self._chunks:
            raise RuntimeError(f"Chunk {key} is already in the zip")
        await super().delete(key)

    def write_metadata(self) -> None:
        """Write the final metadata documents into the zip."""
        for key in sorted(self._store_dict):
            self._zf.writestr(self._prefix + key, self._store_dict[key].to_bytes())


def _load_and_select_bands(
    source: dict,
    progress: Callable[[str, int | None], None],
) -> xr.Dataset:
    """Load a grid from Zarr and optionally select a band subset.

    Args:
        source: Source configuration with grid_id and optional bands
        progress: Progress callback (message, percent)

    Returns:
        Dataset with grid data, optionally subset to requested bands
    """
    grid_id = source["grid_id"]
    band_subset = source.get("bands")

    progress("Loading grid data...", 30)
    try:
        ds = load_grid_zarr(grid_id)
    except Exception as e:
        raise ProcessingError(
            code="GRID_LOAD_ERROR",
            message=f"Failed to load grid {grid_id}: {e}",
            suggestion="Ensure the grid exists and has completed processing.",
            traceback=traceback.format_exc(),
        )

    if band_subset:
        progress("Selecting bands...", 50)
        missing = [b for b in band_subset if b not in ds.data_vars]
        if missing:
            raise ProcessingError(
                code="BAND_NOT_FOUND",
                message=f"Bands not found in grid: {missing}",
                suggestion=f"Available bands: {list(ds.data_vars)}",
            )
        ds = ds[band_subset]

    return ds


def _is_nan(value) -> bool:
    """True if value is a NaN float; tolerant of non-float nodata (int, None)."""
    try:
        return math.isnan(value)
    except (TypeError, ValueError):
        return False


def _nodata_is_uniform(ds: xr.Dataset) -> bool:
    """True when every band shares one nodata value (NaN counts as a match).

    A GeoTIFF carries a single file-level nodata, and rioxarray's
    ``Dataset.to_raster`` only handles a uniform nodata across bands — it
    raises on a heterogeneous list (e.g. distinct per-band integer sentinels,
    now preserved because grids load raw). When bands disagree we fall back to
    a stacked, uniform-dtype write instead.
    """
    nodatas = [ds[v].rio.nodata for v in ds.data_vars]
    if len(nodatas) <= 1:
        return True
    first = nodatas[0]
    for n in nodatas[1:]:
        same = (n is None and first is None) or (
            n is not None
            and first is not None
            and ((_is_nan(n) and _is_nan(first)) or n == first)
        )
        if not same:
            return False
    return True


def _stack_with_shared_nodata(ds: xr.Dataset) -> xr.DataArray:
    """Stack bands into one array that carries a single nodata value.

    Each band's cells at its own nodata are set to a shared sentinel: NaN when
    the stacked dtype is floating, else -9999 (integer dtypes are widened to
    a signed type that holds it).
    """
    dtype = np.result_type(*(ds[v].dtype for v in ds.data_vars))
    if np.issubdtype(dtype, np.integer):
        dtype = np.result_type(dtype, np.int16)
    sentinel = np.nan if np.issubdtype(dtype, np.floating) else _SHARED_NODATA

    bands = {}
    for name in ds.data_vars:
        da = ds[name]
        nodata = da.rio.nodata
        if nodata is None:
            is_nodata = xr.zeros_like(da, dtype=bool)
        elif _is_nan(nodata):
            is_nodata = da.isnull()
        else:
            is_nodata = da == nodata
        bands[name] = da.astype(dtype).where(~is_nodata, sentinel)
        bands[name].encoding.pop("_FillValue", None)
        bands[name].attrs.pop("_FillValue", None)

    stacked = ds.assign(bands).to_array(dim="band")
    # rioxarray writes long_name as the GeoTIFF band descriptions.
    stacked.attrs["long_name"] = tuple(str(v) for v in ds.data_vars)
    return stacked.rio.write_nodata(sentinel, encoded=False)


def _geotiff_options() -> dict:
    """GeoTIFF creation options: band-interleaved 512 x 512 tiles, DEFLATE.

    Band interleave lets each tile of each band be written and compressed
    once; pixel interleave would rewrite every tile once per band (#608).
    No predictor: it made every real test grid larger and slower to write
    (CHMs 46-50% larger). A smooth float DEM is the exception: PREDICTOR=3
    made a synthetic 1 m DEM 30% smaller. One predictor applies to all
    bands, so this favors CHMs.
    """
    return {
        "driver": "GTiff",
        "tiled": True,
        "blockxsize": _TILE,
        "blockysize": _TILE,
        "interleave": "band",
        "compress": "DEFLATE",
        # GDAL's default (IF_NEEDED) judges the size before compression, so a
        # compressed file always starts as classic TIFF and fails past 4 GiB.
        # IF_SAFER switches to BigTIFF once the uncompressed size passes 2 GiB.
        "bigtiff": "IF_SAFER",
        "lock": threading.Lock(),
    }


def _tile_index_locations(head: bytes) -> tuple[str, list[tuple[int, int, str]]]:
    """Find the TileOffsets and TileByteCounts arrays in a TIFF's first IFD.

    Returns the byte order and, for each of the two tags, the byte position of
    its values, the value count and the struct code of one value.
    """
    order = "<" if head[:2] == b"II" else ">"
    bigtiff = struct.unpack(order + "H", head[2:4])[0] == 43
    # Entry layout: 2-byte tag, 2-byte type, value count, then the values
    # themselves if they fit, else their position.
    if bigtiff:
        ifd = struct.unpack_from(order + "Q", head, 8)[0]
        entries = struct.unpack_from(order + "Q", head, ifd)[0]
        pos, size, count_code, inline = ifd + 8, 20, "Q", 8
    else:
        ifd = struct.unpack_from(order + "I", head, 4)[0]
        entries = struct.unpack_from(order + "H", head, ifd)[0]
        pos, size, count_code, inline = ifd + 2, 12, "I", 4
    value_codes = {4: "I", 16: "Q"}  # TIFF LONG, LONG8
    found = {}
    for i in range(entries):
        entry = pos + i * size
        tag, typ = struct.unpack_from(order + "HH", head, entry)
        if tag not in (324, 325):  # TileOffsets, TileByteCounts
            continue
        count = struct.unpack_from(order + count_code, head, entry + 4)[0]
        value_at = entry + 4 + struct.calcsize(count_code)
        code = value_codes[typ]
        if count * struct.calcsize(code) > inline:
            value_at = struct.unpack_from(order + count_code, head, value_at)[0]
        found[tag] = (value_at, count, code)
    return order, [found[324], found[325]]


def _encoded_bands(tiles: xr.Dataset | xr.DataArray, dtype: np.dtype):
    """The (band, y, x) dask array that rioxarray's ``to_raster`` would write."""
    if isinstance(tiles, xr.Dataset):
        bands = tiles.to_array(dim="band")
        # As rioxarray's Dataset.to_raster: an encoded nodata wins.
        encoded = [tiles[v].rio.encoded_nodata for v in tiles.data_vars]
        encoded = [n for n in encoded if n is not None]
        if encoded:
            bands = bands.rio.write_nodata(encoded[0], encoded=True)
    else:
        bands = tiles
    return encode_cf_variable(bands.variable).data.astype(dtype)


def _tile_rows(bands) -> Iterator[np.ndarray]:
    """Yield each band's 512-row strips in file order: band 0 top to bottom,
    then band 1.

    Reads follow the source's own row chunks, so each chunk is read from GCS
    once, and rows past a strip are kept for the next one. The next chunk row
    is read while the caller compresses.
    """
    count, height, width = bands.shape
    edges = np.cumsum((0, *bands.chunks[1]))
    reads = [
        (b, int(a), int(z)) for b in range(count) for a, z in zip(edges, edges[1:])
    ]

    def read(i):
        b, a, z = reads[i]
        return np.asarray(bands[b, a:z].compute())

    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = [reader.submit(read, 0)]
        done = 0

        def next_block():
            nonlocal done
            block = pending.pop().result()
            done += 1
            if done < len(reads):
                pending.append(reader.submit(read, done))
            return block

        for _ in range(count):
            # buffer holds rows first, first + 1, ... of this band.
            buffer, first = np.empty((0, width), bands.dtype), 0
            for top in range(0, height, _TILE):
                bottom = min(top + _TILE, height)
                while first + len(buffer) < bottom:
                    buffer = np.concatenate([buffer, next_block()])
                yield buffer[top - first : bottom - first]
                buffer, first = buffer[bottom - first :], bottom


def _compress_strip(strip: np.ndarray) -> list[bytes]:
    """Compress one 512-row strip of one band into GeoTIFF tiles, left to right.

    GDAL writes the strip as a small TIFF in memory with the export's tile
    and compression options, and the compressed tiles are copied out of it.
    """
    options = {
        k: v for k, v in _geotiff_options().items() if k not in ("lock", "bigtiff")
    }
    height, width = strip.shape
    with MemoryFile() as mem:
        with mem.open(
            width=width, height=height, count=1, dtype=strip.dtype, **options
        ) as tif:
            tif.write(strip, 1)
        data = mem.read()
    order, ((offsets_at, n, offset_code), (sizes_at, _, size_code)) = (
        _tile_index_locations(data)
    )
    offsets = struct.unpack_from(order + offset_code * n, data, offsets_at)
    sizes = struct.unpack_from(order + size_code * n, data, sizes_at)
    return [data[o : o + size] for o, size in zip(offsets, sizes)]


def _stream_geotiff(tiles: xr.Dataset | xr.DataArray, gcs_path: str) -> None:
    """Write a tiled DEFLATE GeoTIFF to GCS without a local file.

    A TIFF starts with an index of each tile's position and size, which are
    known only once every tile is compressed. So GDAL writes the header, tags
    and an empty index; the tiles stream to one object; the filled-in header
    goes to a second; and GCS joins the two.
    """
    arrays = tiles.data_vars.values() if isinstance(tiles, xr.Dataset) else [tiles]
    if any(a.chunks is None for a in arrays):
        # rioxarray writes in-memory data into the template; keep it lazy.
        tiles = tiles.chunk()
    with MemoryFile(ext=".tif") as template:
        tiles.rio.to_raster(
            template.name, **_geotiff_options(), sparse_ok=True, compute=False
        )
        head = bytearray(template.read())
        with template.open() as t:
            dtype = np.dtype(t.dtypes[0])
            height, width, count = t.height, t.width, t.count

    order, ((offsets_at, n_tiles, offset_code), (sizes_at, _, size_code)) = (
        _tile_index_locations(bytes(head))
    )
    rows, cols = -(-height // _TILE), -(-width // _TILE)
    if n_tiles != count * rows * cols:
        raise RuntimeError(
            f"GDAL laid out {n_tiles} tiles, expected {count * rows * cols}"
        )

    bands = _encoded_bands(tiles, dtype)
    if bands.ndim == 2:
        bands = bands[None]
    if bands.chunks[0] != (1,) * count:
        bands = bands.rechunk({0: 1})
    offsets, sizes = [], []
    head_path, body_path = f"{gcs_path}.head", f"{gcs_path}.tiles"
    try:
        with open_upload(body_path) as body:
            position = len(head)
            for strip in _tile_rows(bands):
                for data in _compress_strip(strip):
                    body.write(data)
                    offsets.append(position)
                    sizes.append(len(data))
                    position += len(data)
        struct.pack_into(order + offset_code * n_tiles, head, offsets_at, *offsets)
        struct.pack_into(order + size_code * n_tiles, head, sizes_at, *sizes)
        with open_upload(head_path) as f:
            f.write(head)
        compose([head_path, body_path], gcs_path)
    finally:
        delete_objects([head_path, body_path])


def export_geotiff(
    export: dict,
    source: dict,
    progress: Callable[[str, int | None], None],
) -> str:
    """Export a grid to GeoTIFF format.

    Args:
        export: Export document from Firestore
        source: Source configuration (grid_id, bands)
        progress: Progress callback (message, percent)

    Returns:
        GCS path to the exported GeoTIFF file
    """
    export_id = export["id"]
    ds = _load_and_select_bands(source, progress)

    # GeoTIFF is a 2D raster format; a 3D voxel grid (z, y, x) can't be written.
    # The API rejects this at request time (#243); this guards the case where a
    # 3D grid reaches the exporter another way, with a clear message instead of
    # the catch-all GEOTIFF_WRITE_ERROR below.
    if "z" in ds.dims:
        raise ProcessingError(
            code="GEOTIFF_UNSUPPORTED_DIMENSIONALITY",
            message="GeoTIFF is a 2D raster format and cannot represent a 3D voxel grid.",
            suggestion="Use the `netcdf` or `zarr` export format for 3D fuel grids.",
        )

    progress("Writing GeoTIFF...", 70)
    filename = sanitize_filename(export.get("name", ""), ".tif")
    gcs_path = f"gs://{EXPORTS_BUCKET}/{export_id}/{filename}"
    try:
        if _nodata_is_uniform(ds):
            _stream_geotiff(ds, gcs_path)
        else:
            # Bands carry distinct nodata (e.g. LANDFIRE aspect -1 next to
            # elevation 32767). A GeoTIFF has one dtype and one file-level
            # nodata, so map every band's nodata onto a shared value.
            _stream_geotiff(_stack_with_shared_nodata(ds), gcs_path)
    except ProcessingError:
        raise
    except Exception as e:
        raise ProcessingError(
            code="GEOTIFF_WRITE_ERROR",
            message=f"Failed to write GeoTIFF: {e}",
            suggestion="This may indicate an issue with the grid's spatial metadata.",
            traceback=traceback.format_exc(),
        )

    return gcs_path


def export_zarr(
    export: dict,
    source: dict,
    progress: Callable[[str, int | None], None],
) -> str:
    """Export a grid to zipped Zarr format.

    Args:
        export: Export document from Firestore
        source: Source configuration (grid_id, bands)
        progress: Progress callback (message, percent)

    Returns:
        GCS path to the exported zip file
    """
    export_id = export["id"]
    ds = _load_and_select_bands(source, progress)

    progress("Writing Zarr...", 70)
    filename = sanitize_filename(export.get("name", ""), ".zip")
    gcs_path = f"gs://{EXPORTS_BUCKET}/{export_id}/{filename}"

    for variable in ds.variables.values():
        variable.encoding.pop("compressor", None)
        variable.encoding["compressors"] = _ZARR_COMPRESSORS

    # Chunks stream into the zip, and the zip streams to GCS, so nothing is
    # staged in /tmp. A streamed zip puts each entry's size after its data, and
    # front-to-back readers (Java's ZipInputStream) cannot find the end of a
    # stored entry. So every entry is deflated, at level 1 because zstd
    # already compressed the chunks.
    try:
        with (
            open_upload(gcs_path) as f,
            zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf,
        ):
            store = _ZipStreamStore(zf, prefix="export.zarr/")
            # The format version is part of the export contract: users open this
            # store with their own tooling, and zarr-python 2.x cannot read v3.
            # Pinned rather than left to the library default so a future default
            # flip can't silently change what users receive.
            ds.to_zarr(store, zarr_format=3)
            store.write_metadata()
    except ProcessingError:
        raise
    except Exception as e:
        raise ProcessingError(
            code="ZARR_WRITE_ERROR",
            message=f"Failed to write Zarr export: {e}",
            suggestion="This may indicate an issue with the grid data.",
            traceback=traceback.format_exc(),
        )

    return gcs_path
