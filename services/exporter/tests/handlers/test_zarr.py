"""
Tests for the zipped-Zarr exporter handler.

Unit tests mock the grid load and write to an in-memory GCS stand-in.
"""

import io
import json
import os
import zipfile
from unittest.mock import patch

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
import zarr
from exporter.errors import ProcessingError
from exporter.handlers.grid import _ZipStreamStore, export_zarr
from rasterio.transform import from_bounds
from zarr.codecs import GzipCodec

from lib.zarr_utils import load_zarr, save_zarr
from tests.fake_gcs import UPLOADS, FailingBlob, FakeBlob

MOCK_UPLOAD = patch("exporter.storage._blob", side_effect=FakeBlob)


def make_test_dataset(
    crs: str = "EPSG:32611",
    shape: tuple[int, int] = (10, 10),
) -> xr.Dataset:
    """2D Dataset analogous to test_netcdf.make_test_dataset."""
    ny, nx = shape
    transform = from_bounds(
        500000, 5200000, 500000 + nx * 30, 5200000 + ny * 30, nx, ny
    )
    ds = xr.Dataset(
        {"fuel_load.1hr": (("y", "x"), np.random.rand(ny, nx).astype(np.float32))},
        coords={"y": np.arange(ny), "x": np.arange(nx)},
    )
    ds = ds.rio.write_crs(crs)
    ds = ds.rio.write_transform(transform)
    return ds


def noop_progress(message: str, percent: int | None = None) -> None:
    pass


class TestExportZarrUnit:
    """Unit tests for the Zarr handler — mock storage and the GCS upload."""

    @MOCK_UPLOAD
    @patch("exporter.handlers.grid.load_grid_zarr")
    def test_writes_zarr_format_3(self, mock_load, _mock_upload, tmp_path):
        """The exported store must be Zarr format v3.

        Users open this store with their own tooling and zarr-python 2.x
        cannot read v3, so the format version is part of the export contract
        and must not drift with the library default.
        """
        mock_load.return_value = make_test_dataset()

        gcs_path = export_zarr(
            {"id": "test-export"},
            {"grid_id": "grid-abc", "name": "zarr"},
            noop_progress,
        )

        extract_dir = tmp_path / "extracted"
        with zipfile.ZipFile(io.BytesIO(UPLOADS[gcs_path])) as zf:
            zf.extractall(extract_dir)

        group = zarr.open_group(str(extract_dir / "export.zarr"), mode="r")
        assert group.metadata.zarr_format == 3
        assert group["fuel_load.1hr"].metadata.zarr_format == 3

    @MOCK_UPLOAD
    @patch("exporter.handlers.grid.load_grid_zarr")
    def test_no_stored_entry_has_a_data_descriptor(self, mock_load, _mock_upload):
        """Front-to-back readers cannot find the end of a stored entry whose
        size follows its data, so every file in the streamed zip is deflated."""
        mock_load.return_value = make_test_dataset()

        gcs_path = export_zarr({"id": "test-export"}, {"grid_id": "g"}, noop_progress)

        with zipfile.ZipFile(io.BytesIO(UPLOADS[gcs_path])) as zf:
            infos = zf.infolist()
        assert "export.zarr/zarr.json" in [i.filename for i in infos]
        for info in infos:
            assert info.flag_bits & 0x08, info.filename
            assert info.compress_type == zipfile.ZIP_DEFLATED, info.filename

    @MOCK_UPLOAD
    @patch("exporter.handlers.grid.load_grid_zarr")
    def test_chunk_codec_is_pinned_to_zstd(self, mock_load, _mock_upload, tmp_path):
        """A source grid stored with another codec still exports as zstd."""
        source = tmp_path / "source.zarr"
        ds = make_test_dataset()
        ds.to_zarr(
            source,
            zarr_format=3,
            encoding={"fuel_load.1hr": {"compressors": [GzipCodec()]}},
        )
        mock_load.return_value = xr.open_zarr(source)

        gcs_path = export_zarr({"id": "test-export"}, {"grid_id": "g"}, noop_progress)

        with zipfile.ZipFile(io.BytesIO(UPLOADS[gcs_path])) as zf:
            meta = json.loads(zf.read("export.zarr/fuel_load.1hr/zarr.json"))
        codecs = [c["name"] for c in meta["codecs"]]
        assert codecs == ["bytes", "zstd"]

    @MOCK_UPLOAD
    @patch("exporter.handlers.grid.load_grid_zarr")
    def test_zip_matches_a_directory_store(self, mock_load, _mock_upload, tmp_path):
        """The streamed zip holds the same files, byte for byte, as to_zarr
        into a directory: edge chunks that do not fill a whole chunk, chunks
        that are all fill value (not written), and a 3D band."""
        ny, nx = 257, 300
        f = np.random.rand(ny, nx).astype(np.float32)
        f[:100] = np.nan
        elev = np.full((ny, nx), 32767, np.int16)
        elev[200:] = 7
        ds = xr.Dataset(
            {
                "fuel_load.1hr": (("y", "x"), f),
                "elevation": (("y", "x"), elev),
                "bulk_density": (
                    ("z", "y", "x"),
                    np.random.rand(2, ny, nx).astype(np.float32),
                ),
            },
            coords={
                "z": [0.5, 1.5],
                "y": np.arange(ny) * -30.0,
                "x": np.arange(nx) * 30.0,
            },
        )
        ds["elevation"].encoding["_FillValue"] = 32767
        save_zarr(str(tmp_path / "source.zarr"), ds, (1, 100, 128))
        mock_load.side_effect = lambda _: load_zarr(str(tmp_path / "source.zarr"))

        gcs_path = export_zarr({"id": "test-export"}, {"grid_id": "g"}, noop_progress)

        with zipfile.ZipFile(io.BytesIO(UPLOADS[gcs_path])) as zf:
            streamed = {i.filename: zf.read(i) for i in zf.infolist()}

        # The same export, written the way the handler did before #608.
        expected_ds = load_zarr(str(tmp_path / "source.zarr"))
        for variable in expected_ds.variables.values():
            variable.encoding.pop("compressor", None)
            variable.encoding["compressors"] = (
                zarr.codecs.ZstdCodec(level=0, checksum=False),
            )
        expected_ds.to_zarr(tmp_path / "expected" / "export.zarr", zarr_format=3)
        expected = {}
        for root, _, files in os.walk(tmp_path / "expected"):
            for name in files:
                path = os.path.join(root, name)
                with open(path, "rb") as fh:
                    expected[os.path.relpath(path, tmp_path / "expected")] = fh.read()

        assert any("/c/" in key for key in expected)
        assert streamed.keys() == expected.keys()
        for key, data in expected.items():
            assert streamed[key] == data, key

    @MOCK_UPLOAD
    @patch("exporter.handlers.grid.load_grid_zarr")
    @patch(
        "exporter.handlers.grid.tempfile.TemporaryDirectory", side_effect=AssertionError
    )
    def test_writes_nothing_to_tmp(self, _mock_tmp, mock_load, _mock_upload):
        """/tmp is memory on Cloud Run, so the store is never staged there."""
        mock_load.return_value = make_test_dataset()

        gcs_path = export_zarr({"id": "test-export"}, {"grid_id": "g"}, noop_progress)

        assert gcs_path in UPLOADS

    @patch("exporter.storage._blob", side_effect=FailingBlob)
    @patch("exporter.handlers.grid.load_grid_zarr")
    def test_upload_failure_is_an_upload_error(self, mock_load, _mock_blob):
        """An upload that fails while Zarr writes chunks is UPLOAD_ERROR."""
        ds = make_test_dataset(shape=(300, 300))
        ds["fuel_load.1hr"] = ds["fuel_load.1hr"].chunk(100)
        mock_load.return_value = ds

        with pytest.raises(ProcessingError) as info:
            export_zarr({"id": "e"}, {"grid_id": "g"}, noop_progress)

        assert info.value.code == "UPLOAD_ERROR"
        assert "chunk rejected" in info.value.message


class TestZipStreamStore:
    def test_second_write_of_a_chunk_raises(self):
        """A chunk in the zip cannot be replaced, so a rewrite fails loudly
        instead of adding a duplicate entry."""
        with zipfile.ZipFile(io.BytesIO(), "w") as zf:
            store = _ZipStreamStore(zf, prefix="export.zarr/")
            a = zarr.create_array(store, name="a", shape=(4,), chunks=(4,), dtype="i4")
            a[:] = 1
            with pytest.raises(RuntimeError, match="a/c/0"):
                a[:] = 2
