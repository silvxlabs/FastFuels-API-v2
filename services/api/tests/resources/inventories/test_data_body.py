"""
Parity of the off-loop inventory bodies with FastAPI's response_model output
and with the old pandas CSV body.
"""

import asyncio
import io
import json

import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from api.resources.inventories import cache
from api.resources.inventories.cache import (
    PartitionMeta,
    _read_row_group_sync,
    drop_pandas_index_columns,
    read_partition_table,
)
from api.resources.inventories.router import (
    _inventory_csv_body,
    _inventory_json_body,
)
from api.resources.inventories.schema import (
    InventoryDataResponse,
    InventoryJsonOrientation,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient


def _frame():
    return pd.DataFrame(
        {
            "height": [1.5, np.nan, 3.25],
            "species": [1, 2, 3],
            "name": ["a", None, "c"],
        }
    )


def _reference(df, orientation):
    app = FastAPI()

    @app.get("/", response_model=InventoryDataResponse)
    def route():
        if orientation == InventoryJsonOrientation.records:
            data = df.to_dict(orient="records")
        else:
            data = df.to_dict(orient="split")["data"]
        return InventoryDataResponse(
            partition=2, num_rows=len(df), columns=list(df.columns), data=data
        )

    reply = TestClient(app).get("/")
    assert reply.status_code == 200
    return reply.json()


@pytest.mark.parametrize("orientation", list(InventoryJsonOrientation))
def test_json_body_matches_response_model(orientation):
    df = _frame()
    body = _inventory_json_body(df, 2, orientation)
    assert json.loads(body) == _reference(df, orientation)


def test_nan_is_emitted_as_null():
    body = json.loads(_inventory_json_body(_frame(), 0, InventoryJsonOrientation.split))
    assert body["data"][1][0] is None


def _typed_frame() -> pd.DataFrame:
    """The column types inventories store, with nulls."""
    n = 12
    return pd.DataFrame(
        {
            "tree_id": np.arange(1, n + 1, dtype="int32"),
            "x": np.linspace(500000.125, 500100.5, n),
            "height": np.arange(n, dtype="float64") + 10.0,
            "dbh": [None if i % 4 == 0 else i * 2.5 + 1e-5 for i in range(n)],
            "fia_species_code": pd.array(
                [None if i % 3 == 0 else 122 for i in range(n)], dtype="Int64"
            ),
            "label": [None if i % 5 == 0 else f"t{i}" for i in range(n)],
            "category": pd.Categorical(
                [None if i % 6 == 0 else "ab"[i % 2] for i in range(n)]
            ),
            "flag": [bool(i % 2) for i in range(n)],
        }
    )


def _write(layout: str, df: pd.DataFrame, path) -> list[tuple[str, int]]:
    """Write ``df`` the way an inventory writer does; return (file, row group)
    pairs, one per partition."""
    if layout == "dask":  # standgen and uploader since #335
        dd.from_pandas(df, npartitions=2).to_parquet(
            path, write_metadata_file=True, write_index=False, row_group_size=4
        )
    elif layout == "dask_index":  # pre-#335: __null_dask_index__ column
        dd.from_pandas(df, npartitions=2).to_parquet(path, write_metadata_file=True)
    elif layout == "pandas_index":  # __index_level_0__ column
        path.mkdir()
        df.sample(frac=1, random_state=0).to_parquet(
            path / "part.0.parquet", row_group_size=5
        )
    else:  # Arrow writer with pandas metadata, as the uploader writes
        path.mkdir()
        table = pa.Table.from_pandas(df, preserve_index=False)
        pq.write_table(table, path / "part.0.parquet", row_group_size=5)
    return [
        (str(f), rg)
        for f in sorted(path.glob("*.parquet"))
        for rg in range(pq.ParquetFile(f).num_row_groups)
    ]


@pytest.mark.parametrize("layout", ["dask", "dask_index", "pandas_index", "arrow"])
@pytest.mark.parametrize(
    "columns",
    [
        None,
        ["dbh", "label", "x"],
        ["category", "flag", "tree_id"],
        ["dbh"],
        ["fia_species_code"],
        ["height"],
    ],
)
def test_csv_body_reads_like_to_csv(layout, columns, tmp_path, monkeypatch):
    """A CSV reader gets the same columns and values as from the old
    ``to_pandas().to_csv(index=False)`` body."""
    parts = _write(layout, _typed_frame(), tmp_path / "inv")
    monkeypatch.setattr(cache, "_partition_path", lambda _, p: p.path)
    index_columns = {"__null_dask_index__", "__index_level_0__"}

    for path, row_group in parts:
        partition = PartitionMeta(index=0, num_rows=0, path=path, row_group=row_group)
        table = asyncio.run(read_partition_table("inv", partition, columns=columns))
        old = _read_row_group_sync(path, row_group, columns).to_csv(index=False)

        actual = pd.read_csv(io.BytesIO(_inventory_csv_body(table)))
        expected = pd.read_csv(io.StringIO(old))

        assert not index_columns & set(table.column_names)
        assert list(actual.columns) == list(expected.columns)
        # Whole-number floats are written without ".0", so a reader can infer
        # int64 where it inferred float64 before: compare values only.
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_whole_number_float_column_reads_back_as_int():
    table = pa.table({"height": [10.0, 15.0], "dbh": [1.5, None]})
    df = pd.read_csv(io.BytesIO(_inventory_csv_body(table)))
    assert df["height"].dtype == "int64"
    assert df["dbh"].dtype == "float64"


def test_drop_index_columns_ignores_index_missing_from_file():
    """The pandas metadata may name an index column the file does not hold."""
    table = pa.Table.from_pandas(pd.DataFrame({"x": [1.0, 2.0]}, index=[5, 6]))
    table = table.drop_columns(["__index_level_0__"])
    assert drop_pandas_index_columns(table).column_names == ["x"]
