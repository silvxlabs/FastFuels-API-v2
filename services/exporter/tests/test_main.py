"""Tests for the exporter entry point module."""

import threading
import time

import dask
import dask.array as da
import exporter.main  # noqa: F401
import numpy as np


def test_dask_worker_count_is_set_on_import():
    """Importing the entry point caps dask's thread pool."""
    assert dask.config.get("num_workers") == 2


def test_request_thread_compute_uses_capped_pool():
    """A compute from a request thread runs on the capped pool.

    Dask gives each calling thread its own pool, and functions-framework
    serves requests from gunicorn threads, not the main thread.
    """
    threads = set()

    def record(block):
        threads.add(threading.get_ident())
        time.sleep(0.01)
        return block

    array = da.ones((16,), chunks=1).map_blocks(record, meta=np.array(()))
    worker = threading.Thread(target=array.compute)
    worker.start()
    worker.join()

    assert len(threads) == 2
