"""
GDAM allometry imputation handler.

Fills the missing morphology columns (dbh, crown ratio, species, crown base
height) of a tree inventory by calling the external GDAM batch-prediction API
with its flow-matching model, pinned to one version (``GDAM_MODEL``). With the
``gdam`` crown base height model the crown base comes from GDAM's uncompacted
crown ratio (``UNCRCD``), and a kept crown base is sent to GDAM as one. With any
other model it comes from that core model, run on the filled species, crown
ratio, dbh and height, and GDAM's ``UNCRCD`` is ignored.

With ``overwrite`` the selected columns are dropped before GDAM is called, so
GDAM never sees the old values and every row takes the new one.

This module is split into two layers:
- pure marshalling functions (v2 <-> GDAM units/shape), unit-tested directly;
- the `handle_gdam` orchestration that maps each dask partition through GDAM
  (convert -> predict -> fill-missing) and saves, so the whole inventory is never
  held in memory at once.

Unit and coordinate conventions (verified against a live GDAM probe; UNCRCD and
the coverage 400 are from the v3_conus.1 contract):
- v2 parquet: x/y in the domain CRS (m), height m, dbh cm, crown_ratio fraction
  0-1, fia_species_code FIA integer.
- GDAM: Lat/Lon (EPSG:4326), HT feet, DIA inches, CR **percent 0-100** (its
  docstring says 0-1, but the live API returns 0-100), UNCRCD percent of HT like
  CR (CR <= UNCRCD in every response row), SPCD FIA integer (returned as a
  float). Response columns are name-keyed, reordered vs the request, and omit
  Lat/Lon; rows align to the request via the returned `index`. A tree outside
  GDAM's coverage (the conterminous US) gets a 400.

Reproducibility: each predicted value is one random draw. The draws depend on the
model version, the seed and the trees of the request, so each partition sends a
seed derived from the request's ``seed`` and the partition number
(``batch_seed``); inventories created before ``seed`` was recorded use their id
instead. The same seed and source re-form the same partitions, and so reproduce
the same values, as long as ``GDAM_MODEL`` and ``GDAM_BATCH_SIZE`` are unchanged.
"""

import hashlib
import json
import logging
import time

import httpx
import numpy as np
import pandas as pd
import pint
import pyproj
from fastfuels_core.allometry.crown_ratio import FIA_NATIONAL_LOGIT_2026

from lib.errors import ProcessingError
from standgen import config
from standgen.crown_base import CROWN_BASE_INPUTS, fill_crown_base_height
from standgen.region import in_pacific_northwest
from standgen.storage import load_inventory_parquet, save_parquet_with_summary

logger = logging.getLogger(__name__)

ureg = pint.UnitRegistry()
Q_ = ureg.Quantity

# v2 morphology columns GDAM predicts.
GDAM_COLUMNS = ("dbh", "crown_ratio", "fia_species_code")
# Every imputable column, with the dtype each carries in the output. Order
# matters: columns absent from a partition are appended in this order, and the
# result `meta` must match.
IMPUTED_COLUMNS = (*GDAM_COLUMNS, "crown_base_height")
_IMPUTED_DTYPES = {
    "dbh": "float64",
    "crown_ratio": "float64",
    "fia_species_code": "Int64",
    "crown_base_height": "float64",
}
# Columns GDAM needs on every source row.
REQUIRED_COLUMNS = ("x", "y", "height")

# The GDAM model every request names. The version is pinned so a change of GDAM's
# default can't change our output. "overhead": every tree is visible from above,
# as trees detected on a canopy height model are.
GDAM_MODEL = {
    "name": "flow_matching",
    "version": "v3_conus.2",
    "tree_observation": "overhead",
}

# GDAM's uncompacted crown ratio column, percent of HT.
UNCRCD = "UNCRCD"

# The crown base height model name that takes the crown base from GDAM.
GDAM_CROWN_BASE_MODEL = "gdam"


def _reproject_to_lonlat(x, y, source_crs):
    """Reproject domain-CRS x/y arrays to (lon, lat) in EPSG:4326.

    The transformer is built here (not cached at module scope) with the CRS passed
    as a string — the pickle-safe pattern used across standgen reprojection.
    """
    transformer = pyproj.Transformer.from_crs(
        str(source_crs), "EPSG:4326", always_xy=True
    )
    lon, lat = transformer.transform(x, y)
    return lon, lat


def batch_seed(seed: int | str, partition: int) -> int:
    """GDAM seed for one partition, in [0, 2**32 - 1].

    ``seed`` is the request's seed, or the inventory id for inventories created
    before the seed was recorded. Stable for the same seed and partition (so a
    rerun reproduces the draws) and different across partitions (so batches
    don't reuse the same noise).
    """
    digest = hashlib.sha256(f"{seed}/{partition}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def build_batch_payload(df: pd.DataFrame, source_crs, seed: int) -> dict:
    """Build a GDAM /predict/batch request body from a v2 inventory chunk.

    Names ``GDAM_MODEL`` with ``seed``. Reprojects x/y to Lat/Lon and converts
    height to feet (both required). Any present morphology columns are sent as
    conditioning inputs (dbh cm->in, crown_ratio fraction->percent,
    fia_species_code->SPCD, crown_base_height->UNCRCD percent of height); absent
    ones are omitted. Environmental fields (elevation/slope/aspect) are never
    sent — GDAM auto-extracts them.

    Column dtypes are trusted from the inventory: the upload path — the only way
    users supply an inventory — runs a pandera schema that coerces species to a
    nullable ``Int64``, and that dtype survives the parquet round-trip. So
    ``to_json`` serializes each column correctly on its own (ints/null for SPCD,
    floats/null elsewhere) with no per-value casting. The species column is kept
    as-is rather than ``.to_numpy()``-ed, so its ``Int64`` dtype is preserved
    through serialization instead of collapsing to a float.
    """
    lon, lat = _reproject_to_lonlat(df["x"].to_numpy(), df["y"].to_numpy(), source_crs)
    payload = pd.DataFrame({"Lat": lat, "Lon": lon}, index=df.index)
    payload["HT"] = Q_(df["height"].to_numpy(), "m").to("ft").magnitude
    if "dbh" in df.columns:
        payload["DIA"] = Q_(df["dbh"].to_numpy(), "cm").to("inch").magnitude
    if "crown_ratio" in df.columns:
        payload["CR"] = df["crown_ratio"].to_numpy() * 100.0  # fraction -> percent
    if "fia_species_code" in df.columns:
        payload["SPCD"] = df["fia_species_code"]  # keep Int64 -> serializes as int
    if "crown_base_height" in df.columns:
        crown_base = df["crown_base_height"].to_numpy(dtype=float, na_value=np.nan)
        payload[UNCRCD] = np.clip(
            100.0 * (1.0 - crown_base / df["height"].to_numpy(dtype=float)), 0, 100
        )

    return {
        "trees": json.loads(payload.to_json(orient="split", double_precision=15)),
        "model": {**GDAM_MODEL, "seed": seed},
    }


def parse_gdam_response(response: dict) -> pd.DataFrame:
    """Convert a GDAM /predict/batch response into v2-unit imputed columns.

    Selects DIA/CR/SPCD/UNCRCD by **name** (response column order differs from
    the request) and indexes the result by the returned `index` so callers join
    by index, not position. Converts DIA in->cm, CR and UNCRCD percent->fraction,
    SPCD float->int.
    """
    predictions = response["predictions"]
    frame = pd.DataFrame(
        predictions["data"],
        columns=predictions["columns"],
        index=predictions["index"],
    )
    out = pd.DataFrame(index=frame.index)
    out["dbh"] = Q_(frame["DIA"].to_numpy(dtype=float), "inch").to("cm").magnitude
    out["crown_ratio"] = (
        frame["CR"].to_numpy(dtype=float) / 100.0
    )  # percent -> fraction
    spcd = frame["SPCD"].to_numpy(dtype=float).round()  # float -> int (nullable)
    out["fia_species_code"] = pd.array(spcd, dtype="Int64")
    out["uncompacted_crown_ratio"] = frame[UNCRCD].to_numpy(dtype=float) / 100.0
    return out


def uncompacted_crown_base_height(height, uncompacted_crown_ratio) -> np.ndarray:
    """Crown base height (m): ``height * (1 - uncompacted_crown_ratio)``, clamped
    to [0, height]."""
    height = np.asarray(height, dtype=float)
    crown_base = height * (1.0 - np.asarray(uncompacted_crown_ratio, dtype=float))
    return np.clip(crown_base, 0.0, height)


def fill_missing(
    source_df: pd.DataFrame, predicted_df: pd.DataFrame, columns=GDAM_COLUMNS
) -> pd.DataFrame:
    """Fill only the originally-missing morphology cells from GDAM predictions.

    Only the requested `columns` are filled (default: all GDAM columns);
    columns left out are untouched, so the caller can impute a subset. Within a
    filled column, existing non-null values in `source_df` are preserved verbatim;
    cells that are null (or whose column is absent) are taken from `predicted_df`.
    Rows are aligned by index. x/y/height and any other source columns are
    untouched.
    """
    result = source_df.copy()
    for col in columns:
        predicted = predicted_df[col].reindex(result.index)
        if col in result.columns:
            result[col] = result[col].where(result[col].notna(), predicted)
        else:
            result[col] = predicted
    return result


# httpx transport errors worth retrying: the connection dropped or the server
# disconnected mid-response (e.g. the SSL UNEXPECTED_EOF seen when GDAM recycles
# instances under load). These fail fast, so a retry is cheap. Read/write and
# connect *timeouts* are deliberately excluded — they already burned the
# per-request budget, so retrying only risks the caller's Cloud Run deadline.
_RETRYABLE_TRANSPORT_ERRORS = (
    httpx.ConnectError,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)
# Statuses worth retrying: 429 (GDAM's rate limit at the load balancer) and the
# gateway errors a scaling or redeploying Cloud Run service returns. A 500 is
# terminal: GDAM returns it for failures a retry won't fix. The exception is
# Cloud Run's own 500, sent when a request waits too long for an instance during
# scale-out: an HTML page, not GDAM's JSON, carrying ``_CLOUD_RUN_500_MARKER``.
# A 400 is terminal too: GDAM returns it for a tree outside its coverage.
_RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})
_CLOUD_RUN_500_MARKER = "please try again in 30 seconds"
_RETRY_BACKOFF_BASE_S = 0.5
# Longest Retry-After honored; standgen's whole request has a deadline.
_MAX_RETRY_AFTER_S = 30.0


def _retry_delay(attempt: int, response=None) -> float:
    """Seconds to wait before the next attempt: the response's Retry-After (in
    seconds, capped) when it has one, else exponential backoff."""
    if response is not None:
        try:
            return min(float(response.headers["Retry-After"]), _MAX_RETRY_AFTER_S)
        except (KeyError, TypeError, ValueError):
            pass
    return _RETRY_BACKOFF_BASE_S * (2**attempt)


def _is_retryable_status(response) -> bool:
    """Whether a non-2xx response is transient: a retryable status, or Cloud
    Run's own 500 (non-JSON, with ``_CLOUD_RUN_500_MARKER``)."""
    if response.status_code in _RETRYABLE_STATUSES:
        return True
    if response.status_code != 500:
        return False
    try:
        response.json()
        return False
    except ValueError:
        return _CLOUD_RUN_500_MARKER in response.text.lower()


def _error_detail(response) -> str:
    """GDAM's error ``detail``, else the response body."""
    try:
        return str(response.json()["detail"])
    except Exception:
        return response.text


def _post_batch(payload: dict) -> dict:
    """POST one partition's trees to GDAM and return the parsed JSON.

    A transient error — a dropped/reset connection, a 429, a 502/503/504 or
    Cloud Run's own 500 when no instance became available — is retried up to
    ``GDAM_MAX_ATTEMPTS`` times, waiting for the response's Retry-After or with
    exponential backoff, so one blip doesn't fail the whole inventory. A 400 is
    terminal (`GDAM_REQUEST_REJECTED`, with GDAM's detail): GDAM returns it for a
    tree outside its coverage. Any other non-2xx status (GDAM's own 500 included)
    or a timeout is terminal (`GDAM_REQUEST_FAILED`): a bad request or a
    sustained-unhealthy GDAM won't be fixed by re-running the task, and the 120s
    timeout already absorbs cold starts.
    """
    last_exc = None
    for attempt in range(config.GDAM_MAX_ATTEMPTS):
        retry_response = None
        try:
            response = httpx.post(
                f"{config.GDAM_API_URL}/predict/batch",
                json=payload,
                timeout=config.GDAM_REQUEST_TIMEOUT_S,
            )
            response.raise_for_status()
            return response.json()
        except _RETRYABLE_TRANSPORT_ERRORS as e:
            last_exc = e
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 400:
                raise ProcessingError(
                    code="GDAM_REQUEST_REJECTED",
                    message=(
                        f"GDAM rejected the prediction request: "
                        f"{_error_detail(e.response)}"
                    ),
                    suggestion=(
                        "GDAM covers the conterminous United States; check that "
                        "every tree of the inventory lies inside it."
                    ),
                ) from e
            if not _is_retryable_status(e.response):
                raise ProcessingError(
                    code="GDAM_REQUEST_FAILED",
                    message=f"GDAM prediction request failed: {e} {e.response.text}",
                    suggestion="Retry shortly; if it persists, the GDAM service may be down.",
                    retryable=True,
                ) from e
            last_exc = e
            retry_response = e.response
        except httpx.HTTPError as e:
            raise ProcessingError(
                code="GDAM_REQUEST_FAILED",
                message=f"GDAM prediction request failed: {e}",
                suggestion="Retry shortly; if it persists, the GDAM service may be down.",
                retryable=True,
            ) from e
        if attempt < config.GDAM_MAX_ATTEMPTS - 1:
            logger.warning(
                f"Transient GDAM error on attempt "
                f"{attempt + 1}/{config.GDAM_MAX_ATTEMPTS}, retrying: {last_exc}"
            )
            time.sleep(_retry_delay(attempt, retry_response))

    raise ProcessingError(
        code="GDAM_REQUEST_FAILED",
        message=(
            f"GDAM prediction request failed after {config.GDAM_MAX_ATTEMPTS} "
            f"attempts: {last_exc}"
        ),
        suggestion="Retry shortly; if it persists, the GDAM service may be down.",
        retryable=True,
    ) from last_exc


def _predict(payload: dict, expected_count: int) -> dict:
    """Predict one partition, retrying once if GDAM returns a partial result.

    GDAM returns one prediction per sent tree, 0-based and aligned to the sent
    batch by position. The validity check (returned count == expected count)
    guards against a silent partial result; a single retry absorbs a one-off
    hiccup before failing the inventory. An exact match (not ``>=``) is required
    so a degenerate over-long response can't slip through and misalign the
    position->index mapping in ``_process_partition``.
    """
    for _ in range(2):
        data = _post_batch(payload)
        returned_count = len(data.get("predictions", {}).get("index", []))
        if returned_count == expected_count:
            return data
    raise ProcessingError(
        code="PARTIAL_PREDICTION",
        message=(
            f"GDAM returned an incomplete prediction: expected {expected_count} "
            f"trees, got {returned_count}."
        ),
        suggestion="Retry the inventory; if it persists, contact the GDAM team.",
    )


def _process_partition(
    pdf: pd.DataFrame,
    source_crs_str: str,
    pacific_northwest: bool,
    columns,
    seed: int | str,
    overwrite: bool = False,
    crown_base_model: str = FIA_NATIONAL_LOGIT_2026,
    partition_info=None,
) -> pd.DataFrame:
    """Impute one dask partition: call GDAM and fill the selected morphology.

    Runs on a dask worker (one partition at a time), so the whole inventory is
    never held in memory. With ``overwrite`` the selected `columns` are dropped
    first, so GDAM never sees their old values and every row is filled. When
    GDAM fills a selected column, raises
    ``MISSING_REQUIRED_HEIGHT`` if any tree in the partition lacks a height and
    ``NON_POSITIVE_HEIGHT`` if any height is not above zero (GDAM requires a
    positive height). With the ``gdam`` ``crown_base_model`` GDAM also fills a
    selected ``crown_base_height`` and is sent the kept crown bases. With any
    other model the kept crown bases are not sent, and a selected
    ``crown_base_height`` is filled from that model on the filled columns; with
    no GDAM column selected no GDAM request is made, and a tree without a
    positive height gets no crown base. Always surfaces the selected `columns`
    so the partition's schema matches the declared ``meta``.

    Dask passes ``partition_info``; its partition number and ``seed`` seed the
    draws (``batch_seed``).

    GDAM returns predictions 0-based and aligned to the sent batch by position
    (it ignores the index it was sent). Those positions are mapped back onto
    this partition's original index before ``fill_missing`` so the join is by
    index — correct even when the partition's index isn't 0-based (every
    partition after the first) and even if GDAM returns rows in a different
    order than they were sent.
    """
    if overwrite:
        pdf = pdf.drop(columns=[c for c in columns if c in pdf.columns])
    gdam_crown_base = crown_base_model == GDAM_CROWN_BASE_MODEL
    gdam_columns = [
        c
        for c in columns
        if c in GDAM_COLUMNS or (gdam_crown_base and c == "crown_base_height")
    ]
    if len(pdf) == 0:
        # No trees to predict; still surface the selected columns (empty) so the
        # partition's schema matches `meta`.
        out = pdf.copy()
        for col in columns:
            if col not in out.columns:
                out[col] = pd.Series([], dtype=_IMPUTED_DTYPES[col], index=out.index)
    else:
        out = pdf
        if gdam_columns:
            out = _impute_gdam(
                pdf,
                source_crs_str,
                gdam_columns,
                seed,
                partition_info,
                send_crown_base=gdam_crown_base,
            )
        if "crown_base_height" in columns and not gdam_crown_base:
            out = fill_crown_base_height(out, pacific_northwest, crown_base_model)
    if "crown_base_height" in columns:
        out["crown_base_height"] = out["crown_base_height"].astype("float64")
    return out


def _impute_gdam(
    pdf: pd.DataFrame,
    source_crs_str: str,
    columns,
    seed: int | str,
    partition_info,
    send_crown_base: bool = False,
) -> pd.DataFrame:
    """Check heights, call GDAM for one non-empty partition and fill `columns`.

    ``send_crown_base`` sends the partition's crown bases to GDAM as UNCRCD.
    """
    null_height = int(pdf["height"].isna().sum())
    if null_height:
        raise ProcessingError(
            code="MISSING_REQUIRED_HEIGHT",
            message=(
                f"{null_height} tree(s) have no height; GDAM requires a height for "
                f"every tree."
            ),
            suggestion="Remove or fix rows with a missing height before running GDAM.",
        )
    non_positive = int((pdf["height"] <= 0).sum())
    if non_positive:
        raise ProcessingError(
            code="NON_POSITIVE_HEIGHT",
            message=(
                f"{non_positive} tree(s) have a height of zero or less; GDAM requires "
                f"a positive height for every tree."
            ),
            suggestion="Remove or fix rows with a zero height before running GDAM.",
        )

    partition_seed = batch_seed(seed, partition_info["number"])
    inputs = pdf
    if not send_crown_base:
        inputs = pdf.drop(columns=["crown_base_height"], errors="ignore")
    payload = build_batch_payload(inputs, source_crs_str, partition_seed)
    data = _predict(payload, len(pdf))
    predicted = parse_gdam_response(data)
    positions = predicted.index.to_numpy()
    predicted["crown_base_height"] = uncompacted_crown_base_height(
        pdf["height"].to_numpy(dtype=float)[positions],
        predicted["uncompacted_crown_ratio"],
    )
    predicted.index = pdf.index[positions]
    return fill_missing(pdf, predicted, columns)


def _result_meta(ddf, columns, overwrite: bool = False) -> pd.DataFrame:
    """Empty DataFrame describing _process_partition's output schema for dask.

    Source columns (less the selected ones with ``overwrite``), plus the
    selected imputed columns appended wherever the source lacks them, in
    ``IMPUTED_COLUMNS`` order — matching ``_process_partition``. A selected
    ``crown_base_height`` is always float64.
    """
    meta = ddf._meta.copy()
    if overwrite:
        meta = meta.drop(columns=[c for c in columns if c in meta.columns])
    for col in columns:
        if col not in meta.columns:
            meta[col] = pd.Series([], dtype=_IMPUTED_DTYPES[col])
    if "crown_base_height" in columns:
        meta["crown_base_height"] = meta["crown_base_height"].astype("float64")
    return meta


def check_required_columns(ddf) -> None:
    """Raise ``MISSING_REQUIRED_COLUMNS`` unless ``ddf`` has x, y and height."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in ddf.columns]
    if missing_cols:
        raise ProcessingError(
            code="MISSING_REQUIRED_COLUMNS",
            message=f"Source inventory is missing required column(s): {missing_cols}.",
            suggestion="GDAM needs x, y, and height columns on the source inventory.",
        )


def map_gdam(
    ddf,
    domain_gdf,
    columns,
    inventory_id: str,
    *,
    seed: int | str,
    overwrite: bool = False,
    crown_base_model: str = FIA_NATIONAL_LOGIT_2026,
):
    """Lazily impute ``columns`` of a tree inventory via GDAM.

    Repartitions ``ddf`` so each partition is ~``GDAM_BATCH_SIZE`` trees and
    maps every partition through ``_process_partition`` (convert -> predict ->
    fill-missing). ``columns`` must be in ``IMPUTED_COLUMNS`` order. Nothing
    runs until the result is computed, and each GDAM request covers one
    partition, seeded from ``seed`` (``batch_seed``).
    """
    # Size partitions to the GDAM batch target. Row counts come from the parquet
    # footer (cheap) — not by loading the data.
    total = int(len(ddf))
    batch_size = config.GDAM_BATCH_SIZE
    npartitions = max(1, (total + batch_size - 1) // batch_size)
    ddf = ddf.repartition(npartitions=npartitions)

    logger.info(
        f"Imputing {columns} (overwrite={overwrite}, crown base model "
        f"{crown_base_model}) for {total} trees in {npartitions} batch(es) with "
        f"{GDAM_MODEL['name']}/{GDAM_MODEL['version']}, seed {seed}",
        extra={"inventory_id": inventory_id},
    )
    # Pass the CRS as a string so the pyproj transformer is rebuilt inside each
    # partition (pickle-safe — see standgen reprojection convention).
    return ddf.map_partitions(
        _process_partition,
        str(domain_gdf.crs),
        in_pacific_northwest(domain_gdf),
        columns,
        seed,
        overwrite,
        crown_base_model,
        meta=_result_meta(ddf, columns, overwrite),
    )


def handle_gdam(inventory: dict, source: dict, domain_gdf, progress) -> dict:
    """Fill a tree inventory's missing morphology via GDAM.

    Loads the source inventory parquet lazily and maps it through GDAM in
    ~``GDAM_BATCH_SIZE``-tree partitions (``map_gdam``), filling a selected
    crown base height from GDAM or from the crown base height model. The lazy
    graph executes once, at ``save_parquet_with_summary`` — so the whole
    inventory is never held in memory and each GDAM request covers one
    partition.

    Dict with 'georeference', 'columns' with per-column summary statistics,
    'forestry_metrics' with stand-level forestry scalars or None, and
    'source_extra' with the GDAM model (``gdam_model``), None when GDAM was not
    called.
    """
    inventory_id = inventory["id"]
    source_id = source["source_tree_inventory_id"]

    progress("Loading source inventory...", 10)
    try:
        ddf = load_inventory_parquet(source_id)
    except FileNotFoundError as e:
        raise ProcessingError(
            code="SOURCE_INVENTORY_NOT_FOUND",
            message=f"Source tree inventory '{source_id}' has no data.",
            suggestion="Ensure the source inventory completed before running GDAM.",
        ) from e

    check_required_columns(ddf)

    # Which morphology columns to impute (default: all). Normalize to canonical
    # order so the partition output and `meta` agree on column ordering.
    requested = source.get("impute_columns") or list(IMPUTED_COLUMNS)
    impute_columns = [c for c in IMPUTED_COLUMNS if c in requested]
    overwrite = bool(source.get("overwrite", False))
    crown_base_model = (source.get("crown_base_height_model") or {}).get(
        "name", FIA_NATIONAL_LOGIT_2026
    )
    # Older inventories have no seed; their id keeps reruns reproducible.
    seed = source.get("seed")
    if seed is None:
        seed = inventory_id

    # An overwritten input is re-imputed, so imputed columns count as available.
    # GDAM's crown base needs no inputs.
    if (
        "crown_base_height" in impute_columns
        and crown_base_model != GDAM_CROWN_BASE_MODEL
    ):
        missing_inputs = [
            c
            for c in CROWN_BASE_INPUTS
            if c not in ddf.columns and c not in impute_columns
        ]
        if missing_inputs:
            raise ProcessingError(
                code="MISSING_CROWN_BASE_INPUTS",
                message=(
                    f"Crown base height needs column(s) {missing_inputs}, which the "
                    f"source inventory lacks and are not imputed."
                ),
                suggestion="Also impute the missing column(s).",
            )

    gdam_called = any(
        c in GDAM_COLUMNS
        or (c == "crown_base_height" and crown_base_model == GDAM_CROWN_BASE_MODEL)
        for c in impute_columns
    )
    gdam_model = (
        {"name": GDAM_MODEL["name"], "version": GDAM_MODEL["version"]}
        if gdam_called
        else None
    )

    progress("Imputing missing morphology via GDAM...", 40)
    result_ddf = map_gdam(
        ddf,
        domain_gdf,
        impute_columns,
        inventory_id,
        seed=seed,
        overwrite=overwrite,
        crown_base_model=crown_base_model,
    )

    # save_parquet triggers the single execution of the lazy graph above (this is
    # where the GDAM calls actually run).
    progress("Writing inventory...", 90)
    _, stats, forestry_metrics = save_parquet_with_summary(
        inventory_id, result_ddf, inventory["columns"], inventory["type"], domain_gdf
    )

    georeference = {
        "crs": str(domain_gdf.crs),
        "bounds": [float(b) for b in domain_gdf.total_bounds],
    }
    progress("Complete", 100)
    return {
        "georeference": georeference,
        "columns": [
            {**col, "summary": stats.get(col["key"])} for col in inventory["columns"]
        ],
        "forestry_metrics": forestry_metrics,
        "source_extra": {"gdam_model": gdam_model},
    }
