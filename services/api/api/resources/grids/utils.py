"""
api/v2/resources/grids/utils.py

Shared validation and computation utilities for grid endpoints.
"""

import asyncio
from collections.abc import Sequence
from math import ceil, hypot, isclose

from fastapi import HTTPException, status
from pydantic import BaseModel

from api.db.documents import firestore_client, get_document_async
from api.quota import OutsideSource, raise_source_unavailable
from api.resources.exports.schema import GridExportFormat
from api.resources.features.schema import FeatureType
from api.resources.grids.alignment import (
    GridAlignmentGridTarget,
    GridAlignmentSpecification,
    GridLatticeGridTarget,
    GridLatticeSpecification,
)
from api.resources.grids.modification_models import (
    GridFeatureSpatialCondition,
    GridModification,
)
from api.resources.grids.providers.landfire import (
    LANDFIRE_DISTURBANCE_FDIST_VERSION,
    LANDFIRE_DISTURBANCE_LDIST_VERSION,
    LANDFIRE_DISTURBANCE_RELEASES,
    DisturbancePlan,
    DisturbanceRequest,
    FeatureDisturbancePlan,
    FeatureDisturbanceRequest,
    GridDisturbancePlan,
    GridDisturbanceRequest,
    LandfireDisturbancePlan,
    LandfireDisturbanceRequest,
)
from api.resources.grids.schema import BandType, GridDataChunkMetadata
from api.resources.input_requirements import requirements_for
from api.resources.modifications import stringify_modification_coordinates
from lib.band_quantities import band_quantity
from lib.config import FEATURES_COLLECTION, GRIDS_COLLECTION
from lib.crs import crs_equal
from lib.domain_utils import parse_domain_gdf
from lib.fuel_models import UnknownFuelModelError, resolve_fuel_model_value
from lib.landfire.lfps import (
    CoverageStatus,
    LandfireRelease,
    LfpsUnavailableError,
    covers_annual,
    covers_seasonal,
    list_releases,
    resolve_lf_product,
)
from lib.naip_chm import naip_chm_coverage

LFPS_CREATE_UNAVAILABLE = (
    "The LANDFIRE Product Service did not respond, so the grid was not "
    "created. Try again shortly."
)
LFPS_COVERAGE_UNAVAILABLE = (
    "The LANDFIRE Product Service did not respond, so LANDFIRE coverage could "
    "not be checked. Try again shortly."
)


def dump_modifications_for_firestore(
    modifications: list[GridModification],
) -> list[dict]:
    """Serialize request modifications to Firestore-ready dicts.

    Inline-geometry spatial conditions carry nested coordinate arrays, which
    Firestore cannot store, so their coordinates are JSON-encoded on the way
    out (see ``stringify_modification_coordinates``). Mirrors the domains
    pattern; the read-back validator on ``Grid`` decodes them again.
    """
    return stringify_modification_coordinates([m.model_dump() for m in modifications])


def validate_lfps_coverage(
    product: str,
    version: str,
    domain: dict,
    season: str | None = None,
) -> None:
    """Check on-demand LFPS coverage for a domain before creating a grid.

    Reprojects the domain to EPSG:5070 (the CRS `covers_annual`'s and
    `covers_seasonal`'s boundary data is loaded in) and checks whether LFPS
    actually serves `product`/`version` (Seasonal Fuels, when `season` is
    given; otherwise the annual/on-demand product) there. `PARTIAL`
    coverage is allowed through same as `FULL` -- the uncovered portion
    just comes back as nodata, same as any other out-of-coverage cell.

    A multi-layer product like "canopy" is checked against its first layer
    (chm) only assuming the layers share coverage.

    This is a plain sync function -- `covers_annual`/`covers_seasonal`
    make a real HTTP call to LFPS, so async callers should wrap it with
    `asyncio.to_thread(...)` rather than awaiting it directly.

    Raises:
        HTTPException(422): LFPS doesn't serve this product/version (and
            season, if given) at all (`NO_SUCH_PRODUCT`), or doesn't cover
            the domain at all (`NONE`).
        HTTPException(503): LFPS did not respond (`SOURCE_UNAVAILABLE`).
    """
    geometry = parse_domain_gdf(domain).to_crs(epsg=5070).geometry.union_all()
    try:
        if season is None:
            coverage = covers_annual(product, version, geometry)
        else:
            coverage = covers_seasonal(product, version, season, geometry)
    except LfpsUnavailableError as e:
        raise_source_unavailable(OutsideSource.lfps, LFPS_CREATE_UNAVAILABLE, e)

    if coverage in (CoverageStatus.NONE, CoverageStatus.NO_SUCH_PRODUCT):
        if season is None:
            season_clause = ""
            info = "see https://landfire.gov/data for the data delivery schedule"
        else:
            season_clause = f" season {season!r}"
            info = "see https://landfire.gov/fuel/seasonal_fuels for availability"

        if coverage is CoverageStatus.NO_SUCH_PRODUCT:
            reason = "it isn't currently published by LANDFIRE Product Service"
        else:
            reason = "LANDFIRE Product Service doesn't currently cover this domain's location"

        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Can't fetch {product!r} version {version!r}{season_clause}: {reason}; {info}.",
        )


def resolve_lfps_season_year(product: str, version: str, season: str) -> int | None:
    """The year a Seasonal Fuels release represents, read off the LFPS catalog.

    This is a plain sync function -- it can make a real HTTP call to LFPS.

    Raises:
        HTTPException(503): LFPS did not respond (`SOURCE_UNAVAILABLE`).
    """
    try:
        matched = resolve_lf_product(product, version, season)
    except LfpsUnavailableError as e:
        raise_source_unavailable(OutsideSource.lfps, LFPS_CREATE_UNAVAILABLE, e)
    return matched.season_year if matched else None


def list_landfire_releases(
    product: str, domain: dict, seasons: Sequence[str] = ()
) -> list[LandfireRelease]:
    """Every release of `product` the API serves, with its coverage of `domain`.

    This is a plain sync function -- `list_releases` makes a real HTTP call
    to LFPS, so async callers should wrap it with `asyncio.to_thread(...)`.

    Raises:
        HTTPException(503): LFPS did not respond (`SOURCE_UNAVAILABLE`).
    """
    geometry = parse_domain_gdf(domain).to_crs(epsg=5070).geometry.union_all()
    try:
        return list_releases(product, geometry, seasons)
    except LfpsUnavailableError as e:
        raise_source_unavailable(OutsideSource.lfps, LFPS_COVERAGE_UNAVAILABLE, e)


def validate_naip_chm_year_coverage(year: int, domain: dict) -> None:
    """Reject a NAIP CHM year that covers none of the domain.

    `partial` coverage is allowed through, same as LFPS -- the uncovered
    portion comes back as nodata. A year missing from the index reports
    `none` coverage, so it is rejected the same way.

    This is a plain sync function -- it reads the NAIP-CHM index from GCS, so
    async callers should wrap it with `asyncio.to_thread(...)`.

    Raises:
        HTTPException(422): The year covers none of the domain.
    """
    gdf = parse_domain_gdf(domain)
    coverage = naip_chm_coverage(gdf.geometry.union_all(), gdf.crs)
    if any(y.year == year and y.coverage != "none" for y in coverage.years):
        return

    covering = [str(y.year) for y in coverage.years if y.coverage != "none"]
    if covering:
        available = f"years that cover it: {', '.join(covering)}"
    else:
        available = "no NAIP year covers it"
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=(
            f"NAIP CHM year {year} doesn't cover this domain ({available}); "
            f"see GET /domains/{domain['id']}/grids/canopy/naip/coverage."
        ),
    )


async def resolve_disturbance_plan(
    product: str,
    version: str,
    domain: dict,
    disturbance: DisturbanceRequest | None,
    owner_id: str,
) -> DisturbancePlan | None:
    """Resolve a disturbance request into the plan stored on the grid.

    Raises:
        HTTPException(422): The grid or feature can't be used, or `version`
            or the domain doesn't fit the disturbance source.
        HTTPException(503): LFPS did not respond (`SOURCE_UNAVAILABLE`).
    """
    if isinstance(disturbance, LandfireDisturbanceRequest):
        return await _resolve_landfire_disturbance(product, version, domain)
    if isinstance(disturbance, GridDisturbanceRequest):
        return await _resolve_grid_disturbance(
            product, version, domain, disturbance, owner_id
        )
    if isinstance(disturbance, FeatureDisturbanceRequest):
        return await _resolve_feature_disturbance(
            product, version, domain, disturbance, owner_id
        )
    return None


async def _resolve_landfire_disturbance(
    product: str, version: str, domain: dict, hint: str = ""
) -> LandfireDisturbancePlan:
    """Resolve LANDFIRE's own disturbance into a plan.

    `hint` is added to the end of the error when it can't be applied.
    """
    await asyncio.to_thread(
        _check_landfire_restrictions, product, version, domain, hint
    )
    return LandfireDisturbancePlan(
        ldist_version=LANDFIRE_DISTURBANCE_LDIST_VERSION,
        fdist_version=LANDFIRE_DISTURBANCE_FDIST_VERSION,
    )


async def _resolve_grid_disturbance(
    product: str,
    version: str,
    domain: dict,
    disturbance: GridDisturbanceRequest,
    owner_id: str,
) -> GridDisturbancePlan:
    """Resolve a user's LDist or FDist grid into a plan.

    An LDist band is always combined with LANDFIRE's FDist, so LANDFIRE's
    restrictions apply. An FDist band can be applied alone.
    """
    grid = await _get_disturbance_input(
        GRIDS_COLLECTION, "grid", disturbance.grid_id, owner_id, domain["id"]
    )
    validate_grid_input(disturbance, "grid_id", grid)
    validate_grid_has_band(grid, disturbance.grid_id, disturbance.band)

    quantity = band_quantity(disturbance.band)
    if quantity == "annual_disturbance":
        if not disturbance.include_landfire:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "`include_landfire` can't be false for an "
                    "'annual_disturbance' band: LANDFIRE's FDist is needed to "
                    "age last year's disturbances by a year."
                ),
            )
        _check_ldist_version(disturbance, grid)
        own_codes_hint = ""
    elif quantity == "fdist":
        if disturbance.ldist_version is not None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "`ldist_version` only applies to an 'annual_disturbance' band."
                ),
            )
        own_codes_hint = (
            " To apply only your own codes, set `include_landfire` to false."
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Disturbance band {disturbance.band!r} must be an "
                f"'annual_disturbance' or 'fdist' band."
            ),
        )

    plan = {**disturbance.model_dump(), "checksum": grid.get("checksum")}
    if disturbance.include_landfire:
        landfire = await _resolve_landfire_disturbance(
            product, version, domain, own_codes_hint
        )
        plan |= landfire.model_dump(exclude={"source"})
    else:
        _check_own_disturbance_version(product, version)
    return GridDisturbancePlan(**plan)


async def _resolve_feature_disturbance(
    product: str,
    version: str,
    domain: dict,
    disturbance: FeatureDisturbanceRequest,
    owner_id: str,
) -> FeatureDisturbancePlan:
    """Resolve a user's disturbance polygons into a plan.

    The version decides whether LANDFIRE's disturbance is applied beneath
    them: always on the baseline, where polygons alone would leave LANDFIRE's
    older disturbances un-aged; never on the newest release, which already
    includes it.
    """
    feature = await _get_disturbance_input(
        FEATURES_COLLECTION, "feature", disturbance.feature_id, owner_id, domain["id"]
    )
    if feature.get("type") != FeatureType.disturbance:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Feature {disturbance.feature_id} is a {feature.get('type')!r} "
                f"feature; `feature_id` must name a 'disturbance' feature."
            ),
        )

    _check_own_disturbance_version(product, version)
    include_landfire = (
        str(version) == LANDFIRE_DISTURBANCE_RELEASES[product]["baseline"]
    )
    plan = {**disturbance.model_dump(), "include_landfire": include_landfire}
    if include_landfire:
        landfire = await _resolve_landfire_disturbance(
            product,
            version,
            domain,
            " Your disturbance polygons are applied on top of it.",
        )
        plan |= landfire.model_dump(exclude={"source"})
    return FeatureDisturbancePlan(**plan)


async def _get_disturbance_input(
    collection: str, kind: str, document_id: str, owner_id: str, domain_id: str
) -> dict:
    """The caller's completed grid or feature.

    Raises:
        HTTPException(422): It is missing, owned by another user, in another
            domain, or not completed. The id is a value in the request body,
            so a bad one is a validation error, not a 404 (per #279).
    """
    try:
        _, snapshot = await get_document_async(
            collection,
            document_id,
            owner_id=owner_id,
            domain_id=domain_id,
            document_status="completed",
        )
    except HTTPException as e:
        if e.status_code != status.HTTP_404_NOT_FOUND:
            raise
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Disturbance {kind} {document_id!r} doesn't exist in this domain.",
        ) from e
    return snapshot.to_dict()


def _check_ldist_version(disturbance: GridDisturbanceRequest, grid: dict) -> None:
    """Check the LDist release the codes of a user's LDist band come from.

    The request states it, or the grid's own source does when LANDFIRE's LDist
    is where the grid came from.

    Raises:
        HTTPException(422): Neither states it, they disagree, or it isn't the
            release LANDFIRE's FDist is paired with.
    """
    source = grid.get("source") or {}
    from_landfire = (
        source.get("name") == "landfire"
        and source.get("product") == "annual_disturbance"
    )
    recorded = source.get("version") if from_landfire else None
    version = disturbance.ldist_version or recorded

    if version is None:
        detail = (
            f"Grid {disturbance.grid_id} doesn't record which LANDFIRE LDist "
            f"release its codes come from; set `ldist_version`."
        )
    elif recorded is not None and version != recorded:
        detail = (
            f"`ldist_version` is {version!r}, but grid {disturbance.grid_id} "
            f"comes from LDist {recorded!r}."
        )
    elif version != LANDFIRE_DISTURBANCE_LDIST_VERSION:
        detail = (
            f"The codes must come from LDist "
            f"{LANDFIRE_DISTURBANCE_LDIST_VERSION!r}, not {version!r}."
        )
    else:
        return
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=detail
    )


def _check_own_disturbance_version(product: str, version: str) -> None:
    """Reject a version a user's own disturbance can't be applied to.

    Raises:
        HTTPException(422): `version` is neither the baseline nor the newest
            release of `product`.
    """
    releases = LANDFIRE_DISTURBANCE_RELEASES[product]
    baseline, newest = releases["baseline"], releases["newest"]
    if str(version) not in (baseline, newest):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Your own disturbance can be applied to {product!r} version "
                f"{baseline!r} or {newest!r}, not {str(version)!r}."
            ),
        )


def _check_landfire_restrictions(
    product: str, version: str, domain: dict, hint: str = ""
) -> None:
    """Reject a request that LANDFIRE's disturbance can't be applied to.

    Disturbance adjustment only applies to a domain LANDFIRE's newest
    release doesn't fully cover yet, starting from `product`'s baseline
    version. `hint` is added to the end of the error message.

    This is a plain sync function -- `covers_annual` makes a real HTTP call
    to LFPS, so async callers should wrap it with `asyncio.to_thread(...)`.

    Raises:
        HTTPException(422): `version` isn't the baseline for `product`, or
            the newest release already fully covers the domain.
        HTTPException(503): LFPS did not respond (`SOURCE_UNAVAILABLE`).
    """
    version = str(version)
    releases = LANDFIRE_DISTURBANCE_RELEASES[product]
    baseline, newest = releases["baseline"], releases["newest"]

    if version != baseline:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Disturbance adjustment for {product!r} starts from version "
                f"{baseline!r}, not {version!r}; omit `version` or set it to "
                f"{baseline!r}.{hint}"
            ),
        )

    geometry = parse_domain_gdf(domain).to_crs(epsg=5070).geometry.union_all()
    try:
        coverage = covers_annual(product, newest, geometry)
    except LfpsUnavailableError as e:
        raise_source_unavailable(OutsideSource.lfps, LFPS_CREATE_UNAVAILABLE, e)
    if coverage is CoverageStatus.FULL:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Disturbance adjustment isn't needed: {product!r} version "
                f"{newest!r} already fully covers this domain; create the grid "
                f"with that version instead.{hint}"
            ),
        )


def resolve_modification_fuel_model_labels(
    modifications: list[GridModification],
    band_types: dict[str, str],
) -> None:
    """Resolve FBFM40 string labels (e.g. ``"GR1"``) to integer codes in place.

    Categorical grid bands store integer Scott-Burgan codes, so condition and
    action values that target a categorical band are normalized to codes at the
    write boundary; the processing services stay integer-only. Numeric values
    pass through unchanged. A string value that targets a *continuous* band is
    rejected with a clear error rather than being mis-resolved as a fuel-model
    label, mirroring the compose endpoint's band-type-aware validation.

    Args:
        modifications: Modifications whose values are normalized in place.
        band_types: Map of band key -> band ``type`` ("categorical" /
            "continuous") for the grid these modifications apply to.

    Raises:
        HTTPException(422): If a string value targets a continuous band, or is
            not a recognized FBFM40 label on a categorical band.
    """
    for modification in modifications:
        for condition in modification.conditions:
            # Spatial conditions carry a `source`, not a `band`/`value`.
            band = getattr(condition, "band", None)
            if band is None or getattr(condition, "value", None) is None:
                continue
            condition.value = _resolve_fuel_model_band_value(
                band, condition.value, band_types
            )
        for action in modification.actions:
            action.value = _resolve_fuel_model_band_value(
                action.band, action.value, band_types
            )


def _resolve_fuel_model_band_value(band_key: str, value, band_types: dict[str, str]):
    """Resolve FBFM40 labels on a categorical band; reject strings elsewhere.

    Numeric values (and lists of them) pass through unchanged regardless of
    band type.
    """
    if band_types.get(band_key) == BandType.categorical.value:
        try:
            return resolve_fuel_model_value(value)
        except UnknownFuelModelError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            )
    items = value if isinstance(value, list) else [value]
    if any(isinstance(item, str) for item in items):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Modification on band {band_key!r} has a string value, but "
                "fuel-model labels are only accepted on categorical fbfm bands; "
                "continuous bands require numeric values."
            ),
        )
    return value


def incomplete_inventory_columns(
    inventory_data: dict, required: set[str], nullable: set[str] = frozenset()
) -> set[str]:
    """Required columns the inventory lacks, or whose summary reports nulls.

    `nullable` columns only need to be listed.
    """
    columns = {}
    for c in inventory_data.get("columns", []):
        if isinstance(c, dict):
            columns[c["key"]] = c.get("summary") or {}
        else:
            columns[c] = {}
    return {
        key
        for key in required
        if key not in columns
        or (key not in nullable and (columns[key].get("null_count") or 0) > 0)
    }


def validate_grid_has_band(
    grid_data: dict, grid_id: str, required: str | list[str]
) -> None:
    """Validate that a grid has one or more required bands.

    Args:
        grid_data: Grid document data from Firestore.
        grid_id: Grid ID (for error messages).
        required: A band key or list of band keys that must be present.

    Raises:
        HTTPException(422): If any required band is missing.
    """
    band_keys = {b["key"] for b in grid_data.get("bands", [])}
    if isinstance(required, str):
        required = [required]
    missing = [k for k in required if k not in band_keys]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Source grid {grid_id} is missing required bands: {missing}. "
                f"Available bands: {sorted(band_keys)}"
            ),
        )


def validate_band_unit(
    grid_data: dict, grid_id: str, band_key: str, expected_unit: str
) -> None:
    """Validate that a band on a grid has the expected unit.

    Assumes the band already exists on the grid; callers should run
    `validate_grid_has_band` first.

    Args:
        grid_data: Grid document data from Firestore.
        grid_id: Grid ID (for error messages).
        band_key: The band key to check.
        expected_unit: The unit string the band must carry (e.g. 'kg/m**3').

    Raises:
        HTTPException(422): If the band's unit does not match.
    """
    band = next(b for b in grid_data["bands"] if b["key"] == band_key)
    actual = band.get("unit")
    if actual != expected_unit:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Grid {grid_id} band {band_key!r} has unit {actual!r}, "
                f"expected {expected_unit!r}."
            ),
        )


def validate_grid_dimensionality(grid_data: dict, grid_id: str, expected: int) -> None:
    """Validate that a grid is 2D or 3D as expected.

    Dimensionality is read from the grid's georeference shape: 2 for (h, w),
    3 for (z, h, w).

    Args:
        grid_data: Grid document data from Firestore.
        grid_id: Grid ID (for error messages).
        expected: 2 or 3.

    Raises:
        HTTPException(422): If the grid has no georeference or the wrong rank.
    """
    if expected not in {2, 3}:
        raise ValueError("expected must be 2 or 3")
    georeference = grid_data.get("georeference")
    if not georeference:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Grid {grid_id} has no georeference. The grid must be fully "
                f"processed before it can be used as an input."
            ),
        )
    rank = len(georeference.get("shape", []))
    if rank != expected:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(f"Grid {grid_id} is {rank}D, expected {expected}D for this role."),
        )


def validate_grid_input(body: BaseModel, field: str, grid_data: dict) -> None:
    """Check an input grid against the request's requirements for ``field``.

    Raises:
        HTTPException(422): If the grid comes from the wrong source, has the
            wrong rank, or lacks a required band.
    """
    grid_id = getattr(body, field)
    source = (grid_data.get("source") or {}).get("name")
    for req in requirements_for(body, field):
        if "source" in req and source != req["source"]:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"`{field}` must name a {req['source']!r} grid; grid {grid_id} "
                    f"comes from {source!r}."
                ),
            )
        if "dims" in req:
            validate_grid_dimensionality(grid_data, grid_id, req["dims"])
        if "bands" in req:
            validate_grid_has_band(grid_data, grid_id, req["bands"])


def validate_band_of(body: BaseModel, field: str, grid_data: dict) -> None:
    """Check that band ``field`` is on its grid and has the required quantity.

    Raises:
        HTTPException(422): If the band is missing or holds another quantity.
    """
    (req,) = requirements_for(body, field)
    band_key = getattr(body, field)
    grid_id = getattr(body, req["of"])
    validate_grid_has_band(grid_data, grid_id, band_key)
    if band_quantity(band_key) != req["quantity"]:
        matching = [
            b["key"]
            for b in grid_data.get("bands", [])
            if band_quantity(b["key"]) == req["quantity"]
        ]
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"`{field}` must name a {req['quantity']!r} band; {band_key!r} "
                f"is not. {req['quantity']!r} bands on grid {grid_id}: {matching}."
            ),
        )


def validate_grids_share_horizontal_lattice(
    reference_grid: dict,
    candidate_grid: dict,
) -> None:
    """Validate that two grids have the same horizontal raster lattice.

    A 3D reference and 2D candidate may differ along z; their CRS, trailing
    ``(y, x)`` shape, and six affine-transform coefficients must match. Derived
    operations rely on this invariant so processing services can address both
    inputs with the same pixel indices without resampling.

    Raises:
        HTTPException(422): If either grid lacks a georeference or their
            horizontal lattices differ.
    """
    reference_grid_id = reference_grid["id"]
    candidate_grid_id = candidate_grid["id"]
    validate_grid_has_georeference(reference_grid, reference_grid_id)
    validate_grid_has_georeference(candidate_grid, candidate_grid_id)

    reference = reference_grid["georeference"]
    candidate = candidate_grid["georeference"]
    remediation = (
        f"Resample grid {candidate_grid_id} with alignment.target='grid' and "
        f"alignment.grid_id='{reference_grid_id}' before using these grids together."
    )

    if not crs_equal(reference.get("crs"), candidate.get("crs")):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Grid {candidate_grid_id} does not share grid "
                f"{reference_grid_id}'s horizontal CRS. {remediation}"
            ),
        )

    reference_shape = tuple(reference.get("shape", ())[-2:])
    candidate_shape = tuple(candidate.get("shape", ())[-2:])
    if reference_shape != candidate_shape:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Grid {candidate_grid_id} has horizontal shape "
                f"{candidate_shape}, but grid {reference_grid_id} has "
                f"{reference_shape}. {remediation}"
            ),
        )

    reference_transform = tuple(reference.get("transform", ()))
    candidate_transform = tuple(candidate.get("transform", ()))
    if (
        len(reference_transform) != 6
        or len(candidate_transform) != 6
        or any(
            not isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
            for a, b in zip(reference_transform, candidate_transform, strict=True)
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Grid {candidate_grid_id} does not share grid "
                f"{reference_grid_id}'s horizontal transform. {remediation}"
            ),
        )


# Export formats that cannot represent a volumetric (3D) voxel grid.
_2D_ONLY_EXPORT_FORMATS = {GridExportFormat.geotiff}


def validate_format_supports_grid(
    grid_data: dict, grid_id: str, format: GridExportFormat
) -> None:
    """Reject export formats that can't represent the grid's dimensionality.

    GeoTIFF is a 2D raster format and cannot encode a 3D voxel grid (z, y, x).
    Catch this at request time as a 422 rather than letting the export job fail
    asynchronously in the exporter.

    Args:
        grid_data: Grid document data from Firestore.
        grid_id: Grid ID (for error messages).
        format: Requested export format.

    Raises:
        HTTPException(422): If `format` is 2D-only and the grid is 3D.
    """
    if format not in _2D_ONLY_EXPORT_FORMATS:
        return
    shape = (grid_data.get("georeference") or {}).get("shape", [])
    if len(shape) == 3:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"The {format.value} format does not support 3D grids. "
                f"Use `netcdf` or `zarr` for 3D fuel grids."
            ),
        )


async def validate_target_grid_alignment(
    alignment: GridAlignmentSpecification | GridLatticeSpecification,
    owner_id: str,
    domain_id: str,
    domain_crs: str | None = None,
) -> None:
    """When ``alignment.target == "grid"``, verify the named target grid
    exists, is owned by ``owner_id``, lives in ``domain_id``, is completed,
    and has a georeference. No-op for other alignment targets. When
    ``domain_crs`` is given, the target grid must also be in that CRS.

    Owner and domain mismatches return 404 (not 403) to avoid leaking
    document existence. Status mismatches return 422.

    Raises:
        HTTPException(404): Target grid missing, owned by another user, or
            in another domain.
        HTTPException(422): Target grid is not completed, has no
            georeference, or is not in ``domain_crs``.
    """
    if not isinstance(alignment, GridAlignmentGridTarget | GridLatticeGridTarget):
        return
    _, snapshot = await get_document_async(
        GRIDS_COLLECTION,
        alignment.grid_id,
        owner_id=owner_id,
        domain_id=domain_id,
        document_status="completed",
    )
    grid = snapshot.to_dict()
    validate_grid_has_georeference(grid, alignment.grid_id)
    grid_crs = grid["georeference"].get("crs")
    if domain_crs is not None and not crs_equal(grid_crs, domain_crs):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"The alignment target grid {alignment.grid_id} is in "
                f"{grid_crs}, but this domain's point clouds are stored in "
                f"{domain_crs}. Align to a grid in this domain's CRS, or use "
                f"alignment.target 'domain'."
            ),
        )


async def validate_feature_modifications(
    modifications: list[GridModification],
    owner_id: str,
    domain_id: str,
) -> None:
    """Verify every ``GridFeatureSpatialCondition.feature_id`` references a
    Feature that is owned by ``owner_id``, lives in ``domain_id``, and is in
    ``completed`` status.

    Looks up all distinct feature_ids in a single Firestore ``get_all`` call.

    Raises:
        HTTPException(422): If any referenced feature is missing, owned by
            another user, in another domain, or not in ``completed`` status.
            All four cases use 422 (per #279) — feature_id is a value the
            client supplied in the request body, so a bad reference is a
            validation error on the modification, not a path-level 404.
    """
    feature_ids: list[str] = []
    seen: set[str] = set()
    for modification in modifications:
        for condition in modification.conditions:
            if isinstance(condition, GridFeatureSpatialCondition):
                if condition.feature_id not in seen:
                    seen.add(condition.feature_id)
                    feature_ids.append(condition.feature_id)

    if not feature_ids:
        return

    refs = [
        firestore_client.collection(FEATURES_COLLECTION).document(fid)
        for fid in feature_ids
    ]
    snapshots = {snap.id: snap async for snap in firestore_client.get_all(refs)}

    for fid in feature_ids:
        snap = snapshots.get(fid)
        if snap is None or not snap.exists:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Modification references feature_id {fid!r}, which does "
                    f"not exist in this domain."
                ),
            )
        data = snap.to_dict() or {}
        if data.get("owner_id") != owner_id or data.get("domain_id") != domain_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Modification references feature_id {fid!r}, which does "
                    f"not exist in this domain."
                ),
            )
        feature_status = data.get("status")
        if feature_status != "completed":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"Modification references feature_id {fid!r} whose status "
                    f"is {feature_status!r}, expected 'completed'. Wait for "
                    f"the feature to finish before referencing it."
                ),
            )


def validate_grid_has_georeference(grid_data: dict, grid_id: str) -> None:
    """Validate that a grid has a georeference.

    Args:
        grid_data: Grid document data from Firestore.
        grid_id: Grid ID (for error messages).

    Raises:
        HTTPException(422): If the grid has no georeference.
    """
    if not grid_data.get("georeference"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Source grid {grid_id} has no georeference. "
                f"The grid must be fully processed before it can be resampled."
            ),
        )


def validate_grid_resolution(grid_data: dict, grid_id: str, max_cell_size: float):
    """Reject a grid whose cells are coarser than ``max_cell_size`` metres."""
    transform = (grid_data.get("georeference") or {}).get("transform")
    if not transform:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Grid {grid_id} has no georeference.",
        )
    a, b, _, d, e, _ = transform[:6]
    cell_size = max(hypot(a, d), hypot(b, e))
    # Tolerate float noise in stored transforms (e.g. 0.5999999999998499).
    if cell_size > max_cell_size + 1e-6:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Grid {grid_id} has {cell_size:g} m cells. Crown segmentation "
                f"needs cells of {max_cell_size:g} m or finer."
            ),
        )


def compute_chunk_metadata(
    georeference: dict,
    chunk_shape: list[int] | tuple[int, ...],
    chunk_index: int,
) -> GridDataChunkMetadata:
    """Compute metadata for a single chunk of a grid.

    Args:
        georeference: Grid georeference dict with 'shape' and 'transform'.
        chunk_shape: Zarr chunk shape. 2D: (height, width). 3D: (z, height, width).
        chunk_index: Zero-based flat chunk index. 2D order is y, x. 3D order is
            z, y, x.

    Returns:
        GridDataChunkMetadata with shape, offset, and transform for the chunk.

    Raises:
        ValueError: If chunk_index is out of range.
    """
    grid_shape = tuple(georeference["shape"])
    chunk_shape = tuple(chunk_shape)
    if len(grid_shape) != len(chunk_shape) or len(grid_shape) not in {2, 3}:
        raise ValueError(
            "georeference shape and chunk_shape must both be 2D or both be 3D "
            f"(shape={list(grid_shape)}, chunk_shape={list(chunk_shape)})"
        )

    if len(grid_shape) == 3:
        grid_z, grid_h, grid_w = grid_shape
        chunk_z, chunk_h, chunk_w = chunk_shape

        num_chunks_z = ceil(grid_z / chunk_z)
        num_chunks_y = ceil(grid_h / chunk_h)
        num_chunks_x = ceil(grid_w / chunk_w)
        chunks_per_z = num_chunks_y * num_chunks_x
        total_chunks = num_chunks_z * chunks_per_z

        if chunk_index < 0 or chunk_index >= total_chunks:
            raise ValueError(
                f"chunk_index {chunk_index} out of range for grid with "
                f"{total_chunks} chunks (shape={list(grid_shape)}, "
                f"chunk_shape={list(chunk_shape)})"
            )

        chunk_z_index = chunk_index // chunks_per_z
        chunk_yx_index = chunk_index % chunks_per_z
        chunk_row = chunk_yx_index // num_chunks_x
        chunk_col = chunk_yx_index % num_chunks_x

        z_offset = chunk_z_index * chunk_z
        row_offset = chunk_row * chunk_h
        col_offset = chunk_col * chunk_w

        actual_z = min(chunk_z, grid_z - z_offset)
        actual_h = min(chunk_h, grid_h - row_offset)
        actual_w = min(chunk_w, grid_w - col_offset)

        a, b, c, d, e, f = georeference["transform"]
        chunk_c = c + a * col_offset + b * row_offset
        chunk_f = f + d * col_offset + e * row_offset
        try:
            grid_z_origin = georeference["z_origin"]
            z_resolution = georeference["z_resolution"]
        except KeyError as exc:
            raise ValueError(
                "3D georeference requires z_origin and z_resolution."
            ) from exc
        z_origin = grid_z_origin + z_offset * z_resolution

        return GridDataChunkMetadata(
            index=chunk_index,
            shape=(actual_z, actual_h, actual_w),
            offset=(z_offset, row_offset, col_offset),
            transform=(a, b, chunk_c, d, e, chunk_f),
            z_origin=z_origin,
            z_resolution=z_resolution,
        )

    grid_h, grid_w = grid_shape
    chunk_h, chunk_w = chunk_shape

    num_chunks_y = ceil(grid_h / chunk_h)
    num_chunks_x = ceil(grid_w / chunk_w)
    total_chunks = num_chunks_y * num_chunks_x

    if chunk_index < 0 or chunk_index >= total_chunks:
        raise ValueError(
            f"chunk_index {chunk_index} out of range for grid with "
            f"{total_chunks} chunks (shape={list(grid_shape)}, "
            f"chunk_shape={list(chunk_shape)})"
        )

    chunk_row = chunk_index // num_chunks_x
    chunk_col = chunk_index % num_chunks_x

    row_offset = chunk_row * chunk_h
    col_offset = chunk_col * chunk_w

    # Actual shape (smaller for edge chunks)
    actual_h = min(chunk_h, grid_h - row_offset)
    actual_w = min(chunk_w, grid_w - col_offset)

    # Compute per-chunk affine transform
    a, b, c, d, e, f = georeference["transform"]
    chunk_c = c + a * col_offset + b * row_offset
    chunk_f = f + d * col_offset + e * row_offset

    return GridDataChunkMetadata(
        index=chunk_index,
        shape=(actual_h, actual_w),
        offset=(row_offset, col_offset),
        transform=(a, b, chunk_c, d, e, chunk_f),
    )


def compute_chunk_slices(
    meta: GridDataChunkMetadata,
) -> tuple[slice, slice] | tuple[slice, slice, slice]:
    """Compute slices for reading a chunk from a zarr array.

    Args:
        meta: Chunk metadata from compute_chunk_metadata().

    Returns:
        2D: (row_slice, col_slice). 3D: (z_slice, row_slice, col_slice).
    """
    if len(meta.shape) == 3:
        z_start, row_start, col_start = meta.offset
        z_end = z_start + meta.shape[0]
        row_end = row_start + meta.shape[1]
        col_end = col_start + meta.shape[2]
        return (
            slice(z_start, z_end),
            slice(row_start, row_end),
            slice(col_start, col_end),
        )

    row_start, col_start = meta.offset
    row_end = row_start + meta.shape[0]
    col_end = col_start + meta.shape[1]
    return slice(row_start, row_end), slice(col_start, col_end)
