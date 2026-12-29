"""
Unit tests for the disturbance request and plan models in
api/v2/resources/grids/providers/landfire.py, on each product that takes them.

These are pure unit tests with no external dependencies.
"""

import pytest
from api.resources.grids.fbfm13.examples import CREATE_LANDFIRE_FBFM13_OPENAPI_EXAMPLES
from api.resources.grids.fbfm13.schema import (
    CreateLandfireFbfm13Request,
    LandfireFbfm13Source,
)
from api.resources.grids.fbfm40.examples import CREATE_LANDFIRE_FBFM40_OPENAPI_EXAMPLES
from api.resources.grids.fbfm40.schema import (
    CreateLandfireFbfm40Request,
    LandfireFbfm40Source,
)
from api.resources.grids.fccs.examples import CREATE_LANDFIRE_FCCS_OPENAPI_EXAMPLES
from api.resources.grids.fccs.schema import (
    CreateLandfireFccsRequest,
    LandfireFccsSource,
)
from api.resources.grids.providers.landfire import (
    FeatureDisturbancePlan,
    FeatureDisturbanceRequest,
    GridDisturbancePlan,
    GridDisturbanceRequest,
    LandfireDisturbanceRequest,
)
from pydantic import ValidationError

REQUESTS = [
    CreateLandfireFbfm13Request,
    CreateLandfireFbfm40Request,
    CreateLandfireFccsRequest,
]
SOURCES = [LandfireFbfm13Source, LandfireFbfm40Source, LandfireFccsSource]

GRID = {"source": "grid", "grid_id": "grid-1", "band": "fdist"}
FEATURE = {"source": "feature", "feature_id": "feature-1"}

DISTURBANCE_EXAMPLES = [
    pytest.param(request, example["value"], id=f"{request.__name__}-{name}")
    for request, examples in [
        (CreateLandfireFbfm13Request, CREATE_LANDFIRE_FBFM13_OPENAPI_EXAMPLES),
        (CreateLandfireFbfm40Request, CREATE_LANDFIRE_FBFM40_OPENAPI_EXAMPLES),
        (CreateLandfireFccsRequest, CREATE_LANDFIRE_FCCS_OPENAPI_EXAMPLES),
    ]
    for name, example in examples.items()
    if name.startswith("with_disturbance")
]


@pytest.mark.parametrize("request_model", REQUESTS)
class TestDisturbanceRequest:
    @pytest.mark.parametrize(
        "disturbance,expected",
        [
            ({"source": "landfire"}, LandfireDisturbanceRequest),
            (GRID, GridDisturbanceRequest),
            (FEATURE, FeatureDisturbanceRequest),
        ],
    )
    def test_source_selects_the_model(self, request_model, disturbance, expected):
        request = request_model(disturbance=disturbance)
        assert type(request.disturbance) is expected

    def test_grid_defaults(self, request_model):
        disturbance = request_model(disturbance=GRID).disturbance
        assert disturbance.include_landfire is True
        assert disturbance.ldist_version is None

    @pytest.mark.parametrize(
        "disturbance",
        [
            {"source": "unknown"},
            {"source": "grid", "band": "fdist"},
            {"source": "grid", "grid_id": "grid-1"},
            {"source": "feature"},
        ],
        ids=["unknown-source", "no-grid-id", "no-band", "no-feature-id"],
    )
    def test_incomplete_request_rejected(self, request_model, disturbance):
        with pytest.raises(ValidationError):
            request_model(disturbance=disturbance)

    @pytest.mark.parametrize(
        "disturbance",
        [
            {"source": "landfire", "include_landfire": False},
            {**GRID, "feature_id": "feature-1"},
            {**GRID, "mode": "ldist_and_last_year_fdist"},
            {**FEATURE, "include_landfire": False},
            {**FEATURE, "ldist_version": "2025"},
        ],
        ids=[
            "landfire-include-landfire",
            "grid-feature-id",
            "grid-mode",
            "feature-include-landfire",
            "feature-ldist-version",
        ],
    )
    def test_field_of_another_source_rejected(self, request_model, disturbance):
        with pytest.raises(ValidationError, match="Extra inputs"):
            request_model(disturbance=disturbance)


@pytest.mark.parametrize("request_model,example", DISTURBANCE_EXAMPLES)
def test_documented_example_is_valid(request_model, example):
    assert request_model(**example).disturbance is not None


@pytest.mark.parametrize("source_model", SOURCES)
@pytest.mark.parametrize(
    "plan",
    [
        GridDisturbancePlan(
            **GRID,
            checksum="abc123",
            mode="ldist_and_last_year_fdist",
            ldist_version="2025",
            fdist_version="2024",
        ),
        GridDisturbancePlan(**GRID, include_landfire=False, checksum="abc123"),
        FeatureDisturbancePlan(
            **FEATURE,
            include_landfire=True,
            mode="ldist_and_last_year_fdist",
            ldist_version="2025",
            fdist_version="2024",
        ),
        FeatureDisturbancePlan(**FEATURE, include_landfire=False),
    ],
    ids=["grid-with-landfire", "grid-alone", "feature-with-landfire", "feature-alone"],
)
def test_stored_plan_round_trips(source_model, plan):
    """A plan read back from the stored document is the plan that was saved."""
    stored = source_model(version="2024", disturbance=plan).model_dump()
    assert source_model(**stored).disturbance == plan
