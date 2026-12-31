"""
Unit tests for the structured 503 SOURCE_UNAVAILABLE response (#831).

Covers the shared helper in api.quota, its OpenAPI declaration on every route
that reads an outside source, the LANDFIRE and point-cloud call sites, and the
`retryable` flag on job errors. Outside services are mocked; no server or
network access.
"""

import asyncio
import json
import logging
from unittest.mock import patch

import httpx
import pytest
from api.app import app
from api.quota import (
    OutsideSource,
    SourceUnavailableDetail,
    raise_source_unavailable,
)
from api.resources.grids.providers.landfire import (
    LANDFIRE_DISTURBANCE_RELEASES,
    LandfireDisturbanceRequest,
)
from api.resources.grids.utils import (
    list_landfire_releases,
    resolve_disturbance_plan,
    resolve_lfps_season_year,
    validate_lfps_coverage,
)
from api.resources.point_clouds.threedep.router import _resolve_coverage
from api.schema import JobError
from fastapi import HTTPException

from lib.entwine import EptCatalogError
from lib.landfire.lfps import LfpsUnavailableError
from tests.conftest import skip_on_source_unavailable
from tests.fixtures import make_domain_data

UTILS = "api.resources.grids.utils"


class TestRaiseSourceUnavailable:
    def test_raises_structured_503(self):
        with pytest.raises(HTTPException) as exc:
            raise_source_unavailable(OutsideSource.lfps, "Try again.", OSError("x"))

        assert exc.value.status_code == 503
        assert exc.value.detail == {
            "code": "SOURCE_UNAVAILABLE",
            "source": "lfps",
            "message": "Try again.",
        }
        # No Retry-After: the recovery time of an outside service is unknown.
        assert exc.value.headers is None
        assert isinstance(exc.value.__cause__, OSError)

    def test_detail_survives_json_encoding(self):
        with pytest.raises(HTTPException) as exc:
            raise_source_unavailable(OutsideSource.usgs_tnm, "m", OSError("x"))
        assert json.loads(json.dumps(exc.value.detail))["source"] == "usgs_tnm"

    def test_logs_warning_with_source_field(self, caplog):
        with caplog.at_level(logging.WARNING), pytest.raises(HTTPException):
            raise_source_unavailable(
                OutsideSource.usgs_3dep_lidar_index, "m", OSError("HTTP 400")
            )

        (record,) = [r for r in caplog.records if hasattr(r, "source")]
        assert record.levelno == logging.WARNING
        assert record.source == "usgs_3dep_lidar_index"
        assert "HTTP 400" in record.getMessage()

    def test_writes_one_structured_log_line(self, capsys, structured_logs):
        """Cloud Logging reads this line into jsonPayload (severity, code,
        source); the log-based metric counts on those fields."""
        with pytest.raises(HTTPException):
            raise_source_unavailable(OutsideSource.usgs_3dep_s3, "m", OSError("x"))

        # Nothing else writes the event, so it is in the output exactly once.
        assert capsys.readouterr().err == ""
        (line,) = structured_logs.getvalue().splitlines()
        assert json.loads(line) == {
            "severity": "WARNING",
            "message": "Outside source usgs_3dep_s3 unavailable: x",
            "code": "SOURCE_UNAVAILABLE",
            "source": "usgs_3dep_s3",
        }

    def test_source_ids(self):
        assert {s.value for s in OutsideSource} == {
            "usgs_3dep_lidar_index",
            "usgs_tnm",
            "usgs_3dep_s3",
            "usgs_lidar_catalog",
            "lfps",
        }


# Every route that reads an outside source during the request.
SOURCE_ROUTES = [
    "check_3dep_coverage",
    "create_3dep_point_cloud",
    "check_3dep_point_cloud_coverage",
    "create_landfire_fbfm40",
    "check_landfire_fbfm40_coverage",
    "create_landfire_fbfm13",
    "check_landfire_fbfm13_coverage",
    "create_landfire_fccs",
    "check_landfire_fccs_coverage",
    "create_landfire_canopy",
    "check_landfire_canopy_coverage",
    "create_landfire_disturbance",
]


@pytest.mark.parametrize("name", SOURCE_ROUTES)
def test_route_declares_503_in_openapi(name):
    operations = [
        op
        for path in app.openapi()["paths"].values()
        for op in path.values()
        if op.get("operationId") == name
    ]
    assert operations, f"no OpenAPI operation for {name}"
    for op in operations:
        schema = op["responses"]["503"]["content"]["application/json"]["schema"]
        assert schema["$ref"].endswith("/SourceUnavailableDetail")


def test_detail_schema_is_published():
    schema = app.openapi()["components"]["schemas"]["SourceUnavailableDetail"]
    assert set(schema["properties"]) == {"code", "source", "message"}
    assert SourceUnavailableDetail(source="lfps", message="m").code == (
        "SOURCE_UNAVAILABLE"
    )


def _assert_lfps_503(exc: pytest.ExceptionInfo, action: str) -> None:
    assert exc.value.status_code == 503
    assert exc.value.detail["code"] == "SOURCE_UNAVAILABLE"
    assert exc.value.detail["source"] == "lfps"
    assert action in exc.value.detail["message"]


class TestLandfireSourceUnavailable:
    """A failed LFPS product list is a 503, never a 500."""

    def test_validate_lfps_coverage_annual(self):
        with (
            patch(f"{UTILS}.covers_annual", side_effect=LfpsUnavailableError("x")),
            pytest.raises(HTTPException) as exc,
        ):
            validate_lfps_coverage("fbfm40", "2025", make_domain_data())
        _assert_lfps_503(exc, "the grid was not created")

    def test_validate_lfps_coverage_seasonal(self):
        with (
            patch(f"{UTILS}.covers_seasonal", side_effect=LfpsUnavailableError("x")),
            pytest.raises(HTTPException) as exc,
        ):
            validate_lfps_coverage("fbfm40", "2025", make_domain_data(), season="SP")
        _assert_lfps_503(exc, "the grid was not created")

    def test_resolve_disturbance_plan(self):
        with (
            patch(f"{UTILS}.covers_annual", side_effect=LfpsUnavailableError("x")),
            pytest.raises(HTTPException) as exc,
        ):
            resolve_disturbance_plan(
                "fbfm40",
                LANDFIRE_DISTURBANCE_RELEASES["fbfm40"]["baseline"],
                make_domain_data(),
                LandfireDisturbanceRequest(source="landfire"),
            )
        _assert_lfps_503(exc, "the grid was not created")

    def test_resolve_lfps_season_year(self):
        with (
            patch(f"{UTILS}.resolve_lf_product", side_effect=LfpsUnavailableError("x")),
            pytest.raises(HTTPException) as exc,
        ):
            resolve_lfps_season_year("fbfm40", "2025", "SP")
        _assert_lfps_503(exc, "the grid was not created")

    def test_list_landfire_releases(self):
        with (
            patch(f"{UTILS}.list_releases", side_effect=LfpsUnavailableError("x")),
            pytest.raises(HTTPException) as exc,
        ):
            list_landfire_releases("fbfm40", make_domain_data(), ("SP",))
        _assert_lfps_503(exc, "coverage could not be checked")

    def test_list_landfire_releases_passes_through(self):
        with patch(f"{UTILS}.list_releases", return_value=[]) as mock_list:
            assert list_landfire_releases("fccs", make_domain_data()) == []
        product, _, seasons = mock_list.call_args.args
        assert product == "fccs"
        assert seasons == ()


class TestPointCloudSourceUnavailable:
    def test_catalog_failure_is_structured_503(self):
        with (
            patch(
                "api.resources.point_clouds.threedep.router.search_3dep_ept",
                side_effect=EptCatalogError("mirror and source down"),
            ),
            pytest.raises(HTTPException) as exc,
        ):
            asyncio.run(_resolve_coverage(make_domain_data(), None))

        assert exc.value.status_code == 503
        assert exc.value.detail["code"] == "SOURCE_UNAVAILABLE"
        assert exc.value.detail["source"] == "usgs_lidar_catalog"
        assert exc.value.detail["message"]


class TestJobErrorRetryable:
    def test_defaults_to_false_for_stored_errors_without_it(self):
        error = JobError(code="COVERAGE_ERROR", message="m")
        assert error.retryable is False
        assert error.model_dump()["retryable"] is False

    def test_is_exposed_when_true(self):
        error = JobError(code="LFPS_TIMEOUT", message="m", retryable=True)
        assert error.model_dump()["retryable"] is True


class TestRouterTestSkipHook:
    """The shared router-test clients skip, not fail, on an outside outage."""

    def test_source_unavailable_skips(self):
        detail = {"code": "SOURCE_UNAVAILABLE", "source": "lfps", "message": "m"}
        with pytest.raises(pytest.skip.Exception, match="lfps"):
            skip_on_source_unavailable(httpx.Response(503, json={"detail": detail}))

    @pytest.mark.parametrize(
        "response",
        [
            httpx.Response(200, json={}),
            httpx.Response(503, json={"detail": "Service Unavailable"}),
            httpx.Response(503, text="<html>Cloud Run</html>"),
        ],
    )
    def test_other_responses_pass_through(self, response):
        skip_on_source_unavailable(response)
