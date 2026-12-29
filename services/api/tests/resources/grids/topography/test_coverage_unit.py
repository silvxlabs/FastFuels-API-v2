"""
Unit tests for the 3DEP coverage pre-flight endpoint's outside-source paths.

GET /domains/{domain_id}/grids/topography/3dep/coverage

Router tests hit a live server that patches can't reach, so these call the
route function directly with the USGS services mocked. No server, network or
Firestore access.
"""

import asyncio
import json
import logging
from unittest.mock import patch

import pytest
from api.resources.grids.topography.router import check_3dep_coverage
from fastapi import HTTPException

from lib.testing import SHARED_TEST_DOMAINS_DIR
from lib.threedep import LidarIndexError, S1mListingError, TnmSearchError

ROUTER = "api.resources.grids.topography.router"


def _domain() -> dict:
    with open(SHARED_TEST_DOMAINS_DIR / "blue_mtn.json") as f:
        return json.load(f)


def _check(resolution: int):
    return asyncio.run(check_3dep_coverage(_domain(), resolution))


def _assert_source_unavailable(exc: pytest.ExceptionInfo, source: str) -> None:
    assert exc.value.status_code == 503
    assert exc.value.detail["code"] == "SOURCE_UNAVAILABLE"
    assert exc.value.detail["source"] == source
    assert "3DEP coverage could not be checked" in exc.value.detail["message"]
    assert exc.value.headers is None  # no Retry-After


class TestThreeDepCoverageSourceUnavailable:
    """An outside failure is a structured 503, never a 200 or a 500 (#831)."""

    @pytest.mark.parametrize("resolution", [1, 2])
    def test_search_failure_is_503(self, resolution, caplog):
        with (
            patch(f"{ROUTER}.discover_s1m_tiles", return_value=([], [])),
            patch(f"{ROUTER}.lidar_coverage_fraction", return_value=1.0),
            patch(
                f"{ROUTER}.discover_lidar_project_tiles",
                side_effect=TnmSearchError("read timed out"),
            ),
            caplog.at_level(logging.WARNING),
            pytest.raises(HTTPException) as exc,
        ):
            _check(resolution)

        _assert_source_unavailable(exc, "usgs_tnm")
        record = next(r for r in caplog.records if hasattr(r, "source"))
        assert record.levelno == logging.WARNING
        assert record.source == "usgs_tnm"
        assert "read timed out" in record.getMessage()

    @pytest.mark.parametrize("resolution", [1, 2])
    def test_lidar_index_failure_is_503(self, resolution):
        with (
            patch(f"{ROUTER}.discover_s1m_tiles", return_value=([], [])),
            patch(
                f"{ROUTER}.lidar_coverage_fraction",
                side_effect=LidarIndexError("400 Failed to execute query"),
            ),
            patch(f"{ROUTER}.discover_lidar_project_tiles") as search,
            pytest.raises(HTTPException) as exc,
        ):
            _check(resolution)

        search.assert_not_called()
        _assert_source_unavailable(exc, "usgs_3dep_lidar_index")

    def test_s1m_listing_failure_is_503(self):
        with (
            patch(
                f"{ROUTER}.discover_s1m_tiles",
                side_effect=S1mListingError("503 SlowDown"),
            ),
            patch(f"{ROUTER}.lidar_coverage_fraction") as fraction,
            pytest.raises(HTTPException) as exc,
        ):
            _check(1)

        fraction.assert_not_called()
        _assert_source_unavailable(exc, "usgs_3dep_s3")

    @pytest.mark.parametrize("resolution", [1, 2])
    def test_outside_calls_are_bounded_and_retried(self, resolution):
        urls = ["https://prd-tnm.s3.amazonaws.com/1m/Projects/A/TIFF/tile.tif"]
        with (
            patch(f"{ROUTER}.discover_s1m_tiles", return_value=([], [])),
            patch(f"{ROUTER}.lidar_coverage_fraction", return_value=1.0) as fraction,
            patch(
                f"{ROUTER}.discover_lidar_project_tiles",
                return_value=(urls, ["20240101"]),
            ) as search,
        ):
            _check(resolution)

        for mock in (fraction, search):
            assert mock.call_args.kwargs["attempts"] == 2
            assert mock.call_args.kwargs["timeout"] > 0

    @pytest.mark.parametrize("resolution", [1, 2])
    def test_no_lidar_collected_skips_search(self, resolution):
        with (
            patch(f"{ROUTER}.discover_s1m_tiles", return_value=([], [])),
            patch(f"{ROUTER}.lidar_coverage_fraction", return_value=0.0),
            patch(f"{ROUTER}.discover_lidar_project_tiles") as search,
        ):
            response = _check(resolution)

        search.assert_not_called()
        assert response.available is False
        assert response.tiles == []
        assert response.acquisition_dates is None

    @pytest.mark.parametrize("resolution", [1, 2])
    def test_reports_coverage_fraction(self, resolution):
        urls = ["https://prd-tnm.s3.amazonaws.com/1m/Projects/A/TIFF/tile.tif"]
        with (
            patch(f"{ROUTER}.discover_s1m_tiles", return_value=([], [])),
            patch(f"{ROUTER}.lidar_coverage_fraction", return_value=0.4),
            patch(
                f"{ROUTER}.discover_lidar_project_tiles",
                return_value=(urls, ["20240101"]),
            ),
        ):
            response = _check(resolution)

        assert response.available is True
        assert response.coverage_fraction == 0.4
        assert response.tiles == urls

    def test_s1m_hit_skips_search(self):
        s1m_urls = ["https://prd-tnm.s3.amazonaws.com/S1M/tile.tif"]
        with (
            patch(
                f"{ROUTER}.discover_s1m_tiles",
                return_value=(s1m_urls, ["20230515"]),
            ),
            patch(f"{ROUTER}.lidar_coverage_fraction", return_value=1.0),
            patch(f"{ROUTER}.discover_lidar_project_tiles") as search,
        ):
            response = _check(1)

        search.assert_not_called()
        assert response.available is True
        assert response.coverage_fraction == 1.0

    def test_s1m_hit_survives_lidar_index_failure(self):
        """S1M tiles answer availability; only the fraction is unknown."""
        s1m_urls = ["https://prd-tnm.s3.amazonaws.com/S1M/tile.tif"]
        with (
            patch(
                f"{ROUTER}.discover_s1m_tiles",
                return_value=(s1m_urls, ["20230515"]),
            ),
            patch(
                f"{ROUTER}.lidar_coverage_fraction",
                side_effect=LidarIndexError("HTTP 500"),
            ),
        ):
            response = _check(1)

        assert response.available is True
        assert response.coverage_fraction is None

    @pytest.mark.parametrize("resolution", [10, 30])
    def test_arc_second_never_searches(self, resolution):
        with (
            patch(f"{ROUTER}.lidar_coverage_fraction") as fraction,
            patch(f"{ROUTER}.discover_lidar_project_tiles") as search,
        ):
            response = _check(resolution)

        fraction.assert_not_called()
        search.assert_not_called()
        assert response.available is True
        assert response.coverage_fraction is None
