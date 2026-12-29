"""
Unit tests for feature export request schema and examples.

These are pure unit tests with no external dependencies.
"""

import pytest
from api.resources.exports.schema import (
    ExportFeatureRequest,
    FeatureExportFormat,
    FeatureExportSource,
)
from api.resources.features.exports.examples import (
    ALL_FEATURE_EXPORT_EXAMPLE_VALUES,
)
from pydantic import ValidationError


class TestFeatureExportFormat:
    def test_valid_formats(self):
        assert [f.value for f in FeatureExportFormat] == [
            "parquet",
            "geopackage",
            "geodatabase",
            "shapefile",
        ]

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError):
            FeatureExportFormat("geojson")


class TestExportFeatureRequest:
    def test_defaults(self):
        request = ExportFeatureRequest()
        assert request.expiration_days == 7
        assert request.name == ""
        assert request.description == ""
        assert request.tags == []

    @pytest.mark.parametrize("days", [0, 8])
    def test_expiration_days_out_of_range_rejected(self, days):
        with pytest.raises(ValidationError):
            ExportFeatureRequest(expiration_days=days)

    def test_name_max_length(self):
        ExportFeatureRequest(name="a" * 255)
        with pytest.raises(ValidationError):
            ExportFeatureRequest(name="a" * 256)


class TestFeatureExportSource:
    @pytest.mark.parametrize("fmt", list(FeatureExportFormat))
    def test_dumps_format_as_string(self, fmt):
        source = FeatureExportSource(name=fmt, feature_id="abc")
        assert source.model_dump(mode="json") == {
            "name": fmt.value,
            "feature_id": "abc",
        }

    def test_feature_id_required(self):
        with pytest.raises(ValidationError):
            FeatureExportSource(name="parquet")


class TestExampleValidation:
    @pytest.mark.parametrize(
        "example_name,example_value",
        ALL_FEATURE_EXPORT_EXAMPLE_VALUES,
        ids=[name for name, _ in ALL_FEATURE_EXPORT_EXAMPLE_VALUES],
    )
    def test_example_is_valid(self, example_name, example_value):
        ExportFeatureRequest(**example_value)
