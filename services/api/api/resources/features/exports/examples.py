"""
Example request bodies for feature export endpoints.

These examples are used in:
1. OpenAPI/Swagger documentation - Users see these as example payloads
2. Integration tests - Each example is tested to ensure documentation stays accurate
"""

EXAMPLE_EXPORT_NAMED = {
    "name": "Tree crowns",
    "description": "Crown polygons for GIS review",
    "tags": ["crowns"],
}

EXAMPLE_EXPORT_MINIMAL = {}

CREATE_FEATURE_EXPORT_OPENAPI_EXAMPLES = {
    "named": {
        "value": EXAMPLE_EXPORT_NAMED,
        "summary": "Named export",
        "description": "The name also names the downloaded file.",
    },
    "minimal": {
        "value": EXAMPLE_EXPORT_MINIMAL,
        "summary": "Minimal request",
        "description": "Exports the feature with no name or tags.",
    },
}

ALL_FEATURE_EXPORT_EXAMPLE_VALUES = [
    ("named", EXAMPLE_EXPORT_NAMED),
    ("minimal", EXAMPLE_EXPORT_MINIMAL),
]
