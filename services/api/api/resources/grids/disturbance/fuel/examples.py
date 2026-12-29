"""
Example request bodies for LANDFIRE Fuel Disturbance endpoints.

These examples are used in:
1. OpenAPI/Swagger documentation - Users see these as example payloads
2. Integration tests - Each example is tested to ensure documentation stays accurate

domain_id comes from the URL path parameter, not the request body.

Every example here is fetched on demand from LANDFIRE Product Service.
"""

EXAMPLE_FUEL_DISTURBANCE_MINIMAL = {}

EXAMPLE_FUEL_DISTURBANCE_WITH_METADATA = {
    "name": "Fuel Disturbance codes",
    "description": "Disturbance codes used to update fuel models",
    "tags": ["baseline", "disturbance"],
}


CREATE_LANDFIRE_FUEL_DISTURBANCE_OPENAPI_EXAMPLES = {
    "minimal": {
        "value": EXAMPLE_FUEL_DISTURBANCE_MINIMAL,
        "summary": "Minimal request",
        "description": (
            "Creates a grid with default settings. Returns LANDFIRE Fuel "
            "Disturbance codes at 30m resolution, fetched on demand from "
            "LANDFIRE Product Service."
        ),
    },
    "with_metadata": {
        "value": EXAMPLE_FUEL_DISTURBANCE_WITH_METADATA,
        "summary": "With name and tags",
        "description": (
            "Creates a named grid with tags for organization. Useful when "
            "maintaining multiple grids for scenario comparison."
        ),
    },
}

# fdist has no staged national release, so there is only one list, and tests
# using it need a domain with known LFPS coverage.
LFPS_FUEL_DISTURBANCE_EXAMPLE_VALUES = [
    ("minimal", EXAMPLE_FUEL_DISTURBANCE_MINIMAL),
    ("with_metadata", EXAMPLE_FUEL_DISTURBANCE_WITH_METADATA),
]
