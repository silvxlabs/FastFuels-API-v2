"""
Example request bodies for the canopy live fuel moisture endpoint.

These examples are used in:
1. OpenAPI/Swagger documentation - Users see these as example payloads.
2. Integration tests - Each example is tested to keep the docs accurate.
"""

EXAMPLE_UNIFORM = {
    "source_canopy_grid_id": "CANOPY_GRID_ID",
    "date": "2026-08-28",
    "lfmc": {"method": "uniform", "value": 90},
}

EXAMPLE_SPECIES = {
    "name": "Late August live fuel moisture",
    "source_canopy_grid_id": "CANOPY_GRID_ID",
    "date": "2026-08-28",
    "lfmc": {
        "method": "species",
        "values": [
            {"fia_species_code": 122, "value": 95},
            {"fia_species_code": 202, "value": 110},
        ],
        "default": 100,
    },
}

EXAMPLE_INVENTORY_COLUMN = {
    "source_canopy_grid_id": "CANOPY_GRID_ID",
    "lfmc": {"method": "inventory_column", "column": "live_fuel_moisture"},
}

CREATE_CANOPY_LFMC_OPENAPI_EXAMPLES = {
    "uniform": {
        "value": EXAMPLE_UNIFORM,
        "summary": "One value for all live foliage",
        "description": "Sets all live foliage to 90 %. `date` is optional.",
    },
    "species": {
        "value": EXAMPLE_SPECIES,
        "summary": "One value for each species",
        "description": (
            "Sets ponderosa pine (122) to 95 % and Douglas-fir (202) to 110 %. "
            "All other species get 100 %. The canopy grid needs a `spcd` band."
        ),
    },
    "inventory_column": {
        "value": EXAMPLE_INVENTORY_COLUMN,
        "summary": "One value for each tree",
        "description": (
            "Reads the `live_fuel_moisture` column of the inventory that the canopy "
            "grid was made from. Trees with no value get 100 %. The canopy grid "
            "needs a `tree_id` band."
        ),
    },
}

ALL_CANOPY_LFMC_EXAMPLE_VALUES = [
    ("uniform", EXAMPLE_UNIFORM),
    ("species", EXAMPLE_SPECIES),
    ("inventory_column", EXAMPLE_INVENTORY_COLUMN),
]
