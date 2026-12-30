"""The default QUIC-Fire workflow of the web app, as a create request.

It has the 15 nodes and 23 edges of the approved design. The path of the live
fuel moisture node is a stand-in until its own endpoint exists (#870).
"""

import json

from api.resources.workflows.examples import EXAMPLE_DOMAIN_ID

# Replace with "grids/fuel-condition/canopy/lfmc" when #870 is merged.
LIVE_FUEL_MOISTURE_PATH = "grids/resample"

_MASKS = ("roads", "water", "buildings")


def for_domain(request: dict, domain_id: str) -> dict:
    """The same request, with the paths of another domain."""
    return json.loads(json.dumps(request).replace(EXAMPLE_DOMAIN_ID, domain_id))


def _node(temp_id, name, group, path, body=None, edges=None) -> dict:
    return {
        "temp_id": temp_id,
        "name": name,
        "group": group,
        "path": f"/v2/domains/{EXAMPLE_DOMAIN_ID}/{path}",
        "body": {"name": name, **(body or {})},
        "edges": [
            {"source_node_id": source, "field": field} for source, field in edges or []
        ],
    }


def _mask_edges() -> list[tuple[str, str]]:
    return [
        (mask, f"modifications.{i}.conditions.0.feature_id")
        for i, mask in enumerate(_MASKS)
    ]


_REMOVE_TREES = [
    {
        "conditions": [{"source": "feature", "operator": "within"}],
        "actions": [{"modifier": "remove"}],
    }
    for _ in _MASKS
]
_CLEAR_FUEL = [
    {
        "conditions": [
            {"source": "feature", "operator": "intersects", "target": "cell"}
        ],
        "actions": [
            {"band": "fuel_load.fine_dead", "modifier": "replace", "value": 0},
            {"band": "fuel_depth", "modifier": "replace", "value": 0},
        ],
    }
    for _ in _MASKS
]
_FIRE_GRID = {"target": "domain", "resolution": 2}

DEFAULT_QUICFIRE_WORKFLOW = {
    "name": "QUIC-Fire inputs",
    "description": "The default workflow",
    "tags": ["quicfire"],
    "nodes": [
        _node("roads", "Roads", "features", "features/road/osm"),
        _node("water", "Water", "features", "features/water/osm"),
        _node("buildings", "Buildings", "features", "features/building/overture"),
        _node(
            "canopy_height",
            "Canopy height",
            "fuel.canopy",
            "grids/canopy/naip",
            {"year": 2022},
        ),
        _node(
            "individual_trees",
            "Individual trees",
            "fuel.canopy",
            "inventories/tree/chm",
            {
                "algorithm": {"name": "lmf", "min_height": 2, "footprint_size": 3},
                "modifications": _REMOVE_TREES,
            },
            [("canopy_height", "source_chm_grid_id"), *_mask_edges()],
        ),
        _node(
            "species_and_size",
            "Species and size",
            "fuel.canopy",
            "inventories/tree/allometry/gdam",
            edges=[("individual_trees", "source_tree_inventory_id")],
        ),
        _node(
            "canopy_fuel",
            "Canopy fuel",
            "fuel.canopy",
            "grids/voxelize/inventory/tree",
            {
                "resolution": {"horizontal": 2, "vertical": 1},
                "bands": [
                    "bulk_density.foliage.live",
                    "savr.foliage",
                    "leaf_area_density",
                ],
                "seed": 2718,
            },
            [("species_and_size", "source_inventory_id")],
        ),
        _node(
            "live_fuel_moisture",
            "Live fuel moisture",
            "fuel_moisture",
            LIVE_FUEL_MOISTURE_PATH,
            {"lfmc": {"method": "uniform", "value": 100}},
            [("canopy_fuel", "source_canopy_grid_id")],
        ),
        _node(
            "fuel_models",
            "Fuel models",
            "fuel.surface",
            "grids/fbfm40/landfire",
            {"version": "2024"},
        ),
        _node(
            "fuel_loads",
            "Fuel loads",
            "fuel.surface",
            "grids/lookup/fbfm40",
            {"bands": ["fuel_load.fine_dead", "savr.fine_dead", "fuel_depth"]},
            [("fuel_models", "source_grid_id")],
        ),
        _node(
            "surface_fuel",
            "Surface fuel",
            "fuel.surface",
            "grids/resample",
            {"alignment": _FIRE_GRID, "modifications": _CLEAR_FUEL},
            [("fuel_loads", "source_grid_id"), *_mask_edges()],
        ),
        _node(
            "elevation",
            "Elevation",
            "topography",
            "grids/topography/3dep",
            {"alignment": _FIRE_GRID, "bands": ["elevation"]},
        ),
        _node(
            "canopy_shade",
            "Canopy shade",
            "fuel_moisture",
            "grids/solar/irradiance/leaflux",
            {
                "bands": ["irradiance.surface.relative"],
                "date_time": "2026-08-15T21:00:00Z",
            },
            [("canopy_fuel", "source_lad_grid_id")],
        ),
        _node(
            "dead_fuel_moisture",
            "Dead fuel moisture",
            "fuel_moisture",
            "grids/fuel-moisture/dead/fosberg",
            {
                "dry_bulb_temp": 85,
                "relative_humidity": 20,
                "time": 1400,
                "month": "August",
            },
            [
                ("elevation", "source_topography_grid_id"),
                ("canopy_shade", "source_irradiance_grid_id"),
            ],
        ),
        _node(
            "quicfire_files",
            "QUIC-Fire files",
            "output",
            "grids/exports/quicfire",
            {
                "alignment": {"target": "domain", "dx": 2, "dy": 2, "dz": 1},
                "canopy_bulk_density": {"band": "bulk_density.foliage.live"},
                "canopy_moisture": {"band": "fuel_moisture.live"},
                "canopy_savr": {"band": "savr.foliage"},
                "surface_fuel_load": {"band": "fuel_load.fine_dead"},
                "surface_fuel_depth": {"band": "fuel_depth"},
                "surface_savr": {"band": "savr.fine_dead"},
                "surface_moisture": {"band": "fuel_moisture.1hr"},
                "topography": {"band": "elevation"},
            },
            [
                ("canopy_fuel", "canopy_bulk_density.grid_id"),
                ("live_fuel_moisture", "canopy_moisture.grid_id"),
                ("canopy_fuel", "canopy_savr.grid_id"),
                ("surface_fuel", "surface_fuel_load.grid_id"),
                ("surface_fuel", "surface_fuel_depth.grid_id"),
                ("surface_fuel", "surface_savr.grid_id"),
                ("dead_fuel_moisture", "surface_moisture.grid_id"),
                ("elevation", "topography.grid_id"),
            ],
        ),
    ],
}


_NODE_FIELDS = ("id", "name", "group", "path", "body", "auto", "edges")


def switch_to_duet(workflow: dict) -> list[dict]:
    """The nodes that change the surface fuel of the saved workflow to DUET.

    Adds one node, changes three, and leaves out the two nodes that only
    LANDFIRE needs.
    """
    nodes = {
        node["name"]: json.loads(json.dumps({k: node[k] for k in _NODE_FIELDS}))
        for node in workflow["nodes"]
    }
    del nodes["Fuel models"]
    del nodes["Fuel loads"]
    nodes["Litter and grass"] = {
        "temp_id": "litter",
        "name": "Litter and grass",
        "group": "fuel.surface",
        "path": f"/v2/domains/{workflow['domain_id']}/grids/duet",
        "body": {
            "name": "Litter and grass",
            "years_since_burn": 10,
            "bands": ["fuel_load.total", "fuel_depth.total"],
        },
        "edges": [
            {"source_node_id": nodes["Canopy fuel"]["id"], "field": "source_grid_id"}
        ],
    }

    # DUET needs two more bands of the trees.
    nodes["Canopy fuel"]["body"]["bands"] += ["spcd", "fuel_moisture.live"]

    surface = nodes["Surface fuel"]
    surface["edges"][0]["source_node_id"] = "litter"
    for modification in surface["body"]["modifications"]:
        for action in modification["actions"]:
            action["band"] = _DUET_BANDS[action["band"]]

    # DUET has no SAVR, and the export takes it for both fuels or for neither.
    files = nodes["QUIC-Fire files"]
    del files["body"]["canopy_savr"], files["body"]["surface_savr"]
    files["edges"] = [e for e in files["edges"] if "savr" not in e["field"]]
    for field in ("surface_fuel_load", "surface_fuel_depth"):
        files["body"][field]["band"] = _DUET_BANDS[files["body"][field]["band"]]

    return list(nodes.values())


_DUET_BANDS = {
    "fuel_load.fine_dead": "fuel_load.total",
    "fuel_depth": "fuel_depth.total",
}
