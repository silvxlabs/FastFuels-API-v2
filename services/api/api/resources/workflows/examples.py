"""
Example request bodies for the Workflow resource endpoints.

Used in the OpenAPI documentation and in the tests, so the documentation stays
correct. Paths hold EXAMPLE_DOMAIN_ID: a caller puts in the ID of their own
domain.
"""

EXAMPLE_DOMAIN_ID = "9f2c41d07e8b4a6c93d15e2f80b7a4c1"
_BASE = f"/v2/domains/{EXAMPLE_DOMAIN_ID}"

# Shows each way that an edge fills a value: a field of the body, a nested field
# inside a list, and a name in braces in the path.
EXAMPLE_TREE_LIST = {
    "name": "Tree list",
    "description": "Finds the trees in a canopy height map, without those on roads.",
    "tags": ["example"],
    "nodes": [
        {
            "temp_id": "roads",
            "name": "Roads",
            "group": "features",
            "path": f"{_BASE}/features/road/osm",
            "body": {"name": "Roads"},
        },
        {
            "temp_id": "canopy_height",
            "name": "Canopy height",
            "group": "fuel.canopy",
            "path": f"{_BASE}/grids/canopy/naip",
            "body": {"name": "Canopy height"},
        },
        {
            "temp_id": "individual_trees",
            "name": "Individual trees",
            "group": "fuel.canopy",
            "path": f"{_BASE}/inventories/tree/chm",
            "body": {
                "name": "Individual trees",
                "modifications": [
                    {
                        "conditions": [{"source": "feature", "operator": "within"}],
                        "actions": [{"modifier": "remove"}],
                    }
                ],
            },
            "edges": [
                {"source_node_id": "canopy_height", "field": "source_chm_grid_id"},
                {
                    "source_node_id": "roads",
                    "field": "modifications.0.conditions.0.feature_id",
                },
            ],
        },
        {
            "temp_id": "tree_list",
            "name": "Tree list file",
            "group": "output",
            "path": f"{_BASE}/inventories/{{inventory_id}}/exports/csv",
            "body": {"name": "Tree list"},
            "auto": False,
            "edges": [{"source_node_id": "individual_trees", "field": "inventory_id"}],
        },
    ],
}

EXAMPLE_EMPTY = {"name": "Tree list"}

CREATE_WORKFLOW_OPENAPI_EXAMPLES = {
    "tree_list": {
        "summary": "A workflow with four nodes",
        "description": (
            "Finds roads and a canopy height map, finds the trees that are not "
            "on roads, and exports them as a CSV file. The last node waits for "
            "you, because its `auto` is false."
        ),
        "value": EXAMPLE_TREE_LIST,
    },
    "empty": {
        "summary": "A workflow with no nodes",
        "description": "Add the nodes later, one at a time.",
        "value": EXAMPLE_EMPTY,
    },
}

EXAMPLE_NODE = {
    "name": "Species and size",
    "group": "fuel.canopy",
    "path": f"{_BASE}/inventories/tree/allometry/gdam",
    "body": {"name": "Species and size"},
    "edges": [
        {
            "source_node_id": "b2e7d4a19c3f48e5a06b71d2c8f9e340",
            "field": "source_tree_inventory_id",
        }
    ],
}

CREATE_WORKFLOW_NODE_OPENAPI_EXAMPLES = {
    "species_and_size": {
        "summary": "A node that uses the result of another node",
        "value": EXAMPLE_NODE,
    },
}

# Edits the nodes of EXAMPLE_TREE_LIST. Shows a new node, a removed node (the
# roads), an edge to an ID and an edge to a label.
EXAMPLE_NEW_NODES = {
    "nodes": [
        {
            "id": "7be0a2f4d6184c0f9a35e1c8d27b6f90",
            "name": "Canopy height",
            "group": "fuel.canopy",
            "path": f"{_BASE}/grids/canopy/naip",
            "body": {"name": "Canopy height"},
        },
        {
            "id": "b2e7d4a19c3f48e5a06b71d2c8f9e340",
            "name": "Individual trees",
            "group": "fuel.canopy",
            "path": f"{_BASE}/inventories/tree/chm",
            "body": {"name": "Individual trees"},
            "edges": [
                {
                    "source_node_id": "7be0a2f4d6184c0f9a35e1c8d27b6f90",
                    "field": "source_chm_grid_id",
                }
            ],
        },
        {"temp_id": "species_and_size", **EXAMPLE_NODE},
        {
            "id": "c41d07e8b4a69f2c93d15e2f80b7a4c1",
            "name": "Tree list file",
            "group": "output",
            "path": f"{_BASE}/inventories/{{inventory_id}}/exports/csv",
            "body": {"name": "Tree list"},
            "auto": False,
            "edges": [{"source_node_id": "species_and_size", "field": "inventory_id"}],
        },
    ],
}

UPDATE_WORKFLOW_OPENAPI_EXAMPLES = {
    "name": {
        "summary": "Change the name",
        "description": "The nodes stay as they are.",
        "value": {"name": "Tree list, summer 2026"},
    },
    "nodes": {
        "summary": "Change several nodes",
        "description": (
            "Edits the example workflow of the create request. The three nodes "
            "with an `id` stay. `Species and size` is new, and the tree list "
            "file now needs it. `Roads` is not in the list, so it is removed, "
            "and `Individual trees` no longer uses it."
        ),
        "value": EXAMPLE_NEW_NODES,
    },
}
