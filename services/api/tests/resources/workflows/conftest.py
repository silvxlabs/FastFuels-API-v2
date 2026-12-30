"""Fixtures for the workflow router tests."""

import pytest

from lib.config import DOMAINS_COLLECTION
from tests.fixtures import make_domain_data


@pytest.fixture
def workflow_env(isolated_owner):
    """A fresh owner with one domain, so owner-wide counts are exact.

    Yields ``(client, domain_id, create)``. ``create(body)`` posts a workflow and
    returns the response. Every workflow is deleted through the API at teardown,
    because only that removes its nodes.
    """
    client, owner_id, seed = isolated_owner
    domain_id = seed(DOMAINS_COLLECTION, make_domain_data(owner_id=owner_id))["id"]
    created = []

    def create(body: dict, domain_id: str = domain_id, **kwargs):
        response = client.post(f"/domains/{domain_id}/workflows", json=body, **kwargs)
        if response.status_code == 201:
            created.append((domain_id, response.json()["id"]))
        return response

    yield client, domain_id, create
    for workflow_domain_id, workflow_id in created:
        client.delete(f"/domains/{workflow_domain_id}/workflows/{workflow_id}")


@pytest.fixture
def chain(workflow_env):
    """A saved workflow A -> B -> C.

    Yields ``(client, url, ids)``, with the URL of the workflow and the node IDs
    by name.
    """
    client, domain_id, create = workflow_env
    workflow = create(
        {
            "nodes": [
                node(domain_id, "A", temp_id="a", body={"x": [[1]]}),
                node(domain_id, "B", temp_id="b", edges=[edge("a")]),
                node(domain_id, "C", temp_id="c", edges=[edge("b")]),
            ]
        }
    ).json()
    url = f"/domains/{domain_id}/workflows/{workflow['id']}"
    return client, url, {n["name"]: n["id"] for n in workflow["nodes"]}


def node(domain_id: str, name: str = "", **fields) -> dict:
    """A small valid node for a request."""
    return {
        "name": name,
        "group": "topography",
        "path": f"/v2/domains/{domain_id}/grids/topography/3dep",
        **fields,
    }


def edge(source: str, field: str = "source_grid_id") -> dict:
    return {"source_node_id": source, "field": field}
