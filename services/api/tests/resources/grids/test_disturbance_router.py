"""
Integration tests for user-supplied disturbance on the LANDFIRE fuel model
endpoints (FBFM13, FBFM40 and FCCS).

These tests make real HTTP requests to the API and interact with Firestore, but
none depend on live LANDFIRE coverage, which changes with each release. The rules
that do are covered in test_utils.py with the coverage check mocked.
"""

import pytest
from api.resources.grids.providers.landfire import LANDFIRE_DISTURBANCE_RELEASES

from lib.config import FEATURES_COLLECTION, GRIDS_COLLECTION
from tests.fixtures import make_feature_data, make_grid_data

NO_LANDFIRE_PLAN = {"mode": None, "ldist_version": None, "fdist_version": None}


@pytest.fixture(scope="module")
def seed(firestore_client):
    """Save a grid or feature document, deleted when the module finishes."""
    refs = []

    def save(collection, data):
        ref = firestore_client.collection(collection).document(data["id"])
        ref.set(data)
        refs.append(ref)
        return data

    yield save
    for ref in refs:
        ref.delete()


@pytest.fixture(scope="module")
def seed_grid(seed):
    def save(domain, **kwargs):
        data = make_grid_data(
            domain_id=domain["id"],
            source={"name": "upload"},
            bands=[{"key": "fdist", "type": "categorical", "unit": None, "index": 0}],
            **{"status": "completed", **kwargs},
        )
        return seed(GRIDS_COLLECTION, {**data, "checksum": "abc123"})

    return save


@pytest.fixture(scope="module")
def seed_feature(seed):
    def save(domain, type="disturbance", **kwargs):
        return seed(
            FEATURES_COLLECTION,
            make_feature_data(domain_id=domain["id"], type=type, **kwargs),
        )

    return save


def _grid(grid, **kwargs):
    return {"source": "grid", "grid_id": grid["id"], "band": "fdist", **kwargs}


def _feature(feature):
    return {"source": "feature", "feature_id": feature["id"]}


@pytest.mark.parametrize("product", LANDFIRE_DISTURBANCE_RELEASES)
class TestUserDisturbance:
    def _post(self, client, product, domain, release, disturbance):
        return client.post(
            f"/domains/{domain['id']}/grids/{product}/landfire",
            json={
                "version": LANDFIRE_DISTURBANCE_RELEASES[product][release],
                "disturbance": disturbance,
            },
        )

    def test_fdist_grid_creates_grid(
        self, client, domain_for_testing, seed_grid, product
    ):
        disturbance = _grid(seed_grid(domain_for_testing), include_landfire=False)
        response = self._post(
            client, product, domain_for_testing, "baseline", disturbance
        )
        assert response.status_code == 201, response.json()
        assert response.json()["source"]["disturbance"] == {
            **disturbance,
            "checksum": "abc123",
            **NO_LANDFIRE_PLAN,
        }

    def test_grid_of_another_user_rejected(
        self, client, domain_for_testing, seed_grid, product
    ):
        grid = seed_grid(domain_for_testing, owner_id="different-owner")
        response = self._post(
            client, product, domain_for_testing, "baseline", _grid(grid)
        )
        assert response.status_code == 422
        assert "doesn't exist in this domain" in response.json()["detail"]

    def test_feature_of_another_user_rejected(
        self, client, domain_for_testing, seed_feature, product
    ):
        feature = seed_feature(domain_for_testing, owner_id="different-owner")
        response = self._post(
            client, product, domain_for_testing, "baseline", _feature(feature)
        )
        assert response.status_code == 422
        assert "doesn't exist in this domain" in response.json()["detail"]

    def test_grid_in_another_domain_rejected(
        self, client, domain_for_testing, second_domain, seed_grid, product
    ):
        response = self._post(
            client,
            product,
            domain_for_testing,
            "baseline",
            _grid(seed_grid(second_domain)),
        )
        assert response.status_code == 422
        assert "doesn't exist in this domain" in response.json()["detail"]

    def test_pending_grid_rejected(
        self, client, domain_for_testing, seed_grid, product
    ):
        grid = seed_grid(domain_for_testing, status="pending")
        response = self._post(
            client, product, domain_for_testing, "baseline", _grid(grid)
        )
        assert response.status_code == 422
        assert "expected 'completed'" in response.json()["detail"]

    def test_feature_of_another_type_rejected(
        self, client, domain_for_testing, seed_feature, product
    ):
        feature = seed_feature(domain_for_testing, type="road")
        response = self._post(
            client, product, domain_for_testing, "baseline", _feature(feature)
        )
        assert response.status_code == 422
        assert "'road' feature" in response.json()["detail"]


def test_disturbance_with_season_rejected(client, domain_for_testing):
    response = client.post(
        f"/domains/{domain_for_testing['id']}/grids/fbfm40/landfire",
        json={
            "version": LANDFIRE_DISTURBANCE_RELEASES["fbfm40"]["newest"],
            "season": "SP",
            "disturbance": {"source": "feature", "feature_id": "feature-1"},
        },
    )
    assert response.status_code == 422
    assert "can't be used with `season`" in response.text
