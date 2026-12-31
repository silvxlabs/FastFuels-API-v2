"""
Integration tests for api/v2/resources/features/router.py

Tests the standard CRUD endpoints (GET, LIST, PATCH, DELETE).
"""

import pytest

from lib.config import DOMAINS_COLLECTION, FEATURES_COLLECTION
from tests.fixtures import make_domain_data, make_feature_data

# Each list filter alone, then all of them together.
FEATURE_FILTERS = [
    "type=road",
    "product=osm",
    "tag=list-test",
    "type=road&product=osm&tag=list-test",
]

# Fixtures


@pytest.fixture(scope="session")
def feature_in_firestore(firestore_client, test_owner_id, domain_for_testing):
    """Create a feature document directly in Firestore, yield it, then delete."""
    feature_data = make_feature_data(
        domain_id=domain_for_testing["id"],
        owner_id=test_owner_id,
        name="Test Feature for GET",
        tags=["test", "fixture"],
    )
    doc_ref = firestore_client.collection(FEATURES_COLLECTION).document(
        feature_data["id"]
    )
    doc_ref.set(feature_data)
    yield feature_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def feature_with_different_owner(firestore_client, domain_with_different_owner):
    """Create a feature owned by a different user for ownership validation tests."""
    feature_data = make_feature_data(
        domain_id=domain_with_different_owner["id"],
        owner_id="different-owner",
        name="Other User's Feature",
    )
    doc_ref = firestore_client.collection(FEATURES_COLLECTION).document(
        feature_data["id"]
    )
    doc_ref.set(feature_data)
    yield feature_data
    doc_ref.delete()


# GET /domains/{domain_id}/features/{feature_id} Tests


class TestGetFeature:
    """Test the GET /domains/{domain_id}/features/{feature_id} endpoint."""

    def route(self, domain_id):
        return f"/domains/{domain_id}/features"

    def test_get_existing_feature(
        self, client, feature_in_firestore, domain_for_testing
    ):
        feature_id = feature_in_firestore["id"]
        response = client.get(f"{self.route(domain_for_testing['id'])}/{feature_id}")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == feature_id
        assert data["name"] == "Test Feature for GET"
        assert data["tags"] == ["test", "fixture"]
        assert "source" in data
        assert "georeference" in data

    def test_get_nonexistent_feature_returns_404(self, client, domain_for_testing):
        fake_id = "00000000000000000000000000000000"
        response = client.get(f"{self.route(domain_for_testing['id'])}/{fake_id}")
        assert response.status_code == 404

    def test_get_feature_wrong_owner_returns_404(
        self, client, feature_with_different_owner, domain_with_different_owner
    ):
        feature_id = feature_with_different_owner["id"]
        response = client.get(
            f"{self.route(domain_with_different_owner['id'])}/{feature_id}"
        )
        assert response.status_code == 404


# GET /domains/-/features (Wildcard List) Tests


class TestListFeaturesWildcard:
    """Test GET /domains/-/features returns features across all domains.

    Every test lists a fresh isolated owner, never the shared owner, whose
    features accumulate from every suite run, including runs from branches
    whose feature types this API doesn't know yet.
    """

    @pytest.fixture
    def owner_with_features(self, isolated_owner):
        """An isolated owner's client and one feature in each of two domains."""
        client, owner_id, seed = isolated_owner
        features = []
        for i in range(2):
            domain = seed(
                DOMAINS_COLLECTION,
                make_domain_data(owner_id=owner_id, name=f"WC Domain {i}"),
            )
            features.append(
                seed(
                    FEATURES_COLLECTION,
                    make_feature_data(
                        domain_id=domain["id"],
                        owner_id=owner_id,
                        name=f"Feat {i}",
                        tags=["list-test"],
                    ),
                )
            )
        return client, features

    def route(self):
        return "/domains/-/features"

    def test_wildcard_returns_features_from_all_domains(self, owner_with_features):
        client, features = owner_with_features
        response = client.get(self.route())
        assert response.status_code == 200

        feature_ids = [f["id"] for f in response.json()["features"]]
        for feat in features:
            assert feat["id"] in feature_ids

    def test_wildcard_excludes_other_users_features(
        self, owner_with_features, feature_with_different_owner
    ):
        client, _ = owner_with_features
        response = client.get(self.route())
        assert response.status_code == 200

        feature_ids = [f["id"] for f in response.json()["features"]]
        assert feature_with_different_owner["id"] not in feature_ids

    @pytest.mark.parametrize("sort_by", ["created_on", "modified_on", "name"])
    @pytest.mark.parametrize("sort_order", [None, "ascending", "descending"])
    def test_wildcard_sorting_matrix_returns_200(
        self, owner_with_features, sort_by, sort_order
    ):
        """Every sort field/direction combination is served (issue #321)."""
        client, _ = owner_with_features
        url = f"{self.route()}?sort_by={sort_by}"
        if sort_order:
            url += f"&sort_order={sort_order}"
        response = client.get(url)
        assert response.status_code == 200

    @pytest.mark.parametrize("filters", FEATURE_FILTERS)
    @pytest.mark.parametrize("sort_by", ["created_on", "modified_on", "name"])
    @pytest.mark.parametrize("sort_order", ["ascending", "descending"])
    def test_wildcard_filter_and_sort(
        self, owner_with_features, filters, sort_by, sort_order
    ):
        """A filtered list can be sorted (issue #925)."""
        client, features = owner_with_features
        url = f"{self.route()}?{filters}&sort_by={sort_by}&sort_order={sort_order}"
        response = client.get(url)
        assert response.status_code == 200, response.text
        assert features[0]["id"] in [r["id"] for r in response.json()["features"]]


# GET /domains/{domain_id}/features (List) Tests


class TestListFeatures:
    """Test the GET /domains/{domain_id}/features endpoint (list all features)."""

    def route(self, domain_id):
        return f"/domains/{domain_id}/features"

    @pytest.fixture(scope="class")
    def features_for_listing(self, firestore_client, test_owner_id, domain_for_testing):
        features = []
        configs = [
            {
                "name": "Alpha Road",
                "type": "road",
                "product": "osm",
                "tags": ["list-test"],
            },
            {
                "name": "Beta Water",
                "type": "water",
                "product": "osm",
                "tags": ["list-test", "hydro"],
            },
            {
                "name": "Gamma Layer",
                "type": "layerset",
                "product": "custom",
                "tags": ["custom"],
            },
        ]

        for config in configs:
            feat_data = make_feature_data(
                domain_id=domain_for_testing["id"], owner_id=test_owner_id, **config
            )
            firestore_client.collection(FEATURES_COLLECTION).document(
                feat_data["id"]
            ).set(feat_data)
            features.append(feat_data)

        yield features

        for feat in features:
            firestore_client.collection(FEATURES_COLLECTION).document(
                feat["id"]
            ).delete()

    def test_list_returns_paginated_response(self, client, domain_for_testing):
        response = client.get(self.route(domain_for_testing["id"]))
        assert response.status_code == 200
        data = response.json()
        assert "features" in data
        assert "current_page" in data
        assert "total_items" in data

    def test_list_sorting_by_name(
        self, client, features_for_listing, domain_for_testing
    ):
        response = client.get(
            f"{self.route(domain_for_testing['id'])}?sort_by=name&sort_order=ascending"
        )
        data = response.json()
        names = [
            f["name"]
            for f in data["features"]
            if f["name"] in ["Alpha Road", "Beta Water", "Gamma Layer"]
        ]
        assert names == sorted(names)

    def test_list_sorting_by_name_descending(
        self, client, features_for_listing, domain_for_testing
    ):
        response = client.get(
            f"{self.route(domain_for_testing['id'])}?sort_by=name&sort_order=descending"
        )
        data = response.json()
        names = [
            f["name"]
            for f in data["features"]
            if f["name"] in ["Alpha Road", "Beta Water", "Gamma Layer"]
        ]
        assert names == sorted(names, reverse=True)

    @pytest.mark.parametrize("sort_by", ["created_on", "modified_on", "name"])
    @pytest.mark.parametrize("sort_order", [None, "ascending", "descending"])
    def test_list_sorting_matrix_returns_200(
        self, client, features_for_listing, domain_for_testing, sort_by, sort_order
    ):
        """Every sort field/direction combination is served (issue #321)."""
        url = f"{self.route(domain_for_testing['id'])}?sort_by={sort_by}"
        if sort_order:
            url += f"&sort_order={sort_order}"
        response = client.get(url)
        assert response.status_code == 200

    @pytest.mark.parametrize("filters", FEATURE_FILTERS)
    @pytest.mark.parametrize("sort_by", ["created_on", "modified_on", "name"])
    @pytest.mark.parametrize("sort_order", ["ascending", "descending"])
    def test_list_filter_and_sort(
        self,
        client,
        features_for_listing,
        domain_for_testing,
        filters,
        sort_by,
        sort_order,
    ):
        """A filtered list can be sorted (issue #925)."""
        # size=1000 keeps other tests' documents from pushing ours off the page.
        url = (
            f"{self.route(domain_for_testing['id'])}?{filters}"
            f"&sort_by={sort_by}&sort_order={sort_order}&size=1000"
        )
        response = client.get(url)
        assert response.status_code == 200, response.text
        ids = [r["id"] for r in response.json()["features"]]
        assert features_for_listing[0]["id"] in ids

    def test_list_filter_by_type(
        self, client, features_for_listing, domain_for_testing
    ):
        response = client.get(f"{self.route(domain_for_testing['id'])}?type=water")
        data = response.json()
        for feat in data["features"]:
            assert feat["type"] == "water"

    def test_list_filter_by_product(
        self, client, features_for_listing, domain_for_testing
    ):
        response = client.get(f"{self.route(domain_for_testing['id'])}?product=custom")
        data = response.json()
        for feat in data["features"]:
            assert feat["source"]["product"] == "custom"

    def test_list_filter_by_tag(self, client, features_for_listing, domain_for_testing):
        response = client.get(f"{self.route(domain_for_testing['id'])}?tag=list-test")
        data = response.json()
        for feat in data["features"]:
            assert "list-test" in feat["tags"]


# PATCH /domains/{domain_id}/features/{feature_id} Tests


class TestUpdateFeature:
    """Test the PATCH /domains/{domain_id}/features/{feature_id} endpoint."""

    def route(self, domain_id):
        return f"/domains/{domain_id}/features"

    @pytest.fixture(scope="class")
    def feature_for_update(self, firestore_client, test_owner_id, domain_for_testing):
        feat_data = make_feature_data(
            domain_id=domain_for_testing["id"],
            owner_id=test_owner_id,
            name="Original Name",
            tags=["original"],
        )
        doc_ref = firestore_client.collection(FEATURES_COLLECTION).document(
            feat_data["id"]
        )
        doc_ref.set(feat_data)
        yield feat_data
        doc_ref.delete()

    def test_update_name_and_tags(self, client, feature_for_update, domain_for_testing):
        feat_id = feature_for_update["id"]
        response = client.patch(
            f"{self.route(domain_for_testing['id'])}/{feat_id}",
            json={"name": "Updated Name", "tags": ["new-tag"]},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated Name"
        assert data["tags"] == ["new-tag"]

    def test_update_preserves_immutable_fields(
        self, client, feature_for_update, domain_for_testing
    ):
        feat_id = feature_for_update["id"]
        response = client.patch(
            f"{self.route(domain_for_testing['id'])}/{feat_id}",
            json={"name": "Immutable Test"},
        )
        data = response.json()
        assert data["id"] == feat_id
        assert data["domain_id"] == feature_for_update["domain_id"]
        assert data["type"] == feature_for_update["type"]


# DELETE /domains/{domain_id}/features/{feature_id} Tests


class TestDeleteFeature:
    """Test the DELETE /domains/{domain_id}/features/{feature_id} endpoint."""

    def route(self, domain_id):
        return f"/domains/{domain_id}/features"

    @pytest.fixture(scope="function")
    def feature_for_delete(self, firestore_client, test_owner_id, domain_for_testing):
        feat_data = make_feature_data(
            domain_id=domain_for_testing["id"],
            owner_id=test_owner_id,
            name="Feature to Delete",
        )
        doc_ref = firestore_client.collection(FEATURES_COLLECTION).document(
            feat_data["id"]
        )
        doc_ref.set(feat_data)
        yield feat_data
        if doc_ref.get().exists:
            doc_ref.delete()

    def test_delete_existing_feature(
        self, client, feature_for_delete, firestore_client, domain_for_testing
    ):
        feat_id = feature_for_delete["id"]
        response = client.delete(f"{self.route(domain_for_testing['id'])}/{feat_id}")

        assert response.status_code == 204
        assert response.content == b""

        # Verify feature is deleted from DB
        doc = firestore_client.collection(FEATURES_COLLECTION).document(feat_id).get()
        assert not doc.exists

    def test_delete_twice_returns_404_second_time(
        self, client, feature_for_delete, domain_for_testing
    ):
        feat_id = feature_for_delete["id"]

        response = client.delete(f"{self.route(domain_for_testing['id'])}/{feat_id}")
        assert response.status_code == 204

        response_2 = client.delete(f"{self.route(domain_for_testing['id'])}/{feat_id}")
        assert response_2.status_code == 404


class TestDomainCascadeDeleteFeatures:
    """Domain force-delete cascade-deletes child features (walle owns their GCS)."""

    route = "/domains"

    def test_domain_with_feature_children_returns_412(self, client, firestore_client):
        """Delete domain with child features without force returns 412."""
        domain_data = make_domain_data(name="Domain with feature children")
        domain_ref = firestore_client.collection(DOMAINS_COLLECTION).document(
            domain_data["id"]
        )
        domain_ref.set(domain_data)

        feat_data = make_feature_data(domain_id=domain_data["id"])
        feat_ref = firestore_client.collection(FEATURES_COLLECTION).document(
            feat_data["id"]
        )
        feat_ref.set(feat_data)

        try:
            response = client.delete(f"{self.route}/{domain_data['id']}")
            assert response.status_code == 412
            assert "child resources" in response.json()["detail"].lower()
        finally:
            feat_ref.delete()
            doc = domain_ref.get()
            if doc.exists:
                domain_ref.delete()

    def test_domain_force_delete_cascades_features(self, client, firestore_client):
        """Delete domain with force=true cascade-deletes child features."""
        domain_data = make_domain_data(name="Domain for feature cascade")
        domain_ref = firestore_client.collection(DOMAINS_COLLECTION).document(
            domain_data["id"]
        )
        domain_ref.set(domain_data)

        feat_ids = []
        for i in range(3):
            feat_data = make_feature_data(
                domain_id=domain_data["id"], name=f"Child feature {i}"
            )
            feat_ref = firestore_client.collection(FEATURES_COLLECTION).document(
                feat_data["id"]
            )
            feat_ref.set(feat_data)
            feat_ids.append(feat_data["id"])

        response = client.delete(f"{self.route}/{domain_data['id']}?force=true")
        assert response.status_code == 204
        assert not domain_ref.get().exists

        for feat_id in feat_ids:
            doc = (
                firestore_client.collection(FEATURES_COLLECTION).document(feat_id).get()
            )
            assert not doc.exists
