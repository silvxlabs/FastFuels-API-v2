"""
Pytest configuration for API tests.

Provides shared fixtures:
- test_owner_id: Lazy lookup of owner from pre-seeded test key in Firestore
- client: HTTP client for API requests; skips worker dispatch (see below)
- firestore_client: Firestore client for direct database operations
- domain_for_testing: A domain owned by test-owner for tests that need a domain
- domain_with_different_owner: A domain owned by different-owner for ownership tests

Leaked ``test-``-prefixed resources are reclaimed nightly by walle (by id
prefix, with an age guard), so there is no pre-run owner sweep here. A broad
``owner_id ==`` delete with no age guard raced concurrent suites (#353); the
suite tolerates accumulation (list assertions use ``>=`` / membership).

The shared clients send ``SKIP_DISPATCH_HEADER``, so creates return and persist
as usual but queue no worker task (#680). Tests that need a job to run use a
client without it (``tests/e2e`` overrides ``client``).
"""

import io
import logging
import os
import threading
from uuid import uuid4

import pytest
from api.auth import hash_api_key
from api.dependencies import API_PREFIX
from api.logs import configure_logging
from api.tasks import SKIP_DISPATCH_HEADER
from google.cloud import firestore
from httpx import Client, Response

from lib.config import (
    APPLICATIONS_COLLECTION,
    DOMAINS_COLLECTION,
    KEYS_COLLECTION,
)
from lib.testing import SHARED_TEST_DOMAINS_DIR
from tests import fixtures
from tests.fixtures import (
    load_domain_from_file,
    make_application_data,
    make_domain_data,
    make_key_data,
)

# TEST_API_URL is the service root; every route lives under API_PREFIX.
TEST_URL = os.getenv("TEST_API_URL", "http://127.0.0.1:8080").rstrip("/") + API_PREFIX
TEST_API_KEY = os.environ.get("TEST_API_KEY", "")
SKIP_DISPATCH = {SKIP_DISPATCH_HEADER: "1"}


def skip_on_source_unavailable(response: Response) -> None:
    """Skip, not fail, a test whose request hit an outside-source outage.

    A 503 ``SOURCE_UNAVAILABLE`` (#831) means USGS or LANDFIRE did not respond:
    their outage, not an API bug. Installed as a response hook on the shared
    clients, so every router test that calls an outside source skips with the
    source's own message.
    """
    if response.status_code != 503:
        return
    response.read()
    try:
        detail = response.json().get("detail")
    except ValueError:
        return
    if isinstance(detail, dict) and detail.get("code") == "SOURCE_UNAVAILABLE":
        pytest.skip(
            f"Outside source {detail['source']} unavailable: {detail['message']}"
        )


SOURCE_HOOKS = {"response": [skip_on_source_unavailable]}


@pytest.fixture
def structured_logs(monkeypatch):
    """Add the API's log handler to the root logger for one test.

    Returns the buffer that the handler writes to instead of stderr.
    """
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", list(root.handlers))
    configure_logging()
    stream = io.StringIO()
    root.handlers[-1].setStream(stream)
    return stream


@pytest.fixture(scope="session")
def test_owner_id():
    """Resolve the test owner from the pre-seeded key in Firestore."""
    key_hash = hash_api_key(TEST_API_KEY)
    doc = firestore.Client().collection(KEYS_COLLECTION).document(key_hash).get()
    if not doc.exists:
        raise RuntimeError("TEST_API_KEY is not valid.")
    owner_id = doc.to_dict()["owner_id"]
    fixtures.DEFAULT_OWNER_ID = owner_id
    return owner_id


@pytest.fixture(scope="session")
def client(test_owner_id):
    """Session-scoped HTTP client for API tests.

    Depends on ``test_owner_id`` so ``fixtures.DEFAULT_OWNER_ID`` is populated
    before any test seeds data through the shared client.
    """
    headers = {"API-KEY": TEST_API_KEY, **SKIP_DISPATCH}
    with Client(
        base_url=TEST_URL, headers=headers, timeout=30.0, event_hooks=SOURCE_HOOKS
    ) as client:
        yield client


@pytest.fixture(autouse=True, scope="session")
def _warmup_api(client):
    """Fire a warmup request to absorb Cloud Run cold start while unit tests run."""
    thread = threading.Thread(
        target=lambda: client.get("/openapi.json", timeout=120.0),
        daemon=True,
    )
    print("Warming up API")
    thread.start()
    yield
    thread.join(timeout=0)


@pytest.fixture(scope="session")
def firestore_client():
    """Session-scoped Firestore client for direct database operations."""
    return firestore.Client()


@pytest.fixture
def isolated_owner(firestore_client):
    """A fresh owner (standard quota) with its own API key and HTTP client.

    Owner-wide list/count assertions (``GET /domains``, ``/applications``,
    ``/keys``) must run against an owner whose only resources are the ones the
    test seeds — never the shared owner, whose accumulated test data buries a
    seeded resource past the first page between walle sweeps. Yields
    ``(client, owner_id, seed)``; ``seed(collection, doc)`` writes and tracks a
    doc, and every tracked doc plus the key is removed on teardown.
    """
    owner_id = f"test-{uuid4().hex}"
    key = make_key_data(owner_id=owner_id, scopes=["read", "write"])
    secret = key.pop("_test_secret")
    firestore_client.collection(KEYS_COLLECTION).document(key["id"]).set(key)
    tracked = [(KEYS_COLLECTION, key["id"])]

    def seed(collection: str, doc: dict) -> dict:
        firestore_client.collection(collection).document(doc["id"]).set(doc)
        tracked.append((collection, doc["id"]))
        return doc

    headers = {"API-KEY": secret, **SKIP_DISPATCH}
    with Client(
        base_url=TEST_URL, headers=headers, timeout=30.0, event_hooks=SOURCE_HOOKS
    ) as c:
        yield c, owner_id, seed

    for collection, doc_id in tracked:
        firestore_client.collection(collection).document(doc_id).delete()


@pytest.fixture(scope="session")
def domain_for_testing(firestore_client, test_owner_id):
    """A domain owned by test-owner, available for any test that needs a domain."""
    domain_data = make_domain_data(name="Shared Test Domain")
    doc_ref = firestore_client.collection(DOMAINS_COLLECTION).document(
        domain_data["id"]
    )
    doc_ref.set(domain_data)
    yield domain_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def domain_with_different_owner(firestore_client):
    """A domain owned by different-owner for ownership validation tests."""
    domain_data = make_domain_data(
        owner_id="different-owner",
        name="Other User's Domain",
    )
    doc_ref = firestore_client.collection(DOMAINS_COLLECTION).document(
        domain_data["id"]
    )
    doc_ref.set(domain_data)
    yield domain_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def second_domain(firestore_client, test_owner_id):
    """An extra domain owned by test-owner, for tests that need multiple domains."""
    domain_data = make_domain_data(name="Extra Domain for Testing")
    doc_ref = firestore_client.collection(DOMAINS_COLLECTION).document(
        domain_data["id"]
    )
    doc_ref.set(domain_data)
    yield domain_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def blackfoot_domain(firestore_client, test_owner_id):
    """The Blackfoot example domain (EPSG:32612), owned by test-owner."""
    domain_data = load_domain_from_file(
        SHARED_TEST_DOMAINS_DIR / "blackfoot.json",
        owner_id=test_owner_id,
    )
    doc_ref = firestore_client.collection(DOMAINS_COLLECTION).document(
        domain_data["id"]
    )
    doc_ref.set(domain_data)
    yield domain_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def lfps_covered_domain(firestore_client, test_owner_id):
    """A domain with known LANDFIRE Product Service SW coverage (Kingman, AZ)."""
    domain_data = load_domain_from_file(
        SHARED_TEST_DOMAINS_DIR / "threedep_ept_seam.json",
        owner_id=test_owner_id,
    )
    doc_ref = firestore_client.collection(DOMAINS_COLLECTION).document(
        domain_data["id"]
    )
    doc_ref.set(domain_data)
    yield domain_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def application_for_testing(firestore_client, test_owner_id):
    """An application owned by test-owner, available for any test that needs one."""
    app_data = make_application_data(name="Shared Test Application")
    doc_ref = firestore_client.collection(APPLICATIONS_COLLECTION).document(
        app_data["id"]
    )
    doc_ref.set(app_data)
    yield app_data
    doc_ref.delete()


@pytest.fixture(scope="session")
def application_with_different_owner(firestore_client):
    """An application owned by different-owner for ownership validation tests."""
    app_data = make_application_data(
        owner_id="different-owner",
        name="Other User's Application",
    )
    doc_ref = firestore_client.collection(APPLICATIONS_COLLECTION).document(
        app_data["id"]
    )
    doc_ref.set(app_data)
    yield app_data
    doc_ref.delete()
