"""GET /api/v1/factory/version through the real app with the bearer token on.

The route declares LoopbackDesktopOnly and is not on the auth middleware's
exempt list, so a caller needs both the token and a loopback address.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.checkout import CheckoutRevision
from cowork.factory.schemas import (
    FACTORY_API_VERSION,
    FACTORY_BRANCH_MAX_CHARS,
    FACTORY_COMMIT_PATTERN,
    FactoryVersion,
)

TOKEN = "factory-version-test-token"
BEARER = {"Authorization": f"Bearer {TOKEN}"}
PATH = "/api/v1/factory/version"


@pytest.fixture
def auth_on(monkeypatch, tmp_path):
    """A desktop deployment that requires the bearer token. COWORK_HOME points
    at the test's folder because create_app mirrors the token into its .env."""
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def _client(peer: str) -> TestClient:
    from cowork.server import create_app

    # No context manager: entering one runs the lifespan, which migrates the DB
    # the conftest already built from the models.
    return TestClient(create_app(), client=(peer, 40000))


COMMIT = "3f9c2e1" + "0" * 33


@pytest.fixture
def checkout(monkeypatch):
    """The sidecar runs from a factory-m0 checkout at COMMIT."""
    monkeypatch.setattr(
        "cowork.factory.router.read_checkout_revision",
        lambda: CheckoutRevision(branch="factory-m0", commit=COMMIT),
    )


def test_the_version_answers_with_the_token(auth_on, checkout):
    response = _client("127.0.0.1").get(PATH, headers=BEARER)

    assert response.status_code == 200
    assert response.json() == {"factory_api_version": FACTORY_API_VERSION, "rule_cards": True, "branch": "factory-m0", "commit": COMMIT}
    assert FactoryVersion.model_validate(response.json()) == FactoryVersion(
        factory_api_version=FACTORY_API_VERSION, branch="factory-m0", commit=COMMIT
    )


def test_the_version_answers_null_branch_and_commit_outside_a_checkout(auth_on, monkeypatch):
    monkeypatch.setattr(
        "cowork.factory.router.read_checkout_revision", lambda: CheckoutRevision(branch=None, commit=None)
    )

    response = _client("127.0.0.1").get(PATH, headers=BEARER)

    assert response.json() == {"factory_api_version": FACTORY_API_VERSION, "rule_cards": True, "branch": None, "commit": None}


def test_the_version_refuses_a_caller_without_the_token(auth_on):
    response = _client("127.0.0.1").get(PATH)

    assert response.status_code == 401


def test_the_version_refuses_a_caller_that_is_not_loopback(auth_on):
    response = _client("10.1.2.3").get(PATH, headers=BEARER)

    assert response.status_code == 403


def test_the_mirrored_branch_and_commit_bounds_hold_their_values():
    """cowork's src/renderer/cowork/factory/factoryVersion.js mirrors
    both, and FactoryVersion states them."""
    assert FACTORY_BRANCH_MAX_CHARS == 255
    assert FACTORY_COMMIT_PATTERN == r"^[0-9a-f]{40}$"
    assert FactoryVersion(branch="b" * 255, commit=COMMIT).branch == "b" * 255
    with pytest.raises(ValidationError):
        FactoryVersion(branch="b" * 256)
    for commit in (COMMIT.upper(), COMMIT[:-1], COMMIT + "0", COMMIT + "\n"):
        with pytest.raises(ValidationError):
            FactoryVersion(commit=commit)
