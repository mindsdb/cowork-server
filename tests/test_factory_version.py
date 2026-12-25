"""GET /api/v1/factory/version through the real app with the bearer token on.

The route declares FactoryCaller, which on the desktop asks for a loopback
address, and is not on the auth middleware's exempt list, so a caller needs
the token too.
"""

from __future__ import annotations

import hashlib
import re

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.checkout import CheckoutRevision
from cowork.factory.schemas import (
    FACTORY_API_MARKER_MAX_CHARS,
    FACTORY_API_MARKER_PATTERN,
    FACTORY_API_MARKERS_DIR,
    FACTORY_BRANCH_MAX_CHARS,
    FACTORY_COMMIT_PATTERN,
    FactoryVersion,
    factory_api_digest,
    factory_api_markers,
    read_api_markers,
)

TOKEN = "factory-version-test-token"
BEARER = {"Authorization": f"Bearer {TOKEN}"}
PATH = "/api/v1/factory/version"

#: The markers as the folder holds them, read here without the module's reader.
MARKERS = sorted(path.stem for path in FACTORY_API_MARKERS_DIR.glob("*.md"))
DIGEST = hashlib.sha256("\n".join(MARKERS).encode("utf-8")).hexdigest()[:12]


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
    assert response.json() == {
        "factory_api_version": DIGEST,
        "factory_api_markers": MARKERS,
        "rule_cards": True,
        "autopilot_saves": True,
        "branch": "factory-m0",
        "commit": COMMIT,
    }
    assert FactoryVersion.model_validate(response.json()) == FactoryVersion(
        factory_api_version=DIGEST, factory_api_markers=MARKERS, branch="factory-m0", commit=COMMIT
    )
    assert "repository-facts" in response.json()["factory_api_markers"]
    assert "autopilot-saves" in response.json()["factory_api_markers"]
    assert "work-item-undo-until" in response.json()["factory_api_markers"]


def test_the_version_answers_null_branch_and_commit_outside_a_checkout(auth_on, monkeypatch):
    monkeypatch.setattr(
        "cowork.factory.router.read_checkout_revision", lambda: CheckoutRevision(branch=None, commit=None)
    )

    response = _client("127.0.0.1").get(PATH, headers=BEARER)

    assert response.json() == {
        "factory_api_version": DIGEST,
        "factory_api_markers": MARKERS,
        "rule_cards": True,
        "autopilot_saves": True,
        "branch": None,
        "commit": None,
    }


def test_the_version_says_autopilot_saves_with_no_card():
    """cowork's desktop says that Autopilot saves lessons and repository facts with no card only when the sidecar
    sends this field. A sidecar from before those saves sends none."""
    assert FactoryVersion().autopilot_saves is True
    with pytest.raises(ValidationError):
        FactoryVersion(autopilot_saves=False)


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


def test_every_marker_file_is_named_by_the_pattern():
    """The folder holds markers, and each file's name is one, so the module's
    reader serves them all."""
    assert MARKERS
    assert "factory-api-110" in MARKERS
    assert "api-markers" in MARKERS
    for marker in MARKERS:
        assert re.fullmatch(FACTORY_API_MARKER_PATTERN, marker), marker
        assert len(marker) <= FACTORY_API_MARKER_MAX_CHARS, marker
    assert list(factory_api_markers()) == MARKERS


def test_the_mirrored_marker_bounds_hold_their_values():
    """cowork's src/renderer/cowork/factory/factoryVersion.js mirrors both."""
    assert FACTORY_API_MARKER_PATTERN == r"^[a-z0-9]+(?:-[a-z0-9]+)*$"
    assert FACTORY_API_MARKER_MAX_CHARS == 64


def test_the_digest_is_the_sha256_of_the_sorted_markers_in_any_order():
    markers = ["factory-api-110", "api-markers", "b2"]
    expected = hashlib.sha256("api-markers\nb2\nfactory-api-110".encode("utf-8")).hexdigest()[:12]

    assert factory_api_digest(markers=markers) == expected
    assert factory_api_digest(markers=reversed(markers)) == expected
    assert factory_api_digest(markers=sorted(markers)) == expected
    assert factory_api_digest(markers=MARKERS) == DIGEST
    assert re.fullmatch(r"[0-9a-f]{12}", expected)


def test_the_reader_lists_md_files_sorted_and_skips_other_files(tmp_path):
    (tmp_path / "zeta.md").write_text("Adds zeta.")
    (tmp_path / "alpha-2.md").write_text("Adds alpha.")
    (tmp_path / "notes.txt").write_text("Not a marker.")

    assert read_api_markers(folder=tmp_path) == ("alpha-2", "zeta")


@pytest.mark.parametrize(
    "name",
    ["README", "Upper-case", "two--hyphens", "-leading", "trailing-", "under_score", "dot.ted", "a" * 65],
)
def test_the_reader_refuses_a_bad_marker_name(tmp_path, name):
    (tmp_path / "good.md").write_text("Adds good.")
    (tmp_path / f"{name}.md").write_text("Adds a bad name.")

    with pytest.raises(ValueError, match="not a valid marker name"):
        read_api_markers(folder=tmp_path)


def test_the_reader_refuses_a_folder_without_markers(tmp_path):
    (tmp_path / "notes.txt").write_text("Not a marker.")

    with pytest.raises(ValueError, match="no factory API marker"):
        read_api_markers(folder=tmp_path)
