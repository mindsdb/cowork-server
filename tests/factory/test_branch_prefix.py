"""The branch prefix: filled once from GitHub's login, set and cleared by the person."""

import pytest
from fastapi.testclient import TestClient
from sqlmodel import SQLModel

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.factory import branch_prefix
from cowork.factory.branch_prefix import first_github_connection
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.models.setting import Setting
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN
from tests.factory.branch_fakes import GitHub, connection

PATH = "/api/v1/factory/branch-prefix"


@pytest.fixture
def github(monkeypatch) -> GitHub:
    fake = GitHub()
    monkeypatch.setattr(branch_prefix, "DeveloperIntegrationService", fake.service)
    return fake


@pytest.fixture
def client(factory_home, monkeypatch, handoff_held):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("FACTORY_BRANCH_PREFIX", raising=False)
    get_app_settings.cache_clear()
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri), tables=[Setting.__table__])
    test_client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    test_client.headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        yield test_client
    finally:
        test_client.close()


def stored(factory_home) -> list[tuple]:
    return factory_home.rows(sql="SELECT value FROM settings WHERE key = 'factory_branch_prefix'")


def test_the_first_read_fills_the_login_once_never_the_email(client, github, factory_home):
    assert client.get(PATH).json() == {"branch_prefix": "jdoe"}
    assert client.get(PATH).json() == {"branch_prefix": "jdoe"}
    assert github.calls == ["Bearer work-token"]
    assert stored(factory_home) == [("jdoe",)]


def test_no_github_connection_leaves_the_prefix_empty(client, github, factory_home):
    github.connections = [connection("tracker", created_at="2026-01-01T00:00:00+00:00", engine="linear")]
    assert client.get(PATH).json() == {"branch_prefix": None}
    assert (github.calls, stored(factory_home)) == ([], [])


def test_a_failed_call_leaves_it_empty_and_a_later_read_fills_it(client, github, factory_home):
    github.down = True
    response = client.get(PATH)
    assert (response.status_code, response.json()) == (200, {"branch_prefix": None})
    assert stored(factory_home) == []
    github.down = False
    assert client.get(PATH).json() == {"branch_prefix": "jdoe"}


def test_a_cleared_prefix_is_never_filled_again(client, github, factory_home):
    response = client.put(PATH, headers={app_secret.WINDOW_PROOF_HEADER: PROOF}, json={"branch_prefix": ""})
    assert (response.status_code, response.json()) == (200, {"branch_prefix": ""})
    assert client.get(PATH).json() == {"branch_prefix": ""}
    assert github.calls == []
    assert stored(factory_home) == [("",)]


@pytest.mark.parametrize("saved", ["", "alex"])
def test_a_prefix_saved_while_github_answers_is_kept(client, github, factory_home, saved):
    def save():
        response = client.put(PATH, headers={app_secret.WINDOW_PROOF_HEADER: PROOF}, json={"branch_prefix": saved})
        assert response.status_code == 200

    github.meanwhile = save
    assert client.get(PATH).json() == {"branch_prefix": saved}
    assert github.calls == ["Bearer work-token"]
    assert stored(factory_home) == [(saved,)]


def test_a_typed_prefix_is_trimmed_and_an_invalid_one_refused(client, github, factory_home):
    proof = {app_secret.WINDOW_PROOF_HEADER: PROOF}
    saved = client.put(PATH, headers=proof, json={"branch_prefix": " /alex/ "})
    assert (saved.status_code, saved.json()) == (200, {"branch_prefix": "alex"})
    for invalid in ("bad..prefix", "has space", "x.lock", "a" * 251):
        refused = client.put(PATH, headers=proof, json={"branch_prefix": invalid})
        assert (refused.status_code, refused.json()) == (422, {"error": "invalid_branch_prefix"})
    assert client.get(PATH).json() == {"branch_prefix": "alex"}
    assert github.calls == []


def test_setting_the_prefix_takes_the_windows_proof(client, github, factory_home):
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "12" * 32}):
        refused = client.put(PATH, headers=headers, json={"branch_prefix": "mallory"})
        assert (refused.status_code, refused.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    assert stored(factory_home) == []


def test_the_first_connection_is_the_earliest_then_by_name_skipping_a_reconnect():
    connections = [
        connection("zeta", created_at="2026-01-01T00:00:00+00:00", status="needs_reconnect"),
        connection("beta", created_at="2026-01-02T00:00:00+00:00"),
        connection("alpha", created_at="2026-01-02T00:00:00+00:00"),
        connection("undated", created_at=None),
        connection("tracker", created_at="2025-01-01T00:00:00+00:00", engine="linear"),
    ]
    assert first_github_connection(connections).name == "alpha"
    assert first_github_connection([connections[0], connections[3]]).name == "undated"
    assert first_github_connection([connections[0]]) is None
