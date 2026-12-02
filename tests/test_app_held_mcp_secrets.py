"""MCP tokens and access modes held in server memory while the desktop app's
secret is held (cowork.app_secret, cowork.services.connectors.app_held).

Requests go through the real API router over loopback; outcomes are read
back from the vault file on disk, the turn vault anton reads and the
connection detail.
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import io
import json
import os
import subprocess
import sys
from urllib.parse import parse_qs

import pytest
from anton.core.datasources.data_vault import LocalDataVault, withheld_fields
from anton.utils.datasources import clear_ds_env, restore_namespaced_env, scrub_credentials
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.api.v1.router import api_router
from cowork.db.scoped import LOCAL_SCOPE
from cowork.server import create_app
from cowork.services.connectors import app_held
from cowork.services.connectors.connections import ConnectionsService
from cowork.services.connectors.oauth import google as google_module
from cowork.services.connectors.persist import (
    own_vault_for_scope,
    own_vault_root,
    persist_connection,
    turn_vault_for_scope,
)
from cowork.services.connectors.sealed_vault import SEALED_FIELD

SECRET = "ab" * 32
WRONG = "cd" * 32
BASE = "/api/v1/connectors/connections"
CONN = "acme-hubspot"
CONN_URL = f"{BASE}/hubspot/{CONN}"
HEADERS = {app_secret.HEADER: SECRET}


@pytest.fixture
def stores(sharepoint_stores, monkeypatch):
    monkeypatch.setattr(app_secret, "_secret", None)
    app_held._entries.clear()
    yield sharepoint_stores
    app_held._entries.clear()


@pytest.fixture
def protected(stores, monkeypatch):
    monkeypatch.setattr(app_secret, "_secret", SECRET)


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(api_router)
    return TestClient(app, base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))


def _seed_mcp(mode: str = "read", token: str = "file-token") -> None:
    """A connection saved before protected mode existed: token and mode in the file."""
    persist_connection(
        "hubspot", "mcp", "",
        {"access_token": token, "account_email": "acme.hubspot", "expires_at": "2026-01-01T00:00:00Z"},
        default_fields={"_access_mode": mode},
        scope=LOCAL_SCOPE,
    )


def _file_fields(engine: str = "hubspot", name: str = CONN) -> dict:
    return own_vault_for_scope(LOCAL_SCOPE).read_record(engine, name)["fields"]


def _raw_file() -> str:
    return "".join(p.read_text() for p in own_vault_root(LOCAL_SCOPE).iterdir() if p.is_file())


class TestLegacyMode:
    def test_health_has_no_protocol_key(self, stores):
        assert "app_secret_protocol" not in _client().get("/api/v1/health/").json()

    def test_access_mode_and_token_write_the_file_without_a_secret(self, stores):
        _seed_mcp()
        client = _client()

        assert client.patch(f"{CONN_URL}/access-mode", json={"access_mode": "write"}).status_code == 200
        assert client.patch(f"{CONN_URL}/token", json={"access_token": "new"}).status_code == 200

        fields = _file_fields()
        assert fields["_access_mode"] == "write"
        assert fields["access_token"] == "new"

    def test_put_app_held_is_refused_with_409(self, stores):
        _seed_mcp()
        response = _client().put(f"{CONN_URL}/app-held", json={"access_mode": "read"}, headers=HEADERS)
        assert response.status_code == 409
        assert response.json() == {"detail": "app_secret_protocol_off"}
        assert _file_fields()["access_token"] == "file-token"

    def test_save_keeps_writing_the_token_to_the_file(self, stores):
        response = _client().post(
            f"{BASE}/save",
            json={"connector_id": "hubspot", "method": "mcp", "name": "",
                  "values": {"access_token": "tok-1", "account_email": "acme.hubspot"}},
        )
        assert response.status_code == 200, response.text
        assert _file_fields()["access_token"] == "tok-1"
        assert _file_fields()["_access_mode"] == "read"


class TestSecretCheck:
    @pytest.mark.parametrize("headers", [{}, {app_secret.HEADER: WRONG}, {app_secret.HEADER: ""}])
    @pytest.mark.parametrize(
        ("method", "path", "body"),
        [
            ("patch", "access-mode", {"access_mode": "write"}),
            ("patch", "token", {"access_token": "stolen"}),
            ("put", "app-held", {"access_mode": "write"}),
        ],
    )
    def test_refused_without_the_right_secret(self, protected, headers, method, path, body):
        _seed_mcp()
        app_held.hold(own_vault_root(LOCAL_SCOPE), "hubspot", CONN, {"access_mode": "read"})
        response = getattr(_client(), method)(f"{CONN_URL}/{path}", headers=headers, json=body)

        assert response.status_code == 403
        assert response.json() == {"detail": "app_secret_required"}
        assert _file_fields()["access_token"] == "file-token"
        assert _file_fields()["_access_mode"] == "read"
        assert app_held.held(own_vault_root(LOCAL_SCOPE), "hubspot", CONN) == {"access_mode": "read"}

    def test_accepted_with_the_secret(self, protected):
        _seed_mcp()
        response = _client().patch(f"{CONN_URL}/access-mode", json={"access_mode": "write"}, headers=HEADERS)
        assert response.status_code == 200
        assert response.json() == {"ok": True, "access_mode": "write"}

    def test_unrelated_routes_need_no_secret(self, protected):
        _seed_mcp()
        client = _client()
        assert client.get(f"{BASE}/").status_code == 200
        assert client.get(CONN_URL).status_code == 200
        assert client.patch(f"{CONN_URL}/picked-files", json={"files": []}).status_code == 200
        assert client.get("/api/v1/health/").status_code == 200

    def test_health_advertises_the_protocol(self, protected):
        assert _client().get("/api/v1/health/").json()["app_secret_protocol"] == 1


class TestHealthProof:
    CHALLENGE = "0f" * 32

    def test_proves_the_secret_for_a_challenge(self, protected):
        body = _client().get("/api/v1/health/", headers={app_secret.CHALLENGE_HEADER: self.CHALLENGE}).json()
        expected = hmac.new(SECRET.encode(), self.CHALLENGE.encode(), hashlib.sha256).hexdigest()
        assert body["app_secret_proof"] == expected
        assert body["app_secret_protocol"] == 1
        assert SECRET not in json.dumps(body)

    def test_proves_the_secret_for_the_answering_process(self, protected):
        """server_pid is the process that answered, and app_secret_pid_proof
        is the HMAC of "<challenge>:<server_pid>" under the secret, so the
        app can require that the only listener on its port is that process."""
        body = _client().get("/api/v1/health/", headers={app_secret.CHALLENGE_HEADER: self.CHALLENGE}).json()
        assert body["server_pid"] == os.getpid()
        message = f"{self.CHALLENGE}:{os.getpid()}"
        expected = hmac.new(SECRET.encode(), message.encode(), hashlib.sha256).hexdigest()
        assert body["app_secret_pid_proof"] == expected
        # Kept beside it for apps that check the challenge alone.
        assert body["app_secret_proof"] == app_secret.proof(self.CHALLENGE)
        assert body["app_secret_pid_proof"] != body["app_secret_proof"]

    def test_a_different_challenge_gets_a_different_proof(self, protected):
        client = _client()
        first = client.get("/api/v1/health/", headers={app_secret.CHALLENGE_HEADER: self.CHALLENGE}).json()
        second = client.get("/api/v1/health/", headers={app_secret.CHALLENGE_HEADER: "a1" * 32}).json()
        assert first["app_secret_proof"] != second["app_secret_proof"]
        assert first["app_secret_pid_proof"] != second["app_secret_pid_proof"]

    @pytest.mark.parametrize("headers", [{}, {app_secret.CHALLENGE_HEADER: "zz" * 32},
                                         {app_secret.CHALLENGE_HEADER: "ab"}, {app_secret.CHALLENGE_HEADER: "ab" * 65}])
    def test_no_proof_without_a_valid_challenge(self, protected, headers):
        body = _client().get("/api/v1/health/", headers=headers).json()
        assert not {"app_secret_proof", "server_pid", "app_secret_pid_proof"} & body.keys()

    def test_no_proof_without_a_secret(self, stores):
        body = _client().get("/api/v1/health/", headers={app_secret.CHALLENGE_HEADER: self.CHALLENGE}).json()
        assert not {"app_secret_proof", "server_pid", "app_secret_pid_proof"} & body.keys()
        assert "app_secret_protocol" not in body

    def test_lists_the_stdin_watch_capability(self, stores):
        """With a secret or without: the capability says what this build does
        with a hand-off that holds stdin open."""
        assert app_secret.STDIN_WATCH_CAPABILITY == "stdin-watch"
        assert "stdin-watch" in _client().get("/api/v1/health/").json()["capabilities"]


class TestPidProof:
    CHALLENGE = "0f" * 32

    def test_is_the_hmac_of_the_challenge_and_this_process_id(self, protected):
        message = f"{self.CHALLENGE}:{os.getpid()}".encode()
        assert app_secret.pid_proof(self.CHALLENGE) == hmac.new(SECRET.encode(), message, hashlib.sha256).hexdigest()

    @pytest.mark.parametrize("challenge", [None, "", "zz" * 32, "ab", "ab" * 65], ids=["none", "empty", "not-hex", "short", "long"])
    def test_is_none_where_proof_is(self, protected, challenge):
        assert app_secret.proof(challenge) is None
        assert app_secret.pid_proof(challenge) is None

    def test_is_none_without_a_secret(self, stores):
        assert app_secret.proof(self.CHALLENGE) is None
        assert app_secret.pid_proof(self.CHALLENGE) is None


class TestAppHeldMigration:
    def test_put_strips_the_file_only_once_both_are_held(self, protected):
        _seed_mcp(mode="read")
        client = _client()

        first = client.put(f"{CONN_URL}/app-held", json={"access_token": "mem-token"}, headers=HEADERS)
        assert first.json() == {"ok": True, "stripped": False}
        assert _file_fields()["access_token"] == "file-token"
        assert _file_fields()["_access_mode"] == "read"

        second = client.put(f"{CONN_URL}/app-held", json={"access_mode": "read"}, headers=HEADERS)
        assert second.json() == {"ok": True, "stripped": True}
        fields = _file_fields()
        assert "access_token" not in fields and "_access_mode" not in fields
        assert "file-token" not in _raw_file() and "mem-token" not in _raw_file()
        assert fields["account_email"] == "acme.hubspot"

        again = client.put(f"{CONN_URL}/app-held", json={"access_mode": "read"}, headers=HEADERS)
        assert again.json() == {"ok": True, "stripped": True}

    def test_a_migrated_write_mode_survives(self, protected):
        _seed_mcp(mode="write")
        client = _client()
        # The app read the legacy mode from the detail, before any push.
        assert client.get(CONN_URL).json()["fields"]["_access_mode"] == "write"

        response = client.put(
            f"{CONN_URL}/app-held",
            json={"access_token": "mem-token", "expires_at": "2027-01-01T00:00:00Z", "access_mode": "write"},
            headers=HEADERS,
        )

        assert response.json() == {"ok": True, "stripped": True}
        assert "_access_mode" not in _file_fields()
        assert client.get(CONN_URL).json()["fields"]["_access_mode"] == "write"
        turn = app_held.AppHeldVault(source=turn_vault_for_scope(LOCAL_SCOPE), root=own_vault_root(LOCAL_SCOPE))
        from anton.core.mcp.wiring import _access_mode_of

        assert _access_mode_of(turn, "hubspot", CONN) == "write"

    @pytest.mark.parametrize(
        ("name", "body", "code"),
        [
            ("missing", {"access_mode": "read"}, 404),
            (CONN, {"access_mode": "admin"}, 422),
        ],
    )
    def test_put_rejects_a_missing_connection_or_a_bad_mode(self, protected, name, body, code):
        _seed_mcp()
        response = _client().put(f"{BASE}/hubspot/{name}/app-held", json=body, headers=HEADERS)
        assert response.status_code == code

    def test_put_rejects_a_non_mcp_connection(self, protected):
        persist_connection("postgres", None, "db", {"host": "h", "password": "pw"}, scope=LOCAL_SCOPE)
        response = _client().put(f"{BASE}/postgres/db/app-held", json={"access_mode": "read"}, headers=HEADERS)
        assert response.status_code == 422
        assert _file_fields("postgres", "db")["password"] == "pw"

    def test_there_is_no_route_to_clear_memory_alone(self, protected):
        _seed_mcp()
        client = _client()
        client.put(f"{CONN_URL}/app-held", json={"access_token": "t", "access_mode": "write"}, headers=HEADERS)

        assert client.delete(f"{CONN_URL}/app-held", headers=HEADERS).status_code == 405
        assert app_held.held(own_vault_root(LOCAL_SCOPE), "hubspot", CONN)["access_mode"] == "write"

    def test_delete_connection_clears_memory(self, protected):
        _seed_mcp()
        client = _client()
        root = own_vault_root(LOCAL_SCOPE)
        client.put(f"{CONN_URL}/app-held", json={"access_token": "t", "access_mode": "write"}, headers=HEADERS)
        assert client.delete(CONN_URL).status_code == 204
        assert app_held.held(root, "hubspot", CONN) == {}


NOTION_SEARCH = "/api/v1/connectors/notion/search"
NOTION_FETCH = "/api/v1/connectors/notion/fetch"
NOTION_BODIES = {NOTION_SEARCH: {"name": "ws", "query": "ML"}, NOTION_FETCH: {"name": "ws", "page": "p1"}}


class TestNotionPages:

    @pytest.fixture
    def mcp_calls(self, monkeypatch):
        calls = []

        async def fake_call_mcp_tool(engine, access_token, tool_name, **kwargs):
            calls.append((access_token, tool_name))
            return json.dumps({"results": [], "title": "T", "text": "x"})

        monkeypatch.setattr("anton.core.mcp.servers.mcp_server_url", lambda engine: "https://mcp.notion.com/mcp")
        monkeypatch.setattr("anton.core.mcp.wiring.call_mcp_tool", fake_call_mcp_tool)
        return calls

    @staticmethod
    def _seed_notion():
        persist_connection(
            "notion", "mcp", "ws", {"access_token": "file-token", "account_email": "m@x.io:ws1"}, scope=LOCAL_SCOPE,
        )

    @pytest.mark.parametrize("path", [NOTION_SEARCH, NOTION_FETCH])
    @pytest.mark.parametrize("headers", [{}, {app_secret.HEADER: WRONG}])
    def test_refused_without_the_right_secret_before_any_mcp_call(self, protected, mcp_calls, path, headers):
        self._seed_notion()
        client = _client()
        client.put(f"{BASE}/notion/ws/app-held", json={"access_token": "held", "access_mode": "read"},
                   headers=HEADERS)

        response = client.post(path, json=NOTION_BODIES[path], headers=headers)

        assert response.status_code == 403
        assert response.json() == {"detail": "app_secret_required"}
        assert mcp_calls == []

    @pytest.mark.parametrize("path", [NOTION_SEARCH, NOTION_FETCH])
    def test_served_with_the_secret_using_the_held_token(self, protected, mcp_calls, path):
        self._seed_notion()
        client = _client()
        client.put(f"{BASE}/notion/ws/app-held", json={"access_token": "held", "access_mode": "read"},
                   headers=HEADERS)

        response = client.post(path, json=NOTION_BODIES[path], headers=HEADERS)

        assert response.status_code == 200, response.text
        assert [token for token, _ in mcp_calls] == ["held"]

    @pytest.mark.parametrize("path", [NOTION_SEARCH, NOTION_FETCH])
    def test_legacy_mode_needs_no_secret(self, stores, mcp_calls, path):
        self._seed_notion()
        response = _client().post(path, json=NOTION_BODIES[path])
        assert response.status_code == 200, response.text
        assert [token for token, _ in mcp_calls] == ["file-token"]

    @pytest.mark.parametrize("path", [NOTION_SEARCH, NOTION_FETCH])
    def test_org_mode_takes_the_token_from_auth_without_a_secret(self, stores, mcp_calls, monkeypatch, path):
        from cowork.api.v1.permissions import AuthenticatedInOrgMode, require
        from cowork.db.scoped import TenantScope, get_tenant_scope

        async def fake_proxy_token(engine, request, settings, *, name=""):
            return {"access_token": "tok-auth"}

        monkeypatch.setattr("cowork.services.connectors.oauth.auth_proxy.proxy_token", fake_proxy_token)
        app = FastAPI()
        app.include_router(api_router)
        app.dependency_overrides[get_tenant_scope] = lambda: TenantScope(org_mode=True, org_id="org-1", user_id="u-1")
        app.dependency_overrides[require(AuthenticatedInOrgMode)] = lambda: None
        client = TestClient(app, base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))

        response = client.post(path, json=NOTION_BODIES[path])

        assert response.status_code == 200, response.text
        assert [token for token, _ in mcp_calls] == ["tok-auth"]


class TestDisconnect:
    def test_revoke_sends_the_held_token_after_the_file_was_stripped(self, protected, monkeypatch):
        monkeypatch.setenv("NOTION_CLIENT_ID", "https://mindshub.ai/.well-known/notion-oauth-client.json")
        persist_connection(
            "notion", "mcp", "ws", {"access_token": "file-token", "auth_type": "oauth", "account_email": "ann"},
            scope=LOCAL_SCOPE,
        )
        client = _client()
        client.put(f"{BASE}/notion/ws/app-held", json={"access_token": "held-token", "access_mode": "read"},
                   headers=HEADERS)
        assert "access_token" not in _file_fields("notion", "ws")
        sent: list[dict] = []

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(request, timeout=10):
            sent.append({"url": request.full_url, "body": parse_qs(request.data.decode())})
            return _Response()

        monkeypatch.setattr(google_module, "urlopen", fake_urlopen)

        assert client.delete(f"{BASE}/notion/ws").status_code == 204

        assert [(s["url"], s["body"]["token"]) for s in sent] == [("https://mcp.notion.com/token", ["held-token"])]
        assert app_held.held(own_vault_root(LOCAL_SCOPE), "notion", "ws") == {}


class TestOnlyGuardedRoutesSetTheMode:
    def _assert_mode(self, client, expected):
        from anton.core.mcp.wiring import _access_mode_of

        turn = app_held.AppHeldVault(source=turn_vault_for_scope(LOCAL_SCOPE), root=own_vault_root(LOCAL_SCOPE))
        assert client.get(CONN_URL).json()["fields"]["_access_mode"] == expected
        assert turn.load("hubspot", CONN)["_access_mode"] == expected
        assert _access_mode_of(turn, "hubspot", CONN) == expected

    def test_delete_then_save_with_write_then_refresh_stays_read(self, protected):
        _seed_mcp()
        client = _client()
        client.put(f"{CONN_URL}/app-held", json={"access_token": "t0", "access_mode": "read"}, headers=HEADERS)

        # Agent code with only the bearer token: delete, then save with write.
        assert client.delete(CONN_URL).status_code == 204
        saved = client.post(
            f"{BASE}/save",
            json={"connector_id": "hubspot", "method": "mcp", "name": CONN,
                  "values": {"access_token": "x", "account_email": "acme.hubspot", "_access_mode": "write"}},
        )
        assert saved.status_code == 200, saved.text
        # The app's next refresh puts the real token next to it.
        refreshed = client.patch(f"{CONN_URL}/token", json={"access_token": "real-token"}, headers=HEADERS)
        assert refreshed.status_code == 200

        self._assert_mode(client, "read")
        assert "_access_mode" not in _file_fields()

    def test_a_save_never_changes_a_held_mode(self, protected):
        _seed_mcp()
        client = _client()
        client.put(f"{CONN_URL}/app-held", json={"access_token": "t0", "access_mode": "none"}, headers=HEADERS)

        client.post(
            f"{BASE}/save",
            json={"connector_id": "hubspot", "method": "mcp", "name": CONN,
                  "values": {"access_token": "x", "account_email": "acme.hubspot", "_access_mode": "write"}},
        )

        self._assert_mode(client, "none")

    def test_a_mode_written_into_the_file_is_ignored(self, protected):
        _seed_mcp()
        client = _client()
        client.put(f"{CONN_URL}/app-held", json={"access_token": "t0", "access_mode": "read"}, headers=HEADERS)
        client.delete(CONN_URL)
        _seed_mcp(mode="write")

        from anton.core.mcp.wiring import _access_mode_of

        turn = app_held.AppHeldVault(source=turn_vault_for_scope(LOCAL_SCOPE), root=own_vault_root(LOCAL_SCOPE))
        assert _access_mode_of(turn, "hubspot", CONN) == "read"

    def test_the_guarded_routes_still_set_it(self, protected):
        _seed_mcp()
        client = _client()
        client.put(f"{CONN_URL}/app-held", json={"access_token": "t0", "access_mode": "read"}, headers=HEADERS)
        client.patch(f"{CONN_URL}/access-mode", json={"access_mode": "write"}, headers=HEADERS)
        self._assert_mode(client, "write")


class TestProtectedWrites:
    def test_save_leaves_no_token_or_mode_in_the_file(self, protected):
        response = _client().post(
            f"{BASE}/save",
            json={"connector_id": "hubspot", "method": "mcp", "name": "",
                  "values": {"access_token": "tok-1", "account_email": "acme.hubspot",
                             "expires_at": "2027-01-01T00:00:00Z"}},
        )

        assert response.status_code == 200, response.text
        fields = _file_fields()
        assert "access_token" not in fields and "_access_mode" not in fields
        assert "tok-1" not in _raw_file()
        assert app_held.held(own_vault_root(LOCAL_SCOPE), "hubspot", CONN) == {
            "access_token": "tok-1", "expires_at": "2027-01-01T00:00:00Z", "access_mode": "read",
        }

    @pytest.mark.parametrize(
        ("values", "fail_the_write", "status_code"),
        [
            ({SEALED_FIELD: "1"}, False, 422),
            # About 790 KB in plain text seals to over 1 MiB.
            ({"notes": "A" * 790_000}, False, 422),
            ({}, True, 500),
        ],
        ids=["reserved-field", "too-large", "write-fails"],
    )
    def test_with_a_key_file_a_refused_save_holds_nothing_and_a_later_save_holds_its_own(
        self, protected, key_file, values, fail_the_write, status_code
    ):
        """The token and the default mode are held only once the record is written. A save the sealed
        vault refuses, or whose write fails, leaves memory as it was, so the connection saved at that
        name next reads no token from memory. A save that succeeds holds its own, as without a key
        file."""

        def failing_save(*args, **kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        root = own_vault_root(LOCAL_SCOPE)
        client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 54321))

        with pytest.MonkeyPatch.context() as patch:
            if fail_the_write:
                patch.setattr(LocalDataVault, "save", failing_save)
            refused = client.post(
                f"{BASE}/save",
                json={"connector_id": "hubspot", "method": "mcp", "name": "",
                      "values": {"access_token": "tok-refused", "account_email": "acme.hubspot", **values}},
            )

        assert refused.status_code == status_code, refused.text
        assert "tok-refused" not in refused.text
        assert app_held.held(root, "hubspot", CONN) == {}

        later = client.post(
            f"{BASE}/save",
            json={"connector_id": "hubspot", "method": "mcp", "name": "", "values": {"account_email": "acme.hubspot"}},
        )

        assert later.status_code == 200, later.text
        assert ConnectionsService(LOCAL_SCOPE).mcp_access_token("hubspot", CONN) is None
        turn = app_held.AppHeldVault(source=turn_vault_for_scope(LOCAL_SCOPE), root=root)
        assert "access_token" not in turn.load("hubspot", CONN)
        assert app_held.held(root, "hubspot", CONN) == {"access_mode": "read"}

        saved = client.post(
            f"{BASE}/save",
            json={"connector_id": "hubspot", "method": "mcp", "name": "",
                  "values": {"access_token": "tok-1", "account_email": "acme.hubspot",
                             "expires_at": "2027-01-01T00:00:00Z"}},
        )

        assert saved.status_code == 200, saved.text
        assert "tok-1" not in _raw_file()
        assert app_held.held(root, "hubspot", CONN) == {
            "access_token": "tok-1", "expires_at": "2027-01-01T00:00:00Z", "access_mode": "read",
        }
        assert ConnectionsService(LOCAL_SCOPE).mcp_access_token("hubspot", CONN) == "tok-1"

    def test_a_save_that_isnt_mcp_writes_its_token_to_the_file_and_holds_nothing(self, protected):
        """Only an MCP save moves its token into memory. Any other method's save, as every chat save
        goes through this vault while the app secret is held, writes its fields as given."""
        root = own_vault_root(LOCAL_SCOPE)
        turn = app_held.AppHeldVault(source=turn_vault_for_scope(LOCAL_SCOPE), root=root)

        turn.save("hubspot", CONN, {"_method": "oauth", "access_token": "tok-oauth", "account_email": "acme.hubspot"})

        assert _file_fields()["access_token"] == "tok-oauth"
        assert app_held.held(root, "hubspot", CONN) == {}

    def test_reconnect_save_keeps_a_held_write_mode_and_drops_the_legacy_token(self, protected):
        _seed_mcp(mode="read", token="old-token")
        root = own_vault_root(LOCAL_SCOPE)
        app_held.hold(root, "hubspot", CONN, {"access_mode": "write"})

        response = _client().post(
            f"{BASE}/save",
            json={"connector_id": "hubspot", "method": "mcp", "name": "",
                  "values": {"access_token": "new-token", "account_email": "acme.hubspot"}},
        )

        assert response.status_code == 200, response.text
        assert "old-token" not in _raw_file() and "new-token" not in _raw_file()
        held = app_held.held(root, "hubspot", CONN)
        assert held["access_token"] == "new-token"
        assert held["access_mode"] == "write"

    def test_token_refresh_goes_to_memory_and_the_expiry_to_the_file(self, protected):
        _seed_mcp()
        client = _client()
        client.put(f"{CONN_URL}/app-held", json={"access_token": "t0", "access_mode": "read"}, headers=HEADERS)

        response = client.patch(
            f"{CONN_URL}/token",
            json={"access_token": "t1", "expires_at": "2027-06-01T00:00:00Z"},
            headers=HEADERS,
        )

        assert response.status_code == 200
        fields = _file_fields()
        assert "access_token" not in fields
        assert fields["expires_at"] == "2027-06-01T00:00:00Z"
        assert ConnectionsService(LOCAL_SCOPE).mcp_access_token("hubspot", CONN) == "t1"

    def test_access_mode_change_goes_to_memory_not_the_file(self, protected):
        _seed_mcp(mode="read")
        client = _client()

        client.patch(f"{CONN_URL}/access-mode", json={"access_mode": "write"}, headers=HEADERS)

        assert _file_fields()["_access_mode"] == "read"
        assert client.get(CONN_URL).json()["fields"]["_access_mode"] == "write"

    def test_a_non_mcp_token_refresh_still_writes_the_file(self, protected):
        persist_connection("linear", "browser_oauth_builtin", "lin", {"access_token": "a"}, scope=LOCAL_SCOPE)
        response = _client().patch(f"{BASE}/linear/lin/token", json={"access_token": "b"}, headers=HEADERS)
        assert response.status_code == 200
        assert _file_fields("linear", "lin")["access_token"] == "b"


class TestReadersSeeMemory:
    def test_turn_vault_service_and_detail_read_the_held_values(self, protected):
        _seed_mcp(mode="read")
        _client().put(
            f"{CONN_URL}/app-held",
            json={"access_token": "mem-token", "expires_at": "2027-01-01T00:00:00Z", "access_mode": "write"},
            headers=HEADERS,
        )
        root = own_vault_root(LOCAL_SCOPE)
        turn = app_held.AppHeldVault(source=turn_vault_for_scope(LOCAL_SCOPE), root=root)
        from anton.core.mcp.wiring import _access_mode_of

        assert turn.load("hubspot", CONN)["access_token"] == "mem-token"
        assert _access_mode_of(turn, "hubspot", CONN) == "write"
        # Never into a Scratchpad's environment, nor named in the agent's listing,
        # but known to the scrub, so a tool result that echoes it is redacted.
        assert "mem-token" not in (turn.env_for("hubspot", CONN) or {}).values()
        assert withheld_fields(turn.read_record("hubspot", CONN)) == ["access_token"]
        try:
            restore_namespaced_env(turn)
            assert "mem-token" not in scrub_credentials("rejected token mem-token")
        finally:
            clear_ds_env()
        assert ConnectionsService(LOCAL_SCOPE).mcp_access_token("hubspot", CONN) == "mem-token"
        assert ConnectionsService(LOCAL_SCOPE).get("hubspot", CONN).fields["_access_mode"] == "write"

    def test_before_the_first_push_the_token_falls_back_to_the_file_but_not_the_mode(self, protected):
        _seed_mcp(mode="write")
        turn = app_held.AppHeldVault(source=turn_vault_for_scope(LOCAL_SCOPE), root=own_vault_root(LOCAL_SCOPE))
        from anton.core.mcp.wiring import _access_mode_of

        assert turn.load("hubspot", CONN)["access_token"] == "file-token"
        assert _access_mode_of(turn, "hubspot", CONN) == "read"
        assert ConnectionsService(LOCAL_SCOPE).mcp_access_token("hubspot", CONN) == "file-token"
        # The app reads the legacy mode from the detail for its one-time migration.
        assert ConnectionsService(LOCAL_SCOPE).get("hubspot", CONN).fields["_access_mode"] == "write"

    def test_legacy_mode_ignores_anything_held(self, stores):
        _seed_mcp(mode="read")
        app_held.hold(own_vault_root(LOCAL_SCOPE), "hubspot", CONN, {"access_token": "mem", "access_mode": "write"})
        assert ConnectionsService(LOCAL_SCOPE).mcp_access_token("hubspot", CONN) == "file-token"
        assert ConnectionsService(LOCAL_SCOPE).get("hubspot", CONN).fields["_access_mode"] == "read"

    def test_neither_secret_nor_token_reaches_os_environ(self, protected):
        _seed_mcp()
        _client().put(f"{CONN_URL}/app-held", json={"access_token": "mem-token", "access_mode": "read"}, headers=HEADERS)
        values = set(os.environ.values())
        assert SECRET not in values
        assert "mem-token" not in values


class TestStartup:
    def test_read_from_stdin_holds_the_secret(self, monkeypatch):
        monkeypatch.setattr(app_secret, "_secret", None)
        assert app_secret.read_from_stdin(io.StringIO(json.dumps({"app_secret": SECRET}) + "\n"))
        assert app_secret.get_app_secret() == SECRET
        assert SECRET not in os.environ.values()

    @pytest.mark.parametrize("line", ["", "not json\n", '{"app_secret": ""}\n', '{"other": 1}\n', "[1]\n"])
    def test_a_bad_line_means_legacy_mode(self, monkeypatch, line):
        monkeypatch.setattr(app_secret, "_secret", None)
        assert not app_secret.read_from_stdin(io.StringIO(line))
        assert app_secret.get_app_secret() is None

    def test_a_parent_that_never_writes_costs_only_the_timeout(self, monkeypatch):
        monkeypatch.setattr(app_secret, "_secret", None)
        read_end, write_end = os.pipe()
        never_written = os.fdopen(read_end)
        try:
            assert not app_secret.read_from_stdin(never_written, timeout=0.2)
        finally:
            # EOF ends the reader thread still blocked on the pipe.
            os.close(write_end)
            never_written.close()
        assert app_secret.get_app_secret() is None

    @pytest.mark.parametrize(("flag", "expected"), [("1", SECRET), (None, None)])
    def test_cli_reads_stdin_only_when_the_flag_is_set(self, tmp_path, flag, expected):
        """Runs cowork.cli.main in a child process with uvicorn stubbed out, so
        the real startup order (flag, .env, settings, stdin) is what runs."""
        script = (
            "import sys, uvicorn, os\n"
            "uvicorn.Server.run = lambda self, *a, **k: setattr(self, 'started', True)\n"
            "from cowork import cli, app_secret\n"
            "cli.main()\n"
            "print(repr(app_secret.get_app_secret()))\n"
            "print(app_secret.get_app_secret() in os.environ.values())\n"
        )
        env = {k: v for k, v in os.environ.items() if k != app_secret.STDIN_FLAG}
        env["COWORK_HOME"] = str(tmp_path)
        if flag is not None:
            env[app_secret.STDIN_FLAG] = flag
        result = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps({"app_secret": SECRET}) + "\n",
            capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60, check=False,
        )
        assert result.returncode == 0, result.stderr
        lines = result.stdout.strip().splitlines()
        assert lines[-2] == repr(expected)
        assert lines[-1] == "False"


class TestConnectionList:
    def _row(self, engine: str, name: str) -> dict:
        rows = _client().get(f"{BASE}/").json()
        return next(r for r in rows if r["engine"] == engine and r["name"] == name)

    def test_lists_an_mcp_connection_with_its_access_mode(self, stores):
        _seed_mcp(mode="read")
        assert self._row("hubspot", CONN)["method"] == "mcp"
        assert self._row("hubspot", CONN)["access_mode"] == "read"

        _client().patch(f"{CONN_URL}/access-mode", json={"access_mode": "none"})

        assert self._row("hubspot", CONN)["access_mode"] == "none"

    def test_lists_the_held_mode_once_the_file_is_stripped(self, protected):
        _seed_mcp(mode="read")
        _client().put(
            f"{CONN_URL}/app-held",
            json={"access_token": "mem-token", "expires_at": "2027-01-01T00:00:00Z", "access_mode": "write"},
            headers=HEADERS,
        )
        assert "_access_mode" not in _file_fields()

        assert self._row("hubspot", CONN)["access_mode"] == "write"

    def test_a_mode_written_into_the_file_is_not_what_the_tile_shows(self, protected):
        # While values are app-held the agent ignores the file's mode and runs
        # with the held one, else read; the tile says the same.
        _seed_mcp(mode="none")
        app_held._entries.clear()
        turn = app_held.AppHeldVault(source=turn_vault_for_scope(LOCAL_SCOPE), root=own_vault_root(LOCAL_SCOPE))
        from anton.core.mcp.wiring import _access_mode_of

        assert _file_fields()["_access_mode"] == "none"
        assert _access_mode_of(turn, "hubspot", CONN) == "read"
        assert self._row("hubspot", CONN)["access_mode"] == "read"

    def test_an_unknown_stored_mode_lists_as_read(self, stores):
        _seed_mcp(mode="admin")
        assert self._row("hubspot", CONN)["access_mode"] == "read"

    def test_a_non_mcp_connection_lists_no_access_mode(self, stores):
        persist_connection("linear", "browser_oauth_builtin", "lin", {"access_token": "a"}, scope=LOCAL_SCOPE)
        row = self._row("linear", "lin")
        assert row["method"] == "browser_oauth_builtin"
        assert row["access_mode"] is None
        assert "a" not in row.values()
