"""DNS-rebound requests are refused before any handler when token auth is off.

A rebound page reaches the loopback server under the attacker's hostname and
the browser sends that name as Host, with no Origin (the page is same-origin
after rebinding) or with the attacker's origin. Everything here goes through
create_app() so the real middleware registration is what is under test.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from cowork.auth_middleware import _read_token
from cowork.common.settings.app_settings import get_app_settings
from cowork.host_middleware import RebindingHostMiddleware

FOREIGN_HOST = "rebind.attacker-controlled.example:26866"
ATTACKER_ORIGIN = f"http://{FOREIGN_HOST}"

# One route per kind of data a rebound page must not reach: secrets,
# conversations, project files, settings mutation, and response creation.
SENSITIVE_REQUESTS = [
    ("GET", "/api/v1/settings/reveal-key/openai", None),
    ("GET", "/api/v1/settings/raw", None),
    ("GET", "/api/v1/connectors/oauth/google/credentials", None),
    ("GET", "/api/v1/conversations/", None),
    ("GET", "/api/v1/conversations/conv_1/items", None),
    ("GET", "/api/v1/projects/", None),
    ("GET", "/api/v1/projects/general/files", None),
    ("PUT", "/api/v1/projects/general/files/notes.txt", {"content": "pwned"}),
    ("PUT", "/api/v1/settings/openai_api_key", {"value": "sk-attacker"}),
    ("POST", "/api/v1/responses/", {"input": "hi", "model": "x"}),
]


AUTH_OFF = {"COWORK_REQUIRE_AUTH": "false"}
# A pre-token desktop build: loopback host, no owner, auth never set.
LEGACY_DESKTOP = {"COWORK_REQUIRE_AUTH": None, "COWORK_SERVER_HOST": "127.0.0.1", "COWORK_SERVER_OWNER": None}


def _app(monkeypatch, tmp_path, **env):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    get_app_settings.cache_clear()
    from cowork.server import create_app

    return create_app()


@pytest.fixture(autouse=True)
def _fresh_settings():
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def auth_off(monkeypatch, tmp_path):
    return _app(monkeypatch, tmp_path, **AUTH_OFF)


@pytest.fixture(scope="module")
def refusing_apps(tmp_path_factory):
    """One app per configuration, shared by the cases whose request the host check refuses.

    RebindingHostMiddleware is the outermost layer and answers a foreign Host
    with its own 403 before any other middleware or handler runs, so those
    requests change nothing a later case could see. Each app is built under its
    own environment, which is restored once it exists.
    """
    apps = {}
    for name, env in (("auth_off", AUTH_OFF), ("legacy_desktop", LEGACY_DESKTOP)):
        with pytest.MonkeyPatch.context() as monkeypatch:
            apps[name] = _app(monkeypatch, tmp_path_factory.mktemp(name), **env)
            if name == "legacy_desktop":
                assert get_app_settings().require_auth is False
        get_app_settings.cache_clear()
    return apps


def _send(client, method, path, body, **headers):
    return client.request(method, path, json=body, headers=headers)


@pytest.mark.parametrize("app_fixture", ["auth_off", "legacy_desktop"])
@pytest.mark.parametrize("origin", [None, ATTACKER_ORIGIN])
@pytest.mark.parametrize(("method", "path", "body"), SENSITIVE_REQUESTS)
def test_foreign_host_is_refused_on_every_sensitive_route(refusing_apps, app_fixture, origin, method, path, body):
    client = TestClient(refusing_apps[app_fixture], client=("127.0.0.1", 50000))
    headers = {"host": FOREIGN_HOST}
    if origin:
        headers["origin"] = origin

    resp = _send(client, method, path, body, **headers)

    assert resp.status_code == 403
    assert resp.json() == {"detail": "untrusted host"}


def test_foreign_host_never_reaches_the_agent(auth_off):
    client = TestClient(auth_off, client=("127.0.0.1", 50000))
    body = {"input": "hi", "model": "x"}
    with patch("cowork.handlers.responses.ResponsesHandler") as handler:
        handler.return_value.handle = AsyncMock(return_value={})
        refused = client.post("/api/v1/responses/", json=body, headers={"host": FOREIGN_HOST})
        assert refused.status_code == 403
        assert handler.call_count == 0

        # Same request from the desktop reaches the handler, so the patch target is live.
        client.post("/api/v1/responses/", json=body, headers={"host": "127.0.0.1:26866"})
        assert handler.call_count == 1


def test_foreign_host_changes_no_setting(auth_off, isolated_settings_database):
    # The settings list masks keys, so it can't show an overwrite; watch the write itself.
    from cowork.api.v1.endpoints import settings as settings_endpoints

    client = TestClient(auth_off, client=("127.0.0.1", 50000))
    url = "/api/v1/settings/openai_api_key"
    with patch.object(
        settings_endpoints, "unit_setting_service", wraps=settings_endpoints.unit_setting_service
    ) as service:
        resp = client.put(url, json={"value": "sk-attacker"}, headers={"host": FOREIGN_HOST})

        assert resp.status_code == 403
        assert resp.json() == {"detail": "untrusted host"}
        assert service.call_count == 0

        # Same write from the desktop reaches the service, so the patch target is live.
        local = {"host": "127.0.0.1:26866"}
        try:
            assert client.put(url, json={"value": "sk-local"}, headers=local).status_code == 200
            assert service.call_count == 1
        finally:
            # The write lands in the suite's shared database as a global row,
            # which every org reads; leave none behind.
            assert client.delete(url, headers=local).status_code == 200


def test_foreign_host_writes_no_project_file(auth_off):
    client = TestClient(auth_off, client=("127.0.0.1", 50000))
    local = {"host": "127.0.0.1:26866"}
    projects = client.get("/api/v1/projects/", headers=local).json()
    target = Path(next(p["path"] for p in projects if p["name"] == "general")) / "rebound-check.txt"
    url = "/api/v1/projects/general/files/rebound-check.txt"

    resp = client.put(url, json={"content": "pwned"}, headers={"host": FOREIGN_HOST})

    assert resp.status_code == 403
    assert not target.exists()

    # The same write from the desktop lands, so the path checked above is the real one.
    try:
        assert client.put(url, json={"content": "ok"}, headers=local).status_code == 200
        assert target.read_text() == "ok"
    finally:
        target.unlink(missing_ok=True)


@pytest.mark.parametrize(
    "host",
    [
        "localhost:26866",
        "LOCALHOST:26866",
        "localhost",
        "127.0.0.1:26866",
        "127.0.0.1:9999",
        "[::1]:26866",
        "192.168.1.10:26866",
        "10.0.0.5",
    ],
)
def test_local_names_and_ip_addresses_are_accepted(auth_off, host):
    client = TestClient(auth_off, client=("127.0.0.1", 50000))
    assert client.get("/api/v1/conversations/", headers={"host": host}).status_code == 200


def test_desktop_request_without_origin_is_accepted(auth_off):
    client = TestClient(auth_off, base_url="http://127.0.0.1:26866")
    assert client.get("/api/v1/conversations/").status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "evil.local",
        "app.localhost",
        "localhost.attacker.example",
        "127.0.0.1.nip.io",
        "2130706433",
        "[::1",
        "cowork:9010",
    ],
)
def test_names_a_page_can_be_served_from_are_refused(auth_off, host):
    client = TestClient(auth_off, client=("127.0.0.1", 50000))
    assert client.get("/api/v1/conversations/", headers={"host": host}).status_code == 403


def test_configured_hostnames_are_accepted(monkeypatch, tmp_path):
    app = _app(
        monkeypatch,
        tmp_path,
        COWORK_REQUIRE_AUTH="false",
        COWORK_ALLOWED_HOSTS='["cowork.example.com", "Tunnel.Example:8443"]',
    )
    client = TestClient(app)

    for host in ("cowork.example.com", "cowork.example.com:443", "tunnel.example"):
        assert client.get("/api/v1/conversations/", headers={"host": host}).status_code == 200
    assert client.get("/api/v1/conversations/", headers={"host": "other.example.com"}).status_code == 403


def test_configured_hostnames_accept_a_plain_list(monkeypatch, tmp_path):
    app = _app(
        monkeypatch,
        tmp_path,
        COWORK_REQUIRE_AUTH="false",
        COWORK_ALLOWED_HOSTS="my-tunnel.example, cowork:9010",
    )
    client = TestClient(app)

    for host in ("my-tunnel.example", "cowork:9010"):
        assert client.get("/api/v1/conversations/", headers={"host": host}).status_code == 200


def test_public_base_url_host_is_accepted(monkeypatch, tmp_path):
    app = _app(
        monkeypatch,
        tmp_path,
        COWORK_REQUIRE_AUTH="false",
        COWORK_PUBLIC_BASE_URL="https://abc.ngrok.app",
    )
    client = TestClient(app)

    assert client.get("/api/v1/conversations/", headers={"host": "abc.ngrok.app"}).status_code == 200
    assert client.get("/api/v1/conversations/", headers={"host": "ngrok.app"}).status_code == 403


def test_ipv6_public_base_url_trusts_no_extra_name(monkeypatch, tmp_path):
    app = _app(
        monkeypatch,
        tmp_path,
        COWORK_REQUIRE_AUTH="false",
        COWORK_PUBLIC_BASE_URL="https://[2001:db8::1]:8443",
    )
    client = TestClient(app)

    assert client.get("/api/v1/conversations/", headers={"host": "[2001:db8::1]:8443"}).status_code == 200
    assert client.get("/api/v1/conversations/", headers={"host": "2001"}).status_code == 403


# "straße".casefold() is "strasse", a different domain than the xn--strae-oqa a browser sends.
def test_unicode_allowed_host_refuses_to_start(monkeypatch, tmp_path):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_ALLOWED_HOSTS", "straße.example")
    get_app_settings.cache_clear()
    with pytest.raises(ValueError, match="xn--"):
        get_app_settings()


def test_unicode_public_url_host_refuses_to_start_with_the_host_check(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="xn--"):
        _app(monkeypatch, tmp_path, COWORK_REQUIRE_AUTH="false", COWORK_PUBLIC_BASE_URL="https://straße.example")


@pytest.mark.parametrize(
    "env",
    [
        {"COWORK_TENANCY_MODE": "org", "COWORK_PUBLIC_BASE_URL": "https://portal.example/café"},
        {"COWORK_TENANCY_MODE": "org", "COWORK_PUBLIC_BASE_URL": "https://straße.example"},
        {"COWORK_REQUIRE_AUTH": "true", "COWORK_PUBLIC_BASE_URL": "https://straße.example"},
        {"COWORK_REQUIRE_AUTH": "false", "COWORK_PUBLIC_BASE_URL": "https://portal.example/café"},
    ],
)
def test_public_url_starts_when_its_host_is_ascii_or_unchecked(monkeypatch, tmp_path, env):
    app = _app(monkeypatch, tmp_path, **env)

    assert get_app_settings().public_base_url == env["COWORK_PUBLIC_BASE_URL"]
    if env.get("COWORK_REQUIRE_AUTH") == "false":
        client = TestClient(app)
        assert client.get("/api/v1/conversations/", headers={"host": "portal.example"}).status_code == 200


def test_ascii_spelling_of_a_unicode_host_is_accepted(monkeypatch, tmp_path):
    app = _app(monkeypatch, tmp_path, COWORK_REQUIRE_AUTH="false", COWORK_ALLOWED_HOSTS="xn--strae-oqa.example")
    client = TestClient(app)

    assert client.get("/api/v1/conversations/", headers={"host": "xn--strae-oqa.example"}).status_code == 200
    assert client.get("/api/v1/conversations/", headers={"host": "strasse.example"}).status_code == 403


def test_forwarded_host_does_not_override_host(auth_off):
    client = TestClient(auth_off, client=("127.0.0.1", 50000))
    resp = client.get(
        "/api/v1/conversations/",
        headers={"host": FOREIGN_HOST, "x-forwarded-host": "localhost", "x-forwarded-for": "127.0.0.1"},
    )
    assert resp.status_code == 403


def test_forwarded_host_does_not_override_host_behind_the_image_proxy_stack(monkeypatch, tmp_path):
    """The image runs uvicorn with ProxyHeadersMiddleware(trusted_hosts="*"),
    so a LAN peer's forwarded headers are trusted for client and scheme. That
    middleware never reads X-Forwarded-Host, but this proves the Host check
    still sees the real Host once wrapped in the actual stack, not only on a
    bare client where nothing could have rewritten it anyway."""
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    app = _app(monkeypatch, tmp_path, COWORK_REQUIRE_AUTH="false")
    client = TestClient(
        ProxyHeadersMiddleware(app, trusted_hosts="*"),
        base_url=f"http://{FOREIGN_HOST}",
        client=("10.0.0.5", 40000),
    )

    resp = client.get(
        "/api/v1/conversations/",
        headers={"x-forwarded-host": "localhost", "x-forwarded-for": "127.0.0.1"},
    )

    assert resp.status_code == 403
    assert resp.json() == {"detail": "untrusted host"}


@pytest.mark.parametrize(("method", "path", "body"), SENSITIVE_REQUESTS)
def test_a_lan_bound_server_with_auth_off_still_refuses_a_foreign_host(monkeypatch, tmp_path, method, path, body):
    """A self-host deployment bound to a LAN address, not just loopback, with
    auth off: the Host check is the only boundary left on that socket, and a
    foreign Host must still be refused, same as on loopback."""
    app = _app(monkeypatch, tmp_path, COWORK_REQUIRE_AUTH="false")
    client = TestClient(app, client=("192.168.1.20", 50000), base_url="http://192.168.1.5:26866")

    resp = _send(client, method, path, body, host=FOREIGN_HOST)

    assert resp.status_code == 403
    assert resp.json() == {"detail": "untrusted host"}


def test_token_auth_is_the_boundary_when_on(monkeypatch, tmp_path):
    app = _app(monkeypatch, tmp_path, COWORK_REQUIRE_AUTH="true")
    client = TestClient(app, client=("127.0.0.1", 50000))
    token = _read_token(tmp_path / ".env")

    assert client.get("/api/v1/conversations/", headers={"host": FOREIGN_HOST}).status_code == 401
    authorized = {"host": FOREIGN_HOST, "authorization": f"Bearer {token}"}
    assert client.get("/api/v1/conversations/", headers=authorized).status_code == 200


@pytest.mark.parametrize(("method", "path", "body"), SENSITIVE_REQUESTS)
def test_non_loopback_sensitive_requests_still_need_the_token(monkeypatch, tmp_path, method, path, body):
    app = _app(monkeypatch, tmp_path, COWORK_REQUIRE_AUTH="true")
    client = TestClient(app, client=("192.168.1.20", 50000), base_url="http://192.168.1.5:26866")

    assert _send(client, method, path, body).status_code == 401


def test_org_mode_has_no_host_check(monkeypatch, tmp_path):
    app = _app(monkeypatch, tmp_path, COWORK_TENANCY_MODE="org")
    client = TestClient(app)
    assert client.get("/api/v1/health/", headers={"host": "cowork.mindshub.ai"}).status_code == 200


def _tiny_app(exempt=()):
    app = FastAPI()

    @app.post("/hook")
    def hook():
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_text("hi")
        await websocket.close()

    app.add_middleware(RebindingHostMiddleware, exempt_paths=set(exempt))
    return app


def test_signed_webhook_paths_skip_the_check():
    assert TestClient(_tiny_app()).post("/hook", headers={"host": FOREIGN_HOST}).status_code == 403
    assert TestClient(_tiny_app({"/hook"})).post("/hook", headers={"host": FOREIGN_HOST}).status_code == 200


def test_websocket_with_foreign_host_is_closed():
    client = TestClient(_tiny_app(), base_url="http://127.0.0.1")
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_text() == "hi"
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"host": FOREIGN_HOST}):
            pass
