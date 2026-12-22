"""Behaviour of the optional bearer-token auth layer.

Exercises BearerTokenMiddleware directly on a tiny app rather than create_app()
so it doesn't depend on the settings singleton. The CORS-ordering test guards
the reason the middleware is registered inner of CORS: a browser must receive
the 401, not an opaque CORS failure.
"""
from __future__ import annotations

import os
import stat

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from cowork.auth_middleware import (
    BearerTokenMiddleware,
    _read_token,
    ensure_auth_token,
    sync_auth_token,
)

TOKEN = "test-token-abc123"
ORIGIN = "http://localhost:1234"
WEBHOOK = "/api/v1/channels/slack/events"


def _client() -> TestClient:
    app = FastAPI()

    @app.get("/api/v1/health")
    def health():
        return {"ok": True}

    @app.get("/api/v1/projects/")
    def projects():
        return {"projects": []}

    @app.post(WEBHOOK)
    async def slack_webhook():
        return {"ack": True}

    # Mirror create_app's ordering: bearer added first (inner), CORS last
    # (outer) so a 401 still flows back out through CORS.
    app.add_middleware(BearerTokenMiddleware, token=TOKEN, exempt_paths={WEBHOOK})
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[ORIGIN],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return TestClient(app)


def test_missing_token_is_401():
    assert _client().get("/api/v1/projects/").status_code == 401


def test_wrong_token_is_401():
    res = _client().get("/api/v1/projects/", headers={"Authorization": "Bearer nope"})
    assert res.status_code == 401


def test_valid_token_passes():
    res = _client().get("/api/v1/projects/", headers={"Authorization": f"Bearer {TOKEN}"})
    assert res.status_code == 200


def test_health_is_exempt_without_token():
    assert _client().get("/api/v1/health").status_code == 200


def test_channel_webhook_is_exempt_without_token():
    assert _client().post(WEBHOOK).status_code == 200


def test_401_carries_cors_headers():
    # CORS is the outer layer, so even the auth 401 must include
    # Access-Control-Allow-Origin — otherwise the browser reports a CORS error
    # and the caller never sees the 401.
    res = _client().get("/api/v1/projects/", headers={"Origin": ORIGIN})
    assert res.status_code == 401
    assert res.headers.get("access-control-allow-origin") == ORIGIN


def test_options_preflight_is_allowed_without_token():
    res = _client().options(
        "/api/v1/projects/",
        headers={"Origin": ORIGIN, "Access-Control-Request-Method": "GET"},
    )
    assert res.status_code in (200, 204)
    assert res.headers.get("access-control-allow-origin") == ORIGIN


@pytest.mark.parametrize(
    "headers",
    [{}, {"Access-Control-Request-Method": "GET"}, {"Origin": ORIGIN}],
)
def test_options_that_is_no_preflight_needs_the_token(headers):
    """Only Origin and Access-Control-Request-Method together make a
    preflight, which CORS answers before this layer; any other OPTIONS is an
    ordinary request."""
    assert _client().options("/api/v1/projects/", headers=headers).status_code == 401


def test_origin_never_waives_the_token_at_this_layer():
    """Without CORS in front, a request shaped like a preflight is an ordinary
    request: Origin and Access-Control-Request-Method do not skip the token."""
    app = FastAPI()

    @app.options("/api/v1/projects/")
    def projects_options():
        return {"ok": True}

    app.add_middleware(BearerTokenMiddleware, token=TOKEN, exempt_paths=set())
    res = TestClient(app).options(
        "/api/v1/projects/",
        headers={"Origin": ORIGIN, "Access-Control-Request-Method": "GET"},
    )
    assert res.status_code == 401


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes only")
def test_generated_token_file_is_private(tmp_path):
    env = tmp_path / ".env"
    token = ensure_auth_token(env)
    assert token and _read_token(env) == token
    assert stat.S_IMODE(env.stat().st_mode) == 0o600


@pytest.mark.parametrize("empty_line", ["COWORK_AUTH_TOKEN=\n", "COWORK_AUTH_TOKEN = \t\n"], ids=["bare", "spaces"])
def test_an_empty_token_line_never_reads_the_next_line(tmp_path, empty_line):
    """An empty value is no token: the next line is never read as one, and the
    token written in its place keeps that line."""
    env = tmp_path / ".env"
    env.write_text(f"{empty_line}ANTHROPIC_API_KEY=sk-example\n", encoding="utf-8")
    assert _read_token(env) == ""

    token = ensure_auth_token(env)

    assert token and "ANTHROPIC_API_KEY" not in token
    assert _read_token(env) == token
    assert "ANTHROPIC_API_KEY=sk-example\n" in env.read_text(encoding="utf-8")


def test_sync_auth_token_mirrors_and_is_idempotent(tmp_path):
    env = tmp_path / ".env"
    sync_auth_token(env, "fixed-123")
    assert _read_token(env) == "fixed-123"
    sync_auth_token(env, "fixed-123")  # no duplicate line / no error
    assert _read_token(env) == "fixed-123"


def test_real_app_requires_the_generated_token_by_default_in_local_mode(monkeypatch, tmp_path):
    """End-to-end through create_app(), not the tiny mirror app above: proves
    the default actually reaches production wiring — conversations only
    declares AuthenticatedInOrgMode, a no-op in local mode, so this bearer
    check is the only thing guarding it once auth is on.
    """
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.delenv("COWORK_REQUIRE_AUTH", raising=False)
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    get_app_settings.cache_clear()
    try:
        from cowork.server import create_app

        # No `with`: skipping the lifespan skips boot migrations, which would
        # collide with the schema conftest already created.
        client = TestClient(create_app())
        try:
            no_token = client.get("/api/v1/conversations/")
            assert no_token.status_code == 401

            token = _read_token(tmp_path / ".env")
            assert token  # create_app() must have generated + written one

            authed = client.get(
                "/api/v1/conversations/", headers={"Authorization": f"Bearer {token}"}
            )
            assert authed.status_code == 200
        finally:
            client.close()
    finally:
        get_app_settings.cache_clear()
