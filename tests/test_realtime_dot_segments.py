"""A path with . or .. segments never reaches a route, in org mode too.

Raw ASGI calls: an HTTP client would normalize the path before sending it.
"""
from __future__ import annotations

import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.server import create_app

MEMBER = [
    (b"x-user-id", b"11111111-1111-4111-8111-111111111111"),
    (b"x-organization-id", b"22222222-2222-4222-8222-222222222222"),
]


async def _status(app, path: str) -> int:
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
        "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "",
        "query_string": b"", "headers": [(b"host", b"testserver"), *MEMBER],
        "client": ("127.0.0.1", 50000), "server": ("testserver", 80),
    }
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


@pytest.fixture
def org_app(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    yield create_app()
    get_app_settings.cache_clear()


@pytest.mark.parametrize("path", ["/api/v1/projects/x/files/../../../ws", "/api/v1/x/./ws", "/api/v1/nope/../ws"])
async def test_org_mode_refuses_dot_segments(org_app, path):
    assert await _status(org_app, path) == 400


async def test_a_plain_path_is_not_refused(org_app):
    assert await _status(org_app, "/api/v1/projects") != 400
