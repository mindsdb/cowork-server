"""What the fullstack preview proxy (cowork.services.preview_proxy) forwards
to an artifact's backend.

On the desktop, desktop main puts the window's bearer token on the preview
frame's requests to this server. The backend runs the agent's code, so the
proxy forwards none of the app's own credentials to it: not the bearer token,
not the window proof and not the app secret.

Every secret here is a fixed fake value.
"""
from __future__ import annotations

import httpx
import pytest
from starlette.requests import Request
from starlette.responses import StreamingResponse

from cowork import app_secret
from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import artifacts, preview_proxy

TOKEN = "preview-proxy-headers-token"


@pytest.fixture
def backend(tmp_path, monkeypatch):
    """A stub backend behind a mounted preview. Returns the requests it got."""
    received: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(preview_proxy, "_org_mode", lambda: False)
    monkeypatch.setattr(
        preview_proxy, "get_proxy_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer))
    )
    root = tmp_path / "artifact_root"
    root.mkdir()
    (root / "metadata.json").write_text('{"port": 4242}', encoding="utf-8")
    monkeypatch.setitem(artifacts._PREVIEW_MOUNTS, TOKEN, root)
    # The mount sits outside every project here; the scope check has its own
    # tests (tests/test_personal_partition_artifacts.py).
    monkeypatch.setattr(
        preview_proxy, "preview_mount_for", lambda token, *, scope: artifacts._PREVIEW_MOUNTS.get(token)
    )
    return received


def _request(*, headers: dict[str, str]) -> Request:
    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": f"/api/v1/artifacts/proxy/{TOKEN}/api/data",
            "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
            "query_string": b"",
        },
        receive,
    )


async def test_the_backend_gets_none_of_the_apps_credentials(backend):
    request = _request(headers={
        "Authorization": "Bearer " + "cd" * 32,
        app_secret.WINDOW_PROOF_HEADER: "ef" * 32,
        app_secret.HEADER: "ab" * 32,
        "X-Artifact-Header": "kept",
        "Accept": "application/json",
    })

    response = await preview_proxy.proxy_artifact_request(TOKEN, "api/data", request, scope=LOCAL_SCOPE)

    assert response.status_code == 200
    [forwarded] = backend
    assert str(forwarded.url) == "http://127.0.0.1:4242/api/data"
    assert "authorization" not in forwarded.headers
    assert app_secret.WINDOW_PROOF_HEADER not in forwarded.headers
    assert app_secret.HEADER not in forwarded.headers
    # An ordinary header still reaches the backend, as does the rewritten host.
    assert forwarded.headers["x-artifact-header"] == "kept"
    assert forwarded.headers["accept"] == "application/json"
    assert forwarded.headers["host"] == "127.0.0.1:4242"


#: What a backend may answer that the proxy must not pass on to the frame.
DROPPED = {
    "Service-Worker-Allowed": "/",
    "Clear-Site-Data": '"cache", "executionContexts"',
}


#: A login that sets two cookies at once, as Django's does.
COOKIES = ["csrftoken=a; Path=/", "sessionid=b; Path=/; HttpOnly"]


@pytest.fixture
def answering_with_dropped_headers(monkeypatch, backend):
    """The stub backend answers HTML at the root and JSON elsewhere, each
    with the headers the proxy drops and the ones it keeps."""

    def answer(request: httpx.Request) -> httpx.Response:
        headers = [*DROPPED.items(), *(("Set-Cookie", cookie) for cookie in COOKIES), ("X-Backend-Header", "kept")]
        if request.url.path == "/":
            return httpx.Response(200, html="<html><head></head><body>app</body></html>", headers=headers)
        return httpx.Response(200, json={"ok": True}, headers=headers)

    monkeypatch.setattr(
        preview_proxy, "get_proxy_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer))
    )


@pytest.mark.parametrize("rel_path", ["", "api/data"], ids=["root-html", "streamed"])
async def test_the_frame_gets_none_of_the_backends_origin_wide_headers(answering_with_dropped_headers, rel_path):
    request = _request(headers={"Accept": "*/*"})

    response = await preview_proxy.proxy_artifact_request(TOKEN, rel_path, request, scope=LOCAL_SCOPE)

    assert response.status_code == 200
    assert isinstance(response, StreamingResponse) is (rel_path != "")
    for name in DROPPED:
        assert name.lower() not in response.headers
    assert response.headers["x-backend-header"] == "kept"
    # Cookie sessions of a fullstack app keep working, each cookie in its own header.
    assert response.headers.getlist("set-cookie") == COOKIES


@pytest.mark.parametrize("location", ["http://127.0.0.1:4242/api/items/?a=1", None], ids=["own-address", "referer"])
async def test_a_redirect_to_the_backends_own_address_stays_on_the_api_ports_route(monkeypatch, backend, location):
    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(307, headers={"Location": location or request.headers["referer"]})

    monkeypatch.setattr(
        preview_proxy, "get_proxy_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer))
    )

    page = f"/api/v1/artifacts/proxy/{TOKEN}/api/items/?a=1"
    request = _request(headers={"Referer": f"http://127.0.0.1:26866{page}"})
    response = await preview_proxy.proxy_artifact_request(TOKEN, "api/items", request, scope=LOCAL_SCOPE)

    assert response.headers["location"] == page
