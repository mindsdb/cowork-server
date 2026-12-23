"""A fullstack app on the desktop preview listener: a real listener in front of
a real backend, from the mount's link to the backend's answer."""
from __future__ import annotations

import asyncio
import json
import socket
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Route

from cowork.api.v1.artifact_preview import HTML_SANDBOX_CSP
from cowork.api.v1.endpoints import artifacts as artifacts_ep
from cowork.db.scoped import LOCAL_SCOPE
from cowork.draft_host.listener import _DraftServer
from cowork.preview_host import listener as L
from cowork.preview_host.capability import CapabilityKeys
from cowork.services import artifacts, preview_proxy

METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"]
PAGE = '<html><head><meta name="api-base" content=""></head><body>app</body></html>'


async def _echo(request: Request) -> Response:
    return JSONResponse({
        "method": request.method,
        "query": request.url.query,
        "body": (await request.body()).decode(),
        "headers": dict(request.headers),
    })


async def _login(request: Request) -> Response:
    response = JSONResponse({})
    response.headers.append("Set-Cookie", "a=1; Path=/")
    response.headers.append("Set-Cookie", "b=2; Path=/; HttpOnly")
    response.headers["Service-Worker-Allowed"] = "/"
    return response


async def _moved(request: Request) -> Response:
    to = {
        "own": f"http://{request.headers['host']}/api/items/?a=1",
        "outside": "https://example.com/x",
        "relative": "/api/items/",
    }[request.path_params["to"]]
    return RedirectResponse(to, status_code=307)


async def _back(request: Request) -> Response:
    return RedirectResponse(request.headers["referer"], status_code=303)


async def _stream(request: Request) -> Response:
    async def body():
        yield b"data: first\n\n"
        await asyncio.sleep(3600)

    return StreamingResponse(body(), media_type="text/event-stream")


async def _page(request: Request) -> Response:
    return HTMLResponse(PAGE)


BACKEND = Starlette(routes=[
    Route("/", _page),
    Route("/api/echo", _echo, methods=METHODS),
    Route("/api/login", _login, methods=["POST"]),
    Route("/api/moved/{to}", _moved),
    Route("/api/back", _back, methods=["POST"]),
    Route("/api/stream", _stream),
])


@asynccontextmanager
async def _running_backend():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = _DraftServer(uvicorn.Config(BACKEND, lifespan="off", log_config=None, timeout_graceful_shutdown=0))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield sock.getsockname()[1]
    finally:
        server.should_exit = True
        await task


@asynccontextmanager
async def _mounted_app(tmp_path, monkeypatch, name="app"):
    """An app with a running backend, and its mount payload."""
    async with _running_backend() as port, httpx.AsyncClient(trust_env=False) as upstream:
        root = tmp_path / ".anton" / "artifacts" / name
        (root / "static").mkdir(parents=True)
        page = root / "static" / "index.html"
        page.write_text(PAGE, encoding="utf-8")
        (root / "metadata.json").write_text(json.dumps({"port": port}), encoding="utf-8")

        async def running(*_args, **_kwargs):
            return artifacts.BackendStatus(running=True, detail="already_running", port=port)

        monkeypatch.setattr(artifacts, "_ensure_backend_running", running)
        monkeypatch.setattr(artifacts, "_org_mode", lambda: False)
        monkeypatch.setattr(preview_proxy, "_org_mode", lambda: False)
        monkeypatch.setattr(preview_proxy, "get_proxy_client", lambda: upstream)
        payload = await artifacts.mount_preview(page, scope=LOCAL_SCOPE)
        artifacts_ep._add_preview_url(payload, page, snapshot=None)
        try:
            yield SimpleNamespace(payload=payload, page=page, root=root, port=port)
        finally:
            artifacts._PREVIEW_MOUNTS.pop(payload["token"], None)


@pytest.fixture
async def listener(monkeypatch):
    monkeypatch.setattr(L, "preview_listener_wanted", lambda: True)
    running = await L.start_preview_listener()
    assert running is not None
    yield running
    await L.stop_preview_listener(running)


@pytest.fixture
async def app(listener, tmp_path, monkeypatch):
    async with _mounted_app(tmp_path, monkeypatch) as mounted:
        yield mounted


@asynccontextmanager
async def _frame(app, listener):
    """Requests as the app's frame sends them, and the path prefix it is under."""
    link = urlsplit(app.payload["previewUrl"])
    headers = {"Host": link.netloc, "Sec-Fetch-Site": "same-origin"}
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{listener.port}", headers=headers, trust_env=False
    ) as client:
        yield client, link.path.rstrip("/")


async def test_the_page_calls_its_api_under_its_own_prefix(app, listener):
    async with _frame(app, listener) as (frame, prefix):
        page = await frame.get(f"{prefix}/")
    assert page.status_code == 200
    assert f'name="api-base" content="{prefix}"' in page.text


@pytest.mark.parametrize("method", METHODS)
async def test_every_method_reaches_the_backend_with_its_body(app, listener, method):
    async with _frame(app, listener) as (frame, prefix):
        answer = await frame.request(method, f"{prefix}/api/echo?download=1&q=x", content=b"payload")
    got = answer.json()
    assert (got["method"], got["query"], got["body"]) == (method, "download=1&q=x", "payload")


async def test_the_backend_sees_neither_credentials_nor_the_capability(app, listener):
    link = app.payload["previewUrl"]
    async with _frame(app, listener) as (frame, prefix):
        answer = await frame.get(
            f"{prefix}/api/echo", headers={"Authorization": "Bearer x", "Referer": f"{link}?v=1"}
        )
    headers = answer.json()["headers"]
    assert "authorization" not in headers
    assert headers["referer"] == f"http://127.0.0.1:{app.port}/?v=1"


async def test_a_redirect_back_to_the_referer_returns_to_the_page(app, listener):
    link = app.payload["previewUrl"]
    async with _frame(app, listener) as (frame, prefix):
        answer = await frame.post(f"{prefix}/api/back", headers={"Referer": f"{link}form?step=2"})
    assert answer.status_code == 303
    assert answer.headers["location"] == f"{prefix}/form?step=2"


async def test_a_sandboxed_frame_in_the_page_may_send_json(app, listener):
    async with _frame(app, listener) as (frame, prefix):
        preflight = await frame.options(f"{prefix}/api/echo", headers={
            "Origin": "null",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
    assert preflight.status_code == 204
    assert preflight.headers["access-control-allow-origin"] == "*"
    assert preflight.headers["access-control-allow-headers"] == "content-type"


async def test_an_app_keeps_its_origin_and_cookies(app, listener):
    async with _frame(app, listener) as (frame, prefix):
        page = await frame.get(f"{prefix}/")
        login = await frame.post(f"{prefix}/api/login")
    # A sandbox CSP would take the origin, and with it the app's storage, away.
    assert "content-security-policy" not in page.headers and "cache-control" not in page.headers
    assert login.headers.get_list("set-cookie") == ["a=1; Path=/", "b=2; Path=/; HttpOnly"]
    assert "service-worker-allowed" not in login.headers
    # A sandboxed frame inside the page reads the API from an opaque origin.
    assert login.headers.get_list("access-control-allow-origin") == ["*"]


@pytest.mark.parametrize(("to", "expected"), [
    ("own", "{prefix}/api/items/?a=1"),
    ("outside", "https://example.com/x"),
    ("relative", "/api/items/"),
])
async def test_a_redirect_to_the_backends_own_address_stays_under_the_prefix(app, listener, to, expected):
    async with _frame(app, listener) as (frame, prefix):
        answer = await frame.get(f"{prefix}/api/moved/{to}")
    assert answer.status_code == 307
    assert answer.headers["location"] == expected.format(prefix=prefix)


async def test_an_event_stream_arrives_at_once_and_does_not_hold_the_stop(app, listener):
    async with _frame(app, listener) as (frame, prefix):
        async with frame.stream("GET", f"{prefix}/api/stream") as stream:
            # Kept in a variable: a dropped iterator closes the stream before the stop.
            chunks = stream.aiter_text()
            assert await asyncio.wait_for(anext(chunks), 2) == "data: first\n\n"
            started = time.monotonic()
            await L.stop_preview_listener(listener)
            assert time.monotonic() - started < 1


async def test_another_apps_host_does_not_open_this_app(app, listener, tmp_path, monkeypatch):
    async with _mounted_app(tmp_path, monkeypatch, name="other") as other:
        mine, theirs = (urlsplit(a.payload["previewUrl"]) for a in (app, other))
        assert mine.netloc != theirs.netloc
        async with _frame(app, listener) as (frame, prefix):
            answer = await frame.get(f"{prefix}/", headers={"Host": theirs.netloc})
    assert answer.status_code == 404
    assert answer.headers["content-security-policy"] == "sandbox"


async def test_an_app_keeps_its_host_after_a_server_restart(app, listener):
    # A restarted server has a new key and no mounts.
    artifacts._PREVIEW_MOUNTS.pop(app.payload["token"])
    listener.keys = CapabilityKeys()
    again = await artifacts.mount_preview(app.page, scope=LOCAL_SCOPE)
    artifacts_ep._add_preview_url(again, app.page, snapshot=None)
    artifacts._PREVIEW_MOUNTS.pop(again["token"])
    before, after = (urlsplit(payload["previewUrl"]) for payload in (app.payload, again))
    assert after.netloc == before.netloc
    assert after.path != before.path


async def test_a_file_source_takes_no_write(listener):
    label, token = listener.keys.issue("draft", {"proj": "local", "art": "a" * 32})
    async with httpx.AsyncClient(trust_env=False) as client:
        answer = await client.post(
            f"http://127.0.0.1:{listener.port}/_t/{token}/index.html",
            headers={"Host": f"{label}.localhost:{listener.port}", "Sec-Fetch-Site": "same-origin"},
        )
    assert answer.status_code == 405
    assert answer.headers["allow"] == "GET, HEAD"


async def test_a_websocket_upgrade_is_refused(app, listener):
    link = urlsplit(app.payload["previewUrl"])
    reader, writer = await asyncio.open_connection("127.0.0.1", listener.port)
    writer.write((
        f"GET {link.path}api/echo HTTP/1.1\r\nHost: {link.netloc}\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n"
        "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    ).encode())
    await writer.drain()
    status = (await asyncio.wait_for(reader.readline(), 5)).split()[1]
    writer.close()
    assert status != b"101"


async def test_the_mount_token_is_random_and_one_per_folder(app):
    again, once_more = await asyncio.gather(
        *(artifacts.mount_preview(app.page, scope=LOCAL_SCOPE) for _ in range(2))
    )
    assert again["token"] == once_more["token"] == app.payload["token"]
    artifacts._PREVIEW_MOUNTS.pop(app.payload["token"])
    fresh = await artifacts.mount_preview(app.page, scope=LOCAL_SCOPE)
    artifacts._PREVIEW_MOUNTS.pop(fresh["token"], None)
    assert fresh["token"] != app.payload["token"]


async def test_without_the_listener_the_mount_has_no_link(tmp_path, monkeypatch):
    async with _mounted_app(tmp_path, monkeypatch) as mounted:
        assert mounted.payload["kind"] == "proxy"
        assert "previewUrl" not in mounted.payload
