"""The realtime WebSocket through create_app(), as a tab uses it."""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.realtime import hub as hub_mod
from cowork.realtime import tickets
from cowork.realtime.session import serve_connection
from cowork.realtime.tickets import TicketClaims
from cowork.server import create_app

ORIGIN = {"origin": "http://testserver"}
MEMBER_HEADERS = {
    "X-User-Id": "11111111-1111-4111-8111-111111111111",
    "X-Organization-Id": "22222222-2222-4222-8222-222222222222",
}
OTHER_HEADERS = {
    "X-User-Id": "33333333-3333-4333-8333-333333333333",
    "X-Organization-Id": "22222222-2222-4222-8222-222222222222",
}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(app_secret, "_launch_protocol", None)
    get_app_settings.cache_clear()
    tickets.reset_ticket_store_for_tests()
    hub_mod.reset_connection_hub_for_tests()
    yield
    get_app_settings.cache_clear()
    tickets.reset_ticket_store_for_tests()
    hub_mod.reset_connection_hub_for_tests()


@pytest.fixture
def client() -> TestClient:
    # No `with`: the lifespan's boot migrations would collide with conftest's schema.
    return TestClient(create_app())


@pytest.fixture
def org_client(monkeypatch) -> TestClient:
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    return TestClient(create_app())


def _ticket(client: TestClient, headers: dict[str, str] | None = None) -> str:
    response = client.post("/api/v1/ws/tickets", headers=headers or {})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["expires_in"] == 60
    return body["ticket"]


def test_hello_comes_first_and_ping_is_answered(client):
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        assert (hello["heartbeat_s"], hello["max_message_bytes"]) == (25, 1024 * 1024)
        ws.send_text('{"type": "ping"}')
        assert ws.receive_json() == {"type": "pong"}


def test_a_ticket_opens_one_socket_only(client):
    ticket = _ticket(client)
    with client.websocket_connect(f"/api/v1/ws?ticket={ticket}", headers=ORIGIN) as ws:
        ws.receive_json()
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(f"/api/v1/ws?ticket={ticket}", headers=ORIGIN) as ws:
            ws.receive_json()
    assert closed.value.code == 4403


def test_text_and_binary_frames_reach_the_handler(client):
    seen = []

    async def handler(connection, frame):
        seen.append(frame)
        if isinstance(frame, bytes):
            await connection.send_bytes(frame[::-1])

    hub_mod.get_connection_hub().set_message_handler(handler)
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_text('{"type": "doc", "x": 1}')
        ws.send_bytes(b"\x01\x02")
        assert ws.receive_bytes() == b"\x02\x01"
    assert seen == ['{"type": "doc", "x": 1}', b"\x01\x02"]


def test_the_connection_leaves_the_hub_when_it_closes(client):
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as ws:
        ws.receive_json()
        assert len(hub_mod.get_connection_hub()) == 1
    assert len(hub_mod.get_connection_hub()) == 0


def test_the_lease_closes_with_4401(client, monkeypatch):
    monkeypatch.setattr("cowork.realtime.session._lease_seconds", lambda settings: 0.05)
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as ws:
        ws.receive_json()
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4401


def test_one_connection_too_many_closes_with_4429(client, monkeypatch):
    monkeypatch.setenv("COWORK_WS_MAX_CONNECTIONS_PER_USER", "1")
    get_app_settings.cache_clear()
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as first:
        first.receive_json()
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as second:
                second.receive_json()
        assert closed.value.code == 4429


def test_the_switch_hides_the_ticket_route(client, monkeypatch):
    monkeypatch.setenv("COWORK_WS_ENABLED", "false")
    get_app_settings.cache_clear()
    assert client.post("/api/v1/ws/tickets").status_code == 404


def test_a_shell_without_the_hand_off_gets_neither_route(client):
    ticket = _ticket(client)
    app_secret.record_launch_protocol("1")
    assert client.post("/api/v1/ws/tickets").status_code == 404
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(f"/api/v1/ws?ticket={ticket}", headers=ORIGIN) as ws:
            ws.receive_json()
    assert closed.value.code == 4403


def test_the_flag_in_the_runtime_environment_does_not_count(client, monkeypatch):
    """Only the spawn value cli.py records counts; .env lands in os.environ later."""
    monkeypatch.setenv("COWORK_APP_SECRET_STDIN", "1")
    assert client.post("/api/v1/ws/tickets").status_code == 200


@pytest.mark.parametrize("method", ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
def test_no_http_route_answers_on_the_socket_path(org_client, method):
    """The cloud Ingress for /api/v1/ws has no auth-url: any method reaches the pod
    with whatever identity headers the client sent, and TrustedHeaderMiddleware
    trusts them. That is safe only while no HTTP route matches this path."""
    response = org_client.request(method, "/api/v1/ws", headers=OTHER_HEADERS)
    assert response.status_code == 404


def test_a_refused_connection_never_reaches_the_route_or_the_hub(client):
    seen = []

    async def handler(connection, frame):
        seen.append(frame)

    hub_mod.get_connection_hub().set_message_handler(handler)
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/api/v1/ws?ticket=wrong", headers=ORIGIN) as ws:
            ws.send_text("x")
            ws.receive_json()
    assert closed.value.code == 4403
    assert seen == []
    assert len(hub_mod.get_connection_hub()) == 0


def test_the_ticket_route_needs_the_window_proof_under_a_hand_off(client, handoff_held):
    # `client` first: the app is built before the hand-off is held, so no bearer
    # middleware stands in front, and the 403 is WindowProof's own.
    assert client.post("/api/v1/ws/tickets").status_code == 403


def test_a_foreign_host_is_refused_before_the_upgrade(client):
    """RebindingHostMiddleware closes before accept. Under uvicorn the browser gets HTTP 403
    (close 1006); Starlette's TestClient reports the same refusal as close code 1008."""
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("ws://evil.example/api/v1/ws?ticket=x", headers={"origin": "http://evil.example"}) as ws:
            ws.receive_json()
    assert closed.value.code == 1008


def test_org_mode_needs_an_identity_for_a_ticket(org_client):
    assert org_client.post("/api/v1/ws/tickets").status_code == 401


def test_identity_headers_on_the_handshake_are_ignored(org_client):
    seen = []

    async def handler(connection, frame):
        seen.append(connection.principal.user_id)

    hub_mod.get_connection_hub().set_message_handler(handler)
    ticket = _ticket(org_client, MEMBER_HEADERS)
    with org_client.websocket_connect(f"/api/v1/ws?ticket={ticket}", headers={**ORIGIN, **OTHER_HEADERS}) as ws:
        ws.receive_json()
        ws.send_text("x")
        ws.send_text('{"type": "ping"}')
        ws.receive_json()
    assert seen == [MEMBER_HEADERS["X-User-Id"]]


def test_a_refusal_and_a_close_are_logged_with_their_fields(client, caplog):
    caplog.set_level(logging.INFO)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/v1/ws?ticket=x", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
    refused = [r for r in caplog.records if getattr(r, "event", None) == "ws_refused"]
    assert [(r.levelno, r.reason) for r in refused] == [(logging.WARNING, "origin_not_allowed")]
    assert (refused[0].origin, refused[0].host) == ("https://evil.example", "testserver")
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as ws:
        ws.receive_json()
    closed = [r for r in caplog.records if getattr(r, "event", None) == "ws_closed"]
    assert len(closed) == 1
    assert closed[0].close_code in (1000, 1001)
    assert isinstance(closed[0].duration_ms, int) and isinstance(closed[0].count, int)


def test_the_realtime_log_fields_survive_the_formatter():
    from cowork.common.structured_logging import EVENT_FIELDS

    assert {"event", "reason", "connection_id", "close_code", "ticket_digest", "duration_ms", "count", "origin", "host"} <= EVENT_FIELDS


def _closed_records(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if getattr(r, "event", None) == "ws_closed"]


def _failed_records(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if getattr(r, "event", None) == "ws_handler_failed"]


def test_a_ping_then_a_close_ends_normally(client, caplog):
    caplog.set_level(logging.INFO)
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_text('{"type": "ping"}')
    assert [(r.levelno, r.close_code) for r in _closed_records(caplog)] == [(logging.INFO, 1000)]


def test_a_close_before_reading_hello_ends_normally(client, caplog):
    caplog.set_level(logging.INFO)
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN):
        pass
    assert [(r.levelno, r.close_code) for r in _closed_records(caplog)] == [(logging.INFO, 1000)]
    assert len(hub_mod.get_connection_hub()) == 0


def test_a_handler_error_closes_with_1011(client, caplog):
    async def handler(connection, frame):
        raise ValueError("boom")

    hub_mod.get_connection_hub().set_message_handler(handler)
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_text("x")
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 1011
    assert [r.levelno for r in _failed_records(caplog)] == [logging.ERROR]
    assert [(r.levelno, r.close_code) for r in _closed_records(caplog)] == [(logging.WARNING, 1011)]


def test_a_handler_send_after_the_lease_is_not_a_handler_error(client, caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr("cowork.realtime.session._lease_seconds", lambda settings: 0.05)
    sent_late = threading.Event()

    async def handler(connection, frame):
        await asyncio.sleep(0.3)
        try:
            await connection.send_text("late")
        finally:
            sent_late.set()

    hub_mod.get_connection_hub().set_message_handler(handler)
    with client.websocket_connect(f"/api/v1/ws?ticket={_ticket(client)}", headers=ORIGIN) as ws:
        ws.receive_json()
        ws.send_text("x")
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
        assert closed.value.code == 4401
        assert sent_late.wait(5)
    assert _failed_records(caplog) == []
    assert [(r.levelno, r.close_code) for r in _closed_records(caplog)] == [(logging.INFO, 4401)]


class _ClosingPeerSocket:
    """Starlette's WebSocket under uvicorn once the peer's Close has arrived:
    the disconnect with the peer's code is queued, and every send from
    ``fail_from`` on raises WebSocketDisconnect(1006). TestClient never fails
    a send, so these cases need this stand-in."""

    def __init__(self, *incoming: dict, fail_from: int) -> None:
        self.headers = {"origin": "http://testserver"}
        self.state = SimpleNamespace()
        self.sent: list[str | bytes] = []
        self._incoming = list(incoming)
        self._fail_from = fail_from

    async def receive(self) -> dict:
        return self._incoming.pop(0)

    async def send_text(self, data: str) -> None:
        if len(self.sent) >= self._fail_from:
            raise WebSocketDisconnect(1006)
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        raise RuntimeError('Cannot call "send" once a close message has been sent.')


def _claims() -> TicketClaims:
    return TicketClaims(principal=None, issued_at=time.time())


async def test_a_pong_to_a_closed_peer_ends_with_the_peer_code(caplog):
    caplog.set_level(logging.INFO)
    socket = _ClosingPeerSocket(
        {"type": "websocket.receive", "text": '{"type": "ping"}'},
        {"type": "websocket.receive", "text": '{"type": "ping"}'},
        {"type": "websocket.disconnect", "code": 1000},
        fail_from=1,
    )
    await serve_connection(socket, _claims())
    assert [(r.levelno, r.close_code, r.count) for r in _closed_records(caplog)] == [(logging.INFO, 1000, 1)]
    assert len(hub_mod.get_connection_hub()) == 0


async def test_a_hello_to_a_closed_peer_ends_with_the_peer_code(caplog):
    caplog.set_level(logging.INFO)
    socket = _ClosingPeerSocket({"type": "websocket.disconnect", "code": 1001}, fail_from=0)
    await serve_connection(socket, _claims())
    assert [(r.levelno, r.close_code) for r in _closed_records(caplog)] == [(logging.INFO, 1001)]
    assert not [r for r in caplog.records if getattr(r, "event", None) == "ws_opened"]


async def test_a_handler_send_to_a_closed_peer_is_not_a_handler_error(caplog):
    caplog.set_level(logging.INFO)

    async def handler(connection, frame):
        await connection.send_text("reply")

    hub_mod.get_connection_hub().set_message_handler(handler)
    socket = _ClosingPeerSocket(
        {"type": "websocket.receive", "text": "x"},
        {"type": "websocket.disconnect", "code": 1000},
        fail_from=1,
    )
    await serve_connection(socket, _claims())
    assert _failed_records(caplog) == []
    assert [(r.levelno, r.close_code) for r in _closed_records(caplog)] == [(logging.INFO, 1000)]


class _KeepaliveClosedSocket(_ClosingPeerSocket):
    """uvicorn closed the socket itself after a keepalive timeout: Starlette
    still thinks it is open, and uvicorn refuses the next send."""

    async def send_text(self, data: str) -> None:
        if len(self.sent) >= self._fail_from:
            raise RuntimeError("Unexpected ASGI message 'websocket.send', after sending 'websocket.close'.")
        self.sent.append(data)


async def test_a_pong_after_a_keepalive_timeout_is_not_a_handler_error(caplog):
    caplog.set_level(logging.INFO)
    socket = _KeepaliveClosedSocket(
        {"type": "websocket.receive", "text": '{"type": "ping"}'},
        {"type": "websocket.disconnect", "code": 1005},
        fail_from=1,
    )
    await serve_connection(socket, _claims())
    assert _failed_records(caplog) == []
    assert [(r.levelno, r.close_code) for r in _closed_records(caplog)] == [(logging.INFO, 1005)]


async def test_a_handler_runtime_error_is_still_a_handler_error(caplog):
    caplog.set_level(logging.INFO)

    async def handler(connection, frame):
        raise RuntimeError("a bug in the handler")

    hub_mod.get_connection_hub().set_message_handler(handler)

    class _Socket(_ClosingPeerSocket):
        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.closed_with = code

    socket = _Socket(
        {"type": "websocket.receive", "text": "x"},
        {"type": "websocket.disconnect", "code": 1011},
        fail_from=99,
    )
    await serve_connection(socket, _claims())
    assert len(_failed_records(caplog)) == 1
    assert socket.closed_with == 1011
