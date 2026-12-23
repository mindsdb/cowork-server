from __future__ import annotations

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from cowork import app_secret
from cowork.api.v1.permissions import WebSocketTicket, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.realtime import tickets
from cowork.realtime.origins import origin_allowed
from cowork.realtime.tickets import TicketClaims, TicketStoreUnavailable


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(app_secret, "_launch_protocol", None)
    monkeypatch.setenv("COWORK_ALLOWED_ORIGINS", '["http://localhost:5173"]')
    monkeypatch.setenv("COWORK_WEB_ORIGIN", "https://cowork.dev.mindshub.ai")
    monkeypatch.setenv("COWORK_PUBLIC_BASE_URL", "https://hooks.example.com/path")
    get_app_settings.cache_clear()
    tickets.reset_ticket_store_for_tests()
    yield
    get_app_settings.cache_clear()
    tickets.reset_ticket_store_for_tests()


@pytest.mark.parametrize(
    "origin, host",
    [
        ("http://localhost:5173", "127.0.0.1:26866"),
        ("https://cowork.dev.mindshub.ai", "cowork.dev.mindshub.ai"),
        ("https://hooks.example.com", "pod:9010"),
        ("https://cowork-pr-x-12.dev.mindshub.ai", "cowork-pr-x-12.dev.mindshub.ai"),
        ("HTTP://LOCALHOST:5173/", "x"),
    ],
)
def test_allowed_origins(origin, host):
    assert origin_allowed(origin, host) is True


@pytest.mark.parametrize(
    "origin, host",
    [
        (None, "cowork.dev.mindshub.ai"),
        ("", "cowork.dev.mindshub.ai"),
        ("https://evil.example", "cowork.dev.mindshub.ai"),
        ("null", "127.0.0.1:26866"),
        ("file://", "127.0.0.1:26866"),
        ("https://cowork.dev.mindshub.ai.evil.example", "cowork.dev.mindshub.ai"),
    ],
)
def test_refused_origins(origin, host):
    assert origin_allowed(origin, host) is False


def test_a_desktop_page_origin_passes_only_with_the_hand_off(handoff_held):
    assert origin_allowed("file://", "127.0.0.1:26866") is True
    assert origin_allowed("null", "127.0.0.1:26866") is True


def _app(store=None) -> TestClient:
    if store is not None:
        tickets._store = store
    app = FastAPI()

    @app.websocket("/ws")
    async def socket(websocket: WebSocket, claims: TicketClaims = Depends(require(WebSocketTicket))):
        await websocket.send_json({"user": None if claims.principal is None else claims.principal.user_id})
        await websocket.close()

    return TestClient(app)


ORIGIN = {"origin": "http://testserver"}


async def _mint() -> str:
    return await tickets.get_ticket_store().put(TicketClaims(principal=None, issued_at=1.0), ttl_s=60)


def _close_code(client: TestClient, url: str, headers: dict[str, str]) -> int:
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(url, headers=headers) as ws:
            ws.receive_json()
    return closed.value.code


async def test_a_valid_ticket_reaches_the_route():
    client = _app()
    ticket = await _mint()
    with client.websocket_connect(f"/ws?ticket={ticket}", headers=ORIGIN) as ws:
        assert ws.receive_json() == {"user": None}


async def test_refusals_close_with_4403_after_accept():
    client = _app()
    ticket = await _mint()
    assert _close_code(client, "/ws", ORIGIN) == 4403
    assert _close_code(client, "/ws?ticket=wrong", ORIGIN) == 4403
    assert _close_code(client, f"/ws?ticket={ticket}", {"origin": "https://evil.example"}) == 4403


async def test_a_refused_origin_does_not_spend_the_ticket():
    client = _app()
    ticket = await _mint()
    assert _close_code(client, f"/ws?ticket={ticket}", {"origin": "https://evil.example"}) == 4403
    with client.websocket_connect(f"/ws?ticket={ticket}", headers=ORIGIN) as ws:
        assert ws.receive_json() == {"user": None}


def test_the_switch_refuses_with_4403(monkeypatch):
    monkeypatch.setenv("COWORK_WS_ENABLED", "false")
    get_app_settings.cache_clear()
    assert _close_code(_app(), "/ws?ticket=x", ORIGIN) == 4403


def test_a_store_failure_closes_with_1011():
    class Down:
        async def take(self, ticket):
            raise TicketStoreUnavailable("down")

    assert _close_code(_app(store=Down()), "/ws?ticket=x", ORIGIN) == 1011
