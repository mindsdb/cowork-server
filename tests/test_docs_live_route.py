"""Opening a doc on the realtime connection, from the HTTP route to the edit in the file."""
from __future__ import annotations

import json
import logging
import time

import pytest
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.docs import changelog, live
from cowork.docs.changelog import MemoryChangeLog
from cowork.docs.live import tokens
from cowork.realtime import tickets
from cowork.realtime.hub import reset_connection_hub_for_tests
from cowork.services.projects import GENERAL_PROJECT_ID


def _fresh():
    get_app_settings.cache_clear()
    tickets.reset_ticket_store_for_tests()
    tokens.reset_token_store_for_tests()
    reset_connection_hub_for_tests()


@pytest.fixture
def client(monkeypatch, granted_product_permissions):
    from cowork.server import create_app

    monkeypatch.setattr(app_secret, "_launch_protocol", None)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_DOC_COEDIT", "true")
    monkeypatch.setattr(changelog, "_memory", MemoryChangeLog())
    _fresh()
    yield TestClient(create_app())
    _fresh()


@pytest.fixture
def url(client):
    made = client.post("/api/v1/docs/", json={
        "projectId": str(GENERAL_PROJECT_ID), "title": "Plan", "markdown": "one two\n\nthree"}).json()
    return f"/api/v1/docs/{GENERAL_PROJECT_ID}/{made['artifactId']}"


def _connect(client):
    ticket = client.post("/api/v1/ws/tickets").json()["ticket"]
    return client.websocket_connect(f"/api/v1/ws?ticket={ticket}", headers={"origin": "http://testserver"})


def _opening(client, url, name="ann") -> tuple[dict, dict]:
    """The doc as read, and the message that opens it."""
    got = client.get(url, params={"clientId": name}).json()
    joined = client.post(f"{url}/live").json()
    return got, {"type": "doc.open", "doc": got["artifactId"], "clientId": name, "rev": got["doc"]["rev"],
                 "hash": got["hash"], "token": joined["token"]}


def _typing(got: dict, *edit, seq: int = 1) -> dict:
    block = got["doc"]["tabs"][0]["blocks"][0]["id"]
    return {"type": "doc.ops", "doc": got["artifactId"], "seq": seq, "baseRev": got["doc"]["rev"], "baseHash": got["hash"],
            "ops": [{"op": "text", "id": block, "field": "text", "edit": list(edit)}]}


def test_an_edit_goes_over_the_connection_and_comes_back_as_saved(client, url):
    with _connect(client) as ws:
        assert ws.receive_json()["type"] == "hello"
        got, opening = _opening(client, url)
        ws.send_json(opening)
        opened = ws.receive_json()
        assert opened["type"] == "doc.opened" and opened["projectId"] == str(GENERAL_PROJECT_ID)
        ws.send_json(_typing(got, 3, "!"))
        ws.send_json({"type": "ping"})
        kinds = [ws.receive_json() for _ in range(2)]
        [changes] = [m for m in kinds if m["type"] == "doc.changes"]
        assert {"type": "pong"} in kinds and changes["batches"][0]["edits"][0]["seq"] == 1
        assert live.hub._subs
    deadline = time.monotonic() + 5
    while live.hub._subs and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not live.hub._subs  # nothing outlives the connection
    assert client.get(url).json()["doc"]["tabs"][0]["blocks"][0]["text"] == "one! two"


def test_an_edit_over_http_reaches_the_connection(client, url):
    with _connect(client) as ws:
        ws.receive_json()
        got, opening = _opening(client, url)
        ws.send_json(opening)
        ws.receive_json()
        sent = _typing(got, "X")
        client.post(f"{url}/ops", json={**{k: v for k, v in sent.items() if k not in ("type", "doc")}, "clientId": "bob"})
        [edit] = ws.receive_json()["batches"][0]["edits"]
        assert edit["rev"] == 2 and "own" not in edit


def test_the_token_is_kept_from_caches_and_the_folder_from_the_client(client, url):
    res = client.post(f"{url}/live")
    assert res.headers["cache-control"] == "no-store"
    assert set(res.json()) == {"coedit", "canEdit", "canAskAgent", "token"} and res.json()["canEdit"] is True


def test_a_token_that_waited_too_long_opens_nothing(client, url, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(tokens, "_store", tickets.MemoryTicketStore(clock=lambda: clock[0]))
    _got, opening = _opening(client, url)
    clock[0] = tokens.TOKEN_TTL_S + 1
    with _connect(client) as ws:
        ws.receive_json()
        ws.send_json(opening)
        assert ws.receive_json() == {"type": "doc.closed", "doc": opening["doc"], "reason": "token"}


def test_a_connections_ticket_is_no_doc_token(client, url):
    _got, opening = _opening(client, url)
    ticket = client.post("/api/v1/ws/tickets").json()["ticket"]
    with _connect(client) as ws:
        ws.receive_json()
        ws.send_json({**opening, "token": ticket})
        assert ws.receive_json()["reason"] == "token"


def test_it_is_offered_only_where_it_works(client, url, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(live, "websocket_available", lambda: False)
        assert client.post(f"{url}/live").json() == {"coedit": False}
    with monkeypatch.context() as m:
        m.setattr(live, "get_backend", lambda: "redis")
        assert client.post(f"{url}/live").json() == {"coedit": False}  # no relay runs
        relay = [].append
        live.hub.attach(relay)
        assert client.post(f"{url}/live").json()["coedit"] is True
        live.hub.detach(relay)
    monkeypatch.setenv("COWORK_DOC_COEDIT", "false")
    get_app_settings.cache_clear()
    assert client.post(f"{url}/live").json() == {"coedit": False}


def test_a_token_store_that_does_not_answer_is_not_a_no(client, url, monkeypatch):
    class Down:
        async def put(self, *_args, **_kwargs):
            raise tickets.TicketStoreUnavailable("down")

    monkeypatch.setattr(tokens, "_store", Down())
    assert client.post(f"{url}/live").status_code == 503


def test_a_doc_the_caller_does_not_see_is_not_found(client, url):
    assert client.post(f"/api/v1/docs/{GENERAL_PROJECT_ID}/{'0' * 32}/live").status_code == 404


def test_the_docs_log_fields_survive_the_formatter():
    from cowork.common.structured_logging import EVENT_FIELDS

    assert {"event", "artifact_slug", "reason"} <= set(EVENT_FIELDS)


def test_claims_survive_the_trip_through_redis():
    claims = tokens.LiveClaims(user_id="u", org_id="o", artifact_id="a", project_id=None, folder="/x/ю", can_edit=False)
    assert tokens.LiveClaims.from_json(claims.to_json()) == claims
    assert json.loads(claims.to_json())["can_edit"] is False
    assert logging.getLogger("cowork.docs.live").name  # the package loads by itself
