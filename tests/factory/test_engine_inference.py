"""A Factory-started Codex engine's calls through Code mode's inference proxy, read as they pass."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from sqlmodel import select
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.routing import Route

from cowork import capability_tokens as caps
from cowork.coding import inference_proxy as proxy_module
from cowork.coding.engines.base import EngineCredentials
from cowork.coding.inference_proxy import proxy_inference
from cowork.factory import engine_inference, events
from cowork.factory.credentials import FactoryBearerTokenMiddleware
from cowork.factory.engine_inference import ALLOW_FAILOVER_HEADER, FinalEventReader, observe_engine_response, prepare
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_contracts import Tokens
from cowork.factory.measurement_rollups import get_work_item_rollup
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.models import FactoryRequestRecordRow, FactorySessionRecordRow, FactoryTurnRecordDataRow
from cowork.factory.prices import PricingRequest, price_request
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.factory.price_catalog import SNAPSHOT_DATE, load_snapshot
from cowork.factory.price_store import import_prices
from cowork.factory.records import launch_pick
from tests.factory.test_engine_events import launch

CREDENTIALS = EngineCredentials(minds_url="https://api.example", minds_api_key="mdb_key")
INFERENCE = "/api/v1/coding/inference/"
SSE = {"content-type": "text/event-stream"}


@pytest.fixture
def store(factory_home, factory_work_item_project, monkeypatch):
    run_factory_migrations(db_uri=factory_home.db_uri)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        import_prices(session=session, entries=load_snapshot(), effective_from=SNAPSHOT_DATE)
    monkeypatch.setattr(caps, "_records", {})
    monkeypatch.setattr(engine_inference, "_found_store", None)
    monkeypatch.setattr(engine_inference, "desktop_engine_store", lambda: factory_home.db_uri)
    monkeypatch.setattr(engine_inference, "TURN_WAIT_SECONDS", 0.5)
    monkeypatch.setattr(engine_inference, "TURN_POLL_SECONDS", 0.01)
    return SimpleNamespace(db_uri=factory_home.db_uri, project=factory_work_item_project)


class Upstream:
    """MindsHub's side: answers each call with the next reply and keeps what the proxy sent."""

    def __init__(self, monkeypatch, *replies):
        self.replies = list(replies)
        self.sent: list[httpx.Request] = []
        client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))
        monkeypatch.setattr(proxy_module, "_inference_client", lambda: client)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply() if callable(reply) else reply


def agent(store, *, name="engine-1", coordinator=False):
    scope = launch(db=store, task=SimpleNamespace(id=name, project_id=store.project), coordinator=coordinator)
    return SimpleNamespace(session_id=name, token=caps.mint(purpose="inference", session_id=name), scope=scope)


def start_turn(store, who, *, index=0, engine_turn_id="turn-a", at=None, command=None):
    append_event(db_uri=store.db_uri, event=events.TurnStarted(
        **who.scope, source="engine", source_event_id=f"{who.session_id}:start:{index}",
        at=at or datetime.now(UTC) - timedelta(seconds=1),
        data=events.TurnStartedData(turn_index=index, opened_by="user", engine_turn_id=engine_turn_id, command=command),
    ))


def end_turn(store, who, *, index, at=None):
    append_event(db_uri=store.db_uri, event=events.TurnEnded(
        **who.scope, source="engine", source_event_id=f"{who.session_id}:end:{index}", at=at,
        data=events.TurnEndedData(turn_index=index, reason="stop"),
    ))


def settle(store, who, *, index=0):
    end_turn(store, who, index=index)
    flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(hours=1))


def rows(store, session_id):
    with read_transaction(db_uri=store.db_uri) as db:
        return db.exec(select(FactoryRequestRecordRow).where(FactoryRequestRecordRow.session_id == session_id)
                       .order_by(FactoryRequestRecordRow.began_at)).all()


def sse(*events_, chunk=None) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events_)


def usage(input_tokens=100, cached=40, written=60, output=10, reasoning=4):
    return {"input_tokens": input_tokens, "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written},
            "output_tokens": output, "output_tokens_details": {"reasoning_tokens": reasoning},
            "total_tokens": input_tokens + output}


def completed(model="gpt-6.1-sol", response_id="resp_1", **kwargs):
    response = {"id": response_id, "model": model, "status": "completed", "usage": usage(**kwargs)}
    if response_id is None:
        del response["id"]
    return sse({"type": "response.created", "response": {"id": response_id, "model": model, "status": "in_progress"}},
               {"type": "response.output_text.delta", "delta": "hello"},
               {"type": "response.completed", "response": response})


def app(store):
    async def route(request: Request):
        return await proxy_inference(request, request.path_params["path"], CREDENTIALS)

    application = Starlette(routes=[Route(INFERENCE + "{path:path}", route, methods=["GET", "POST"])])
    application.add_middleware(FactoryBearerTokenMiddleware, token=None, db_uri=store.db_uri)
    return application


async def call(store, who, *, model="gpt-sol-6-1", effort="medium", path="responses", headers=None, body=None,
               thread="thread-main", turn="turn-a"):
    payload = body if body is not None else json.dumps(
        {"model": model, "reasoning": {"effort": effort}, "input": [{"role": "user", "content": "hi"}], "stream": True},
    ).encode()
    sent = {"authorization": f"Bearer {who.token}", "content-type": "application/json", "thread-id": thread,
            "x-codex-turn-metadata": json.dumps({"turn_id": turn}), **(headers or {})}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app(store)), base_url="http://127.0.0.1") as client:
        response = await client.post(INFERENCE + path, content=payload, headers=sent)
    await engine_inference.drain_writes()
    return response


@pytest.mark.asyncio
async def test_a_sol_turn_writes_one_record_per_call_from_the_streams_final_event(store, monkeypatch):
    who = agent(store)
    start_turn(store, who)
    upstream = Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))

    for _ in range(2):
        assert (await call(store, who)).status_code == 200
    settle(store, who)

    records = rows(store, who.session_id)
    assert len(records) == 2 and len({r.request_id for r in records}) == 2
    record = records[0]
    assert (record.model, record.requested_model, record.provider, record.source) == (
        "gpt-6.1-sol", "gpt-sol-6-1", "openai", "engine")
    assert Tokens.model_validate(record.tokens) == Tokens(
        input_uncached=0, cache_read=40, cache_write_unsplit=60, output=10, reasoning_output=4)
    assert record.usd_list is not None and record.price_source == "mindshub_catalog"
    assert (record.turn_index, record.maker, record.query_source, record.status) == (0, "session", "main", "ok")
    assert record.harness_session_id == "thread-main"
    assert upstream.sent[0].headers["authorization"] == "Bearer mdb_key"


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "factory", "header"), [
    ("gpt-sol-6-1", True, "false"),
    ("glm-flash-5-3", True, "false"),
    ("gpt-terra-6-1", True, None),
    ("gpt-sol-6-1", False, None),
    ("glm-flash-5-3", False, None),
])
async def test_failover_is_off_only_for_a_factory_session_on_the_two_test_models(store, monkeypatch, model, factory, header):
    who = agent(store) if factory else SimpleNamespace(
        session_id="new-task", token=caps.mint(purpose="inference", session_id="new-task"))
    if factory:
        start_turn(store, who)
    upstream = Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))

    await call(store, who, model=model)

    assert upstream.sent[0].headers.get(ALLOW_FAILOVER_HEADER) == header


@pytest.mark.asyncio
async def test_a_task_from_the_new_task_panel_writes_no_record(store, monkeypatch):
    direct = SimpleNamespace(session_id="new-task", token=caps.mint(purpose="inference", session_id="new-task"))
    Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))

    await call(store, direct)
    flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(hours=1))

    assert rows(store, "new-task") == []
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(FactorySessionRecordRow, "new-task") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("harness", ["claude_code", "codex_engine"], ids=["another-harness", "not-factorys-agent"])
async def test_a_launch_factory_does_not_run_as_its_engine_agent_writes_no_record(store, monkeypatch, harness):
    """A Claude Code launch, or a Codex launch on no work item that isn't the coordinator, gets nothing."""
    scope = dict(user_id="user", project_id=store.project, session_id="other", work_item_id=None, harness=harness)
    append_event(db_uri=store.db_uri, event=events.SessionLaunching(**scope, source="launcher", data=events.SessionLaunchingData(
        name="Other", flow_agent="start_work", mode="manual",
        launch=launch_pick(launched=events.HarnessPick(harness=harness, mode="manual")), started_by="user")))
    who = SimpleNamespace(session_id="other", token=caps.mint(purpose="inference", session_id="other"), scope=scope)
    start_turn(store, who)
    upstream = Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))

    await call(store, who)
    flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(hours=1))

    assert ALLOW_FAILOVER_HEADER not in upstream.sent[0].headers
    assert rows(store, "other") == []


@pytest.mark.asyncio
async def test_a_store_that_cannot_be_read_sends_the_call_unrecorded(store, monkeypatch):
    who = agent(store)
    start_turn(store, who)
    upstream = Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))

    def unreadable(*, session_id):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(engine_inference, "factory_engine_session", unreadable)

    response = await call(store, who)
    settle(store, who)

    assert response.status_code == 200
    assert ALLOW_FAILOVER_HEADER not in upstream.sent[0].headers
    assert rows(store, who.session_id) == []


def test_the_store_is_kept_once_found_and_looked_for_until_then(monkeypatch):
    answers = [None, "sqlite:///first.db", "sqlite:///second.db"]
    monkeypatch.setattr(engine_inference, "_found_store", None)
    monkeypatch.setattr(engine_inference, "desktop_engine_store", lambda: answers.pop(0))

    assert [engine_inference._factory_store() for _ in range(3)] == [None, "sqlite:///first.db", "sqlite:///first.db"]
    assert answers == ["sqlite:///second.db"]


@pytest.mark.asyncio
async def test_a_scoped_engine_token_records_its_calls_too(store, monkeypatch):
    who = agent(store)
    start_turn(store, who)
    Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))
    scoped = SimpleNamespace(purpose="inference", session_id=who.session_id, scope=SimpleNamespace(harness="codex_engine"))
    monkeypatch.setattr(caps, "lookup", lambda *, token, db_uri: scoped)

    await call(store, who)
    settle(store, who)

    assert [r.status for r in rows(store, who.session_id)] == ["ok"]


@pytest.mark.asyncio
async def test_a_failover_answer_records_and_prices_the_model_that_served(store, monkeypatch):
    who = agent(store)
    start_turn(store, who)
    Upstream(monkeypatch, httpx.Response(200, content=completed(model="claude-opus-5-5"), headers=SSE))

    await call(store, who, model="gpt-sol-6-1")
    settle(store, who)

    [record] = rows(store, who.session_id)
    assert (record.model, record.requested_model, record.provider) == ("claude-opus-5-5", "gpt-sol-6-1", "anthropic")
    tokens = Tokens(input_uncached=0, cache_read=40, cache_write_unsplit=60, output=10, reasoning_output=4)
    with read_transaction(db_uri=store.db_uri) as db:
        at_opus = price_request(session=db, request=PricingRequest(
            route="mindshub", model="claude-opus-5-5", requested_model="opus", tokens=tokens))
        at_sol = price_request(session=db, request=PricingRequest(
            route="mindshub", model="gpt-6.1-sol", requested_model="gpt-sol-6-1", tokens=tokens))
    assert record.usd_list == at_opus.usd_list != at_sol.usd_list
    assert record.served_model == "claude-opus-5-5"


@pytest.mark.asyncio
async def test_the_engine_receives_a_2_mb_stream_byte_for_byte(store, monkeypatch):
    who = agent(store)
    start_turn(store, who)
    deltas = [{"type": "response.output_text.delta", "delta": f"{n:06d}" + "x" * 2000} for n in range(1000)]
    raw = sse({"type": "response.created", "response": {"id": "r", "model": "gpt-6.1-sol"}}, *deltas) + completed()
    assert len(raw) > 2_000_000

    async def chunks():
        for start in range(0, len(raw), 7919):
            yield raw[start:start + 7919]

    Upstream(monkeypatch, lambda: httpx.Response(200, content=chunks(), headers=SSE))

    response = await call(store, who)
    settle(store, who)

    assert response.content == raw
    [record] = rows(store, who.session_id)
    assert (record.model, record.status) == ("gpt-6.1-sol", "ok")


@pytest.mark.asyncio
async def test_compaction_calls_are_labeled_and_priced_and_only_engine_events_count_compactions(store, monkeypatch):
    who = agent(store)
    start_turn(store, who)
    compact = {"id": "c1", "model": "gpt-6.1-sol", "output": [], "usage": usage(input_tokens=500, cached=0, written=0)}
    Upstream(monkeypatch, httpx.Response(200, json=compact),
             httpx.Response(200, content=completed(), headers=SSE),
             httpx.Response(200, content=completed(), headers=SSE))

    await call(store, who, path="responses/compact", body=json.dumps({"model": "gpt-sol-6-1"}).encode())
    await call(store, who, headers={"x-openai-subagent": "compact"})
    await call(store, who, headers={"x-openai-subagent": "collab_spawn"}, thread="thread-child", turn="child-turn")
    settle(store, who)

    records = rows(store, who.session_id)
    assert [(r.query_source, r.maker, r.agent_id) for r in records] == [
        ("compaction", "session", None), ("compaction", "session", None), ("subagent", "subagent", "thread-child")]
    assert all(r.usd_list is not None for r in records)
    assert Tokens.model_validate(records[0].tokens).input_uncached == 500
    with read_transaction(db_uri=store.db_uri) as db:
        turn = db.get(FactoryTurnRecordDataRow, (who.session_id, 0))
    assert turn.compactions == {"auto": 0, "manual": 0, "unknown": 0}


@pytest.mark.asyncio
async def test_each_call_is_its_own_row_and_carries_the_effort_it_sent(store, monkeypatch):
    who = agent(store)
    start_turn(store, who)
    Upstream(monkeypatch, httpx.Response(200, content=completed(response_id=None), headers=SSE),
             httpx.Response(200, content=completed(response_id="same"), headers=SSE))

    await call(store, who, effort="low")
    await call(store, who, effort="xhigh")
    await call(store, who, effort="not an effort!")
    settle(store, who)

    records = rows(store, who.session_id)
    assert len(records) == 3
    assert [r.effort for r in records] == ["low", "xhigh", None]


@pytest.mark.asyncio
async def test_a_retry_of_the_same_body_records_its_attempt(store, monkeypatch):
    who = agent(store)
    start_turn(store, who)
    Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))
    body = json.dumps({"model": "gpt-sol-6-1", "input": "same prompt"}).encode()

    await call(store, who, body=body)
    await call(store, who, body=body)
    settle(store, who)

    assert [r.attempt for r in rows(store, who.session_id)] == [None, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(("upstream_status", "content", "code"), [
    (200, sse({"type": "response.created", "response": {"model": "gpt-6.1-sol"}},
              {"type": "response.incomplete", "response": {"model": "gpt-6.1-sol", "usage": usage()}}), 200),
    (200, sse({"type": "error", "code": "server_error", "message": "boom"}), 200),
    (200, sse({"type": "response.created", "response": {"model": "gpt-6.1-sol"}}), 200),
    (402, json.dumps({"error": {"message": "no credits", "code": "insufficient_credits"}}).encode(), 402),
])
async def test_a_stream_that_never_completes_still_writes_one_error_record(store, monkeypatch, upstream_status, content, code):
    who = agent(store)
    start_turn(store, who)
    headers = SSE if upstream_status == 200 else {"content-type": "application/json"}
    Upstream(monkeypatch, lambda: httpx.Response(upstream_status, content=content, headers=headers))

    await call(store, who)
    settle(store, who)

    [record] = rows(store, who.session_id)
    assert (record.status, record.status_code) == ("error", code)


@pytest.mark.asyncio
async def test_a_stream_the_engine_cuts_records_a_canceled_call(store, monkeypatch):
    who = agent(store)
    start_turn(store, who)
    Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))
    request = Request({"type": "http", "method": "POST", "path": INFERENCE + "responses", "headers": [
        (b"authorization", f"Bearer {who.token}".encode()), (b"x-codex-turn-metadata", b'{"turn_id":"turn-a"}'),
    ]})
    await prepare(request=request, path="responses", body=b'{"model":"gpt-sol-6-1"}', headers={})

    async def partial():
        yield sse({"type": "response.created", "response": {"model": "gpt-6.1-sol"}})
        yield b"event: response.output_text.delta\ndata: {}\n\n"

    response = observe_engine_response(request=request, response=StreamingResponse(partial(), headers=SSE))
    body = response.body_iterator
    await body.__anext__()
    await body.aclose()
    await engine_inference.drain_writes()
    settle(store, who)

    [record] = rows(store, who.session_id)
    assert (record.status, record.model) == ("canceled", "gpt-6.1-sol")


@pytest.mark.asyncio
async def test_a_stop_through_the_gate_records_a_canceled_call(store, monkeypatch):
    """Codex leaves after the first event. The proxy's own response sees that first and ends its body normally."""
    who = agent(store)
    start_turn(store, who)
    held = asyncio.Event()

    async def first_event_then_hold():
        yield sse({"type": "response.created", "response": {"model": "gpt-6.1-sol"}})
        await held.wait()

    Upstream(monkeypatch, lambda: httpx.Response(200, headers=SSE, content=first_event_then_hold()))
    body = json.dumps({"model": "gpt-sol-6-1", "input": "hi", "stream": True}).encode()
    first_body, received = asyncio.Event(), []

    async def receive():
        if not received:
            received.append(body)
            return {"type": "http.request", "body": body, "more_body": False}
        await first_body.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            first_body.set()

    path = INFERENCE + "responses"
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
             "root_path": "", "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 80),
             "headers": [(b"authorization", f"Bearer {who.token}".encode()), (b"content-type", b"application/json"),
                         (b"x-codex-turn-metadata", b'{"turn_id":"turn-a"}')]}
    await asyncio.wait_for(app(store)(scope, receive, send), timeout=10)
    await engine_inference.drain_writes()
    settle(store, who)

    [record] = rows(store, who.session_id)
    assert (record.status, record.model) == ("canceled", "gpt-6.1-sol")


@pytest.mark.asyncio
async def test_a_call_waits_for_its_turn_and_files_under_the_turn_codex_named(store, monkeypatch):
    who = agent(store)
    start_turn(store, who, index=0, engine_turn_id="turn-a", at=datetime.now(UTC) - timedelta(seconds=5))
    Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))

    async def late_turn():
        await asyncio.sleep(0.1)
        await asyncio.to_thread(start_turn, store, who, index=1, engine_turn_id="turn-b",
                                at=datetime.now(UTC) - timedelta(seconds=1))

    await asyncio.gather(call(store, who, turn="turn-b"), late_turn())
    settle(store, who, index=1)

    [record] = rows(store, who.session_id)
    assert record.turn_index == 1


@pytest.mark.asyncio
async def test_a_coordinator_writes_under_its_own_session_and_no_work_item_changes(store, monkeypatch):
    worker = agent(store, name="engine-1")
    start_turn(store, worker)
    Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))
    await call(store, worker)
    settle(store, worker)
    with read_transaction(db_uri=store.db_uri) as db:
        before = get_work_item_rollup(session=db, work_item_id=worker.scope["work_item_id"])

    who = agent(store, name="coordinator", coordinator=True)
    start_turn(store, who)
    await call(store, who)
    settle(store, who)

    [record] = rows(store, who.session_id)
    assert record.source == "engine"
    with read_transaction(db_uri=store.db_uri) as db:
        session = db.get(FactorySessionRecordRow, who.session_id)
        after = get_work_item_rollup(session=db, work_item_id=worker.scope["work_item_id"])
    assert (session.flow_agent, session.work_item_id) == ("coordinator", None)
    assert before is not None and after == before


@pytest.mark.asyncio
async def test_a_compact_turns_call_files_under_it_as_compaction_and_counts_once(store, monkeypatch):
    """Codex sends a /compact's call on the ordinary path with no compaction header, naming the turn Code ran it in."""
    who = agent(store)
    start_turn(store, who, index=0, engine_turn_id="turn-a", at=datetime.now(UTC) - timedelta(seconds=10))
    end_turn(store, who, index=0, at=datetime.now(UTC) - timedelta(seconds=5))
    start_turn(store, who, index=1, engine_turn_id="compact-engine-turn", command="compact")
    Upstream(monkeypatch, httpx.Response(200, content=completed(input_tokens=500, cached=0, written=0), headers=SSE))

    await call(store, who, turn="compact-engine-turn")
    append_event(db_uri=store.db_uri, event=events.Compacted(
        **who.scope, source="engine", source_event_id=f"{who.session_id}:compacted",
        data=events.CompactedData(trigger="manual"),
    ))
    settle(store, who, index=1)

    [record] = rows(store, who.session_id)
    assert (record.turn_index, record.maker, record.query_source, record.status) == (1, "session", "compaction", "ok")
    with read_transaction(db_uri=store.db_uri) as db:
        turns = {index: db.get(FactoryTurnRecordDataRow, (who.session_id, index)).compactions for index in (0, 1)}
    assert turns == {0: {"auto": 0, "manual": 0, "unknown": 0}, 1: {"auto": 0, "manual": 1, "unknown": 0}}


@pytest.mark.asyncio
async def test_a_session_call_in_a_prompt_turn_after_a_compact_keeps_main(store, monkeypatch):
    who = agent(store)
    start_turn(store, who, index=0, engine_turn_id="compact-engine-turn", command="compact",
               at=datetime.now(UTC) - timedelta(seconds=10))
    end_turn(store, who, index=0, at=datetime.now(UTC) - timedelta(seconds=5))
    start_turn(store, who, index=1, engine_turn_id="turn-b")
    Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))

    await call(store, who, turn="turn-b")
    settle(store, who, index=1)

    [record] = rows(store, who.session_id)
    assert (record.turn_index, record.maker, record.query_source) == (1, "session", "main")


@pytest.mark.asyncio
async def test_a_session_call_whose_turn_never_arrives_files_by_its_start_and_keeps_its_label(store, monkeypatch):
    """A /compact turn that begins while the call is out doesn't claim it: only the turn the call names would."""
    who = agent(store)
    start_turn(store, who, index=0, engine_turn_id="turn-a", at=datetime.now(UTC) - timedelta(seconds=10))
    end_turn(store, who, index=0, at=datetime.now(UTC) - timedelta(seconds=5))

    async def answer_after_a_compact_turn_begins():
        await asyncio.to_thread(start_turn, store, who, index=1, engine_turn_id="compact-engine-turn",
                                command="compact", at=datetime.now(UTC))
        return httpx.Response(200, content=completed(), headers=SSE)

    Upstream(monkeypatch, answer_after_a_compact_turn_begins)

    # The store fixture cuts the wait for the named turn to half a second.
    await call(store, who, turn="turn-never-stored")
    settle(store, who, index=1)

    [record] = rows(store, who.session_id)
    assert (record.turn_index, record.maker, record.query_source) == (0, "session", "main")


@pytest.mark.asyncio
async def test_a_subagent_call_after_a_compact_keeps_its_own_label(store, monkeypatch):
    who = agent(store)
    start_turn(store, who, index=0, at=datetime.now(UTC) - timedelta(seconds=10))
    start_turn(store, who, index=1, engine_turn_id="compact-engine-turn", command="compact")
    Upstream(monkeypatch, httpx.Response(200, content=completed(), headers=SSE))

    await call(store, who, headers={"x-openai-subagent": "collab_spawn"}, thread="thread-child", turn="child-turn")
    settle(store, who, index=1)

    [record] = rows(store, who.session_id)
    assert (record.turn_index, record.query_source, record.maker) == (1, "subagent", "subagent")


@pytest.mark.asyncio
async def test_two_agents_in_the_same_second_each_keep_their_own_calls(store, monkeypatch):
    first, second = agent(store, name="engine-1"), agent(store, name="engine-2")
    for who in (first, second):
        start_turn(store, who)

    def answer():
        return httpx.Response(200, content=completed(), headers=SSE)

    Upstream(monkeypatch, answer)
    await asyncio.gather(call(store, first, model="gpt-sol-6-1", thread="t-1"),
                         call(store, second, model="glm-flash-5-3", thread="t-2"))
    for who in (first, second):
        settle(store, who)

    assert [(r.requested_model, r.harness_session_id) for r in rows(store, "engine-1")] == [("gpt-sol-6-1", "t-1")]
    assert [(r.requested_model, r.harness_session_id) for r in rows(store, "engine-2")] == [("glm-flash-5-3", "t-2")]


def test_the_reader_keeps_only_the_final_event_across_any_chunking():
    raw = completed(model="gpt-6.1-sol").replace(b"\n\n", b"\r\n\r\n", 1)
    for size in (1, 3, 64, len(raw)):
        reader = FinalEventReader()
        for start in range(0, len(raw), size):
            reader.feed(raw[start:start + size])
        assert (reader.final_type, reader.model) == ("response.completed", "gpt-6.1-sol")
        assert reader.usage is not None and reader.usage.tokens().cache_read == 40


def test_the_reader_skips_an_oversized_event_and_still_reads_the_final_one(monkeypatch):
    monkeypatch.setattr(engine_inference, "MAX_EVENT_BYTES", 1024)
    raw = sse({"type": "response.output_text.delta", "delta": "x" * 5000}) + completed(model="gpt-6.1-sol")
    reader = FinalEventReader()
    for start in range(0, len(raw), 7):
        reader.feed(raw[start:start + 7])
    assert (reader.final_type, reader.model) == ("response.completed", "gpt-6.1-sol")


def test_the_codex_fixture_maps_the_whole_prompt_to_disjoint_lanes():
    tokens = engine_inference.ResponsesUsage.model_validate(usage(reasoning=0)).tokens()
    assert tokens == Tokens(input_uncached=0, cache_read=40, cache_write_unsplit=60, output=10)
    assert engine_inference.ResponsesUsage.model_validate(usage(input_tokens=50)).tokens().input_uncached == 0
