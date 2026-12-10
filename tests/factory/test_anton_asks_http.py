"""An Anton question answered from the Inbox goes through the chat's answer route,
and More time moves Anton's wait and the ask's deadline together."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from anton.core.interaction.elicit import AskAnswer
from anton.core.llm.provider import StreamAskUser, StreamAskUserAnswered
from sqlalchemy.exc import OperationalError

from cowork import app_secret, capability_tokens
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.structured_logging import EVENT_FIELDS
from cowork.factory import ask_routes
from cowork.factory.anton_asks import MORE_TIME_SECONDS, record_more_time
from cowork.factory.anton_events import AntonEvents
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import AGENT_INTERRUPTED, finish_in_transaction
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow
from cowork.factory.notifier import StreamNotifier
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from cowork.streaming.answers import broker
from cowork.streaming.registry import RunHandle, registry
from cowork.streaming.turn_observers import ANSWER_SOURCE_HEADER, ANSWER_SOURCE_INBOX, ASK_USER_EXTENDED_EVENT
from tests._turn_hooks import isolated_hooks
from tests.factory.test_anton_events import (
    QUESTION, REQUEST, AntonTurnDriver, ask_user_call, at, before, first, kinds, launch_anton, tables_holding,
)
from tests.factory.test_ask_http import open_permission
from tests.factory.test_launch_go import BEARER, HANDOFF, OWNER, WINDOW

ANSWER = "/api/v1/responses/answer"
INBOX = {**WINDOW, ANSWER_SOURCE_HEADER: ANSWER_SOURCE_INBOX}
SIGNED_IN = {**WINDOW, FACTORY_SIGNED_IN_HEADER: "1"}
#: What a person types into the Inbox's answer box.
TYPED = "Use the staging replica, not the primary; Maria cleared it with the data team on Tuesday"


class RecordingBuffer:
    """The running turn's stream, as far as More time's live frame reaches it."""

    is_closed = False

    def __init__(self):
        self.frames = []

    async def append(self, type_, data):
        self.frames.append(data["sse"])


@pytest.fixture
def api(factory_home, factory_work_item_project, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    monkeypatch.setattr(capability_tokens, "_records", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769")


@pytest.fixture
async def adapter(factory_home):
    with isolated_hooks():
        adapter = AntonEvents(db_uri=factory_home.db_uri)
        adapter.start()
        adapter.register()
        yield adapter
        adapter.close(timeout=5)
    for handle in list(registry._by_cid.values()):
        handle.task.cancel()
    broker.reset()
    registry.reset()


class WaitingAgent:
    """An Anton agent whose running turn called ``ask_user`` and waits on its question."""

    def __init__(self, *, conversation_id, turn, buffer):
        self.conversation_id = conversation_id
        self.turn = turn
        self.buffer = buffer

    @property
    def body(self):
        return {"conversation_id": self.conversation_id, "question_id": QUESTION}

    async def answered(self, *, answer) -> None:
        """Anton's record of how the question closed, then the turn's end."""
        frames = await self.turn.frames(StreamAskUserAnswered(id=QUESTION, answer=answer))
        self.turn.feed(frames=[frames[at(frames=frames, event_type="response.ask_user_answered")]])
        self.turn.end()


async def waiting_agent(*, store, adapter, project, waits_in_anton=True, user=OWNER) -> WaitingAgent:
    conversation_id = launch_anton(store=store, project=project, user=user)

    async def forever():
        await asyncio.sleep(3600)

    buffer = RecordingBuffer()
    registry._by_cid[conversation_id] = RunHandle(
        conversation_id=conversation_id, turn_id=1, buffer=buffer, task=asyncio.create_task(forever()),
    )
    turn = AntonTurnDriver(adapter=adapter, conversation_id=conversation_id)
    if waits_in_anton:
        broker.open(conversation_id, QUESTION, REQUEST, timeout_s=REQUEST.timeout_s)
    turn.feed(frames=before(frames=await turn.frames(
        *ask_user_call(call_id="call"), StreamAskUser(id=QUESTION, request=REQUEST),
    ), event_type="response.completed"))
    return WaitingAgent(conversation_id=conversation_id, turn=turn, buffer=buffer)


def open_ask(*, store):
    ask, = read_factory_state(db_uri=store.db_uri).open_asks
    return ask


async def test_an_inbox_answer_records_where_and_how_long_but_never_the_typed_text(
    api, adapter, factory_home, factory_work_item_project,
):
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    async with api as client:
        response = await client.post(ANSWER, headers=INBOX, json={**agent.body, "text": TYPED})
    assert response.status_code == 200 and response.json() == {"accepted": True}
    await agent.answered(answer=AskAnswer(status="answered", text=TYPED))
    answered = first(store=factory_home, session_id=agent.conversation_id, kind="ask.answered")
    assert answered.source == "anton_stream"
    assert (answered.data["answered_in"], answered.data["answer_chars"], answered.data["decision"]) == (
        "inbox", len(TYPED), None,
    )
    tool = first(store=factory_home, session_id=agent.conversation_id, kind="tool.used")
    assert (tool.data["tool_name"], tool.data["success"], tool.data["answer_chars"]) == ("ask_user", True, len(TYPED))
    assert tables_holding(store=factory_home, text=TYPED) == []
    assert not any(TYPED in repr(row.data) for row in events_after(db_uri=factory_home.db_uri, after=0))
    assert TYPED not in read_factory_state(db_uri=factory_home.db_uri, owner_user_id=OWNER).model_dump_json()


async def test_an_inbox_pick_records_the_options_label_as_the_decision(
    api, adapter, factory_home, factory_work_item_project,
):
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    async with api as client:
        response = await client.post(ANSWER, headers=INBOX, json={**agent.body, "values": ["pg"]})
    assert response.status_code == 200
    await agent.answered(answer=AskAnswer(status="answered", values=("pg",)))
    answered = first(store=factory_home, session_id=agent.conversation_id, kind="ask.answered")
    assert (answered.data["answered_in"], answered.data["decision"], answered.data["answer_chars"]) == (
        "inbox", "postgres", None,
    )


async def test_an_answer_in_the_agents_chat_records_the_tab(api, adapter, factory_home, factory_work_item_project):
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    async with api as client:
        response = await client.post(ANSWER, headers=WINDOW, json={**agent.body, "values": ["my"]})
    assert response.status_code == 200
    await agent.answered(answer=AskAnswer(status="answered", values=("my",)))
    answered = first(store=factory_home, session_id=agent.conversation_id, kind="ask.answered")
    # The record names the option picked, as an Inbox answer's does.
    assert (answered.data["answered_in"], answered.data["decision"]) == ("tab", "mysql")
    assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []


async def test_a_second_answer_gets_409_and_records_nothing_more(api, adapter, factory_home, factory_work_item_project):
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    async with api as client:
        accepted = await client.post(ANSWER, headers=INBOX, json={**agent.body, "values": ["pg"]})
        again = await client.post(ANSWER, headers=INBOX, json={**agent.body, "values": ["my"]})
        await agent.answered(answer=AskAnswer(status="answered", values=("pg",)))
        late = await client.post(ANSWER, headers=INBOX, json={**agent.body, "values": ["my"]})
    assert (accepted.status_code, again.status_code, late.status_code) == (200, 409, 409)
    assert kinds(store=factory_home, session_id=agent.conversation_id).count("ask.answered") == 1
    answered = first(store=factory_home, session_id=agent.conversation_id, kind="ask.answered")
    assert answered.data["decision"] == "postgres"


@pytest.mark.parametrize("branch", ["question", "handoff"])
async def test_the_factory_answer_route_sends_an_anton_question_to_its_chat(
    api, adapter, factory_home, factory_work_item_project, branch,
):
    """Both branches of the route refuse it: a question's answer, and a hand-off decision."""
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    ask = open_ask(store=factory_home)
    body = ({"answers": {"Which database?": "postgres"}} if branch == "question"
            else {"decision": "not_now", "opened_seq": ask.opened_seq or 1})
    async with api as client:
        response = await client.post(f"/api/v1/factory/asks/{ask.ask_id}/answer", headers=SIGNED_IN, json=body)
    assert response.status_code == 422
    assert response.json() == {"detail": "anton_answers_in_chat", "reason": "anton_answers_in_chat"}
    assert open_ask(store=factory_home).sent_at is None
    assert broker.awaits_answer(conversation_id=agent.conversation_id) is True


async def test_more_time_moves_antons_wait_and_the_asks_deadline_by_five_minutes(
    api, adapter, factory_home, factory_work_item_project,
):
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    ask = open_ask(store=factory_home)
    waits_until = broker.deadline(conversation_id=agent.conversation_id, question_id=QUESTION)
    async with api as client:
        response = await client.post(f"/api/v1/factory/asks/{ask.ask_id}/more-time", headers=SIGNED_IN)
    assert response.status_code == 200
    extended = open_ask(store=factory_home)
    assert response.json()["ask_id"] == ask.ask_id
    moved_to = datetime.fromisoformat(response.json()["expires_at"])
    assert (moved_to - extended.expires_at).total_seconds() == pytest.approx(0, abs=0.01)
    waits_now = broker.deadline(conversation_id=agent.conversation_id, question_id=QUESTION)
    assert waits_now - waits_until == timedelta(seconds=MORE_TIME_SECONDS)
    # One clock: the ask's deadline is the one Anton now waits until.
    assert moved_to == waits_now
    assert (extended.expires_at - ask.expires_at).total_seconds() == pytest.approx(300, abs=5)
    # The chat's open question shows its new deadline at once.
    frame, = agent.buffer.frames
    assert frame.startswith(f"event: {ASK_USER_EXTENDED_EVENT}\n") and QUESTION in frame


async def test_more_time_refuses_a_question_factory_closed_and_leaves_antons_wait(
    api, adapter, factory_home, factory_work_item_project,
):
    """End agent withdrew the ask while the turn's cancel is still on its way, so Anton still waits."""
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    ask = open_ask(store=factory_home)
    waits_until = broker.deadline(conversation_id=agent.conversation_id, question_id=QUESTION)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        finish_in_transaction(session=db, row=db.get(AskRow, ask.ask_id), state="withdrawn",
                              reason=AGENT_INTERRUPTED, source="launcher")
    async with api as client:
        response = await client.post(f"/api/v1/factory/asks/{ask.ask_id}/more-time", headers=SIGNED_IN)
    assert (response.status_code, response.json()) == (409, {"reason": "moved_on"})
    assert broker.deadline(conversation_id=agent.conversation_id, question_id=QUESTION) == waits_until
    assert agent.buffer.frames == []


@pytest.mark.parametrize("closed", ["answered_meanwhile", "sent_meanwhile"])
async def test_more_time_stores_no_deadline_on_an_ask_that_closed_after_antons_wait_moved(
    adapter, factory_home, factory_work_item_project, closed,
):
    """An answer can land between Anton's extension and the ask's write; the write then stores nothing."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    ask = open_ask(store=factory_home)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        row = db.get(AskRow, ask.ask_id)
        if closed == "sent_meanwhile":
            row.sent_at = datetime.now(UTC)
            db.add(row)
        else:
            finish_in_transaction(session=db, row=row, state="answered_in_tab", source="anton_stream")
        stored = row.expires_at
    with pytest.raises(AskError) as refused:
        record_more_time(db_uri=factory_home.db_uri, ask_id=ask.ask_id,
                         expires_at=ask.expires_at + timedelta(seconds=MORE_TIME_SECONDS))
    assert (refused.value.status_code, refused.value.body) == (409, {"reason": "moved_on"})
    with read_transaction(db_uri=factory_home.db_uri) as reader:
        assert reader.get(AskRow, ask.ask_id).expires_at == stored


async def test_more_time_never_moves_the_asks_deadline_back(adapter, factory_home, factory_work_item_project):
    """Two More time requests extend Anton's wait in turn, to D+300 and then
    D+600, but their writes can commit in the other order. The ask keeps the
    later deadline, and the request that committed last is told it."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    ask = open_ask(store=factory_home)
    later = ask.expires_at + timedelta(seconds=2 * MORE_TIME_SECONDS)
    earlier = ask.expires_at + timedelta(seconds=MORE_TIME_SECONDS)

    assert record_more_time(db_uri=factory_home.db_uri, ask_id=ask.ask_id, expires_at=later) == later
    assert record_more_time(db_uri=factory_home.db_uri, ask_id=ask.ask_id, expires_at=earlier) == later
    assert open_ask(store=factory_home).expires_at == later


async def test_more_time_answers_with_the_deadline_the_ask_holds(api, adapter, factory_home, factory_work_item_project):
    """Another window's More time committed a later deadline first. This
    request's receipt and the chat's frame name that one, not its own."""
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    ask = open_ask(store=factory_home)
    held = ask.expires_at + timedelta(seconds=3 * MORE_TIME_SECONDS)
    record_more_time(db_uri=factory_home.db_uri, ask_id=ask.ask_id, expires_at=held)
    async with api as client:
        response = await client.post(f"/api/v1/factory/asks/{ask.ask_id}/more-time", headers=SIGNED_IN)
    assert response.status_code == 200
    assert datetime.fromisoformat(response.json()["expires_at"]) == held
    assert open_ask(store=factory_home).expires_at == held
    frame, = agent.buffer.frames
    assert held.isoformat().replace("+00:00", "Z") in frame


async def test_more_time_needs_the_window_proof(api, adapter, factory_home, factory_work_item_project):
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    ask = open_ask(store=factory_home)
    waits_until = broker.deadline(conversation_id=agent.conversation_id, question_id=QUESTION)
    async with api as client:
        response = await client.post(f"/api/v1/factory/asks/{ask.ask_id}/more-time",
                                     headers={**BEARER, FACTORY_SIGNED_IN_HEADER: "1"})
    assert response.status_code == 403
    assert response.headers["X-Cowork-Reason"] == "window_proof_required"
    assert open_ask(store=factory_home).expires_at == ask.expires_at
    assert broker.deadline(conversation_id=agent.conversation_id, question_id=QUESTION) == waits_until


async def test_more_time_refuses_a_question_that_moved_on(api, adapter, factory_home, factory_work_item_project):
    answered = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    async with api as client:
        await client.post(ANSWER, headers=INBOX, json={**answered.body, "values": ["pg"]})
        await answered.answered(answer=AskAnswer(status="answered", values=("pg",)))
        ask_id = first(store=factory_home, session_id=answered.conversation_id, kind="ask.answered").data["ask_id"]
        closed = await client.post(f"/api/v1/factory/asks/{ask_id}/more-time", headers=SIGNED_IN)
        # Anton stopped waiting before its record of the close reached Factory.
        gone = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project,
                                   waits_in_anton=False)
        ask = open_ask(store=factory_home)
        unheard = await client.post(f"/api/v1/factory/asks/{ask.ask_id}/more-time", headers=SIGNED_IN)
    assert (closed.status_code, closed.json()) == (409, {"reason": "moved_on"})
    assert (unheard.status_code, unheard.json()) == (409, {"reason": "moved_on"})
    assert open_ask(store=factory_home).expires_at == ask.expires_at
    assert gone.buffer.frames == []


async def test_more_time_is_for_anton_questions_only(api, adapter, factory_home):
    open_permission(db_uri=factory_home.db_uri)
    async with api as client:
        response = await client.post("/api/v1/factory/asks/permission/more-time", headers=SIGNED_IN)
        unknown = await client.post("/api/v1/factory/asks/unknown/more-time", headers=SIGNED_IN)
    assert (response.status_code, response.json()) == (422, {"detail": "anton_only", "reason": "anton_only"})
    assert unknown.status_code == 404


async def test_more_time_never_extends_another_accounts_question(api, adapter, factory_home, factory_work_item_project):
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project,
                                user="another-account")
    ask = open_ask(store=factory_home)
    waits_until = broker.deadline(conversation_id=agent.conversation_id, question_id=QUESTION)
    async with api as client:
        response = await client.post(f"/api/v1/factory/asks/{ask.ask_id}/more-time", headers=SIGNED_IN)
    assert (response.status_code, response.json()) == (404, {"detail": "Ask not found"})
    assert broker.deadline(conversation_id=agent.conversation_id, question_id=QUESTION) == waits_until
    assert open_ask(store=factory_home).expires_at == ask.expires_at
    assert agent.buffer.frames == []


@pytest.fixture
def state_changes(monkeypatch) -> list[str]:
    """Each wake that asks the open windows to reload the snapshot."""
    changes: list[str] = []
    monkeypatch.setattr(StreamNotifier, "publish_state_change", lambda self: changes.append("reload"))
    return changes


async def test_more_time_asks_every_window_to_reload_once_and_a_refusal_asks_none(
    api, adapter, factory_home, factory_work_item_project, state_changes,
):
    """More time stores the deadline with no event, so this wake is what moves
    the deadline in the Inbox and the agent's card in every other window."""
    # Anton no longer waits on this one, so More time refuses it.
    gone = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project,
                               waits_in_anton=False)
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    open_permission(db_uri=factory_home.db_uri)

    def ask_id(*, of: WaitingAgent) -> str:
        return first(store=factory_home, session_id=of.conversation_id, kind="ask.opened").data["ask_id"]

    async with api as client:
        refusals = [
            await client.post("/api/v1/factory/asks/unknown/more-time", headers=SIGNED_IN),
            await client.post(f"/api/v1/factory/asks/{ask_id(of=gone)}/more-time", headers=SIGNED_IN),
            await client.post("/api/v1/factory/asks/permission/more-time", headers=SIGNED_IN),
        ]
        assert [response.status_code for response in refusals] == [404, 409, 422]
        assert state_changes == []
        response = await client.post(f"/api/v1/factory/asks/{ask_id(of=agent)}/more-time", headers=SIGNED_IN)
    assert response.status_code == 200
    assert state_changes == ["reload"]


async def test_more_time_whose_write_failed_still_names_the_deadline_anton_waits_until(
    api, adapter, factory_home, factory_work_item_project, monkeypatch, caplog, state_changes,
):
    """Anton's wait already moved when the ask's write fails. The receipt and
    the chat's frame name the deadline Anton now waits until, so the window
    counts down to the time the question really closes."""
    agent = await waiting_agent(store=factory_home, adapter=adapter, project=factory_work_item_project)
    ask = open_ask(store=factory_home)

    def locked(**kwargs):
        raise OperationalError("UPDATE asks", {}, Exception("database is locked"))

    monkeypatch.setattr(ask_routes, "record_more_time", locked)
    with caplog.at_level(logging.ERROR, logger="cowork.factory.ask_routes"):
        async with api as client:
            response = await client.post(f"/api/v1/factory/asks/{ask.ask_id}/more-time", headers=SIGNED_IN)
    assert response.status_code == 200
    waits_now = broker.deadline(conversation_id=agent.conversation_id, question_id=QUESTION)
    assert datetime.fromisoformat(response.json()["expires_at"]) == waits_now
    frame, = agent.buffer.frames
    assert waits_now.isoformat().replace("+00:00", "Z") in frame
    # The ask keeps its stored deadline, and no window is asked to reload a change that was not stored.
    assert open_ask(store=factory_home).expires_at == ask.expires_at
    assert state_changes == []
    failure, = [record for record in caplog.records if record.name == "cowork.factory.ask_routes"]
    assert (failure.event, failure.operation) == ("operation_failed", "record_more_time")
    assert (failure.ask_id, failure.conversation_id) == (ask.ask_id, agent.conversation_id)
    # The JSON log keeps only the fields it names, so the line prints the ask it failed for.
    assert {"ask_id", "conversation_id"} <= EVENT_FIELDS
