"""A Codex engine's own approvals and questions open Factory asks, and the Inbox answers them through the engine.

Start work, Answer and PR review launch Read only and can't leave it, so Cowork
declines each of their approvals before a card. The approval tests launch a
Build, which starts supervised on its branch worktree, and one test answers a
Build's own first approval.

These tests drive a FakeEngine, which raises an approval whatever its task's
mode.
"""

import asyncio
import errno
import json
import logging
import shlex
import threading
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.coding.approvals import ApprovalBroker
from cowork.coding.contracts import (
    ApprovalDecision, CodingEvent, CodingSession, EventType, PermissionMode, SessionStatus, SessionUpdateRequest,
    TaskWorkspace, WorkspaceKind,
)
from cowork.coding.engines.codex_events import map_codex_notification
from cowork.coding.project_models import RepositoryResource
from cowork.coding.questions import PendingQuestion, QuestionBroker, QuestionResponse
from cowork.coding.service_questions import USER_INPUT_METHOD
from cowork.coding.store import CodingStore
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, AskOption, AskQuestion, Grant
from cowork.factory.contract import GO_CHECK_PATH, STOP_NOW_PATH, STOP_OBSERVATION_PATH
from cowork.factory import engine_asks
from cowork.factory.engine_asks import EngineAsks, _in_own_folder, shell_script
from cowork.factory.engine_events import EngineEventAdapter
from cowork.factory.event_stream import events_after
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.permission_choices import PermissionChoice
from cowork.factory.models import AskRow, EngineAdapterCursor
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_ask_broker import Hold
from tests.factory.test_engine_events import launch as launch_record, source, task as code_task
from tests.factory.test_engine_launch import _go, _prepare, _start, local_engine  # noqa: F401 - shared running engine.
from tests.factory.test_handoff_answers import _branch_start, _gate, _only_card, _start_item
from tests.factory.test_launch_go import BEARER, DESKTOP, WINDOW
from tests.factory.test_start_box import api, body  # noqa: F401 - shared HTTP and Start fixtures.
from tests.factory.test_worktrees import make_repository
from tests.support.coding.service_fakes import CREDS, wait_for_status, wait_for_turn_thread
from tests.test_coding_command_approvals import METHOD, request

QUESTIONS = {"questions": [
    {"id": "parser", "header": "Parser", "question": "Which parser?", "isOther": False,
     "options": [{"label": "fast", "description": "Quick"}, {"label": "strict", "description": "Careful"}]},
    {"id": "notes", "header": "Notes", "question": "Anything else?", "isOther": True},
]}
#: The most questions the engine asks at once.
THREE_QUESTIONS = {"questions": [
    *QUESTIONS["questions"],
    {"id": "scope", "header": "Scope", "question": "Which scope?", "isOther": False,
     "options": [{"label": "all"}, {"label": "one"}]},
]}


class AskingTurns:
    """Makes a FakeEngine's next turn raise each queued approval or question in order, and wait for its answer."""

    def __init__(self, engine) -> None:
        self.queued: list[tuple[str, dict]] = []
        self.replies: list[dict] = []
        opened = engine.open_session

        def open_session(**kwargs):
            runtime = opened(**kwargs)
            handler = kwargs["approval_handler"]
            events = runtime.events

            def asking(turn_id):
                queued, self.queued = self.queued, []
                for method, params in queued:
                    # An approval with no cwd of its own runs in the agent's folder, as Codex's do.
                    if method == METHOD and params.get("cwd") is None:
                        params = {**params, "cwd": str(kwargs["workspace"])}
                    self.replies.append(handler(method, params))
                yield from events(turn_id)

            runtime.events = asking
            return runtime

        engine.open_session = open_session

    def approval(self, script: str, **updates) -> None:
        """Queue Codex's approval of ``script``, which runs in the agent's folder unless ``updates`` name a cwd."""
        self.queued.append((METHOD, request(script, **{"cwd": None, **updates})))

    def question(self, params: dict = QUESTIONS) -> None:
        self.queued.append((USER_INPUT_METHOD, params))


def until(predicate, *, timeout: float = 10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    value = predicate()
    assert value
    return value


def asks_of(*, db_uri: str, session_id: str) -> list[AskRow]:
    with read_transaction(db_uri=db_uri) as db:
        return list(db.exec(select(AskRow).where(AskRow.session_id == session_id).order_by(AskRow.opened_seq)))


def ask_events(*, db_uri: str, session_id: str):
    return [event for event in events_after(db_uri=db_uri, after=0)
            if event.session_id == session_id and event.kind.startswith("ask.")]


def drained(*, db_uri: str, store: CodingStore, session_id: str) -> bool:
    with read_transaction(db_uri=db_uri) as db:
        cursor = db.get(EngineAdapterCursor, session_id)
    return cursor is not None and cursor.last_seq >= store.last_event_sequence(session_id=session_id)


def stop_adapter(*, service) -> None:
    """Stop the engine adapter's thread, so it reads none of the task's records written after this call.

    The thread ends once the drain it may be running returns, and Code stops
    signaling it, so no drain is left to read a later record. The test drains
    the task itself afterwards.
    """
    adapter = service.engine_events
    adapter.close()
    adapter._thread.join(timeout=30)
    assert not adapter._thread.is_alive()


async def open_asks(*, db_uri: str, session_id: str, count: int = 1) -> list[AskRow]:
    def opened():
        rows = [row for row in asks_of(db_uri=db_uri, session_id=session_id) if row.state == "open"]
        return rows if len(rows) == count else None
    return await asyncio.to_thread(until, opened)


async def launched_agent(*, client, body, home, service) -> str:
    """Start a work item on the local engine and wait for its Start turn to end."""
    (home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    session_id = str(uuid4())
    receipt = await _start(client=client, body=body)
    await _prepare(client=client, receipt=receipt, session_id=session_id)
    launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
    assert launched.status_code == 200, launched.text
    await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    await asyncio.to_thread(wait_for_turn_thread, session_id)
    return session_id


@pytest.fixture
def launched_writer(tmp_path, add_work_item_project_resources):
    """Start a Build on its branch worktree and wait for its Start turn to end.

    A writer starts supervised, so the engine's approvals open cards.
    """
    async def launch(*, client, body, home, service) -> str:
        original = make_repository(tmp_path, "parser")
        add_work_item_project_resources(RepositoryResource(
            id="parser", name="parser", source_url="https://github.com/example/parser",
            local_path=str(original), default_branch="staging",
        ))
        pick = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}
        item_id, _ = await _start_item(client, body, "feature")
        gate_id = await _gate(client, item_id)
        card = _only_card(home)
        assert (await _branch_start(client, card, pick=pick, name="wi-branch")).status_code == 200
        session_id = str(uuid4())
        prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            "work_item_id": item_id, "session_id": session_id, "flow_agent": "build", "env": {},
            "ask_id": gate_id, "opened_seq": card.opened_seq, "expected_holder_session_id": None,
        })
        assert prepared.status_code == 200, prepared.text
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
            "session_id": session_id, "ask_id": gate_id, "harness": "codex_engine", "telemetry": "cowork",
            "harness_version": None, "expected_opened_seq": card.opened_seq,
        })
        assert go.status_code == 200, go.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
        await asyncio.to_thread(wait_for_turn_thread, session_id)
        return session_id
    return launch


async def set_permission(*, service, session_id: str, mode: PermissionMode) -> None:
    await asyncio.to_thread(service.update_session_config, session_id, SessionUpdateRequest(permission_mode=mode))


async def next_turn(*, service, session_id: str, prompt: str = "Go on") -> None:
    await asyncio.to_thread(service.submit_turn, session_id, prompt, CREDS)


def answer_path(ask_id: str) -> str:
    return f"/api/v1/factory/asks/{ask_id}/answer"


async def test_inbox_allow_once_reaches_the_engine_and_the_ask_ends_answered_by_the_inbox(api, body, local_engine, factory_home, launched_writer):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        turns.approval("curl -sI https://example.com")
        await next_turn(service=service, session_id=session_id, prompt="Check the site")
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        state = (await client.get("/api/v1/factory/state", headers=BEARER)).json()
        shown, = [row for row in state["open_asks"] if row["session_id"] == session_id]
        assert (shown["source"], shown["harness"], shown["kind"], shown["answerable_in"]) == (
            "engine", "codex_engine", "permission", ["inbox", "tab"],
        )
        assert shown["work_item_id"] is not None and shown["expiry_effect"] == "deny"
        assert Grant.model_validate(ask.grant) == Grant(type="command", command="curl -sI https://example.com")
        pending = service.get_session(session_id).pending_approval
        assert ask.question_id == pending.id
        assert ask.expires_at - ask.opened_at == timedelta(seconds=service.approvals.timeout)
        # The engine proposed no prefix this command starts with, so the card offers no session choice, and a
        # Claude Code choice or a note is never an engine's answer.
        for refused in ({"decision": "allow_session"}, {"decision": "allow_rule"},
                        {"decision": "deny", "note": "Not that site."}):
            answer = await client.post(answer_path(ask.ask_id), headers=WINDOW, json=refused)
            assert answer.status_code == 422, refused
        allowed = await client.post(answer_path(ask.ask_id), headers=WINDOW, json={"decision": "allow_once"})
        assert allowed.status_code == 200, allowed.text
        assert allowed.json()["state"] == "open" and allowed.json()["sent_at"]
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    closed = await asyncio.to_thread(until, lambda: next(
        (row for row in asks_of(db_uri=uri, session_id=session_id) if row.state != "open"), None,
    ))
    assert (closed.state, closed.decision, closed.answered_in) == ("answered", "allow_once", "inbox")
    assert turns.replies == [{"decision": "accept"}]
    resolved = [event for event in service.store.events_after(session_id) if event.title == "Approval resolved"]
    assert [event.data["decision"] for event in resolved] == ["approve_once"]
    opened, answered = ask_events(db_uri=uri, session_id=session_id)
    assert (opened.kind, answered.kind, answered.source) == ("ask.opened", "ask.answered", "engine")
    assert (answered.data["decision"], answered.data["answered_in"]) == ("allow_once", "inbox")


async def test_the_inbox_allows_an_engine_command_for_the_session_by_the_rule_the_card_shows(
    api, body, local_engine, factory_home, launched_writer,
):
    """Code mode's Always allow, on the card: the engine keeps the prefix it proposed for the rest of the task."""
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        turns.approval("npm test")
        await next_turn(service=service, session_id=session_id)
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        assert Grant.model_validate(ask.grant) == Grant(type="command", command="npm test", choices=[
            PermissionChoice(decision="allow_session", keeps=["npm test"], warning="editable_scripts")])
        assert service.get_session(session_id).pending_approval.session_rule == "npm test"
        allowed = await client.post(answer_path(ask.ask_id), headers=WINDOW, json={"decision": "allow_session"})
        assert allowed.status_code == 200, allowed.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
        await asyncio.to_thread(wait_for_turn_thread, session_id)
        # The same prefix with other literal arguments runs with no card.
        turns.approval("npm test -- --reporter=verbose")
        await next_turn(service=service, session_id=session_id)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    await asyncio.to_thread(until, lambda: drained(db_uri=uri, store=service.store, session_id=session_id))
    assert turns.replies == [{"decision": "accept"}, {"decision": "accept"}]
    row, = asks_of(db_uri=uri, session_id=session_id)
    assert (row.state, row.decision, row.answered_in) == ("answered", "allow_session", "inbox")
    resolved = [event for event in service.store.events_after(session_id) if event.title == "Approval resolved"]
    assert [event.data["decision"] for event in resolved] == ["approve_session"]


async def test_a_supervised_builds_own_first_approval_reaches_the_engine_from_the_inbox(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    """Build launches supervised, so its Start turn's command asks for approval with no mode switch."""
    service, engine = local_engine
    original = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(original), default_branch="staging",
    ))
    pick = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        gate_id = await _gate(client, item_id)
        card = _only_card(factory_home)
        assert card.proposal.flow_agent == "build"
        assert (await _branch_start(client, card, pick=pick, name="wi-branch")).status_code == 200
        session_id = str(uuid4())
        # A writer's folder is the work item's branch worktree, prepared from its approved Start.
        prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            "work_item_id": item_id, "session_id": session_id, "flow_agent": "build", "env": {},
            "ask_id": gate_id, "opened_seq": card.opened_seq, "expected_holder_session_id": None,
        })
        assert prepared.status_code == 200, prepared.text
        turns = AskingTurns(engine)
        turns.approval("npm test")
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
            "session_id": session_id, "ask_id": gate_id, "harness": "codex_engine", "telemetry": "cowork",
            "harness_version": None, "expected_opened_seq": card.opened_seq,
        })
        assert go.status_code == 200, go.text
        ask, = await open_asks(db_uri=factory_home.db_uri, session_id=session_id)
        assert (ask.source, ask.kind, ask.answerable_in) == ("engine", "permission", ["inbox", "tab"])
        allowed = await client.post(answer_path(ask.ask_id), headers=WINDOW, json={"decision": "allow_once"})
        assert allowed.status_code == 200, allowed.text
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    assert task.permission_mode == PermissionMode.supervised
    assert turns.replies == [{"decision": "accept"}]


async def test_inbox_answers_an_engine_question_and_keeps_only_the_typed_length(api, body, local_engine, factory_home):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    note = "private note for the engine"
    async with api as client:
        session_id = await launched_agent(client=client, body=body, home=factory_home, service=service)
        turns.question(THREE_QUESTIONS)
        await next_turn(service=service, session_id=session_id)
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        assert (ask.source, ask.kind, ask.expiry_effect, ask.secret, ask.answerable_in) == (
            "engine", "question", "no_answer", False, ["inbox", "tab"],
        )
        assert ask.questions == [
            {"text": "Which parser?", "multi_select": False, "is_other": False, "options": [
                {"label": "fast", "description": "Quick"}, {"label": "strict", "description": "Careful"},
            ]},
            {"text": "Anything else?", "options": [], "multi_select": False, "is_other": True},
            {"text": "Which scope?", "multi_select": False, "is_other": False, "options": [
                {"label": "all", "description": None}, {"label": "one", "description": None},
            ]},
        ]
        assert ask.question_id == service.get_session(session_id).pending_question.id
        assert ask.expires_at - ask.opened_at == timedelta(seconds=service.questions.timeout)
        path = answer_path(ask.ask_id)
        for refused in (
            # Two answers to one question.
            [{"index": 0, "values": ["fast"]}, {"index": 0, "values": ["strict"]}, {"index": 1, "text": "x"},
             {"index": 2, "values": ["all"]}],
            # Typed text on a question that takes one of its options only.
            [{"index": 0, "text": "my own parser"}, {"index": 1, "text": "x"}, {"index": 2, "values": ["all"]}],
            # Longer than the engine takes.
            [{"index": 0, "values": ["fast"]}, {"index": 1, "text": "x" * 8_001}, {"index": 2, "values": ["all"]}],
            # No answer to the third question.
            [{"index": 0, "values": ["fast"]}, {"index": 1, "text": "x"}],
        ):
            response = await client.post(path, headers=WINDOW, json={"answers": refused})
            assert response.status_code == 422, response.text
            assert asks_of(db_uri=uri, session_id=session_id)[0].sent_at is None and turns.replies == []
        picked = await client.post(path, headers=WINDOW, json={"answers": [
            {"index": 1, "text": note}, {"index": 2, "values": ["one"]}, {"index": 0, "values": ["strict"]},
        ]})
        assert picked.status_code == 200, picked.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    assert turns.replies == [{"answers": {
        "parser": {"answers": ["strict"]}, "notes": {"answers": [note]}, "scope": {"answers": ["one"]},
    }}]
    closed = await asyncio.to_thread(until, lambda: next(
        (row for row in asks_of(db_uri=uri, session_id=session_id) if row.state != "open"), None,
    ))
    assert (closed.state, closed.answered_in, closed.decision, closed.answer_chars, closed.answer_text) == (
        "answered", "inbox", "strict, one", len(note), None,
    )
    recorded = ask_events(db_uri=uri, session_id=session_id)
    assert [event.kind for event in recorded] == ["ask.opened", "ask.answered"]
    assert note not in json.dumps([event.data for event in recorded])


async def test_the_chat_answers_first_and_the_inbox_gets_moved_on_then_reaches_no_broker(
    api, body, local_engine, factory_home, launched_writer, monkeypatch,
):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        turns.approval("make test")
        await next_turn(service=service, session_id=session_id)
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        reached = []
        resolve = service.approvals.resolve

        def counted(*args):
            reached.append(args)
            return resolve(*args)

        # Keep the adapter from reading the Chat's answer until the Inbox has tried.
        await asyncio.to_thread(stop_adapter, service=service)
        pending = service.get_session(session_id).pending_approval
        await asyncio.to_thread(service.resolve_approval, session_id, pending.id, ApprovalDecision.deny)
        monkeypatch.setattr(service.approvals, "resolve", counted)
        for _ in range(2):
            moved_on = await client.post(answer_path(ask.ask_id), headers=WINDOW, json={"decision": "allow_once"})
            assert (moved_on.status_code, moved_on.json()) == (409, {"reason": "moved_on"})
            row, = asks_of(db_uri=uri, session_id=session_id)
            assert (row.state, row.sent_at, row.decision, row.answer_chars) == ("open", None, None, None)
        assert len(reached) == 2
        await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
        row, = asks_of(db_uri=uri, session_id=session_id)
        assert (row.state, row.answered_in, row.decision) == ("answered_in_tab", "tab", None)
        late = await client.post(answer_path(ask.ask_id), headers=WINDOW, json={"decision": "allow_once"})
        assert (late.status_code, late.json()) == (409, {"state": "answered_in_tab"})
        assert len(reached) == 2
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    assert turns.replies == [{"decision": "decline"}]
    assert [(event.kind, event.data["answered_in"]) for event in ask_events(db_uri=uri, session_id=session_id)[1:]] == [
        ("ask.answered", "tab"),
    ]


async def test_the_chat_answers_a_question_first_and_the_inbox_gets_moved_on(api, body, local_engine, factory_home, monkeypatch):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_agent(client=client, body=body, home=factory_home, service=service)
        turns.question()
        await next_turn(service=service, session_id=session_id)
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        reached = []
        resolve = service.questions.resolve

        def counted(*args):
            reached.append(args)
            return resolve(*args)

        # Keep the adapter from reading the Chat's answer until the Inbox has tried.
        await asyncio.to_thread(stop_adapter, service=service)
        pending = service.get_session(session_id).pending_question
        chat = QuestionResponse(answers={"parser": ["fast"], "notes": ["from the chat"]})
        await asyncio.to_thread(service.answer_question, session_id, pending.id, chat)
        monkeypatch.setattr(service.questions, "resolve", counted)
        inbox = {"answers": [{"index": 0, "values": ["strict"]}, {"index": 1, "text": "from the inbox"}]}
        moved_on = await client.post(answer_path(ask.ask_id), headers=WINDOW, json=inbox)
        assert (moved_on.status_code, moved_on.json()) == (409, {"reason": "moved_on"})
        row, = asks_of(db_uri=uri, session_id=session_id)
        assert (row.state, row.sent_at, row.decision, row.answer_chars) == ("open", None, None, None)
        assert len(reached) == 1
        await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
        row, = asks_of(db_uri=uri, session_id=session_id)
        # The Chat's answer, not the Inbox's picks, settled the question.
        assert (row.state, row.answered_in, row.decision, row.answer_chars) == ("answered_in_tab", "tab", None, None)
        late = await client.post(answer_path(ask.ask_id), headers=WINDOW, json=inbox)
        assert (late.status_code, late.json()) == (409, {"state": "answered_in_tab"})
        assert len(reached) == 1
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    assert turns.replies == [{"answers": {"parser": {"answers": ["fast"]}, "notes": {"answers": ["from the chat"]}}}]
    assert [event.kind for event in ask_events(db_uri=uri, session_id=session_id)] == ["ask.opened", "ask.answered"]


INBOX_ANSWERS = {
    "approval": {"decision": "allow_once"},
    "question": {"answers": [{"index": 0, "values": ["strict"]}, {"index": 1, "text": "from the inbox"}]},
}


async def engine_asks_once(*, service, turns: AskingTurns, session_id: str, kind: str):
    """Make the agent's next turn raise one approval or question, and return the engine broker that waits on it."""
    if kind == "approval":
        turns.approval("curl -sI https://example.com")
    else:
        turns.question()
    await next_turn(service=service, session_id=session_id)
    return service.approvals if kind == "approval" else service.questions


@pytest.mark.parametrize(("kind", "decision", "reply"), [
    ("approval", "allow_once", {"decision": "accept"}),
    ("question", "strict", {"answers": {"parser": {"answers": ["strict"]}, "notes": {"answers": ["from the inbox"]}}}),
])
async def test_a_read_that_fails_after_the_engine_took_the_inbox_answer_still_ends_answered_by_the_inbox(
    api, body, local_engine, factory_home, launched_writer, monkeypatch, kind, decision, reply,
):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        broker = await engine_asks_once(service=service, turns=turns, session_id=session_id, kind=kind)
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        # The engine's broker takes the answer, and then the next read of the task on that thread fails.
        failing: set[int] = set()
        resolve, load_session = broker.resolve, service.store.load_session

        def resolve_then_fail_the_next_read(*args):
            result = resolve(*args)
            failing.add(threading.get_ident())
            return result

        def load(session_id):
            if threading.get_ident() in failing:
                failing.discard(threading.get_ident())
                raise OSError(errno.EMFILE, "Too many open files")
            return load_session(session_id)

        monkeypatch.setattr(broker, "resolve", resolve_then_fail_the_next_read)
        monkeypatch.setattr(service.store, "load_session", load)
        answered = await client.post(answer_path(ask.ask_id), headers=WINDOW, json=INBOX_ANSWERS[kind])
        failing.clear()
        assert answered.status_code == 200, answered.text
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    assert turns.replies == [reply]
    await asyncio.to_thread(until, lambda: drained(db_uri=uri, store=service.store, session_id=session_id))
    row, = asks_of(db_uri=uri, session_id=session_id)
    assert (row.state, row.answered_in, row.decision) == ("answered", "inbox", decision)
    assert [(event.kind, event.data.get("answered_in"), event.data.get("decision"))
            for event in ask_events(db_uri=uri, session_id=session_id)] == [
        ("ask.opened", None, None), ("ask.answered", "inbox", decision),
    ]


@pytest.mark.parametrize("failure", ["before_the_record", "after_the_record", "code_holds_no_card"])
@pytest.mark.parametrize(("kind", "reply"), [("approval", {"decision": "decline"}), ("question", {"answers": {}})])
async def test_a_store_that_fails_while_the_engine_records_the_inbox_answer_withdraws_the_ask(
    api, body, local_engine, factory_home, launched_writer, monkeypatch, caplog, kind, reply, failure,
):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        broker = await engine_asks_once(service=service, turns=turns, session_id=session_id, kind=kind)
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        # Code's record of the Inbox's answer fails, before or after it wrote the
        # record, or Code refuses it because its saved card is gone. The broker
        # then drops its waiter and hands the engine a decline or an empty
        # answer, as it does for any failed record.
        failures = [failure]
        on_close = broker._on_close

        def record(*args):
            if not failures:
                return on_close(*args)
            match failures.pop():
                case "code_holds_no_card":
                    current = service.store.load_session(session_id)
                    current.pending_approval = current.pending_question = None
                    service.store.save_session(current)
                    return on_close(*args)
                case "after_the_record":
                    on_close(*args)
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(broker, "_on_close", record)
        with caplog.at_level(logging.WARNING, logger="cowork.factory.engine_asks"):
            lost = await client.post(answer_path(ask.ask_id), headers=WINDOW, json=INBOX_ANSWERS[kind])
        assert (lost.status_code, lost.json()) == (409, {"reason": "hold_lost"})
        row, = asks_of(db_uri=uri, session_id=session_id)
        assert (row.state, row.decision, row.answer_chars) == ("withdrawn", None, None)
        logged = [record for record in caplog.records if record.name == "cowork.factory.engine_asks"]
        assert [(record.levelno, record.getMessage(), record.exc_info and record.exc_info[0], record.session_id)
                for record in logged] == [{
                    "code_holds_no_card": (
                        logging.WARNING, "Code no longer holds the card the Codex engine closed for an Inbox answer",
                        None, session_id,
                    ),
                }.get(failure, (logging.ERROR, "Could not hand an Inbox answer to the Codex engine", OSError, session_id))]
        # Nothing waits in the agent's Chat any more, so no card is left for it.
        with pytest.raises(KeyError):
            if kind == "approval":
                await asyncio.to_thread(service.resolve_approval, session_id, ask.question_id, ApprovalDecision.approve_once)
            else:
                chat = QuestionResponse(answers={"parser": ["fast"], "notes": ["from the chat"]})
                await asyncio.to_thread(service.answer_question, session_id, ask.question_id, chat)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
        state = (await client.get("/api/v1/factory/state", headers=BEARER)).json()
        assert [shown for shown in state["open_asks"] if shown["session_id"] == session_id] == []
    assert turns.replies == [reply]
    await asyncio.to_thread(until, lambda: drained(db_uri=uri, store=service.store, session_id=session_id))
    # A record of the answer that Code wrote before the failure reaches the
    # adapter only after the withdrawal, so it closes nothing.
    answer_record = {
        "approval": ("Approval resolved", {"approvalId": ask.question_id, "decision": "approve_once"}),
        "question": ("Your answers", {"questionId": ask.question_id}),
    }[kind]
    assert [(event.title, event.data) for event in service.store.events_after(session_id)
            if event.title == answer_record[0]] == ([answer_record] if failure == "after_the_record" else [])
    assert [(event.kind, event.data.get("reason")) for event in ask_events(db_uri=uri, session_id=session_id)] == [
        ("ask.opened", None), ("ask.withdrawn", "Hold lost"),
    ]


async def test_the_engines_own_deadlines_expire_an_approval_and_a_question(api, body, local_engine, factory_home, launched_writer, monkeypatch):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    monkeypatch.setattr(service.approvals, "_timeout", 1.0)
    monkeypatch.setattr(service.questions, "_timeout", 1.5)
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        turns.approval("make test")
        turns.question()
        await next_turn(service=service, session_id=session_id)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=15)
    await asyncio.to_thread(until, lambda: drained(db_uri=uri, store=service.store, session_id=session_id))
    approval, question = asks_of(db_uri=uri, session_id=session_id)
    assert (approval.kind, approval.state, approval.answered_in) == ("permission", "expired", None)
    assert (question.kind, question.state, question.answered_in) == ("question", "expired", None)
    assert approval.expires_at - approval.opened_at == timedelta(seconds=1.0)
    assert question.expires_at - question.opened_at == timedelta(seconds=1.5)
    assert turns.replies == [{"decision": "decline"}, {"answers": {}}]
    assert [event.kind for event in ask_events(db_uri=uri, session_id=session_id)] == [
        "ask.opened", "ask.expired", "ask.opened", "ask.expired",
    ]
    # Code tags its own timer's cancel, and its Chat shows the same record as before.
    canceled, = [event for event in service.store.events_after(session_id) if event.data.get("questionId")
                  and event.title == "Question cancelled"]
    assert (canceled.type, canceled.text, canceled.data) == (
        EventType.session, "The question was cancelled.", {"questionId": question.question_id, "status": "expired"},
    )


async def test_the_engines_next_approval_opens_its_own_card_after_the_first_closes(api, body, local_engine, factory_home, launched_writer):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        turns.approval("make test")
        turns.approval("make lint")
        await next_turn(service=service, session_id=session_id)
        first, = await open_asks(db_uri=uri, session_id=session_id)
        assert Grant.model_validate(first.grant).command == "make test"
        assert (await client.post(answer_path(first.ask_id), headers=WINDOW, json={"decision": "allow_once"})).status_code == 200
        second = await asyncio.to_thread(until, lambda: next((
            row for row in asks_of(db_uri=uri, session_id=session_id) if row.ask_id != first.ask_id and row.state == "open"
        ), None))
        assert Grant.model_validate(second.grant).command == "make lint"
        assert [row.state for row in asks_of(db_uri=uri, session_id=session_id)] == ["answered", "open"]
        assert (await client.post(answer_path(second.ask_id), headers=WINDOW, json={"decision": "deny"})).status_code == 200
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    await asyncio.to_thread(until, lambda: drained(db_uri=uri, store=service.store, session_id=session_id))
    assert [(row.state, row.decision) for row in asks_of(db_uri=uri, session_id=session_id)] == [
        ("answered", "allow_once"), ("answered", "deny"),
    ]
    assert turns.replies == [{"decision": "accept"}, {"decision": "decline"}]


async def test_read_only_and_remembered_grants_open_no_card(api, body, local_engine, factory_home, launched_writer):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        # Paused in Read only, the writer's engine declines this before any card.
        await set_permission(service=service, session_id=session_id, mode=PermissionMode.read_only)
        turns.approval("npm test")
        await next_turn(service=service, session_id=session_id)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
        await asyncio.to_thread(wait_for_turn_thread, session_id)
        assert turns.replies == [{"decision": "decline"}]
        assert any(event.title == "Declined: this task is Read only" for event in service.store.events_after(session_id))
        await set_permission(service=service, session_id=session_id, mode=PermissionMode.supervised)
        turns.approval("npm test")
        await next_turn(service=service, session_id=session_id)
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        # The agent's Chat keeps its "Always allow".
        pending = service.get_session(session_id).pending_approval
        await asyncio.to_thread(service.resolve_approval, session_id, pending.id, ApprovalDecision.approve_session)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
        await asyncio.to_thread(wait_for_turn_thread, session_id)
        turns.approval("npm test -- --reporter=verbose")
        await next_turn(service=service, session_id=session_id)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    await asyncio.to_thread(until, lambda: drained(db_uri=uri, store=service.store, session_id=session_id))
    assert turns.replies == [{"decision": "decline"}, {"decision": "accept"}, {"decision": "accept"}]
    assert [(row.ask_id, row.state) for row in asks_of(db_uri=uri, session_id=session_id)] == [(ask.ask_id, "answered_in_tab")]
    assert [event.kind for event in ask_events(db_uri=uri, session_id=session_id)] == ["ask.opened", "ask.answered"]


async def test_stop_now_withdraws_the_turns_open_engine_approval(api, body, local_engine, factory_home, launched_writer):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        turns.approval("make deploy")
        await next_turn(service=service, session_id=session_id)
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        # The agent waits on the ask, so Stop now first offers to interrupt it.
        waiting = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id})
        assert waiting.status_code == 200 and waiting.json()["commands"] == [], waiting.text
        target = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id, "interrupt_pending": True})
        assert target.status_code == 200, target.text
        command, = target.json()["commands"]

        async def observe(outcome):
            response = await client.post(STOP_OBSERVATION_PATH, headers=DESKTOP, json={
                "session_id": session_id, "attempt_id": command["attempt_id"], "outcome": outcome,
                "at": datetime.now(UTC).isoformat(),
            })
            assert response.status_code == 204, response.text

        await observe("authorized")
        cancel = await client.post(f"/api/v1/coding/sessions/{session_id}/cancel", headers=WINDOW,
                                   json={"expected_turn_id": command["engine_turn_id"]})
        assert cancel.status_code == 200, cancel.text
        await observe("dispatched")
        await asyncio.to_thread(wait_for_turn_thread, session_id)
    await asyncio.to_thread(until, lambda: drained(db_uri=uri, store=service.store, session_id=session_id))
    # The Stop's own deny follows its "Stopping task" marker, so it is never the user's answer.
    titles = [event.title for event in service.store.events_after(session_id)]
    assert titles.index("Stopping task") < titles.index("Approval resolved")
    assert turns.replies == [{"decision": "decline"}]
    opened, withdrawn = ask_events(db_uri=uri, session_id=session_id)
    assert (opened.data["ask_id"], withdrawn.kind, withdrawn.data["reason"]) == (ask.ask_id, "ask.withdrawn", "Agent interrupted")
    assert asks_of(db_uri=uri, session_id=session_id)[0].state == "withdrawn"


async def test_quit_with_an_open_engine_approval_withdraws_it_once_as_cowork_restarted(api, body, local_engine, factory_home, launched_writer):
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        turns.approval("make deploy")
        await next_turn(service=service, session_id=session_id)
        await open_asks(db_uri=uri, session_id=session_id)
        assert await asyncio.to_thread(service.prepare_shutdown) == 1
        await asyncio.to_thread(wait_for_turn_thread, session_id)
    await asyncio.to_thread(until, lambda: drained(db_uri=uri, store=service.store, session_id=session_id))
    # A restart's recovery finds nothing left to close.
    get_ask_broker(db_uri=uri).recover()
    titles = [event.title for event in service.store.events_after(session_id)]
    assert titles.index("Task interrupted") < titles.index("Approval withdrawn")
    assert turns.replies == [{"decision": "decline"}]
    recorded = ask_events(db_uri=uri, session_id=session_id)
    assert [(event.kind, event.data.get("reason")) for event in recorded] == [
        ("ask.opened", None), ("ask.withdrawn", "Cowork restarted"),
    ]


class RecordingApprovals(ApprovalBroker):
    """The engine's approval broker in a process that holds none of the log's waiters, recording each answer it gets."""

    def __init__(self) -> None:
        super().__init__(lambda *_: None, lambda *_: None, lambda _: [])
        self.calls: list[tuple] = []

    def resolve(self, session_id, approval_id, decision):
        self.calls.append((session_id, approval_id, decision))
        return super().resolve(session_id, approval_id, decision)


class FailsBeforeTakingTheAnswer(RecordingApprovals):
    """An approval broker that fails before it takes the Inbox's answer, so its waiter still waits for the Chat."""

    def resolve(self, session_id, approval_id, decision):
        self.calls.append((session_id, approval_id, decision))
        raise OSError("store unavailable")

    def is_waiting(self, *, session_id, approval_id):
        return True


def replay_adapter(*, factory_home, approvals: ApprovalBroker) -> tuple[CodingStore, EngineEventAdapter]:
    run_factory_migrations(db_uri=factory_home.db_uri)
    code = CodingStore(factory_home.home / "coding")
    asks = EngineAsks(approvals=approvals, questions=QuestionBroker(lambda *_: None, lambda *_: None))
    return code, EngineEventAdapter(db_uri=factory_home.db_uri, store=code, observe_ask=asks.observe)


@pytest.fixture
def replay(factory_home, factory_work_item_project):
    """A Code log replayed by an adapter that never saw its writes, as after a restart."""
    approvals = RecordingApprovals()
    code, adapter = replay_adapter(factory_home=factory_home, approvals=approvals)
    return code, adapter, approvals


def pending_approval(*, code, session, approval_id, kind="command", title="Run command", text="/bin/zsh -lc 'make test'",
                     command_only=None, cwd=None):
    """Code's record of an engine approval, as ``CodingService._approval_opened`` writes it.

    A command runs only itself, in the agent's own folder, unless the test says otherwise.
    """
    return source(code=code, session=session, type=EventType.approval, title=title, text=text, phase="pending",
                  data={"approvalId": approval_id, "kind": kind,
                        "commandOnly": kind == "command" if command_only is None else command_only,
                        "cwd": session.workspace_path if cwd is None else cwd})


def test_a_replay_with_no_waiter_opens_tab_only_cards_that_the_engines_records_close(replay, factory_home, factory_work_item_project):
    code, adapter, _ = replay
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    pending_approval(code=code, session=agent, approval_id="command")
    source(code=code, session=agent, type=EventType.command_result, title="Approval withdrawn", phase="failed",
           data={"approvalId": "command", "status": "withdrawn"})
    pending_approval(code=code, session=agent, approval_id="files", kind="file_change", title="Modify protected files",
                     text="Codex wants to edit the lockfile")
    source(code=code, session=agent, type=EventType.command_result, title="Approval failed", phase="failed",
           data={"approvalId": "files", "status": "failed"})
    question = PendingQuestion.model_validate({"questions": [
        {"id": "token", "question": "Paste the token", "isSecret": True}, *QUESTIONS["questions"][:1],
    ]})
    code.update_session(agent.id, lambda current: setattr(current, "pending_question", question))
    source(code=code, session=agent, title="Answer needed", phase="pending", data={"questionId": question.id})
    source(code=code, session=agent, title="Question cancelled", phase="completed", data={"questionId": question.id})
    pending_approval(code=code, session=agent, approval_id="last")
    adapter.drain(session_id=agent.id)
    adapter.drain(session_id=agent.id)
    command, files, secret, last = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert Grant.model_validate(command.grant).command == "make test"
    assert (command.answerable_in, command.state) == (["tab"], "withdrawn")
    assert (files.answerable_in, files.summary, Grant.model_validate(files.grant).type) == (
        ["tab"], "Codex wants to edit the lockfile", "file_write",
    )
    assert (secret.secret, secret.answerable_in, secret.state, len(secret.questions)) == (True, ["tab"], "withdrawn", 2)
    assert (last.state, last.answerable_in) == ("open", ["tab"])
    reasons = [event.data["reason"] for event in ask_events(db_uri=factory_home.db_uri, session_id=agent.id)
               if event.kind == "ask.withdrawn"]
    assert reasons == ["Agent withdrew the request", "Approval could not start", "Agent withdrew the question"]
    # A quit's marker closes what is still open, before the engine's own denials.
    source(code=code, session=agent, title="Task interrupted", phase="failed")
    source(code=code, session=agent, type=EventType.command_result, title="Approval withdrawn", phase="failed",
           data={"approvalId": "last", "status": "withdrawn"})
    adapter.drain(session_id=agent.id)
    recorded = ask_events(db_uri=factory_home.db_uri, session_id=agent.id)
    assert recorded[-1].kind == "ask.withdrawn" and recorded[-1].data["reason"] == "Cowork restarted"
    assert [event.kind for event in recorded].count("ask.withdrawn") == 4


def test_a_question_its_timer_canceled_expires_and_a_deny_after_stop_withdraws(replay, factory_home, factory_work_item_project):
    code, adapter, _ = replay
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    question = PendingQuestion.model_validate(QUESTIONS)
    code.update_session(agent.id, lambda current: setattr(current, "pending_question", question))
    source(code=code, session=agent, title="Answer needed", phase="pending", data={"questionId": question.id})
    source(code=code, session=agent, title="Question cancelled", phase="completed",
           data={"questionId": question.id, "status": "expired"})
    pending_approval(code=code, session=agent, approval_id="stopped")
    source(code=code, session=agent, title="Stopping task", phase="pending")
    source(code=code, session=agent, type=EventType.approval, title="Approval resolved", phase="completed",
           data={"approvalId": "stopped", "decision": "deny", "status": "cancelled"})
    adapter.drain(session_id=agent.id)
    question_ask, approval = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert question_ask.state == "expired" and question_ask.questions[0]["is_other"] is False
    assert approval.state == "withdrawn"
    assert [(event.kind, event.data.get("reason")) for event in ask_events(db_uri=factory_home.db_uri, session_id=agent.id)] == [
        ("ask.opened", None), ("ask.expired", None), ("ask.opened", None), ("ask.withdrawn", "Agent interrupted"),
    ]


@pytest.mark.parametrize("status", [None, "expired"], ids=["canceled", "timer-fired-after-the-stop"])
def test_a_question_canceled_after_stop_is_withdrawn_as_interrupted(replay, factory_home, factory_work_item_project, status):
    code, adapter, _ = replay
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    question = PendingQuestion.model_validate(QUESTIONS)
    code.update_session(agent.id, lambda current: setattr(current, "pending_question", question))
    source(code=code, session=agent, title="Answer needed", phase="pending", data={"questionId": question.id})
    source(code=code, session=agent, title="Stopping task", phase="pending")
    source(code=code, session=agent, title="Question cancelled", phase="completed",
           data={"questionId": question.id} | ({"status": status} if status else {}))
    adapter.drain(session_id=agent.id)
    ask, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert ask.expires_at - ask.opened_at == timedelta(hours=1)
    assert [(event.kind, event.data.get("reason")) for event in ask_events(db_uri=factory_home.db_uri, session_id=agent.id)] == [
        ("ask.opened", None), ("ask.withdrawn", "Agent interrupted"),
    ]


@pytest.mark.parametrize(("clock_step", "status", "closed"), [
    (timedelta(hours=2), None, ("ask.withdrawn", "Agent withdrew the question")),
    (-timedelta(hours=2), "expired", ("ask.expired", None)),
], ids=["codex-withdraws-after-a-2h-sleep", "the-timer-fires-after-the-clock-steps-back-2h"])
def test_only_the_engines_own_timer_expires_a_question_whatever_the_wall_clock_says(
    replay, factory_home, factory_work_item_project, clock_step, status, closed,
):
    code, adapter, _ = replay
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    question = PendingQuestion.model_validate(QUESTIONS)
    code.update_session(agent.id, lambda current: setattr(current, "pending_question", question))
    opened = source(code=code, session=agent, title="Answer needed", phase="pending", data={"questionId": question.id})
    code.append_event(agent.id, CodingEvent(
        type=EventType.session, title="Question cancelled", phase="completed",
        data={"questionId": question.id} | ({"status": status} if status else {}),
        timestamp=opened.timestamp + clock_step,
    ))
    adapter.drain(session_id=agent.id)
    assert [(event.kind, event.data.get("reason")) for event in ask_events(db_uri=factory_home.db_uri, session_id=agent.id)] == [
        ("ask.opened", None), closed,
    ]


def test_a_replayed_question_takes_the_pending_question_only_when_its_id_matches(replay, factory_home, factory_work_item_project):
    code, adapter, _ = replay
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    first = PendingQuestion.model_validate({"questions": [
        {"id": "scope", "question": "Which scope?", "isOther": False, "options": [{"label": "all"}, {"label": "one"}]},
    ]})
    second = PendingQuestion.model_validate(QUESTIONS)
    source(code=code, session=agent, title="Answer needed", phase="pending", data={"questionId": first.id})
    source(code=code, session=agent, type=EventType.user_message, title="Your answers", phase="completed",
           data={"questionId": first.id})
    source(code=code, session=agent, title="Answer needed", phase="pending", data={"questionId": second.id})
    # Code's task now holds only the second question when the adapter first reads the log.
    code.update_session(agent.id, lambda current: setattr(current, "pending_question", second))
    adapter.drain(session_id=agent.id)
    answered, waiting = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert (answered.ask_id, answered.questions, answered.answerable_in, answered.state) == (
        f"engine-question-{first.id}", [], ["tab"], "answered_in_tab",
    )
    assert (waiting.ask_id, waiting.answerable_in, waiting.state, waiting.summary) == (
        f"engine-question-{second.id}", ["tab"], "open", "Which parser?",
    )
    assert waiting.questions == [
        {"text": "Which parser?", "multi_select": False, "is_other": False, "options": [
            {"label": "fast", "description": "Quick"}, {"label": "strict", "description": "Careful"},
        ]},
        {"text": "Anything else?", "options": [], "multi_select": False, "is_other": True},
    ]


def test_a_delivery_that_fails_before_the_engine_takes_it_sends_the_card_to_the_chat_and_frees_the_agents_queue(
    factory_home, factory_work_item_project, caplog,
):
    approvals = FailsBeforeTakingTheAnswer()
    code, adapter = replay_adapter(factory_home=factory_home, approvals=approvals)
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    # As the started adapter does, so the opening is one this process wrote.
    code.on_event_written = adapter.signal
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    pending_approval(code=code, session=agent, approval_id="live")
    adapter.drain(session_id=agent.id)
    card, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert card.answerable_in == ["inbox", "tab"]
    broker = get_ask_broker(db_uri=factory_home.db_uri)
    with caplog.at_level(logging.ERROR, logger="cowork.factory.engine_asks"), pytest.raises(AskError) as lost:
        broker.answer(ask_id=card.ask_id, body={"decision": "allow_once"})
    assert (lost.value.status_code, lost.value.body) == (409, {"reason": "hold_lost"})
    assert approvals.calls == [(agent.id, "live", ApprovalDecision.approve_once)]
    row, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert (row.state, row.answerable_in, row.sent_at, row.decision) == ("open", ["tab"], None, None)
    logged = [record for record in caplog.records if record.name == "cowork.factory.engine_asks"]
    assert [(record.levelno, record.getMessage(), record.exc_info[0], record.session_id) for record in logged] == [
        (logging.ERROR, "Could not hand an Inbox answer to the Codex engine", OSError, agent.id),
    ]
    # The card the Inbox can no longer answer leaves the agent's own question free.
    hold = Hold()
    broker.open(ask=Ask(
        ask_id="ship", kind="question", session_id=agent.id, harness="codex_engine", summary="Ship it now?",
        questions=[AskQuestion(text="Ship it now?", options=[AskOption(label="yes"), AskOption(label="no")])],
        answerable_in=["inbox"],
        opened_at=datetime.now(UTC), expires_at=datetime.now(UTC) + timedelta(minutes=10), expiry_effect="no_answer",
    ), user_id="user", project_id=agent.project_id, source="mcp", hold=hold)
    answered = broker.answer(ask_id="ship", body={"answers": [{"index": 0, "values": ["yes"]}]}, owner_for_mcp=lambda: "user")
    assert answered.sent_at is not None and [answer.answers[0].values for answer in hold.deliveries] == [["yes"]]


@pytest.mark.parametrize("case", ["reviewer", "coordinator", "code_mode_task"])
def test_the_reviewer_the_coordinator_and_a_code_mode_task_open_no_card(replay, factory_home, factory_work_item_project, case):
    code, adapter, _ = replay
    agent = code_task(code=code, project=factory_work_item_project, owned=case != "code_mode_task")
    if case != "code_mode_task":
        launch_record(db=factory_home, task=agent, coordinator=case == "coordinator")
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    if case == "reviewer":
        # The reviewer's own records, as Codex's Approve for me writes them.
        for status in ("approved", "denied"):
            review = map_codex_notification("item/autoApprovalReview/completed", {
                "reviewId": f"review-{status}", "review": {"status": status, "rationale": "Checked", "riskLevel": "low"},
                "action": {"type": "command", "command": "make test"},
            })
            assert review is not None and review.data["reviewer"] == "auto_review"
            code.append_event(agent.id, review)
    else:
        pending_approval(code=code, session=agent, approval_id=f"{case}-approval")
    adapter.drain(session_id=agent.id)
    assert asks_of(db_uri=factory_home.db_uri, session_id=agent.id) == []


def test_a_record_whose_ask_fields_do_not_parse_opens_no_card_and_the_drain_goes_on(replay, factory_home, factory_work_item_project):
    code, adapter, _ = replay
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    source(code=code, session=agent, type=EventType.approval, title="Run command", text="make test", phase="pending",
           data={"approvalId": "odd", "kind": 5})
    pending_approval(code=code, session=agent, approval_id="next")
    adapter.drain(session_id=agent.id)
    assert [row.ask_id for row in asks_of(db_uri=factory_home.db_uri, session_id=agent.id)] == ["engine-approval-next"]


def test_the_shell_wrapper_comes_off_a_command_and_anything_else_stays_as_written():
    assert shell_script("/bin/zsh -lc 'curl -sI https://example.com'") == "curl -sI https://example.com"
    assert shell_script("bash -c 'make test'") == "make test"
    assert shell_script("sh -c 'make'") == "make"
    assert shell_script("/opt/homebrew/bin/bash -lc 'make'") == "make"
    # A shell outside the system folders may be the agent's own program, so the card keeps it.
    for command in ("make test", "/bin/zsh -x 'make test'", "/bin/fish -c 'make'", "/bin/zsh -lc 'unterminated",
                    "tools/bash -c 'make'", "/tmp/x/bash -lc 'git status'", "/Users/me/repo/bin/zsh -c 'make'"):
        assert shell_script(command) == command


def test_only_a_committed_live_opening_takes_inbox_answers(replay, factory_home, factory_work_item_project, monkeypatch):
    code, adapter, approvals = replay
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    # As the started adapter does, so the opening is one this process wrote.
    code.on_event_written = adapter.signal
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    pending_approval(code=code, session=agent, approval_id="live")
    source(code=code, session=agent, type=EventType.command, phase="completed", item_id="after",
           data={"type": "commandExecution"})
    broker = get_ask_broker(db_uri=factory_home.db_uri)
    from cowork.factory import engine_events

    append = engine_events.append_in_transaction

    def fail_after_the_opening(**kwargs):
        if kwargs["event"].kind == "tool.used":
            raise RuntimeError("injected rollback")
        return append(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(engine_events, "append_in_transaction", fail_after_the_opening)
        with pytest.raises(RuntimeError, match="injected rollback"):
            adapter.drain(session_id=agent.id)
    assert asks_of(db_uri=factory_home.db_uri, session_id=agent.id) == []
    with pytest.raises(AskError) as missing:
        broker.answer(ask_id="engine-approval-live", body={"decision": "allow_once"})
    assert missing.value.status_code == 404
    adapter.drain(session_id=agent.id)
    ask, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert (ask.ask_id, ask.answerable_in) == ("engine-approval-live", ["inbox", "tab"])
    # The hold reached the engine, which had already moved on.
    with pytest.raises(AskError) as moved_on:
        broker.answer(ask_id=ask.ask_id, body={"decision": "allow_once"})
    assert (moved_on.value.status_code, moved_on.value.body) == (409, {"reason": "moved_on"})
    assert approvals.calls == [(agent.id, "live", ApprovalDecision.approve_once)]
    row, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert (row.state, row.sent_at, row.decision, row.answerable_in) == ("open", None, None, ["inbox", "tab"])


def test_an_ask_write_alone_wakes_the_open_streams(replay, factory_home, factory_work_item_project, monkeypatch):
    code, adapter, _ = replay
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    adapter.drain(session_id=agent.id)
    published = []

    class Notifier:
        def publish(self):
            published.append("publish")

    from cowork.factory import engine_events

    monkeypatch.setattr(engine_events, "notifier_for", lambda **_: Notifier())
    # An approval maps to no stream event of its own; only its ask.opened is new.
    pending_approval(code=code, session=agent, approval_id="quiet")
    adapter.drain(session_id=agent.id)
    assert published == ["publish"]
    assert [event.kind for event in events_after(db_uri=factory_home.db_uri, after=0)
            if event.session_id == agent.id][-1] == "ask.opened"


#: Requests whose "Allow once" would grant more than the card can show, so the card opens for the agent's Chat only.
_BEYOND_THE_CARD = {
    "cut": ("echo " + "a" * 9_000 + " ; rm -rf ~/important", {}),
    "network": ("make test", {"networkApprovalContext": {"host": "example.com", "protocol": "https"}}),
    "permissions": ("make test", {"additionalPermissions": {"network": True}}),
    "credential": ("curl -u admin:hunter2 https://internal.example/api", {}),
    "outside": ("rm -rf build", {"cwd": "/somewhere/else"}),
}


@pytest.mark.parametrize("case", [*_BEYOND_THE_CARD, "no_command"])
async def test_an_approval_its_card_cant_show_in_full_opens_for_the_chat_only(api, body, local_engine, factory_home, launched_writer, case):
    """Allow once grants the engine's whole request, so the Inbox offers it only on a card that shows all of it."""
    service, engine = local_engine
    turns = AskingTurns(engine)
    uri = factory_home.db_uri
    async with api as client:
        session_id = await launched_writer(client=client, body=body, home=factory_home, service=service)
        if case == "no_command":
            turns.queued.append((METHOD, {"reason": "Codex wants to run the build", "cwd": None}))
        else:
            script, updates = _BEYOND_THE_CARD[case]
            turns.approval(script, **updates)
        await next_turn(service=service, session_id=session_id)
        ask, = await open_asks(db_uri=uri, session_id=session_id)
        assert (ask.kind, ask.answerable_in, ask.state) == ("permission", ["tab"], "open")
        shown = Grant.model_validate(ask.grant).command
        assert shown == ("rm -rf build" if case == "outside" else None)
        opened, = ask_events(db_uri=uri, session_id=session_id)
        assert "hunter2" not in json.dumps(opened.data) and "important" not in json.dumps(opened.data)
        refused = await client.post(answer_path(ask.ask_id), headers=WINDOW, json={"decision": "allow_once"})
        assert refused.status_code in (409, 422) and turns.replies == []
        pending = service.get_session(session_id).pending_approval
        await asyncio.to_thread(service.resolve_approval, session_id, pending.id, ApprovalDecision.deny)
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=10)
    assert turns.replies == [{"decision": "decline"}]


def test_a_command_in_any_of_the_tasks_own_folders_runs_in_its_own_folder(tmp_path):
    """A work item over two repositories gives its agent a folder in each, and a command may run in either."""
    first, second, elsewhere = (tmp_path / name for name in ("first", "second", "elsewhere"))
    for folder in (first, second / "src", elsewhere):
        folder.mkdir(parents=True)
    (first / "linked").symlink_to(elsewhere)
    folder = TaskWorkspace(folder_id="b", folder_name="second", source_path="/source/second",
                           workspace_path=str(second), workspace_kind=WorkspaceKind.git_worktree)
    agent = CodingSession(
        id="agent", project_id="p", factory_owned=True, title="t", model="m", engine_id="codex",
        engine_adapter_version="1", permission_mode="read_only", source_path="/source/first",
        workspace_path=str(first), workspace_kind=WorkspaceKind.git_worktree, skill_roots=[], workspaces=[folder],
    )
    assert _in_own_folder(str(first), task=agent) and _in_own_folder(str(second / "src"), task=agent)
    # A link inside the agent's folder that leads out of it, a sibling, and no cwd at all.
    for cwd in (str(first / "linked"), str(elsewhere), str(tmp_path), None):
        assert not _in_own_folder(cwd, task=agent)
    # A cwd Code's redaction rewrote or cut, and one no folder can hold, are never the agent's own.
    for cwd in (f"{first}/token=[redacted]", f"{first}/a [truncated]", f"{first}/a\x00b"):
        assert not _in_own_folder(cwd, task=agent)


def test_a_cwd_on_another_drive_is_outside_without_stopping_the_drain(monkeypatch):
    import ntpath
    monkeypatch.setattr(engine_asks.os, "path", ntpath)
    assert not engine_asks._inside("D:\\work\\api", root="C:\\work\\web")


def test_code_marks_a_cut_approval_and_tells_whether_it_runs_only_its_command():
    long = shlex.join(["/bin/zsh", "-lc", "echo " + "a" * 9_000])
    cut = ApprovalBroker.describe(METHOD, request("x", command=long))
    assert cut.detail.endswith(" [truncated]") and len(cut.detail) == 8_192 and not cut.command_only
    assert ApprovalBroker.describe(METHOD, request("npm test")).command_only
    assert not ApprovalBroker.describe(METHOD, request("npm test", networkApprovalContext={"host": "a"})).command_only
    assert not ApprovalBroker.describe(METHOD, request("npm test", environmentId="remote")).command_only
    # A card whose command or folder Code's redaction rewrote shows something other than what runs.
    secret = ApprovalBroker.describe(METHOD, request("TOKEN=abc make test"))
    assert "[redacted]" in secret.detail and not secret.command_only
    folder = ApprovalBroker.describe(METHOD, request("rm -rf build", cwd="/work/token=x/../../other"))
    assert folder.cwd == "/work/token=[redacted]" and not folder.command_only
    assert not ApprovalBroker.describe(METHOD, {"reason": "Codex wants to run the build"}).command_only


class TakesTheAnswer(RecordingApprovals):
    """An approval broker whose waiter takes the Inbox's answer, as a live engine's does."""

    def resolve(self, session_id, approval_id, decision):
        self.calls.append((session_id, approval_id, decision))

    def is_waiting(self, *, session_id, approval_id):
        return True


@pytest.mark.parametrize(("inbox", "status", "expected"), [
    (True, None, ("answered", "deny", "inbox", "")),
    (False, None, ("answered_in_tab", None, "tab", "")),
    (False, "cancelled", ("withdrawn", None, None, "Agent interrupted")),
], ids=["the-inbox-deny-the-engine-took", "a-chat-deny-right-after-stop", "stops-own-deny"])
def test_a_deny_after_stop_reads_as_whoever_gave_it(factory_home, factory_work_item_project, inbox, status, expected):
    """Code tags Stop's own deny, so neither the Stop marker's place nor its absence decides whose deny it was."""
    code, adapter = replay_adapter(factory_home=factory_home, approvals=TakesTheAnswer())
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    code.on_event_written = adapter.signal
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    pending_approval(code=code, session=agent, approval_id="stopped")
    adapter.drain(session_id=agent.id)
    ask, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    if inbox:
        get_ask_broker(db_uri=factory_home.db_uri).answer(ask_id=ask.ask_id, body={"decision": "deny"})
    if status is None:
        source(code=code, session=agent, title="Stopping task", phase="pending")
    data = {"approvalId": "stopped", "decision": "deny"} | ({"status": status} if status else {})
    source(code=code, session=agent, type=EventType.approval, title="Approval resolved", phase="completed", data=data)
    adapter.drain(session_id=agent.id)
    row, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    closed = ask_events(db_uri=factory_home.db_uri, session_id=agent.id)[-1]
    assert (row.state, row.decision, row.answered_in, closed.data.get("reason", "")) == expected


@pytest.mark.parametrize(("engine_waits", "late", "expected"), [
    (False, timedelta(minutes=3), ("withdrawn", ["Hold lost"])),
    (False, timedelta(minutes=1), ("open", [])),
    (True, timedelta(hours=2), ("open", [])),
], ids=["the-engine-gave-up-and-its-record-never-came", "within-the-grace", "the-engine-still-waits-after-a-sleep"])
def test_an_engine_card_whose_close_never_came_closes_once_the_engine_stopped_waiting(
    factory_home, factory_work_item_project, engine_waits, late, expected,
):
    """The engine's record closes its card. When Code could not write it, the engine's broker says it stopped waiting."""
    code, adapter = replay_adapter(factory_home=factory_home, approvals=TakesTheAnswer() if engine_waits else RecordingApprovals())
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    code.on_event_written = adapter.signal
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    pending_approval(code=code, session=agent, approval_id="stale")
    adapter.drain(session_id=agent.id)
    card, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert card.answerable_in == ["inbox", "tab"]
    get_ask_broker(db_uri=factory_home.db_uri).settle_deadlines(ask_ids=[card.ask_id], now=card.expires_at + late)
    row, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    reasons = [event.data["reason"] for event in ask_events(db_uri=factory_home.db_uri, session_id=agent.id)
               if event.kind == "ask.withdrawn"]
    assert (row.state, reasons) == expected


@pytest.mark.parametrize(("record", "expected"), [
    (None, ("withdrawn", {"reason": "hold_lost"})),
    ("resolved", ("answered_in_tab", {"state": "answered_in_tab"})),
    ("expired", ("expired", {"state": "expired"})),
], ids=["no-record-came", "the-chat-answered", "the-engine-expired-it"])
def test_an_overdue_engine_card_closes_by_the_engines_record_before_any_hold_lost(
    factory_home, factory_work_item_project, monkeypatch, record, expected,
):
    """The engine marks its waiter closed just before Code writes its record, so an answer reads that record first."""
    from cowork.factory import engine_events

    code, adapter = replay_adapter(factory_home=factory_home, approvals=RecordingApprovals())
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    code.on_event_written = adapter.signal
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    pending_approval(code=code, session=agent, approval_id="late")
    adapter.drain(session_id=agent.id)
    card, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert card.answerable_in == ["inbox", "tab"]
    monkeypatch.setitem(engine_events._adapters, factory_home.db_uri, adapter)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        row = db.get(AskRow, card.ask_id)
        row.expires_at = datetime.now(UTC) - timedelta(hours=1)
        db.add(row)
    # Code wrote the engine's record, and the adapter has yet to read it.
    if record == "resolved":
        source(code=code, session=agent, type=EventType.approval, title="Approval resolved", phase="completed",
               data={"approvalId": "late", "decision": "deny"})
    elif record == "expired":
        source(code=code, session=agent, type=EventType.command_result, title="Approval expired",
               data={"approvalId": "late", "status": "expired"})
    with pytest.raises(AskError) as refused:
        get_ask_broker(db_uri=factory_home.db_uri).answer(ask_id=card.ask_id, body={"decision": "allow_once"})
    row, = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert (row.state, refused.value.body) == expected
    assert refused.value.status_code == 409


def test_an_engine_card_whose_engine_stopped_waiting_holds_none_of_the_agents_later_asks(
    factory_home, factory_work_item_project,
):
    """Code could not write the Chat's answer, so the first card stays open; the agent's next card still takes the Inbox's answer."""
    approvals = TakesTheAnswer()
    code, adapter = replay_adapter(factory_home=factory_home, approvals=approvals)
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    code.on_event_written = adapter.signal
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    pending_approval(code=code, session=agent, approval_id="stale")
    pending_approval(code=code, session=agent, approval_id="next")
    adapter.drain(session_id=agent.id)
    stale, later = asks_of(db_uri=factory_home.db_uri, session_id=agent.id)
    assert (stale.ask_id, later.ask_id) == ("engine-approval-stale", "engine-approval-next")
    approvals.is_waiting = lambda *, session_id, approval_id: approval_id != "stale"
    snapshot = read_factory_state(db_uri=factory_home.db_uri)
    assert [(ask.ask_id, ask.queue_blocked) for ask in snapshot.open_asks if ask.session_id == agent.id] == [
        ("engine-approval-stale", False), ("engine-approval-next", False),
    ]
    get_ask_broker(db_uri=factory_home.db_uri).answer(ask_id=later.ask_id, body={"decision": "allow_once"})
    assert approvals.calls == [(agent.id, "next", ApprovalDecision.approve_once)]


def test_a_restart_replays_the_chats_answer_before_it_closes_what_is_left(factory_home, factory_work_item_project, monkeypatch):
    """The Chat's answer before the quit closes its card as answered there; only what the replay leaves open says Cowork restarted."""
    from cowork.factory import engine_events

    code, adapter = replay_adapter(factory_home=factory_home, approvals=RecordingApprovals())
    agent = code_task(code=code, project=factory_work_item_project)
    launch_record(db=factory_home, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    source(code=code, session=agent, type=EventType.session, title="Agent started", phase="started", turn_id="t")
    pending_approval(code=code, session=agent, approval_id="answered")
    adapter.drain(session_id=agent.id)
    # The Chat answers, and the process ends before the adapter reads the answer or a later approval.
    source(code=code, session=agent, type=EventType.approval, title="Approval resolved", phase="completed",
           data={"approvalId": "answered", "decision": "approve_once"})
    pending_approval(code=code, session=agent, approval_id="left")
    # Code's recovery is what starts the engine adapter, so the replay needs it first.
    monkeypatch.setattr(engine_events, "recover_on_start",
                        lambda *, db_uri: monkeypatch.setitem(engine_events._adapters, db_uri, adapter))
    engine_events.recover_asks_on_start(db_uri=factory_home.db_uri)
    assert [(row.ask_id, row.state) for row in asks_of(db_uri=factory_home.db_uri, session_id=agent.id)] == [
        ("engine-approval-answered", "answered_in_tab"), ("engine-approval-left", "withdrawn"),
    ]
    closes = [(event.kind, event.data.get("reason")) for event in ask_events(db_uri=factory_home.db_uri, session_id=agent.id)
              if event.kind != "ask.opened"]
    assert closes == [("ask.answered", None), ("ask.withdrawn", "Cowork restarted")]


def test_every_withdrawal_a_card_names_is_in_the_contract_the_desktop_labels():
    from typing import get_args

    from cowork.factory.ask_broker import (
        AGENT_FAILED, AGENT_INTERRUPTED, COWORK_RESTARTED, DENIED_BY_ANOTHER_HOOK, HOLD_LOST, REQUEST_CANCELED,
        SESSION_WITHDRAWALS,
    )
    from cowork.factory.contract import EngineWithdrawal
    from cowork.factory.draft_prs import _SUPERSEDED
    from cowork.factory.engine_asks import _ENGINE_WITHDRAWALS, QUESTION_WITHDRAWN

    written = {AGENT_INTERRUPTED, COWORK_RESTARTED, HOLD_LOST, QUESTION_WITHDRAWN, AGENT_FAILED, _SUPERSEDED,
               REQUEST_CANCELED, DENIED_BY_ANOTHER_HOOK, *_ENGINE_WITHDRAWALS.values(), *SESSION_WITHDRAWALS.values()}
    assert written == set(get_args(EngineWithdrawal))


def test_the_engine_adapter_reads_only_fields_code_writes():
    from cowork.coding.contracts import ApprovalRecordData, QuestionRecordData
    from cowork.factory.engine_capture import EngineAskData

    def aliases(model):
        return {field.alias or name for name, field in model.model_fields.items()}

    # Codex's own reviewer marks its decisions (cowork/coding/engines/codex_events.py).
    assert aliases(EngineAskData) - {"reviewer"} <= aliases(ApprovalRecordData) | aliases(QuestionRecordData)
