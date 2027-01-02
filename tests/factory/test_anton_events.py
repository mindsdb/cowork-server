"""An Anton agent's chat turns reach its Agents row, its Inbox asks and its records, and no other chat's do."""

import asyncio
import importlib
import json
import logging
import sqlite3
import threading
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
import sqlalchemy as sa
from anton.core.interaction import elicit as anton_elicit
from anton.core.interaction.elicit import ApprovalRequest, AskAnswer, AskOption, AskRequest, validate_request
from anton.core.llm.provider import (
    StreamAskUser, StreamAskUserAnswered, StreamContextCompacted, StreamTaskProgress, StreamToolResult,
    StreamToolUseDelta, StreamToolUseEnd, StreamToolUseStart, ToolCall,
)
from anton.core.session import (
    _NOT_RUN_AFTER_UNANSWERED_QUESTION, _NOT_RUN_PAST_TIME_LIMIT, _discarded_tool_call_events,
)
from anton.core.tools.tool_handlers import _confirm_single_candidate, build_ask_request
from anton.core.utils.scratchpad import _refusal
from anton.core.utils.write_check import CellWrites
from sqlalchemy.exc import OperationalError
from sqlmodel import col, select

from cowork.factory import anton_bridge, anton_events, ask_records, events
from cowork.factory.anton_capture import AntonAskAnswered, capture_frame
from cowork.factory.anton_events import AntonEvents, AntonEventWriter, sweep_interrupted_anton_agents
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import ANSWERS_IN_CHAT, get_ask_broker, settle_in_transaction
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_rollups import get_turn_rollup
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactoryRequestRecordRow, FactorySessionRecordRow, FactorySessionRow, FactoryTurnRecordRow,
)
from cowork.factory.records import launch_pick, read_interventions
from cowork.factory.records_delete import RecordsDeleteRefused, delete_agent_records, delete_all_records
from cowork.factory.session_end import end_session
from cowork.factory.session_rows import read_session_row_in_transaction
from cowork.factory.session_state import SessionProjection, SessionRow
from cowork.factory.schemas import AnswerHistoryQuery
from cowork.factory.snapshot import read_answer_history, read_factory_state
from cowork.factory.stop_commands import StopObservation, StopRequest, observe_stop, request_stops
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.handlers.response_routing import DIRECT_HARNESS
from cowork.handlers.responses import ResponsesHandler
from cowork.handlers.turn_errors import response_failed_sse
from cowork.harnesses.anton_harness.stream_formatter import format_responses_stream
from cowork.streaming import turn_observers
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.records import REASON_TO_TYPE
from cowork.streaming.registry import RunRegistry, ServerShuttingDown, TurnLifecycle
from cowork.streaming.turn_observers import (
    AnswerNote, TurnContext, TurnObservation, TurnPicks, observe_turn, register_turn_observer_factory,
)
from tests._fakes import opens
from tests._turn_hooks import WRITE_WAIT_SECONDS, isolated_hooks

MODEL = "claude-sonnet-4-6"
USER = "user"
QUESTION = "ask:7c1f0e0a-1b9e-4a8e-9a43-0f1c3c1b2d11"
#: The model's ``ask_user`` input, with the spaces Anton strips.
ASKED = {"question": " Which database? ", "options": [
    {"value": "pg", "label": "postgres", "detail": "primary"}, {"value": " my ", "label": "mysql"},
]}
#: The question Anton publishes for ASKED (``handle_ask_user``).
REQUEST = build_ask_request(ASKED, timeout_s=300)


@pytest.fixture
def store(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


@pytest.fixture
def adapter(store):
    adapter = AntonEvents(db_uri=store.db_uri)
    adapter.start()
    yield adapter
    adapter.close(timeout=5)


def launch_anton(*, store, project, user=USER, coordinator=False, harness="anton", recorded=True, role="start_work",
                 effort=None) -> str:
    """The launch Factory writes for an Anton agent, whose session id is its conversation id.

    ``harness`` launches another harness's agent under a new conversation's id
    instead. ``recorded=False`` leaves out ``started_by``, so the launch writes
    no session record. ``effort`` is the effort the agent launches with, None
    for the default."""
    conversation_id = str(uuid4())
    item_id = None
    if not coordinator:
        item = create_work_item(db_uri=store.db_uri, owner_user_id=user, project_id=project,
                                item=WorkItemCreate(title="My work", work_kind="debug" if role == "debug" else "small_fix"))
        item_id = item.id
        start_work_item(db_uri=store.db_uri, owner_user_id=user, work_item_id=item_id, session_id=conversation_id,
                        flow_step=role, launch_id="start-" + conversation_id, start_line="Go")
    pick = events.HarnessPick(harness=harness, model=MODEL, mode="manual", effort=effort)
    append_event(db_uri=store.db_uri, event=events.SessionLaunching(
        user_id=user, project_id=project, session_id=conversation_id, harness_session_id=conversation_id,
        work_item_id=item_id, harness=harness, source="launcher",
        data=events.SessionLaunchingData(
            name="Anton", flow_agent="coordinator" if coordinator else role, model=MODEL, effort=effort,
            mode="manual", launch=launch_pick(launched=pick), started_by="user" if recorded else None,
        ),
    ))
    return conversation_id


class AntonTurnDriver:
    """One turn of an Anton agent's chat, fed to the adapter through the turn registry's own observation."""

    def __init__(self, *, adapter, conversation_id, interactive=True, picked="anton", picks=None,
                 wrap_up_attempt_id=None, tray_input=None):
        """``picked`` is the harness the turn's request picked (``TurnContext.harness``), ``picks``
        the model and effort its chat holds (``TurnContext.picks``), and ``wrap_up_attempt_id`` the
        Stop wrap-up the sidecar started the turn for (``TurnContext.wrap_up_attempt_id``)."""
        self.adapter = adapter
        self.context = TurnContext(conversation_id=conversation_id, turn_id=1, run_id=str(uuid4()),
                                   interactive=interactive, harness=picked, user_id=None, org_id=None, picks=picks,
                                   wrap_up_attempt_id=wrap_up_attempt_id, tray_input=tray_input)
        observer = self.observer = adapter.observe(self.context)
        self.observation = None if observer is None else TurnObservation(context=self.context, observers=[observer])

    async def frames(self, *stream_events, harness="anton") -> list[str]:
        """The frames the stream formatter builds for ``stream_events``, the first one named as the handler names it."""
        async def produce():
            for event in stream_events:
                yield event

        built = [frame async for frame in format_responses_stream(produce(), model=MODEL)]
        built[0] = ResponsesHandler._inject_created(
            built[0], UUID(self.context.conversation_id), harness, run_id=self.context.run_id,
        )
        return built

    def feed(self, *, frames) -> None:
        for frame in frames:
            self.observation.record(type_="sse", data={"sse": frame})
        assert self.adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)

    def end(self, *, reason="completed", **flags) -> None:
        if reason is not None:
            self.observation.record(type_=REASON_TO_TYPE[reason], data={"reason": reason})
        self.observation.end(lifecycle=TurnLifecycle(**flags))
        assert self.adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)


def ask_user_call(*, call_id: str, tool_input: dict | None = None) -> list:
    """The stream events of the model's ``ask_user`` call: its input streams between its start and its end."""
    return [
        StreamToolUseStart(id=call_id, name="ask_user"),
        StreamToolUseDelta(id=call_id, json_delta=json.dumps(ASKED if tool_input is None else tool_input)),
        StreamToolUseEnd(id=call_id),
    ]


def tool_call(*, call_id: str, name: str, tool_input: dict) -> list:
    """The stream events of a tool call's input, between its start and its end."""
    return [
        StreamToolUseStart(id=call_id, name=name),
        StreamToolUseDelta(id=call_id, json_delta=json.dumps(tool_input)),
        StreamToolUseEnd(id=call_id),
    ]


def cell_result(*, call_id: str, error: str = "") -> StreamToolResult:
    """The result Anton sends once a scratchpad ``exec`` cell ran, as ``json.dumps(asdict(cell))``."""
    return StreamToolResult(name="scratchpad", action="exec", id=call_id,
                            content=json.dumps({"code": "print(1)", "stdout": "1\n", "stderr": "", "error": error}))


#: A scratchpad call that runs code.
EXEC = {"action": "exec", "name": "main", "code": "print(1)"}


def tool_calls(*, store, session_id) -> dict[str, tuple[str, bool, int | None]]:
    """Each ``tool.used`` by its tool_use_id: the tool, whether it succeeded, and the typed answer's length."""
    return {row.data["tool_use_id"]: (row.data["tool_name"], row.data["success"], row.data.get("answer_chars"))
            for row in after_launch(store=store, session_id=session_id) if row.kind == "tool.used"}


def at(*, frames, event_type) -> int:
    """The position of the first frame of ``event_type``."""
    return next(index for index, frame in enumerate(frames) if frame.startswith(f"event: {event_type}\n"))


def before(*, frames, event_type) -> list[str]:
    """The frames ahead of the first frame of ``event_type``."""
    return frames[:at(frames=frames, event_type=event_type)]


def session_events(*, store, session_id) -> list[FactoryEventRow]:
    with read_transaction(db_uri=store.db_uri) as reader:
        return reader.exec(select(FactoryEventRow).where(FactoryEventRow.session_id == session_id)
                           .order_by(col(FactoryEventRow.seq))).all()


def after_launch(*, store, session_id) -> list[FactoryEventRow]:
    """The session's events after its latest launch."""
    rows = session_events(store=store, session_id=session_id)
    launched = max(index for index, row in enumerate(rows) if row.kind == "session.launching")
    return rows[launched + 1:]


def kinds(*, store, session_id) -> list[str]:
    return [row.kind for row in after_launch(store=store, session_id=session_id)]


def first(*, store, session_id, kind) -> FactoryEventRow:
    return next(row for row in after_launch(store=store, session_id=session_id) if row.kind == kind)


def withdrawals(*, store, session_id) -> list[str]:
    rows = after_launch(store=store, session_id=session_id)
    return [row.data["reason"] for row in rows if row.kind == "ask.withdrawn"]


def agent_row(*, store, project, session_id, user=USER) -> SessionRow:
    with read_transaction(db_uri=store.db_uri) as reader:
        return read_session_row_in_transaction(session=reader, user_id=user, project_id=project, session_id=session_id)


def all_rows(*, store) -> dict[str, list[tuple]]:
    """Every row of every table of the store. A SQLite store is read from its
    file, every table in sqlite_master included; a PostgreSQL store, which has
    no file, is read through its engine, every table SQLAlchemy finds included."""
    if store.database is not None:
        with closing(sqlite3.connect(store.database)) as connection:
            tables = [name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            return {table: connection.execute(f'SELECT * FROM "{table}"').fetchall() for table in tables}
    with read_transaction(db_uri=store.db_uri) as reader:
        connection = reader.connection()
        return {table: [tuple(row) for row in connection.execute(sa.text(f'SELECT * FROM "{table}"'))]
                for table in sa.inspect(connection).get_table_names()}


def tables_holding(*, store, text) -> list[str]:
    """Each table of the store with a row that holds ``text`` anywhere."""
    return [table for table, rows in all_rows(store=store).items() if any(text in repr(row) for row in rows)]


async def test_composer_chats_scheduled_runs_and_other_harnesses_get_nothing(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project)
    composer = str(uuid4())
    # A Composer chat, like a channel's conversation, is no launch of Factory's.
    assert AntonTurnDriver(adapter=adapter, conversation_id=composer).observation is None
    # A scheduled run in the agent's own chat is no person's turn.
    assert AntonTurnDriver(adapter=adapter, conversation_id=agent, interactive=False).observation is None
    # Another harness's agent under a chat's id, and an Anton launch with no session record, are no Anton agents.
    engine = launch_anton(store=store, project=factory_work_item_project, harness="codex_engine")
    assert AntonTurnDriver(adapter=adapter, conversation_id=engine).observation is None
    unrecorded = launch_anton(store=store, project=factory_work_item_project, recorded=False)
    assert AntonTurnDriver(adapter=adapter, conversation_id=unrecorded).observation is None
    other = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    other.feed(frames=await other.frames(StreamToolUseStart(id="cell", name="scratchpad"), StreamToolUseEnd(id="cell"),
                                         harness="claude"))
    other.end()
    assert kinds(store=store, session_id=agent) == []
    assert session_events(store=store, session_id=composer) == []
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "starting"


async def test_a_direct_answer_in_the_agents_chat_is_a_turn_of_the_agent(
    store, adapter, factory_work_item_project,
):
    """Cowork's router answers a send in the agent's own chat through the same
    turn registry, and its ``response.created`` names ``DIRECT_HARNESS``, not Anton."""
    project = factory_work_item_project
    agent = launch_anton(store=store, project=project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await turn.frames(harness=DIRECT_HARNESS)
    turn.feed(frames=before(frames=frames, event_type="response.completed"))
    assert agent_row(store=store, project=project, session_id=agent).state == "working"
    turn.feed(frames=frames[at(frames=frames, event_type="response.completed"):])
    turn.end()
    row = agent_row(store=store, project=project, session_id=agent)
    assert (row.state, row.line_code) == ("idle", "idle")
    assert kinds(store=store, session_id=agent) == ["session.started", "turn.started", "turn.ended"]
    started = first(store=store, session_id=agent, kind="turn.started")
    assert (started.data["turn_index"], started.data["engine_turn_id"]) == (1, turn.context.run_id)
    assert first(store=store, session_id=agent, kind="turn.ended").data["reason"] == "stop"


async def test_a_direct_answer_to_a_send_that_picked_another_harness_is_no_turn_of_the_agent(
    store, adapter, factory_work_item_project,
):
    """Cowork's router answers whichever harness the send picked, and its
    ``response.created`` names ``DIRECT_HARNESS`` either way. The server
    registers only Anton's responses harness today, so "claude" names a
    second one, as the request's pick (``TurnContext.harness``) would."""
    project = factory_work_item_project
    agent = launch_anton(store=store, project=project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent, picked="claude")
    turn.feed(frames=await turn.frames(harness=DIRECT_HARNESS))
    turn.end()
    assert kinds(store=store, session_id=agent) == []
    assert agent_row(store=store, project=project, session_id=agent).state == "starting"


async def test_the_first_frame_starts_the_agent_in_one_write(store, adapter, factory_work_item_project, monkeypatch):
    agent = launch_anton(store=store, project=factory_work_item_project)
    writes = []
    real_write = anton_events.write_transaction

    def counted(**kwargs):
        writes.append(kwargs)
        return real_write(**kwargs)

    monkeypatch.setattr(anton_events, "write_transaction", counted)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=(await turn.frames())[:1])
    assert len(writes) == 1
    started, opened = after_launch(store=store, session_id=agent)
    assert (started.kind, opened.kind) == ("session.started", "turn.started")
    assert {(row.source, row.harness, row.harness_session_id) for row in (started, opened)} == {
        ("anton_stream", "anton", agent),
    }
    assert started.data["cwd"] == str(store.home / "projects" / "alpha") and started.data["model"] == MODEL
    assert (opened.data["turn_index"], opened.data["opened_by"], opened.data["engine_turn_id"]) == (
        1, "start_line", turn.context.run_id,
    )
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "working"


async def test_the_next_turn_counts_on_from_the_last_and_names_the_person(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project)
    for _ in range(2):
        turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
        turn.feed(frames=await turn.frames())
        turn.end()
    opened = [row.data for row in after_launch(store=store, session_id=agent) if row.kind == "turn.started"]
    assert [(data["turn_index"], data["opened_by"]) for data in opened] == [(1, "start_line"), (2, "user")]
    assert kinds(store=store, session_id=agent).count("session.started") == 1


async def test_a_turn_shows_working_then_needs_you_then_idle(store, adapter, factory_work_item_project):
    project = factory_work_item_project
    agent = launch_anton(store=store, project=project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await turn.frames(
        *tool_call(call_id="cell", name="scratchpad", tool_input=EXEC), cell_result(call_id="cell"),
        StreamContextCompacted(message="Context compacted"),
        *ask_user_call(call_id="call"),
        StreamAskUser(id=QUESTION, request=REQUEST),
        StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="answered", values=("pg",))),
    )
    asked = at(frames=frames, event_type="response.ask_user")
    answered = at(frames=frames, event_type="response.ask_user_answered")
    turn.feed(frames=frames[:asked])
    assert agent_row(store=store, project=project, session_id=agent).state == "working"
    turn.feed(frames=frames[asked:answered])
    assert agent_row(store=store, project=project, session_id=agent).state == "needs_you"
    turn.feed(frames=frames[answered:])
    assert agent_row(store=store, project=project, session_id=agent).state == "working"
    turn.end()
    row = agent_row(store=store, project=project, session_id=agent)
    assert (row.state, row.line_code) == ("idle", "idle")
    assert kinds(store=store, session_id=agent) == [
        "session.started", "turn.started", "tool.used", "compacted", "ask.opened", "ask.answered", "tool.used",
        "turn.ended",
    ]
    tools = [row.data for row in after_launch(store=store, session_id=agent) if row.kind == "tool.used"]
    assert [(tool["tool_name"], tool["tool_use_id"], tool["success"]) for tool in tools] == [
        ("scratchpad", "cell", True), ("ask_user", "call", True),
    ]
    # No Inbox note reached the adapter, so the person answered in the agent's
    # own chat. The record still names the option picked, as an Inbox answer's does.
    answer = first(store=store, session_id=agent, kind="ask.answered")
    assert (answer.data["answered_in"], answer.data["decision"]) == ("tab", "postgres")
    assert "approved" not in answer.data
    assert first(store=store, session_id=agent, kind="turn.ended").data["reason"] == "stop"


async def test_a_stop_withdraws_the_open_question_and_shows_stopped(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    turn.end(reason="cancelled", cancel_requested=True)
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code) == ("stopped", "stopped")
    assert kinds(store=store, session_id=agent)[-2:] == ["ask.withdrawn", "turn.ended"]
    assert withdrawals(store=store, session_id=agent) == ["Agent interrupted"]
    assert first(store=store, session_id=agent, kind="turn.ended").data["reason"] == "interrupt"
    assert read_factory_state(db_uri=store.db_uri).open_asks == []


@pytest.mark.parametrize(("reason", "flags"), [
    ("interrupted", {"stalled": True}),
    # The watchdog ended the turn before the turn wrote its own record.
    (None, {"timed_out": True}),
], ids=["stalled", "watchdog"])
async def test_a_stall_or_the_watchdog_shows_interrupted(store, adapter, factory_work_item_project, reason, flags):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    turn.end(reason=reason, **flags)
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    # Cowork stayed open, so the row reads apart from a quit's Interrupted.
    assert (row.state, row.line_code) == ("interrupted", "turn_cut")
    assert withdrawals(store=store, session_id=agent) == ["Agent interrupted"]
    ended = first(store=store, session_id=agent, kind="turn.ended")
    assert (ended.data["reason"], ended.data["cut"]) == ("interrupted", True)


@pytest.mark.parametrize("reason", ["interrupted", None], ids=["interrupted-record", "no-record"])
async def test_a_quit_or_restart_closes_the_question_as_cowork_restarted_and_shows_interrupted(
    store, adapter, factory_work_item_project, reason,
):
    """Cowork's own shutdown cancels the turn, and its producer writes an
    Interrupted record or, cut short, none. The card names the restart, as a
    crash's does once Cowork starts again."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    turn.end(reason=reason, shutting_down=True)
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code) == ("interrupted", "interrupted")
    assert kinds(store=store, session_id=agent)[-2:] == ["ask.withdrawn", "turn.ended"]
    assert withdrawals(store=store, session_id=agent) == ["Cowork restarted"]
    ended = first(store=store, session_id=agent, kind="turn.ended")
    assert ended.data["reason"] == "interrupted" and "cut" not in ended.data
    # The next start finds nothing left open, so it closes nothing twice.
    get_ask_broker(db_uri=store.db_uri).recover()
    assert withdrawals(store=store, session_id=agent) == ["Cowork restarted"]


@pytest.mark.parametrize("code", ["included_allowance_exhausted", "provider_auth"])
async def test_a_wallet_or_provider_key_failure_shows_failed(store, adapter, factory_work_item_project, code):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST))
    turn.feed(frames=[*before(frames=frames, event_type="response.completed"),
                      response_failed_sse("The turn could not go on.", code)])
    turn.end(reason="error")
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code) == ("failed", "failed")
    assert kinds(store=store, session_id=agent)[-3:] == ["ask.withdrawn", "failed", "turn.ended"]
    assert withdrawals(store=store, session_id=agent) == ["Agent failed"]
    assert first(store=store, session_id=agent, kind="failed").data["reason"] == code


async def test_end_agent_ends_the_agent_and_its_cancelled_turn_writes_nothing_more(
    store, adapter, factory_work_item_project,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    end_session(db_uri=store.db_uri, session_id=agent)
    turn.end(reason="cancelled", cancel_requested=True)
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code) == ("done", "done")
    assert withdrawals(store=store, session_id=agent) == ["Agent ended"]
    assert "turn.ended" not in kinds(store=store, session_id=agent)


async def test_end_agent_cancels_the_agents_running_turn_on_the_servers_loop(
    store, factory_work_item_project, monkeypatch,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    running = asyncio.create_task(asyncio.Event().wait())
    asked = asyncio.Event()

    async def cancel() -> bool:
        running.cancel()
        asked.set()
        return True

    handle = SimpleNamespace(is_running=True, task=running, cancel=cancel)
    # The package's ``registry`` attribute is the instance, so patch the module end_session imports from.
    monkeypatch.setattr(importlib.import_module("cowork.streaming.registry"), "registry",
                        SimpleNamespace(get={agent: handle}.get))
    # A route's worker thread runs the end, as launch_routes does.
    await asyncio.to_thread(end_session, db_uri=store.db_uri, session_id=agent)
    await asyncio.wait_for(asked.wait(), timeout=5)
    with pytest.raises(asyncio.CancelledError):
        await running


async def test_a_cancel_that_fails_after_end_agent_is_logged_with_the_agents_ids(
    store, factory_work_item_project, monkeypatch, caplog,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    running = asyncio.create_task(asyncio.Event().wait())

    async def cancel() -> bool:
        raise RuntimeError("the turn's buffer is closed")

    handle = SimpleNamespace(is_running=True, task=running, cancel=cancel)
    monkeypatch.setattr(importlib.import_module("cowork.streaming.registry"), "registry",
                        SimpleNamespace(get={agent: handle}.get))

    def failures() -> list[logging.LogRecord]:
        return [record for record in caplog.records if record.name == "cowork.factory.session_end"]

    with caplog.at_level(logging.WARNING, logger="cowork.factory.session_end"):
        await asyncio.to_thread(end_session, db_uri=store.db_uri, session_id=agent)
        # The cancel fails on this loop, and its future's callback logs on it.
        async with asyncio.timeout(5):
            while not failures():
                await asyncio.sleep(0)
    failure, = failures()
    assert (failure.levelno, failure.event, failure.operation) == (logging.WARNING, "operation_failed",
                                                                   "end_anton_cancel")
    assert (failure.session_id, failure.conversation_id) == (agent, agent)
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "done"
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running


async def test_deleting_the_chat_ends_the_agent(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    adapter.chat_deleted(agent)
    turn.end(reason=None, discarded=True)
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code) == ("done", "chat_deleted")
    ended = first(store=store, session_id=agent, kind="session.ended")
    assert (ended.source, ended.data["reason"]) == ("anton_stream", "deleted")
    assert withdrawals(store=store, session_id=agent) == ["Agent ended"]
    assert "turn.ended" not in kinds(store=store, session_id=agent)


async def test_deleting_a_turn_withdraws_its_question_and_leaves_the_agent_idle(
    store, adapter, factory_work_item_project,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    turn.end(reason=None, discarded=True)
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "idle"
    assert kinds(store=store, session_id=agent)[-2:] == ["ask.withdrawn", "turn.ended"]
    assert withdrawals(store=store, session_id=agent) == ["Agent interrupted"]
    assert first(store=store, session_id=agent, kind="turn.ended").data["reason"] == "stop"


async def test_a_question_with_options_opens_one_inbox_ask_on_antons_clock(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    ask, = read_factory_state(db_uri=store.db_uri).open_asks
    assert (ask.kind, ask.harness, ask.session_id) == ("question", "anton", agent)
    assert (ask.conversation_id, ask.question_id) == (agent, QUESTION)
    assert ask.expires_at - ask.opened_at == timedelta(seconds=300)
    assert ask.expiry_effect == "model_told" and ask.answerable_in == ["inbox", "tab"]
    assert ask.summary == "Which database?" and ask.work_item_id is not None
    question, = ask.questions
    assert question.text == "Which database?" and question.is_other and not question.multi_select
    assert [(option.label, option.description, option.value) for option in question.options] == [
        ("postgres", "primary", "pg"), ("mysql", None, "my"),
    ]
    assert first(store=store, session_id=agent, kind="ask.opened").source == "anton_stream"
    # The snapshot's JSON names the chat and its question, and each option's value.
    card, = read_factory_state(db_uri=store.db_uri).model_dump(mode="json")["open_asks"]
    assert (card["conversation_id"], card["question_id"]) == (agent, QUESTION)
    assert card["questions"][0]["options"][1] == {"label": "mysql", "description": None, "value": "my"}
    assert "value" not in ask_records.AskOption(label="Something else").model_dump()


@pytest.mark.parametrize("role", ["build", "debug"])
async def test_native_plan_questions_keep_the_estimate_from_each_opening(store, adapter, factory_work_item_project, role):
    agent = launch_anton(store=store, project=factory_work_item_project, role=role)
    scope = anton_bridge.agent_scope(db_uri=store.db_uri, session_id=agent)
    estimate = next(tool for tool in anton_bridge.agent_tools(scope=scope, session_id=agent) if tool.name == "estimate_set")
    plan = {"question": "Ready to proceed?", "options": [
        {"value": "approve_plan", "label": "Go ahead"}, {"value": "revise", "label": "Revise"},
    ]}
    ordinary = {"question": "Which plan should I use?", "options": [
        {"value": "first", "label": "First"}, {"value": "second", "label": "Second"},
    ]}
    for question, hours, expected, answer in (
        (plan, 2, "2 h remaining", "revise"),
        (ordinary, None, None, "second"),
        (plan, 4, "4 h remaining", "approve_plan"),
    ):
        if hours is not None:
            saved = await estimate.handler(None, {"low_hours": hours, "high_hours": hours,
                                                  "basis": "remaining", "text": expected})
            assert saved.ok
        turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
        request = build_ask_request(question, timeout_s=300)
        frames = await turn.frames(
            *ask_user_call(call_id="ask", tool_input=question), StreamAskUser(id=QUESTION, request=request),
            StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="answered", values=(answer,))),
        )
        answered = at(frames=frames, event_type="response.ask_user_answered")
        turn.feed(frames=frames[:answered])
        card, = read_factory_state(db_uri=store.db_uri, owner_user_id=USER).open_asks
        assert (card.kind, card.summary, card.estimate_text) == ("question", question["question"], expected)
        turn.feed(frames=frames[answered:])
        turn.end()
    history = read_answer_history(db_uri=store.db_uri, owner_user_id=USER, query=AnswerHistoryQuery(session_id=agent))
    assert [(ask.state, ask.decision, ask.estimate_text) for ask in history.asks] == [
        ("answered_in_tab", "Go ahead", "4 h remaining"), ("answered_in_tab", "Second", None),
        ("answered_in_tab", "Revise", "2 h remaining"),
    ]


async def test_an_approval_card_opens_as_a_question_that_takes_only_its_options(
    store, adapter, factory_work_item_project,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    # anton's ApprovalRequest, as the stream formatter reads it.
    card = SimpleNamespace(
        prompt="**Approve this change?**", summary="delete `report.pdf`", select="one", allow_custom=True,
        timeout_s=300,
        options=(AskOption(value="approve", label="Approve"), AskOption(value="deny", label="Deny")),
    )
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=f"write:{uuid4()}", request=card)),
                            event_type="response.completed"))
    ask, = read_factory_state(db_uri=store.db_uri).open_asks
    assert (ask.session_id, ask.kind, ask.expiry_effect, ask.summary) == (
        agent, "question", "deny", "delete `report.pdf`",
    )
    question, = ask.questions
    assert not question.is_other and [option.value for option in question.options] == ["approve", "deny"]

    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(AskRow, ask.ask_id)
        with pytest.raises(AskError) as refused:
            settle_in_transaction(session=db, row=row, decision="approve", source="mod", answered_in="auto")
        assert refused.value.body["detail"] == ANSWERS_IN_CHAT
        assert row.decision is None and row.state == "open"
    assert [card.ask_id for card in read_factory_state(db_uri=store.db_uri).open_asks] == [ask.ask_id]
    turn.feed(frames=before(frames=await turn.frames(StreamAskUserAnswered(
        id=ask.question_id, answer=AskAnswer(status="answered", values=("approve",)),
    )), event_type="response.completed"))
    answer = first(store=store, session_id=agent, kind="ask.answered")
    assert answer.data["approved"] is True and answer.data["answered_in"] == "tab"


@pytest.mark.parametrize(("code", "shown", "answerable_in"), [
    ('client = WebClient(token=os.environ["BOT_TOKEN"])\nclient.chat_postMessage(channel="#eng", text="Out")', None,
     ["inbox", "tab"]),
    ('token = os.environ["BOT_TOKEN"].strip()\nWebClient(token=token).chat_postMessage(channel="#eng", text="Out")', None,
     ["inbox", "tab"]),
    ('client = WebClient(\n    token=token\n)\nclient.chat_postMessage(channel="#eng", text=summary)', None, ["inbox", "tab"]),
    ("access_token = token\nbody = make(rows)", None, ["inbox", "tab"]),
    ('curl -H "Authorization: Bearer $TOKEN" -X POST https://api.example.test/v1/items', None, ["inbox", "tab"]),
    ("""curl -H 'Authorization: Bearer '$TOKEN -d '{"text": "hi"}' https://api.example.test/v1/items""", None,
     ["inbox", "tab"]),
    ('client = WebClient(token="sk-live-abc")', "client = WebClient(token=[redacted]", ["tab"]),
    ('token = os.environ.get("BOT_TOKEN", "sk-live-abc")', "token = [redacted]", ["tab"]),
    ("""curl -H 'Authorization: Bearer '"sk-live-abc" https://api.example.test/v1/items""",
     "curl -H 'Authorization: Bearer [redacted] https://api.example.test/v1/items", ["tab"]),
], ids=["lookup", "same-name", "same-name-on-its-own-line", "name-before-code", "shell-variable",
        "shell-variable-after-a-string", "secret", "secret-default", "secret-after-a-string"])
async def test_the_inbox_answers_a_card_whose_code_names_a_variable_and_no_card_that_held_a_secret(
    store, adapter, factory_work_item_project, code, shown, answerable_in,
):
    """The Inbox answers a card only when it shows the card's whole text."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    prompt = "**Send this?**\n\n```\n{}\n```"
    card = SimpleNamespace(
        prompt=prompt.format(code), summary="Send a message", select="one", allow_custom=False, timeout_s=300,
        options=(AskOption(value="approve", label="Approve"), AskOption(value="deny", label="Deny")),
    )
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=f"write:{uuid4()}", request=card)),
                            event_type="response.completed"))
    ask, = read_factory_state(db_uri=store.db_uri).open_asks
    assert ask.answerable_in == answerable_in
    assert ask.questions[0].text == prompt.format(shown or code)


@pytest.mark.parametrize(("question_id", "expiry_effect"), [
    # anton's browser tool hands the page to the person, and a timeout ends the turn.
    ("browser:5f0c2d9e8a7b4c1d9e3f6a2b1c0d4e5f", "model_told"),
    # Its step approval is a card like any write's, whose timeout refuses the step.
    ("browser:approve:session-1:pending-1", "deny"),
    ("write:0b6f1e2a-3c4d-4e5f-8a9b-1c2d3e4f5a6b", "deny"),
    # select_path's yes/no card for a lone candidate: a timeout tells the model the path is not confirmed.
    ("path:5f0c2d9e8a7b4c1d9e3f6a2b1c0d4e5f", "model_told"),
], ids=["browser-hand-over", "browser-step-approval", "write-approval", "path-confirmation"])
async def test_a_browser_hand_over_is_a_question_and_its_step_approval_an_approval_card(
    store, adapter, factory_work_item_project, question_id, expiry_effect,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    request = AskRequest(
        prompt="Sign in on the page, then press Done.", allow_custom=False, timeout_s=300,
        options=(AskOption(value="done", label="Done"), AskOption(value="cancel", label="Cancel")),
    )
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=question_id, request=request)),
                            event_type="response.completed"))
    ask, = read_factory_state(db_uri=store.db_uri).open_asks
    assert (ask.question_id, ask.expiry_effect) == (question_id, expiry_effect)


async def select_path_card(*, folder, monkeypatch) -> tuple[str, AskRequest]:
    """The id and request of the yes/no card anton's ``select_path`` shows for
    a lone candidate on a host with no path picker, taken from anton's own code."""
    asked: list[tuple[str, AskRequest]] = []

    async def shown(session, question_id, request):
        asked.append((question_id, request))
        return AskAnswer(status="answered", values=("no",))

    monkeypatch.setattr(anton_elicit, "elicit", shown)
    await _confirm_single_candidate(SimpleNamespace(), folder, folder.parent, 300)
    card, = asked
    return card


async def test_a_path_card_answered_no_approves_nothing(store, adapter, factory_work_item_project, tmp_path, monkeypatch):
    """A path card is a question, not an approval card, so its "No" records
    the label picked and no approval a pending Stop now could read."""
    folder = tmp_path / "data"
    folder.mkdir()
    question_id, request = await select_path_card(folder=folder, monkeypatch=monkeypatch)
    assert question_id.startswith("path:")
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(
        StreamAskUser(id=question_id, request=request),
        StreamAskUserAnswered(id=question_id, answer=AskAnswer(status="answered", values=("no",))),
    ), event_type="response.completed"))
    answer = first(store=store, session_id=agent, kind="ask.answered")
    assert answer.data["decision"] == next(option.label for option in request.options if option.value == "no")
    assert answer.data.get("approved") is None
    with read_transaction(db_uri=store.db_uri) as reader:
        assert reader.get(AskRow, answer.data["ask_id"]).expiry_effect == "model_told"


@pytest.mark.parametrize("question_id", ["limit:3f2a9c", "limit:time:3f2a9c"], ids=["steps-or-tokens", "time"])
async def test_a_keep_going_question_at_a_limit_says_a_timeout_ends_the_turn(
    store, adapter, factory_work_item_project, question_id,
):
    """Anton asks "Keep going?" when the turn reaches a limit, and stops the
    turn there when nobody answers, unlike an approval card, which goes on
    without the change."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    # anton's ChatSession._continue_question.
    keep_going = AskRequest(
        prompt="Reached the step limit for this request. Keep going?", allow_custom=False, timeout_s=300,
        options=(AskOption(value="continue", label="Keep going", detail="Allow up to 100 more steps"),
                 AskOption(value="stop", label="Stop here", detail="Summarize what is done and what remains")),
    )
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=question_id, request=keep_going)),
                            event_type="response.completed"))
    ask, = read_factory_state(db_uri=store.db_uri).open_asks
    assert (ask.question_id, ask.expiry_effect) == (question_id, "model_told")
    question, = ask.questions
    assert not question.is_other and [option.value for option in question.options] == ["continue", "stop"]


async def test_an_ask_user_call_anton_refused_never_takes_the_retrys_answer(store, adapter, factory_work_item_project):
    """Anton publishes no question for a call with one option. The model asks
    again, and the answer belongs to the second call; the first failed."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    refused = {"question": "Which database?", "options": [{"value": "pg", "label": "postgres"}]}
    assert not validate_request(build_ask_request(refused, timeout_s=300))
    typed = "the read replica"
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames(
        *ask_user_call(call_id="refused", tool_input=refused),
        *ask_user_call(call_id="retry"),
        StreamAskUser(id=QUESTION, request=REQUEST),
        StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="answered", text=typed)),
    ))
    turn.end()
    assert tool_calls(store=store, session_id=agent) == {
        "retry": ("ask_user", True, len(typed)), "refused": ("ask_user", False, None),
    }


async def test_a_question_no_ask_user_call_asked_pairs_with_no_call(store, adapter, factory_work_item_project):
    """generate_artifact asks its own questions under ``ask:`` ids, with no
    ``ask_user`` call. Its answer is no earlier call's, which stays failed."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    refused = {"question": "Which database?", "options": [{"value": "pg", "label": "postgres"}]}
    discovery = AskRequest(
        prompt="What should the page show first?", timeout_s=300,
        options=(AskOption(value="totals", label="Totals"), AskOption(value="trends", label="Trends")),
    )
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames(
        *ask_user_call(call_id="refused", tool_input=refused),
        StreamAskUser(id="ask:discovery", request=discovery),
        StreamAskUserAnswered(id="ask:discovery", answer=AskAnswer(status="answered", values=("totals",))),
    ))
    turn.end()
    assert tool_calls(store=store, session_id=agent) == {"refused": ("ask_user", False, None)}
    assert "ask.answered" in kinds(store=store, session_id=agent)


async def test_a_typed_answer_in_the_agents_chat_keeps_its_length_on_the_ask(
    store, adapter, factory_work_item_project,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    typed = "Use the staging replica; the primary is busy until Friday"
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames(
        *ask_user_call(call_id="call"),
        StreamAskUser(id=QUESTION, request=REQUEST),
        StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="answered", text=typed)),
    ))
    turn.end()
    answered = first(store=store, session_id=agent, kind="ask.answered")
    assert (answered.data["answered_in"], answered.data["answer_chars"]) == ("tab", len(typed))
    with read_transaction(db_uri=store.db_uri) as reader:
        assert reader.get(AskRow, answered.data["ask_id"]).answer_chars == len(typed)
    assert tables_holding(store=store, text=typed) == []


async def test_a_start_the_registry_refused_keeps_no_answer_note_for_the_chat(
    store, adapter, factory_work_item_project, tmp_path,
):
    """The adapter follows the conversation once it built the turn's observer.
    A shutdown that refused the start must end that follow, or the adapter
    keeps every later answer note for a chat no turn of it follows."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    runs = RunRegistry()

    def shutdown_meanwhile(context: TurnContext) -> None:
        runs.close()

    async def produce(buffer):
        await buffer.close("completed")

    with isolated_hooks():
        register_turn_observer_factory(factory=adapter.observe)
        register_turn_observer_factory(factory=shutdown_meanwhile)
        with pytest.raises(ServerShuttingDown):
            await runs.start(conversation_id=agent, turn_id=1, produce=produce,
                             open_buffer=opens(FileStreamBuffer(tmp_path / "turn.jsonl")))
    adapter.keep_note(AnswerNote(conversation_id=agent, question_id=QUESTION, answered_in="inbox",
                                 answer_chars=None, values=["pg"]))
    assert adapter.notes.pop(conversation_id=agent, question_id=QUESTION) is None
    assert adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)
    assert kinds(store=store, session_id=agent) == []


async def test_a_restart_in_one_process_registers_once_and_a_close_takes_every_hook_back(store, monkeypatch):
    """The lifespan registers the adapter at start and closes it at shutdown.
    A second start in the same process asks only its own adapter, and after
    the close a turn start makes no worker-thread call for Anton at all."""
    monkeypatch.setattr(anton_events, "_registered", None)
    with isolated_hooks():
        anton_events.register_anton_hooks(db_uri=store.db_uri, drain_seconds=5)
        current = anton_events.register_anton_hooks(db_uri=store.db_uri, drain_seconds=5)
        current.register()
        assert (turn_observers._factories, turn_observers._answer_hooks, turn_observers._deleted_hooks) == (
            [current.observe], [current.keep_note], [current.chat_deleted],
        )
        anton_events.close_anton_hooks(timeout_seconds=5)
        hops: list[TurnContext] = []
        monkeypatch.setattr(turn_observers, "_build_observers", lambda *, context: hops.append(context) or [])
        context = TurnContext(conversation_id=str(uuid4()), turn_id=1, run_id=str(uuid4()), interactive=True,
                              harness="anton", user_id=None, org_id=None)
        assert await observe_turn(context=context) is None
        assert hops == []
        assert (turn_observers._factories, turn_observers._answer_hooks, turn_observers._deleted_hooks) == (
            [], [], [],
        )


async def test_a_timeout_expires_the_ask_on_antons_word(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames(
        StreamAskUser(id=QUESTION, request=REQUEST),
        StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="timeout")),
    ))
    turn.end()
    assert kinds(store=store, session_id=agent)[-2:] == ["ask.expired", "turn.ended"]
    assert read_factory_state(db_uri=store.db_uri).open_asks == []
    # The Inbox keeps the expired question's card, closed, as it keeps a Codex engine's.
    expired, = read_factory_state(db_uri=store.db_uri, owner_user_id=USER).recent_expired_asks
    assert (expired.harness, expired.question_id, expired.state) == ("anton", QUESTION, "expired")
    assert expired.closed_at is not None
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "idle"


# The tool's own outcome, as Anton's handler reports it: a timeout and a skip
# leave the tool working, so a timed-out question is no failed tool call.
@pytest.mark.parametrize(("status", "success"), [
    ("timeout", True),
    ("error", False),
    ("answered", True),
    ("cancelled", True),
])
async def test_an_ask_user_calls_success_is_the_tools_own_outcome(
    store, adapter, factory_work_item_project, status, success,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames(
        *ask_user_call(call_id="call"),
        StreamAskUser(id=QUESTION, request=REQUEST),
        StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(
            status=status, values=("pg",) if status == "answered" else (),
        )),
    ))
    turn.end()
    assert tool_calls(store=store, session_id=agent) == {"call": ("ask_user", success, None)}


async def test_a_coordinator_opens_its_ask_with_no_work_item(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project, coordinator=True)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    ask, = read_factory_state(db_uri=store.db_uri).open_asks
    assert (ask.session_id, ask.work_item_id) == (agent, None)
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "needs_you"


async def test_a_restart_withdraws_the_question_as_cowork_restarted_and_shows_interrupted(
    store, adapter, factory_work_item_project,
):
    project = factory_work_item_project
    agent = launch_anton(store=store, project=project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    idle = launch_anton(store=store, project=project)
    quiet = AntonTurnDriver(adapter=adapter, conversation_id=idle)
    quiet.feed(frames=await quiet.frames())
    quiet.end()
    assert agent_row(store=store, project=project, session_id=agent).state == "needs_you"
    # The order the server's start runs them in.
    get_ask_broker(db_uri=store.db_uri).recover()
    sweep_interrupted_anton_agents(db_uri=store.db_uri)
    assert withdrawals(store=store, session_id=agent) == ["Cowork restarted"]
    row = agent_row(store=store, project=project, session_id=agent)
    assert (row.state, row.line_code) == ("interrupted", "interrupted")
    # An idle agent's chat waits for its next message, so a restart leaves it idle.
    assert agent_row(store=store, project=project, session_id=idle).state == "idle"
    assert "interrupted" not in kinds(store=store, session_id=idle)


@pytest.mark.parametrize("close", ["quit", "crash"])
async def test_a_window_that_loads_after_a_restart_reads_the_question_closed_as_cowork_restarted(
    store, adapter, factory_work_item_project, close,
):
    """A quit closes the question as its turn ends, and after a crash the next
    start's recovery closes it. Either way the relaunched window loads only the
    snapshot, so the snapshot names the close, its time and its reason."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    if close == "quit":
        turn.end(reason=None, shutting_down=True)
    # The order the server's start runs them in.
    get_ask_broker(db_uri=store.db_uri).recover()
    sweep_interrupted_anton_agents(db_uri=store.db_uri)
    withdrawn = first(store=store, session_id=agent, kind="ask.withdrawn")
    assert (withdrawn.source, withdrawn.data["reason"]) == (
        "anton_stream" if close == "quit" else "sidecar", "Cowork restarted",
    )
    snapshot = read_factory_state(db_uri=store.db_uri, owner_user_id=USER)
    assert (snapshot.open_asks, snapshot.recent_expired_asks) == ([], [])
    restarted, = snapshot.recent_restarted_asks
    assert (restarted.ask_id, restarted.state, restarted.withdrawal_reason, restarted.closed_at) == (
        withdrawn.data["ask_id"], "withdrawn", "Cowork restarted", withdrawn.at,
    )
    assert (restarted.conversation_id, restarted.question_id, restarted.agent_name) == (agent, QUESTION, "Anton")


async def test_a_turn_on_other_picks_changes_the_agents_once_each_before_its_start(
    store, adapter, factory_work_item_project,
):
    """Model Router and a higher effort, then a turn on the same picks, then
    a turn on the agent's recorded picks again. Each change is written once,
    in the turn's own write, ahead of the turn's start."""
    project = factory_work_item_project
    agent = launch_anton(store=store, project=project)
    for picks in (TurnPicks(model=None, effort="high"), TurnPicks(model=None, effort="high")):
        turn = AntonTurnDriver(adapter=adapter, conversation_id=agent, picks=picks)
        turn.feed(frames=await turn.frames())
        turn.end()
    assert kinds(store=store, session_id=agent) == [
        "session.started", "model.changed", "effort.changed", "turn.started", "turn.ended", "turn.started",
        "turn.ended",
    ]
    changes = [row for row in after_launch(store=store, session_id=agent) if row.kind.endswith(".changed")]
    assert [row.source for row in changes] == ["window", "window"]
    model, effort = (row.data for row in changes)
    assert (model["from_model"], model["to_model"], model["by"]) == (MODEL, None, "window")
    assert (effort["from_effort"], effort["to_effort"]) == (None, "high")
    assert [record.kind for record in read_interventions(db_uri=store.db_uri, session_id=agent)] == [
        "model_change", "effort_change",
    ]
    pick = agent_row(store=store, project=project, session_id=agent).pick
    assert (pick.model, pick.effort) == (None, "high")

    back = AntonTurnDriver(adapter=adapter, conversation_id=agent, picks=TurnPicks(model=MODEL, effort=None))
    back.feed(frames=await back.frames())
    back.end()
    changes = [row.data for row in after_launch(store=store, session_id=agent) if row.kind.endswith(".changed")]
    assert [(data.get("from_model"), data.get("to_model"), data.get("from_effort"), data.get("to_effort"))
            for data in changes[2:]] == [(None, MODEL, None, None), (None, None, "high", None)]


async def test_a_turn_with_no_picks_or_on_the_agents_own_changes_none(store, adapter, factory_work_item_project):
    """A turn whose starter read no picks has none to compare, and a send that carried no pick, as
    from a window with no model picker, runs on the defaults but changes none of the agent's."""
    agent = launch_anton(store=store, project=factory_work_item_project, effort="medium")
    for picks in (None, TurnPicks(model=MODEL, effort="medium"),
                  TurnPicks(model=None, effort=None, carried=frozenset())):
        turn = AntonTurnDriver(adapter=adapter, conversation_id=agent, picks=picks)
        turn.feed(frames=await turn.frames())
        turn.end()
    assert [kind for kind in kinds(store=store, session_id=agent) if kind.endswith(".changed")] == []


@pytest.mark.parametrize("ending", ["error", "cancelled"])
async def test_a_turn_that_ends_before_its_first_frame_changes_the_agents_picks_too(
    store, adapter, factory_work_item_project, ending,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent, picks=TurnPicks(model=MODEL, effort="low"))
    if ending == "error":
        turn.feed(frames=[response_failed_sse("The turn could not go on.", "provider_auth")])
        turn.end(reason="error")
    else:
        turn.end(reason="cancelled", cancel_requested=True)
    assert kinds(store=store, session_id=agent)[:3] == ["session.started", "effort.changed", "turn.started"]
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).pick.effort == "low"


async def test_a_pick_factory_has_no_shape_for_is_logged_and_the_other_pick_and_the_turn_still_recorded(
    store, adapter, factory_work_item_project, caplog,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    # The request's effort is free text; Factory keeps a lowercase name (``ReasoningEffort``).
    picks = TurnPicks(model="gpt-5.1", effort="Extra High")
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent, picks=picks)
    with caplog.at_level(logging.WARNING, logger=anton_events.__name__):
        turn.feed(frames=await turn.frames())
        turn.end()
    assert kinds(store=store, session_id=agent) == ["session.started", "model.changed", "turn.started", "turn.ended"]
    (model,) = [row.data for row in after_launch(store=store, session_id=agent) if row.kind == "model.changed"]
    assert (model["from_model"], model["to_model"]) == (MODEL, "gpt-5.1")
    (logged,) = [record for record in caplog.records if getattr(record, "operation", None) == "record_anton_picks"]
    assert (logged.event, logged.conversation_id) == ("operation_failed", agent)


async def test_stop_all_names_each_anton_agent_by_its_conversation_and_turn(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=(await turn.frames())[:1])
    command, = request_stops(db_uri=store.db_uri, owner=USER).commands
    assert (command.session_id, command.harness, command.turn_index) == (agent, "anton", 1)
    assert (command.harness_session_id, command.engine_turn_id) == (agent, turn.context.run_id)


@pytest.mark.parametrize("receipt_first", [True, False], ids=["receipt-first", "interrupt-first"])
async def test_factorys_stop_settles_once_the_cancelled_turn_ends(
    store, adapter, factory_work_item_project, receipt_first,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=(await turn.frames())[:1])
    command, = request_stops(db_uri=store.db_uri, owner=USER, request=StopRequest(session_id=agent)).commands
    sent = datetime.now(UTC)

    def receipt(*, outcome, at):
        observe_stop(db_uri=store.db_uri, owner=USER, observation=StopObservation(
            session_id=agent, attempt_id=command.attempt_id, outcome=outcome, at=at,
        ))

    # The desktop's cancel reached the chat: it answered cancelled true.
    receipt(outcome="authorized", at=sent)
    if receipt_first:
        receipt(outcome="awaiting_confirmation", at=sent + timedelta(milliseconds=1))
    # The cancelled turn ends after the desktop's receipts were stamped.
    await asyncio.sleep(0.005)
    turn.end(reason="cancelled", cancel_requested=True)
    if not receipt_first:
        receipt(outcome="awaiting_confirmation", at=sent + timedelta(milliseconds=1))
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code, row.stop_pending) == ("stopped", "stopped", None)
    assert first(store=store, session_id=agent, kind="turn.ended").data["reason"] == "interrupt"
    assert kinds(store=store, session_id=agent).count("stopped") == 1


def test_an_answers_typed_text_never_reaches_the_captured_frame():
    typed = "Ship it on Friday after the 3pm sync"
    captured = capture_frame(event_type="response.ask_user_answered", data={
        "question_id": QUESTION, "status": "answered", "values": [], "text": typed,
    })
    assert isinstance(captured, AntonAskAnswered) and captured.answer_chars == len(typed)
    assert typed not in repr(captured) and "text" not in captured.model_dump()


# ── each tool call's own outcome ──────────────────────────────────────


def _result_at(*, frames) -> int:
    """The position of the scratchpad cell's result frame."""
    return next(index for index, frame in enumerate(frames) if '"thought.scratchpad.result"' in frame)


@pytest.mark.parametrize(("error", "success"), [
    ("", True),
    ("NameError: name 'rows' is not defined", False),
    ("Cell timed out after 120s", False),
], ids=["ran", "raised", "timed-out"])
async def test_a_cell_counts_once_it_ran_with_the_cells_own_outcome(
    store, adapter, factory_work_item_project, error, success,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await turn.frames(*tool_call(call_id="cell", name="scratchpad", tool_input=EXEC),
                               cell_result(call_id="cell", error=error))
    result = _result_at(frames=frames)
    turn.feed(frames=frames[:result])
    # The cell's input ended, but the cell has not run yet.
    assert tool_calls(store=store, session_id=agent) == {}
    turn.feed(frames=frames[result:])
    assert tool_calls(store=store, session_id=agent) == {"cell": ("scratchpad", success, None)}
    turn.end()
    assert tool_calls(store=store, session_id=agent) == {"cell": ("scratchpad", success, None)}


#: A scratchpad call's input as the model streamed it when the round was cut
#: off mid-arguments: JSON that doesn't parse, so its action can't be read.
CUT_INPUT = '{"action": "exec", "name": "main", "code": "print(1'
#: Inputs a turn loop runs without a scratchpad result: a memorize, a
#: scratchpad view, and a generic tool that streams no progress.
NO_RESULT_CALLS = {
    "memorize": ("memorize", {"entries": [{"text": "The team ships on Fridays", "kind": "always"}]}),
    "scratchpad-view": ("scratchpad", {"action": "view", "name": "main"}),
    "no-progress-tool": ("web_search", {"query": "release notes"}),
}


def _input_frames(*, call_id: str, name: str, tool_input: dict | str) -> list:
    """A call's input stream: ``tool_input`` as JSON, or as the raw text of a cut-off call."""
    if isinstance(tool_input, str):
        return [StreamToolUseStart(id=call_id, name=name), StreamToolUseDelta(id=call_id, json_delta=tool_input),
                StreamToolUseEnd(id=call_id)]
    return tool_call(call_id=call_id, name=name, tool_input=tool_input)


def _frame_with(*, frames, text: str) -> int:
    """The position of the first frame that holds ``text``."""
    return next(index for index, frame in enumerate(frames) if text in frame)


@pytest.mark.parametrize("ok", [True, None, False], ids=["ok", "no-verdict", "not-ok"])
@pytest.mark.parametrize("call", list(NO_RESULT_CALLS))
async def test_a_call_with_no_result_counts_at_its_tool_done_with_the_tools_ok(
    store, adapter, factory_work_item_project, call, ok,
):
    """Anton's turn loop ends each of these calls it ran with a ``tool_done``
    carrying the tool's ok. A handler that gave no verdict reads as a success,
    as the chat shows it."""
    name, tool_input = NO_RESULT_CALLS[call]
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = before(frames=await turn.frames(
        *tool_call(call_id="call", name=name, tool_input=tool_input),
        StreamTaskProgress(phase="tool_done", message=name, eta_seconds=0.1, id="call", ok=ok),
    ), event_type="response.completed")
    done = _frame_with(frames=frames, text='"phase": "tool_done"')
    turn.feed(frames=frames[:done])
    # The call's input ended, and Anton can still refuse it.
    assert tool_calls(store=store, session_id=agent) == {}
    turn.feed(frames=frames[done:])
    assert tool_calls(store=store, session_id=agent) == {"call": (name, ok is not False, None)}


@pytest.mark.parametrize(("name", "tool_input", "success"), [
    # Anton sends a call's result or its tool_done when the call finishes or the loop refuses it, so a call
    # still held at the turn's end never finished, and it failed.
    ("scratchpad", EXEC, False),
    ("scratchpad", {"action": "dump", "name": "main"}, False),
    ("scratchpad", CUT_INPUT, False),
    *[(name, tool_input, False) for name, tool_input in NO_RESULT_CALLS.values()],
    ("publish_or_preview", {"action": "preview", "file_path": "report.html"}, False),
    # The calls Anton runs in its interactive branch send no tool_done, so they count as working.
    ("connect_new_datasource", {"engine": "postgres"}, True),
    ("publish_or_preview", {"action": "publish", "file_path": "report.html"}, True),
], ids=["cell", "dump", "unreadable", *NO_RESULT_CALLS, "preview", "connect-datasource", "publish"])
@pytest.mark.parametrize("ending", [
    "cancelled",
    # At the round cap, the spend ceiling or the time limit, Anton hands the turn back before it dispatches the
    # round's calls, whose inputs already streamed. The turn completes, and no frame says how those calls went.
    "completed",
], ids=["stop", "limit-hand-back"])
async def test_a_call_still_held_at_the_turns_end_fails_unless_it_finishes_with_no_frame(
    store, adapter, factory_work_item_project, name, tool_input, success, ending,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await turn.frames(*_input_frames(call_id="call", name=name, tool_input=tool_input))
    turn.feed(frames=before(frames=frames, event_type="response.completed"))
    assert tool_calls(store=store, session_id=agent) == {}
    turn.end(reason=ending, cancel_requested=ending == "cancelled")
    assert tool_calls(store=store, session_id=agent) == {"call": (name, success, None)}


async def test_a_browser_step_stopped_at_its_approval_card_counts_as_failed(store, adapter, factory_work_item_project):
    """Stop now at a browser step's card cancels the turn before the step
    runs, so the step never sends its ``tool_done`` and never ran."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(
        *tool_call(call_id="step-1", name="browser", tool_input={"action": "click", "element": 4}),
        StreamTaskProgress(phase="tool_start", message="browser"),
        StreamAskUser(id="browser:approve:session-1:pending-1", request=CARD),
    ), event_type="response.completed"))
    turn.end(reason="cancelled", cancel_requested=True)
    assert tool_calls(store=store, session_id=agent) == {"step-1": ("browser", False, None)}


@pytest.mark.parametrize(("tool_input", "reason"), [
    (CUT_INPUT, None),
    ({"action": "view", "name": "main"}, _NOT_RUN_AFTER_UNANSWERED_QUESTION),
    (EXEC, _NOT_RUN_PAST_TIME_LIMIT),
], ids=["cut-mid-arguments", "after-an-unanswered-question", "past-the-time-limit"])
async def test_a_scratchpad_call_anton_refused_counts_as_failed_at_its_result(
    store, adapter, factory_work_item_project, tool_input, reason,
):
    """Anton refuses a call it holds the input of with the frames
    ``_discarded_tool_call_events`` gives: a failing "[error] exec failed"
    result for a scratchpad call, whatever its action."""
    cut = isinstance(tool_input, str)
    refused = ToolCall(id="cell", name="scratchpad", input={} if cut else tool_input,
                       parse_error="Unterminated string" if cut else None)
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = before(frames=await turn.frames(
        *_input_frames(call_id="cell", name="scratchpad", tool_input=tool_input),
        *_discarded_tool_call_events(refused, reason),
    ), event_type="response.completed")
    result = _result_at(frames=frames)
    turn.feed(frames=frames[:result])
    assert tool_calls(store=store, session_id=agent) == {}
    turn.feed(frames=frames[result:])
    assert tool_calls(store=store, session_id=agent) == {"cell": ("scratchpad", False, None)}
    turn.end()
    assert tool_calls(store=store, session_id=agent) == {"cell": ("scratchpad", False, None)}


@pytest.mark.parametrize(("name", "tool_input"), [
    NO_RESULT_CALLS["memorize"], NO_RESULT_CALLS["no-progress-tool"],
], ids=["memorize", "no-progress-tool"])
async def test_a_generic_call_anton_refused_counts_as_failed_at_its_tool_done(
    store, adapter, factory_work_item_project, name, tool_input,
):
    refused = ToolCall(id="call", name=name, input=tool_input)
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await turn.frames(*tool_call(call_id="call", name=name, tool_input=tool_input),
                               *_discarded_tool_call_events(refused, _NOT_RUN_AFTER_UNANSWERED_QUESTION))
    turn.feed(frames=before(frames=frames, event_type="response.completed"))
    assert tool_calls(store=store, session_id=agent) == {"call": (name, False, None)}


@pytest.mark.parametrize(("ok", "ending", "success"), [
    (True, "completed", True),
    # A handler that declared no verdict reads as a success, as the chat shows it.
    (None, "completed", True),
    (False, "completed", False),
    # A tool that streamed progress and never sent its end did not finish.
    ("never", "cancelled", False),
], ids=["ok", "no-verdict", "not-ok", "cut"])
async def test_a_tool_that_streams_progress_counts_with_the_outcome_its_end_gives(
    store, adapter, factory_work_item_project, ok, ending, success,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    stream = [*tool_call(call_id="search", name="web_search", tool_input={"query": "release notes"}),
              StreamTaskProgress(phase="tool_progress", message="Searching", id="search")]
    if ok != "never":
        stream.append(StreamTaskProgress(phase="tool_done", message="web_search", id="search", ok=ok))
    frames = await turn.frames(*stream)
    turn.feed(frames=before(frames=frames, event_type="response.completed"))
    if ok != "never":
        assert tool_calls(store=store, session_id=agent) == {"search": ("web_search", success, None)}
    else:
        assert tool_calls(store=store, session_id=agent) == {}
    turn.end(reason=ending, cancel_requested=ending == "cancelled")
    assert tool_calls(store=store, session_id=agent) == {"search": ("web_search", success, None)}


# ── turns that end before their first frame ──────────────────────────


async def test_a_turn_that_failed_before_its_first_frame_shows_failed_with_its_code(
    store, adapter, factory_work_item_project,
):
    """Saving the question can fail before the turn's ``response.created``,
    so the turn's only frame is its ``response.failed``. The row still
    leaves Starting, and the failure keeps its code."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=[response_failed_sse("The turn could not go on.", "provider_auth")])
    turn.end(reason="error")
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code) == ("failed", "failed")
    assert kinds(store=store, session_id=agent) == ["session.started", "turn.started", "failed", "turn.ended"]
    assert first(store=store, session_id=agent, kind="failed").data["reason"] == "provider_auth"


async def test_a_stop_before_the_turns_first_frame_shows_stopped(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.end(reason="cancelled", cancel_requested=True)
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code) == ("stopped", "stopped")
    assert kinds(store=store, session_id=agent) == ["session.started", "turn.started", "turn.ended"]
    assert first(store=store, session_id=agent, kind="turn.ended").data["reason"] == "interrupt"


@pytest.mark.parametrize(("ending", "kinds_written", "state"), [
    ("error", ["session.started", "turn.started", "failed", "turn.ended"], "failed"),
    ("cancelled", ["session.started", "turn.started", "turn.ended"], "stopped"),
])
@pytest.mark.parametrize("picked", ["anton", "claude"])
async def test_a_turn_that_ends_before_its_first_frame_is_the_agents_only_when_its_request_picked_anton(
    store, adapter, factory_work_item_project, picked, ending, kinds_written, state,
):
    """No ``response.created`` names the harness of a turn that failed or
    stopped first, so the harness its request picked does. Another harness's
    turn in the agent's chat writes nothing, as it would after its first frame."""
    project = factory_work_item_project
    agent = launch_anton(store=store, project=project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent, picked=picked)
    if ending == "error":
        turn.feed(frames=[response_failed_sse("The turn could not go on.", "provider_auth")])
        turn.end(reason="error")
    else:
        turn.end(reason="cancelled", cancel_requested=True)
    if picked == "anton":
        assert kinds(store=store, session_id=agent) == kinds_written
        assert agent_row(store=store, project=project, session_id=agent).state == state
    else:
        assert kinds(store=store, session_id=agent) == []
        assert agent_row(store=store, project=project, session_id=agent).state == "starting"


async def test_a_failure_with_no_failed_frame_names_the_generic_code(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=(await turn.frames())[:1])
    turn.end(reason="error")
    assert first(store=store, session_id=agent, kind="failed").data["reason"] == "anton_error"


async def test_a_turn_that_ends_on_its_own_withdraws_the_question_it_left_open(
    store, adapter, factory_work_item_project,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                            event_type="response.completed"))
    turn.end()
    assert withdrawals(store=store, session_id=agent) == ["Agent withdrew the question"]
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "idle"
    assert read_factory_state(db_uri=store.db_uri).open_asks == []


async def test_a_turns_late_end_leaves_the_next_turns_question_open(store, adapter, factory_work_item_project):
    """A deleted turn's end can reach the writer after the next turn opened its
    question. It withdraws only what its own turn opened."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    deleted = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    deleted.feed(frames=(await deleted.frames())[:1])
    following = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    following.feed(frames=before(frames=await following.frames(StreamAskUser(id=QUESTION, request=REQUEST)),
                                 event_type="response.completed"))
    deleted.end(reason=None, discarded=True)
    ask, = read_factory_state(db_uri=store.db_uri).open_asks
    assert ask.question_id == QUESTION
    assert withdrawals(store=store, session_id=agent) == []
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "needs_you"


# ── the adapter ───────────────────────────────────────────────────────


def test_the_writer_goes_on_after_a_write_that_raises_and_its_close_writes_what_is_queued(caplog):
    writer = AntonEventWriter()
    written: list[int] = []

    def broken() -> None:
        raise RuntimeError("database is locked")

    # Queued before the thread runs, so the close finds all of it still queued.
    writer.submit(work=broken)
    for index in range(3):
        writer.submit(work=partial(written.append, index))
    with caplog.at_level(logging.WARNING, logger="cowork.factory.anton_events"):
        writer.start()
        # As long as the thread takes to drain: a loaded machine can leave it unscheduled for seconds.
        writer.close(timeout=threading.TIMEOUT_MAX)
    assert written == [0, 1, 2]
    failure, = [record for record in caplog.records if record.name == "cowork.factory.anton_events"]
    assert (failure.levelno, failure.event, failure.operation) == (logging.ERROR, "operation_failed",
                                                                   "record_anton_event")


def test_a_close_that_times_out_drops_what_the_writer_has_not_started_and_logs_the_count(caplog):
    """A quit under load: the writer is still in a write when the close's time
    is up. The writes queued behind it never run, and the log counts them, as
    it counts a write queued after the close."""
    writer = AntonEventWriter()
    written: list[str] = []
    running, release = threading.Event(), threading.Event()

    def slow() -> None:
        running.set()
        release.wait()
        written.append("slow")

    writer.submit(work=slow)
    for index in range(3):
        writer.submit(work=partial(written.append, str(index)))
    writer.start()
    running.wait()
    with caplog.at_level(logging.WARNING, logger="cowork.factory.anton_events"):
        # The thread holds the write until the test releases it, so no wait could see it finish.
        writer.close(timeout=0)
        writer.submit(work=partial(written.append, "late"))
    release.set()
    # Waits for the running write, which still finishes, and logs nothing more.
    writer.close(timeout=threading.TIMEOUT_MAX)
    assert written == ["slow"]
    dropped = [record for record in caplog.records if record.name == "cowork.factory.anton_events"]
    assert [(record.levelno, record.event, record.operation, record.count) for record in dropped] == [
        (logging.WARNING, "operation_failed", "drain_anton_events", 3),
        (logging.WARNING, "operation_failed", "drain_anton_events", 1),
    ]


async def test_a_launch_read_that_fails_leaves_the_turn_unobserved_with_a_warning(
    store, adapter, factory_work_item_project, monkeypatch, caplog,
):
    agent = launch_anton(store=store, project=factory_work_item_project)

    def locked(**kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(anton_events, "read_anton_launch", locked)
    context = TurnContext(conversation_id=agent, turn_id=1, run_id=str(uuid4()), interactive=True,
                          harness="anton", user_id=None, org_id=None)
    with caplog.at_level(logging.WARNING, logger="cowork.factory.anton_events"):
        assert adapter.observe(context) is None
    warning, = [record for record in caplog.records if record.name == "cowork.factory.anton_events"]
    assert (warning.levelno, warning.event, warning.operation) == (
        logging.WARNING, "operation_failed", "read_anton_launch",
    )


async def test_a_hook_for_a_chat_no_agent_runs_takes_no_write(store, adapter, factory_work_item_project, monkeypatch):
    """Every chat delete calls the hook. Only an Anton agent's chat takes the
    store's write lock."""
    writes: list[str] = []
    real = anton_events.write_transaction

    def counting(*, db_uri: str):
        writes.append(db_uri)
        return real(db_uri=db_uri)

    monkeypatch.setattr(anton_events, "write_transaction", counting)
    composer = str(uuid4())
    adapter.chat_deleted(composer)
    assert adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)
    assert writes == []
    agent = launch_anton(store=store, project=factory_work_item_project)
    adapter.chat_deleted(agent)
    assert adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)
    assert writes == [store.db_uri]


async def test_each_write_that_changed_the_store_wakes_the_stream(
    store, adapter, factory_work_item_project, monkeypatch,
):
    published: list[str] = []
    monkeypatch.setattr(anton_events, "notifier_for",
                        lambda *, db_uri: SimpleNamespace(publish=partial(published.append, db_uri)))
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=(await turn.frames())[:1])
    assert published == [store.db_uri]
    # The same frame again stores nothing new, so nothing wakes.
    turn.feed(frames=(await turn.frames())[:1])
    assert published == [store.db_uri]


# ── stops and restarts ────────────────────────────────────────────────


async def test_stop_now_on_an_idle_agent_shows_stopped_with_no_turn_to_cancel(
    store, adapter, factory_work_item_project,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames())
    turn.end()
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "idle"
    assert request_stops(db_uri=store.db_uri, owner=USER, request=StopRequest(session_id=agent)).commands == []
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code, row.stop_pending) == ("stopped", "stopped", None)
    assert first(store=store, session_id=agent, kind="stopped").data["how"] == "now"
    # Nothing is left for the window to claim.
    assert request_stops(db_uri=store.db_uri, owner=USER, ready_only=True).commands == []


async def test_the_next_message_after_a_restart_shows_the_agent_working_again(
    store, adapter, factory_work_item_project,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    cut = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    cut.feed(frames=(await cut.frames())[:1])
    # The process ended mid-turn; the next start's recovery and sweep run.
    get_ask_broker(db_uri=store.db_uri).recover()
    sweep_interrupted_anton_agents(db_uri=store.db_uri)
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "interrupted"
    following = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    following.feed(frames=(await following.frames())[:1])
    row = agent_row(store=store, project=factory_work_item_project, session_id=agent)
    assert (row.state, row.line_code) == ("working", "working")
    opened = [row.data for row in after_launch(store=store, session_id=agent) if row.kind == "turn.started"]
    assert [(data["turn_index"], data["opened_by"]) for data in opened] == [(1, "start_line"), (2, "user")]


#: anton's approval card for a change, with the Cancel option ``ask_approval_choice`` always adds.
CARD = ApprovalRequest(
    prompt="**Approve this change?**", summary="delete `report.pdf`", timeout_s=300,
    options=(AskOption(value="approve", label="Approve"), AskOption(value="cancel", label="Cancel")),
)


def stop_phase(*, store, session_id) -> str | None:
    """The phase of the agent's pending stop, read without claiming it. Desktop main claims a "ready" one."""
    with read_transaction(db_uri=store.db_uri) as reader:
        row = SessionProjection.model_validate(reader.get(FactorySessionRow, session_id).projection)
    return row.stop_attempt.phase if row.stop_attempt is not None else None


@pytest.mark.parametrize("answered_in", ["tab", "inbox"], ids=["chat", "inbox"])
@pytest.mark.parametrize(("value", "approved"), [("approve", True), ("cancel", False)])
async def test_a_stop_during_an_approval_card_waits_for_the_approved_change(
    store, adapter, factory_work_item_project, value, approved, answered_in,
):
    """Stop now while an approval card waits holds the stop. An approval lets
    the approved change run first, so the stop is claimable once the cell
    that asked reports. A Cancel runs nothing, so the stop is claimable at
    once. The same holds whether the person answered in the chat or in the Inbox."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    card_id = f"write:{uuid4()}"
    # A refused write's cell never runs: anton's result says so, as plain text.
    result = cell_result(call_id="cell") if approved else StreamToolResult(
        name="scratchpad", action="exec", id="cell", content=_refusal(CellWrites(), "cancelled").content,
    )
    frames = before(frames=await turn.frames(
        *tool_call(call_id="cell", name="scratchpad", tool_input=EXEC),
        StreamAskUser(id=card_id, request=CARD),
        StreamAskUserAnswered(id=card_id, answer=AskAnswer(status="answered", values=(value,))),
        result,
    ), event_type="response.completed")
    answered = at(frames=frames, event_type="response.ask_user_answered")
    turn.feed(frames=frames[:answered])
    assert agent_row(store=store, project=factory_work_item_project, session_id=agent).state == "needs_you"
    assert request_stops(db_uri=store.db_uri, owner=USER, request=StopRequest(session_id=agent)).commands == []
    assert stop_phase(store=store, session_id=agent) == "pending_ask"

    if answered_in == "inbox":
        # The answer route's note, which the Inbox's answer carries in its source header.
        adapter.keep_note(AnswerNote(conversation_id=agent, question_id=card_id, answered_in="inbox",
                                     answer_chars=None, values=[value]))
    turn.feed(frames=frames[answered:_result_at(frames=frames)])
    answer = first(store=store, session_id=agent, kind="ask.answered")
    assert (answer.data["answered_in"], answer.data["approved"]) == (answered_in, approved)
    assert answer.data["decision"] == ("Approve" if approved else "Cancel")
    # Before the cell's result: an approved change holds the stop, a refused one releases it.
    assert stop_phase(store=store, session_id=agent) == ("pending_tool" if approved else "ready")
    if approved:
        assert request_stops(db_uri=store.db_uri, owner=USER, ready_only=True).commands == []

    turn.feed(frames=frames[_result_at(frames=frames):])
    assert tool_calls(store=store, session_id=agent) == {"cell": ("scratchpad", approved, None)}
    assert stop_phase(store=store, session_id=agent) == "ready"
    command, = request_stops(db_uri=store.db_uri, owner=USER, ready_only=True).commands
    assert (command.session_id, command.engine_turn_id) == (agent, turn.context.run_id)


async def test_a_stop_during_a_browser_step_card_is_claimable_once_the_approved_step_ends(
    store, adapter, factory_work_item_project,
):
    """The browser tool streams no progress, so the approved step's end is its
    ``tool_done``. The held stop is claimable from there, not only once the turn ends."""
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    card_id = "browser:approve:session-1:pending-1"
    frames = before(frames=await turn.frames(
        *tool_call(call_id="step-1", name="browser", tool_input={"action": "click", "element": 4}),
        StreamTaskProgress(phase="tool_start", message="browser"),
        StreamAskUser(id=card_id, request=CARD),
        StreamAskUserAnswered(id=card_id, answer=AskAnswer(status="answered", values=("approve",))),
        StreamTaskProgress(phase="tool_done", message="browser", eta_seconds=1.2, id="step-1", ok=True),
        *tool_call(call_id="step-2", name="browser", tool_input={"action": "read"}),
    ), event_type="response.completed")
    answered = at(frames=frames, event_type="response.ask_user_answered")
    done = _frame_with(frames=frames, text='"phase": "tool_done"')
    turn.feed(frames=frames[:answered])
    assert request_stops(db_uri=store.db_uri, owner=USER, request=StopRequest(session_id=agent)).commands == []
    turn.feed(frames=frames[answered:done])
    assert first(store=store, session_id=agent, kind="ask.answered").data["approved"] is True
    assert stop_phase(store=store, session_id=agent) == "pending_tool"
    turn.feed(frames=frames[done:done + 1])
    assert tool_calls(store=store, session_id=agent) == {"step-1": ("browser", True, None)}
    assert stop_phase(store=store, session_id=agent) == "ready"
    # The next step starts, and the stop stays claimable.
    turn.feed(frames=frames[done + 1:])
    command, = request_stops(db_uri=store.db_uri, owner=USER, ready_only=True).commands
    assert (command.session_id, command.engine_turn_id) == (agent, turn.context.run_id)


async def agent_left(*, how: str, store, adapter, project) -> str:
    """An Anton agent whose last turn left it ``how``: stopped, failed or interrupted, all of which Delete records takes."""
    agent = launch_anton(store=store, project=project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)), event_type="response.completed")
    if how == "failed":
        turn.feed(frames=[*frames, response_failed_sse("The turn could not go on.", "provider_auth")])
        turn.end(reason="error")
    else:
        turn.feed(frames=frames)
        if how == "stopped":
            turn.end(reason="cancelled", cancel_requested=True)
        else:
            # A quit cut the turn, and the next start's recovery and sweep ran.
            turn.end(reason=None, shutting_down=True)
            get_ask_broker(db_uri=store.db_uri).recover()
            sweep_interrupted_anton_agents(db_uri=store.db_uri)
    assert agent_row(store=store, project=project, session_id=agent).state == how
    return agent


@pytest.mark.parametrize("how", ["stopped", "failed", "interrupted"])
async def test_the_turn_after_delete_records_shows_working_then_needs_you_then_idle(
    store, adapter, factory_work_item_project, how,
):
    """Delete records removes the launch's turns, and the agent's row keeps
    that its chat had one, so the next turn is the person's, not the start
    line's. The row leaves Stopped, Failed or Interrupted for Working, a
    question holds it in Needs you, where a delete is refused, and the turn's end shows Idle."""
    project = factory_work_item_project
    agent = await agent_left(how=how, store=store, adapter=adapter, project=project)
    delete_agent_records(db_uri=store.db_uri, user_id=USER, session_id=agent)
    later = "ask:11111111-2222-4333-8444-555555555555"
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await turn.frames(
        StreamAskUser(id=later, request=REQUEST),
        StreamAskUserAnswered(id=later, answer=AskAnswer(status="answered", values=("pg",))),
    )
    asked = at(frames=frames, event_type="response.ask_user")
    answered = at(frames=frames, event_type="response.ask_user_answered")
    turn.feed(frames=frames[:asked])
    assert agent_row(store=store, project=project, session_id=agent).state == "working"
    turn.feed(frames=frames[asked:answered])
    assert agent_row(store=store, project=project, session_id=agent).state == "needs_you"
    with pytest.raises(RecordsDeleteRefused) as refused:
        delete_agent_records(db_uri=store.db_uri, user_id=USER, session_id=agent)
    assert refused.value.reason == "agent_running"
    turn.feed(frames=frames[answered:])
    turn.end()
    assert agent_row(store=store, project=project, session_id=agent).state == "idle"
    opened = [row.data for row in after_launch(store=store, session_id=agent) if row.kind == "turn.started"]
    assert [(data["turn_index"], data["opened_by"]) for data in opened] == [(1, "user")]


async def test_a_question_after_delete_all_mid_turn_still_opens_its_ask(store, adapter, factory_work_item_project):
    """Delete all takes a running agent's turn start while the turn goes on.
    The turn's next question still opens its Inbox ask, and its end withdraws it."""
    project = factory_work_item_project
    agent = launch_anton(store=store, project=project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = before(frames=await turn.frames(StreamAskUser(id=QUESTION, request=REQUEST)), event_type="response.completed")
    asked = at(frames=frames, event_type="response.ask_user")
    turn.feed(frames=frames[:asked])
    delete_all_records(db_uri=store.db_uri, user_id=USER)
    assert "turn.started" not in kinds(store=store, session_id=agent)
    turn.feed(frames=frames[asked:])
    assert [(ask.session_id, ask.question_id) for ask in read_factory_state(db_uri=store.db_uri).open_asks] == [
        (agent, QUESTION),
    ]
    assert agent_row(store=store, project=project, session_id=agent).state == "needs_you"
    turn.end(reason="cancelled", cancel_requested=True)
    assert read_factory_state(db_uri=store.db_uri).open_asks == []
    assert withdrawals(store=store, session_id=agent) == ["Agent interrupted"]


async def test_the_turn_after_a_delete_all_mid_turn_counts_on_from_the_row(store, adapter, factory_work_item_project):
    """Delete all during the agent's second turn removes every turn start,
    and that turn's end puts its index back on the row. The third turn
    counts on from the row, so the row shows it Working, Needs you on its
    question and Idle at its end."""
    project = factory_work_item_project
    agent = launch_anton(store=store, project=project)
    first_turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    first_turn.feed(frames=await first_turn.frames())
    first_turn.end()
    second = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await second.frames(
        StreamAskUser(id=QUESTION, request=REQUEST),
        StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="answered", values=("pg",))),
    )
    asked = at(frames=frames, event_type="response.ask_user")
    second.feed(frames=frames[:asked])
    delete_all_records(db_uri=store.db_uri, user_id=USER)
    second.feed(frames=frames[asked:])
    second.end()

    later = "ask:11111111-2222-4333-8444-555555555555"
    third = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await third.frames(
        StreamAskUser(id=later, request=REQUEST),
        StreamAskUserAnswered(id=later, answer=AskAnswer(status="answered", values=("pg",))),
    )
    asked = at(frames=frames, event_type="response.ask_user")
    answered = at(frames=frames, event_type="response.ask_user_answered")
    third.feed(frames=frames[:asked])
    assert agent_row(store=store, project=project, session_id=agent).state == "working"
    third.feed(frames=frames[asked:answered])
    assert agent_row(store=store, project=project, session_id=agent).state == "needs_you"
    third.feed(frames=frames[answered:])
    third.end()
    assert agent_row(store=store, project=project, session_id=agent).state == "idle"
    opened = [row.data for row in after_launch(store=store, session_id=agent) if row.kind == "turn.started"]
    assert [(data["turn_index"], data["opened_by"]) for data in opened] == [(3, "user")]
    with read_transaction(db_uri=store.db_uri) as reader:
        assert SessionProjection.model_validate(reader.get(FactorySessionRow, agent).projection).turn_index == 3


def store_rows(*, store) -> dict[str, list[tuple]]:
    """Every row of every table of the store, to show that a step wrote nothing to it."""
    return all_rows(store=store)


async def registry_turn(*, adapter, tmp_path, conversation_id, frames, picked="anton", interactive=True,
                        reason="completed", picks=None) -> None:
    """One turn that writes ``frames`` and ends with ``reason``, started through
    the turn registry as ResponsesHandler starts one, with the request's pick
    and the chat's model and effort."""
    async def produce(buffer):
        for frame in frames:
            await buffer.append("sse", {"sse": frame})
        await buffer.close(reason)

    handle = await RunRegistry().start(
        conversation_id=conversation_id, turn_id=1, produce=produce,
        open_buffer=opens(FileStreamBuffer(tmp_path / f"{uuid4()}.jsonl")),
        lifecycle=TurnLifecycle(interactive=interactive, harness=picked, picks=picks),
    )
    await asyncio.wait_for(asyncio.gather(handle.task, return_exceptions=True), timeout=5)
    # The observation's end runs in the task's done callback.
    await asyncio.sleep(0)
    assert adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)


async def built_frames(*, adapter, conversation_id, harness="anton", stream_events=()) -> list[str]:
    """The frames of a turn in ``conversation_id``, built with no observer of the adapter's."""
    return await AntonTurnDriver(adapter=adapter, conversation_id=conversation_id, interactive=False).frames(
        *stream_events, harness=harness,
    )


#: A question, then an approval card for a cell, each answered.
ASKS_AND_CARD = (
    StreamAskUser(id=QUESTION, request=REQUEST),
    StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="answered", values=("pg",))),
    *tool_call(call_id="cell", name="scratchpad", tool_input=EXEC),
    StreamAskUser(id="write:card", request=CARD),
    StreamAskUserAnswered(id="write:card", answer=AskAnswer(status="answered", values=("approve",))),
    cell_result(call_id="cell"),
)


@pytest.mark.parametrize("case", [
    "composer-chat-question-and-card", "direct-reply-in-composer-chat", "scheduled-run-in-agents-chat",
    "scheduled-run-in-plain-chat", "other-harness-in-agents-chat", "other-harness-fails-before-created",
    "other-harness-direct-reply-in-agents-chat", "other-harness-turn-on-new-picks", "send-after-end-agent",
    "composer-chat-deleted", "composer-chat-turn-on-new-picks",
])
async def test_nothing_outside_an_anton_agents_own_turns_writes_a_record_while_another_agent_waits(
    store, adapter, factory_work_item_project, tmp_path, case,
):
    """Another Anton agent of the same person and project waits on a question
    in its own chat. A turn or hook that is no turn of an agent's writes no
    Factory record, and the waiting agent's turn goes on as before. The
    server registers only Anton's responses harness today, so "claude" names
    a second one, as the request's pick would."""
    project = factory_work_item_project
    decoy = launch_anton(store=store, project=project)
    decoy_turn = AntonTurnDriver(adapter=adapter, conversation_id=decoy)
    decoy_frames = before(frames=await decoy_turn.frames(
        StreamAskUser(id=QUESTION, request=REQUEST),
        StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="answered", values=("pg",))),
    ), event_type="response.completed")
    answered = at(frames=decoy_frames, event_type="response.ask_user_answered")
    decoy_turn.feed(frames=decoy_frames[:answered])
    assert agent_row(store=store, project=project, session_id=decoy).state == "needs_you"
    agent = launch_anton(store=store, project=project)
    composer, plain = str(uuid4()), str(uuid4())
    if case == "send-after-end-agent":
        end_session(db_uri=store.db_uri, session_id=agent)
    kept = store_rows(store=store)

    with isolated_hooks():
        adapter.register()
        if case == "composer-chat-question-and-card":
            # The Inbox's note for the composer chat's question, which has the waiting agent's question id.
            turn_observers.note_answer(note=AnswerNote(conversation_id=composer, question_id=QUESTION,
                                                       answered_in="inbox", answer_chars=None, values=["pg"]))
            await registry_turn(adapter=adapter, tmp_path=tmp_path, conversation_id=composer, frames=await built_frames(
                adapter=adapter, conversation_id=composer, stream_events=ASKS_AND_CARD))
        elif case == "direct-reply-in-composer-chat":
            await registry_turn(adapter=adapter, tmp_path=tmp_path, conversation_id=composer, frames=await built_frames(
                adapter=adapter, conversation_id=composer, harness=DIRECT_HARNESS))
        elif case in {"scheduled-run-in-agents-chat", "scheduled-run-in-plain-chat"}:
            chat = agent if case == "scheduled-run-in-agents-chat" else plain
            await registry_turn(adapter=adapter, tmp_path=tmp_path, conversation_id=chat, interactive=False,
                                frames=await built_frames(adapter=adapter, conversation_id=chat,
                                                          stream_events=ASKS_AND_CARD))
        elif case == "other-harness-in-agents-chat":
            await registry_turn(adapter=adapter, tmp_path=tmp_path, conversation_id=agent, picked="claude",
                                frames=await built_frames(adapter=adapter, conversation_id=agent, harness="claude",
                                                          stream_events=ASKS_AND_CARD))
        elif case == "other-harness-fails-before-created":
            await registry_turn(adapter=adapter, tmp_path=tmp_path, conversation_id=agent, picked="claude",
                                frames=[response_failed_sse("The turn could not go on.", "provider_auth")],
                                reason="error")
        elif case == "other-harness-direct-reply-in-agents-chat":
            await registry_turn(adapter=adapter, tmp_path=tmp_path, conversation_id=agent, picked="claude",
                                frames=await built_frames(adapter=adapter, conversation_id=agent,
                                                          harness=DIRECT_HARNESS))
        elif case == "send-after-end-agent":
            await registry_turn(adapter=adapter, tmp_path=tmp_path, conversation_id=agent, frames=await built_frames(
                adapter=adapter, conversation_id=agent, stream_events=ASKS_AND_CARD))
        elif case == "composer-chat-deleted":
            turn_observers.note_conversation_deleted(conversation_id=composer)
        else:
            # A turn on picks the agent never ran on: another harness's in the agent's chat, or a composer chat's.
            chat, picked = (agent, "claude") if case == "other-harness-turn-on-new-picks" else (composer, "anton")
            await registry_turn(adapter=adapter, tmp_path=tmp_path, conversation_id=chat, picked=picked,
                                picks=TurnPicks(model=None, effort="high"),
                                frames=await built_frames(adapter=adapter, conversation_id=chat, harness=picked))
        assert adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)
    assert store_rows(store=store) == kept

    decoy_turn.feed(frames=decoy_frames[answered:])
    decoy_turn.end()
    # The composer chat's Inbox note never reached the waiting agent's question.
    assert first(store=store, session_id=decoy, kind="ask.answered").data["answered_in"] == "tab"
    assert agent_row(store=store, project=project, session_id=decoy).state == "idle"


def provider_call(request_id, *, model=MODEL, **changes):
    """The paired Anton's content-free observation, also usable with the older release in the server lock."""
    fields = dict(provider="anthropic", role="planning", served_model=None, status="ok", latency_ms=40,
                  timestamp=datetime.now(UTC), input_tokens=1000, output_tokens=10, cache_read_tokens=0,
                  cache_creation_tokens=0, reasoning_tokens=0, image_input_tokens=0, image_output_tokens=0,
                  web_search_requests=0, gateway_session_id=None, attempt_id=f"fixture-{request_id}", agent_id=None)
    return SimpleNamespace(request_id=request_id, model=model, **(fields | changes))


async def test_workflow_approvals_do_not_charge_an_unrelated_anton_turn_with_waiting(
    store, adapter, factory_work_item_project, monkeypatch,
):
    agent = launch_anton(store=store, project=factory_work_item_project)
    clock = datetime.now(UTC)
    monkeypatch.setattr(anton_events, "datetime", SimpleNamespace(now=lambda tz: clock))

    def open_workflow_ask(kind):
        append_event(db_uri=store.db_uri, event=events.AskOpened(
            user_id=USER, project_id=factory_work_item_project, session_id=agent, harness="anton",
            source="sidecar", at=clock,
            data=ask_records.AskOpenedData(ask_id=kind, kind=kind, summary=kind, answerable_in=["inbox"]),
        ))

    open_workflow_ask("sign_off")
    asking = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await asking.frames(*ask_user_call(call_id="ask"), StreamAskUser(id=QUESTION, request=REQUEST),
                                StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="answered", values=("pg",))))
    opened = at(frames=frames, event_type="response.ask_user")
    answered = at(frames=frames, event_type="response.ask_user_answered")
    asking.feed(frames=frames[:opened])
    clock += timedelta(seconds=10)
    asking.feed(frames=frames[opened:answered])
    clock += timedelta(seconds=120)
    asking.feed(frames=frames[answered:answered + 1])
    clock += timedelta(seconds=5)
    asking.feed(frames=frames[answered + 1:])
    asking.end()

    open_workflow_ask("next_agent")
    scratchpad = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    frames = await scratchpad.frames(*tool_call(call_id="cell", name="scratchpad", tool_input=EXEC),
                                     cell_result(call_id="cell"))
    scratchpad.feed(frames=frames[:1])
    scratchpad.observer.record_usage(provider_call("scratchpad-call", timestamp=clock))
    clock += timedelta(seconds=20)
    scratchpad.feed(frames=frames[1:])
    scratchpad.end()
    flush_due_requests(db_uri=store.db_uri, now=clock + timedelta(minutes=1))
    with read_transaction(db_uri=store.db_uri) as reader:
        turns = reader.exec(select(FactoryTurnRecordRow).where(
            FactoryTurnRecordRow.session_id == agent,
        ).order_by(FactoryTurnRecordRow.turn_index)).all()
        assert [(turn.working_seconds, turn.waiting_on_person_seconds) for turn in turns] == [(15, 120), (20, 0)]
        request = reader.exec(select(FactoryRequestRecordRow).where(
            FactoryRequestRecordRow.session_id == agent, FactoryRequestRecordRow.request_id == "scratchpad-call",
        )).one()
        assert (request.turn_index, request.working_seconds) == (2, 20)


async def test_twenty_paid_calls_keep_one_turns_tools_compaction_and_two_minute_wait(
    store, adapter, factory_work_item_project, monkeypatch,
):
    agent = launch_anton(store=store, project=factory_work_item_project, effort="medium")
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent, picks=TurnPicks(model=MODEL, effort="high"))
    clock = datetime.now(UTC)
    monkeypatch.setattr(anton_events, "datetime", SimpleNamespace(now=lambda tz: clock))
    frames = await turn.frames(
        *tool_call(call_id="cell", name="scratchpad", tool_input=EXEC), cell_result(call_id="cell"),
        StreamContextCompacted(message="Context compacted"), *ask_user_call(call_id="ask"),
        StreamAskUser(id=QUESTION, request=REQUEST),
        StreamAskUserAnswered(id=QUESTION, answer=AskAnswer(status="answered", values=("pg",))),
    )
    answer = at(frames=frames, event_type="response.ask_user_answered")
    turn.feed(frames=frames[:answer])
    for i in range(16):
        turn.observer.record_usage(provider_call(f"plan-{i}"))
    # Retransmission of a buffered reply uses the provider's original request id.
    turn.observer.record_usage(provider_call("plan-0"))
    turn.observer.record_usage(provider_call(
        "artifact", role="artifact_coding", cache_read_tokens=50, cache_creation_tokens=40, reasoning_tokens=3,
    ))
    turn.observer.record_usage(provider_call(
        "image", role="scratchpad_image", provider="mindshub", image_input_tokens=25, image_output_tokens=120,
        gateway_session_id=agent, web_search_requests=2,
    ))
    turn.observer.record_usage(provider_call("dropped", status="error", input_tokens=0, output_tokens=0))
    clock += timedelta(minutes=2)
    turn.feed(frames=frames[answer:])
    turn.end()
    # A memory task may finish after the stream and after a new foreground turn has started.
    next_turn = AntonTurnDriver(adapter=adapter, conversation_id=agent, picks=TurnPicks(model=MODEL, effort="low"))
    next_turn.feed(frames=await next_turn.frames())
    turn.observer.record_usage(provider_call("memory", role="memory"))
    next_turn.end()
    flush_due_requests(db_uri=store.db_uri, now=clock + timedelta(minutes=5))
    with read_transaction(db_uri=store.db_uri) as reader:
        records = {row.request_id: row for row in reader.exec(
            select(FactoryRequestRecordRow).where(FactoryRequestRecordRow.session_id == agent)
        )}
        assert len(records) == 20
        assert {(r.turn_index, r.source, r.effort) for r in records.values()} == {(1, "anton", "high")}
        assert (records["plan-0"].payer, records["plan-0"].provider) == ("provider_key", "anthropic")
        artifact = records["artifact"]
        assert (artifact.anton_role, artifact.maker, artifact.agent_type) == (
            "artifact_coding", "subagent", "generate_artifact",
        )
        assert (artifact.tokens["cache_read"], artifact.tokens["cache_write_unsplit"],
                artifact.tokens["reasoning_output"]) == (50, 40, 3)
        image = records["image"]
        assert (image.payer, image.gateway_session_id, image.search_calls) == ("mindshub", agent, 2)
        assert (image.tokens["image_input"], image.tokens["image_output"]) == (25, 120)
        lost = records["dropped"]
        assert (lost.status, lost.usage_known, lost.usd_list, lost.unpriced_reason) == (
            "error", False, None, "usage_unknown",
        )
        assert records["memory"].anton_role == "memory"
        closed = reader.get(FactoryTurnRecordRow, (agent, 1))
        assert closed.waiting_on_person_seconds == 120
        assert sum(closed.compactions.values()) == 1
        rollup = get_turn_rollup(session=reader, session_id=agent, turn_index=1)
        assert rollup.tool_calls == {"scratchpad": 1, "ask_user": 1}


async def test_opener_and_receipt_survive_a_busy_sqlite_commit_once(store, adapter, factory_work_item_project, monkeypatch):
    agent = launch_anton(store=store, project=factory_work_item_project)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    failures = []

    @contextmanager
    def busy_once(*, db_uri):
        with write_transaction(db_uri=db_uri) as session:
            yield session
            if failures:
                failures.pop()
                error = sqlite3.OperationalError("database is locked")
                error.sqlite_errorcode = sqlite3.SQLITE_BUSY
                raise OperationalError(None, None, error)

    monkeypatch.setattr(anton_events, "write_transaction", busy_once)
    failures.append("opener")
    turn.feed(frames=await turn.frames())
    assert await asyncio.to_thread(turn.observer.wait_for_opener)
    failures.append("receipt")
    receipt = provider_call("one-paid-call")
    turn.observer.record_usage(receipt)
    turn.observer.record_usage(receipt)
    turn.end()
    assert not failures
    flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(minutes=5))
    with read_transaction(db_uri=store.db_uri) as reader:
        assert reader.exec(select(FactoryRequestRecordRow.request_id, FactoryRequestRecordRow.turn_index)).all() == [
            ("one-paid-call", 1),
        ]
        assert len(reader.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "turn.started")).all()) == 1


async def test_gateway_dispatch_marks_the_agent_even_if_all_usage_is_lost(store, adapter, factory_work_item_project):
    agent = launch_anton(store=store, project=factory_work_item_project, coordinator=True)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames())
    turn.observer.gateway_request("another-conversation")
    assert adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)
    with read_transaction(db_uri=store.db_uri) as reader:
        assert not reader.get(FactorySessionRecordRow, agent).anton_mindshub_used
    turn.observer.gateway_request(agent)
    turn.end()
    with read_transaction(db_uri=store.db_uri) as reader:
        assert reader.get(FactorySessionRecordRow, agent).anton_mindshub_used
        assert reader.exec(select(FactoryRequestRecordRow)).all() == []
        assert reader.get(FactoryTurnRecordRow, (agent, 1)).source == "anton"


async def test_paired_observer_stays_with_the_producing_task_after_a_coordinator_turn(
    store, adapter, factory_work_item_project,
):
    usage = pytest.importorskip("anton.core.llm.call_usage")
    from cowork.factory.anton_usage import observed_events
    from cowork.factory.engine_inference import NO_FAILOVER_MODELS

    assert NO_FAILOVER_MODELS == usage.NO_FAILOVER_MODELS
    agent = launch_anton(store=store, project=factory_work_item_project, coordinator=True)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames())
    gate = asyncio.Event()

    async def memory():
        await gate.wait()
        usage.emit_usage(usage.ProviderUsageRecord(model=MODEL, provider="anthropic", role="memory", request_id="late"))

    async def session_events():
        assert usage.current_usage_observer().disable_model_failover
        yield asyncio.create_task(memory())

    tasks = [task async for task in observed_events(events=session_events(), observer=turn.observer)]
    assert usage.current_usage_observer() is None
    turn.end()
    other = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    other.feed(frames=await other.frames())
    usage.emit_usage(usage.ProviderUsageRecord(model=MODEL, provider="anthropic", request_id="outside"))
    gate.set()
    await asyncio.gather(*tasks)
    other.end()
    flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(minutes=5))
    with read_transaction(db_uri=store.db_uri) as reader:
        assert reader.exec(select(FactoryRequestRecordRow.request_id, FactoryRequestRecordRow.turn_index)).all() == [
            ("late", 1),
        ]


async def test_late_memory_keeps_its_launch_until_the_person_deletes_its_records(
    store, adapter, factory_work_item_project,
):
    agent = launch_anton(store=store, project=factory_work_item_project, coordinator=True)
    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    turn.feed(frames=await turn.frames())
    turn.end()
    end_session(db_uri=store.db_uri, session_id=agent)
    pick = events.HarnessPick(harness="anton", model=MODEL, mode="manual")
    append_event(db_uri=store.db_uri, event=events.SessionLaunching(
        user_id=USER, project_id=factory_work_item_project, session_id=agent, harness_session_id=agent,
        harness="anton", source="launcher", data=events.SessionLaunchingData(
            name="Relaunched", flow_agent="coordinator", model=MODEL, mode="manual",
            launch=launch_pick(launched=pick), started_by="user",
        ),
    ))
    newer = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    newer.feed(frames=await newer.frames())
    newer.end()
    turn.observer.record_usage(provider_call("prior-memory", role="memory"))
    assert adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)
    flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(minutes=5))
    with read_transaction(db_uri=store.db_uri) as reader:
        assert reader.exec(select(FactoryRequestRecordRow.request_id, FactoryRequestRecordRow.turn_index)).all() == [
            ("prior-memory", 1),
        ]
    delete_all_records(db_uri=store.db_uri, user_id=USER)
    turn.observer.record_usage(provider_call("deleted-memory", role="memory"))
    turn.observer.gateway_request(agent)
    assert adapter.writer.flush(timeout=WRITE_WAIT_SECONDS)
    flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(minutes=5))
    with read_transaction(db_uri=store.db_uri) as reader:
        assert reader.exec(select(FactoryRequestRecordRow)).all() == []
        assert not reader.get(FactorySessionRecordRow, agent).anton_mindshub_used
