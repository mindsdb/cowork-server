"""Claude Code's agent list, as desktop main posts it, against a test-owned store and clock."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, NamedTuple
from uuid import uuid4

import httpx
import pytest
from sqlmodel import select

from cowork import app_secret, capability_tokens
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import claude_agent_view, events, linear_permission_hooks
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Grant, HookMatch, ask_from_row
from cowork.factory.claude_agent_view import SEEN_TTL, observe_agent_view, record_sidecar_restart
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_hook_decisions import SetMode
from cowork.factory.claude_permission_asks import ClaudePermissions, HookWait, inbox_answers
from cowork.factory.contract import (
    AGENT_VIEW_PATH, AGENT_VIEW_SCREEN_TOOL_MAX_CHARS, AGENT_VIEW_SESSIONS_MAX, AGENT_VIEW_WAITING_FOR_MAX_CHARS,
    AgentViewAnswer, AgentViewPoll, AgentViewRow, AgentViewScreen, AgentViewSession, HostedTabExit, HostedTabSpawned,
    PermissionModeFlag,
)
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.hosted_tabs import record_exit, record_spawned
from cowork.factory.linear_contracts import (
    LinearBinding, LinearPart, LinearPartsCard, LinearTextChange, LinearUpdateCard,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import (
    AskRow, FactoryClaudeHookState, FactoryEventRow, FactorySessionRow, FactoryTurnRecordRow, MeasurementGap,
)
from cowork.factory.notifier import StreamNotifier
from cowork.factory.records import launch_pick
from cowork.factory.session_state import SessionProjection
from cowork.factory.snapshot import read_factory_state
from cowork.factory.tray_turns import LaunchTurns, Place, typing_reads
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app

from tests import test_router_probe_lifespan

HANDOFF = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
BEARER = {"Authorization": "Bearer " + HANDOFF.auth_token}
#: A day back, so no poll's time runs ahead of the sidecar's clock.
START = datetime.now(UTC).replace(microsecond=0) - timedelta(days=1)
SESSION = "agent-list-session"
CONVERSATION = "88db0200-6383-4954-a8d2-23dd4d6b2bf4"
PID = 4242
VERSION = "2.1.337"
#: The server's real lifespan, with the start work this file doesn't test stubbed.
boot = test_router_probe_lifespan.boot


def at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


@pytest.fixture
def home(factory_home, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    monkeypatch.setattr(capability_tokens, "_records", {})
    monkeypatch.setattr(claude_agent_view, "_trackers", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    # This sidecar process started well before the agents launched.
    record_sidecar_restart(db_uri=factory_home.db_uri, now=at(-3600))
    return factory_home


def _work_item(flow_agent: FlowAgent) -> str | None:
    """The coordinator joins no work item."""
    return None if flow_agent == "coordinator" else "item"


def launch(home, *, session_id: str = SESSION, launched_at: datetime = START, harness_version: str | None = VERSION,
           flow_agent: FlowAgent = "build", permission_pick: PermissionModeFlag | None = None,
           first_run_setup: bool = False) -> int:
    """Launch and spawn the agent, with the ``--permission-mode`` its go passed, as desktop main registers it."""
    pick = events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
    seq = append_event(db_uri=home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", session_id=session_id, work_item_id=_work_item(flow_agent),
        harness="claude_code", source="launcher", at=launched_at, data=events.SessionLaunchingData(
            name="Agent list", mode="manual", flow_agent=flow_agent, launch_mode="own_login", harness_version=harness_version,
            launch=launch_pick(launched=pick), started_by="user", first_run_setup=first_run_setup,
        ),
    )).row.seq
    record_spawned(db_uri=home.db_uri, session_id=session_id, expected_seq=seq, spawned=HostedTabSpawned(
        harness_session_id=CONVERSATION, pid=PID, cwd="/test/project", worktree=None, extra_dirs=[],
        resume_effort=None, permission_pick=permission_pick, cowork_tools="flags",
    ))
    return seq


def poll(home, seq: int, seconds: float, status=None, waiting_for=None, *, session_id: str = SESSION,
         pid: int = PID, polled_at: datetime | None = None, spawned_at: datetime = START,
         now: datetime | None = None, screen: AgentViewScreen | None = None, unread: bool = False,
         lost: bool = False) -> AgentViewAnswer:
    """Post one poll. The spawn defaults to ``START``, so the launch's own time decides when its hooks are late. With
    ``unread``, the poll leaves ``screen`` out, as desktop main does when its read of the screen failed; with ``lost``,
    it posts a null screen with ``screen_lost``, as desktop main does once the tab has no screen to read."""
    when = polled_at or at(seconds)
    row = AgentViewRow(status=status, waiting_for=waiting_for) if status else None
    read = {} if unread else {"screen": None, "screen_lost": True} if lost else {"screen": screen}
    return observe_agent_view(db_uri=home.db_uri, now=now or when, poll=AgentViewPoll(polled_at=when, sessions=[
        AgentViewSession(session_id=session_id, launch_seq=seq, pid=pid, spawned_at=spawned_at, row=row, **read),
    ]))


def hook(home, seq: int, seconds: float, kind: str, *, permissions: ClaudePermissions | None = None,
         session_id: str = SESSION, flow_agent: FlowAgent = "build", **fields) -> HookWait | None:
    """Store one hook. Returns the hold of a PermissionRequest the Inbox can answer."""
    capability = CapabilityRecord(purpose="hooks", session_id=session_id, scope=SessionScope(
        db_uri=home.db_uri, user_id="owner", project_id="project", work_item_id=_work_item(flow_agent),
        harness="claude_code", flow_agent=flow_agent, launch_mode="own_login", launch_seq=seq,
    ))
    _, wait = store_hook_with_permissions(ReceivedHook(
        capability=capability, received_at=at(seconds), payload=HOOK_INPUT.validate_python(
            {"session_id": CONVERSATION, "hook_event_name": kind, "cwd": "/test/project", **fields},
        ),
    ), permissions=permissions)
    return wait


def bash(seconds: float, home, seq: int, permissions: ClaudePermissions, *, prompt: str = "p1",
         command: str = "make test", tool: str = "Bash", **fields) -> None:
    hook(home, seq, seconds, "PermissionRequest", permissions=permissions, prompt_id=prompt, tool_name=tool,
         tool_input={"command": command} if tool == "Bash" else {"plan": "Ship it"}, **fields)


def stored(home, *, session_id: str = SESSION, after: int = 0) -> list[tuple[str, str, dict]]:
    return [(row.kind, row.source, row.data) for row in events_after(db_uri=home.db_uri, after=after)
            if row.session_id == session_id and row.kind != "session.launching"]


def kinds(home, **kwargs) -> list[tuple[str, str]]:
    return [(kind, source) for kind, source, _ in stored(home, **kwargs)]


def projection(home, *, session_id: str = SESSION) -> SessionProjection:
    with read_transaction(db_uri=home.db_uri) as db:
        return SessionProjection.model_validate(db.get(FactorySessionRow, session_id).projection)


def asks(home) -> list[AskRow]:
    with read_transaction(db_uri=home.db_uri) as db:
        return list(db.exec(select(AskRow).order_by(AskRow.opened_seq)).all())


def body(seq: int, *, row: dict | None = None, seconds: float = 12, **changes) -> dict:
    session = {"session_id": SESSION, "launch_seq": seq, "pid": PID, "spawned_at": START.isoformat(), "row": row}
    return {"polled_at": at(seconds).isoformat(), "sessions": [{**session, **changes}]}


async def test_the_route_takes_the_bearer_and_refuses_a_malformed_body(home):
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Run it", prompt_id="p1")
    idle = {"status": "idle", "waiting_for": None}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as client:
        assert (await client.post(AGENT_VIEW_PATH, json=body(seq, row=idle))).status_code == 401
        malformed = [
            {"sessions": []},
            {**body(seq), "polled_at": "2026-12-01T09:00:00"},
            {**body(seq), "extra": True},
            body(seq, row={"status": "asleep"}),
            body(seq, row={"status": "waiting", "waiting_for": "x" * (AGENT_VIEW_WAITING_FOR_MAX_CHARS + 1)}),
            body(seq, row={**idle, "name": "agent"}),
            body(seq, pid=0),
            body(seq, launch_seq=-1),
            body(seq, session_id="x" * 256),
            body(seq, spawned_at="2026-12-01T09:00:00"),
            body(seq, screen={"dialog": "trust"}),
            body(seq, screen={"dialog": "permission", "tool": "x" * (AGENT_VIEW_SCREEN_TOOL_MAX_CHARS + 1)}),
            body(seq, screen={"dialog": "permission", "tool": None, "label": "Bash"}),
            {**body(seq), "sessions": [{key: value for key, value in body(seq)["sessions"][0].items() if key != "spawned_at"}]},
            {**body(seq), "sessions": body(seq)["sessions"] * 2},
            {**body(seq), "sessions": [
                {**body(seq)["sessions"][0], "session_id": str(index)} for index in range(AGENT_VIEW_SESSIONS_MAX + 1)
            ]},
        ]
        for refused in malformed:
            assert (await client.post(AGENT_VIEW_PATH, headers=BEARER, json=refused)).status_code == 422, refused
        before = stored(home)
        first = await client.post(AGENT_VIEW_PATH, headers=BEARER, json=body(seq, row=idle, screen=None))
        assert stored(home) == before
        answer = await client.post(AGENT_VIEW_PATH, headers=BEARER, json=body(
            seq, row=idle, seconds=17, screen={"dialog": "permission", "tool": "x" * AGENT_VIEW_SCREEN_TOOL_MAX_CHARS},
        ))
    assert first.status_code == answer.status_code == 200
    assert answer.json() == {"sessions": [{"session_id": SESSION, "turn_index": 1, "harness_session_id": CONVERSATION}]}
    # A second idle row with no hook since the first: the idle rows ended the turn the Stop never reported.
    assert stored(home)[len(before):] == [
        ("turn.ended", "agent_view", {"turn_index": 1, "reason": "unknown", "reply": None, "background_tasks": None,
                                      "session_crons": None, "session_state_transition": None}),
    ]


def test_a_session_that_names_no_live_tab_of_its_launch_changes_nothing(home):
    seq = launch(home)
    ended = str(uuid4())
    ended_seq = launch(home, session_id=ended)
    record_exit(db_uri=home.db_uri, session_id=ended, expected_seq=ended_seq, exited=HostedTabExit(quitting=False, pid=PID))
    before = events_after(db_uri=home.db_uri, after=0)[-1].seq
    for session_id, launch_seq, pid in (
        (SESSION, seq, PID + 1), (SESSION, seq - 1, PID), (SESSION, seq + 1, PID), ("unknown", seq, PID), (ended, ended_seq, PID),
    ):
        for status in (None, "busy", "waiting"):
            answer = poll(home, launch_seq, 30, status, "permission prompt", session_id=session_id, pid=pid)
            assert answer.sessions == []
    assert events_after(db_uri=home.db_uri, after=before) == []
    assert asks(home) == []
    assert projection(home).state == "starting"


def test_an_unlisted_session_with_no_hook_shows_its_trust_prompt_once(home):
    seq = launch(home)
    for seconds in (0, 5, 9.9):
        assert poll(home, seq, seconds).sessions == []
    assert kinds(home) == []
    assert projection(home).state == "starting"
    poll(home, seq, 12)
    poll(home, seq, 17)
    assert stored(home) == [("session.trust_pending", "agent_view", {"prompt": "workspace_trust"})]
    with read_transaction(db_uri=home.db_uri) as db:
        trust = db.exec(select(claude_agent_view.FactoryEventRow).where(
            claude_agent_view.FactoryEventRow.kind == "session.trust_pending",
        )).one()
    assert trust.at == at(12)
    row = projection(home)
    assert (row.state, row.watch_level, row.action_code) == ("waiting_on_trust", "agent_list", "open_terminal")

    # Accepting trust starts the hooks, and the first one moves the row on.
    hook(home, seq, 20, "SessionStart", source="startup")
    row = projection(home)
    assert (row.state, row.watch_level) == ("working", "full")
    poll(home, seq, 22, "idle")
    assert kinds(home) == [("session.trust_pending", "agent_view"), ("session.started", "hook")]


@pytest.mark.parametrize(("first_run_setup", "prompt", "state"), [
    (False, "workspace_trust", "waiting_on_trust"), (True, "first_run_setup", "waiting_on_setup"),
])
def test_an_unlisted_session_shows_claude_codes_first_run_setup_when_its_launch_said_so(
    home, first_run_setup, prompt, state,
):
    seq = launch(home, first_run_setup=first_run_setup)
    poll(home, seq, 12)
    poll(home, seq, 17)
    assert stored(home) == [("session.trust_pending", "agent_view", {"prompt": prompt})]
    row = projection(home)
    assert (row.state, row.line_code, row.watch_level, row.action_code) == (state, state, "agent_list", "open_terminal")
    # Past the setup and its trust prompt, the first hook moves the row on.
    hook(home, seq, 20, "SessionStart", source="startup")
    assert (projection(home).state, projection(home).watch_level) == ("working", "full")


@pytest.mark.parametrize("trust_prompt", [False, True])
def test_a_listed_session_with_no_hook_follows_its_turns_from_the_list(home, trust_prompt):
    seq = launch(home)
    if trust_prompt:
        poll(home, seq, 10)
        # Right after the trust prompt, the first hook can trail the first listing.
        poll(home, seq, 12, "idle")
        assert [kind for kind, _ in kinds(home)] == ["session.trust_pending"]
        assert projection(home).state == "waiting_on_trust"
    else:
        # Hooks may still be on their way before the timeout.
        poll(home, seq, 5, "idle")
        assert kinds(home) == []
    poll(home, seq, 15, "idle")
    row = projection(home)
    # A tab past its trust prompt accepted trust, since declining ends Claude Code.
    assert (row.state, row.watch_level, row.watch_cause) == ("idle", "agent_list", "no_hooks")
    poll(home, seq, 20, "busy")
    assert projection(home).state == "working"
    poll(home, seq, 25, "waiting", "permission prompt")
    poll(home, seq, 30, "busy")
    poll(home, seq, 35, "idle")
    poll(home, seq, 40, "idle")
    observed = [(kind, data) for kind, source, data in stored(home) if source == "agent_view" and not kind.startswith("ask.")]
    assert observed == [
        *([("session.trust_pending", {"prompt": "workspace_trust"})] if trust_prompt else []),
        ("adapter.degraded", {"reason": "no_hooks", "watch_level": "agent_list", "gap": None}),
        ("turn.started", {"turn_index": 1, "opened_by": "user", "engine_turn_id": None, "prompt": None, "spans": []}),
        ("turn.ended", {"turn_index": 1, "reason": "unknown", "reply": None, "background_tasks": None,
                        "session_crons": None, "session_state_transition": None}),
    ]
    row = projection(home)
    assert (row.state, row.watch_level, row.turn_index) == ("idle", "agent_list", 1)
    # The next busy opens the next turn.
    poll(home, seq, 45, "busy")
    assert [data["turn_index"] for kind, _, data in stored(home) if kind == "turn.started"] == [1, 2]
    turns = home.rows(sql="SELECT turn_index, source, ended_at IS NOT NULL FROM factory_turn_records WHERE session_id=?",
                      parameters=(SESSION,))
    assert turns == [(1, "agent_view", 1)]


def test_a_hook_that_trails_the_first_listing_after_trust_leaves_the_session_fully_watched(home):
    seq = launch(home)
    poll(home, seq, 10)
    poll(home, seq, 14, "busy")
    hook(home, seq, 15, "SessionStart", source="startup")
    poll(home, seq, 19, "busy")
    assert [kind for kind, _ in kinds(home)] == ["session.trust_pending", "session.started"]
    assert not [kind for kind, source, _ in stored(home) if source == "agent_view" and kind != "session.trust_pending"]
    row = projection(home)
    assert (row.state, row.watch_level) == ("working", "full")


def test_esc_in_a_hooked_session_ends_its_turn_once_and_the_next_prompt_ends_normally(home):
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Refactor", prompt_id="p1")
    poll(home, seq, 3, "busy")
    answer = poll(home, seq, 3.5, "idle")
    assert answer.sessions[0].turn_index == 1 and answer.sessions[0].harness_session_id == CONVERSATION
    assert [kind for kind, _ in kinds(home)] == ["session.started", "turn.started"]
    assert projection(home).state == "working"

    poll(home, seq, 5, "idle")
    ended = [(source, data["turn_index"], data["reason"]) for kind, source, data in stored(home) if kind == "turn.ended"]
    assert ended == [("agent_view", 1, "unknown")]
    with read_transaction(db_uri=home.db_uri) as db:
        escape = db.exec(select(claude_agent_view.FactoryEventRow).where(
            claude_agent_view.FactoryEventRow.kind == "turn.ended",
        )).one()
    assert (escape.harness_session_id, escape.at) == (CONVERSATION, at(5))
    assert projection(home).state == "idle"
    with read_transaction(db_uri=home.db_uri) as db:
        record, = db.exec(select(FactoryTurnRecordRow).where(FactoryTurnRecordRow.session_id == SESSION)).all()
    assert (record.turn_index, record.source, record.ended_at) == (1, "agent_view", at(5))

    # The late Stop keeps its receipt and stores no second end.
    hook(home, seq, 6, "Stop", prompt_id="p1", last_assistant_message="late")
    with read_transaction(db_uri=home.db_uri) as db:
        assert db.get(FactoryClaudeHookState, SESSION).last_received_at == at(6)
    poll(home, seq, 10, "idle")
    hook(home, seq, 11, "UserPromptSubmit", prompt="Again", prompt_id="p2")
    hook(home, seq, 12, "Stop", prompt_id="p2", last_assistant_message="done")
    poll(home, seq, 20, "idle")
    ended = [(source, data["turn_index"], data["reason"]) for kind, source, data in stored(home) if kind == "turn.ended"]
    assert ended == [("agent_view", 1, "unknown"), ("hook", 2, "stop")]
    assert [data["turn_index"] for kind, _, data in stored(home) if kind == "turn.started"] == [1, 2]
    assert projection(home).state == "idle"
    records = home.rows(sql="SELECT turn_index, source FROM factory_turn_records WHERE session_id=? ORDER BY turn_index",
                        parameters=(SESSION,))
    assert records == [(1, "agent_view"), (2, "hook")]


def newest_received(home, *, session_id: str) -> datetime:
    """When the sidecar's own clock received the session's newest stored event."""
    return max(row.received_at for row in events_after(db_uri=home.db_uri, after=0)
               if row.session_id == session_id and row.kind != "session.launching")


def test_a_restart_marks_the_unwatched_gap_of_each_running_tab_once(home):
    hooked = launch(home)
    hook(home, hooked, 3, "SessionStart", source="startup")
    quiet = str(uuid4())
    launch(home, session_id=quiet, launched_at=at(1))
    # A tab only the list follows: the list's own events show when the sidecar last heard of it.
    listed = str(uuid4())
    listed_seq = launch(home, session_id=listed, launched_at=at(2))
    poll(home, listed_seq, 15, "idle", session_id=listed)
    poll(home, listed_seq, 20, "busy", session_id=listed)
    closed = str(uuid4())
    closed_seq = launch(home, session_id=closed)
    record_exit(db_uri=home.db_uri, session_id=closed, expected_seq=closed_seq, exited=HostedTabExit(quitting=False, pid=PID))
    quit_ = str(uuid4())
    quit_seq = launch(home, session_id=quit_)
    record_exit(db_uri=home.db_uri, session_id=quit_, expected_seq=quit_seq, exited=HostedTabExit(quitting=True, pid=PID))
    heard = {session_id: newest_received(home, session_id=session_id) for session_id in (SESSION, listed)}
    # The writer stamps received_at with the wall clock, past the test's day-old hook times.
    assert heard[SESSION] > at(3)

    restarted = datetime.now(UTC)
    record_sidecar_restart(db_uri=home.db_uri, now=restarted)
    gaps = {}
    for session_id in (SESSION, quiet, listed, closed, quit_):
        gaps[session_id] = [(source, events.AdapterDegradedData.model_validate(data))
                            for kind, source, data in stored(home, session_id=session_id)
                            if kind == "adapter.degraded" and source == "sidecar"]
    assert gaps == {
        SESSION: [("sidecar", events.AdapterDegradedData(
            reason="sidecar_restarted", watch_level="agent_list", gap=(heard[SESSION], restarted),
        ))],
        quiet: [("sidecar", events.AdapterDegradedData(
            reason="sidecar_restarted", watch_level="agent_list", gap=(at(1), restarted),
        ))],
        listed: [("sidecar", events.AdapterDegradedData(
            reason="sidecar_restarted", watch_level="agent_list", gap=(heard[listed], restarted),
        ))],
        closed: [], quit_: [],
    }
    row = projection(home)
    assert (row.watch_level, row.watch_cause) == ("agent_list", "sidecar_restarted")
    with read_transaction(db_uri=home.db_uri) as db:
        assert [(gap.began_at, gap.ended_at) for gap in db.exec(
            select(MeasurementGap).where(MeasurementGap.session_id == SESSION),
        )] == [(heard[SESSION], restarted)]
    # Each start writes its own gap once.
    record_sidecar_restart(db_uri=home.db_uri, now=datetime.now(UTC))
    assert [kind for kind, _ in kinds(home)].count("adapter.degraded") == 2
    assert [kind for kind, _ in kinds(home, session_id=closed)].count("adapter.degraded") == 0

    # The restart keeps the hookless tab's own cause, so its listed polls after the start need not name it again.
    assert projection(home, session_id=listed).watch_cause == "no_hooks"
    poll(home, listed_seq, 25, "busy", session_id=listed)
    poll(home, listed_seq, 30, "busy", session_id=listed)
    assert projection(home, session_id=listed).watch_cause == "no_hooks"
    assert [data["reason"] for kind, source, data in stored(home, session_id=listed)
            if kind == "adapter.degraded" and source == "agent_view"] == ["no_hooks"]


@pytest.mark.parametrize(("tool", "kind", "answerable_in"), [
    ("Bash", "permission", ["inbox", "tab"]), ("ExitPlanMode", "plan_review", ["inbox", "tab"]),
])
def test_a_row_that_moves_on_closes_the_ask_a_waiting_row_showed(home, tool, kind, answerable_in):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    bash(3, home, seq, permissions, tool=tool)
    ask, = asks(home)
    assert (ask.kind, ask.answerable_in, ask.state) == (kind, answerable_in, "open")
    # A busy row before any waiting one proves nothing about this ask.
    poll(home, seq, 4, "busy")
    assert asks(home)[0].state == "open"
    poll(home, seq, 5, "waiting", "permission prompt")
    poll(home, seq, 10, "busy")
    ask, = asks(home)
    assert (ask.state, ask.answered_in, ask.answered_at, ask.decision) == ("answered_in_tab", "tab", at(10), None)
    assert not get_ask_broker(db_uri=home.db_uri).holding(ask_id=ask.ask_id)
    assert ("ask.answered", "agent_view") in kinds(home)
    assert projection(home).state == "working"


def _held_message(home, *, seconds: float = 20) -> tuple[int, ClaudePermissions]:
    """An idle agent whose Terminal holds another session's message for the user's approval. Claude Code sends no
    PermissionRequest for that dialog, only the reminder of it, which opens a card for the Terminal."""
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", permissions=permissions, prompt="Ask the lead", prompt_id="p1")
    hook(home, seq, 4, "Stop", permissions=permissions, prompt_id="p1")
    poll(home, seq, 12, "idle")
    hook(home, seq, seconds, "Notification", permissions=permissions, notification_type="permission_prompt",
         message="A message from another session needs your approval", prompt_id="p1")
    card, = asks(home)
    assert (card.state, card.source, card.answerable_in) == ("open", "hook", ["tab"])
    assert projection(home).state == "needs_you"
    return seq, permissions


@pytest.mark.parametrize("polled", [False, True], ids=["no-poll-saw-it", "a-poll-saw-it"])
@pytest.mark.parametrize(("approved", "status", "state"), [(True, "busy", "working"), (False, "idle", "idle")])
def test_the_card_of_a_held_message_closes_once_the_list_shows_no_dialog(home, approved, status, state, polled):
    """An approved message comes as another session's prompt, which answers no card, and a denied one fires no hook."""
    seq, permissions = _held_message(home)
    if polled:
        poll(home, seq, 21, "waiting", "permission prompt")
        assert asks(home)[0].state == "open"
    if approved:
        hook(home, seq, 22, "UserPromptSubmit", permissions=permissions, prompt_id="p2",
             prompt='<cross-session-message from="uds:/tmp/cc-socks/1.sock">\nhi\n</cross-session-message>')
    assert asks(home)[0].state == "open"
    poll(home, seq, 24, status)
    card, = asks(home)
    assert (card.state, card.answered_in, card.answered_at) == ("answered_in_tab", "tab", at(24))
    assert projection(home).state == state


@pytest.mark.parametrize("polled_at", [19, 20])
@pytest.mark.parametrize("status", ["busy", "idle"])
def test_a_held_messages_card_that_opened_after_the_poll_started_stays_until_the_next_one(home, status, polled_at):
    seq, _ = _held_message(home, seconds=20)
    poll(home, seq, polled_at, status, now=at(21))
    assert asks(home)[0].state == "open"
    poll(home, seq, 25, status)
    assert asks(home)[0].state == "answered_in_tab"


def test_a_held_messages_card_stays_while_the_list_waits_for_something_else(home):
    """The row that changed what it waits for can show the held message's own dialog."""
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", permissions=permissions, prompt="Ship", prompt_id="p1")
    poll(home, seq, 5, "waiting", "input needed")
    hook(home, seq, 8, "Notification", permissions=permissions, notification_type="permission_prompt",
         message="A message from another session needs your approval", prompt_id="p1")
    for seconds in (10, 15):
        poll(home, seq, seconds, "waiting", "permission prompt")
        assert [ask.state for ask in asks(home)] == ["open"]
    poll(home, seq, 20, "busy")
    assert [ask.state for ask in asks(home)] == ["answered_in_tab"]


@pytest.mark.parametrize("status", ["busy", "idle"])
@pytest.mark.parametrize("reported", [
    [("PermissionRequest", {"tool_name": "Bash", "tool_input": {"command": "make deploy"}})],
    [("Elicitation", {"mcp_server_name": "tracker", "message": "Which team?", "mode": "form"})],
    [("Notification", {"notification_type": "elicitation_dialog", "message": "Which team?"})],
    [("Notification", {"notification_type": "worker_permission_prompt", "message": "Claude needs your permission"})],
    # A detailed report takes the reminder's card over, and the card is then that request's.
    [("Notification", {"notification_type": "permission_prompt", "message": "Claude needs your permission"}),
     ("PermissionRequest", {"tool_name": "Bash", "tool_input": {"command": "make deploy"}})],
], ids=["request", "elicitation", "elicitation-notice", "worker", "taken-over"])
def test_a_row_that_never_waited_closes_no_ask_that_a_dialogs_own_hook_reported(home, reported, status):
    """Such a hook fires as its dialog opens, so the list may not show the dialog yet."""
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", permissions=permissions, prompt="Ship", prompt_id="p1")
    for number, (kind, fields) in enumerate(reported):
        hook(home, seq, 20 + number / 10, kind, permissions=permissions, prompt_id="p1", **fields)
    for seconds in (21, 21.5):
        poll(home, seq, seconds, status)
        assert [ask.state for ask in asks(home)] == ["open"]


def _closed_dialog(home, seq: int, permissions: ClaudePermissions) -> None:
    """The writer's dialog that the list's waiting row showed, and its next row closed in the tab."""
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    bash(3, home, seq, permissions)
    poll(home, seq, 5, "waiting", "permission prompt")
    poll(home, seq, 10, "idle")
    ask, = asks(home)
    assert (ask.state, ask.hook_match.get("interrupted", False)) == ("answered_in_tab", False)


@pytest.mark.parametrize("reason", ["permission_denied", "stop"])
def test_a_late_interrupt_says_no_key_answered_the_dialog_the_list_closed(home, reason):
    """The list read the row that stopped waiting as an answer in the tab
    before the user's Esc reached the sidecar. The Esc rejected the dialog
    or stopped its turn, so the tray reads a lone digit typed next as a
    draft, not as the dialog's answer."""
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    _closed_dialog(home, seq, permissions)
    hook(home, seq, 10.5, "Interrupt", permissions=permissions, prompt_id="p1", reason=reason, source="user",
         via="terminal")
    ask, = asks(home)
    assert (ask.state, ask.hook_match["interrupted"]) == ("answered_in_tab", True)


@pytest.mark.parametrize("case", ["other_prompt", "hook_answer"])
def test_an_interrupt_leaves_a_dialog_of_another_prompt_or_one_its_tool_step_answered(home, case):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    if case == "other_prompt":
        _closed_dialog(home, seq, permissions)
        hook(home, seq, 11, "UserPromptSubmit", permissions=permissions, prompt="Next", prompt_id="p2")
        hook(home, seq, 12, "Interrupt", permissions=permissions, prompt_id="p2", reason="stop", source="user",
             via="terminal")
    else:
        hook(home, seq, 1, "SessionStart", source="startup")
        hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
        bash(3, home, seq, permissions)
        hook(home, seq, 4, "PostToolUse", permissions=permissions, prompt_id="p1", tool_name="Bash",
             tool_input={"command": "make test"}, tool_use_id="t1", tool_response="ok")
        hook(home, seq, 5, "Interrupt", permissions=permissions, prompt_id="p1", reason="stop", source="user",
             via="terminal")
    ask, = asks(home)
    assert (ask.state, ask.hook_match.get("interrupted", False)) == ("answered_in_tab", False)


def test_an_ask_from_before_this_sidecar_started_closes_on_a_row_that_moved_on(home):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    bash(3, home, seq, permissions)
    poll(home, seq, 4, "busy")
    assert asks(home)[0].state == "open"
    record_sidecar_restart(db_uri=home.db_uri, now=at(5))
    poll(home, seq, 6, "busy")
    assert asks(home)[0].state == "answered_in_tab"


def test_a_plan_held_across_a_sidecar_restart_closes_in_the_tab_when_the_list_moves_on(home):
    """The new sidecar process holds no hook, so the plan stays for the Terminal alone, and the agent list closes
    it once Claude Code's prompt is answered there."""
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Plan it", prompt_id="p1", permission_mode="plan")
    wait = hook(home, seq, 3, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name="ExitPlanMode",
                tool_input={"plan": "# Plan\n\n1. Split the parser."}, permission_mode="plan")
    plan, = asks(home)
    assert (plan.kind, plan.answerable_in) == ("plan_review", ["inbox", "tab"])
    broker = get_ask_broker(db_uri=home.db_uri)
    record_sidecar_restart(db_uri=home.db_uri, now=at(5))
    broker.recover()
    # The previous process's hook gets no decision, and Claude Code's own prompt stays on screen.
    assert wait is not None and wait.response.result(timeout=1) is None
    restored, = asks(home)
    assert (restored.state, restored.answerable_in) == ("open", ["tab"])
    with pytest.raises(AskError) as refused:
        broker.answer(ask_id=plan.ask_id, body={"decision": "plan_accepted"})
    assert refused.value.status_code == 409
    poll(home, seq, 6, "waiting", "permission prompt")
    poll(home, seq, 8, "waiting", "permission prompt")
    assert asks(home)[0].state == "open"
    # Approve in the Terminal: the next row moves on.
    poll(home, seq, 11, "busy")
    closed, = asks(home)
    assert (closed.ask_id, closed.state, closed.answered_in, closed.answered_at, closed.decision) == (
        plan.ask_id, "answered_in_tab", "tab", at(11), None,
    )
    answered, = [(source, data) for kind, source, data in stored(home) if kind == "ask.answered"]
    assert answered[0] == "agent_view" and answered[1]["ask_id"] == plan.ask_id


@pytest.mark.parametrize(("permission_pick", "mode"), [("default", "default"), (None, "acceptEdits")])
def test_the_flag_an_ask_first_go_passed_sets_default_after_the_plan(home, permission_pick, mode):
    """Ask in the Inbox starts the writer with ``--permission-mode default``, which desktop main registers as the
    tab's ``permission_pick``. That flag, not the mode the first hook reports, gives Approve plan ``default``. With
    no flag, the reported mode decides."""
    seq = launch(home, permission_pick=permission_pick)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Plan it", prompt_id="p1", permission_mode="acceptEdits")
    wait = hook(home, seq, 3, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name="ExitPlanMode",
                tool_input={"plan": "# Plan\n\n1. Split the parser."}, permission_mode="plan")
    assert wait is not None
    plan, = asks(home)
    get_ask_broker(db_uri=home.db_uri).answer(ask_id=plan.ask_id, body={"decision": "plan_accepted"})
    decided = wait.response.result(timeout=1)
    assert decided is not None
    assert decided.hook_specific_output.decision.updated_permissions == [SetMode(mode=mode)]


def test_a_dialogs_reminder_takes_over_the_lists_card_for_the_dialog_it_reminds_of(home):
    """Claude Code sends its permission_prompt notification about 6 s after the dialog opens, so the list's card for
    that dialog can come first, and the reminder still reports the same wait."""
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    poll(home, seq, 5, "waiting", "permission prompt")
    poll(home, seq, 8, "waiting", "permission prompt")
    card, = asks(home)
    hook(home, seq, 9, "Notification", permissions=ClaudePermissions(home.db_uri), notification_type="permission_prompt",
         message="Claude needs your permission", prompt_id="p1", started_at=at(9).isoformat())
    adopted, = asks(home)
    assert (adopted.ask_id, adopted.source, adopted.state) == (card.ask_id, "hook", "open")


@pytest.mark.parametrize(("version", "answers"), [
    ("2.1.337", True), ("2.1.338", True), ("2.1.1000", True), ("2.2.0", True), ("3.0.0", True),
    ("2.1.336", False), ("2.1.322", False), ("1.99.999", False), (None, False), ("", False),
    ("2.1.337 (Claude Code)", False), ("2.1", False), ("2.1.337.1", False), ("2.1.337-beta.1", False),
    ("\u0662.\u0661.\u0663\u0663\u0667", False),
])
def test_the_inbox_answers_claude_code_2_1_337_and_later(version, answers):
    assert inbox_answers(version) is answers


@pytest.mark.parametrize(("version", "answerable_in"), [
    ("2.1.337", ["inbox", "tab"]), ("2.1.340", ["inbox", "tab"]), ("2.1.336", ["tab"]), (None, ["tab"]),
])
def test_a_permission_ask_is_held_for_the_inbox_from_claude_code_2_1_337(home, version, answerable_in):
    seq = launch(home, harness_version=version)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    bash(3, home, seq, permissions)
    ask, = asks(home)
    assert ask.answerable_in == answerable_in
    assert get_ask_broker(db_uri=home.db_uri).holding(ask_id=ask.ask_id) is ("inbox" in answerable_in)


def test_a_held_inbox_ask_closes_and_releases_its_hook_when_the_terminal_answers(home):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    bash(3, home, seq, permissions)
    ask, = asks(home)
    broker = get_ask_broker(db_uri=home.db_uri)
    assert ask.answerable_in == ["inbox", "tab"]
    assert broker.holding(ask_id=ask.ask_id)
    # Claude Code's list shows the session waiting for as long as its hook holds the dialog.
    poll(home, seq, 5, "waiting", "permission prompt")
    poll(home, seq, 6, "waiting", "permission prompt")
    assert asks(home)[0].state == "open"
    # A Yes in the Terminal: the next poll grays the card, records no Inbox decision and frees the hook.
    poll(home, seq, 10, "busy")
    row, = asks(home)
    assert (row.state, row.answered_in, row.decision, row.sent_at) == ("answered_in_tab", "tab", None, None)
    assert not broker.holding(ask_id=ask.ask_id)
    # An Allow from the card after that changes nothing.
    with pytest.raises(AskError):
        broker.answer(ask_id=ask.ask_id, body={"decision": "allow_once"})
    assert asks(home)[0].state == "answered_in_tab"


def test_a_held_inbox_ask_the_window_answered_stays_open_when_the_row_moves_on(home):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    bash(3, home, seq, permissions)
    ask, = asks(home)
    poll(home, seq, 4, "waiting", "permission prompt")
    get_ask_broker(db_uri=home.db_uri).answer(ask_id=ask.ask_id, body={"decision": "allow_once"})
    # The Inbox allow moved the agent on, so the list doesn't count it as the Terminal's answer.
    poll(home, seq, 9, "busy")
    row, = asks(home)
    assert (row.state, row.decision) == ("open", "allow_once")
    assert row.sent_at is not None
    hook(home, seq, 12, "PostToolUse", permissions=permissions, prompt_id="p1", tool_name="Bash", tool_use_id="t1",
         tool_input={"command": "make test"}, tool_response={"stdout": ""})
    assert asks(home)[0].state != "open"


def test_the_list_opens_no_card_while_a_linear_hook_reads_what_its_own_card_shows(home, monkeypatch):
    """Linear can take seconds to answer that read. Until it does, no card is open and the dialog is on the screen."""
    seq = launch(home)
    poll(home, seq, 10, "idle")
    with monkeypatch.context() as hook_waits:
        hook_waits.setitem(linear_permission_hooks._waiting, (home.db_uri, SESSION), 1)
        poll(home, seq, 15, "waiting", "permission prompt")
        assert asks(home) == []
    # With no hook waiting, the same row gets the list's own card.
    poll(home, seq, 17, "waiting", "permission prompt")
    assert [ask.source for ask in asks(home)] == ["agent_view"]


def test_a_dialog_beside_the_sub_issues_card_gets_its_own_card(home):
    """Build works on while that card waits for the person, so the dialog on its screen is another one."""
    seq = launch(home)
    get_ask_broker(db_uri=home.db_uri).open(
        ask=Ask(ask_id="linear", kind="reaches_people", summary="Create the Linear sub-issues", session_id=SESSION,
                work_item_id=_work_item("build"), harness="claude_code", opened_at=at(3), answerable_in=["inbox", "tab"],
                grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"), linear_write=LinearPartsCard(
                    team="ENG", priority=2, parent="ENG-12",
                    parts=[LinearPart(label="a", title="Retry the sync job", description="Part a of ENG-12.")])),
        user_id="owner", project_id="project", source="sidecar", tool_name="mcp__cowork__linear_issue_create",
    )
    poll(home, seq, 10, "idle")
    poll(home, seq, 15, "waiting", "permission prompt")
    assert {ask.source: ask.state for ask in asks(home)} == {"sidecar": "open", "agent_view": "open"}


def test_a_waiting_row_with_no_ask_opens_a_terminal_card_until_the_agent_moves_on(home):
    seq = launch(home)
    poll(home, seq, 10, "idle")
    poll(home, seq, 15, "waiting", "approval‮ for api_key=sk-test-123\nnow")
    ask, = asks(home)
    assert (ask.source, ask.kind, ask.answerable_in, ask.harness, ask.work_item_id) == (
        "agent_view", "question", ["tab"], "claude_code", "item",
    )
    assert ask.summary == "approval for api_key=[redacted] now"
    assert projection(home).state == "needs_you"
    poll(home, seq, 17, "waiting", "approval for api_key=sk-test-123 now")
    assert len(asks(home)) == 1
    poll(home, seq, 20, "busy")
    ask, = asks(home)
    assert (ask.state, ask.answered_in) == ("answered_in_tab", "tab")
    assert projection(home).state == "working"


def test_a_hooked_session_waits_a_poll_for_its_hook_and_a_later_hook_report_takes_over_the_lists_card(home):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    poll(home, seq, 5, "waiting", "permission prompt")
    assert asks(home) == []
    poll(home, seq, 10, "waiting", "permission prompt")
    ask, = asks(home)
    # The same label as the Notification's generic card, not Claude Code's English wording.
    assert (ask.source, ask.kind, ask.summary, ask.answerable_in) == ("agent_view", "permission", "Permission", ["tab"])
    assert projection(home).state == "needs_you"
    # The hook's shim started as the dialog opened at 4, and the relay delivered it after the list's card.
    bash(11, home, seq, permissions, started_at=at(4).isoformat())
    # One wait, one card: the hook's report keeps the list's ask id, with no second opening or withdrawal.
    adopted, = asks(home)
    assert (adopted.ask_id, adopted.source, adopted.state, adopted.summary, adopted.answerable_in) == (
        ask.ask_id, "hook", "open", "Bash", ["inbox", "tab"],
    )
    assert [kind for kind, _ in kinds(home) if kind.startswith("ask.")] == ["ask.opened"]
    assert projection(home).state == "needs_you"
    # Its tool's completion settles it as the hook's own card.
    hook(home, seq, 12, "PostToolUse", permissions=permissions, prompt_id="p1", tool_name="Bash", tool_use_id="t1",
         tool_input={"command": "make test"}, tool_response={"stdout": ""})
    settled, = asks(home)
    assert (settled.state, settled.answered_in) == ("answered_in_tab", "tab")
    answered, = [data for kind, _, data in stored(home) if kind == "ask.answered"]
    assert (answered["ask_id"], answered["display_kind"], answered["display_summary"]) == (ask.ask_id, "permission", "Bash")
    assert projection(home).state == "working"


@pytest.mark.parametrize(("tool", "tool_input", "kind", "body"), [
    ("AskUserQuestion", {"questions": [{"question": "Which parser?", "options": [{"label": "streaming"}]}]}, "question",
     {"answers": [{"index": 0, "values": ["streaming"]}]}),
    ("ExitPlanMode", {"plan": "# Plan\n\n1. Split the parser."}, "plan_review", {"decision": "plan_accepted"}),
])
def test_a_dialogs_hook_takes_over_the_lists_card_with_its_questions_or_plan_and_its_hold(home, tool, tool_input,
                                                                                          kind, body):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    poll(home, seq, 5, "waiting", "permission prompt")
    poll(home, seq, 10, "waiting", "permission prompt")
    card, = asks(home)
    assert (card.source, card.answerable_in, card.questions, card.plan) == ("agent_view", ["tab"], [], None)
    hook(home, seq, 11, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name=tool,
         tool_input=tool_input, started_at=at(4).isoformat())
    adopted, = asks(home)
    assert (adopted.ask_id, adopted.source, adopted.kind, adopted.answerable_in) == (
        card.ask_id, "hook", kind, ["inbox", "tab"],
    )
    if kind == "question":
        assert [(question["text"], question["is_other"]) for question in adopted.questions] == [("Which parser?", True)]
    else:
        assert adopted.plan == tool_input["plan"]
    broker = get_ask_broker(db_uri=home.db_uri)
    assert broker.holding(ask_id=card.ask_id)
    assert broker.answer(ask_id=card.ask_id, body=body).sent_at is not None
    assert [kind for kind, _ in kinds(home) if kind.startswith("ask.")] == ["ask.opened", "ask.sent"]


def test_a_question_only_the_tab_answers_takes_over_the_lists_card_with_its_questions_and_no_hold(home):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    poll(home, seq, 5, "waiting", "permission prompt")
    poll(home, seq, 10, "waiting", "permission prompt")
    card, = asks(home)
    # A multi-select answer joins its labels with ", ", so a label holding it keeps the question in the tab.
    tool_input = {"questions": [{"question": "Which checks run?", "multiSelect": True,
                                 "options": [{"label": "Lint, format"}, {"label": "Tests"}]}]}
    assert hook(home, seq, 11, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name="AskUserQuestion",
                tool_input=tool_input, started_at=at(4).isoformat()) is None
    adopted, = asks(home)
    assert (adopted.ask_id, adopted.source, adopted.kind, adopted.summary, adopted.answerable_in) == (
        card.ask_id, "hook", "question", "AskUserQuestion", ["tab"],
    )
    assert [(question["text"], [option["label"] for option in question["options"]]) for question in adopted.questions] == [
        ("Which checks run?", ["Lint, format", "Tests"]),
    ]
    assert not get_ask_broker(db_uri=home.db_uri).holding(ask_id=card.ask_id)
    assert [kind for kind, _ in kinds(home) if kind.startswith("ask.")] == ["ask.opened"]


def _transcript_path(tmp_path: Path) -> Path:
    """Where Claude Code keeps the conversation: ``<config>/projects/<folder>/<session id>.jsonl``."""
    path = tmp_path / "claude" / "projects" / "-test-project" / f"{CONVERSATION}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _stamp(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


def _write_bash_call(path: Path, *, decided: datetime | None = None, settled: datetime | None = None,
                     source: str = "hook", rejected: bool = False) -> None:
    """Claude Code's lines for the Bash call the prompt at 3 asks about: the model's call, the hook's decision once
    Claude Code read every hook's answer (``decided``), and the result with its decision's source once the tool ran or
    the person rejected it (``settled``), in the shapes ``fixtures/claude_2_1_337/`` holds."""
    lines: list[dict] = [{"type": "assistant", "timestamp": _stamp(at(2.9)), "sessionId": CONVERSATION, "message": {
        "role": "assistant", "content": [{"type": "tool_use", "id": "toolu_bash", "name": "Bash", "input": {"command": "make test"}}],
    }}]
    if decided is not None:
        lines.append({"type": "attachment", "timestamp": _stamp(decided), "sessionId": CONVERSATION, "attachment": {
            "type": "hook_permission_decision", "decision": "allow", "toolUseID": "toolu_bash", "hookEvent": "PermissionRequest",
        }})
    if settled is not None:
        result: dict = {"type": "user", "timestamp": _stamp(settled), "sessionId": CONVERSATION, "promptId": "p1",
                        "message": {"role": "user", "content": [
                            {"type": "tool_result", "tool_use_id": "toolu_bash", "content": "done", "is_error": rejected},
                        ]}}
        if rejected:
            result["toolDenialKind"] = "user-rejected"
        else:
            result["permissionDecision"] = {"decision": "accept", "source": source}
        lines.append(result)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


class HeldAllow:
    """A Bash prompt at 3 that the Inbox allowed. Another PermissionRequest hook, such as a plugin's in the user's own
    settings, can hold the prompt on screen for about 65 s, since Claude Code 2.1.348 waits for every hook before it
    applies an answer."""

    def __init__(self, home, tmp_path: Path) -> None:
        self.home = home
        self.transcript = _transcript_path(tmp_path)
        self.seq = launch(home)
        self.permissions = ClaudePermissions(home.db_uri)
        self.hook(1, "SessionStart", source="startup")
        self.hook(2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
        self.hook(3, "PermissionRequest", prompt_id="p1", tool_name="Bash", tool_input={"command": "make test"})
        self.ask_id = asks(home)[0].ask_id
        self.broker = get_ask_broker(db_uri=home.db_uri)
        self.sent = self.broker.answer(ask_id=self.ask_id, body={"decision": "allow_once"}).sent_at

    def hook(self, seconds: float, kind: str, **fields) -> HookWait | None:
        return hook(self.home, self.seq, seconds, kind, permissions=self.permissions,
                    transcript_path=str(self.transcript), **fields)

    def later(self, seconds: float) -> float:
        """The test clock's reading ``seconds`` after the allow, which the window stamped on the wall clock."""
        return (self.sent - START).total_seconds() + seconds

    def poll(self, seconds: float, status: str, waiting_for: str | None = None) -> None:
        poll(self.home, self.seq, 0, status, waiting_for, polled_at=self.sent + timedelta(seconds=seconds))

    def returned(self) -> None:
        """The agent list still shows the prompt 5 s after the allow."""
        self.poll(5, "waiting", "permission prompt")

    def reminder(self, seconds: float, *, fired: float | None = None) -> None:
        """Claude Code's reminder of the prompt on screen, which names no tool, ``seconds`` after the allow. Its shim
        started ``fired`` seconds after the allow, or then."""
        started = self.sent + timedelta(seconds=seconds if fired is None else fired)
        self.hook(self.later(seconds), "Notification", prompt_id="p1", notification_type="permission_prompt",
                  message="Claude needs your permission", started_at=started.isoformat())

    def ran(self, seconds: float) -> None:
        self.hook(self.later(seconds), "PostToolUse", prompt_id="p1", tool_name="Bash", tool_use_id="toolu_bash",
                  tool_input={"command": "make test"}, tool_response={"stdout": ""})

    def row(self) -> AskRow:
        row, = [row for row in asks(self.home) if row.ask_id == self.ask_id]
        return row

    def sends(self) -> list[tuple[str, datetime]]:
        return [(event.source, event.at) for event in events_after(db_uri=self.home.db_uri, after=0)
                if event.kind == "ask.sent" and event.data["ask_id"] == self.ask_id]


def _seen(row: AskRow) -> tuple:
    return row.state, row.answerable_in, row.sent_at, row.decision, ask_from_row(row=row).terminal_reason


def test_an_allow_another_hook_holds_goes_back_to_the_terminal_with_its_answer(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    held.poll(4.9, "waiting", "permission prompt")
    assert _seen(held.row()) == ("open", ["inbox", "tab"], held.sent, "allow_once", None)
    held.returned()
    # Only the prompt that shows goes to the Terminal. The ask keeps the answer the hook holds for Claude Code.
    assert _seen(held.row()) == ("open", ["tab"], held.sent, "allow_once", "still_asks")
    assert held.broker.holding(ask_id=held.ask_id)
    snapshot, = read_factory_state(db_uri=home.db_uri).open_asks
    assert (snapshot.terminal_reason, snapshot.sent_at, snapshot.answerable_in) == ("still_asks", held.sent, ["tab"])
    assert projection(home).state == "needs_you"
    # Each later poll that still shows the prompt adds nothing.
    for seconds in (10, 15, 20):
        held.poll(seconds, "waiting", "permission prompt")
    assert [kind for kind, _ in kinds(home) if kind.startswith("ask.")] == ["ask.opened", "ask.sent", "ask.returned"]
    # A second Inbox answer is still refused, and the hook keeps the first.
    with pytest.raises(AskError) as refused:
        held.broker.answer(ask_id=held.ask_id, body={"decision": "deny"})
    assert refused.value.status_code == 409
    assert _seen(held.row()) == ("open", ["tab"], held.sent, "allow_once", "still_asks")


def test_an_allow_another_hook_held_settles_as_the_inbox_answer_once_claude_code_applies_it(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    held.returned()
    # The other hook lets go 65 s after the prompt opened, Claude Code applies the allow, and the command ends before
    # the list's next poll. Claude Code writes the tool's result after its PostToolUse returns.
    _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=60))
    held.ran(61)
    assert _seen(held.row()) == ("open", ["inbox", "tab"], held.sent, "allow_once", None)
    assert held.sends() == [("window", held.sent), ("hook", at(held.later(61)))]
    assert projection(home).state == "working"
    _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=60), settled=held.sent + timedelta(seconds=61))
    held.hook(held.later(62), "Stop", prompt_id="p1", last_assistant_message="done")
    settled = held.row()
    assert (settled.state, settled.decision, settled.answered_in, settled.answered_at) == (
        "answered", "allow_once", "inbox", held.sent,
    )
    assert settled.waited_seconds == (held.sent - at(3)).total_seconds()
    assert not held.broker.holding(ask_id=held.ask_id)
    # The same tool's next request keeps the Inbox.
    held.hook(held.later(70), "UserPromptSubmit", prompt="Again", prompt_id="p2")
    held.hook(held.later(71), "PermissionRequest", prompt_id="p2", tool_name="Bash", tool_input={"command": "make lint"})
    _, again = asks(home)
    assert (again.answerable_in, ask_from_row(row=again).terminal_reason) == (["inbox", "tab"], None)
    assert held.broker.holding(ask_id=again.ask_id)


def test_the_first_busy_poll_after_an_allow_went_back_ends_the_wait_and_keeps_the_ask_sent(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    held.returned()
    # Claude Code applied the allow and the command runs long.
    held.poll(66, "busy")
    assert _seen(held.row()) == ("open", ["inbox", "tab"], held.sent, "allow_once", None)
    assert held.sends() == [("window", held.sent), ("agent_view", held.sent + timedelta(seconds=66))]
    assert projection(home).state == "working"
    assert held.broker.holding(ask_id=held.ask_id)
    held.poll(71, "busy")
    assert len(held.sends()) == 2
    # The command's result settles it as the Inbox's answer.
    _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=60), settled=held.sent + timedelta(seconds=90))
    held.ran(91)
    settled = held.row()
    assert (settled.state, settled.decision, settled.answered_in) == ("answered", "allow_once", "inbox")


def test_a_yes_in_the_terminal_on_an_allow_that_went_back_ends_it_answered_there(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    held.returned()
    # The person presses Yes in the Terminal, whose answer wins before the other hook lets go.
    held.poll(9, "busy")
    _write_bash_call(held.transcript, settled=held.sent + timedelta(seconds=8.5), source="user_temporary")
    held.ran(10)
    closed = held.row()
    assert (closed.state, closed.answered_in, closed.decision) == ("answered_in_tab", "tab", None)
    held.hook(held.later(20), "UserPromptSubmit", prompt="Again", prompt_id="p2")
    held.hook(held.later(21), "PermissionRequest", prompt_id="p2", tool_name="Bash", tool_input={"command": "make lint"})
    _, again = asks(home)
    assert (again.answerable_in, ask_from_row(row=again).terminal_reason) == (["inbox", "tab"], None)


@pytest.mark.parametrize("poll_first", [False, True])
def test_an_esc_or_no_on_an_allow_that_went_back_is_never_recorded_as_an_allow(home, tmp_path, poll_first):
    held = HeldAllow(home, tmp_path)
    held.returned()
    append_event(db_uri=home.db_uri, event=events.StopRequested(
        user_id="owner", project_id="project", session_id=SESSION, work_item_id="item", harness="claude_code",
        source="window", at=held.sent + timedelta(seconds=7), data=events.StopRequestedData(attempt_id="stop-1"),
    ))
    # The person rejects the prompt in the Terminal, which ends the turn.
    _write_bash_call(held.transcript, settled=held.sent + timedelta(seconds=8), rejected=True)
    if poll_first:
        # The list reads the ended turn before its Interrupt lands. An idle row can't say the allow ran, so the ask
        # still waits for the Terminal's answer, and the pending Stop waits for no allowed tool.
        held.poll(9, "idle")
        assert _seen(held.row()) == ("open", ["tab"], held.sent, "allow_once", "still_asks")
        assert not projection(home).stop_attempt.allowed_tool
    held.hook(held.later(9.5), "Interrupt", prompt_id="p1", reason="permission_denied", source="user", via="terminal")
    closed = held.row()
    assert (closed.state, closed.answered_in, closed.decision) == ("answered_in_tab", "tab", None)
    assert [data["answered_in"] for kind, _, data in stored(home) if kind == "ask.answered"] == ["tab"]
    assert held.sends() == [("window", held.sent)]
    stop = projection(home).stop_attempt
    assert stop is None or not stop.allowed_tool


def test_an_idle_poll_before_a_held_allows_reports_leaves_it_to_them(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    held.returned()
    # Claude Code applies the allow at 60 s, the command and the turn end at once, and the list reads idle before
    # the tool's report and the Stop reach the sidecar.
    _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=60), settled=held.sent + timedelta(seconds=61))
    held.poll(62, "idle")
    assert _seen(held.row()) == ("open", ["tab"], held.sent, "allow_once", "still_asks")
    held.ran(62.5)
    held.hook(held.later(63), "Stop", prompt_id="p1", last_assistant_message="done")
    settled = held.row()
    assert (settled.state, settled.decision, settled.answered_in, settled.answered_at) == (
        "answered", "allow_once", "inbox", held.sent,
    )


def test_a_sidecar_restart_between_the_return_and_the_tools_report_still_settles_the_inbox_answer(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    held.returned()
    # The next process holds no hook, and its own observer knows no sent answer.
    record_sidecar_restart(db_uri=home.db_uri, now=held.sent + timedelta(seconds=30))
    held.broker.recover()
    held.permissions = ClaudePermissions(home.db_uri)
    assert _seen(held.row()) == ("open", ["tab"], held.sent, "allow_once", "still_asks")
    _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=60))
    held.ran(61)
    assert _seen(held.row()) == ("open", ["inbox", "tab"], held.sent, "allow_once", None)
    _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=60), settled=held.sent + timedelta(seconds=61))
    held.hook(held.later(62), "Stop", prompt_id="p1", last_assistant_message="done")
    settled = held.row()
    assert (settled.state, settled.decision, settled.answered_in) == ("answered", "allow_once", "inbox")


def test_a_stop_pressed_while_an_allow_that_went_back_shows_waits_for_the_allowed_tool(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    held.returned()
    append_event(db_uri=home.db_uri, event=events.StopRequested(
        user_id="owner", project_id="project", session_id=SESSION, work_item_id="item", harness="claude_code",
        source="window", at=held.sent + timedelta(seconds=7), data=events.StopRequestedData(attempt_id="stop-1"),
    ))
    assert (projection(home).state, projection(home).stop_attempt.phase) == ("needs_you", "pending_ask")
    held.poll(66, "busy")
    row = projection(home)
    assert (row.state, row.stop_attempt.phase, row.stop_attempt.allowed_tool, row.stop_attempt.tool_name) == (
        "working", "pending_tool", True, "Bash",
    )


def test_a_reminder_after_a_quick_allow_shows_the_prompt_still_asks(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    # The allow came 3 s after the prompt opened, and Claude Code's reminder of the prompt 3 s after the allow.
    held.reminder(3)
    held.returned()
    assert _seen(held.row()) == ("open", ["tab"], held.sent, "allow_once", "still_asks")


def test_an_allowed_command_that_runs_long_never_goes_back(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    # A reminder Claude Code fired just before the allow arrives after it.
    held.reminder(0.5, fired=-0.5)
    for seconds in (5, 10, 60):
        held.poll(seconds, "busy")
    assert _seen(held.row()) == ("open", ["inbox", "tab"], held.sent, "allow_once", None)
    assert HookMatch.model_validate(held.row().hook_match).reminded_at is None
    assert "ask.returned" not in [kind for kind, _ in kinds(home)]
    # Its report comes before Claude Code writes the result, and the allow that never went back is sent once.
    _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=0.1))
    held.ran(61)
    assert (_seen(held.row()), held.sends()) == (
        ("open", ["inbox", "tab"], held.sent, "allow_once", None), [("window", held.sent)],
    )


@pytest.mark.parametrize("other", ["subagent", "unsent_request", "parallel_prompt", "subagents_allow", "subagents_reminder"])
def test_a_reminder_of_another_prompt_never_sends_an_allow_back(home, other):
    subagent = {"agent_id": "subagent-1", "agent_type": "Explore"}
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    if other == "subagent":
        # A subagent's question, which only its Terminal answers.
        hook(home, seq, 2.5, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name="AskUserQuestion",
             tool_input={"questions": [{"question": "Which parser?", "options": [{"label": "streaming"}]}]}, **subagent)
    elif other == "unsent_request":
        # A prompt only the Terminal answers, which holds none of the agent's later asks in the Inbox.
        hook(home, seq, 2.5, "PermissionRequest", permissions=permissions, prompt_id="p1",
             tool_name="mcp__fixture__confirm_deploy", tool_input={"path": "/test/project/deploy.yaml"},
             permission_suggestions=[])
    # The allow is a subagent's, the conversation's only open ask, so a reminder that names no agent can mean a
    # dialog of the writer's own that no hook reported.
    bash(3, home, seq, permissions, **(subagent if other == "subagents_allow" else {}))
    allowed, = [row for row in asks(home) if row.summary == "Bash"]
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=allowed.ask_id, body={"decision": "allow_once"}).sent_at
    later = (sent - START).total_seconds()
    if other == "parallel_prompt":
        # The allowed command runs while another tool shows its own prompt.
        bash(later + 1, home, seq, permissions, tool="Write")
    # A reminder that names an agent is of that agent's dialog, never of the writer's allow.
    hook(home, seq, later + 3, "Notification", permissions=permissions, prompt_id="p1",
         notification_type="permission_prompt", message="Claude needs your permission",
         **(subagent if other == "subagents_reminder" else {}))
    poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=5))
    row, = [row for row in asks(home) if row.ask_id == allowed.ask_id]
    assert _seen(row) == ("open", ["inbox", "tab"], sent, "allow_once", None)
    assert HookMatch.model_validate(row.hook_match).reminded_at is None
    # A subagent's reminder beside the writer's allow is of a dialog no hook reported. A subagent's allow sent within
    # ``ALLOW_SETTLE`` can still show while another hook holds its prompt, so a reminder that names no agent is of it.
    reminded = [(ask.kind, ask.summary, ask.answerable_in) for ask in asks(home)
                if (HookMatch.model_validate(ask.hook_match).origin if ask.hook_match else None) == "permission_prompt"]
    opens = other == "subagents_reminder"
    assert reminded == ([("permission", "Permission", ["tab"])] if opens else [])


@pytest.mark.parametrize(("tool", "tool_input", "body"), [
    ("Bash", {"command": "make test"}, {"decision": "deny"}),
    ("AskUserQuestion", {"questions": [{"question": "Which parser?", "options": [{"label": "streaming"}]}]},
     {"answers": [{"index": 0, "values": ["streaming"]}]}),
])
@pytest.mark.parametrize("fired", [-0.5, 0.5, 3])
def test_a_reminder_after_an_inbox_deny_or_a_questions_answer_records_nothing(home, tmp_path, tool, tool_input, body,
                                                                               fired):
    """Only a permission's allow goes back to the Terminal (``_still_asks``), so a reminder marks no other sent
    answer. Claude Code takes the answer at once and closes its dialog, so a reminder that fired after the send is of
    a dialog no hook reported, which gets its own Terminal card. One that fired before the send, or before Claude Code
    can have applied it (``ANSWER_GRACE``), was of the answered dialog."""
    transcript = _transcript_path(tmp_path)
    _write_bash_call(transcript)
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    hook(home, seq, 3, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name=tool, tool_input=tool_input,
         transcript_path=str(transcript))
    answered, = asks(home)
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=answered.ask_id, body=body).sent_at
    hook(home, seq, (sent - START).total_seconds() + 3, "Notification", permissions=permissions, prompt_id="p1",
         notification_type="permission_prompt", message="Claude needs your permission", transcript_path=str(transcript),
         started_at=(sent + timedelta(seconds=fired)).isoformat())
    row, *others = asks(home)
    assert (row.ask_id, row.state, row.sent_at) == (answered.ask_id, "open", sent)
    assert HookMatch.model_validate(row.hook_match).reminded_at is None
    assert [(ask.kind, ask.summary, ask.answerable_in, ask.state) for ask in others] == (
        [] if fired < 1 else [("permission", "Permission", ["tab"], "open")]
    )


@pytest.mark.parametrize("gone_by", ["poll", "report"])
def test_each_move_of_a_held_allow_between_the_terminal_and_the_inbox_reloads_the_asks(home, tmp_path, monkeypatch,
                                                                                         gone_by):
    """No event carries where the ask is answered, so each move asks the window to reload its asks."""
    reloads: list[str] = []
    monkeypatch.setattr(StreamNotifier, "publish_state_change", lambda self: reloads.append("reload"))
    held = HeldAllow(home, tmp_path)
    reloads.clear()
    held.returned()
    assert (held.row().answerable_in, reloads) == (["tab"], ["reload"])
    reloads.clear()
    if gone_by == "poll":
        held.poll(66, "busy")
    else:
        _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=60))
        held.ran(61)
    assert (held.row().answerable_in, reloads) == (["inbox", "tab"], ["reload"])


def _coordinator(home) -> tuple[int, ClaudePermissions]:
    """The project's coordinator, which joins no work item, in its first turn."""
    seq = launch(home, flow_agent="coordinator")
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup", flow_agent="coordinator")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Plan the next step", prompt_id="p1", flow_agent="coordinator")
    return seq, permissions


def test_two_waiting_polls_beside_the_coordinators_held_request_leave_its_one_ask(home):
    seq, permissions = _coordinator(home)
    assert hook(home, seq, 3, "PermissionRequest", permissions=permissions, flow_agent="coordinator", prompt_id="p1",
                tool_name="Bash", tool_input={"command": "make test"}) is not None
    poll(home, seq, 5, "waiting", "permission prompt")
    poll(home, seq, 10, "waiting", "permission prompt")
    ask, = asks(home)
    assert (ask.source, ask.kind, ask.summary, ask.work_item_id, ask.state, ask.answerable_in) == (
        "hook", "permission", "Bash", None, "open", ["inbox", "tab"],
    )
    assert projection(home).state == "needs_you"


def test_a_terminal_answer_to_the_coordinators_permission_reads_as_a_dialog_since_its_prompt(home):
    """A wrap-up typed into the coordinator's tab, as a Replace asks for, reads a lone digit after that answer as the
    dialog's (``tray_turns.asked_since_prompt``)."""
    seq, permissions = _coordinator(home)
    hook(home, seq, 3, "PermissionRequest", permissions=permissions, flow_agent="coordinator", prompt_id="p1",
         tool_name="Bash", tool_input={"command": "make test"})
    hook(home, seq, 4, "PostToolUse", permissions=permissions, flow_agent="coordinator", prompt_id="p1", tool_name="Bash",
         tool_use_id="t1", tool_input={"command": "make test"}, tool_response={"stdout": ""})
    ask, = asks(home)
    assert (ask.state, ask.answered_in) == ("answered_in_tab", "tab")
    with read_transaction(db_uri=home.db_uri) as db:
        assert typing_reads(session=db, launch=db.get(FactoryEventRow, seq)).asked_since_prompt


def test_a_row_that_disappears_changes_nothing(home):
    hookless = launch(home)
    poll(home, hookless, 10, "idle")
    poll(home, hookless, 15, "busy")
    hooked = str(uuid4())
    hooked_seq = launch(home, session_id=hooked)
    hook(home, hooked_seq, 1, "SessionStart", session_id=hooked, source="startup")
    hook(home, hooked_seq, 2, "UserPromptSubmit", session_id=hooked, prompt="Go", prompt_id="p1")
    before = events_after(db_uri=home.db_uri, after=0)[-1].seq
    rows = (projection(home), projection(home, session_id=hooked))
    for seconds in (20, 25, 30):
        poll(home, hookless, seconds)
        poll(home, hooked_seq, seconds, session_id=hooked)
    assert events_after(db_uri=home.db_uri, after=before) == []
    assert (projection(home), projection(home, session_id=hooked)) == rows
    assert rows[0].state == "working"


def turns(home) -> list[tuple[str, str, int]]:
    return [(kind, source, data["turn_index"]) for kind, source, data in stored(home) if kind.startswith("turn.")]


def test_turn_indexes_stay_unique_across_hooked_hookless_and_hooked_launches(home):
    first = launch(home)
    hook(home, first, 1, "SessionStart", source="startup")
    hook(home, first, 2, "UserPromptSubmit", prompt="One", prompt_id="p1")
    hook(home, first, 3, "Stop", prompt_id="p1", last_assistant_message="one done")
    record_exit(db_uri=home.db_uri, session_id=SESSION, expected_seq=first, exited=HostedTabExit(quitting=True, pid=PID))
    # The second launch's hooks never arrive, so the list follows two turns.
    second = launch(home, launched_at=at(100))
    for seconds, status in ((105, "busy"), (110, "busy"), (115, "idle"), (120, "busy"), (125, "idle")):
        poll(home, second, seconds, status)
    record_exit(db_uri=home.db_uri, session_id=SESSION, expected_seq=second, exited=HostedTabExit(quitting=True, pid=PID))
    # The third launch's hooks work again: its prompt takes the next index, and its Stop ends that turn.
    third = launch(home, launched_at=at(200))
    hook(home, third, 201, "SessionStart", source="resume")
    hook(home, third, 202, "UserPromptSubmit", prompt="Three", prompt_id="p3")
    assert projection(home).turn_index == 4
    hook(home, third, 210, "Stop", prompt_id="p3", last_assistant_message="three done")
    assert turns(home) == [
        ("turn.started", "hook", 1), ("turn.ended", "hook", 1),
        ("turn.started", "agent_view", 2), ("turn.ended", "agent_view", 2),
        ("turn.started", "agent_view", 3), ("turn.ended", "agent_view", 3),
        ("turn.started", "hook", 4), ("turn.ended", "hook", 4),
    ]
    row = projection(home)
    assert (row.state, row.turn_index, row.watch_level) == ("idle", 4, "full")


def test_a_relaunch_whose_hooks_start_after_two_listed_polls_numbers_its_prompt_after_the_lists_turn(home):
    first = launch(home)
    hook(home, first, 1, "SessionStart", source="startup")
    hook(home, first, 2, "UserPromptSubmit", prompt="One", prompt_id="p1")
    hook(home, first, 3, "Stop", prompt_id="p1", last_assistant_message="one done")
    second = launch(home, launched_at=at(100))
    poll(home, second, 105, "busy")
    # Ten seconds and two listed polls with no hook: the list opens turn 2.
    poll(home, second, 110, "busy")
    hook(home, second, 112, "SessionStart", source="resume")
    hook(home, second, 113, "UserPromptSubmit", prompt="Two", prompt_id="p2")
    # The next listed poll ends the list's turn, which the prompt's turn followed.
    poll(home, second, 115, "busy")
    row = projection(home)
    assert (row.state, row.turn_index) == ("working", 3)
    hook(home, second, 120, "Stop", prompt_id="p2", last_assistant_message="two done")
    assert turns(home) == [
        ("turn.started", "hook", 1), ("turn.ended", "hook", 1),
        ("turn.started", "agent_view", 2), ("turn.started", "hook", 3),
        ("turn.ended", "agent_view", 2), ("turn.ended", "hook", 3),
    ]
    row = projection(home)
    assert (row.state, row.turn_index, row.watch_level) == ("idle", 3, "full")


def test_an_esc_then_a_quick_prompt_ends_the_escaped_turn(home):
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="One", prompt_id="p1")
    # Esc at 3 sends no Stop, and the next prompt comes before any poll.
    hook(home, seq, 4, "UserPromptSubmit", prompt="Two", prompt_id="p2")
    poll(home, seq, 5, "busy")
    with read_transaction(db_uri=home.db_uri) as db:
        escaped = db.exec(select(claude_agent_view.FactoryEventRow).where(
            claude_agent_view.FactoryEventRow.kind == "turn.ended",
        )).one()
    assert (escaped.source, escaped.data["turn_index"], escaped.data["reason"], escaped.at) == ("agent_view", 1, "unknown", at(5))
    assert projection(home).state == "working"
    poll(home, seq, 10, "busy")
    hook(home, seq, 12, "Stop", prompt_id="p2", last_assistant_message="done")
    poll(home, seq, 15, "idle")
    poll(home, seq, 20, "idle")
    ended = [(source, data["turn_index"], data["reason"]) for kind, source, data in stored(home) if kind == "turn.ended"]
    assert ended == [("agent_view", 1, "unknown"), ("hook", 2, "stop")]
    row = projection(home)
    assert (row.state, row.turn_index) == ("idle", 2)


def test_after_a_restart_a_hooked_tab_follows_the_lists_turns_until_its_next_hook(home):
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="One", prompt_id="p1")
    hook(home, seq, 3, "Stop", prompt_id="p1", last_assistant_message="done")
    # No sidecar listened from 10 to 70, when the user's prompt at 20 sent its hook.
    record_sidecar_restart(db_uri=home.db_uri, now=at(70))
    poll(home, seq, 72, "busy")
    row = projection(home)
    assert (row.state, row.watch_level, row.watch_cause) == ("idle", "agent_list", "sidecar_restarted")
    poll(home, seq, 77, "busy")
    row = projection(home)
    assert (row.state, row.turn_index) == ("working", 2)
    # Its Stop ends the list's turn, and the hooks speak for the tab again.
    hook(home, seq, 80, "Stop", prompt_id="p2", last_assistant_message="two done")
    poll(home, seq, 85, "idle")
    poll(home, seq, 90, "idle")
    assert turns(home) == [
        ("turn.started", "hook", 1), ("turn.ended", "hook", 1), ("turn.started", "agent_view", 2), ("turn.ended", "hook", 2),
    ]
    assert not [kind for kind, source in kinds(home) if source == "agent_view" and kind == "adapter.degraded"]
    row = projection(home)
    assert (row.state, row.turn_index, row.watch_level) == ("idle", 2, "full")


def test_the_trust_clock_starts_at_the_spawn_not_the_go(home):
    seq = launch(home)
    # The worktree's setup ran 30 seconds between the go and the spawn.
    for seconds in (32, 37):
        poll(home, seq, seconds, spawned_at=at(30))
    assert kinds(home) == []
    assert projection(home).state == "starting"
    poll(home, seq, 42, spawned_at=at(30))
    with read_transaction(db_uri=home.db_uri) as db:
        trust, = db.exec(select(claude_agent_view.FactoryEventRow).where(
            claude_agent_view.FactoryEventRow.kind == "session.trust_pending",
        )).all()
    assert (trust.source, trust.at) == ("agent_view", at(42))
    # A spawn time ahead of the poll counts as the poll's own time.
    ahead = str(uuid4())
    ahead_seq = launch(home, session_id=ahead)
    poll(home, ahead_seq, 15, session_id=ahead, spawned_at=at(60))
    poll(home, ahead_seq, 69, session_id=ahead, spawned_at=at(60))
    assert kinds(home, session_id=ahead) == []
    poll(home, ahead_seq, 70, session_id=ahead, spawned_at=at(60))
    assert kinds(home, session_id=ahead) == [("session.trust_pending", "agent_view")]


def test_an_idle_poll_alone_never_ends_a_hooked_turn(home):
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Go", prompt_id="p1")
    hook(home, seq, 3, "PostToolUse", prompt_id="p1", tool_name="Bash", tool_use_id="t1",
         tool_input={"command": "ls"}, tool_response={"stdout": ""})
    # The model writes its reply for 20 seconds, and the list reads idle just before the Stop lands.
    poll(home, seq, 23, "idle")
    hook(home, seq, 23.3, "Stop", prompt_id="p1", last_assistant_message="Here is the summary")
    poll(home, seq, 28, "idle")
    ended = [(source, data["turn_index"], data["reason"]) for kind, source, data in stored(home) if kind == "turn.ended"]
    assert ended == [("hook", 1, "stop")]
    # A hook between two idle polls holds the end until a later pair of idle polls.
    hook(home, seq, 30, "UserPromptSubmit", prompt="Again", prompt_id="p2")
    poll(home, seq, 33, "idle")
    hook(home, seq, 35, "PostToolUse", prompt_id="p2", tool_name="Bash", tool_use_id="t2",
         tool_input={"command": "ls"}, tool_response={"stdout": ""})
    poll(home, seq, 38, "idle")
    assert [kind for kind, _ in kinds(home)].count("turn.ended") == 1
    poll(home, seq, 43, "idle")
    with read_transaction(db_uri=home.db_uri) as db:
        escape = db.exec(select(claude_agent_view.FactoryEventRow).where(
            claude_agent_view.FactoryEventRow.kind == "turn.ended", claude_agent_view.FactoryEventRow.source == "agent_view",
        )).one()
    assert (escape.data["turn_index"], escape.at) == (2, at(43))


@pytest.mark.parametrize("hooked", [False, True])
def test_a_wait_for_something_else_closes_the_card_the_last_wait_showed(home, hooked):
    seq = launch(home)
    if hooked:
        hook(home, seq, 1, "SessionStart", source="startup")
        hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
        poll(home, seq, 5, "waiting", "permission prompt")
    else:
        poll(home, seq, 5, "idle")
    poll(home, seq, 10, "waiting", "permission prompt")
    first, = asks(home)
    assert (first.source, first.kind, first.summary, first.state) == ("agent_view", "permission", "Permission", "open")
    poll(home, seq, 15, "waiting", "Pick a database")
    closed, *rest = asks(home)
    assert (closed.ask_id, closed.state, closed.answered_in, closed.answered_at) == (first.ask_id, "answered_in_tab", "tab", at(15))
    if hooked:
        # A new wait gives the hook a poll to report its own card.
        assert rest == []
        poll(home, seq, 20, "waiting", "Pick a database")
    _, second = asks(home)
    assert (second.source, second.kind, second.summary, second.state) == ("agent_view", "question", "Pick a database", "open")
    assert projection(home).state == "needs_you"
    poll(home, seq, 25, "busy")
    assert [ask.state for ask in asks(home)] == ["answered_in_tab", "answered_in_tab"]
    assert projection(home).state == "working"


def test_an_older_poll_changes_nothing_and_a_poll_from_the_future_counts_as_now(home):
    seq = launch(home)
    poll(home, seq, 10, "idle")
    poll(home, seq, 20, "busy")
    assert turns(home) == [("turn.started", "agent_view", 1)]
    before = events_after(db_uri=home.db_uri, after=0)[-1].seq
    # A poll that started before the last one arrives late.
    poll(home, seq, 15, "idle")
    assert events_after(db_uri=home.db_uri, after=before) == []
    assert projection(home).state == "working"
    poll(home, seq, 0, "idle", polled_at=at(1000), now=at(30))
    with read_transaction(db_uri=home.db_uri) as db:
        ended = db.exec(select(claude_agent_view.FactoryEventRow).where(
            claude_agent_view.FactoryEventRow.kind == "turn.ended",
        )).one()
    assert (ended.data["turn_index"], ended.at) == (1, at(30))
    # The clamped time is the session's last poll, so the next poll on the sidecar's clock still counts.
    poll(home, seq, 35, "busy")
    assert turns(home)[-1] == ("turn.started", "agent_view", 2)


def test_the_tracker_forgets_a_session_no_poll_reported_for_ten_minutes(home):
    seq = launch(home)
    other = str(uuid4())
    other_seq = launch(home, session_id=other)
    poll(home, seq, 10, "idle")
    poll(home, other_seq, 10, "idle", session_id=other)
    tracker = claude_agent_view.agent_view_tracker(db_uri=home.db_uri)
    assert set(tracker.seen) == {SESSION, other}
    poll(home, seq, 10 + SEEN_TTL.total_seconds(), "idle")
    assert set(tracker.seen) == {SESSION, other}
    poll(home, seq, 11 + SEEN_TTL.total_seconds(), "idle")
    assert set(tracker.seen) == {SESSION}


def test_an_allow_whose_agent_moved_on_keeps_its_inbox(home, monkeypatch):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    bash(3, home, seq, permissions)
    first, = asks(home)
    broker = get_ask_broker(db_uri=home.db_uri)
    sent = broker.answer(ask_id=first.ask_id, body={"decision": "allow_once"}).sent_at
    # The allowed command runs on while another tool, such as a subagent's, shows its own prompt.
    bash(4, home, seq, permissions, tool="Write")
    poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=6))
    allowed, other = asks(home)
    assert (allowed.answerable_in, ask_from_row(row=allowed).terminal_reason) == (["inbox", "tab"], None)
    assert ask_from_row(row=other).terminal_reason is None
    assert broker.holding(ask_id=first.ask_id)


def _two_dialogs(home) -> tuple[int, list[AskRow]]:
    """Two parallel calls' PermissionRequests, 0.4 s apart, as Claude Code 2.1.351 fires them
    (``fixtures/claude_2_1_351/two_reads_newer_first.jsonl``). Claude Code shows the older one's dialog."""
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    bash(3, home, seq, permissions, command="cat alpha/SKILL.md")
    bash(3.4, home, seq, permissions, command="cat beta/SKILL.md")
    return seq, asks(home)


def _returned(home) -> list[str]:
    return [data["ask_id"] for kind, _, data in stored(home) if kind == "ask.returned"]


def test_an_allow_of_the_newer_dialog_while_the_older_one_shows_stays_with_the_inbox(home):
    seq, (older, newer) = _two_dialogs(home)
    broker = get_ask_broker(db_uri=home.db_uri)
    sent = broker.answer(ask_id=newer.ask_id, body={"decision": "allow_once"}).sent_at
    # The older call's dialog still shows, and the newer call ran on the hook's allow before any poll.
    for seconds in (6, 11):
        poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=seconds))
    assert [(row.answerable_in, ask_from_row(row=row).terminal_reason) for row in asks(home)] == [
        (["inbox", "tab"], None), (["inbox", "tab"], None),
    ]
    assert _returned(home) == [] and broker.holding(ask_id=older.ask_id) and broker.holding(ask_id=newer.ask_id)


def test_the_oldest_allow_whose_prompt_still_shows_goes_back_once_no_newer_dialog_waits_unanswered(home):
    seq, (older, newer) = _two_dialogs(home)
    broker = get_ask_broker(db_uri=home.db_uri)
    broker.answer(ask_id=newer.ask_id, body={"decision": "allow_once"})
    sent = broker.answer(ask_id=older.ask_id, body={"decision": "allow_once"}).sent_at
    # Another hook of the user's holds the older call's prompt on screen after both allows.
    poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=4.9))
    assert _returned(home) == []
    poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=6))
    assert _returned(home) == [older.ask_id]
    returned, allowed = asks(home)
    assert (returned.answerable_in, ask_from_row(row=returned).terminal_reason) == (["tab"], "still_asks")
    assert (allowed.answerable_in, ask_from_row(row=allowed).terminal_reason) == (["inbox", "tab"], None)
    poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=11))
    assert _returned(home) == [older.ask_id]


def test_a_newer_allow_whose_prompt_still_shows_goes_back_once_the_older_tool_reported(home, tmp_path):
    """The older dialog's tool ran on its allow and reported, so its dialog is gone, though its ask stays open until
    Claude Code writes the result. The prompt that shows is the newer one's."""
    transcript = tmp_path / "projects" / "-test-project" / f"{CONVERSATION}.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text("")
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup", transcript_path=str(transcript))
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1", transcript_path=str(transcript))
    bash(3, home, seq, permissions, command="cat alpha/SKILL.md", transcript_path=str(transcript))
    bash(3.4, home, seq, permissions, command="cat beta/SKILL.md", transcript_path=str(transcript))
    older, newer = asks(home)
    broker = get_ask_broker(db_uri=home.db_uri)
    sent_older = broker.answer(ask_id=older.ask_id, body={"decision": "allow_once"}).sent_at
    # The report comes before the newer allow, so the agent hasn't moved on since that allow.
    report = (sent_older - START).total_seconds() + 0.001
    hook(home, seq, report, "PostToolUse", permissions=permissions,
         prompt_id="p1", tool_name="Bash", tool_use_id="t-alpha", tool_input={"command": "cat alpha/SKILL.md"},
         tool_response={"stdout": ""}, transcript_path=str(transcript))
    reported, waiting = asks(home)
    assert (reported.state, HookMatch.model_validate(reported.hook_match).reported_tool_id is not None) == ("open", True)
    sent = broker.answer(ask_id=newer.ask_id, body={"decision": "allow_once"}).sent_at
    assert sent > at(report)
    # Another hook of the user's holds the newer call's prompt on screen after its allow.
    poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=6))
    assert _returned(home) == [newer.ask_id]
    reported, returned = asks(home)
    assert (returned.answerable_in, ask_from_row(row=returned).terminal_reason) == (["tab"], "still_asks")
    assert (reported.answerable_in, ask_from_row(row=reported).terminal_reason) == (["inbox", "tab"], None)


def test_a_hook_since_the_allow_keeps_its_inbox(home, monkeypatch):
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1")
    bash(3, home, seq, permissions)
    first, = asks(home)
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=first.ask_id, body={"decision": "allow_once"}).sent_at
    # Another tool finished after the allow, so the prompt that shows is not this one.
    hook(home, seq, (sent - START).total_seconds() + 1, "PostToolUse", prompt_id="p1", tool_name="Read",
         tool_use_id="t9", tool_input={"file_path": "README.md"}, tool_response={"content": ""})
    poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=6))
    allowed, = asks(home)
    assert (allowed.state, allowed.answerable_in, ask_from_row(row=allowed).terminal_reason) == ("open", ["inbox", "tab"], None)


def test_a_relaunch_after_an_allow_went_back_keeps_the_inbox_for_the_tool(home, tmp_path):
    held = HeldAllow(home, tmp_path)
    held.returned()
    record_exit(db_uri=home.db_uri, session_id=SESSION, expected_seq=held.seq, exited=HostedTabExit(quitting=True, pid=PID))
    # Only the prompt that showed went to the Terminal, so the relaunch's requests of the same tool keep the Inbox.
    second = launch(home, launched_at=at(100))
    permissions = ClaudePermissions(home.db_uri)
    hook(home, second, 101, "SessionStart", source="resume")
    hook(home, second, 102, "UserPromptSubmit", prompt="Again", prompt_id="p2")
    bash(103, home, second, permissions, prompt="p2", command="make lint")
    *_, again = asks(home)
    assert (again.answerable_in, ask_from_row(row=again).terminal_reason) == (["inbox", "tab"], None)


async def test_the_sidecar_start_marks_a_running_tab_unwatched_since_its_launch(home, boot, monkeypatch):
    """Through the server's own lifespan, whose start writes each running tab's gap."""
    from cowork import server

    launch(home)
    app, _order, _probe = boot()
    monkeypatch.setattr(server, "run_dev_setup", lambda: home.db_uri)
    before = datetime.now(UTC)
    async with server.lifespan(app):
        after = datetime.now(UTC)
        gaps = [(source, events.AdapterDegradedData.model_validate(data))
                for kind, source, data in stored(home) if kind == "adapter.degraded"]
    (source, gap), = gaps
    assert (source, gap.reason, gap.watch_level, gap.gap[0]) == ("sidecar", "sidecar_restarted", "agent_list", START)
    assert before <= gap.gap[1] <= after
    row = projection(home)
    assert (row.watch_level, row.watch_cause) == ("agent_list", "sidecar_restarted")


@contextmanager
def _launch_turns(home, seq: int) -> Iterator[tuple[LaunchTurns, dict[int, Place]]]:
    """The tray's replay of the launch, and where each hook prompt sits, for one read."""
    with read_transaction(db_uri=home.db_uri) as db:
        launch_row = db.get(FactoryEventRow, seq)
        prompts = {row.data["turn_index"]: Place(at=row.at, seq=row.seq) for row in db.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.started", FactoryEventRow.source == "hook", FactoryEventRow.session_id == SESSION,
        )).all()}
        yield LaunchTurns(session=db, launch=launch_row), prompts


def test_a_late_users_esc_after_the_lists_end_still_puts_the_prompt_back_for_the_tray(home):
    """The list ended the turn on two idle rows before Claude Code's Interrupt
    landed. The tray still reads that Interrupt as the user's own stop before
    a tool step, while the writer stays as the list left it."""
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Refactor", prompt_id="p1")
    poll(home, seq, 3, "busy")
    poll(home, seq, 3.5, "idle")
    poll(home, seq, 5, "idle")
    assert [(source, data["turn_index"]) for kind, source, data in stored(home) if kind == "turn.ended"] == [
        ("agent_view", 1),
    ]
    hook(home, seq, 6, "Interrupt", prompt_id="p1", reason="stop", source="user", via="terminal")
    ended = [(source, data["turn_index"], data.get("historical"), data.get("user_stop"))
             for kind, source, data in stored(home) if kind == "turn.ended"]
    assert ended == [("agent_view", 1, None, None), ("hook", 1, True, True)]
    with _launch_turns(home, seq) as (turns, prompts):
        assert turns.restores(turn_index=1, prompt=prompts[1])
    assert projection(home).state == "idle"


def test_a_prompt_queued_under_a_turn_the_list_ended_drains_at_the_late_hook_end(home):
    """Claude Code submits the queue at the Esc. The tray reads the queued
    prompt's drain at the Interrupt that lands after the list's end."""
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Refactor", prompt_id="p1")
    hook(home, seq, 2.5, "UserPromptSubmit", prompt="Then lint", prompt_id="p1")
    poll(home, seq, 3, "busy")
    poll(home, seq, 3.5, "idle")
    poll(home, seq, 5, "idle")
    hook(home, seq, 6, "Interrupt", prompt_id="p1", reason="stop", source="user", via="terminal")
    with _launch_turns(home, seq) as (turns, _):
        assert turns.place(turn_index=2) == (True, at(6), None)


def _turn_ends(home) -> list[tuple[str, int, bool | None]]:
    return [(source, data["turn_index"], data.get("historical"))
            for kind, source, data in stored(home) if kind == "turn.ended"]


def test_a_stop_after_the_list_ended_a_turn_a_queued_prompt_skipped_still_drains_the_queue(home):
    """The queued prompt took the next turn index, so the list's busy row
    ended the running turn as skipped. Claude Code still drains the queue at
    that turn's Stop, so the tray keeps the Stop."""
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="first", prompt_id="p1")
    hook(home, seq, 4, "UserPromptSubmit", prompt="queued", prompt_id="p1")
    poll(home, seq, 5, "busy")
    assert _turn_ends(home) == [("agent_view", 1, None)]
    hook(home, seq, 8, "Stop", prompt_id="p1", last_assistant_message="done")
    assert _turn_ends(home) == [("agent_view", 1, None), ("hook", 1, True)]
    with _launch_turns(home, seq) as (turns, _):
        assert turns.place(turn_index=2) == (True, at(8), None)


def test_a_drained_turns_own_late_stop_after_the_lists_end_ends_it_for_the_tray(home):
    """The list's idle rows ended the drained turn before its Stop landed.
    The tray still ends the drained turn at that Stop, so the writer's next
    prompt is not queued under it."""
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="first", prompt_id="p1")
    hook(home, seq, 2.5, "UserPromptSubmit", prompt="queued", prompt_id="p1")
    hook(home, seq, 4, "Stop", prompt_id="p1", last_assistant_message="first done")
    hook(home, seq, 5, "PostToolUse", prompt_id="d1", tool_name="Read", tool_input={"file_path": "a.md"},
         tool_use_id="t1", tool_response="x")
    poll(home, seq, 7, "idle")
    poll(home, seq, 9.5, "idle")
    assert _turn_ends(home)[-1] == ("agent_view", 2, None)
    hook(home, seq, 10, "Stop", prompt_id="d1", last_assistant_message="queued done")
    assert _turn_ends(home)[-1] == ("hook", 2, True)
    hook(home, seq, 12, "UserPromptSubmit", prompt="next", prompt_id="p3")
    with _launch_turns(home, seq) as (turns, _):
        assert not turns.is_open(turn_index=2)
        assert turns.place(turn_index=3).queued is False


def _quit(home, seq: int) -> list[str]:
    record_exit(db_uri=home.db_uri, session_id=SESSION, expected_seq=seq,
                exited=HostedTabExit(quitting=True, pid=PID, exit_code=0))
    return [kind for kind, source, _ in stored(home) if source == "launcher"]


@pytest.mark.parametrize("interrupt", [False, True])
def test_a_quit_after_the_list_ended_the_writers_turn_interrupts_nothing(home, interrupt):
    """An Esc fired no Stop, and the list's idle rows ended the turn. The
    Interrupt hook that lands after that, when Claude Code has one, is
    stored historical beside the list's end. The writer was idle at the
    quit either way."""
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Refactor", prompt_id="p1")
    poll(home, seq, 3, "busy")
    poll(home, seq, 3.5, "idle")
    poll(home, seq, 6, "idle")
    if interrupt:
        hook(home, seq, 7, "Interrupt", prompt_id="p1", reason="stop", source="user", via="terminal")
        assert _turn_ends(home) == [("agent_view", 1, None), ("hook", 1, True)]
    assert projection(home).state == "idle"
    assert "interrupted" not in _quit(home, seq)


def test_a_late_stop_after_the_lists_end_with_nothing_queued_stores_no_second_end(home):
    """Only an end the tray reads is kept: a Stop that drains nothing and is no user's stop keeps its receipt."""
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Refactor", prompt_id="p1")
    poll(home, seq, 3, "busy")
    poll(home, seq, 3.5, "idle")
    poll(home, seq, 5, "idle")
    hook(home, seq, 6, "Stop", prompt_id="p1", last_assistant_message="late")
    assert [(source, data["turn_index"]) for kind, source, data in stored(home) if kind == "turn.ended"] == [
        ("agent_view", 1),
    ]


#: Claude Code 2.1.355's header for a claude.ai connector's write tool, as desktop main reads it off the screen.
DOCS_CREATE = AgentViewScreen(dialog="permission", tool="Claude Docs — Create doc, tab, or comment")


def _hooked(home, *, harness_version: str = VERSION, transcript: Path | None = None) -> tuple[int, ClaudePermissions]:
    """A hooked agent in its first turn. With ``transcript``, its hooks name the writer's session file there, which the
    hook adapter notes for the polls (``claude_agent_view.note_transcript``)."""
    seq = launch(home, harness_version=harness_version)
    permissions = ClaudePermissions(home.db_uri)
    named = {"transcript_path": str(transcript), "permissions": permissions} if transcript is not None else {}
    hook(home, seq, 1, "SessionStart", source="startup", **named)
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1", **named)
    return seq, permissions


def _write_calls(path: Path, *calls: tuple[float, str], sidechain: bool = False) -> None:
    """Claude Code's lines for the model's Bash calls, each made at its time with its tool_use id and none run yet, in
    the writer's session file or, with ``sidechain``, in a subagent's own file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({
        "type": "assistant", "timestamp": _stamp(at(seconds)), "sessionId": CONVERSATION, "isSidechain": sidechain,
        "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": use_id, "name": "Bash", "input": {"command": f"make {use_id}"}},
        ]},
    }) + "\n" for seconds, use_id in calls), encoding="utf-8")


def _subagent_file(transcript: Path, agent: dict) -> Path:
    """The subagent's own file beside the conversation's (``<session id>/subagents/agent-<agent id>.jsonl``), where
    Claude Code writes its calls."""
    return transcript.with_suffix("") / "subagents" / f"agent-{agent['agent_id']}.jsonl"


def _open_beside(home, other: str) -> str:
    """Open an ask of another kind that holds no dialog on the agent's screen, as its own path opens it."""
    broker = get_ask_broker(db_uri=home.db_uri)
    common = dict(session_id=SESSION, work_item_id="item", harness="claude_code", opened_at=at(3))
    if other == "sign_off":
        ask = Ask(ask_id="beside", kind="sign_off", summary="Build is done", answerable_in=["inbox"], **common)
        broker.open(ask=ask, user_id="owner", project_id="project", source="mcp")
        return ask.ask_id
    ask = Ask(ask_id="beside", kind="reaches_people", summary="Update ENG-12", answerable_in=["inbox", "tab"],
              grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_update"), linear_write=LinearUpdateCard(
                  team="ENG", issue="ENG-12", changes=[LinearTextChange(label="status", before="Todo", after="Done")]),
              **common)
    broker.open(ask=ask, user_id="owner", project_id="project", source="mcp",
                tool_name="mcp__cowork__linear_issue_update")
    # The card its hook opened waits for the tab's prompt until a call takes it over; the call's own card holds none.
    hooked = other == "linear_prompt"
    with write_transaction(db_uri=home.db_uri) as db:
        db.get(AskRow, ask.ask_id).linear_binding = LinearBinding(
            fingerprint="request", connection="tracker", team="ENG", launch=1, hook=hooked,
            call_id=None if hooked else "call-1", priority=2,
        ).model_dump(mode="json")
    return ask.ask_id


@pytest.mark.parametrize(("other", "opens"), [("sign_off", True), ("linear_call", True), ("linear_prompt", False)])
def test_a_wait_beside_an_ask_that_holds_no_dialog_gets_its_own_terminal_card(home, other, opens):
    """A submitted sign-off or a Linear card its tool call holds shows nothing on the agent's screen, so a dialog no
    hook reported gets its own card. A Linear card whose hook waits for the tab's prompt is that prompt."""
    seq, _ = _hooked(home)
    beside = _open_beside(home, other)
    poll(home, seq, 5, "waiting", "permission prompt")
    poll(home, seq, 10, "waiting", "permission prompt")
    cards = [(ask.source, ask.kind, ask.summary, ask.answerable_in) for ask in asks(home) if ask.ask_id != beside]
    assert cards == ([("agent_view", "permission", "Permission", ["tab"])] if opens else [])


@pytest.mark.parametrize("polls", [(2, 4), (6, 11)])
def test_an_allow_whose_tool_already_reported_holds_no_dialog(home, tmp_path, polls):
    """Claude Code wrote the hook's allow and ran the tool, and the record of its result is still to come, so the ask
    stays open. A permission prompt on the list after that is a new dialog, which gets its own card."""
    held = HeldAllow(home, tmp_path)
    _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=0.1))
    held.ran(1)
    assert held.row().state == "open"
    for seconds in polls:
        held.poll(seconds, "waiting", "permission prompt")
    card, = [ask for ask in asks(home) if ask.ask_id != held.ask_id]
    assert (card.source, card.kind, card.answerable_in, card.state) == ("agent_view", "permission", ["tab"], "open")


@pytest.mark.parametrize("reported", [False, True])
def test_a_reminder_after_the_allowed_tool_reported_opens_a_card_for_the_dialog_it_reminds_of(home, tmp_path, reported):
    """The allow's ask stays open until Claude Code records the tool's result, and the reminder names no tool. Before
    the tool reports, the reminder says the allow's prompt still shows. After it, the dialog on screen is another one,
    which no hook reported."""
    held = HeldAllow(home, tmp_path)
    _write_bash_call(held.transcript, decided=held.sent + timedelta(seconds=0.1))
    if reported:
        held.ran(1)
    held.reminder(3)
    assert (HookMatch.model_validate(held.row().hook_match).reminded_at is None) is reported
    others = [(ask.source, ask.kind, ask.summary, ask.answerable_in) for ask in asks(home) if ask.ask_id != held.ask_id]
    assert others == ([("hook", "permission", "Permission", ["tab"])] if reported else [])


def test_a_sent_allow_counts_as_the_prompt_until_it_settles_and_once_it_went_back(home, tmp_path):
    """Another hook can hold an allowed prompt on screen. Within ``ALLOW_SETTLE`` of the send it may still be the
    allow's prompt, and after it the allow went back to the Terminal (``_still_asks``), so no second card opens."""
    held = HeldAllow(home, tmp_path)
    held.poll(1, "waiting", "permission prompt")
    held.poll(3, "waiting", "permission prompt")
    assert [ask.ask_id for ask in asks(home)] == [held.ask_id]
    held.poll(6, "waiting", "permission prompt")
    assert _seen(held.row())[-1] == "still_asks"
    held.poll(11, "waiting", "permission prompt")
    assert [ask.ask_id for ask in asks(home)] == [held.ask_id]


def test_a_dialog_after_an_inbox_deny_with_a_note_gets_its_own_card(home):
    """Claude Code takes a hook's deny at once, so the agent that goes on with the note asks again in a new dialog."""
    seq, permissions = _hooked(home)
    bash(3, home, seq, permissions)
    denied, = asks(home)
    deny = {"decision": "deny", "note": "Not that"}
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=denied.ask_id, body=deny).sent_at
    for seconds in (1, 3):
        poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=seconds))
    card, = [ask for ask in asks(home) if ask.ask_id != denied.ask_id]
    assert (card.source, card.kind, card.answerable_in) == ("agent_view", "permission", ["tab"])


@pytest.mark.parametrize("status", [None, "busy"])
def test_a_permission_dialog_on_screen_opens_a_card_naming_its_tool_and_settles_when_it_goes(home, status):
    """Desktop main reads a connector's permission dialog off the tab's screen while the agent list shows no row, as
    when ``claude agents --json`` fails, or a row that doesn't wait. Two polls give the dialog's hook its time, and the
    card stays while the screen shows the dialog, until the dialog's tool reports and the screen shows it no
    longer."""
    seq, _ = _hooked(home)
    poll(home, seq, 5, status, screen=DOCS_CREATE)
    assert asks(home) == []
    for seconds in (10, 15, 20):
        poll(home, seq, seconds, status, screen=DOCS_CREATE)
    card, = asks(home)
    assert (card.source, card.kind, card.summary, card.answerable_in, card.grant, card.state) == (
        "agent_view", "permission", "Permission: Claude Docs — Create doc, tab, or comment", ["tab"], None, "open",
    )
    assert projection(home).state == "needs_you"
    _tool_reports(home, seq, 24)
    # One poll that reads no dialog leaves the card open, since a new reading counts once it shows on two polls.
    poll(home, seq, 25, status)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    poll(home, seq, 30, status)
    closed, = asks(home)
    assert (closed.ask_id, closed.state, closed.answered_in, closed.answered_at) == (
        card.ask_id, "answered_in_tab", "tab", at(30),
    )


@pytest.mark.parametrize("status", [None, "busy"])
def test_a_screen_read_that_shows_no_dialog_once_keeps_the_dialogs_one_card(home, status):
    """A dialog that reads again on the next poll keeps the card it had, and no second card opens for it."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=DOCS_CREATE)
    card, = asks(home)
    for seconds, screen in ((15, None), (20, DOCS_CREATE), (25, DOCS_CREATE), (30, None), (35, DOCS_CREATE)):
        poll(home, seq, seconds, status, screen=screen)
        assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")], seconds


def test_a_dialog_factory_cant_read_opens_a_card_for_the_terminal_while_the_row_waits_for_the_user(home):
    """An MCP server's form or a question that no hook reported reads ``unreadable``, and the row waits for input."""
    seq, _ = _hooked(home)
    poll(home, seq, 5, "busy", screen=AgentViewScreen(dialog="unreadable"))
    poll(home, seq, 10, "waiting", "input needed", screen=AgentViewScreen(dialog="unreadable"))
    card, = asks(home)
    assert (card.source, card.kind, card.summary, card.answerable_in, card.questions) == (
        "agent_view", "question", "input needed", ["tab"], [],
    )


def test_the_screens_tool_names_the_card_a_waiting_row_opens(home):
    seq, _ = _hooked(home)
    poll(home, seq, 5, "waiting", "permission prompt", screen=DOCS_CREATE)
    poll(home, seq, 10, "waiting", "permission prompt", screen=DOCS_CREATE)
    card, = asks(home)
    assert (card.kind, card.summary) == ("permission", "Permission: Claude Docs — Create doc, tab, or comment")


@pytest.mark.parametrize("status", [None, "waiting"])
def test_a_dialog_whose_hook_opened_its_ask_gets_no_second_card(home, status):
    seq, permissions = _hooked(home)
    hook(home, seq, 3, "PermissionRequest", permissions=permissions, prompt_id="p1",
         tool_name="mcp__claude_ai_Claude_Docs__create", tool_input={"object": "file", "payload": {"title": "probe"}},
         permission_suggestions=[{"type": "addRules", "rules": [{"toolName": "mcp__claude_ai_Claude_Docs__create"}],
                                  "behavior": "allow", "destination": "localSettings"}])
    for seconds in (5, 10, 15):
        poll(home, seq, seconds, status, "permission prompt" if status else None, screen=DOCS_CREATE)
    ask, = asks(home)
    assert (ask.source, ask.summary, ask.answerable_in) == (
        "hook", "mcp__claude_ai_Claude_Docs__create", ["inbox", "tab"],
    )
    # The hook holds its ask, and the dialog's own hooks settle it, so the screen closes none of it.
    for seconds in (20, 25):
        poll(home, seq, seconds, status, "permission prompt" if status else None)
    assert [(ask.source, ask.state) for ask in asks(home)] == [("hook", "open")]


def test_another_dialog_on_screen_closes_the_last_ones_card_and_opens_its_own(home):
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, screen=DOCS_CREATE)
    first, = asks(home)
    bash_screen = AgentViewScreen(dialog="permission", tool="Bash")
    poll(home, seq, 15, screen=bash_screen)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(first.ask_id, "open")]
    poll(home, seq, 20, screen=bash_screen)
    assert [(ask.summary, ask.state) for ask in asks(home)] == [
        ("Permission: Claude Docs — Create doc, tab, or comment", "answered_in_tab"), ("Permission: Bash", "open"),
    ]


def test_a_waiting_row_keeps_the_card_when_the_screen_reads_no_dialog(home):
    """The row still says the agent waits."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=DOCS_CREATE)
    for seconds in (15, 20):
        poll(home, seq, seconds, "waiting", "permission prompt")
    card, = asks(home)
    assert card.state == "open"


def test_the_screen_of_a_process_that_sent_no_hook_and_was_never_listed_opens_nothing(home):
    """Its folder-trust prompt or first-run setup, which ``session.trust_pending`` stands for."""
    seq = launch(home)
    for seconds in (12, 17, 22):
        poll(home, seq, seconds, screen=AgentViewScreen(dialog="unreadable"))
    assert asks(home) == []
    assert kinds(home) == [("session.trust_pending", "agent_view")]


def test_a_linear_prompt_on_screen_opens_no_card_of_the_lists(home):
    seq, _ = _hooked(home)
    beside = _open_beside(home, "linear_prompt")
    for seconds in (5, 10):
        poll(home, seq, seconds, screen=AgentViewScreen(dialog="permission", tool="cowork — linear_issue_update"))
    assert [ask.ask_id for ask in asks(home)] == [beside]


def test_the_lists_card_stays_when_the_screen_starts_showing_its_dialog(home):
    seq, _ = _hooked(home)
    poll(home, seq, 5, "waiting", "permission prompt")
    poll(home, seq, 10, "waiting", "permission prompt")
    card, = asks(home)
    # The list fails from here on, and the screen shows the same dialog.
    for seconds in (15, 20):
        poll(home, seq, seconds, screen=DOCS_CREATE)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


def test_a_process_the_list_showed_gets_the_screens_card_with_no_hook(home):
    """Its hooks never came, and the list shows it no longer, as when ``claude agents --json`` starts failing."""
    seq = launch(home)
    poll(home, seq, 12, "busy")
    for seconds in (17, 22):
        poll(home, seq, seconds, screen=DOCS_CREATE)
    card, = asks(home)
    assert (card.source, card.summary) == ("agent_view", "Permission: Claude Docs — Create doc, tab, or comment")


def test_the_lists_card_stays_while_the_screen_shows_its_dialog_after_the_row_moves_on(home):
    """The row can read busy before the screen's dialog goes, so the card stays until the screen shows it no longer."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=DOCS_CREATE)
    card, = asks(home)
    poll(home, seq, 15, "busy", screen=DOCS_CREATE)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    poll(home, seq, 20, "busy")
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    poll(home, seq, 25, "busy")
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


def _tool_reports(home, seq: int, seconds: float, *, tool: str = "mcp__claude_ai_Claude_Docs__create",
                  permissions: ClaudePermissions | None = None, use_id: str = "toolu_reported", **agent) -> None:
    """The writer's tool reports, as once the Terminal answered its dialog; with ``agent``, a subagent's."""
    hook(home, seq, seconds, "PostToolUse", permissions=permissions, prompt_id="p1", tool_name=tool,
         tool_use_id=use_id, tool_input={}, tool_response={}, **agent)


def _reminder(home, seq: int, seconds: float, permissions: ClaudePermissions, **agent) -> None:
    """Claude Code's reminder of the dialog on screen; with ``agent``, a subagent's."""
    hook(home, seq, seconds, "Notification", permissions=permissions, prompt_id="p1",
         notification_type="permission_prompt", message="Claude needs your permission",
         started_at=at(seconds).isoformat(), **agent)


@pytest.mark.parametrize("status", [None, "busy"])
def test_a_reminder_after_the_screens_card_keeps_its_tool_and_the_screen_still_settles_it(home, status):
    """A connector's PermissionRequest that never arrived leaves the screen's card and Claude Code's reminder of the
    dialog, which names no tool. The reminder takes the card over, and the card keeps the screen's tool and closes once
    the dialog's tool reported and the screen shows the dialog no longer."""
    seq, permissions = _hooked(home)
    for seconds in (4, 5):
        poll(home, seq, seconds, status, screen=DOCS_CREATE)
    card, = asks(home)
    _reminder(home, seq, 6, permissions)
    adopted, = asks(home)
    assert (adopted.ask_id, adopted.source, adopted.summary, adopted.state) == (
        card.ask_id, "hook", "Permission: Claude Docs — Create doc, tab, or comment", "open",
    )
    _tool_reports(home, seq, 8)
    for seconds in (10, 15):
        poll(home, seq, seconds, status)
    closed, = asks(home)
    assert (closed.ask_id, closed.state, closed.answered_at) == (card.ask_id, "answered_in_tab", at(15))


@pytest.mark.parametrize("status", [None, "busy"])
def test_the_screen_names_the_tool_on_a_card_the_reminder_opened_first_and_settles_it(home, monkeypatch, status):
    """The reminder comes about 6 s after the dialog opens, which can be before the screen shows the dialog on two
    polls. The card is named once, so later polls ask the window for no reload."""
    reloads: list[str] = []
    monkeypatch.setattr(StreamNotifier, "publish_state_change", lambda self: reloads.append("reload"))
    seq, permissions = _hooked(home)
    _reminder(home, seq, 6, permissions)
    card, = asks(home)
    assert (card.source, card.summary) == ("hook", "Permission")
    poll(home, seq, 6.5, status, unread=True)
    poll(home, seq, 7, status, screen=DOCS_CREATE)
    assert asks(home)[0].summary == "Permission"
    reloads.clear()
    poll(home, seq, 12, status, screen=DOCS_CREATE)
    named, = asks(home)
    assert (named.ask_id, named.summary, named.state) == (
        card.ask_id, "Permission: Claude Docs — Create doc, tab, or comment", "open",
    )
    assert reloads == ["reload"]
    poll(home, seq, 13, status, screen=DOCS_CREATE)
    assert reloads == ["reload"]
    _tool_reports(home, seq, 16)
    for seconds in (17, 22):
        poll(home, seq, seconds, status)
    closed, = asks(home)
    assert (closed.ask_id, closed.state, closed.answered_at) == (card.ask_id, "answered_in_tab", at(22))


@pytest.mark.parametrize("screen", [
    AgentViewScreen(dialog="permission"), AgentViewScreen(dialog="unreadable", tool="Bash"),
])
def test_a_dialog_on_screen_with_no_permissions_tool_leaves_the_reminders_card_as_it_is(home, screen):
    seq, permissions = _hooked(home)
    _reminder(home, seq, 6, permissions)
    for seconds in (7, 12):
        poll(home, seq, seconds, screen=screen)
    card, = asks(home)
    assert (card.summary, card.state) == ("Permission", "open")


def test_a_dialog_the_screen_showed_on_one_poll_only_settles_no_card(home):
    """The first poll after a sidecar start, or after the dialog opened, holds no reading yet."""
    seq, permissions = _hooked(home)
    _reminder(home, seq, 6, permissions)
    card, = asks(home)
    for seconds, screen in ((7, DOCS_CREATE), (12, None), (17, None)):
        poll(home, seq, seconds, screen=screen)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


def test_the_screen_neither_names_nor_settles_a_pane_teammates_card(home):
    """A teammate in its own pane asks through ``worker_permission_prompt``, and its dialog's own hooks and Claude
    Code's idle reminder settle its card."""
    seq, permissions = _hooked(home)
    hook(home, seq, 6, "Notification", permissions=permissions, notification_type="worker_permission_prompt",
         message="tester needs permission for Bash", started_at=at(6).isoformat())
    card, = asks(home)
    for seconds, screen in ((7, DOCS_CREATE), (12, DOCS_CREATE), (17, None), (22, None)):
        poll(home, seq, seconds, screen=screen)
    assert [(ask.ask_id, ask.summary, ask.state) for ask in asks(home)] == [(card.ask_id, "Permission", "open")]


def test_a_subagents_reminder_beside_the_writers_unanswered_ask_is_of_that_ask(home):
    """A reminder that names an agent skips only another agent's answered card, so the writer's dialog on screen keeps
    its one card."""
    seq, permissions = _hooked(home)
    bash(3, home, seq, permissions)
    hook(home, seq, 9, "Notification", permissions=permissions, prompt_id="p1", notification_type="permission_prompt",
         message="Claude needs your permission", agent_id="subagent-1", agent_type="Explore")
    assert [ask.summary for ask in asks(home)] == ["Bash"]


def test_a_reminder_takes_the_screens_card_for_a_dialog_it_couldnt_read_as_a_permission(home):
    seq, permissions = _hooked(home)
    for seconds in (4, 5):
        poll(home, seq, seconds, screen=AgentViewScreen(dialog="unreadable"))
    _reminder(home, seq, 6, permissions)
    card, = asks(home)
    assert (card.source, card.kind, card.summary) == ("hook", "permission", "Permission")


def test_the_reminders_card_stays_while_the_screen_shows_its_dialog_after_the_row_moves_on(home):
    seq, permissions = _hooked(home)
    _reminder(home, seq, 6, permissions)
    card, = asks(home)
    for seconds in (7, 12):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=DOCS_CREATE)
    poll(home, seq, 17, "busy", screen=DOCS_CREATE)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    for seconds in (22, 27):
        poll(home, seq, seconds, "busy")
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


def test_another_dialog_held_on_screen_closes_the_last_ones_card_while_the_row_waits(home):
    """Claude Code shows the next prompt as the Terminal answers one, and the row waits for a permission prompt all
    along."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=DOCS_CREATE)
    first, = asks(home)
    bash_screen = AgentViewScreen(dialog="permission", tool="Bash")
    for seconds in (15, 20):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=bash_screen)
    assert [(ask.ask_id == first.ask_id, ask.summary, ask.state) for ask in asks(home)] == [
        (True, "Permission: Claude Docs — Create doc, tab, or comment", "answered_in_tab"),
        (False, "Permission: Bash", "open"),
    ]


def test_a_subagents_allow_and_the_reminder_that_races_it_leave_no_card_once_its_tool_reports(home, tmp_path):
    """Claude Code 2.1.348 waits for every PermissionRequest hook before it applies an answer, so a subagent's allow
    can still show when its reminder, which names no agent, fires after the send. The reminder opens no card, and the
    tool's report leaves none open."""
    transcript = _transcript_path(tmp_path)
    subagent = {"agent_id": "subagent-1", "agent_type": "Explore", "transcript_path": str(transcript)}
    seq, permissions = _hooked(home)
    bash(3, home, seq, permissions, **subagent)
    allowed, = asks(home)
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=allowed.ask_id, body={"decision": "allow_once"}).sent_at
    later = (sent - START).total_seconds()
    _reminder(home, seq, later + 3, permissions)
    assert [ask.ask_id for ask in asks(home)] == [allowed.ask_id]
    _write_bash_call(transcript, decided=sent + timedelta(seconds=0.1))
    hook(home, seq, later + 4, "PostToolUse", permissions=permissions, prompt_id="p1", tool_name="Bash",
         tool_input={"command": "make test"}, tool_use_id="toolu_1", tool_response={"stdout": "ok"}, **subagent)
    assert [ask for ask in asks(home) if ask.state == "open"] == []


def test_a_reminder_of_an_allow_that_went_back_opens_no_card_beside_another_dialogs_ask(home, tmp_path):
    """The allow's prompt still shows after it went back to the Terminal, even while another dialog's card is open
    too, such as an MCP server's form, which the reminder doesn't name."""
    held = HeldAllow(home, tmp_path)
    _write_bash_call(held.transcript)
    held.returned()
    held.hook(held.later(5.5), "Elicitation", prompt_id="p1", mcp_server_name="fixture", message="Pick a target",
              requested_schema={"type": "object"})
    assert _seen(held.row())[-1] == "still_asks"
    other, = [ask.ask_id for ask in asks(home) if ask.ask_id != held.ask_id]
    held.reminder(6)
    assert sorted(ask.ask_id for ask in asks(home)) == sorted([held.ask_id, other])


def _dialog_drops(caplog) -> list[tuple[str, str, str]]:
    return [(record.event, record.hook_event_name, record.reason) for record in caplog.records
            if record.levelno == logging.WARNING and getattr(record, "event", None) == "claude_dialog_dropped"
            and record.session_id == SESSION]


def test_a_dialog_hook_the_sidecar_drops_logs_why(home, caplog):
    seq, _ = _hooked(home)
    with caplog.at_level(logging.WARNING):
        # A hook of an earlier launch's capability, and a later Stop of it, which carries no dialog.
        bash(3, home, seq - 1, ClaudePermissions(home.db_uri))
        hook(home, seq - 1, 4, "Stop", prompt_id="p1", last_assistant_message="done")
    assert asks(home) == []
    assert _dialog_drops(caplog) == [("claude_dialog_dropped", "PermissionRequest", "not_latest_launch")]


def test_a_dialog_of_a_launch_with_no_work_item_logs_why_it_opens_no_ask(home, caplog):
    from tests.factory.claude_hook_driver import launch as driver_launch

    agent = driver_launch(db_uri=home.db_uri, session_id=SESSION, at=START, flow_agent="build", work_item_id=None,
                          harness_version=VERSION, name="build-1")
    with caplog.at_level(logging.WARNING):
        agent.send(received_at=at(1), fields={"session_id": CONVERSATION, "hook_event_name": "SessionStart",
                                              "source": "startup"})
        agent.send(received_at=at(3), fields={"session_id": CONVERSATION, "hook_event_name": "PermissionRequest",
                                              "prompt_id": "p1", "tool_name": "Bash", "tool_input": {"command": "ls"}})
    assert asks(home) == []
    assert _dialog_drops(caplog) == [("claude_dialog_dropped", "PermissionRequest", "no_work_item")]


def test_a_refused_opening_logs_why(home, caplog):
    seq = launch(home)
    with caplog.at_level(logging.WARNING, logger="cowork.factory.ask_broker"):
        refused = get_ask_broker(db_uri=home.db_uri).open(
            ask=Ask(ask_id="late", kind="permission", summary="Permission", session_id=SESSION, work_item_id="item",
                    harness="claude_code", opened_at=at(3), answerable_in=["tab"]),
            user_id="owner", project_id="project", source="agent_view", launch_seq=seq + 1,
        )
    assert refused is None and asks(home) == []
    logged, = [record for record in caplog.records if record.name == "cowork.factory.ask_broker"]
    assert (logged.levelno, logged.event, logged.session_id, logged.source, logged.kind, logged.reason) == (
        logging.WARNING, "ask_opening_refused", SESSION, "agent_view", "permission", "not_current_launch_or_turn",
    )


BASH_SCREEN = AgentViewScreen(dialog="permission", tool="Bash")
#: A Bash dialog whose header is off the top of the screen, as recording r04 draws a tall Bash dialog at 100x24, or cut
#: before " · from", as a window narrower than the header draws it: desktop main posts no agent and the header as not
#: shown, and for the cut header no tool either, since " Bash command · fr…" is no title it knows.
TALL_BASH = AgentViewScreen(dialog="permission", tool="Bash", header_shown=False)
CUT_HEADER = AgentViewScreen(dialog="permission", tool=None, header_shown=False)

#: Claude Code 2.1.355's header for the claude-artifacts publish tool, and the same label a narrow window cut.
ARTIFACTS_PUBLISH = AgentViewScreen(dialog="permission", tool="claude-artifacts — publish_version")
ARTIFACTS_CUT = AgentViewScreen(dialog="permission", tool="claude-artifacts — publish_ver…")


@pytest.mark.parametrize("body", [{"decision": "allow_once"}, {"decision": "deny", "note": "Not that"}])
@pytest.mark.parametrize("status", [None, "busy"])
def test_an_inbox_answer_another_hook_holds_on_screen_keeps_its_one_card(home, tmp_path, status, body):
    """Another PermissionRequest hook of the user's holds the prompt on screen after the Inbox's allow or deny, so
    the session file holds no decision yet and the screen still shows the answered ask's dialog. Claude Code's
    reminder of it and the screen's reading on two polls open no second card, however long the hold lasts, while the
    agent list lags or fails."""
    transcript = _transcript_path(tmp_path)
    _write_bash_call(transcript)
    seq, permissions = _hooked(home)
    bash(3, home, seq, permissions, transcript_path=str(transcript))
    answered, = asks(home)
    poll(home, seq, 4, status, screen=BASH_SCREEN)
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=answered.ask_id, body=body).sent_at
    later = (sent - START).total_seconds()
    for seconds in (2, 7, 12, 17, 22):
        poll(home, seq, 0, status, polled_at=sent + timedelta(seconds=seconds), screen=BASH_SCREEN)
        if seconds == 2:
            hook(home, seq, later + 4, "Notification", permissions=permissions, prompt_id="p1",
                 notification_type="permission_prompt", message="Claude needs your permission",
                 transcript_path=str(transcript), started_at=(sent + timedelta(seconds=4)).isoformat())
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(answered.ask_id, "open")]


def test_a_dialog_after_an_inbox_deny_that_the_screen_saw_go_gets_its_own_card(home):
    """A read that finds no dialog after the send says Claude Code took the answer, so the same tool's next dialog,
    whose hook never came, is a new one."""
    seq, permissions = _hooked(home)
    bash(3, home, seq, permissions)
    denied, = asks(home)
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=denied.ask_id, body={"decision": "deny", "note": "No"}).sent_at
    for seconds, screen in ((2, None), (7, BASH_SCREEN), (12, BASH_SCREEN)):
        poll(home, seq, 0, "busy", polled_at=sent + timedelta(seconds=seconds), screen=screen)
    card, = [ask for ask in asks(home) if ask.ask_id != denied.ask_id]
    assert (card.source, card.summary, card.state) == ("agent_view", "Permission: Bash", "open")


@pytest.mark.parametrize("status", [None, "busy"])
def test_a_failed_screen_read_leaves_the_key_out_and_keeps_the_last_reading(home, status):
    """Desktop main leaves ``screen`` out when its read fails, so two failed reads in a row neither close the dialog's
    card nor open a second one."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=DOCS_CREATE)
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, unread=True)
        assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")], seconds
    for seconds in (30, 35):
        poll(home, seq, seconds, status, screen=DOCS_CREATE)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    # A read that finds no dialog on two polls in a row, once the dialog's tool reported, still settles it.
    _tool_reports(home, seq, 38)
    for seconds in (40, 45):
        poll(home, seq, seconds, status, screen=None)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


def test_a_poll_that_left_the_screen_out_confirms_no_new_reading(home):
    """A failed read keeps the last reading but is no second reading of it, so one read and a failed one open no
    card."""
    seq, _ = _hooked(home)
    poll(home, seq, 5, screen=DOCS_CREATE)
    poll(home, seq, 10, unread=True)
    assert asks(home) == []
    poll(home, seq, 15, screen=DOCS_CREATE)
    card, = asks(home)
    assert card.summary == "Permission: Claude Docs — Create doc, tab, or comment"


@pytest.mark.parametrize("reread", [
    AgentViewScreen(dialog="unreadable"), AgentViewScreen(dialog="permission"), ARTIFACTS_CUT,
], ids=["unreadable", "no_label", "cut_label"])
@pytest.mark.parametrize("status", [None, "busy", "waiting"])
def test_a_redraw_or_a_cut_label_mid_wait_keeps_the_dialogs_one_card(home, status, reread):
    """A redraw can read the dialog as unreadable, a read can miss its label, and a narrow window cuts it, on two
    polls in a row. None of them says the dialog changed."""
    seq, _ = _hooked(home)
    waiting_for = "permission prompt" if status == "waiting" else None
    for seconds in (5, 10):
        poll(home, seq, seconds, status, waiting_for, screen=ARTIFACTS_PUBLISH)
    card, = asks(home)
    for seconds, screen in ((15, reread), (20, reread), (25, ARTIFACTS_PUBLISH), (30, ARTIFACTS_PUBLISH)):
        poll(home, seq, seconds, status, waiting_for, screen=screen)
        assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")], seconds
    assert asks(home)[0].summary == "Permission: claude-artifacts — publish_version"


def test_a_cut_label_on_the_screens_first_polls_names_the_card_and_the_full_one_keeps_it(home):
    seq, _ = _hooked(home)
    for seconds, screen in ((5, ARTIFACTS_CUT), (10, ARTIFACTS_CUT), (15, ARTIFACTS_PUBLISH), (20, ARTIFACTS_PUBLISH)):
        poll(home, seq, seconds, screen=screen)
    card, = asks(home)
    assert (card.summary, card.state) == ("Permission: claude-artifacts — publish_ver…", "open")


@pytest.mark.parametrize(("dialog", "status", "waiting_for", "screen"), [
    ("bash", "busy", None, BASH_SCREEN),
    ("bash", "waiting", "permission prompt", BASH_SCREEN),
    ("elicitation", "waiting", "input needed", AgentViewScreen(dialog="unreadable")),
])
def test_a_dialogs_late_hook_takes_over_the_screens_card(home, dialog, status, waiting_for, screen):
    """The dialog opened before the poll at 10, and its hook's shim started only at 16, after the screen opened its
    card at 15. The screen still shows a dialog the hook's can be, so the hook takes the card over, and nothing records
    a Terminal answer."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, "busy", screen=None)
    for seconds in (10, 15):
        poll(home, seq, seconds, status, waiting_for, screen=screen)
    card, = asks(home)
    if dialog == "bash":
        bash(16, home, seq, permissions, started_at=at(16).isoformat())
    else:
        hook(home, seq, 16, "Elicitation", permissions=permissions, prompt_id="p1", mcp_server_name="probe-srv",
             message="Pick a deploy target", requested_schema={"type": "object"}, started_at=at(16).isoformat())
    adopted, = asks(home)
    assert (adopted.ask_id, adopted.source, adopted.state) == (card.ask_id, "hook", "open")
    assert [kind for kind, _ in kinds(home) if kind.startswith("ask.")] == ["ask.opened"]


def test_a_late_hook_whose_dialog_the_screen_saw_go_opens_its_own_ask(home):
    """The screen read no dialog after the card opened, so the card showed an earlier dialog that Claude Code has
    moved on from, and it closes as answered in the Terminal."""
    seq, permissions = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "busy", screen=DOCS_CREATE)
    card, = asks(home)
    poll(home, seq, 15, "busy", screen=None)
    bash(16, home, seq, permissions, started_at=at(16).isoformat())
    assert [(ask.ask_id == card.ask_id, ask.source, ask.state) for ask in asks(home)] == [
        (True, "agent_view", "answered_in_tab"), (False, "hook", "open"),
    ]


@pytest.mark.parametrize(("status", "waiting_for", "opens"), [
    (None, None, False), ("idle", None, False), ("busy", None, False), ("waiting", "dialog open", False),
    ("waiting", "input needed", True), ("waiting", "permission prompt", True),
])
def test_an_unreadable_screen_opens_a_card_only_while_the_row_waits_for_the_user(home, status, waiting_for, opens):
    """A slash command's panel or Claude Code's effort nudge over an agent that asks nothing reads ``unreadable``
    too. Claude Code 2.1.355 lists the agent idle or busy, or waiting for ``dialog open`` while a panel shows."""
    seq, _ = _hooked(home)
    for seconds in (5, 10, 15):
        poll(home, seq, seconds, status, waiting_for, screen=AgentViewScreen(dialog="unreadable"))
    assert [ask.source for ask in asks(home)] == (["agent_view"] if opens else [])


def test_a_row_waiting_on_a_slash_commands_panel_opens_no_card(home):
    """Claude Code 2.1.355 lists the agent waiting for ``dialog open`` only while a panel the user opened shows."""
    seq, _ = _hooked(home)
    for seconds in (5, 10, 15):
        poll(home, seq, seconds, "waiting", "dialog open")
    assert asks(home) == []


@pytest.mark.parametrize("status", ["idle", "busy"])
def test_a_folder_trust_prompt_the_list_shows_opens_no_card(home, status):
    """A process that sent no hook waits on its folder-trust prompt, which desktop main reads as no agent dialog or as
    ``unreadable``, while the list shows the process idle or busy."""
    seq = launch(home)
    for seconds in (12, 17, 22, 27, 32):
        poll(home, seq, seconds, status, screen=AgentViewScreen(dialog="unreadable"))
    assert asks(home) == []


def _subagents_edit(home, seq: int, permissions: ClaudePermissions, seconds: float, *,
                    tool: str = "Edit", tool_input: dict | None = None) -> None:
    hook(home, seq, seconds, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name=tool,
         tool_input=tool_input or {"file_path": "/probe/notes.md", "old_string": "draft", "new_string": "final"},
         agent_id="subagent-1", agent_type="Explore")


@pytest.mark.parametrize("status", [None, "busy", "waiting"])
def test_the_writers_dialog_in_front_of_a_subagents_queued_ask_gets_its_own_card(home, status):
    """The writer's Bash dialog, whose hook never came, shows while a subagent's Edit asks and waits behind it. The
    screen names Bash, which the subagent's ask can't be, so that ask doesn't stand for the dialog on screen."""
    seq, permissions = _hooked(home)
    _subagents_edit(home, seq, permissions, 4)
    waiting_for = "permission prompt" if status == "waiting" else None
    for seconds in (5, 10):
        poll(home, seq, seconds, status, waiting_for, screen=BASH_SCREEN)
    subagents, card = asks(home)
    assert (subagents.source, subagents.state) == ("hook", "open")
    assert (card.source, card.summary, card.state) == ("agent_view", "Permission: Bash", "open")


def test_the_writers_reminder_in_front_of_a_subagents_queued_ask_opens_its_own_card(home):
    """The writer's reminder names no agent, and the screen's last reading names Bash, which the subagent's queued
    Edit ask can't be, so the reminder is of a dialog no hook reported."""
    seq, permissions = _hooked(home)
    _subagents_edit(home, seq, permissions, 4)
    poll(home, seq, 5, "busy", screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    subagents, card = asks(home)
    assert (subagents.summary, subagents.state) == ("Edit", "open")
    assert (card.source, card.kind, card.state) == ("hook", "permission", "open")
    poll(home, seq, 10, "busy", screen=BASH_SCREEN)
    assert [ask.summary for ask in asks(home)] == ["Edit", "Permission: Bash"]


def test_an_mcp_title_on_screen_stays_the_subagents_mcp_ask(home):
    """A connector's title can't be matched to its tool's name reliably, so the subagent's MCP ask can be the dialog
    the screen shows."""
    seq, permissions = _hooked(home)
    _subagents_edit(home, seq, permissions, 4, tool="mcp__claude_ai_Claude_Docs__create",
                    tool_input={"object": "file", "payload": {"title": "probe"}})
    for seconds in (5, 10, 15):
        poll(home, seq, seconds, "busy", screen=DOCS_CREATE)
    assert [ask.source for ask in asks(home)] == ["hook"]


@pytest.mark.parametrize(("label", "tool", "can_be"), [
    ("Bash", "Bash", True), ("Edit", "Bash", False), ("Write", "Bash", False), ("WebFetch", "WebFetch", True),
    ("NotebookEdit", "NotebookEdit", True), ("Edit", "Write", False), ("Write", "Edit", False),
    ("Edit", "MultiEdit", False), ("Write", "Write", True),
    ("Bash", "mcp__claude_ai_Claude_Docs__create", False),
    ("Claude Docs — Create doc, tab, or comment", "Bash", False),
    ("Claude Docs — Create doc, tab, or comment", "mcp__claude_ai_Claude_Docs__create", True),
    ("Claude Docs — Create doc, tab, or comment", "mcp__probe-srv__lookup", False),
    ("Claude Docs — Create doc, tab, or comment", "mcp__claude_ai_Linear__create_issue", False),
    ("Linear — Create issue", "mcp__claude_ai_Linear__create_issue", True),
    ("Linear — Create…", "mcp__claude_ai_Linear__create_comment", True),
    ("probe-srv — lookup", "mcp__probe-srv__lookup", True),
    ("probe-srv — lookup", "mcp__claude-artifacts__publish_version", False),
    ("claude-artifacts — publish_version", "mcp__claude-artifacts__publish_version", True),
    ("Claude Do…", "mcp__claude_ai_Linear__create_issue", False),
    ("Claude Do…", "mcp__claude_ai_Claude_Docs__create", True),
    ("claude-art…", "mcp__claude-artifacts__publish_version", True),
    ("Linear Workspa…", "mcp__claude_ai_Linear__create_issue", False),
    ("Bas…", "Bash", True), ("Bas…", "Edit", False),
    ("Web Sea…", "WebSearch", True), ("Web Sea…", "WebFetch", False),
    ("claude-art", "Bash", True),
])
def test_a_screen_label_rules_out_only_a_tool_it_clearly_is_not(label, tool, can_be):
    assert claude_agent_view.label_can_be(label, tool) is can_be


QUESTION_INPUT = {"questions": [{"question": "Which parser?", "options": [{"label": "streaming"}]}]}


@pytest.mark.parametrize("screen", [AgentViewScreen(dialog="unreadable"), AgentViewScreen(dialog="permission")],
                         ids=["unreadable", "no_label"])
@pytest.mark.parametrize(("tool", "tool_input", "waiting_for"), [
    ("AskUserQuestion", QUESTION_INPUT, "input needed"),
    ("ExitPlanMode", {"plan": "# Plan\n\n1. Split the parser."}, "permission prompt"),
])
def test_a_question_or_plan_whose_hook_fired_keeps_its_one_card_on_screen(home, tool, tool_input, waiting_for, screen):
    """AskUserQuestion's and ExitPlanMode's dialogs read ``unreadable``, or a permission dialog with no label, and the
    row waits. The hook's own ask is the dialog on screen, before and after the Inbox's answer is sent."""
    seq, permissions = _hooked(home)
    hook(home, seq, 3, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name=tool,
         tool_input=tool_input)
    for seconds in (5, 10, 15):
        poll(home, seq, seconds, "waiting", waiting_for, screen=screen)
    ask, = asks(home)
    assert (ask.source, ask.state) == ("hook", "open")


def test_a_relaunch_does_not_carry_the_held_screen_over(home):
    """The new launch's first poll is its first reading, so the same dialog opens no card until a second poll reads
    it, and the hook's view of the screen is the new launch's alone."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "busy", screen=BASH_SCREEN)
    first, = asks(home)
    assert claude_agent_view.screen_seen(db_uri=home.db_uri, session_id=SESSION, launch_seq=seq).held == BASH_SCREEN
    relaunched = launch(home, launched_at=at(12))
    assert claude_agent_view.screen_seen(db_uri=home.db_uri, session_id=SESSION, launch_seq=relaunched) is None
    poll(home, relaunched, 15, "busy", screen=BASH_SCREEN, spawned_at=at(12))
    seen = claude_agent_view.screen_seen(db_uri=home.db_uri, session_id=SESSION, launch_seq=relaunched)
    assert (seen.latest, seen.held) == (BASH_SCREEN, None)
    assert [ask.ask_id for ask in asks(home) if ask.state == "open" and ask.ask_id != first.ask_id] == []


def test_two_sessions_in_one_poll_get_a_card_only_for_the_one_whose_dialog_shows(home):
    seq, _ = _hooked(home)
    other = "agent-list-session-b"
    other_seq = launch(home, session_id=other)
    for seconds in (5, 10, 15):
        observe_agent_view(db_uri=home.db_uri, now=at(seconds), poll=AgentViewPoll(polled_at=at(seconds), sessions=[
            AgentViewSession(session_id=SESSION, launch_seq=seq, pid=PID, spawned_at=START,
                             row=AgentViewRow(status="busy"), screen=BASH_SCREEN),
            AgentViewSession(session_id=other, launch_seq=other_seq, pid=PID, spawned_at=START,
                             row=AgentViewRow(status="busy"), screen=None),
        ]))
    assert [(ask.session_id, ask.summary) for ask in asks(home)] == [(SESSION, "Permission: Bash")]


def test_a_card_the_row_opened_for_the_next_dialog_stays_when_the_screen_moves_to_it(home):
    """The Terminal answers the writer's Bash prompt, and the next dialog shows. The waiting row opens the list's card
    for it at the first poll that reads it, so the screen's move to that dialog on the next poll leaves the card."""
    seq, permissions = _hooked(home)
    bash(3, home, seq, permissions)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=BASH_SCREEN)
    edit_screen = AgentViewScreen(dialog="permission", tool="Edit")
    poll(home, seq, 15, "waiting", "permission prompt", screen=edit_screen)
    hook(home, seq, 15.5, "PostToolUse", permissions=permissions, prompt_id="p1", tool_name="Bash", tool_use_id="t1",
         tool_input={"command": "make test"}, tool_response={"stdout": ""})
    for seconds in (20, 25):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=edit_screen)
    writers, card = asks(home)
    assert writers.state == "answered_in_tab"
    assert (card.source, card.summary, card.state) == ("agent_view", "Permission: Edit", "open")


#: Claude Code 2.1.355, which applies the first answer to a permission prompt at once.
CURRENT = "2.1.355"
WRITE_SCREEN = AgentViewScreen(dialog="permission", tool="Write")
UNREADABLE = AgentViewScreen(dialog="unreadable")


def _denied_with_a_note(home, *, harness_version: str = VERSION) -> tuple[int, AskRow, datetime]:
    """The Inbox denies the writer's Bash prompt with a note, so the agent goes on, and nothing settles the deny."""
    seq, permissions = _hooked(home, harness_version=harness_version)
    bash(3, home, seq, permissions)
    denied, = asks(home)
    poll(home, seq, 4, "waiting", "permission prompt", screen=BASH_SCREEN)
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=denied.ask_id, body={"decision": "deny", "note": "No"}).sent_at
    return seq, denied, sent


@pytest.mark.parametrize(("status", "waiting_for"), [("busy", None), ("waiting", "permission prompt")])
def test_on_a_release_that_applies_the_first_answer_a_sent_deny_holds_no_later_dialog(home, status, waiting_for):
    """Claude Code 2.1.350 and later apply the Inbox's deny at once, so no other hook holds its prompt, and the same
    tool's next dialog, whose hook never came, gets its own card though no poll read the screen clear between."""
    seq, denied, sent = _denied_with_a_note(home, harness_version=CURRENT)
    for seconds in (4, 9, 14):
        poll(home, seq, 0, status, waiting_for, polled_at=sent + timedelta(seconds=seconds), screen=BASH_SCREEN)
    card, = [ask for ask in asks(home) if ask.ask_id != denied.ask_id]
    assert (card.source, card.summary, card.state) == ("agent_view", "Permission: Bash", "open")


def test_a_held_deny_stops_counting_once_the_newest_reading_is_another_kind_of_dialog(home):
    """The held reading of the denied Bash prompt doesn't keep the deny on screen: a form whose Elicitation never
    came reads ``unreadable``, which the Bash ask can't be."""
    seq, denied, sent = _denied_with_a_note(home)
    for seconds in (4, 9, 14):
        poll(home, seq, 0, "waiting", "input needed", polled_at=sent + timedelta(seconds=seconds), screen=UNREADABLE)
    card, = [ask for ask in asks(home) if ask.ask_id != denied.ask_id]
    assert (card.source, card.kind, card.state) == ("agent_view", "question", "open")


def test_a_held_deny_needs_a_reading_taken_after_the_send(home):
    """Reads that fail after the send keep a reading from before it, which says nothing of the answered prompt, so
    the waiting row's card opens."""
    seq, denied, sent = _denied_with_a_note(home)
    for seconds in (4, 9, 14):
        poll(home, seq, 0, "busy" if seconds == 4 else "waiting", "permission prompt",
             polled_at=sent + timedelta(seconds=seconds), unread=True)
    card, = [ask for ask in asks(home) if ask.ask_id != denied.ask_id]
    assert (card.source, card.state) == ("agent_view", "open")


@pytest.mark.parametrize("between", [False, True], ids=["straight", "busy_between"])
def test_a_form_after_a_permission_dialog_the_terminal_answered_gets_its_own_card(home, between):
    """The list's card stands for a Bash dialog no hook reported. The Terminal answers it, and a form whose hook never
    came follows: the screen reads ``unreadable`` and the row waits for "input needed", which no permission dialog
    does, so the Bash card closes as answered in the Terminal and a question card opens."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=BASH_SCREEN)
    bash_card, = asks(home)
    if between:
        poll(home, seq, 12, "busy", screen=UNREADABLE)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, "waiting", "input needed", screen=UNREADABLE)
    closed, card = asks(home)
    assert (closed.ask_id, closed.summary, closed.state) == (bash_card.ask_id, "Permission: Bash", "answered_in_tab")
    assert (card.source, card.kind, card.summary, card.state) == ("agent_view", "question", "input needed", "open")


def test_a_permission_dialog_after_a_form_the_terminal_answered_gets_its_own_card(home):
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "input needed", screen=UNREADABLE)
    form_card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=BASH_SCREEN)
    closed, card = asks(home)
    assert (closed.ask_id, closed.kind, closed.state) == (form_card.ask_id, "question", "answered_in_tab")
    assert (card.source, card.summary, card.state) == ("agent_view", "Permission: Bash", "open")


@pytest.mark.parametrize("late", ["bash", "elicitation"])
def test_a_late_hook_of_another_dialog_than_the_screens_card_opens_its_own_ask(home, late):
    """The list's card stands for a hookless dialog the Terminal answers, and the next dialog's hook comes after a poll
    read that dialog. The held reading names the card's dialog, which the hook's can't be, so the card closes as
    answered in the Terminal and the hook opens its own ask."""
    seq, permissions = _hooked(home)
    first = WRITE_SCREEN if late == "bash" else BASH_SCREEN
    for seconds in (5, 10):
        poll(home, seq, seconds, "busy", screen=first)
    card, = asks(home)
    if late == "bash":
        poll(home, seq, 15, "busy", screen=BASH_SCREEN)
        bash(16, home, seq, permissions, started_at=at(14).isoformat())
    else:
        for seconds in (15, 20):
            poll(home, seq, seconds, "busy", screen=UNREADABLE)
        hook(home, seq, 21, "Elicitation", permissions=permissions, prompt_id="p1", mcp_server_name="probe-srv",
             message="Pick", requested_schema={"type": "object"}, started_at=at(21).isoformat())
    assert [(ask.ask_id == card.ask_id, ask.source, ask.state) for ask in asks(home)] == [
        (True, "agent_view", "answered_in_tab"), (False, "hook", "open"),
    ]


@pytest.mark.parametrize(("status", "waiting_for"), [("busy", None), ("waiting", "permission prompt")])
def test_a_write_over_a_file_the_screen_labels_write_keeps_its_one_card(home, status, waiting_for):
    """Claude Code 2.1.355 draws a Write over an existing file under "Overwrite file" with "Do you want to overwrite
    …?", which desktop main labels ``Write``, so the hook's own ask stays the one card."""
    seq, permissions = _hooked(home)
    hook(home, seq, 3, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name="Write",
         tool_input={"file_path": "/test/project/existing.txt", "content": "x"})
    poll(home, seq, 5, status, waiting_for, screen=WRITE_SCREEN)
    _reminder(home, seq, 9, permissions)
    for seconds in (10, 15):
        poll(home, seq, seconds, status, waiting_for, screen=WRITE_SCREEN)
    ask, = asks(home)
    assert (ask.source, ask.summary, ask.state) == ("hook", "Write", "open")


@pytest.mark.parametrize(("queued", "label"), [("Write", "Edit"), ("Edit", "Write")])
def test_an_edit_label_and_a_write_ask_name_two_dialogs(home, queued, label):
    """A subagent's request queued behind the writer's dialog doesn't stand for it when the screen's label names the
    other file tool, so the writer's dialog gets the list's card."""
    seq, permissions = _hooked(home)
    file_input = ({"file_path": "/probe/notes.md", "content": "final"} if queued == "Write"
                  else {"file_path": "/probe/notes.md", "old_string": "draft", "new_string": "final"})
    _subagents_edit(home, seq, permissions, 4, tool=queued, tool_input=file_input)
    for seconds in (5, 10):
        poll(home, seq, seconds, "busy", screen=AgentViewScreen(dialog="permission", tool=label))
    assert [(ask.source, ask.summary, ask.state) for ask in asks(home)] == [
        ("hook", queued, "open"), ("agent_view", f"Permission: {label}", "open"),
    ]


def test_a_reading_kept_through_failed_reads_never_rules_out_a_later_ask(home):
    """The list's card stands for a hookless Write dialog that the Terminal answers, and the writer's Bash hook comes
    next. The reads after it fail, so the newest reading, from before the Bash ask opened, still names Write. It says
    nothing of the Bash ask, so Claude Code's reminder of the Bash dialog opens no second card."""
    seq, permissions = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=WRITE_SCREEN)
    bash(12, home, seq, permissions, started_at=at(11.9).isoformat())
    poll(home, seq, 15, "waiting", "permission prompt", unread=True)
    _reminder(home, seq, 18, permissions)
    poll(home, seq, 20, "waiting", "permission prompt", unread=True)
    for seconds in (25, 30):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=BASH_SCREEN)
    assert [(ask.source, ask.summary, ask.state) for ask in asks(home)] == [
        ("agent_view", "Permission: Write", "answered_in_tab"), ("hook", "Bash", "open"),
    ]


def test_two_connector_dialogs_whose_titles_start_alike_get_a_card_each(home):
    """Neither label ends with Claude Code's cut mark, so "Linear — Create issue comment" names another tool than
    "Linear — Create issue"."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "busy", screen=AgentViewScreen(dialog="permission", tool="Linear — Create issue"))
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, "busy",
             screen=AgentViewScreen(dialog="permission", tool="Linear — Create issue comment"))
    assert [(ask.summary, ask.state) for ask in asks(home)] == [
        ("Permission: Linear — Create issue", "answered_in_tab"), ("Permission: Linear — Create issue comment", "open"),
    ]


@pytest.mark.parametrize(("one", "other", "same"), [
    ("claude-artifacts — publish_version", "claude-artifacts — publish_version", True),
    ("claude-artifacts — publish_ver…", "claude-artifacts — publish_version", True),
    ("claude-artifacts — publish_ver…", "claude-artifacts — publish_versi…", True),
    ("Linear — Create issue", "Linear — Create issue comment", False),
    ("Linear — Create…", "Linear — Create issue comment", True),
    ("Linear — Create issue…", "Linear — Create comment", False),
    ("Bash", None, True),
])
def test_only_a_cut_label_reads_as_the_same_dialog_as_a_longer_one(one, other, same):
    def reading(label: str | None) -> AgentViewScreen:
        return AgentViewScreen(dialog="permission", tool=label)
    assert claude_agent_view.same_dialog(reading(one), reading(other)) is same
    assert claude_agent_view.same_dialog(reading(other), reading(one)) is same


@pytest.mark.parametrize("second", ["Bash", "Linear — Create issue…"], ids=["same_tool", "cut_label"])
def test_a_row_that_works_with_no_dialog_between_two_waits_gives_the_second_dialog_its_own_card(home, second):
    """Dialog A shows, the Terminal answers it, the row works with no dialog on screen, and dialog B, of the same tool
    or with a label that can be A's cut short, shows next. The reading of no dialog under the working row releases
    the held reading at once, so A's card closes and B gets a card of its own."""
    first = "Bash" if second == "Bash" else "Linear — Create issue"
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "permission prompt",
             screen=AgentViewScreen(dialog="permission", tool=first))
    poll(home, seq, 15, "busy", screen=None)
    assert [(ask.summary, ask.state) for ask in asks(home)] == [(f"Permission: {first}", "answered_in_tab")]
    for seconds in (20, 25):
        poll(home, seq, seconds, "waiting", "permission prompt",
             screen=AgentViewScreen(dialog="permission", tool=second))
    assert [(ask.summary, ask.state) for ask in asks(home)] == [
        (f"Permission: {first}", "answered_in_tab"), (f"Permission: {second}", "open"),
    ]


def test_a_reading_of_no_dialog_under_a_waiting_row_still_needs_two_polls(home):
    """A waiting row says the agent still waits, so one reading of no dialog, as from a mirror desktop main lost for a
    moment, changes nothing held."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=BASH_SCREEN)
    poll(home, seq, 15, "waiting", "permission prompt", screen=None)
    poll(home, seq, 20, "waiting", "permission prompt", screen=BASH_SCREEN)
    assert [(ask.summary, ask.state) for ask in asks(home)] == [("Permission: Bash", "open")]


def test_a_lost_mirror_keeps_a_reminders_card_until_the_agent_moves_on(home):
    """Desktop main says it lost the tab's mirror (``screen_lost``) while the list fails, so its null screen says
    nothing of the dialog. The card Claude Code's reminder opened stays while the dialog's tool hasn't reported, and
    closes as answered in the Terminal once it has."""
    status = None
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20, 25, 30):
        poll(home, seq, seconds, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    _tool_reports(home, seq, 32, tool="Bash", permissions=permissions)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    poll(home, seq, 35, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


@pytest.mark.parametrize("status", ["busy", None])
def test_a_card_only_the_screen_opened_expires_once_the_screen_is_lost(home, status):
    """No hook and no reminder report the writer's Bash dialog, and the row lags or the list fails, so only the screen's
    readings at 5 and 10 open its card. Desktop main then loses the mirror (``screen_lost``). A lost screen says
    nothing of the dialog, and the base's rules open the list's card only for a waiting row, so nothing backs the card:
    it expires at once, neither answered in the Terminal nor left open for a tool that may never report."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    card, = asks(home)
    poll(home, seq, 15, status, lost=True)
    assert [(ask.ask_id, ask.source, ask.state, ask.closed_at) for ask in asks(home)] == [
        (card.ask_id, "agent_view", "expired", at(15)),
    ]


def test_a_card_a_waiting_row_showed_stays_for_the_row_once_the_screen_is_lost(home):
    """The screen opens the writer's Bash card at 10, a waiting row shows it at 15, and the screen is lost from 15 with
    the row still waiting. The row backs the card, so it stays, and the working row at 25 closes it as answered in the
    Terminal, as the base's rules do."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, "busy", screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20):
        poll(home, seq, seconds, "waiting", "permission prompt", lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    poll(home, seq, 25, "busy", lost=True)
    assert [(ask.ask_id, ask.state, ask.closed_at) for ask in asks(home)] == [(card.ask_id, "answered_in_tab", at(25))]


@pytest.mark.parametrize("opener", ["screen", "reminder"])
def test_another_tools_hook_leaves_the_card_the_screen_names_and_opens_its_own_ask(home, opener):
    """The screen names the writer's Bash dialog, which the list or Claude Code's reminder gave a card, when a
    subagent's Edit request comes and waits behind it. The screen's label rules the Edit out, so the card stays the
    writer's and the request opens its own ask."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, "busy", screen=BASH_SCREEN)
    if opener == "reminder":
        _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, "busy", screen=BASH_SCREEN)
    card, = asks(home)
    _subagents_edit(home, seq, permissions, 12)
    assert [(ask.ask_id == card.ask_id, ask.summary, ask.state) for ask in asks(home)] == [
        (True, "Permission: Bash", "open"), (False, "Edit", "open"),
    ]


def test_a_card_whose_screen_reads_time_out_after_the_terminal_answer_closes_as_the_row_moves_on(home):
    """The list's card stands for a hookless Bash dialog, the Terminal answers it, and the screen read of the next
    poll times out, so desktop main leaves ``screen`` out. The working row after the waiting one says the dialog is
    gone, so the card closes as answered in the Terminal at once, with no reading to confirm it."""
    seq, _ = _hooked(home, harness_version=CURRENT)
    for seconds in (5, 10):
        poll(home, seq, seconds, "waiting", "permission prompt", screen=BASH_SCREEN)
    poll(home, seq, 15, "busy", unread=True)
    assert [(ask.source, ask.summary, ask.state) for ask in asks(home)] == [
        ("agent_view", "Permission: Bash", "answered_in_tab"),
    ]


@pytest.mark.parametrize("status", ["busy", None])
def test_a_screen_card_whose_reads_time_out_after_its_tool_reported_closes_once_the_screen_is_unknown(home, status):
    """The row lags or the list fails, so only the screen opened the card, and every read after the Terminal's
    answer times out. One missed read keeps the reading; the second makes the screen unknown, and the dialog's
    reported tool closes the card as answered in the Terminal."""
    seq, permissions = _hooked(home, harness_version=CURRENT)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    _tool_reports(home, seq, 12, tool="Bash", permissions=permissions)
    poll(home, seq, 15, status, unread=True)
    assert [ask.state for ask in asks(home)] == ["open"]
    poll(home, seq, 20, status, unread=True)
    assert [(ask.source, ask.summary, ask.state) for ask in asks(home)] == [
        ("agent_view", "Permission: Bash", "answered_in_tab"),
    ]


@pytest.mark.parametrize("status", [None])
@pytest.mark.parametrize(("reporter", "tool", "screen"), [
    ("writer", "Read", BASH_SCREEN), ("subagent", "Read", BASH_SCREEN),
    ("subagent", "Bash", AgentViewScreen(dialog="permission", tool=None)),
], ids=["writer-read", "subagent-read", "subagent-bash-unlabeled"])
def test_a_lost_mirror_keeps_the_card_while_only_another_dialogs_tool_reports(home, status, reporter, tool, screen):
    """The mirror drops while a Bash dialog no hook named an agent for shows, and a tool the dialog can't be reports:
    a tool its label rules out, from the writer or a subagent running beside it, or a subagent's tool when no reading
    named the dialog's tool. The agent hasn't moved past the dialog, so the card stays until the dialog's own tool
    reports."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=screen)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=screen)
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, lost=True)
    agent = {"agent_id": "subagent-1", "agent_type": "Explore"} if reporter == "subagent" else {}
    _tool_reports(home, seq, 27, tool=tool, permissions=permissions, use_id="toolu_beside", **agent)
    poll(home, seq, 30, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    _tool_reports(home, seq, 32, tool="Bash", permissions=permissions)
    poll(home, seq, 35, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


WORKER3 = {"agent_id": "aworker3-e37b0309907d1c0e", "agent_type": "worker3"}
WORKER3_BASH = AgentViewScreen(dialog="permission", tool="Bash", agent="worker3")
SUBAGENT_A = {"agent_id": "a1d5b3f0c2e4a6b8", "agent_type": "general-purpose"}
SUBAGENT_B = {"agent_id": "b7c9e1a3d5f7b9c1", "agent_type": "general-purpose"}


@pytest.mark.parametrize("status", [None])
@pytest.mark.parametrize("opener", ["reminder"])
@pytest.mark.parametrize(("shown", "reporter", "closes"), [
    ("writer", "teammate", False), ("writer", "writer", True), ("teammate", "writer", False),
    ("teammate", "teammate", True),
], ids=["writers-dialog-teammates-report", "writers-dialog-writers-report", "teammates-dialog-writers-report",
        "teammates-dialog-teammates-report"])
def test_a_lost_mirror_card_closes_only_on_a_report_from_the_agent_the_screen_named(
        home, status, opener, shown, reporter, closes):
    """A Bash dialog shows, the list or Claude Code's reminder gives it a card that names no agent, and the mirror
    drops (``screen_lost``). The screen read the dialog's header first: with no agent for the writer's own dialog, or
    with "worker3" for a teammate's, as Claude Code 2.1.355 draws " Bash command · from the worker3 agent" (recordings
    r09 and m3). A Bash report then closes the card as answered in the Terminal only when it comes from that agent, so
    a teammate's Bash beside the writer's dialog leaves the writer's card open, and the writer's Bash beside the
    teammate's dialog leaves the teammate's card open."""
    seq, permissions = _hooked(home)
    screen = BASH_SCREEN if shown == "writer" else WORKER3_BASH
    poll(home, seq, 5, status, screen=screen)
    if opener == "reminder":
        _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=screen)
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, lost=True)
    agent = WORKER3 if reporter == "teammate" else {}
    _tool_reports(home, seq, 27, tool="Bash", permissions=permissions, use_id="toolu_beside", **agent)
    poll(home, seq, 30, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab" if closes else "open")]


@pytest.mark.parametrize("status", [None])
@pytest.mark.parametrize(("reporter", "closes"), [("writer", True), ("teammate", False)])
def test_a_lost_mirror_card_whose_agent_no_reading_named_keeps_the_hooks_rule(home, status, reporter, closes):
    """Claude Code's reminder opens a card while the screen reads only ``unreadable``, as a redraw draws it, and the
    mirror then drops. No permission reading named the dialog's agent or tool, so the card's hook decides, which named
    no agent: the writer's report closes the card as answered in the Terminal, and another agent's, which no label
    can tie to the dialog, leaves it open."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=AgentViewScreen(dialog="unreadable"))
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=AgentViewScreen(dialog="unreadable"))
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, lost=True)
    agent = WORKER3 if reporter == "teammate" else {}
    _tool_reports(home, seq, 27, tool="Bash", permissions=permissions, use_id="toolu_reported", **agent)
    poll(home, seq, 30, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab" if closes else "open")]


@pytest.mark.parametrize("status", [None])
@pytest.mark.parametrize("ends", ["stop", "esc"])
def test_a_lost_mirror_card_stays_until_the_turn_ends(home, status, ends):
    """The Terminal answers the dialog and its tool runs long, so no report comes, or the person rejects the dialog
    with Esc, which reports no tool, while the row lags or the list fails and desktop main has lost the mirror
    (``screen_lost``). A lost screen says nothing of the dialog, so the card stays for the 110 s the screen is lost,
    and closes as answered in the Terminal once the turn's Stop, or the Interrupt Claude Code fires for the Esc, ends
    the turn."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in range(15, 120, 5):
        poll(home, seq, seconds, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    if ends == "stop":
        hook(home, seq, 121, "Stop", permissions=permissions, prompt_id="p1", last_assistant_message="Done")
    else:
        hook(home, seq, 121, "Interrupt", permissions=permissions, prompt_id="p1", reason="permission_denied",
             source="user")
    poll(home, seq, 125, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


@pytest.mark.parametrize("status", ["busy", None])
def test_a_second_reminder_while_a_reminders_card_stays_open_opens_the_new_dialogs_card(home, status):
    """Claude Code reminds the user of the Bash dialog at 6, and the screen holds it while the row lags or the list
    fails. The Terminal answers it, the screen reads no dialog once, and the next Bash dialog shows from before 20, so
    the screen holds Bash throughout. Claude Code sends one reminder per dialog, so the reminder at 24 is the new
    dialog's: the first card closes as answered in the Terminal, and the new dialog gets its own card, named after
    the screen's reading at 20."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=BASH_SCREEN)
    first, = asks(home)
    poll(home, seq, 15, status, screen=None)
    poll(home, seq, 20, status, screen=BASH_SCREEN)
    _reminder(home, seq, 24, permissions)
    assert [(ask.ask_id == first.ask_id, ask.summary, ask.state, ask.closed_at) for ask in asks(home)] == [
        (True, "Permission: Bash", "answered_in_tab", at(24)), (False, "Permission: Bash", "open", None),
    ]


@pytest.mark.parametrize("status", [None, "waiting"])
def test_a_second_reminder_of_the_dialog_the_screen_still_holds_leaves_its_card(home, status):
    """Claude Code reminds the user of the Bash dialog at 12 and again at 40, and every poll between reads the same
    Bash dialog, with no read missed, no tool reported, the turn still open and no row that waits for nothing. Nothing
    says the dialog changed, so the second reminder is the same dialog's: the card stays open, and no other opens."""
    seq, permissions = _hooked(home)
    waiting_for = "permission prompt" if status == "waiting" else None
    for seconds in (5, 10):
        poll(home, seq, seconds, status, waiting_for, screen=BASH_SCREEN)
    _reminder(home, seq, 12, permissions)
    for seconds in range(15, 40, 5):
        poll(home, seq, seconds, status, waiting_for, screen=BASH_SCREEN)
    card, = asks(home)
    _reminder(home, seq, 40, permissions)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


@pytest.mark.parametrize("status", ["busy", None])
def test_a_reminder_after_the_reminded_dialogs_tool_reported_opens_the_next_dialogs_card(home, status):
    """Two Bash dialogs show back to back with their gap between two polls, so every poll reads Bash. The first
    dialog's tool reports after the Terminal's answer, so the reminder at 29 is the next dialog's: the first card
    closes as answered in the Terminal, and the new dialog gets its own card."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=BASH_SCREEN)
    _reminder(home, seq, 12, permissions)
    poll(home, seq, 15, status, screen=BASH_SCREEN)
    first, = asks(home)
    _tool_reports(home, seq, 19.5, tool="Bash", permissions=permissions)
    for seconds in (20, 25):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    _reminder(home, seq, 29, permissions)
    assert [(ask.ask_id == first.ask_id, ask.summary, ask.state, ask.closed_at) for ask in asks(home)] == [
        (True, "Permission: Bash", "answered_in_tab", at(29)), (False, "Permission: Bash", "open", None),
    ]


def test_a_reminder_relayed_again_leaves_the_reminders_card(home):
    """A reminder whose shim started with the card's own reminder is that reminder relayed again, so it is no new
    dialog: the card stays, and no other opens."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, "busy", screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    card, = asks(home)
    hook(home, seq, 20, "Notification", permissions=permissions, prompt_id="p1", notification_type="permission_prompt",
         message="Claude needs your permission", started_at=at(6).isoformat())
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


@pytest.mark.parametrize("first", [{}, SUBAGENT_A], ids=["writers_card", "subagents_card"])
def test_another_agents_reminder_opens_its_own_card_beside_the_reminders_card(home, tmp_path, first):
    """The writer's reminder, or subagent A's, opens a card for its Bash dialog, and every poll reads a Bash dialog
    with no read missed, no row and no tool report. Subagent B's reminder at 12 then names B's agent_id, and B's own
    file (``<session id>/subagents/agent-<agent id>.jsonl``) holds its Bash call with no result, so B waits on a
    dialog of its own. Claude Code shows one dialog at a time and reminds only of the one on screen, so B's dialog took
    the screen: the reminder never joins the card, which closes as answered in the Terminal, and B's dialog gets a card
    of its own."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript.with_suffix("") / "subagents" / f"agent-{SUBAGENT_B['agent_id']}.jsonl",
                 (11.9, "toolu_b"), sidechain=True)
    seq, permissions = _hooked(home)
    poll(home, seq, 5, None, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions, transcript_path=str(transcript), **first)
    card, = asks(home)
    poll(home, seq, 10, None, screen=BASH_SCREEN)
    _reminder(home, seq, 12, permissions, transcript_path=str(transcript), **SUBAGENT_B)
    assert [(ask.ask_id == card.ask_id, ask.state, ask.closed_at) for ask in asks(home)] == [
        (True, "answered_in_tab", at(12)), (False, "open", None),
    ]


@pytest.mark.parametrize("status", ["busy", None])
def test_a_second_reminder_after_a_row_that_waits_for_nothing_opens_the_next_dialogs_card(home, status):
    """Subagent A's Bash dialog shows from before 5 and its reminder, which names no agent as every reminder Claude
    Code 2.1.355 sends does, opens its card. The Terminal answers it at 19 and its command runs on, so no tool
    reports, and subagent B's Bash dialog of the same agent type shows from 19.2, so every poll reads the same Bash
    dialog. A busy row says the agent waits for nothing, which upstream's rule reads as the Terminal's answer of a
    dialog only a reminder reported, so B's reminder at 25.2 is of a new dialog: A's card closes as answered in the
    Terminal and B's dialog gets its own card. With no row, nothing tells B's reminder from A's sent again, so it joins
    A's card, as upstream's does."""
    seq, permissions = _hooked(home)
    general = AgentViewScreen(dialog="permission", tool="Bash", agent="general-purpose")
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=general)
    _reminder(home, seq, 12, permissions)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, screen=general)
    first, = asks(home)
    _reminder(home, seq, 25.2, permissions)
    expected = [(True, "answered_in_tab"), (False, "open")] if status == "busy" else [(True, "open")]
    assert [(ask.ask_id == first.ask_id, ask.state) for ask in asks(home)] == expected


@pytest.mark.parametrize("status", [None, "waiting"])
@pytest.mark.parametrize("reads", ["one_fails", "all_fail"])
def test_a_second_reminder_after_a_failed_read_joins_the_reminders_card(home, status, reads):
    """The writer's Bash dialog shows from before 5 to past 25, and only Claude Code's reminder, at 12, reports it. The
    screen read at 20 times out, or every read does, and a second reminder comes at 22: a teammate's, whose dialog
    queues behind the writer's and whose reminder names no agent (recording r09), or the same dialog's sent again.
    A missed read says nothing of the dialog, and nothing else says it went: no read found no dialog or another one,
    the row didn't move on, and no tool reported. So the reminder joins the card, which stays open, and no second
    card opens."""
    seq, permissions = _hooked(home)
    waiting_for = "permission prompt" if status == "waiting" else None

    def read(seconds: float) -> None:
        missed = reads == "all_fail" or seconds == 20
        poll(home, seq, seconds, status, waiting_for, **({"unread": True} if missed else {"screen": BASH_SCREEN}))

    for seconds in (5, 10):
        read(seconds)
    _reminder(home, seq, 12, permissions)
    for seconds in (15, 20):
        read(seconds)
    card, = asks(home)
    _reminder(home, seq, 22, permissions)
    read(25)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


@pytest.mark.parametrize("status", ["busy", None])
@pytest.mark.parametrize("opener", ["screen", "reminder"])
def test_a_card_closes_once_three_reads_find_no_dialog_though_no_tool_reports_and_the_turn_runs_on(
        home, status, opener):
    """The Terminal lets a Bash command through that never ends, as a dev server, so no tool reports and no Stop
    comes, while the row lags or the list fails. Desktop main still has the mirror, so its null screen with no
    ``screen_lost`` is a read that found no dialog: three of them in a row (``SCREEN_CLEARS_GONE``) say the dialog
    went, and the list's card closes as answered in the Terminal at the third, as does a reminder's card under a row
    that waits for nothing, which the base's rule closes at once. A reminder's card with no row waits for more reads
    than a view hides (``SCREEN_CLEARS_FOR_GOOD``), since the turn's end would close it, and closes at the fifth."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=BASH_SCREEN)
    if opener == "reminder":
        _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=BASH_SCREEN)
    card, = asks(home)
    closes = 35 if opener == "reminder" and status is None else 25
    for seconds in range(15, closes, 5):
        poll(home, seq, seconds, status, screen=None)
        assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    poll(home, seq, closes, status, screen=None)
    assert [(ask.ask_id, ask.state, ask.closed_at) for ask in asks(home)] == [
        (card.ask_id, "answered_in_tab", at(closes)),
    ]


@pytest.mark.parametrize("status", ["busy", None])
@pytest.mark.parametrize("opener", ["screen", "reminder"])
@pytest.mark.parametrize("hidden", [3, 4])
@pytest.mark.parametrize("screen", [BASH_SCREEN, TALL_BASH], ids=["header_shown", "header_off"])
def test_a_card_three_reads_closed_opens_again_once_its_dialog_shows_again(
        home, tmp_path, status, opener, hidden, screen):
    """The writer's Bash dialog shows from before 5 to past 45 while the row lags or the list fails, and its hooks name
    the writer's session file, which holds its call. Every reading draws its header, or none does, as recording r04
    draws the writer's tall Bash dialog at 100x24 (critic round 10, finding 2). A view over it that desktop main
    doesn't recognize hides it from
    three or four reads from 15, which find no dialog, so the third closes the list's card, or a reminder's card under
    the lagging row, as answered in the Terminal (``SCREEN_CLEARS_GONE``); a reminder's card with no row stays open for
    its hooks. The dialog then shows again with nothing that moved past it, no tool report, no turn end and no new call
    in the session file, so the same card opens again, with its first opened_at, and no second card opens. It closes
    for good once the dialog's tool reports."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_bash"))
    seq, permissions = _hooked(home, transcript=transcript)
    poll(home, seq, 5, status, screen=screen)
    if opener == "reminder":
        _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=screen)
    card, = asks(home)
    hidden_until = 15 + 5 * hidden
    for seconds in range(15, hidden_until, 5):
        poll(home, seq, seconds, status, screen=None)
    closes = not (opener == "reminder" and status is None)
    assert [(ask.ask_id, ask.state, ask.closed_at) for ask in asks(home)] == [
        (card.ask_id, "answered_in_tab", at(25)) if closes else (card.ask_id, "open", None),
    ]
    for seconds in (hidden_until, hidden_until + 5):
        poll(home, seq, seconds, status, screen=screen)
    assert [(ask.ask_id, ask.state, ask.opened_at) for ask in asks(home)] == [(card.ask_id, "open", card.opened_at)]
    _tool_reports(home, seq, hidden_until + 7, tool="Bash", permissions=permissions, use_id="toolu_bash")
    for seconds in (hidden_until + 10, hidden_until + 15):
        poll(home, seq, seconds, status, screen=None)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


@pytest.mark.parametrize("status", ["busy", None])
@pytest.mark.parametrize("moved", ["tool_reported", "other_dialog"])
def test_a_card_three_reads_closed_stays_closed_once_the_agent_moved_past_its_dialog(home, status, moved):
    """Three reads that find no dialog close the writer's Bash card as answered in the Terminal, as above. Then the
    dialog's tool reports, or the screen reads an Edit dialog, before a Bash dialog shows again, so that Bash dialog is
    the next one: the closed card stays closed, and the new dialog gets its own card."""
    seq, permissions = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, screen=None)
    if moved == "tool_reported":
        _tool_reports(home, seq, 27, tool="Bash", permissions=permissions)
    else:
        poll(home, seq, 27, status, screen=AgentViewScreen(dialog="permission", tool="Edit"))
    for seconds in (30, 35):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    states = [(ask.ask_id == card.ask_id, ask.summary, ask.state) for ask in asks(home) if ask.summary.endswith("Bash")]
    assert states == [(True, "Permission: Bash", "answered_in_tab"), (False, "Permission: Bash", "open")]


@pytest.mark.parametrize("status", ["busy", None])
def test_a_dialog_of_the_same_tool_after_the_reopen_polls_gets_its_own_card(home, status):
    """Three reads that find no dialog close the writer's Bash card at 25, as the Terminal let a command through that
    runs on, while the row lags or the list fails. The reads at 30 and 35 find no dialog either, and the agent's next
    Bash dialog shows from 40, as its retry after a No in the Terminal does. A view over a dialog hides it from four
    reads at most, so a dialog that shows three polls after the close (``SCREEN_REOPEN_POLLS``) is the next one: the
    closed card stays closed with its answer, and the new dialog gets its own card."""
    seq, _ = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20, 25, 30, 35):
        poll(home, seq, seconds, status, screen=None)
    for seconds in (40, 45):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    found = [(ask.ask_id == card.ask_id, ask.state, ask.closed_at) for ask in asks(home)]
    assert found == [(True, "answered_in_tab", at(25)), (False, "open", None)]


@pytest.mark.parametrize("status", ["busy", None])
def test_a_card_three_reads_closed_stays_closed_beside_the_hook_ask_of_the_dialog_that_shows(home, status):
    """Three reads that find no dialog close the writer's Bash card at 25, and the writer's next Bash dialog opens at
    27 with its PermissionRequest, whose ask stands for it. The screen reads a Bash dialog at 30, within
    ``SCREEN_REOPEN_POLLS`` of the close, but a card that opened since the close stands for the dialog that shows: the
    closed card stays closed, so the dialog has one card, the hook's."""
    seq, permissions = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, screen=None)
    bash(27, home, seq, permissions, command="make release")
    for seconds in (30, 35):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    found = [(ask.ask_id == card.ask_id, ask.source, ask.state) for ask in asks(home)]
    assert found == [(True, "agent_view", "answered_in_tab"), (False, "hook", "open")]


@pytest.mark.parametrize("status", ["busy", None, "waiting"])
def test_the_writers_tall_dialog_and_a_teammates_after_a_read_of_no_dialog_get_a_card_each(home, status):
    """The writer's tall Bash dialog shows until 19 with its header off the top of the screen all along, as recording
    r04 draws one at 100x24, so desktop main posts no agent and ``header_shown`` false; its reminder at 12 opens its
    card. The read at 20 finds no dialog, and worker3's short Bash dialog shows from 20.2 with its header drawing
    " Bash command · from the worker3 agent" (r09). A read of no dialog ends the headless run, so the named dialog is
    another one: the writer's card closes as answered in the Terminal, and the teammate's dialog gets its own card."""
    seq, permissions = _hooked(home)
    waiting_for = "permission prompt" if status == "waiting" else None
    headless = AgentViewScreen(dialog="permission", tool="Bash", header_shown=False)
    poll(home, seq, 5, status, waiting_for, screen=headless)
    poll(home, seq, 10, status, waiting_for, screen=headless)
    _reminder(home, seq, 12, permissions)
    poll(home, seq, 15, status, waiting_for, screen=headless)
    writers, = [ask.ask_id for ask in asks(home)]
    poll(home, seq, 20, "busy" if status else None, screen=None)
    for seconds in (25, 30, 35):
        poll(home, seq, seconds, status, waiting_for, screen=WORKER3_BASH)
    found = [(ask.ask_id == writers, ask.state) for ask in asks(home)]
    assert found == [(True, "answered_in_tab"), (False, "open")]


@pytest.mark.parametrize("status", ["busy", None, "waiting"])
def test_the_writers_dialog_after_a_teammates_of_the_same_tool_gets_its_own_card(home, status):
    """worker3's Bash dialog shows until 19 with its header drawing " Bash command · from the worker3 agent" (r09,
    m3), and the screen opens its card. The writer's own Bash dialog follows from 19.2, its header shown with no name,
    as the writer's dialog draws it. A reading whose header showed with no name is the writer's, so it is another
    dialog than the named one: the teammate's card closes as answered in the Terminal, and the writer's dialog gets
    its own card."""
    seq, _ = _hooked(home)
    waiting_for = "permission prompt" if status == "waiting" else None
    for seconds in (5, 10, 15):
        poll(home, seq, seconds, status, waiting_for, screen=WORKER3_BASH)
    teammates, = [ask.ask_id for ask in asks(home)]
    for seconds in (20, 25, 30):
        poll(home, seq, seconds, status, waiting_for, screen=BASH_SCREEN)
    found = [(ask.ask_id == teammates, ask.state) for ask in asks(home)]
    assert found == [(True, "answered_in_tab"), (False, "open")]


@pytest.mark.parametrize("status", ["busy", None, "waiting"])
@pytest.mark.parametrize("view", ["transcript_view", "unrecognized_view"])
@pytest.mark.parametrize("screen", [BASH_SCREEN, TALL_BASH], ids=["header_shown", "header_off"])
def test_a_reminder_sent_again_after_a_view_over_its_dialog_keeps_the_one_card(home, tmp_path, status, view, screen):
    """The writer's Bash dialog shows from before 5 to past 45, and only Claude Code's reminder, at 12, reports it.
    Every reading draws its header, or none does, as recording r04 draws the writer's tall Bash dialog at 100x24
    (critic round 10, finding 2). A
    view covers it for the reads at 20, 25 and 30: Claude Code's transcript view, which desktop main recognizes by its
    banner (recording r01-transcript-prose) and leaves out, or a view it doesn't recognize, whose reads find no
    dialog. The dialog draws again once the view closes, and Claude Code plausibly sends its reminder again 6 s after
    that draw, at 39; no recording holds a view over a pending dialog. Neither a lagging row's wait for nothing nor a
    read of no dialog under a waiting row, both before the dialog drew again, tells that reminder from a new dialog's,
    so it keeps the one card, open. The writer's session file holds no call since the dialog's, so the reading at 35
    is the dialog shown again (``ScreenSeen.reshown_at``), not the next one."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_bash"))
    seq, permissions = _hooked(home, transcript=transcript)
    waiting_for = "permission prompt" if status == "waiting" else None
    for seconds in (5, 10):
        poll(home, seq, seconds, status, waiting_for, screen=screen)
    _reminder(home, seq, 12, permissions)
    poll(home, seq, 15, status, waiting_for, screen=screen)
    card, = asks(home)
    for seconds in (20, 25, 30):
        covered = {"unread": True} if view == "transcript_view" else {"screen": None}
        poll(home, seq, seconds, status, waiting_for, **covered)
    poll(home, seq, 35, status, waiting_for, screen=screen)
    _reminder(home, seq, 39, permissions)
    for seconds in (40, 45):
        poll(home, seq, seconds, status, waiting_for, screen=screen)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


@pytest.mark.parametrize("status", ["busy", None, "waiting"])
def test_a_teammates_tall_dialog_after_the_writers_gets_one_card_from_its_first_headless_reading(home, status):
    """The writer's Bash dialog shows until 19 and its reminder at 12 opens its card; the screen reads it with its
    header shown and no agent, as the writer's own dialog draws it. A teammate's tall Bash dialog follows from 19.2 with
    its header off the top of the screen, so desktop main posts no agent and ``header_shown`` false at 20 and 25, and
    from 30 the header shows " Bash command · from the worker3 agent". The teammate's reminder comes at 25.2 and names
    no agent (recording r09). A reading with the header off can't tell the teammate's dialog from the writer's, so
    the reading that names worker3 says another dialog showed from the first headless reading, at 20: the writer's
    card closes as answered in the Terminal, and the teammate's dialog keeps the one card its reminder opened."""
    seq, permissions = _hooked(home)
    waiting_for = "permission prompt" if status == "waiting" else None
    headless = AgentViewScreen(dialog="permission", tool="Bash", header_shown=False)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, waiting_for, screen=BASH_SCREEN)
    _reminder(home, seq, 12, permissions)
    poll(home, seq, 15, status, waiting_for, screen=BASH_SCREEN)
    writers, = [ask.ask_id for ask in asks(home)]
    for seconds in (20, 25):
        poll(home, seq, seconds, status, waiting_for, screen=headless)
    _reminder(home, seq, 25.2, permissions)
    for seconds in (30, 35, 40):
        poll(home, seq, seconds, status, waiting_for, screen=WORKER3_BASH)
    found = [(ask.ask_id == writers, ask.state) for ask in asks(home)]
    assert found == [(True, "answered_in_tab"), (False, "open")]


@pytest.mark.parametrize(("one", "other", "same"), [
    ("general-purpose", "general-purpose", True), ("general- purpose", "general-purpose", True),
    ("general-purpo se", "general-purpose", True), ("general-pur…", "general-purpose", True),
    ("general-pur …", "general-purpose", True), ("general-", "general-purpose", False),
    ("worker1", "worker10", False), ("worker1…", "worker10", True), ("worker3", "Explore", False),
])
def test_only_a_cut_agent_name_can_be_a_longer_one(one, other, same):
    """A header draws an agent's name whole, wrapped (which desktop main joins with a blank), or cut with Claude
    Code's "…". Only a cut name can be a longer one it starts; a name that only starts another, as "worker1" starts
    "worker10" or "general-" starts "general-purpose", names another agent."""
    assert claude_agent_view.same_agent(one, other) is same
    assert claude_agent_view.same_agent(other, one) is same


@pytest.mark.parametrize(("label", "tool", "can_be"), [
    ("Github — Create…", "mcp__github__create_issue", True),
    ("Github — Create…", "mcp__github__create_pull_request", True),
])
def test_a_label_cut_after_the_connector_can_be_any_tool_of_that_connector(label, tool, can_be):
    """A label the window cut after the connector's name, as "Github — Create…", can be any tool of that connector:
    the hook's tool name holds no title to match the cut title to, so two tools whose titles start alike can't be told
    apart by the label."""
    assert claude_agent_view.label_can_be(label, tool) is can_be


@pytest.mark.parametrize("status", ["busy", None])
@pytest.mark.parametrize("opener", ["screen", "reminder"])
def test_a_dialog_two_reads_miss_keeps_its_one_card(home, status, opener):
    """The writer's Bash dialog shows from before 5 to past 35 while the row lags or the list fails. A view over it,
    as Claude Code's transcript view (Ctrl+O), hides it from the reads at 15 and 20, which find no dialog, and the
    dialog shows again from 25. Two readings of no dialog under a row that says nothing don't close the card, so the
    dialog keeps its one card, open."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=BASH_SCREEN)
    if opener == "reminder":
        _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20):
        poll(home, seq, seconds, status, screen=None)
    for seconds in (25, 30, 35):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


@pytest.mark.parametrize("status", ["busy", None])
def test_a_card_stays_while_every_screen_read_times_out(home, status):
    """The writer's Bash dialog shows and the screen reads it at 5 and 10, and from 15 every read times out for over
    three minutes, so desktop main leaves the screen out, while the row lags or the list fails. A read that timed out
    says nothing of the dialog and a later one can find it again, so the card stays open."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in range(15, 200, 5):
        poll(home, seq, seconds, status, unread=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


def test_a_lost_screen_leaves_a_reminders_card_open_for_as_long_as_its_dialog_waits(home):
    """The writer's Bash dialog shows from before 5 until the Terminal answers it at 200, Claude Code's reminder opens
    its card, and desktop main loses the mirror from 15, while the list's run fails. A lost screen has nothing to read
    and says nothing of the dialog, so no time closes the card: it stays open past three minutes, and the tool's report
    after the answer closes it as answered in the Terminal."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, None, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, None, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in range(15, 200, 5):
        poll(home, seq, seconds, None, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    _tool_reports(home, seq, 200.5, tool="Bash", permissions=permissions)
    poll(home, seq, 205, None, lost=True)
    assert [(ask.ask_id, ask.state, ask.closed_at) for ask in asks(home)] == [
        (card.ask_id, "answered_in_tab", at(205)),
    ]


def test_a_lost_screen_leaves_a_reminders_card_to_the_rows_that_wait_for_nothing(home):
    """Claude Code's reminder opens the card of the writer's Bash dialog, which the screen reads at 5 and 10 while the
    row lags (busy). A card the screen saw stays while the screen may still show its dialog, but desktop main then
    loses the mirror, and a lost screen says nothing, so the base's rule decides: the first row that waits for nothing
    (``_reminded_dialog_gone``) closes the card as answered in the Terminal."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, "busy", screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, "busy", screen=BASH_SCREEN)
    card, = asks(home)
    poll(home, seq, 15, "busy", lost=True)
    assert [(ask.ask_id, ask.state, ask.closed_at) for ask in asks(home)] == [
        (card.ask_id, "answered_in_tab", at(15)),
    ]


def _write_parallel_bash(path: Path, *, dialog_settled: datetime | None) -> None:
    """Claude Code's lines for two Bash calls of one message at 4: the dialog's ``cat /outside/notes.md``, which waits
    on the person, and a read-only ``ls`` beside it that a rule allowed and that ran at 27; with ``dialog_settled``,
    the dialog's call's result once the Terminal's Yes ran it."""
    lines: list[dict] = [{"type": "assistant", "timestamp": _stamp(at(4)), "sessionId": CONVERSATION, "message": {
        "role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_dialog", "name": "Bash", "input": {"command": "cat /outside/notes.md"}},
            {"type": "tool_use", "id": "toolu_ls", "name": "Bash", "input": {"command": "ls"}},
        ],
    }}]
    settled = [("toolu_ls", at(27), "config")] + ([("toolu_dialog", dialog_settled, "user_temporary")]
                                                  if dialog_settled is not None else [])
    for use_id, moment, source in settled:
        lines.append({"type": "user", "timestamp": _stamp(moment), "sessionId": CONVERSATION, "promptId": "p1",
                      "permissionDecision": {"decision": "accept", "source": source},
                      "message": {"role": "user", "content": [
                          {"type": "tool_result", "tool_use_id": use_id, "content": "done", "is_error": False},
                      ]}})
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


@pytest.mark.parametrize("status", [None])
def test_a_lost_mirror_card_stays_while_the_session_file_shows_the_dialogs_call_waiting(home, tmp_path, status):
    """The writer's Bash dialog shows and the screen reads it with no agent, then the mirror drops. A read-only Bash
    call of the same message runs beside the dialog and reports at 27, from the writer. Claude Code's session file
    still holds the dialog's call with no result, so the report is the call beside it, and the card stays open. Once
    the Terminal's Yes runs the dialog's call, its result and its report close the card as answered in the
    Terminal."""
    transcript = _transcript_path(tmp_path)
    _write_parallel_bash(transcript, dialog_settled=None)
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup", transcript_path=str(transcript))
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ship", prompt_id="p1", transcript_path=str(transcript))
    poll(home, seq, 5, status, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, lost=True)
    _tool_reports(home, seq, 27.1, tool="Bash", permissions=permissions, use_id="toolu_ls",
                  transcript_path=str(transcript))
    poll(home, seq, 30, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    _write_parallel_bash(transcript, dialog_settled=at(31))
    _tool_reports(home, seq, 31.1, tool="Bash", permissions=permissions, use_id="toolu_dialog",
                  transcript_path=str(transcript))
    poll(home, seq, 35, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


@pytest.mark.parametrize("status", ["busy", None, "waiting"])
def test_a_teammates_same_tool_dialog_after_the_writers_gets_its_own_card(home, status):
    """The writer's Bash dialog shows, Claude Code reminds of it at 12, and the screen reads it with no agent. The
    Terminal answers it at 19 and its command runs on, so no tool reports. A teammate's Bash dialog queued behind it
    shows from 19.2 with no poll in the gap, the screen reads it with "worker3" in its header, and its reminder at 25.2
    names no agent. The two readings name two agents, so the screen holds a new dialog from 25: the writer's card
    closes as answered in the Terminal, and the teammate's dialog gets its own card."""
    seq, permissions = _hooked(home)
    waiting_for = "permission prompt" if status == "waiting" else None
    for seconds in (5, 10):
        poll(home, seq, seconds, status, waiting_for, screen=BASH_SCREEN)
    _reminder(home, seq, 12, permissions)
    poll(home, seq, 15, status, waiting_for, screen=BASH_SCREEN)
    writers = [ask.ask_id for ask in asks(home)]
    for seconds in (20, 25):
        poll(home, seq, seconds, status, waiting_for, screen=WORKER3_BASH)
    _reminder(home, seq, 25.2, permissions)
    poll(home, seq, 30, status, waiting_for, screen=WORKER3_BASH)
    assert [(ask.ask_id in writers, ask.summary, ask.state, ask.closed_at) for ask in asks(home)] == [
        (True, "Permission: Bash", "answered_in_tab", at(25)), (False, "Permission: Bash", "open", None),
    ]


@pytest.mark.parametrize("status", [None, "waiting"])
@pytest.mark.parametrize("names", [
    ("worker3", "worker3", None, None, None, "worker3", "worker3"),
    ("general-purpose", "general-purpose", "general-pur…", "general- purpose", "general-pur…", "general-purpose",
     "general-purpose"),
], ids=["header-off", "name-wrapped"])
def test_a_teammates_dialog_keeps_its_one_card_while_its_header_goes_off_or_its_name_wraps(home, status, names):
    """A teammate's Bash dialog shows from before 5 to past 35, and the screen reads its header's agent at 5 and 10.
    Claude Code's reminder of it comes at 12 and names no agent (recording r09), and again at 27 as a resize redraws
    it. A resize then pushes the tall dialog's header off the top, so desktop main posts no agent and ``header_shown``
    false, or cuts or wraps the name, so it reads "general-pur…" or "general- purpose", and the full name shows again
    at 35. A headless reading, or the same name cut or wrapped, can be the same dialog, so it keeps its one card,
    open."""
    seq, permissions = _hooked(home)
    waiting_for = "permission prompt" if status == "waiting" else None
    moments = (5, 10, 15, 20, 25, 30, 35)
    for seconds, name in zip(moments, names, strict=True):
        if seconds == 15:
            _reminder(home, seq, 12, permissions)
        if seconds == 30:
            _reminder(home, seq, 27, permissions)
        poll(home, seq, seconds, status, waiting_for,
             screen=AgentViewScreen(dialog="permission", tool="Bash", agent=name, header_shown=name is not None))
    assert [(ask.summary, ask.state) for ask in asks(home)] == [("Permission: Bash", "open")]


SUBAGENT = {"agent_id": "subagent-1", "agent_type": "Explore"}


@pytest.mark.parametrize("status", [None])
def test_a_lost_mirror_card_a_subagents_reminder_opened_stays_while_only_the_writer_reports(home, status):
    """A subagent's tall Bash dialog shows with its header off the top of the screen, so the readings name no agent,
    and the subagent's reminder, which names it, opens the card. The mirror then drops. The writer's own Bash beside
    the dialog reports at 27, and that leaves the card open: a reading that names no agent says nothing against the
    reminder's agent. The subagent's own report at 32 closes the card as answered in the Terminal."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions, **SUBAGENT)
    poll(home, seq, 10, status, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, lost=True)
    _tool_reports(home, seq, 27, tool="Bash", permissions=permissions, use_id="toolu_beside")
    poll(home, seq, 30, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    _tool_reports(home, seq, 32, tool="Bash", permissions=permissions, use_id="toolu_subagent", **SUBAGENT)
    poll(home, seq, 35, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


@pytest.mark.parametrize("status", [None])
def test_a_lost_mirror_card_of_a_named_agents_dialog_stays_while_another_agent_reports(home, status):
    """The screen reads a teammate's Bash dialog, whose header names "worker3", and Claude Code's reminder of it, which
    names no agent, opens its card. The mirror then drops. A subagent's Bash beside it reports at 27 with the agent
    type "Explore", which isn't the header's name, so the card stays open. worker3's own report at 32 closes it as
    answered in the Terminal."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, status, screen=WORKER3_BASH)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, status, screen=WORKER3_BASH)
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, lost=True)
    _tool_reports(home, seq, 27, tool="Bash", permissions=permissions, use_id="toolu_beside", **SUBAGENT)
    poll(home, seq, 30, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    _tool_reports(home, seq, 32, tool="Bash", permissions=permissions, use_id="toolu_worker3", **WORKER3)
    poll(home, seq, 35, status, lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]


@pytest.mark.parametrize("status", ["busy", None])
def test_a_card_that_opened_while_the_screen_was_unknown_stays_for_the_dialog_the_screen_holds_next(home, status):
    """The list's card stands for a hookless Bash dialog, the Terminal answers it, and the reads time out while
    Claude Code's reminder of the next dialog, an Edit, opens a card. The screen then holds the Edit. The reminder's
    card opened once the Bash dialog went, so it stands for the Edit and stays, with no second card."""
    seq, permissions = _hooked(home)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    _tool_reports(home, seq, 18, tool="Bash", permissions=permissions)
    for seconds in (20, 25):
        poll(home, seq, seconds, status, unread=True)
    _reminder(home, seq, 28, permissions)
    poll(home, seq, 30, status, unread=True)
    for seconds in (35, 40, 45):
        poll(home, seq, seconds, status, screen=AgentViewScreen(dialog="permission", tool="Edit"))
    assert [(ask.source, ask.summary, ask.state) for ask in asks(home)] == [
        ("agent_view", "Permission: Bash", "answered_in_tab"), ("hook", "Permission: Edit", "open"),
    ]


@pytest.mark.parametrize("opener", ["screen", "reminder"])
def test_another_connectors_hook_leaves_the_card_the_screen_names_and_opens_its_own_ask(home, opener):
    """The screen names the writer's Claude Docs dialog when a subagent's Linear request comes and waits behind it.
    The label's connector isn't Linear, so the card stays the writer's and the request opens its own ask."""
    seq, permissions = _hooked(home)
    poll(home, seq, 5, "busy", screen=DOCS_CREATE)
    if opener == "reminder":
        _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, "busy", screen=DOCS_CREATE)
    card, = asks(home)
    hook(home, seq, 12, "PermissionRequest", permissions=permissions, prompt_id="p1",
         tool_name="mcp__claude_ai_Linear__create_issue", tool_input={"title": "Ship"},
         agent_id="subagent-1", agent_type="Explore")
    assert [(ask.ask_id == card.ask_id, ask.summary, ask.state) for ask in asks(home)] == [
        (True, "Permission: Claude Docs — Create doc, tab, or comment", "open"),
        (False, "mcp__claude_ai_Linear__create_issue", "open"),
    ]


def _allowed_then_dialog(home) -> tuple[int, ClaudePermissions, AskRow, datetime]:
    """On Claude Code 2.1.355, the Inbox allows a hooked Bash prompt and the next Bash dialog shows at once."""
    seq, permissions = _hooked(home, harness_version=CURRENT)
    bash(3, home, seq, permissions, command="touch par1.txt")
    first, = asks(home)
    poll(home, seq, 4, "waiting", "permission prompt", screen=BASH_SCREEN)
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=first.ask_id, body={"decision": "allow_once"}).sent_at
    return seq, permissions, first, sent


def test_on_a_release_that_applies_the_allow_at_once_a_dialog_after_it_gets_its_own_card(home):
    """Claude Code 2.1.350 and later apply an Inbox allow at once, so the Bash dialog that still shows 5 seconds after
    it is a new one, whose hook was lost. The allow stays with the Inbox, and the list gives the new dialog a card."""
    seq, _, first, sent = _allowed_then_dialog(home)
    for seconds in (2, 7, 12, 17):
        poll(home, seq, 0, "waiting", "permission prompt", polled_at=sent + timedelta(seconds=seconds),
             screen=BASH_SCREEN)
    allow, card = asks(home)
    assert (allow.ask_id, HookMatch.model_validate(allow.hook_match).terminal_reason) == (first.ask_id, None)
    assert (card.source, card.summary, card.state) == ("agent_view", "Permission: Bash", "open")


def test_on_a_release_that_applies_the_allow_at_once_a_later_reminder_opens_its_own_card(home):
    """The reminder that comes 6 seconds after the allow is of the new dialog, not the allowed one."""
    seq, permissions, _, sent = _allowed_then_dialog(home)
    _reminder(home, seq, (sent - START).total_seconds() + 6, permissions)
    allow, card = asks(home)
    assert HookMatch.model_validate(allow.hook_match).reminded_at is None
    assert (card.source, card.kind, card.state) == ("hook", "permission", "open")


#: A general-purpose subagent's Bash dialog, as Claude Code 2.1.355 draws " Bash command · from the general-purpose
#: agent" (recordings r03 and c06) and desktop main reads it.
GENERAL_BASH = AgentViewScreen(dialog="permission", tool="Bash", agent="general-purpose")


@pytest.mark.parametrize("subagents", [True, False], ids=["subagents", "writer"])
@pytest.mark.parametrize("covered", [(20,), (20, 25)], ids=["read_fails", "transcript_view"])
def test_a_busy_row_after_the_covered_reads_ended_parts_the_next_dialogs_reminder(home, subagents, covered):
    """Two Bash dialogs back to back that only reminders announce, both general-purpose subagents' or both the
    writer's: A from before 5 to 31, whose command runs on so nothing reports, and B from 31.2. Every reminder names no
    agent, as Claude Code 2.1.355 sends it, and the row lags. The read at 20 times out, or the transcript view covers
    the reads at 20 and 25, which desktop main leaves out. The read after the covered run shows the dialog again, and
    the busy rows after that read came once A drew again, so they say A went as they do with no cover: B's reminder at
    37.2 closes A's card as answered in the Terminal and opens B's own (critic finding 1)."""
    seq, permissions = _hooked(home)
    screen = GENERAL_BASH if subagents else BASH_SCREEN
    for seconds in (5, 10):
        poll(home, seq, seconds, "busy", screen=screen)
    _reminder(home, seq, 12, permissions)
    for seconds in (15, 20, 25, 30, 35):
        poll(home, seq, seconds, "busy", **({"unread": True} if seconds in covered else {"screen": screen}))
    a, = asks(home)
    _reminder(home, seq, 37.2, permissions)
    assert [(ask.ask_id == a.ask_id, ask.state, ask.closed_at) for ask in asks(home)] == [
        (True, "answered_in_tab", at(37.2)), (False, "open", None),
    ]


@pytest.mark.parametrize("status", ["busy", None])
@pytest.mark.parametrize("told_apart", ["new_call", "no_session_file"])
def test_a_card_three_reads_closed_never_opens_again_for_a_dialog_it_cant_be_told_from(
        home, tmp_path, status, told_apart):
    """The writer's Bash dialog A shows from before 5 to 14 and the screen opens its card; the person answers No, so no
    tool reports, while the row lags or the list fails. Three reads of no dialog close A's card at 25. The writer's next
    Bash dialog B shows from 27, inside ``SCREEN_REOPEN_POLLS``, and reads the same as A. The writer's session file
    holds B's call, made at 26.9 after A went, so B is the next dialog; or no hook named the session file, so B can't be
    told from A. Either way A's card stays closed with its Terminal close and opened_at, and B gets its own card (critic
    finding 2: a reopen never stands for another dialog)."""
    transcript = _transcript_path(tmp_path)
    if told_apart == "new_call":
        _write_calls(transcript, (2.9, "toolu_a"), (26.9, "toolu_b"))
    seq, _ = _hooked(home, transcript=transcript if told_apart == "new_call" else None)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    a, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, screen=None)
    for seconds in (30, 35):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    found = [(ask.ask_id == a.ask_id, ask.state, ask.opened_at, ask.closed_at) for ask in asks(home)]
    assert found == [(True, "answered_in_tab", a.opened_at, at(25)), (False, "open", at(35), None)]


def test_a_reminders_card_with_no_row_stays_while_a_view_hides_its_dialog(home, tmp_path):
    """The writer's Bash dialog shows from before 5 to past 45, only Claude Code's reminder at 6 reports it, and the
    list fails. A view desktop main doesn't recognize hides the dialog from the reads at 15, 20, 25 and 30, which find
    no dialog. With no row, the base's rules would close the reminder's card only on its hooks, so the readings alone
    never close it while a view may hide the dialog: the card stays open all along, with no close while the dialog
    shows (critic finding 2), and the dialog shows again at 35."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_bash"))
    seq, permissions = _hooked(home, transcript=transcript)
    poll(home, seq, 5, None, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, None, screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20, 25, 30):
        poll(home, seq, seconds, None, screen=None)
        assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]
    for seconds in (35, 40):
        poll(home, seq, seconds, None, screen=BASH_SCREEN)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


@pytest.mark.parametrize("opener", ["screen", "reminder"])
@pytest.mark.parametrize("told_apart", ["same_call", "new_call"])
def test_a_card_that_closed_while_the_screen_was_lost_opens_again_once_its_dialog_shows_again(
        home, tmp_path, opener, told_apart):
    """The writer's Bash dialog shows from before 5 to past 40 while the row lags, and only the screen or Claude Code's
    reminder at 6 opens its card. Desktop main loses the mirror at 15 and has it back at 30. While the screen is lost,
    the base's rules hold: the screen's card expires (``_drop_unbacked``), and the lagging row closes the reminder's
    card (``_reminded_dialog_gone``). When the screen reads the same dialog again at 30, with no report, turn end, idle
    row or newer card since and no new call in the writer's session file, the same card opens again and no second card
    opens (critic finding 5). A Bash call the writer made at 22 is the next dialog's, so the closed card stays closed
    and that dialog gets its own card."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_a"), *(((21.9, "toolu_b"),) if told_apart == "new_call" else ()))
    seq, permissions = _hooked(home, transcript=transcript)
    poll(home, seq, 5, "busy", screen=BASH_SCREEN)
    if opener == "reminder":
        _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, "busy", screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, "busy", lost=True)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [
        (card.ask_id, "expired" if opener == "screen" else "answered_in_tab"),
    ]
    for seconds in (30, 35):
        poll(home, seq, seconds, "busy", screen=BASH_SCREEN)
    found = [(ask.ask_id == card.ask_id, ask.state, ask.opened_at) for ask in asks(home)]
    if told_apart == "same_call":
        assert found == [(True, "open", card.opened_at)]
    else:
        assert [(mine, state) for mine, state, _ in found] == [
            (True, "expired" if opener == "screen" else "answered_in_tab"), (False, "open"),
        ]


@pytest.mark.parametrize("went", [None, "read_of_no_dialog", "tool_reported"])
def test_a_repeat_reminder_that_names_another_agent_while_the_screen_holds_one_dialog_joins_its_card(
        home, tmp_path, went):
    """Subagent A's Bash dialog shows from before 5, every poll reads it with its header naming general-purpose and no
    row, and A's reminder at 6 opens its card. A's own file in the conversation's subagents folder holds its call, as
    Claude Code writes it before it asks. A reminder at 22 names another agent_id, which has no file there and so made
    no call, as only a later release could send (critic finding 6). The screen held the one dialog all along since A's
    reminder and nothing says A's dialog went, so the reminder is that dialog's sent again and joins the card. After a
    read of no dialog at 15, or A's Bash report at 17, the reminder is of a new dialog: A's card closes as answered in
    the Terminal and the reminder opens its own."""
    transcript = _transcript_path(tmp_path)
    _write_calls(_subagent_file(transcript, SUBAGENT_A), (2.9, "toolu_a"), sidechain=True)
    seq, permissions = _hooked(home, transcript=transcript)
    poll(home, seq, 5, None, screen=GENERAL_BASH)
    _reminder(home, seq, 6, permissions, transcript_path=str(transcript), **SUBAGENT_A)
    card, = asks(home)
    poll(home, seq, 10, None, screen=GENERAL_BASH)
    poll(home, seq, 15, None, screen=None if went == "read_of_no_dialog" else GENERAL_BASH)
    if went == "tool_reported":
        _tool_reports(home, seq, 17, tool="Bash", permissions=permissions, use_id="toolu_a", **SUBAGENT_A)
    poll(home, seq, 20, None, screen=GENERAL_BASH)
    other = {"agent_id": "c3e5a7b9d1f3a5c7", "agent_type": "general-purpose"}
    _reminder(home, seq, 22, permissions, transcript_path=str(transcript), **other)
    found = [(ask.ask_id == card.ask_id, ask.state) for ask in asks(home)]
    assert found == ([(True, "open")] if went is None else [(True, "answered_in_tab"), (False, "open")])


@pytest.mark.parametrize("view", ["transcript_view", "unrecognized_view"])
def test_a_reminder_sent_again_after_a_view_that_closed_just_before_a_poll_keeps_the_one_card(home, tmp_path, view):
    """The writer's Bash dialog shows from before 5 to past 45, only Claude Code's reminder at 12 reports it, and the
    row lags. A view covers it for the reads at 20, 25 and 30, as Claude Code's transcript view, which desktop main
    leaves out, or a view it doesn't recognize, whose reads find no dialog. The view closes at 34.6, so the dialog
    draws again then, the read at 35 is the first after the view, and Claude Code plausibly sends the reminder again
    6 s after the draw, at 40.6, after the busy row at 40. That reminder comes within ``_RESENT_REMINDER_WITHIN`` of
    the read at 35, so it can be the same dialog's sent again, and the busy rows after that read, which lag behind the
    dialog, never part it: the one card stays open (critic round 8, finding 1)."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_bash"))
    seq, permissions = _hooked(home, transcript=transcript)
    for seconds in (5, 10):
        poll(home, seq, seconds, "busy", screen=BASH_SCREEN)
    _reminder(home, seq, 12, permissions)
    poll(home, seq, 15, "busy", screen=BASH_SCREEN)
    card, = asks(home)
    for seconds in (20, 25, 30):
        poll(home, seq, seconds, "busy", **({"unread": True} if view == "transcript_view" else {"screen": None}))
    for seconds in (35, 40):
        poll(home, seq, seconds, "busy", screen=BASH_SCREEN)
    _reminder(home, seq, 40.6, permissions)
    poll(home, seq, 45, "busy", screen=BASH_SCREEN)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "open")]


@pytest.mark.parametrize("opener", ["screen", "reminder"])
def test_a_retry_called_before_the_screen_was_lost_never_reopens_the_card_its_dialog_closed(home, tmp_path, opener):
    """The writer's Bash dialog A shows from before 5 and the screen, or Claude Code's reminder at 6, opens its card.
    The poll at 10 reads A last; the person answers No at 11, so nothing reports, and the writer's retry B, a Bash call
    made at 12 that reads the same, shows from 12.1. Desktop main loses the mirror from the poll at 15 to the one at 25,
    so A's card closes by the base's rules, and the screen is back at 30 showing B. B's call came after the last read
    of A, though before the poll that lost the screen, so the screen shows the next dialog, not A again: A's card stays
    closed and B gets its own (critic round 8, finding 2)."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_a"), (12.0, "toolu_b"))
    seq, permissions = _hooked(home, transcript=transcript)
    poll(home, seq, 5, "busy", screen=BASH_SCREEN)
    if opener == "reminder":
        _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, "busy", screen=BASH_SCREEN)
    a, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, "busy", lost=True)
    for seconds in (30, 35):
        poll(home, seq, seconds, "busy", screen=BASH_SCREEN)
    assert [(ask.ask_id == a.ask_id, ask.state, ask.opened_at) for ask in asks(home)] == [
        (True, "expired" if opener == "screen" else "answered_in_tab", a.opened_at), (False, "open", at(35)),
    ]


@pytest.mark.parametrize("hidden", [5, 6])
def test_a_reminders_card_with_no_row_opens_again_when_a_view_hid_its_dialog_for_good_reads(home, tmp_path, hidden):
    """The writer's Bash dialog shows all along, only Claude Code's reminder at 6 reports it, and the list fails. A view
    desktop main doesn't recognize hides the dialog from 5 or 6 reads in a row, so the fifth read of no dialog
    (``SCREEN_CLEARS_FOR_GOOD``) closes the reminder's card, and the dialog shows again on the next poll or the one
    after, within ``SCREEN_REOPEN_POLLS``. The writer's session file holds no call since the dialog's, so the same card
    opens again with its first opened_at, and no second card opens, as the base keeps the one card (critic round 8,
    finding 3)."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_bash"))
    seq, permissions = _hooked(home, transcript=transcript)
    poll(home, seq, 5, None, screen=BASH_SCREEN)
    _reminder(home, seq, 6, permissions)
    poll(home, seq, 10, None, screen=BASH_SCREEN)
    card, = asks(home)
    seconds = 10
    for _ in range(hidden):
        seconds += 5
        poll(home, seq, seconds, None, screen=None)
    assert [(ask.ask_id, ask.state) for ask in asks(home)] == [(card.ask_id, "answered_in_tab")]
    for _ in range(3):
        seconds += 5
        poll(home, seq, seconds, None, screen=BASH_SCREEN)
    assert [(ask.ask_id, ask.state, ask.opened_at) for ask in asks(home)] == [(card.ask_id, "open", card.opened_at)]


@pytest.mark.parametrize("b_file", ["no_subagents_folder", "unreadable", "pending_call"])
def test_another_agents_reminder_parts_one_reading_unless_its_file_shows_it_made_no_call(home, tmp_path, b_file):
    """Subagents A and B, both general-purpose, each ask about Bash, and their dialogs read the same. A's dialog shows
    from before 5 and A's reminder at 6 opens its card; the person answers Yes at 15.5 and A's command runs on, so
    nothing reports, and B's dialog shows from 15.5, so the screen holds one reading all along. B's reminder at 21.5
    names B. B's own file says nothing when no subagents folder is there or the file can't be read, and it shows B's
    call with no result otherwise. Only a file that shows the agent made no call lets the reminder join the card, so
    here B's reminder closes A's card as answered in the Terminal and opens B's own (critic round 8, finding 4)."""
    transcript = _transcript_path(tmp_path)
    b = {"agent_id": "b2b2b2b2b2b2b2b2", "agent_type": "general-purpose"}
    if b_file != "no_subagents_folder":
        _write_calls(_subagent_file(transcript, b), (15.4, "toolu_b"), sidechain=True)
    if b_file == "unreadable":
        _subagent_file(transcript, b).chmod(0)
    seq, permissions = _hooked(home, transcript=transcript)
    poll(home, seq, 5, None, screen=GENERAL_BASH)
    _reminder(home, seq, 6, permissions, transcript_path=str(transcript), **SUBAGENT_A)
    card, = asks(home)
    for seconds in (10, 15, 20):
        poll(home, seq, seconds, None, screen=GENERAL_BASH)
    _reminder(home, seq, 21.5, permissions, transcript_path=str(transcript), **b)
    assert [(ask.ask_id == card.ask_id, ask.state) for ask in asks(home)] == [
        (True, "answered_in_tab"), (False, "open"),
    ]


@pytest.mark.parametrize("status", ["busy", None])
@pytest.mark.parametrize("reading", [TALL_BASH, CUT_HEADER], ids=["header_off", "header_cut"])
def test_a_card_three_reads_closed_never_opens_again_for_a_dialog_whose_header_is_off_or_cut(
        home, tmp_path, status, reading):
    """The writer's Bash dialog A shows from before 5 to 14 with its header, and the screen opens its card; the person
    answers No, so no tool reports, while the row lags or the list fails. Three reads of no dialog close A's card at 25.
    A subagent's or a teammate's Bash dialog B then shows from 27, inside ``SCREEN_REOPEN_POLLS``, with its header off
    the screen or cut, so desktop main reads no agent for it. B's call never reaches the writer's session file, which
    holds A's call alone, so the file can't tell B from A, and a reading that shows no header can't say B is the
    writer's: A's card stays closed with its Terminal close and opened_at, and B gets its own card (critic round 10,
    P1)."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_a"))
    seq, _ = _hooked(home, transcript=transcript)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    a, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, screen=None)
    for seconds in (30, 35):
        poll(home, seq, seconds, status, screen=reading)
    found = [(ask.ask_id == a.ask_id, ask.state, ask.opened_at, ask.closed_at) for ask in asks(home)]
    assert found == [(True, "answered_in_tab", a.opened_at, at(25)), (False, "open", at(35), None)]


def _write_result(path: Path, seconds: float, use_id: str, *, rejected: bool = False) -> None:
    """Claude Code's result line for the call ``use_id``, written once the call ran, or with ``rejected`` once the
    person answered No in its own dialog, as Claude Code 2.1.355 writes it (recording live-eng5783-87p0)."""
    line: dict = {
        "type": "user", "timestamp": _stamp(at(seconds)), "sessionId": CONVERSATION, "promptId": "p1",
        "isSidechain": path.parent.name == "subagents",
        "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": use_id, "is_error": rejected,
             "content": "The user doesn't want to proceed with this tool use." if rejected else "done"},
        ]},
    }
    if rejected:
        line.update(toolUseResult="User rejected tool use", toolDenialKind="user-rejected", toolDenialBeforeRun=True)
    with path.open("a", encoding="utf-8") as lines:
        lines.write(json.dumps(line) + "\n")


class _NextCall(NamedTuple):
    """Where a Bash call made after the view waits with no result, or ran, and what the screen reads all along."""

    screen: AgentViewScreen
    #: The file that holds the call: the writer's, subagent B's or none.
    file: Literal["writer", "subagent", "none"]
    called_at: float = 30.35
    ran: bool = False


NEXT_CALLS = {
    "writers_call": _NextCall(BASH_SCREEN, "writer"),
    "subagents_call": _NextCall(GENERAL_BASH, "subagent"),
    "headless_subagents_call": _NextCall(TALL_BASH, "subagent"),
    "background_call_beside_writers_dialog": _NextCall(BASH_SCREEN, "subagent"),
    "subagents_call_ran": _NextCall(GENERAL_BASH, "subagent", ran=True),
    "call_after_the_reminders_dialog_showed": _NextCall(GENERAL_BASH, "subagent", called_at=33.0),
    "none": _NextCall(BASH_SCREEN, "none"),
}


@pytest.mark.parametrize("case", list(NEXT_CALLS))
def test_a_reminder_inside_the_window_after_a_view_parts_only_for_a_call_made_after_the_view(home, tmp_path, case):
    """A Bash dialog A shows from before 5 and only Claude Code's reminder at 12 reports it, while the row lags. The
    transcript view covers the reads at 20 and 25, which desktop main leaves out, and A's Yes at 30.2 lets its command
    run on, so nothing reports. A reminder comes at 36.4, inside ``_RESENT_REMINDER_WITHIN`` of the read at 30, so it
    can be A's sent again once A drew after the view. When the file of the agent whose dialog the screen reads holds a
    Bash call made at 30.35, after the view's last covered poll, with no result, that call waits on a dialog B that
    opened after the view: the reminder is B's, so A's card closes as answered in the Terminal and B gets its own card,
    as the base gives it (critic round 10, P3). The writer's header that showed picks the writer's file, a header that
    names the general-purpose agent picks the subagents' files, and a header off the screen picks both. A background
    subagent's command that still runs beside the writer's dialog (recording c06-bg-agent-bash-80x24) is no call of the
    writer's (critic round 10 review, finding 1); a call that already ran waits on nothing; a call made at 33, after
    the reminder's dialog surely showed (``_REMINDED_DIALOG_READ``), is no dialog that reminder reminds of; and with no
    call since the view the reminder is A's sent again. Each of those keeps the one card open."""
    next_call = NEXT_CALLS[case]
    transcript = _transcript_path(tmp_path)
    writers_next = ((next_call.called_at, "toolu_b"),) if next_call.file == "writer" else ()
    _write_calls(transcript, (2.9, "toolu_a"), *writers_next)
    if next_call.file == "subagent":
        subagents_file = _subagent_file(transcript, SUBAGENT_B)
        _write_calls(subagents_file, (next_call.called_at, "toolu_b"), sidechain=True)
        if next_call.ran:
            _write_result(subagents_file, next_call.called_at + 0.5, "toolu_b")
    seq, permissions = _hooked(home, transcript=transcript)
    for seconds in (5, 10):
        poll(home, seq, seconds, "busy", screen=next_call.screen)
    _reminder(home, seq, 12, permissions, transcript_path=str(transcript))
    poll(home, seq, 15, "busy", screen=next_call.screen)
    a, = asks(home)
    for seconds in (20, 25):
        poll(home, seq, seconds, "busy", unread=True)
    for seconds in (30, 35):
        poll(home, seq, seconds, "busy", screen=next_call.screen)
    _reminder(home, seq, 36.4, permissions, transcript_path=str(transcript))
    found = [(ask.ask_id == a.ask_id, ask.state, ask.closed_at) for ask in asks(home)]
    if case in ("writers_call", "subagents_call", "headless_subagents_call"):
        assert found == [(True, "answered_in_tab", at(36.4)), (False, "open", None)]
    else:
        assert found == [(True, "open", None)]


@pytest.mark.parametrize("status", ["busy", None])
@pytest.mark.parametrize("rejected", [True, False], ids=["no_answered", "still_asks"])
def test_a_card_three_reads_closed_opens_again_only_while_its_dialogs_call_waits(home, tmp_path, status, rejected):
    """The writer's Bash dialog A shows from before 5 and the screen opens its card, while the row lags or the list
    fails. The person answers No at 13, and Claude Code writes the call's rejection to the session file then
    (recording live-eng5783-87p0), so A's call has its result; three reads of no dialog close A's card at 25. The
    writer's retry B, of the same tool, shows from 32, and its call line reaches the session file only at 47, after
    the reads at 35 and 40 (critic round 10, P5). Those reads can't tell B from A shown again by the file's calls
    alone, but A's own call no longer waits on a dialog, so A's card stays closed with its Terminal close and B gets
    its own card (critic round 10 review, finding 3). With no rejection, A's call still waits, as under a view that
    hid A for three reads, and A's card opens again."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_a"))
    seq, _ = _hooked(home, transcript=transcript)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    a, = asks(home)
    if rejected:
        _write_result(transcript, 13, "toolu_a", rejected=True)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, screen=None)
    for seconds in (35, 40):
        poll(home, seq, seconds, status, screen=BASH_SCREEN)
    found = [(ask.ask_id == a.ask_id, ask.state, ask.opened_at, ask.closed_at) for ask in asks(home)]
    if rejected:
        assert found == [(True, "answered_in_tab", a.opened_at, at(25)), (False, "open", at(40), None)]
    else:
        assert found == [(True, "open", a.opened_at, None)]


@pytest.mark.parametrize("status", ["busy", None])
@pytest.mark.parametrize("subagents_call", [True, False], ids=["subagent_called", "no_subagent_call"])
def test_a_card_three_reads_closed_for_a_headless_dialog_stays_closed_for_a_subagents_new_call(
        home, tmp_path, status, subagents_call):
    """The writer's tall Bash dialog A shows from before 5 with its header off the screen on every read, as recording
    r04 draws it at 100x24, and the screen opens its card, while the row lags or the list fails. The person answers Yes
    and A's command runs on, so A's call has no result yet; three reads of no dialog close A's card at 25. A
    general-purpose subagent's tall Bash dialog B then shows from 27 with its header off the screen too, so the
    readings can't tell B from A, and the writer's session file holds no new call. But B's call, made at 26.9, waits in
    the subagent's own file with no result, so the readings at 30 and 35 are B's dialog: A's card stays closed and B
    gets its own card (critic round 10 review, finding 2). With no such call, the readings are A shown again, and A's
    card opens again."""
    transcript = _transcript_path(tmp_path)
    _write_calls(transcript, (2.9, "toolu_a"))
    if subagents_call:
        _write_calls(_subagent_file(transcript, SUBAGENT_B), (26.9, "toolu_b"), sidechain=True)
    seq, _ = _hooked(home, transcript=transcript)
    for seconds in (5, 10):
        poll(home, seq, seconds, status, screen=TALL_BASH)
    a, = asks(home)
    for seconds in (15, 20, 25):
        poll(home, seq, seconds, status, screen=None)
    for seconds in (30, 35):
        poll(home, seq, seconds, status, screen=TALL_BASH)
    found = [(ask.ask_id == a.ask_id, ask.state, ask.opened_at, ask.closed_at) for ask in asks(home)]
    if subagents_call:
        assert found == [(True, "answered_in_tab", a.opened_at, at(25)), (False, "open", at(35), None)]
    else:
        assert found == [(True, "open", a.opened_at, None)]
