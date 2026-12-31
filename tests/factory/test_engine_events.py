"""A Code task's launch, log, screen and Factory writer progress independently."""

import asyncio
import json
import threading
import time
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlmodel import select

from cowork.coding import store as coding_store
from cowork.coding.contracts import (
    STOPPING_TASK, CodingEvent, CodingSession, EventType, PermissionMode, WorkspaceKind,
)
from cowork.coding.engines.codex_events import map_codex_notification
from cowork.coding.redaction import REDACTED
from cowork.coding.store import CodingStore
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import engine_events, events
from cowork.factory.ask_broker import get_ask_broker, record_opening_in_transaction
from cowork.factory.ask_records import Ask, AskQuestion, Grant
from cowork.factory.contract import GO_CHECK_PATH, STOP_NOW_PATH, STOP_OBSERVATION_PATH
from cowork.factory.engine_event_map import settings_event
from cowork.factory.engine_events import EngineEventAdapter
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import (
    AskRow, EngineAdapterCursor, EngineAdapterWindow, FactoryEventRow, FactorySessionRow, FactoryTurnRecordDataRow,
)
from cowork.factory.records import launch_pick, read_interventions
from cowork.factory.session_rows import read_session_state
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock
from tests.factory.test_engine_launch import _go, _prepare, _start, local_engine  # noqa: F401 - shared running engine.
from tests.factory.test_launch_go import DESKTOP, OWNER, WINDOW
from tests.factory.test_start_box import api, body  # noqa: F401 - shared HTTP and Start fixtures.
from tests.support.coding.service_fakes import FakeSession, wait_for_turn_thread


@pytest.fixture
def db(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


@pytest.fixture
def code(db):
    return CodingStore(db.home / "coding")


def task(*, code, project, name="engine", owned=True):
    session = CodingSession(
        id=name, project_id=project, factory_owned=owned, title="My task", model="m", engine_id="codex",
        engine_adapter_version="1", permission_mode="read_only", source_path="/test/source", workspace_path="/test/tree",
        workspace_kind=WorkspaceKind.git_worktree, skill_roots=[],
    )
    code.save_session(session)
    return session


def launch(*, db, task, coordinator=False):
    item_id = None
    if not coordinator:
        item = create_work_item(db_uri=db.db_uri, owner_user_id="user", project_id=task.project_id,
                                item=WorkItemCreate(title="My work", work_kind="small_fix"))
        item_id = item.id
        start_work_item(db_uri=db.db_uri, owner_user_id="user", work_item_id=item_id, session_id=task.id,
                        flow_step="start_work", launch_id="start-" + task.id, start_line="Go")
    pick = events.HarnessPick(harness="codex_engine", mode="manual")
    scope = dict(user_id="user", project_id=task.project_id, session_id=task.id, work_item_id=item_id, harness="codex_engine")
    append_event(db_uri=db.db_uri, event=events.SessionLaunching(**scope, source="launcher",
                 data=events.SessionLaunchingData(name="Engine", flow_agent="coordinator" if coordinator else "start_work",
                                                  mode="manual", launch=launch_pick(launched=pick), started_by="user")))
    return scope


def source(*, code, session, type=EventType.session, **fields):
    return code.append_event(session.id, CodingEvent(type=type, **fields))


def sdk(*, code, session, method, **fields):
    raw = map_codex_notification(method, fields)
    assert raw is not None
    return code.append_event(session.id, raw)


def records(*, db, session):
    with read_transaction(db_uri=db.db_uri) as reader:
        return reader.exec(select(FactoryEventRow).where(FactoryEventRow.session_id == session.id)
                           .order_by(FactoryEventRow.seq)).all()


def until(*, predicate, timeout=15):
    # The bound only catches a commit that never lands; a met predicate returns
    # at once. Three seconds failed on a 2-core CI runner while the other
    # worker ran a heavy setup.
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = predicate()
        if value:
            return value
        time.sleep(0.005)
    assert predicate()


def committed(*, db, session, seq):
    with read_transaction(db_uri=db.db_uri) as reader:
        cursor = reader.get(EngineAdapterCursor, session.id)
        return cursor is not None and cursor.last_seq == seq


def test_live_turn_and_unowned_controls(db, code, factory_work_item_project):
    agent = task(code=code, project=factory_work_item_project)
    direct = task(code=code, project=factory_work_item_project, name="direct", owned=False)
    fork = task(code=code, project=factory_work_item_project, name="fork", owned=False)
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.start()
    try:
        launch(db=db, task=agent)
        for current in (agent, direct):
            source(code=code, session=current, type=EventType.user_message, title="You", text="private prompt", phase="completed")
        for current in (agent, direct):
            sdk(code=code, session=current, method="turn/started", turnId="t1")
            for name in ("a", "b"):
                sdk(code=code, session=current, method="item/completed", turnId="t1",
                    item={"id": name, "type": "commandExecution", "command": "private command", "exitCode": 0,
                          "aggregatedOutput": "private output"})
            last = sdk(code=code, session=current, method="turn/completed", turn={"id": "t1", "status": "completed"})
        code.copy_event_history(direct.id, fork)
        source(code=code, session=fork, title="Task forked")
        until(predicate=lambda: committed(db=db, session=agent, seq=last.seq))
        copied = records(db=db, session=agent)
        assert [r.kind for r in copied] == ["session.launching", "session.started", "turn.started", "tool.used", "tool.used", "turn.ended"]
        assert [r.source_event_id for r in copied[1:]] == [f"engine:{n}" for n in range(1, 6)]
        assert copied[-1].data["reason"] == "stop"
        assert all(r.project_id == factory_work_item_project for r in copied)
        # A command keeps the text the agent ran, which it cites as a repository fact's evidence; never its output.
        assert [(r.data.get("input"), r.data.get("exit_code")) for r in copied if r.kind == "tool.used"] == [
            ({"command": "private command"}, 0)] * 2
        assert "private output" not in json.dumps([r.data for r in copied])
        assert "private prompt" not in json.dumps([r.data for r in copied])
        lag = max((r.received_at - r.at).total_seconds() for r in copied[1:])
        print(f"maximum engine-to-Factory delay: {1000 * lag:.1f} ms (5 events)")
        assert lag <= 1
        for current in (direct, fork):
            adapter.drain(session_id=current.id)
            assert records(db=db, session=current) == []
            with read_transaction(db_uri=db.db_uri) as reader:
                assert reader.get(EngineAdapterCursor, current.id) is None
                assert reader.get(FactorySessionRow, current.id) is None
    finally:
        adapter.close()


@pytest.mark.parametrize("trimmed", [False, True], ids=["live", "compacted"])
def test_a_command_is_stored_unwrapped_redacted_and_with_its_folder(db, code, factory_work_item_project, monkeypatch,
                                                                    trimmed):
    """The projection stores the command a fact cites without Codex's shell wrapper, hidden when it carries a
    credential, and with the folder it ran in, from the live log and from what capture kept of a trimmed one."""
    if trimmed:
        monkeypatch.setattr(coding_store, "MAX_EVENTS", 8)
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You")
    sdk(code=code, session=agent, method="turn/started", turnId="t1")
    for name, command in (("plain", "/bin/zsh -lc 'make test'"),
                          ("secret", "/bin/zsh -lc 'curl -u admin:hunter2 https://example.test'")):
        last_item = sdk(code=code, session=agent, method="item/completed", turnId="t1", item={
            "id": name, "type": "commandExecution", "command": command, "cwd": "/test/tree/web", "exitCode": 0,
            "aggregatedOutput": "private output"})
    if trimmed:
        for _ in range(16):
            source(code=code, session=agent, type=EventType.usage)
        assert code.events_after(agent.id)[0].seq > last_item.seq
        # The segment capture keeps of the trimmed log holds the credential hidden too.
        kept = "".join(path.read_text() for path in (db.home / "coding").rglob("factory-pending/*.jsonl"))
        assert "make test" in kept
        assert "hunter2" not in kept
    sdk(code=code, session=agent, method="turn/completed", turn={"id": "t1", "status": "completed"})
    EngineEventAdapter(db_uri=db.db_uri, store=code).drain(session_id=agent.id)
    rows = records(db=db, session=agent)
    used = [(row.data["tool_use_id"], row.data["input"], row.data["cwd"]) for row in rows if row.kind == "tool.used"]
    assert used == [("plain", {"command": "make test"}, "/test/tree/web"),
                    ("secret", {"command": REDACTED}, "/test/tree/web")]
    assert "hunter2" not in json.dumps([row.data for row in rows])


@pytest.mark.parametrize("end", ["turn/completed", "Task interrupted"])
def test_a_command_that_finishes_after_its_turn_ended_is_late(db, code, factory_work_item_project, end):
    """A command item Codex completes after its turn ended carries the late flag a hook's late call carries, so a
    fact can't cite it, while a command of the open turn doesn't."""
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)

    def command(item_id, turn_id):
        sdk(code=code, session=agent, method="item/completed", turnId=turn_id, item={
            "id": item_id, "type": "commandExecution", "command": "/bin/zsh -lc 'uv sync --locked'", "exitCode": 0})

    source(code=code, session=agent, type=EventType.user_message, title="You")
    sdk(code=code, session=agent, method="turn/started", turnId="t1")
    command("live", "t1")
    if end == "turn/completed":
        sdk(code=code, session=agent, method="turn/completed", turn={"id": "t1", "status": "completed"})
    else:
        source(code=code, session=agent, title="Task interrupted", turn_id="t1")
    command("after_its_end", "t1")
    source(code=code, session=agent, type=EventType.user_message, title="You")
    sdk(code=code, session=agent, method="turn/started", turnId="t2")
    command("in_the_next_turn", "t1")
    command("next", "t2")
    EngineEventAdapter(db_uri=db.db_uri, store=code).drain(session_id=agent.id)
    used = [(row.data["tool_use_id"], row.data.get("after_turn_end", False))
            for row in records(db=db, session=agent) if row.kind == "tool.used"]
    assert used == [("live", False), ("after_its_end", True), ("in_the_next_turn", True), ("next", False)]


def test_fast_proposal_projects_its_persisted_engine_turn(db, code, factory_work_item_project, monkeypatch):
    from cowork.factory import rule_proposals
    from cowork.factory.engine_mcp import engine_scope
    from cowork.factory.input_contracts import EngineSubmission
    from cowork.factory.prompt_origins import save_engine_input

    monkeypatch.setattr(rule_proposals, "memory_mode", lambda: "copilot")
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(db.home / "memory"))
    get_app_settings.cache_clear()
    agent = task(code=code, project=factory_work_item_project)
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.start()
    try:
        launch(db=db, task=agent)
        scope = engine_scope(db_uri=db.db_uri, session=agent)
        quote = "Check the follow-up"
        with writer_lock(db_uri=db.db_uri):
            source(code=code, session=agent, type=EventType.user_message, title="You")
            sdk(code=code, session=agent, method="turn/started", turnId="t1")
            sdk(code=code, session=agent, method="turn/completed", turn={"id": "t1", "status": "completed"})
            source(code=code, session=agent, type=EventType.user_message, title="You")
            save_engine_input(db_uri=db.db_uri, session_id=agent.id, turn_id="t2", prompt=quote,
                              submission=EngineSubmission(launch_seq=scope.launch_seq,
                                  spans=[{"origin": "typed", "start": 0, "end": len(quote)}]))
            sdk(code=code, session=agent, method="turn/started", turnId="t2")
            assert not any(r.kind == "turn.started" for r in records(db=db, session=agent))
            proposal = rule_proposals.propose(scope=scope, session_id=agent.id, args=rule_proposals.RuleProposalInput(
                slot="rules", scope="global", kind="always", text="Check every follow-up.", quote=quote,
            ))
            assert proposal["state"] == "pending"
            rows = records(db=db, session=agent)
            assert [(r.data["engine_turn_id"], r.event_id) for r in rows if r.kind == "turn.started"][-1] == (
                "t2", next(r.data["quote_turn_id"] for r in rows if r.kind == "memory.proposed"),
            )
    finally:
        adapter.close()


def test_live_capture_survives_trim_while_factory_writer_is_held(db, code, factory_work_item_project, monkeypatch):
    monkeypatch.setattr(coding_store, "MAX_EVENTS", 8)
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent, coordinator=True)
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.start()
    delivered = []
    unwatch = code.watch(session_id=agent.id, callback=lambda: delivered.append(time.monotonic()))

    def observed_turn(turn_id):
        turn_events = [
            CodingEvent(type=EventType.session, title="Agent started", phase="started", turn_id=turn_id),
            CodingEvent(type=EventType.command, item_id=f"{turn_id}-command", phase="completed"),
            *(CodingEvent(type=EventType.agent_message, text="discard this") for _ in range(11)),
            CodingEvent(type=EventType.session, turn_id=turn_id, data={"status": "completed"}),
        ]
        delays = []
        for event in turn_events:
            began = time.monotonic()
            code.append_event(agent.id, event)
            delays.append(delivered[-1] - began)
        return delays, turn_events

    try:
        source(code=code, session=agent, type=EventType.user_message, title="You")
        until(predicate=lambda: committed(db=db, session=agent, seq=1))
        baseline, free_events = observed_turn("free")
        until(predicate=lambda: committed(db=db, session=agent, seq=free_events[-1].seq))
        with writer_lock(db_uri=db.db_uri):
            began = time.monotonic()
            held, held_events = observed_turn("held")
            assert held_events[1].seq < code.events_after(agent.id)[0].seq
            time.sleep(max(0, 5 - (time.monotonic() - began)))
        until(predicate=lambda: committed(db=db, session=agent, seq=held_events[-1].seq))
        assert [r.kind for r in records(db=db, session=agent)] == [
            "session.launching", "session.started", *(["turn.started", "tool.used", "turn.ended"] * 2),
        ]
        extra = max(blocked - free for blocked, free in zip(held, baseline, strict=True))
        print(f"engine delivery maximum: free {1000 * max(baseline):.1f} ms, held {1000 * max(held):.1f} ms, "
              f"maximum additional delay {1000 * extra:.1f} ms")
        assert extra <= 0.1
    finally:
        unwatch()
        adapter.close()


def test_engine_failure_and_terminal_receipts_record_one_notification_transition(db, code, factory_work_item_project):
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You")
    sdk(code=code, session=agent, method="turn/started", turnId="turn-1")
    source(code=code, session=agent, type=EventType.error, title="Coding agent failed", phase="failed")

    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.drain(session_id=agent.id)
    adapter.drain(session_id=agent.id)
    terminal = [r for r in records(db=db, session=agent) if r.kind in {"failed", "turn.ended"}]
    assert [(r.kind, r.data["reason"], r.data["session_state_transition"]) for r in terminal] == [
        ("failed", "engine_error", "failed"), ("turn.ended", "failed", None),
    ]


@pytest.mark.parametrize(
    ("end_title", "expected_state", "will_retry"),
    [("Task interrupted", "interrupted", True), ("Task interrupted", "interrupted", False),
     ("Task stopped", "stopped", False)],
)
def test_late_codex_error_preserves_ended_turn(db, code, factory_work_item_project, end_title, expected_state, will_retry):
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    sdk(code=code, session=agent, method="turn/started", turnId="old")
    source(code=code, session=agent, title=end_title, turn_id="old")
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.drain(session_id=agent.id)
    sdk(code=code, session=agent, method="error", turnId="old", willRetry=will_retry,
        error={"message": "Model connection closed"})
    reopened_code = CodingStore(db.home / "coding")
    reopened = EngineEventAdapter(db_uri=db.db_uri, store=reopened_code)
    reopened.drain(session_id=agent.id)
    reopened.drain(session_id=agent.id)
    assert read_session_state(db_uri=db.db_uri, user_id="user", project_id=agent.project_id,
                              session_id=agent.id) == expected_state

    sdk(code=reopened_code, session=agent, method="turn/started", turnId="next")
    sdk(code=reopened_code, session=agent, method="error", turnId="old", willRetry=False,
        error={"message": "Late error from the old turn"})
    reopened.drain(session_id=agent.id)
    assert read_session_state(db_uri=db.db_uri, user_id="user", project_id=agent.project_id,
                              session_id=agent.id) == "working"
    assert [row.kind for row in records(db=db, session=agent) if row.kind in {"failed", "turn.ended"}] == ["turn.ended"]


@pytest.mark.parametrize("compaction", [False, True], ids=["reply", "compact"])
def test_codex_reconnect_leaves_turn_working_until_completion(db, code, factory_work_item_project, compaction):
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    source(code=code, session=agent, title="Agent started", phase="started", turn_id="turn",
           data={"command": "compact"} if compaction else {})
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.drain(session_id=agent.id)
    retry = sdk(code=code, session=agent, method="error", turnId="turn", willRetry=True,
                error={"message": "Reconnecting... 1/2"})
    adapter.drain(session_id=agent.id)
    assert read_session_state(db_uri=db.db_uri, user_id="user", project_id=agent.project_id,
                              session_id=agent.id) == "working"
    saved = next(event for event in code.events_after(agent.id) if event.seq == retry.seq)
    assert (saved.type, saved.text, saved.data["willRetry"]) == (EventType.error, "Reconnecting... 1/2", True)
    sdk(code=code, session=agent, method="turn/completed", turn={"id": "turn", "status": "completed"})
    adapter.drain(session_id=agent.id)
    assert read_session_state(db_uri=db.db_uri, user_id="user", project_id=agent.project_id,
                              session_id=agent.id) == "idle"
    assert not any(row.kind == "failed" for row in records(db=db, session=agent))


def test_codex_reconnect_keeps_permission_asks_open(db, code, factory_work_item_project):
    agent = task(code=code, project=factory_work_item_project)
    scope = launch(db=db, task=agent)
    sdk(code=code, session=agent, method="turn/started", turnId="turn")
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.drain(session_id=agent.id)
    rows = records(db=db, session=agent)
    launch_seq = next(row.seq for row in rows if row.kind == "session.launching")
    turn_seq = next(row.seq for row in rows if row.kind == "turn.started")
    broker = get_ask_broker(db_uri=db.db_uri)

    def open_ask(*, ask_id):
        return broker.open(
            ask=Ask(ask_id=ask_id, kind="permission", harness="codex_engine", session_id=agent.id,
                    work_item_id=scope["work_item_id"], opened_at=datetime.now(UTC), summary="Run the test?",
                    grant=Grant(type="command", command="make test"), answerable_in=["inbox", "tab"]),
            user_id="user", project_id=agent.project_id, source="engine",
            launch_seq=launch_seq, turn_seq=turn_seq, tool_name="Bash",
        )

    assert open_ask(ask_id="first")
    sdk(code=code, session=agent, method="error", turnId="turn", willRetry=True,
        error={"message": "Reconnecting... 1/2"})
    adapter.drain(session_id=agent.id)
    assert open_ask(ask_id="second")
    sdk(code=code, session=agent, method="turn/completed", turn={"id": "turn", "status": "completed"})
    adapter.drain(session_id=agent.id)
    snapshot = read_factory_state(db_uri=db.db_uri)
    assert snapshot.sessions[0].state == "needs_you"
    assert {entry.ask_id for entry in snapshot.open_asks} == {"first", "second"}


@pytest.mark.parametrize("failure", ["codex_error", "terminal_status", "queued_start"])
def test_factory_coding_failures_still_fail_the_agent(db, code, factory_work_item_project, failure):
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    sdk(code=code, session=agent, method="turn/started", turnId="turn")
    if failure == "codex_error":
        sdk(code=code, session=agent, method="error", turnId="turn", willRetry=False,
            error={"message": "Model rejected the request"})
    sdk(code=code, session=agent, method="turn/completed",
        turn={"id": "turn", "status": "completed" if failure == "queued_start" else "failed"})
    if failure == "queued_start":
        source(code=code, session=agent, type=EventType.error, title="Queued instruction could not start", phase="failed")

    EngineEventAdapter(db_uri=db.db_uri, store=code).drain(session_id=agent.id)
    assert read_session_state(db_uri=db.db_uri, user_id="user", project_id=agent.project_id,
                              session_id=agent.id) == "failed"
    rows = records(db=db, session=agent)
    assert [row.data["reason"] for row in rows if row.kind == "failed"] == (
        [] if failure == "terminal_status" else ["engine_error"]
    )
    assert [row.data["reason"] for row in rows if row.kind == "turn.ended"] == [
        "stop" if failure == "queued_start" else "failed",
    ]


def test_trimmed_legacy_turn_still_reports_nonretryable_error(db, code, factory_work_item_project, monkeypatch):
    monkeypatch.setattr(coding_store, "MAX_EVENTS", 8)
    agent = task(code=code, project=factory_work_item_project, owned=False)
    launch(db=db, task=agent)
    start = sdk(code=code, session=agent, method="turn/started", turnId="turn")
    for _ in range(24):
        source(code=code, session=agent, type=EventType.reasoning)
    sdk(code=code, session=agent, method="error", turnId="turn", willRetry=False,
        error={"message": "Model rejected the request"})
    sdk(code=code, session=agent, method="turn/completed", turn={"id": "turn", "status": "failed"})
    assert code.events_after(agent.id)[0].seq > start.seq

    EngineEventAdapter(db_uri=db.db_uri, store=code).drain(session_id=agent.id)
    rows = records(db=db, session=agent)
    assert any(row.kind == "adapter.degraded" and row.data["reason"] == "engine_log_trimmed" for row in rows)
    assert [row.data["reason"] for row in rows if row.kind == "failed"] == ["engine_error"]


def test_restart_gap_and_ended_turn_are_each_recorded_once(db, code, factory_work_item_project, monkeypatch):
    monkeypatch.setattr(coding_store, "MAX_EVENTS", 8)
    # A launch from before durable capture can have an already-trimmed Code log.
    agent = task(code=code, project=factory_work_item_project, owned=False)
    launch(db=db, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You")
    sdk(code=code, session=agent, method="turn/started", turnId="t")
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.drain(session_id=agent.id)
    for _ in range(24):
        source(code=code, session=agent, type=EventType.reasoning, text="private")
    source(code=code, session=agent, title="Task interrupted", phase="failed")
    source(code=code, session=agent, title="Task stopped", phase="completed")
    restarted = EngineEventAdapter(db_uri=db.db_uri, store=CodingStore(code.root))
    restarted.drain(session_id=agent.id)
    restarted.drain(session_id=agent.id)
    rows = records(db=db, session=agent)
    gaps = [r for r in rows if r.kind == "adapter.degraded"]
    assert len(gaps) == 1 and len(gaps[0].data["gap"]) == 2
    assert [(r.data["reason"], r.data["session_state_transition"]) for r in rows if r.kind == "turn.ended"] == [
        ("interrupted", "interrupted"),
    ]


def test_restart_replays_every_command_after_a_burst_and_releases_segments(db, code, factory_work_item_project, monkeypatch):
    monkeypatch.setattr(coding_store, "MAX_EVENTS", 64)
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.start()
    try:
        source(code=code, session=agent, type=EventType.user_message, title="You")
        until(predicate=lambda: committed(db=db, session=agent, seq=1))
        with writer_lock(db_uri=db.db_uri):
            for index in range(260):
                sdk(code=code, session=agent, method="item/completed", item={"type": "commandExecution", "id": str(index)})
            for _ in range(100):
                last = source(code=code, session=agent, type=EventType.agent_message, text="private response")
            assert code.events_after(agent.id)[0].seq > 261
            segments = code.sessions_root / agent.id / "factory-pending"
            assert list(segments.glob("*.jsonl"))
            assert all("private response" not in path.read_text() for path in segments.glob("*.jsonl"))
            # A fresh store and adapter cannot use the live reader's memory.
            restarted = EngineEventAdapter(db_uri=db.db_uri, store=CodingStore(code.root))
            restarted.drain(session_id=agent.id)
            assert committed(db=db, session=agent, seq=last.seq)
            assert not list(segments.glob("*.jsonl"))
        rows = records(db=db, session=agent)
        assert [row.data["tool_use_id"] for row in rows if row.kind == "tool.used"] == [str(i) for i in range(260)]
        assert all(row.kind != "adapter.degraded" for row in rows)
    finally:
        adapter.close()


def test_child_lifecycle_and_collaboration_count_each_child_once(db, code, factory_work_item_project):
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    source(code=code, session=agent, type=EventType.user_message, title="You")
    common = {"type": "collabAgentToolCall", "senderThreadId": "parent", "receiverThreadIds": ["child"]}
    sdk(code=code, session=agent, method="item/started", item={**common, "id": "spawn", "tool": "spawnAgent", "status": "inProgress"})
    sdk(code=code, session=agent, method="item/completed", item={**common, "id": "spawn", "tool": "spawnAgent", "status": "completed"})
    for tool in ("wait", "sendInput", "resumeAgent", "closeAgent"):
        sdk(code=code, session=agent, method="item/started", item={**common, "id": f"call-{tool}", "tool": tool, "status": "inProgress"})
    for kind in ("started", "interacted", "interrupted"):
        sdk(code=code, session=agent, method="item/completed", item={
            "type": "subAgentActivity", "kind": kind, "agentThreadId": "child", "id": f"activity-{kind}",
        })
    sdk(code=code, session=agent, method="item/started", item={
        "type": "subAgentActivity", "kind": "started", "agentThreadId": "second-child", "id": "other-activity",
    })
    sdk(code=code, session=agent, method="item/completed", item={
        **common, "id": "failure", "tool": "spawnAgent", "status": "failed", "receiverThreadIds": ["failed-child"],
    })
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.drain(session_id=agent.id)
    adapter.drain(session_id=agent.id)
    assert [r.data["agent_id"] for r in records(db=db, session=agent) if r.kind == "subagent.started"] == ["child", "second-child"]


def test_controls_replay_and_ask_inputs(db, code, factory_work_item_project):
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    received = []
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code, observe_ask=lambda ask: received.append(ask.event.seq))
    source(code=code, session=agent, type=EventType.user_message, title="You")
    for effort in ("high", None):
        values = {"model": "new", "reasoning_effort": effort, "permission_mode": PermissionMode.supervised}
        change = settings_event(task=agent, values=values)
        assert change is not None
        code.append_event(agent.id, change)
        agent = agent.model_copy(update=values)
    expected = [source(code=code, session=agent, title="Stopping task", phase="pending").seq]
    sdk(code=code, session=agent, method="turn/started", turnId="stop")
    # The engine's own interrupted turn carries its status; only a quit's marker has none.
    sdk(code=code, session=agent, method="turn/completed", turn={"id": "stop", "status": "interrupted"})
    expected += [source(code=code, session=agent, type=EventType.approval, data={"approvalId": "a"}).seq,
                 source(code=code, session=agent, title="Answer needed", data={"questionId": "q"}).seq,
                 source(code=code, session=agent, type=EventType.user_message, data={"questionId": "q"}, text="private answer").seq,
                 source(code=code, session=agent, type=EventType.command_result, title="Approval expired",
                        data={"approvalId": "a", "status": "expired"}).seq]
    source(code=code, session=agent, type=EventType.approval, data={"approvalId": "auto", "reviewer": "auto_review"})
    source(code=code, session=agent, type=EventType.command_result, title="The reviewer blocked this: rm",
           data={"approvalId": "auto-blocked", "reviewer": "auto_review", "status": "denied"})
    source(code=code, session=agent, type=EventType.command_result, title="Declined: this task is Read only",
           data={"kind": "command", "permissionMode": "read_only"})
    for item_type in ("userMessage", "contextCompaction"):
        sdk(code=code, session=agent, method="item/completed", item={"type": item_type})
    adapter.drain(session_id=agent.id)
    adapter.drain(session_id=agent.id)
    assert received == expected
    rows = records(db=db, session=agent)
    assert [r.data["reason"] for r in rows if r.kind == "turn.ended"] == ["interrupt"]
    assert not any(r.kind.startswith("ask.") for r in rows)
    assert not any(r.kind == "tool.used" for r in rows)
    assert [r.data["to_effort"] for r in rows if r.kind == "effort.changed"] == ["high", None]
    assert [r.kind for r in read_interventions(db_uri=db.db_uri, session_id=agent.id) if r.kind.endswith("change")] == [
        "model_change", "effort_change", "effort_change",
    ]
    with read_transaction(db_uri=db.db_uri) as reader:
        row = reader.get(FactorySessionRow, agent.id)
        assert row.projection["permission_mode"] == "supervised"
        assert row.projection["pick"]["effort"] is None


def test_a_questions_own_expiry_after_stop_never_ends_the_turn(db, code, factory_work_item_project):
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    source(code=code, session=agent, type=EventType.user_message, title="You", phase="completed")
    sdk(code=code, session=agent, method="turn/started", turnId="t1")
    source(code=code, session=agent, title="Stopping task", phase="pending")
    # The question's timer fired before the Stop's own cancel reached it.
    source(code=code, session=agent, title="Question cancelled", phase="completed",
           data={"questionId": "q", "status": "expired"})
    ended = sdk(code=code, session=agent, method="turn/completed", turn={"id": "t1", "status": "interrupted"})
    adapter.drain(session_id=agent.id)
    assert [(row.data["reason"], row.source_event_id) for row in records(db=db, session=agent) if row.kind == "turn.ended"] == [
        ("interrupt", f"{agent.id}:{ended.seq}"),
    ]


def test_a_manual_compact_is_a_turn_of_its_own_and_auto_compactions_count_in_their_turn(db, code, factory_work_item_project):
    """Code watches the turn Codex runs a /compact in, and marks its start and its compaction item."""
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    source(code=code, session=agent, type=EventType.user_message, title="You", text="first", phase="completed")
    sdk(code=code, session=agent, method="turn/started", turnId="t1")
    sdk(code=code, session=agent, method="turn/completed", turn={"id": "t1", "status": "completed"})
    source(code=code, session=agent, type=EventType.user_message, title="You", text="/compact", phase="completed")
    source(code=code, session=agent, title="Agent started", phase="started", turn_id="tc", data={"command": "compact"})
    for method in ("item/started", "item/completed"):
        sdk(code=code, session=agent, method=method, turnId="tc",
            item={"id": "c2", "type": "contextCompaction", "trigger": "manual"})
    source(code=code, session=agent, title="Task completed", phase="completed", turn_id="tc",
           data={"status": "completed", "factory_terminal_status": "completed"})
    source(code=code, session=agent, type=EventType.user_message, title="You", text="next", phase="completed")
    adapter.drain(session_id=agent.id)
    with read_transaction(db_uri=db.db_uri) as reader:
        cursor = reader.get(EngineAdapterCursor, agent.id)
        # The next prompt, typed after the /compact's turn ended, opens turn 3 and never reopens turn 2.
        assert (cursor.turn_index, cursor.turn_open, cursor.turn_id) == (3, True, None)
    sdk(code=code, session=agent, method="turn/started", turnId="t3")
    sdk(code=code, session=agent, method="item/completed", turnId="t3", item={"id": "c3", "type": "contextCompaction"})
    sdk(code=code, session=agent, method="turn/completed", turn={"id": "t3", "status": "completed"})
    sdk(code=code, session=agent, method="item/completed", item={"id": "late", "type": "contextCompaction"})
    adapter.drain(session_id=agent.id)

    rows = [r for r in records(db=db, session=agent) if r.kind in {"turn.started", "compacted", "turn.ended"}]
    assert [(r.kind, r.data.get("turn_index"), r.data.get("trigger"), r.data.get("engine_turn_id"), r.data.get("command"),
             r.data.get("reason")) for r in rows] == [
        ("turn.started", 1, None, "t1", None, None), ("turn.ended", 1, None, None, None, "stop"),
        ("turn.started", 2, None, "tc", "compact", None), ("compacted", None, "manual", None, None, None),
        ("turn.ended", 2, None, None, None, "stop"),
        ("turn.started", 3, None, "t3", None, None), ("compacted", None, "auto", None, None, None),
        ("turn.ended", 3, None, None, None, "stop"),
    ]
    # A prompt's turn stores no command key at all.
    assert not any("command" in r.data for r in rows if r.kind == "turn.started" and r.data["turn_index"] != 2)
    with read_transaction(db_uri=db.db_uri) as reader:
        turns = {index: reader.get(FactoryTurnRecordDataRow, (agent.id, index)) for index in (1, 2, 3)}
    assert {index: turn.compactions for index, turn in turns.items()} == {
        1: {"auto": 0, "manual": 0, "unknown": 0}, 2: {"auto": 0, "manual": 1, "unknown": 0},
        3: {"auto": 1, "manual": 0, "unknown": 0},
    }
    assert turns[2].ended_at > turns[2].began_at


def test_delayed_events_stop_at_committed_close(db, code, factory_work_item_project):
    agent = task(code=code, project=factory_work_item_project)
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    adapter.start()
    try:
        with writer_lock(db_uri=db.db_uri):
            scope = launch(db=db, task=agent, coordinator=True)
            source(code=code, session=agent, type=EventType.user_message, title="You")
            sdk(code=code, session=agent, method="turn/started", turnId="t")
            terminal = sdk(code=code, session=agent, method="turn/completed", turn={"id": "t", "status": "completed"})
            last = source(code=code, session=agent, type=EventType.usage)
            append_event(db_uri=db.db_uri, event=events.SessionEnded(**scope, source="launcher", data=events.ReasonData(reason="end_agent")))
            sdk(code=code, session=agent, method="turn/started", turnId="unowned")
        until(predicate=lambda: committed(db=db, session=agent, seq=last.seq))
    finally:
        adapter.close()
    EngineEventAdapter(db_uri=db.db_uri, store=code).drain(session_id=agent.id)
    copied = [r for r in records(db=db, session=agent) if r.source == "engine"]
    assert [r.kind for r in copied] == ["session.started", "turn.started", "turn.ended"]
    assert copied[-1].source_event_id == f"{agent.id}:{terminal.seq}"


@pytest.mark.parametrize("partitioned", [False, True])
def test_legacy_close_before_the_coding_service_starts(db, code, factory_work_item_project, monkeypatch, partitioned):
    monkeypatch.setattr(get_app_settings().coding, "root_dir", str(code.root))
    monkeypatch.setattr(engine_events, "tenant_scope_required", lambda: partitioned)
    agent = task(code=code, project=factory_work_item_project, owned=False)
    scope = launch(db=db, task=agent)
    with write_transaction(db_uri=db.db_uri) as writer:
        # Existing launches have no window when the migration first runs.
        writer.delete(writer.exec(select(EngineAdapterWindow)).one())
    source(code=code, session=agent, type=EventType.user_message, title="You")
    sdk(code=code, session=agent, method="turn/started", turn={"id": "legacy-start"})
    append_event(db_uri=db.db_uri, event=events.SessionEnded(
        **scope, source="launcher", data=events.ReasonData(reason="end_agent"),
    ))
    sdk(code=code, session=agent, method="turn/started", turn={"id": "unowned"})
    EngineEventAdapter(db_uri=db.db_uri, store=code).drain(session_id=agent.id)
    copied = [r for r in records(db=db, session=agent) if r.source == "engine"]
    if partitioned:
        assert copied == []
    else:
        assert [r.kind for r in copied] == ["session.started", "turn.started"]
        assert copied[-1].data["engine_turn_id"] == "legacy-start"


def test_retry_retains_later_transitions_even_when_disk_has_trimmed_them(db, code, factory_work_item_project, monkeypatch):
    monkeypatch.setattr(coding_store, "MAX_EVENTS", 8)
    agent = task(code=code, project=factory_work_item_project)
    launch(db=db, task=agent)
    def fail(_):
        raise RuntimeError("injected rollback")

    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code, observe_ask=fail)
    code.on_event_written = adapter.signal
    source(code=code, session=agent, type=EventType.user_message, title="You")
    sdk(code=code, session=agent, method="turn/started", turnId="t")
    source(code=code, session=agent, type=EventType.approval, data={"approvalId": "a"})
    with pytest.raises(RuntimeError, match="injected rollback"):
        adapter.drain(session_id=agent.id)
    sdk(code=code, session=agent, method="item/completed", item={"type": "commandExecution", "id": "cmd"})
    for _ in range(16):
        source(code=code, session=agent, type=EventType.usage)
    sdk(code=code, session=agent, method="turn/completed", turn={"id": "t", "status": "completed"})
    adapter.observe_ask = None
    adapter.drain(session_id=agent.id)
    adapter.drain(session_id=agent.id)
    assert [r.kind for r in records(db=db, session=agent)] == [
        "session.launching", "session.started", "turn.started", "tool.used", "turn.ended",
    ]


@pytest.mark.parametrize("first_close", [None, "Agent disconnected", "Cowork restarted"])
@pytest.mark.parametrize(("title", "status", "kept"), [
    # Code writes the first as Cowork quits, and at the next start after a crash. The second is the user's Stop.
    # The third is a quit, or a crash, while that Stop was still stopping the turn.
    ("Task interrupted", None, True), ("Task stopped", None, False), ("stopping, then Task interrupted", None, False),
    ("Task completed", "completed", False),
])
def test_a_question_that_a_quit_or_a_crash_cut_stays_in_the_inbox(
    db, code, factory_work_item_project, title, status, kept, first_close,
):
    """The question may close before the turn's end reaches the Factory: its bridge disconnects as the engine dies, or
    Cowork's next start closes it."""
    agent = task(code=code, project=factory_work_item_project)
    scope = launch(db=db, task=agent)
    adapter = EngineEventAdapter(db_uri=db.db_uri, store=code)
    source(code=code, session=agent, type=EventType.user_message, title="You")
    sdk(code=code, session=agent, method="turn/started", turnId="t")
    adapter.drain(session_id=agent.id)

    def ask(ask_id, *, source):
        with write_transaction(db_uri=db.db_uri) as writer:
            opened, _ = record_opening_in_transaction(
                db=writer, user_id="user", project_id=agent.project_id, source=source, tool_name="ask_user",
                ask=Ask(ask_id=ask_id, kind="question", session_id=agent.id, work_item_id=scope["work_item_id"],
                        harness="codex_engine", summary="Which side?", questions=[AskQuestion(text="Which side?")],
                        answerable_in=["inbox"], expiry_effect="no_answer"),
            )
            assert opened is not None

    ask("question", source="mcp")
    if first_close is not None:
        get_ask_broker(db_uri=db.db_uri).withdraw(ask_id="question", reason=first_close)
    # The engine's own question closes with its turn, and its Chat shows it.
    ask("engine-question", source="engine")
    if title.startswith("stopping"):
        source(code=code, session=agent, title=STOPPING_TASK)
        title = "Task interrupted"
    source(code=code, session=agent, title=title, phase="failed", data={"status": status} if status else {})
    for _ in range(2):
        adapter.drain(session_id=agent.id)
    with read_transaction(db_uri=db.db_uri) as reader:
        cards = reader.exec(select(AskRow).where(AskRow.kind == "kept_ask")).all()
    assert [(card.kept_from, card.state, card.kept["cut"]) for card in cards] == (
        [("question", "open", "quit")] if kept else [])


async def test_quit_while_native_start_is_outstanding(api, body, local_engine, factory_home, monkeypatch):
    service, engine = local_engine
    release = threading.Event()
    start_turn = FakeSession.start_turn
    def delayed_start(runtime, prompt, attachments):
        turn_id = start_turn(runtime, prompt, attachments)
        assert release.wait(timeout=10)
        return turn_id

    monkeypatch.setattr(FakeSession, "start_turn", delayed_start)
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())
    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        try:
            assert launched.status_code == 200, launched.text
            assert await asyncio.to_thread(engine.started.wait, 5)
            assert service.prepare_shutdown() == 1
        finally:
            release.set()
        await asyncio.to_thread(wait_for_turn_thread, session_id)
    agent = service.get_session(session_id)
    assert agent.status == "interrupted" and agent.active_turn_id is None
    restarted = EngineEventAdapter(db_uri=factory_home.db_uri, store=CodingStore(service.store.root))
    restarted.drain(session_id=session_id)
    rows = records(db=factory_home, session=agent)
    assert [r.data["reason"] for r in rows if r.kind == "turn.ended"] == ["interrupted"]
    assert not any(r.kind == "turn.started" for r in rows)
    assert read_session_state(db_uri=factory_home.db_uri, user_id=OWNER, project_id=body["project_id"], session_id=session_id) == "interrupted"


async def test_stop_now_cancels_the_running_engine_turn(api, body, local_engine, factory_home):
    service, engine = local_engine
    engine.block_until_release = True
    engine.release_timeout = 30
    engine.block_until_cancel = True
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())

    def observed(kind):
        return [r for r in events_after(db_uri=factory_home.db_uri, after=0)
                if r.session_id == session_id and r.kind == kind]

    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        try:
            assert launched.status_code == 200, launched.text
            await asyncio.to_thread(until, predicate=lambda: observed("turn.started"))
            target = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id})
            assert target.status_code == 200, target.text
            command, = target.json()["commands"]
            assert command["engine_turn_id"] == service.get_session(session_id).active_turn_id == "turn-1"
            async def observe(outcome):
                response = await client.post(STOP_OBSERVATION_PATH, headers=DESKTOP, json={
                    "session_id": session_id, "attempt_id": command["attempt_id"], "outcome": outcome,
                    "at": datetime.now(UTC).isoformat(),
                })
                assert response.status_code == 204, response.text

            await observe("authorized")
            endpoint = f"/api/v1/coding/sessions/{session_id}/cancel"
            stale = await client.post(endpoint, headers=WINDOW, json={"expected_turn_id": "earlier"})
            assert stale.status_code == 409 and engine.cancels == []
            cancel = await client.post(endpoint, headers=WINDOW, json={"expected_turn_id": command["engine_turn_id"]})
            assert cancel.status_code == 200, cancel.text
            assert engine.cancels == ["turn-1"]
            await observe("dispatched")
        finally:
            engine.release_events.set()
        await asyncio.to_thread(until, predicate=lambda: observed("stopped"))
        assert [(r.data["reason"], r.data["session_state_transition"]) for r in observed("turn.ended")] == [
            ("interrupt", None),
        ]
        assert len(observed("turn.started")) == len(observed("stopped")) == 1


async def test_factory_chat_followup_and_quit_track_the_running_engine(api, body, local_engine, factory_home):
    from cowork.factory.prompt_origins import engine_steer_inputs
    from tests.factory.test_start_box import START

    service, engine = local_engine
    engine.block_until_release = True
    engine.release_timeout = 30
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    session_id = str(uuid4())
    uri = factory_home.db_uri
    def row_state():
        return read_session_state(db_uri=uri, user_id=OWNER, project_id=body["project_id"], session_id=session_id)

    async with api as client:
        receipt = await _start(client=client, body=body)
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
        try:
            assert launched.status_code == 200, launched.text
            await asyncio.to_thread(until, predicate=lambda: row_state() == "working")
            engine.release_events.set()
            await asyncio.to_thread(until, predicate=lambda: row_state() == "idle")
            endpoint = f"/api/v1/coding/sessions/{session_id}"
            picked = await client.patch(endpoint, headers=WINDOW, json={"model": "next-model", "reasoning_effort": "high"})
            assert picked.status_code == 200, picked.text
            engine.release_events.clear()
            typed = {"spans": [{"origin": "typed", "start": 0, "end": 5}]}
            sent = await client.post(f"{endpoint}/turns", headers=START,
                                     json={"prompt": "Check the follow-up", "factory_input": typed})
            assert sent.status_code == 200, sent.text
            await asyncio.to_thread(until, predicate=lambda: row_state() == "working")
            steer = await client.post(f"{endpoint}/steer", headers=START,
                                      json={"prompt": "Focus on the tests", "factory_input": typed})
            assert steer.status_code == 200, steer.text
            assert engine.steers == [("turn-2", "Focus on the tests")]
            started = [r for r in events_after(db_uri=uri, after=0) if r.kind == "turn.started" and r.session_id == session_id]
            assert [span["origin"] for span in started[0].data["spans"]] == ["start_line"]
            assert started[1].data["prompt"] == "Check the follow-up"
            assert started[1].data["spans"] == typed["spans"]
            with read_transaction(db_uri=uri) as db:
                steers = engine_steer_inputs(db=db, launch_seq=launched.json()["launch_seq"], engine_turn_id="turn-2")
                assert [(s.prompt, s.spans[0].end) for s in steers] == [("Focus on the tests", 5)]
                assert not engine_steer_inputs(db=db, launch_seq=launched.json()["launch_seq"], engine_turn_id="turn-1")
            await asyncio.to_thread(until, predicate=lambda: [
                r.kind for r in read_interventions(db_uri=uri, session_id=session_id)
            ] == ["model_change", "effort_change", "redirect"])
            await asyncio.to_thread(service.close_all)
        finally:
            engine.release_events.set()
    EngineEventAdapter(db_uri=uri, store=service.store).drain(session_id=session_id)
    assert row_state() == "interrupted"
    assert [r.data["reason"] for r in events_after(db_uri=uri, after=0)
            if r.session_id == session_id and r.kind == "turn.ended"] == ["stop", "interrupted"]


@pytest.mark.parametrize("folder", [r"C:\Users\jo\.cowork", "/Users/josé/.cowork", "/Users/jo (work)/.cowork"])
def test_the_desktops_store_is_known_by_the_url_its_engine_shows(monkeypatch, folder):
    """An engine's URL escapes characters the setting holds as they are, such as a Windows drive's colon."""
    uri = f"sqlite:///{folder}/cowork.db"
    monkeypatch.setattr(get_app_settings().database, "uri", uri)
    shown = str(create_engine(uri).url)
    assert shown != uri
    assert engine_events.serves_desktop_store(db_uri=shown)
    assert not engine_events.serves_desktop_store(db_uri="sqlite:////tmp/other/cowork.db")
