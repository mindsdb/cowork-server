"""End agent and the hosted process: a spawn for a launch the user ended is
refused, and the exit that follows End agent leaves the agent Ended.

The user's end is the launcher ``session.ended`` with reason ``end_agent``
that ``cowork.factory.session_end.end_session`` stores, which
``tests/factory/test_session_end.py`` pins. These tests append that event
directly, then drive ``record_spawned`` and ``record_exit`` as desktop main's
hosted-tab routes do.
"""

from dataclasses import dataclass
from uuid import uuid4

import pytest

from cowork.factory import events as ev
from cowork.factory.contract import HostedTabExit, HostedTabSpawned
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.hosted_tabs import LaunchEnded, record_exit, record_spawned
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryHostedTab
from cowork.factory.session_rows import read_session_state
from cowork.factory.write_path import read_transaction

OWNER = "owner"
PID = 42


@dataclass(frozen=True)
class Store:
    db_uri: str
    project_id: str


@pytest.fixture
def store(factory_home, factory_work_item_project) -> Store:
    run_factory_migrations(db_uri=factory_home.db_uri)
    return Store(db_uri=factory_home.db_uri, project_id=factory_work_item_project)


def _scope(*, store: Store, session_id: str) -> dict:
    return {"user_id": OWNER, "project_id": store.project_id, "session_id": session_id, "harness": "claude_code"}


def _launch(*, store: Store, session_id: str) -> int:
    """Append a launch and answer its sequence, which a spawn after a relaunch names."""
    return append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        **_scope(store=store, session_id=session_id), source="launcher", data=ev.SessionLaunchingData(
            name="start-work-1", flow_agent="start_work", mode="manual", launch_mode="own_login",
        ),
    )).row.seq


def _started(*, store: Store, session_id: str) -> None:
    append_event(db_uri=store.db_uri, event=ev.SessionStarted(
        **_scope(store=store, session_id=session_id), source="hook", data=ev.SessionStartedData(cwd="/repo"),
    ))


def _end(*, store: Store, session_id: str, source: str = "launcher", reason: str = ev.END_AGENT_REASON) -> None:
    append_event(db_uri=store.db_uri, event=ev.SessionEnded(
        **_scope(store=store, session_id=session_id), source=source, data=ev.ReasonData(reason=reason),
    ))


def _spawn(*, store: Store, session_id: str, pid: int = PID, launch_seq: int | None = None) -> None:
    record_spawned(db_uri=store.db_uri, session_id=session_id, spawned=HostedTabSpawned(
        harness_session_id=session_id, pid=pid, cwd="/repo", worktree=None, extra_dirs=[],
        resume_effort=None, permission_pick=None, cowork_tools="flags",
    ), expected_seq=launch_seq)


def _exit(*, store: Store, session_id: str, exit_code: int | None) -> None:
    record_exit(db_uri=store.db_uri, session_id=session_id, exited=HostedTabExit(
        quitting=False, exit_code=exit_code, pid=PID,
    ))


def _hosted_tab(*, store: Store, session_id: str) -> FactoryHostedTab | None:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(FactoryHostedTab, session_id)


def _state(*, store: Store, session_id: str) -> str | None:
    return read_session_state(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, session_id=session_id)


def _terminal(*, store: Store) -> list[tuple[str, str]]:
    return [
        (event.kind, event.source) for event in events_after(db_uri=store.db_uri, after=0)
        if event.kind in ("failed", "interrupted", "session.ended")
    ]


def test_a_spawn_for_a_launch_end_agent_ended_is_refused_and_writes_no_row(store):
    """The user ends a Starting agent before desktop main registers its process."""
    session = str(uuid4())
    _launch(store=store, session_id=session)
    _end(store=store, session_id=session)

    with pytest.raises(LaunchEnded):
        _spawn(store=store, session_id=session)
    assert _hosted_tab(store=store, session_id=session) is None


def test_a_repeated_spawn_after_end_agent_is_refused_and_keeps_the_registered_row(store):
    """A spawn whose answer desktop main never saw is sent again after the end.
    The refusal tells main the agent ended, and the row keeps its pid for the
    exit. End agent's own write also closes the row, which
    ``tests/factory/test_session_end.py`` pins; this test appends the end alone."""
    session = str(uuid4())
    _launch(store=store, session_id=session)
    _spawn(store=store, session_id=session)
    _end(store=store, session_id=session)

    with pytest.raises(LaunchEnded):
        _spawn(store=store, session_id=session, pid=PID + 1)
    row = _hosted_tab(store=store, session_id=session)
    assert (row.pid, row.closed_at) == (PID, None)


def test_a_relaunch_after_end_agent_registers_its_spawn(store):
    session = str(uuid4())
    _launch(store=store, session_id=session)
    _end(store=store, session_id=session)
    relaunch = _launch(store=store, session_id=session)

    _spawn(store=store, session_id=session, launch_seq=relaunch)
    row = _hosted_tab(store=store, session_id=session)
    assert (row.pid, row.closed_at) == (PID, None)


def test_a_hook_end_that_claims_end_agent_refuses_no_spawn(store):
    session = str(uuid4())
    _launch(store=store, session_id=session)
    _end(store=store, session_id=session, source="hook")

    _spawn(store=store, session_id=session)
    assert _hosted_tab(store=store, session_id=session).pid == PID


@pytest.mark.parametrize(("hook_end_between", "terminal"), [
    (False, [("session.ended", "launcher")]),
    (True, [("session.ended", "launcher"), ("session.ended", "hook")]),
])
def test_the_exit_after_end_agent_leaves_the_agent_ended(store, hook_end_between, terminal):
    """Desktop main's order for End agent: the sidecar stores the end, then main
    stops the process and posts its exit with no exit code. Claude Code's own
    SessionEnd hook can land between the two."""
    session = str(uuid4())
    _launch(store=store, session_id=session)
    _spawn(store=store, session_id=session)
    _started(store=store, session_id=session)
    _end(store=store, session_id=session)
    if hook_end_between:
        _end(store=store, session_id=session, source="hook", reason="other")

    _exit(store=store, session_id=session, exit_code=None)

    assert _terminal(store=store) == terminal
    assert _state(store=store, session_id=session) == "done"
    row = _hosted_tab(store=store, session_id=session)
    assert (row.pid, row.exit_code) == (None, None) and row.closed_at is not None


def test_a_failed_exit_after_a_hook_end_that_claims_end_agent_still_reads_failed(store):
    """Only the launcher's end is the user's click, so the process's failed
    exit after a hook's ``end_agent`` is recorded, and the agent reads Failed."""
    session = str(uuid4())
    _launch(store=store, session_id=session)
    _spawn(store=store, session_id=session)
    _started(store=store, session_id=session)
    _end(store=store, session_id=session, source="hook")

    _exit(store=store, session_id=session, exit_code=1)

    failures = [event for event in events_after(db_uri=store.db_uri, after=0) if event.kind == "failed"]
    assert [(event.source, event.data["reason"], event.data["exit_code"]) for event in failures] == [
        ("launcher", "process_exit", 1),
    ]
    assert _state(store=store, session_id=session) == "failed"
