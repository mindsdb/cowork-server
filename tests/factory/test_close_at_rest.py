"""Which agents a close lists, over every session state, harness and action (``agent_rest.agent_hold``).

Only an Idle agent that nothing will start again leaves the list, and the close ends it once its Undo toast is gone.
Every agent that works or waits on the person stays listed."""

from datetime import UTC, datetime, timedelta
from typing import get_args
from uuid import uuid4

import pytest

from cowork.factory import events as ev
from cowork.factory.contract import SessionCloseEnd
from cowork.factory.event_stream import append_event
from cowork.factory.lifecycle_contracts import Confirmation, LifecycleResult
from cowork.factory.lifecycle_receipt import read_receipt
from cowork.factory.models import (
    AskRow, FactorySendRecordRow, FactorySessionRow, FactoryWorkItemRow, LibraryTraySendRow,
)
from cowork.factory.session_end import end_session
from cowork.factory.session_state import SessionProjection, SessionState
from cowork.factory.tray_contracts import TraySendState
from cowork.factory.work_item_close_ends import CLOSE_UNDO_GRACE, ending_agents
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_item_lifecycle import transition
from cowork.factory.work_items import create_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_session_end
from tests.factory.test_session_end import OWNER, Store, launch, open_ask, settle
from tests.factory.tray_setup import write

store = test_session_end.store

HARNESSES = ("claude_code", "codex_tab", "codex_engine", "anton")
ENDED_TURN = ("stopped", "failed", "interrupted", "done")
#: What each Idle agent still has to do or wait for.
GUARDS = {
    "wakeup": {"pending_wakeups": 1}, "background task": {"background_tasks": 1}, "cron": {"recurring_crons": 1},
    "deleted turn": {"deleted_turn_index": 2},
}


def _agent(store: Store, harness: str, state: str, **projection) -> tuple[Store, str]:
    """An agent of its own work item, in ``state``."""
    item = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                            item=WorkItemCreate(title=f"{harness} {state}"))
    mine = Store(store.db_uri, store.project_id, item.id)
    session_id, _ = launch(mine, harness=harness)
    join_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=item.id, session_id=session_id)
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).state = "in_progress"
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, "state": state, **projection}
    return mine, session_id


def _close(store: Store, action: str = "done") -> LifecycleResult:
    return transition(db_uri=store.db_uri, owner=OWNER, ids=[store.work_item_id], action=action, choice=Confirmation())


def _listed(store: Store, action: str = "done") -> dict[str, str]:
    return {agent.session_id: agent.doing for agent in _close(store, action).running_agents}


@pytest.mark.parametrize("action", ["done", "drop"])
@pytest.mark.parametrize("harness", HARNESSES)
def test_a_close_lists_every_agent_but_one_at_rest(store, harness, action):
    listed = {}
    for state in get_args(SessionState):
        mine, session_id = _agent(store, harness, state)
        listed[state] = _listed(mine, action).get(session_id)
    waits = {"needs_you", "waiting_on_trust", "waiting_on_approval", "waiting_on_setup"}
    assert listed == {state: None if state in ("idle", *ENDED_TURN) else "needs_you" if state in waits else "working"
                      for state in get_args(SessionState)}


@pytest.mark.parametrize("harness", HARNESSES)
def test_an_idle_agent_that_something_will_start_again_stays_listed(store, harness):
    listed = {}
    for guard, projection in GUARDS.items():
        mine, session_id = _agent(store, harness, "idle", **projection)
        listed[guard] = _listed(mine).get(session_id)
    assert listed == dict.fromkeys(GUARDS, "working")


@pytest.mark.parametrize(("launch_offset", "listed"), [(0, True), (-1, False)], ids=["this launch", "an earlier one"])
def test_text_in_desktop_mains_queue_keeps_its_launch_listed(store, launch_offset, listed):
    mine, session_id = _agent(store, "claude_code", "idle")
    now = datetime.now(UTC)
    with write_transaction(db_uri=store.db_uri) as db:
        seq = db.get(FactorySessionRow, session_id).projection["launch_seq"]
        db.add(FactorySendRecordRow(
            record_id=f"rec_{uuid4().hex}", owner_user_id=OWNER, project_id=store.project_id, session_id=session_id,
            agent_name="build", harness="claude_code", box="chat_view", state="queued", text="Go on",
            launch_seq=seq + launch_offset, created_at=now, updated_at=now,
        ))
    assert _listed(mine) == ({session_id: "working"} if listed else {})


@pytest.mark.parametrize("action", ["done", "drop"])
def test_an_open_ask_of_its_own_keeps_an_idle_agent_listed_as_needing_the_person(store, action):
    """A relaunch leaves a submitted sign-off open under a row that reads Idle, so the state alone can't decide."""
    mine, session_id = _agent(store, "claude_code", "idle")
    open_ask(mine, session_id, "question", ask_id=f"question-{uuid4().hex[:8]}")
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, "state": "idle"}
    assert _listed(mine, action) == {session_id: "needs_you"}


def _answered(store: Store, session_id: str, kind: str, decision: str, *, ago: timedelta = timedelta(0), **fields) -> str:
    """An ask of the Codex engine agent that the person answered ``ago``, under an Idle row."""
    ask_id = open_ask(store, session_id, "question", harness="codex_engine")
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(AskRow, ask_id)
        row.kind, row.source = kind, "sidecar"
        for name, value in fields.items():
            setattr(row, name, value)
    settle(store, ask_id, decision)
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(AskRow, ask_id).answered_at = datetime.now(UTC) - ago
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, "state": "idle", "blocking_asks": {}}
    return ask_id


def _turn(store: Store, session_id: str) -> None:
    """A whole turn of the Codex engine agent, which leaves it Idle."""
    envelope = {"user_id": OWNER, "project_id": store.project_id, "session_id": session_id,
                "work_item_id": store.work_item_id, "harness": "codex_engine", "source": "engine"}
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **envelope, data=ev.TurnStartedData(turn_index=1, opened_by="user")))
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, "state": "idle"}


PLAN = {"handoff": {"kind": "plan", "flow_agent": "build", "report_written": False}}
SIGNED = {"handoff": {"kind": "sign_off", "flow_agent": "build", "report_written": True, "continue_line": True}}


@pytest.mark.parametrize(("decision", "claimed", "ran", "listed"), [
    ("approve_review_edits", False, False, True), ("approve_review_edits", True, False, True),
    ("approve_review_edits", True, True, False), ("keep_planning", False, False, False),
], ids=["no key yet", "claimed, no turn yet", "building done", "plan sent back"])
def test_an_approved_engine_plan_keeps_its_writer_listed_until_its_build_turn_runs(store, decision, claimed, ran, listed):
    mine, session_id = _agent(store, "codex_engine", "idle")
    ask_id = _answered(mine, session_id, "plan_review", decision, ago=timedelta(minutes=2), **PLAN)
    if claimed:
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(AskRow, ask_id).go_used_at = datetime.now(UTC)
    if ran:
        _turn(mine, session_id)
    assert _listed(mine) == ({session_id: "working"} if listed else {})


@pytest.mark.parametrize(("ago", "ran", "doing"), [
    (timedelta(seconds=5), False, "working"), (timedelta(minutes=2), False, "needs_you"), (timedelta(minutes=2), True, None),
], ids=["on its way", "Continue offered", "read"])
def test_a_sign_off_line_keeps_its_agent_listed_until_a_turn_reads_it(store, ago, ran, doing):
    mine, session_id = _agent(store, "codex_engine", "idle")
    _answered(mine, session_id, "sign_off", "sign_off", ago=ago, **SIGNED)
    if ran:
        _turn(mine, session_id)
    assert _listed(mine) == ({session_id: doing} if doing else {})


@pytest.mark.parametrize("harness", HARNESSES)
def test_an_agent_whose_step_a_restart_cut_needs_the_persons_continue(store, harness):
    mine, session_id = _agent(store, harness, "idle", interrupted_step_at=datetime.now(UTC).isoformat())
    assert _listed(mine) == {session_id: "needs_you"}


def test_library_notes_on_their_way_keep_their_writer_listed(store):
    listed = set()
    for state in get_args(TraySendState):
        mine, session_id = _agent(store, "claude_code", "idle")
        page = write(db_uri=store.db_uri, session_id=session_id, owner=OWNER, project=store.project_id, title=state)
        now = datetime.now(UTC)
        with write_transaction(db_uri=store.db_uri) as db:
            db.add(LibraryTraySendRow(
                send_id=f"snd_{uuid4().hex}", owner_user_id=OWNER, project_id=store.project_id, page_id=page.page_id,
                session_id=session_id, agent_name="build", harness="claude_code", state=state, inline=True, note_count=1,
                parts=[], spans=[], created_at=now, updated_at=now,
            ))
        if _listed(mine) == {session_id: "working"}:
            listed.add(state)
    assert listed == {"sending", "queued", "typed", "next_step"}


@pytest.mark.parametrize("state", ["idle", "stopped"])
@pytest.mark.parametrize("harness", ["codex_engine", "anton"])
def test_a_close_ends_an_agent_that_runs_no_process(store, harness, state):
    mine, session_id = _agent(store, harness, state)
    result = _close(mine)
    assert result.closed and result.undo_token
    with read_transaction(db_uri=store.db_uri) as db:
        receipt = read_receipt(stored=db.get(FactoryWorkItemRow, mine.work_item_id).lifecycle_receipt)
        inside, later = ending_agents(session=db, owner=OWNER, at=receipt.closed_at + CLOSE_UNDO_GRACE - timedelta(seconds=1))
        due, _ = ending_agents(session=db, owner=OWNER, at=receipt.closed_at + CLOSE_UNDO_GRACE)
    assert (inside, later) == ([], True)
    assert [agent.session_id for agent in due] == [session_id]

    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactoryWorkItemRow, mine.work_item_id)
        row.lifecycle_receipt = {**row.lifecycle_receipt, "closed_at": (receipt.closed_at - CLOSE_UNDO_GRACE).isoformat()}
    end_session(db_uri=store.db_uri, session_id=session_id,
                close=SessionCloseEnd(work_item_id=mine.work_item_id, launch_seq=due[0].launch_seq))
    with read_transaction(db_uri=store.db_uri) as db:
        assert SessionProjection.model_validate(db.get(FactorySessionRow, session_id).projection).state == "done"
        assert ending_agents(session=db, owner=OWNER, at=receipt.closed_at + CLOSE_UNDO_GRACE) == ([], False)
