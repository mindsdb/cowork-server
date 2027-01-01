"""When the window may start a running Claude Code agent again for the picks it saved
(``SnapshotSessionRow.picks_restart_due``), and what the agent's process runs on until then (``SessionRow.runs_on``).

The start again ends the agent's process, so each case that must wait names something that end would cut."""

from datetime import UTC, datetime, timedelta
from typing import get_args
from uuid import uuid4

import pytest

from cowork.factory.agent_rest import picks_restart_due
from cowork.factory.contract import HostedTabExit, RelaunchRequest
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.models import FactorySendRecordRow, FactorySessionRow, LibraryTraySendRow
from cowork.factory.relaunch import relaunch
from cowork.factory.schemas import SnapshotSessionRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.session_stops import StopAttempt
from cowork.factory.snapshot import read_factory_state
from cowork.factory.tray_contracts import TraySendState
from cowork.factory.tray_joins import SUBMIT_CHECK
from cowork.factory.write_path import write_transaction
from tests.factory.test_launch_go import OWNER, Store, store  # noqa: F401
from tests.factory.test_session_end import open_ask
from tests.factory.test_session_picks import (
    HAIKU, OPUS, SONNET, Agent, launched, picked, respawned, restored, stop,
)
from tests.factory.test_stop_effort import send
from tests.factory.tray_setup import write


#: A Stop that waits for the running turn's end.
STOP = StopAttempt(id="stop_1", phase="awaiting_turn_end", requested_at=datetime.now(UTC), turn_index=1,
                   deferred=False).model_dump(mode="json")


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


def row_of(store: Store, agent: Agent, *, owner: str | None = OWNER) -> SnapshotSessionRow:
    (row,) = [row for row in read_factory_state(db_uri=store.db_uri, owner_user_id=owner).sessions
              if row.session_id == agent.session_id]
    return row


def due(store: Store, agent: Agent) -> bool:
    """The rule itself, without the snapshot's own skip of the agents it can't hold for."""
    with write_transaction(db_uri=store.db_uri) as db:
        projection = SessionProjection.model_validate(db.get(FactorySessionRow, agent.session_id).projection)
        return picks_restart_due(session=db, owner=OWNER, agent=projection)


def running(store: Store, agent: Agent) -> tuple[str | None, str | None, bool] | None:
    on = row_of(store, agent).runs_on
    return None if on is None else (on.model, on.effort, on.ultracode)


def project(store: Store, agent: Agent, **fields) -> None:
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, agent.session_id)
        row.projection = {**row.projection, **fields}


async def idle_with_a_pick(store: Store) -> Agent:
    agent = launched(store)
    stop(agent, "high")
    await picked(store=store, agent=agent, model=SONNET, effort="low", ultracode=True)
    return agent


async def test_a_pick_during_a_turn_waits_for_the_turns_end(store):
    agent = launched(store)
    assert running(store, agent) is None
    send(capability=agent.capability, kind="UserPromptSubmit", conversation=agent.conversation, prompt="go on")
    await picked(store=store, agent=agent, model=SONNET, effort="low", ultracode=True)
    row = row_of(store, agent)
    assert (row.pick.model, row.pick.effort, row.pick.ultracode) == (SONNET, "low", True)
    assert running(store, agent) == (OPUS, "high", False)
    assert not row.picks_restart_due

    send(capability=agent.capability, kind="Stop", conversation=agent.conversation, effort={"level": "high"})
    assert row_of(store, agent).picks_restart_due
    assert running(store, agent) == (OPUS, "high", False)


async def test_the_start_again_takes_the_picks(store):
    agent = await idle_with_a_pick(store)
    answer, resumed = restored(store, agent)
    assert (answer.resume_model, answer.resume_effort, answer.ultracode) == (SONNET, "low", True)
    assert running(store, resumed) is None
    assert not row_of(store, resumed).picks_restart_due


async def test_a_pick_back_to_what_runs_waits_for_nothing(store):
    agent = await idle_with_a_pick(store)
    await picked(store=store, agent=agent, model=OPUS, effort="high", ultracode=False)
    assert running(store, agent) is None
    assert not row_of(store, agent).picks_restart_due


async def test_an_agent_with_no_saved_pick_is_never_due(store):
    agent = launched(store)
    stop(agent, "high")
    stop(agent, "low")
    assert not row_of(store, agent).picks_restart_due
    assert not due(store, agent)


async def test_a_model_typed_in_the_terminal_moves_the_pick_and_what_runs(store):
    agent = await idle_with_a_pick(store)
    send(capability=agent.capability, kind="PostModelSwitch", conversation=agent.conversation, source="command",
         from_model=OPUS, to_model=HAIKU)
    assert row_of(store, agent).pick.model == HAIKU
    assert running(store, agent) == (HAIKU, "high", False)
    assert row_of(store, agent).picks_restart_due


@pytest.mark.parametrize("cut", [
    {"background_tasks": 1}, {"pending_wakeups": 1}, {"recurring_crons": 1}, {"deleted_turn_index": 2},
    {"state": "working"}, {"state": "needs_you"}, {"state": "waiting_outside"}, {"state": "limit_reached"},
    {"state": "starting"}, {"state": "stopping"}, {"state": "stopped"}, {"state": "failed"}, {"state": "done"},
    {"stop_attempt": STOP},
], ids=lambda cut: " ".join(f"{key} {value}" for key, value in cut.items() if key != "stop_attempt") or "stop_attempt")
async def test_the_restart_waits_for_what_it_would_cut(store, cut):
    agent = await idle_with_a_pick(store)
    assert row_of(store, agent).picks_restart_due
    project(store, agent, **cut)
    assert not row_of(store, agent).picks_restart_due
    assert not due(store, agent)


async def test_an_open_ask_holds_the_restart(store):
    agent = await idle_with_a_pick(store)
    open_ask(store, agent.session_id, "question")
    assert not row_of(store, agent).picks_restart_due
    # A relaunch leaves a submitted sign-off open under an Idle row.
    project(store, agent, state="idle")
    assert not row_of(store, agent).picks_restart_due


def text(store: Store, agent: Agent, *, state: str, ago: timedelta | None = None) -> None:
    now = datetime.now(UTC)
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactorySessionRow, agent.session_id)
        db.add(FactorySendRecordRow(
            record_id=f"rec_{uuid4().hex}", owner_user_id=OWNER, project_id=store.project_id,
            session_id=agent.session_id, agent_name="build", harness="claude_code", box="chat_view", state=state,
            text="Go on", launch_seq=row.projection["launch_seq"], created_at=now, updated_at=now,
            written_at=None if ago is None else now - ago,
        ))


@pytest.mark.parametrize(("sent", "due"), [
    ({"state": "queued"}, True),
    ({"state": "written", "ago": timedelta(0)}, False),
    ({"state": "written", "ago": SUBMIT_CHECK + timedelta(seconds=5)}, True),
], ids=["queued", "just typed", "typed long ago"])
async def test_a_queued_message_goes_to_the_new_process_and_a_typed_one_keeps_its_own(store, sent, due):
    agent = await idle_with_a_pick(store)
    text(store, agent, **sent)
    assert row_of(store, agent).picks_restart_due is due


async def test_library_notes_hold_the_restart_only_while_the_process_has_them(store):
    agent = await idle_with_a_pick(store)
    page = write(db_uri=store.db_uri, session_id=agent.session_id, owner=OWNER, project=store.project_id, title="Notes")
    send_id, now, held = f"snd_{uuid4().hex}", datetime.now(UTC), set()
    with write_transaction(db_uri=store.db_uri) as db:
        db.add(LibraryTraySendRow(
            send_id=send_id, owner_user_id=OWNER, project_id=store.project_id, page_id=page.page_id,
            session_id=agent.session_id, agent_name="build", harness="claude_code", state="queued", inline=True,
            note_count=1, parts=[], spans=[], created_at=now, updated_at=now,
        ))
    for state in get_args(TraySendState):
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(LibraryTraySendRow, send_id).state = state
        if not row_of(store, agent).picks_restart_due:
            held.add(state)
    assert held == {"sending", "typed", "next_step"}


async def test_only_the_owners_agents_are_due(store):
    agent = await idle_with_a_pick(store)
    assert not row_of(store, agent, owner=None).picks_restart_due
    assert not row_of(store, agent, owner="someone-else").picks_restart_due


@pytest.mark.parametrize(("mid_turn", "for_picks", "line"), [
    (True, True, "interrupted_step"), (False, True, "idle"), (True, False, "idle"),
], ids=["cut turn", "at rest", "an ordinary Resume"])
async def test_restart_now_offers_continue_only_for_a_turn_it_cut(store, mid_turn, for_picks, line):
    """Restart now ends the process whatever it does, and the relaunch types nothing."""
    agent = launched(store)
    if mid_turn:
        send(capability=agent.capability, kind="UserPromptSubmit", conversation=agent.conversation, prompt="go on")
    else:
        stop(agent, "high")
    await picked(store=store, agent=agent, model=SONNET, effort="low", ultracode=False)
    seq = agent.capability.scope.launch_seq
    record_exit(db_uri=store.db_uri, session_id=agent.session_id, expected_seq=seq,
                exited=HostedTabExit(quitting=True, relaunching=True, pid=42, exit_code=None))
    answer = relaunch(db_uri=store.db_uri, owner=OWNER, session_id=agent.session_id, expected_seq=seq,
                      request=RelaunchRequest(intent="resume", harness_version=None, telemetry="cowork",
                                              for_picks=for_picks))
    respawned(store, agent, answer)
    row = row_of(store, agent)
    assert (row.state, row.line_code) == ("idle", line)
    assert row.runs_on is None
