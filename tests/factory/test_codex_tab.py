"""A Codex tab (``codex_tab``) through the real app: its go check, its tab row and exit, Codex's trust step
and Start again, and its relaunch. Claude Code's own paths stay as their own tests check them."""

import io
import json
import os
import subprocess
from datetime import datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError
from sqlmodel import select

from cowork.factory import hook_listener, hosted_tabs, mcp_bridge
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Proposal
from cowork.factory.claude_agent_view import record_sidecar_restart
from cowork.factory.codex_trust import report_quiet_codex_tabs
from cowork.factory.contract import (
    FACTORY_COORDINATOR_PATH,
    FACTORY_WORK_ITEMS_PATH,
    GO_CHECK_PATH,
    HOSTED_TAB_EXIT_PATH,
    HOSTED_TAB_PATH,
    LAUNCH_FAILED_PATH,
    SESSION_END_PATH,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import SessionStarted, TurnEnded, TurnStarted
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.go_records import GoPick
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab, FactoryTurnRecordRow
from cowork.factory.records import read_session_record
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import AgentProposal, FactoryCoordinatorStartRequest, propose_agent
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_hosted_tab_relaunch import relaunch, restorable, seq_headers
from tests.factory import test_launch_go, test_start_box
from tests.factory.test_launch_go import (
    ASK, DESKTOP, OWNER, PICK, START_LINE, Store, _client, assert_nothing_used, launches_of, recorded_go, stored_ask,
)
from tests.factory.test_start_box import PICK as CLAUDE_START_PICK
from tests.factory.test_start_box import START
from tests.factory.test_session_end import interventions_of

store = test_launch_go.store
api = test_start_box.api
body = test_start_box.body

CODEX_PICK = GoPick(flow_agent="start_work", harness="codex_tab", model="gpt-5.5", effort="ultra", mode="manual")
PID = 5151
#: A Codex conversation id: a UUIDv7, which Claude Code's v4 session id pattern refuses.
CODEX_CONVERSATION = "0199a2b4-7c1d-7e2f-8a3b-4c5d6e7f8091"


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The relaunch routes act for the signed-in account."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


async def codex_check(client: httpx.AsyncClient, *, session_id: str, harness: str = "codex_tab", ask_id: str = ASK,
                      **extra) -> httpx.Response:
    return await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": ask_id, "session_id": session_id, "telemetry": "cowork", "harness_version": "0.173.0",
        "harness": harness, **extra,
    })


def codex_spawn(*, pid: int = PID) -> dict:
    return {"harness_session_id": None, "pid": pid, "cwd": "/work/wt", "worktree": "wt-1", "extra_dirs": [],
            "resume_effort": None, "permission_pick": None, "cowork_tools": "flags"}


async def codex_launched(client: httpx.AsyncClient, store: Store, *, pick: GoPick = CODEX_PICK, ask_id: str = ASK,
                         **extra) -> tuple[str, int]:
    """A Codex tab's go used and its process registered: the session id and launch seq."""
    recorded_go(store, pick=pick, ask_id=ask_id)
    session_id = str(uuid4())
    answer = await codex_check(client, session_id=session_id, ask_id=ask_id, **extra)
    assert answer.status_code == 200, answer.text
    seq = answer.json()["launch_seq"]
    put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json=codex_spawn())
    assert put.status_code == 204, put.text
    return session_id, seq


async def exit_tab(client: httpx.AsyncClient, *, session_id: str, seq: int, quitting: bool, exit_code: int | None,
                   pid: int | None = PID) -> None:
    """``pid`` None is desktop main's exit for a relaunch that started no process (its ``closeRelaunch``)."""
    posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={"quitting": quitting, "exit_code": exit_code, "pid": pid})
    assert posted.status_code == 204, posted.text


def agent_row(store: Store, session_id: str):
    (row,) = [row for row in read_factory_state(db_uri=store.db_uri).sessions if row.session_id == session_id]
    return row


def kinds_after(store: Store, seq: int) -> list[str]:
    return [row.kind for row in events_after(db_uri=store.db_uri, after=seq)]


# The picks.


@pytest.mark.parametrize("change", [
    {"launch_mode": "own_login"}, {"permission_mode": "default"}, {"ultracode": True}, {"effort": "minimal"},
    {"ask_first": True, "permission_mode": "default"},
])
def test_a_codex_tab_pick_takes_no_claude_flag_and_only_a_codex_effort(change):
    with pytest.raises(ValidationError):
        GoPick(**{**CODEX_PICK.model_dump(), **change})


def test_a_codex_tab_pick_takes_ask_in_the_inbox_and_every_codex_effort():
    for effort in ("low", "medium", "high", "xhigh", "max", "ultra", None):
        assert GoPick(**{**CODEX_PICK.model_dump(), "effort": effort, "ask_first": True}).ask_first


@pytest.mark.parametrize("change", [{"ultracode": True}, {"engine_permission_mode": "supervised"}, {"effort": "minimal"}])
def test_a_codex_tab_start_pick_refuses_claude_and_engine_settings(change):
    with pytest.raises(ValidationError):
        FactoryStartPick(**{"model": None, "effort": "high", "ultracode": False, "harness": "codex_tab", **change})


def test_a_codex_tab_start_records_a_go_with_no_launch_mode_or_permission_flag():
    pick = FactoryStartPick(model=None, effort="ultra", ultracode=False, harness="codex_tab", ask_first=True)
    go = pick.go_pick(flow_agent="start_work")
    assert (go.harness, go.launch_mode, go.permission_mode, go.ask_first, go.effort) == (
        "codex_tab", None, None, True, "ultra",
    )


# The go check.


async def test_a_codex_tab_go_launches_with_its_codex_pick_and_no_claude_flags(store):
    recorded_go(store, pick=CODEX_PICK.model_copy(update={"ask_first": True}))
    session_id = str(uuid4())
    async with _client() as client:
        # Desktop main sends the Claude shell effort only for Claude Code; a Codex tab ignores it.
        response = await codex_check(client, session_id=session_id, shell_effort_override="low")
    assert response.status_code == 200, response.text
    answer = response.json()
    (launch,) = launches_of(store)
    assert (answer["harness"], answer["launch_mode"], answer["model"], answer["effort"], answer["ultracode"]) == (
        "codex_tab", None, "gpt-5.5", "ultra", False,
    )
    assert (answer["permission_mode"], answer["plugin_skills"], answer["ask_first"], answer["start_line"]) == (
        None, [], True, START_LINE,
    )
    assert (launch.harness, launch.data["effort"], launch.data["telemetry"], launch.data["launch_mode"]) == (
        "codex_tab", "ultra", "cowork", None,
    )
    assert "trust_step" not in launch.data
    record = read_session_record(db_uri=store.db_uri, session_id=session_id)
    # Desktop main sends the version it parsed from ``codex --version``, never the raw line.
    assert (record.agent, record.harness_version) == ("codex_tab", "0.173.0")
    row = agent_row(store, session_id)
    assert (row.harness, row.state, row.watch_level) == ("codex_tab", "starting", "none")
    assert row.watch_codes == ["asks_in_terminal", "chat_unavailable", "cost_unavailable"]


async def test_a_claude_code_go_answers_ask_in_the_inbox_from_its_pick(store):
    recorded_go(store, pick=PICK.model_copy(update={"ask_first": True, "permission_mode": "default"}))
    async with _client() as client:
        response = await codex_check(client, session_id=str(uuid4()), harness="claude_code")
    assert (response.status_code, response.json()["ask_first"]) == (200, True)


@pytest.mark.parametrize(("pick", "harness"), [(PICK, "codex_tab"), (CODEX_PICK, "claude_code")])
async def test_a_go_checked_for_another_hosted_harness_is_refused(store, pick, harness):
    recorded_go(store, pick=pick)
    async with _client() as client:
        response = await codex_check(client, session_id=str(uuid4()), harness=harness)
    assert (response.status_code, response.json()["detail"]) == (409, "go_unsupported")
    assert_nothing_used(store)


async def test_auto_never_starts_a_codex_tab_without_the_users_click(store):
    """The user's own Codex runs on their sign-in, so a go Auto recorded launches nothing."""
    test_launch_go.store_go_directly(store, pick=CODEX_PICK, go_by="auto")
    async with _client() as client:
        response = await codex_check(client, session_id=str(uuid4()))
    assert (response.status_code, response.json()) == (409, {"detail": "go_auto_own_login"})
    assert_nothing_used(store)


async def test_only_a_codex_tab_opens_the_trust_step(store):
    recorded_go(store)
    async with _client() as client:
        refused = await codex_check(client, session_id=str(uuid4()), harness="claude_code", trust_step=True)
    assert (refused.status_code, refused.json()["detail"]) == (409, "go_unsupported")
    assert_nothing_used(store)


async def test_a_trust_step_go_records_the_trust_step_on_its_launch(store):
    async with _client() as client:
        await codex_launched(client, store, trust_step=True)
    (launch,) = launches_of(store)
    assert launch.data["trust_step"] is True


async def test_a_codex_tab_launch_that_failed_reopens_its_go(store):
    recorded_go(store, pick=CODEX_PICK)
    session_id = str(uuid4())
    async with _client() as client:
        assert (await codex_check(client, session_id=session_id)).status_code == 200
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                   json={"reason": "spawn_failed"})
    assert failed.status_code == 204, failed.text
    row = stored_ask(store)
    assert (row.state, row.go_used_at, row.launch_session_id) == ("open", None, None)


# The tab row and the exit.


@pytest.mark.parametrize("conversation", [None, CODEX_CONVERSATION])
async def test_a_claude_code_spawn_needs_its_session_id_and_a_codex_tab_registers_without_one(store, conversation):
    """``--resume`` takes only Claude Code's v4 session id, so a Codex conversation id on its spawn is no id."""
    recorded_go(store)
    claude = str(uuid4())
    async with _client() as client:
        assert (await codex_check(client, session_id=claude, harness="claude_code")).status_code == 200
        refused = await client.put(HOSTED_TAB_PATH.format(session_id=claude), headers=DESKTOP,
                                   json={**codex_spawn(), "harness_session_id": conversation})
        assert (refused.status_code, refused.json()) == (422, {"detail": "harness_session_id_required"})
        with read_transaction(db_uri=store.db_uri) as db:
            assert db.get(FactoryHostedTab, claude) is None
        codex, _ = await codex_launched(client, store, ask_id="next-codex")
    with read_transaction(db_uri=store.db_uri) as db:
        tab = db.get(FactoryHostedTab, codex)
    assert (tab.harness, tab.harness_session_id, tab.pid) == ("codex_tab", None, PID)


@pytest.fixture
def releases(monkeypatch) -> list[str]:
    """The sessions whose exit gave up their branch folders."""
    released: list[str] = []
    monkeypatch.setattr(hosted_tabs.branch_worktrees, "release_in_transaction",
                        lambda *, session, session_id, owner: released.append(session_id))
    return released


@pytest.mark.parametrize(("exit_code", "state", "released"), [(0, "done", True), (1, "failed", False)])
async def test_a_codex_tab_exit_alone_reads_as_its_exit_code_says(store, releases, exit_code, state, released):
    """A Codex tab without a hook or telemetry ends and gives up its folders on exit 0, and any other
    code fails it and keeps them for Resume, as for Claude Code."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=exit_code)
    row = agent_row(store, session_id)
    assert (row.state, row.owes_start_line) == (state, False)
    assert releases == ([session_id] if released else [])


@pytest.mark.parametrize("trust_step", [False, True])
async def test_codex_waits_after_ten_seconds_without_a_signal_then_user_end_wins(store, trust_step):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=trust_step)
        row = agent_row(store, session_id)
        before = row.launched_at + timedelta(seconds=9, milliseconds=999)
        report_quiet_codex_tabs(db_uri=store.db_uri, now=before)
        assert agent_row(store, session_id).state == "starting"
        due = row.launched_at + timedelta(seconds=10)
        report_quiet_codex_tabs(db_uri=store.db_uri, now=due)
        report_quiet_codex_tabs(db_uri=store.db_uri, now=due + timedelta(seconds=1))
        row = agent_row(store, session_id)
        assert (row.state, row.state_since, row.action_code) == ("waiting_on_trust", due, "open_terminal")
        assert kinds_after(store, seq).count("session.trust_pending") == 1
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
    assert (agent_row(store, session_id).group, agent_row(store, session_id).line_code) == ("ended", "ended_by_user")
    assert interventions_of(store, session_id) == [("end", "user")]


async def test_a_sidecar_restart_during_a_codex_turn_marks_just_that_turn_incomplete(store):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
    launch, = launches_of(store)
    scope = dict(user_id=OWNER, project_id=store.project_id, work_item_id=launch.work_item_id,
                 session_id=session_id, harness="codex_tab", harness_session_id=CODEX_CONVERSATION, source="hook")
    append_event(db_uri=store.db_uri, event=SessionStarted(**scope, data={"cwd": "/work/wt"}))
    append_event(db_uri=store.db_uri, event=TurnStarted(**scope, data={"turn_index": 1, "opened_by": "user"}))
    latest = events_after(db_uri=store.db_uri, after=seq)[-1].received_at
    restored = latest + timedelta(seconds=60)
    record_sidecar_restart(db_uri=store.db_uri, now=restored)
    row = agent_row(store, session_id)
    assert (row.state, row.watch_level, row.watch_cause) == ("working", "none", "sidecar_restarted")
    gap, = [e for e in events_after(db_uri=store.db_uri, after=seq) if e.kind == "adapter.degraded"]
    assert [datetime.fromisoformat(time) for time in gap.data["gap"]] == [latest, restored]
    for event_type, seconds, data in [
        (TurnEnded, 1, {"turn_index": 1, "reason": "stop"}),
        (TurnStarted, 2, {"turn_index": 2, "opened_by": "user"}),
        (TurnEnded, 3, {"turn_index": 2, "reason": "stop"}),
    ]:
        append_event(db_uri=store.db_uri, event=event_type(**scope, at=restored + timedelta(seconds=seconds), data=data))
    assert agent_row(store, session_id).watch_level == "full"
    with read_transaction(db_uri=store.db_uri) as db:
        turns = db.exec(select(FactoryTurnRecordRow).where(FactoryTurnRecordRow.session_id == session_id)
                        .order_by(FactoryTurnRecordRow.turn_index)).all()
    assert [(turn.turn_index, turn.complete) for turn in turns] == [(1, False), (2, True)]


# Codex's trust step and Start again.


@pytest.mark.parametrize("exit_code", [0, 1, None])
async def test_the_trust_steps_exit_leaves_the_agent_stopped_with_its_folders(store, releases, exit_code):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=True)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=exit_code)
    row = agent_row(store, session_id)
    assert (row.state, row.action_code) == ("stopped", "resume")
    assert releases == []
    assert "failed" not in kinds_after(store, seq)
    # The agent never ran, so its exit opens no hand-off card.
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.exec(select(AskRow).where(AskRow.session_id == session_id)).all() == []


@pytest.mark.parametrize(("quitting", "exit_code"), [(False, 0), (False, 2), (True, None), (None, None)])
async def test_start_again_starts_the_agent_with_its_gos_start_line(store, quitting, exit_code):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=True)
        if quitting is not None:
            await exit_tab(client, session_id=session_id, seq=seq, quitting=quitting, exit_code=exit_code)
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["harness"], answer["start_line"], answer["trust_step"], answer["harness_session_id"]) == (
        "codex_tab", START_LINE, False, None,
    )
    assert answer["pick_hint"] is None
    first, second = launches_of(store)
    assert (second.data["relaunch"], "trust_step" in second.data) == ("start_again", False)
    row = agent_row(store, session_id)
    assert (row.state, row.name) == ("starting", "start-work-1")


async def test_start_again_is_refused_after_a_launch_with_no_trust_step(store):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert (response.status_code, response.json()["detail"]) == (409, "not_startable_again")
    assert len(launches_of(store)) == 1


async def test_start_again_is_refused_after_end_agent(store):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=True)
        assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert (response.status_code, response.json()["detail"]) == (409, "not_startable_again")
    assert len(launches_of(store)) == 1
    # The launch still owes the start line, and the row's Done group is what closes Start again.
    row = agent_row(store, session_id)
    assert (row.group, row.owes_start_line) == ("ended", True)


async def test_start_again_is_refused_on_claude_code(store):
    recorded_go(store)
    session_id = str(uuid4())
    async with _client() as client:
        answer = await codex_check(client, session_id=session_id, harness="claude_code")
        seq = answer.json()["launch_seq"]
        spawn = {**codex_spawn(), "harness_session_id": str(uuid4())}
        assert (await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                                 json=spawn)).status_code == 204
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert (response.status_code, response.json()["detail"]) == (409, "not_startable_again")
    assert agent_row(store, session_id).owes_start_line is False


async def test_start_again_takes_the_start_line_from_the_go_that_launched_the_session(store):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=True)
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(AskRow, ASK).go_start_line = "Start work on wi_1 again"
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert response.json()["start_line"] == "Start work on wi_1 again"


async def test_a_stopped_trust_step_names_its_launch_so_start_again_reaches_it_after_a_restart(store):
    """The trust step's own exit closes its launch, so no restore brings it back. Its row says it opened the
    trust step and names the launch, so desktop main's Start again reaches it with no tab of its own."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=True)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=0)
        assert await restorable(client=client) == []
        row = agent_row(store, session_id)
        assert (row.state, row.trust_step, row.owes_start_line, row.launch_seq) == ("stopped", True, True, seq)
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=row.launch_seq)
    assert (response.status_code, response.json()["start_line"]) == (200, START_LINE)
    row = agent_row(store, session_id)
    assert (row.state, row.trust_step, row.launch_seq) == ("starting", False, response.json()["launch_seq"])


async def start_again_unregistered(client: httpx.AsyncClient, store: Store) -> tuple[str, int]:
    """A trust step, then a Start again that no process registered on: the session id and the Start again's
    launch seq. Desktop main stops the trust step's process as a quit does before it starts the agent."""
    session_id, seq = await codex_launched(client, store, trust_step=True)
    await exit_tab(client, session_id=session_id, seq=seq, quitting=True, exit_code=None)
    response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert response.status_code == 200, response.text
    return session_id, response.json()["launch_seq"]


@pytest.mark.parametrize("spawn_failed", [False, True])
async def test_a_start_again_no_process_registered_on_starts_again(store, spawn_failed):
    """Desktop main lost the answer, or the spawn failed and its exit ended the launch: the go's start line
    never reached Codex, so the next Start again, which names that launch, sends it."""
    async with _client() as client:
        session_id, seq = await start_again_unregistered(client, store)
        if spawn_failed:
            await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=None, pid=None)
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["start_line"], answer["trust_step"], answer["pick_hint"]) == (START_LINE, False, None)
    assert [launch.data["relaunch"] for launch in launches_of(store)[1:]] == ["start_again", "start_again"]


async def test_a_start_again_a_process_registered_on_never_starts_again(store):
    async with _client() as client:
        session_id, seq = await start_again_unregistered(client, store)
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json=codex_spawn())
        assert put.status_code == 204, put.text
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert (response.status_code, response.json()["detail"]) == (409, "not_startable_again")
    row = agent_row(store, session_id)
    assert (row.state, row.owes_start_line) == ("failed", False)


async def test_a_failed_start_again_leaves_start_again_on_its_row_after_a_restart(store):
    """A step before the spawn failed, so desktop main's exit with no process ended the Start again's launch, and
    no restore brings it back. The row reads Failed and its launch opened no trust step, yet it still owes the
    agent its start line and names that launch, so desktop main's Start again reaches it with no tab of its own.
    The next Start again owes the line too, until its process registers."""
    async with _client() as client:
        session_id, seq = await start_again_unregistered(client, store)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=None, pid=None)
        assert await restorable(client=client) == []
        row = agent_row(store, session_id)
        assert (row.state, row.group, row.trust_step, row.owes_start_line, row.launch_seq) == (
            "failed", "stopped", False, True, seq,
        )
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=row.launch_seq)
        assert (response.status_code, response.json()["start_line"]) == (200, START_LINE)
        again = response.json()["launch_seq"]
        row = agent_row(store, session_id)
        assert (row.owes_start_line, row.launch_seq) == (True, again)
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=again),
                               json=codex_spawn())
        assert put.status_code == 204, put.text
    row = agent_row(store, session_id)
    assert (row.state, row.owes_start_line, row.launch_seq) == ("starting", False, again)


async def test_a_codex_launch_whose_data_no_longer_reads_leaves_the_snapshot_whole(store, caplog):
    """The snapshot still reads, and the row reads without Start again, since the relaunch can't read that
    launch either. The skip is logged."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=True)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=0)
    assert agent_row(store, session_id).owes_start_line is True
    with write_transaction(db_uri=store.db_uri) as db:
        launch = db.get(FactoryEventRow, seq)
        launch.data = {**launch.data, "flow_agent": "nobody"}
        db.add(launch)
    with caplog.at_level("WARNING", logger="cowork.factory.session_launches"):
        row = agent_row(store, session_id)
    assert (row.state, row.trust_step, row.owes_start_line) == ("stopped", True, False)
    (record,) = [record for record in caplog.records if record.name == "cowork.factory.session_launches"]
    assert (record.levelname, record.event, record.session_id, record.seq) == (
        "WARNING", "agent_row_launch_unreadable", session_id, seq,
    )


@pytest.mark.parametrize(("intent", "quitting"), [("restore", None), ("restore", True), ("resume", False)])
async def test_a_relaunch_of_a_start_again_no_process_registered_on_opens_the_trust_step_again(store, intent,
                                                                                               quitting):
    """A lost answer, a quit under the spawn, or a failed spawn: the go's start line never reached Codex, so
    the relaunch opens the trust step again rather than a picker with no conversation, and its Start again
    starts the agent."""
    async with _client() as client:
        session_id, seq = await start_again_unregistered(client, store)
        if quitting is not None:
            await exit_tab(client, session_id=session_id, seq=seq, quitting=quitting, exit_code=None, pid=None)
        if intent == "restore":
            (listed,) = await restorable(client=client)
            assert listed["launch_seq"] == seq
        response = await relaunch(client=client, session_id=session_id, intent=intent, seq=seq)
        assert response.status_code == 200, response.text
        answer = response.json()
        assert (answer["trust_step"], answer["start_line"], answer["pick_hint"]) == (True, None, None)
        again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=answer["launch_seq"])
    assert (again.status_code, again.json()["start_line"]) == (200, START_LINE)
    assert launches_of(store)[2].data["trust_step"] is True


@pytest.mark.parametrize(("intent", "quitting", "exit_code"), [("resume", False, 0), ("restore", True, None)])
async def test_a_relaunch_of_the_trust_step_opens_the_trust_step_again(store, intent, quitting, exit_code):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=True)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=quitting, exit_code=exit_code)
        if intent == "restore":
            (listed,) = await restorable(client=client)
            assert (listed["session_id"], listed["harness"]) == (session_id, "codex_tab")
        response = await relaunch(client=client, session_id=session_id, intent=intent, seq=seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["trust_step"], answer["start_line"], answer["pick_hint"]) == (True, None, None)
    first, second = launches_of(store)
    assert (second.data["relaunch"], second.data["trust_step"]) == (intent, True)
    assert agent_row(store, session_id).state == "starting"


# The relaunch of a Codex tab that ran.


async def test_a_codex_tab_resumes_with_its_codex_pick_and_no_claude_fields(store):
    pick = CODEX_PICK.model_copy(update={"ask_first": True})
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, pick=pick)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
        response = await relaunch(client=client, session_id=session_id, intent="resume", seq=seq,
                                  shell_effort_override="low")
    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["harness"], answer["harness_session_id"], answer["model"], answer["effort"]) == (
        "codex_tab", None, "gpt-5.5", "ultra",
    )
    assert (answer["ultracode"], answer["resume_model"], answer["permission_pick"], answer["permission_mode"]) == (
        False, None, None, None,
    )
    assert (answer["plugin_skills"], answer["ask_first"], answer["trust_step"], answer["start_line"]) == (
        [], True, False, None,
    )
    # No conversation id reached Cowork, so ``codex resume`` opens Codex's picker, where the go's start line
    # shows which conversation is this agent's.
    assert answer["pick_hint"] == START_LINE
    first, second = launches_of(store)
    assert (second.data["effort"], "trust_step" in second.data) == ("ultra", False)


async def test_a_codex_tab_whose_go_has_no_start_line_resumes_with_no_pick_hint(store):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(AskRow, ASK).go_start_line = None
        response = await relaunch(client=client, session_id=session_id, intent="resume", seq=seq)
    assert (response.status_code, response.json()["harness_session_id"], response.json()["pick_hint"]) == (
        200, None, None,
    )


@pytest.mark.parametrize("unknown", [
    "not-a-codex-conversation", "--dangerously-bypass-approvals-and-sandbox", "0199a2b4 7c1d",
    CODEX_CONVERSATION.upper(),
])
async def test_a_codex_tab_resumes_only_a_conversation_codex_takes(store, unknown):
    """The id becomes ``codex resume``'s operand, so one that reads as a flag or holds a space is refused, and
    the new process registers with the conversation it resumed, which the row keeps."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(FactoryHostedTab, session_id).harness_session_id = unknown
        refused = await relaunch(client=client, session_id=session_id, intent="resume", seq=seq)
        assert (refused.status_code, refused.json()["detail"]) == (409, "conversation_unknown")
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(FactoryHostedTab, session_id).harness_session_id = CODEX_CONVERSATION
        resumed = await relaunch(client=client, session_id=session_id, intent="resume", seq=seq)
        assert resumed.status_code == 200, resumed.text
        answer = resumed.json()
        assert (answer["harness_session_id"], answer["pick_hint"]) == (CODEX_CONVERSATION, None)
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id),
                               headers=seq_headers(seq=answer["launch_seq"]),
                               json={**codex_spawn(), "harness_session_id": CODEX_CONVERSATION})
    assert put.status_code == 204, put.text
    with read_transaction(db_uri=store.db_uri) as db:
        tab = db.get(FactoryHostedTab, session_id)
    assert (tab.launch_seq, tab.harness_session_id) == (answer["launch_seq"], CODEX_CONVERSATION)


# The Start box and the coordinator.

CODEX_START_PICK = {"model": None, "effort": "ultra", "ultracode": False, "harness": "codex_tab"}


async def desktop_check(client: httpx.AsyncClient, *, ask_id: str, harness: str) -> httpx.Response:
    return await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": ask_id, "session_id": str(uuid4()), "telemetry": "cowork", "harness_version": None, "harness": harness,
    })


async def test_the_start_box_starts_its_first_agent_in_a_codex_tab(api, body):
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                   json={**body, "pick": {**CODEX_START_PICK, "ask_first": True}})
        assert posted.status_code == 201, posted.text
        launch = await desktop_check(client, ask_id=posted.json()["proposal_ask_id"], harness="codex_tab")
    assert launch.status_code == 200, launch.text
    answer = launch.json()
    assert (answer["harness"], answer["launch_mode"], answer["effort"], answer["permission_mode"], answer["ask_first"]) == (
        "codex_tab", None, "ultra", None, True,
    )


async def test_the_coordinator_starts_in_a_codex_tab(api, factory_work_item_project):
    request = {"request_id": str(uuid4()), "project_id": factory_work_item_project, "pick": CODEX_START_PICK,
               "memory_level": None}
    async with api as client:
        posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=request)
        assert posted.status_code == 201, posted.text
        launch = await desktop_check(client, ask_id=posted.json()["proposal_ask_id"], harness="codex_tab")
    assert launch.status_code == 200, launch.text
    answer = launch.json()
    assert (answer["flow_agent"], answer["work_item_id"], answer["harness"], answer["launch_mode"]) == (
        "coordinator", None, "codex_tab", None,
    )
    assert answer["plugin_skills"] == []


async def test_the_coordinator_never_starts_as_a_codex_engine_session(api, factory_home, factory_work_item_project):
    request = {"request_id": str(uuid4()), "project_id": factory_work_item_project, "memory_level": None,
               "pick": {**CODEX_START_PICK, "harness": "codex_engine", "effort": "high"}}
    with pytest.raises(ValidationError):
        FactoryCoordinatorStartRequest.model_validate(request)
    async with api as client:
        refused = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json=request)
    assert refused.status_code == 422
    assert events_after(db_uri=factory_home.db_uri, after=0) == []


@pytest.mark.parametrize(("pick", "allowed"), [(CODEX_START_PICK, True), (CLAUDE_START_PICK, False)])
async def test_a_coordinators_start_card_starts_on_the_harness_it_proposed(api, factory_home, factory_work_item_project,
                                                                          pick, allowed):
    get_ask_broker(db_uri=factory_home.db_uri).open(ask=Ask(
        ask_id="coord-start", kind="next_agent", summary="Coordinator", answerable_in=["inbox"],
        proposal=Proposal(flow_agent="coordinator", start_line="Coordinate.", harness="codex_tab", working_folder=""),
    ), user_id=OWNER, project_id=factory_work_item_project, source="sidecar")
    async with api as client:
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        answered = await client.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START, json={
            "decision": "start", "opened_seq": card.opened_seq, "pick": pick, "memory_level": None,
        })
    if allowed:
        assert answered.status_code == 200, answered.text
    else:
        assert (answered.status_code, answered.json()) == (422, {"detail": "unsupported_start_proposal"})


async def test_a_coordinators_proposed_agent_stays_on_claude_code(api, factory_home, factory_work_item_project):
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Fix the login test", work_kind="tests"))
    ask_id = propose_agent(
        db_uri=factory_home.db_uri, owner=OWNER, project_id=factory_work_item_project, proposed_by_session_id="coord",
        proposed_by_name="coord-alpha",
        proposal=AgentProposal(flow_agent="start_work", work_item_id=item.id, start_line="Work on the login test."),
    )
    async with api as client:
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        refused = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START, json={
            "decision": "start", "opened_seq": card.opened_seq, "pick": CODEX_START_PICK, "memory_level": None,
        })
    assert (refused.status_code, refused.json()) == (422, {"detail": "unsupported_start_proposal"})


# ``cowork-mcp hooks``: the MCP server a Codex tab's hook definitions name.


def hooks_exchange(*messages: object) -> list[dict]:
    lines = b"".join((message if isinstance(message, bytes) else json.dumps(message).encode()) + b"\n"
                     for message in messages)
    output = io.BytesIO()
    mcp_bridge.hooks_main(source=io.BytesIO(lines), output=output)
    return [json.loads(line) for line in output.getvalue().splitlines()]


def test_the_hooks_server_offers_one_permission_tool_that_decides_nothing():
    replies = hooks_exchange(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "permission_request", "arguments": {
            "session_id": "s", "tool_name": "shell", "tool_input": "{\"command\": [\"ls\"]}",
        }}},
        {"jsonrpc": "2.0", "id": 4, "method": "ping"},
    )
    assert replies == [
        {"jsonrpc": "2.0", "id": 1, "result": {
            "protocolVersion": "2025-03-26", "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "cowork-hooks", "version": "1"},
        }},
        {"jsonrpc": "2.0", "id": 2, "result": {"tools": [{
            "name": "permission_request", "description": "Cowork's ask broker for a Codex tab's permission requests.",
            "inputSchema": {"type": "object", "additionalProperties": True},
        }]}},
        {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": ""}], "isError": False}},
        {"jsonrpc": "2.0", "id": 4, "result": {}},
    ]


def test_the_hooks_server_refuses_what_it_does_not_serve():
    replies = hooks_exchange(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "library_write"}},
        {"jsonrpc": "2.0", "id": 2, "method": "resources/list"},
        b"{not json",
        b"[]",
    )
    assert [(reply["id"], reply["error"]["code"]) for reply in replies] == [(1, -32602), (2, -32601), (None, -32700),
                                                                          (None, -32600)]


def test_the_installed_shim_serves_hooks_with_no_session_folder_or_token(tmp_path):
    hook_listener.install_mcp_shim(home=tmp_path)
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode() + b"\n"
    served = subprocess.run([tmp_path / "bin" / "cowork-mcp", "hooks"], input=request, capture_output=True,
                            check=True, timeout=10, env={"PATH": os.environ.get("PATH", "")}, cwd=tmp_path)
    assert json.loads(served.stdout)["result"]["tools"][0]["name"] == "permission_request"
    # With no argument the shim serves a user's own ``claude`` (mcp_bridge.run), so the usage shows on too many.
    usage = subprocess.run([tmp_path / "bin" / "cowork-mcp", "a", "b", "c"], capture_output=True, timeout=10,
                           cwd=tmp_path)
    assert usage.returncode != 0
    assert b"usage: cowork-mcp hooks | cowork-mcp [SESSION_FOLDER [ENGINE_TOKEN_SHA256]]" in usage.stderr


async def test_a_codex_tabs_go_and_relaunch_carry_no_launch_frame(store):
    """Nothing reads a Codex tab's memory.md yet, so the frame stays Claude Code's until that reader lands."""
    recorded_go(store, pick=CODEX_PICK)
    session_id = str(uuid4())
    async with _client() as client:
        go = await codex_check(client, session_id=session_id, trust_step=True)
        assert go.status_code == 200, go.text
        seq = go.json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json=codex_spawn())
        assert put.status_code == 204, put.text
        again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert again.status_code == 200, again.text
    for answer in (go.json(), again.json()):
        assert "Your job skill is" not in answer["memory_md"]
