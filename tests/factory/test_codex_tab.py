"""A Codex tab (``codex_tab``) through the real app: its go check, its tab row and exit, Codex's trust step
and Start again, and its relaunch. Claude Code's own paths stay as their own tests check them."""

import asyncio
import contextlib
import io
import json
import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import get_args
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError
from sqlmodel import select

from cowork import capability_tokens
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import codex_trust, hook_listener, hosted_tabs, mcp_bridge
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Harness, Proposal
from cowork.factory.claude_agent_view import record_sidecar_restart
from cowork.factory.codex_measurements import ingest_codex_logs
from cowork.factory.codex_trust import report_quiet_codex_tabs
from cowork.factory.contract import (
    FACTORY_COORDINATOR_PATH,
    FACTORY_WORK_ITEMS_PATH,
    GO_CHECK_PATH,
    HOSTED_TAB_EXIT_PATH,
    HOSTED_TAB_PATH,
    LAUNCH_FAILED_PATH,
    SESSION_END_PATH,
    STOP_NOW_PATH,
)
from cowork.factory.credentials import MCP_HOOKS_PATH, MCP_TOKEN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import ModelChanged, ModelChangedData, SessionStarted, TurnEnded, TurnStarted
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.go_records import GoPick
from cowork.factory.hooks import create_hook_app
from cowork.factory.launches import hosted_skill_runtime
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactoryHostedTab, FactorySessionRow, FactoryTurnRecordRow, FactoryWorkItemRepositoryRow,
)
from cowork.factory.otlp_observations import CodexObservation
from cowork.factory.records import read_session_record
from cowork.factory.session_state import SessionProjection, reduce_session
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import AgentProposal, FactoryCoordinatorStartRequest, propose_agent
from cowork.factory.work_item_contracts import WorkItemCreate, short_work_item_id
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_hosted_tab_relaunch import relaunch, restorable, seq_headers
from tests.factory import test_launch_go, test_start_box
from tests.factory.test_launch_go import (
    ASK, DESKTOP, OWNER, PICK, START_LINE, Store, _client, assert_nothing_used, launches_of, recorded_go, stored_ask,
)
from tests.factory.test_start_box import PICK as CLAUDE_START_PICK
from tests.factory.test_start_box import START
from tests.factory.test_codex_permission_asks import ALLOW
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


def spawned_at(store: Store, session_id: str) -> datetime:
    """When the sidecar registered the tab's process (``FactoryHostedTab.spawned_at``)."""
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(FactoryHostedTab, session_id).spawned_at


def setup_took(store: Store, *, seq: int, seconds: int) -> None:
    """A worktree's setup ran ``seconds`` between the go check, which stored the launch, and the spawn: the launch
    reads as stored that much earlier."""
    with write_transaction(db_uri=store.db_uri) as db:
        launch = db.get(FactoryEventRow, seq)
        launch.at -= timedelta(seconds=seconds)
        db.add(launch)


def telemetry_started(store: Store, *, session_id: str, seq: int) -> None:
    """Deliver a decoded conversation start under this launch's telemetry capability."""
    launch = next(launch for launch in launches_of(store) if launch.seq == seq)
    capability = CapabilityRecord(purpose="telemetry", session_id=session_id, scope=SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=launch.work_item_id,
        harness="codex_tab", flow_agent=launch.data["flow_agent"], launch_mode=None, launch_seq=seq,
    ))
    observation = CodexObservation(source="start", thread=CODEX_CONVERSATION, at=None, stamp="")
    ingest_codex_logs(capability=capability, observations=[observation])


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


@pytest.mark.parametrize("mode", ["manual", "auto"])
def test_a_codex_tab_start_records_a_go_with_no_launch_mode_or_permission_flag(mode):
    pick = FactoryStartPick(model=None, effort="ultra", ultracode=False, harness="codex_tab", ask_first=True)
    # The go's mode is the work item's, which the start passes in and never picks.
    go = pick.go_pick(flow_agent="start_work", mode=mode)
    assert (go.harness, go.launch_mode, go.permission_mode, go.ask_first, go.effort, go.mode) == (
        "codex_tab", None, None, True, "ultra", mode,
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
    with write_transaction(db_uri=store.db_uri) as db:
        db.add(FactoryWorkItemRepositoryRow(
            work_item_id=store.work_item_id, position=0, resource_id="parser", repo="parser", base_branch="main",
        ))
    recorded_go(store, pick=CODEX_PICK)
    session_id = str(uuid4())
    snapshot = hosted_skill_runtime().snapshots / session_id
    async with _client() as client:
        assert (await codex_check(client, session_id=session_id)).status_code == 200
        assert (snapshot / "bundle.json").is_file()
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                   json={"reason": "spawn_failed"})
    assert failed.status_code == 204, failed.text
    assert not snapshot.exists()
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


@pytest.mark.parametrize(("codex_home", "stored"), [
    ("/Users/someone/.codex", True), ("/Users/someone/dotfiles/codex home", True), (None, True),
    ("relative/.codex", False), ("~/.codex", False), ("", False), ("/Users/someone/\0/.codex", False),
    ("/" + "a" * 4096, False),
])
async def test_a_codex_tab_registers_the_codex_home_its_process_runs_with(store, codex_home, stored):
    """The rollout reader finds a usage limit's reset under the Codex home the tab's login shell set, so the tab
    row keeps it. A home that isn't an absolute path, holds a NUL or runs past ``CODEX_HOME_MAX_CHARS`` is
    refused with the spawn, and no row is made."""
    recorded_go(store, pick=CODEX_PICK)
    session_id = str(uuid4())
    async with _client() as client:
        seq = (await codex_check(client, session_id=session_id)).json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={**codex_spawn(), "codex_home": codex_home})
    assert put.status_code == (204 if stored else 422), put.text
    with read_transaction(db_uri=store.db_uri) as db:
        tab = db.get(FactoryHostedTab, session_id)
    if stored:
        assert (tab.codex_home, tab.pid) == (codex_home, PID)
    else:
        assert tab is None


@pytest.fixture
def releases(monkeypatch) -> list[str]:
    """The sessions whose exit gave up their branch folders."""
    released: list[str] = []
    monkeypatch.setattr(hosted_tabs.branch_worktrees, "release_in_transaction",
                        lambda *, session, session_id, owner: released.append(session_id))
    return released


@pytest.mark.parametrize(("telemetry", "exit_code", "state", "released"), [
    ("cowork", 0, "failed", False), ("cowork", 1, "failed", False),
    ("user_exporter", 0, "done", True), ("user_exporter", 1, "failed", False),
])
async def test_a_codex_tab_that_exits_before_any_event_fails_unless_its_own_telemetry_keeps_coworks_out(
    store, releases, telemetry, exit_code, state, released,
):
    """With Cowork's telemetry, a tab that sent no hook and no telemetry never reached Codex, as when the user quits
    at a startup prompt, so it reads Failed with its code, 0 included, with Open Terminal, and keeps its folders for
    Resume. A tab whose own ``[otel]`` table keeps Cowork's telemetry out may run with neither, so its exit code
    decides, as for Claude Code."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, telemetry=telemetry)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=exit_code)
    row = agent_row(store, session_id)
    assert (row.state, row.owes_start_line) == (state, False)
    if state == "failed":
        assert (row.line_code, row.line_args.exit_code, row.action_code) == ("failed_exit", exit_code, "open_terminal")
    assert releases == ([session_id] if released else [])


@pytest.mark.parametrize(("exit_code", "state", "line"), [(0, "done", "done"), (1, "failed", "failed_exit")])
async def test_a_telemetry_only_codex_tab_ends_as_its_exit_code_says(store, releases, exit_code, state, line):
    """At watch level ``telemetry`` no hook reports the end, so the exit code decides: Done on 0, which gives up
    the folders, and "Failed: it exited with code 1" on 1, which keeps them for Resume."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        telemetry_started(store, session_id=session_id, seq=seq)
        row = agent_row(store, session_id)
        assert (row.state, row.watch_level, row.watch_cause) == ("working", "telemetry", "no_hooks")
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=exit_code)
    row = agent_row(store, session_id)
    assert (row.state, row.line_code) == (state, line)
    assert row.line_args.exit_code == (1 if state == "failed" else None)
    assert releases == ([session_id] if exit_code == 0 else [])


async def test_a_codex_tabs_ten_seconds_count_from_its_spawn_not_its_go_check(store):
    """A Build go's worktree setup ran for 30 seconds between the go check and the spawn. The watcher, woken by
    the spawn, finds the tab quiet for no time at all, so it stays Starting; ten seconds after its spawn it reads
    WaitingOnTrust."""
    recorded_go(store, pick=CODEX_PICK)
    session_id = str(uuid4())
    async with _client() as client:
        seq = (await codex_check(client, session_id=session_id)).json()["launch_seq"]
        setup_took(store, seq=seq, seconds=30)
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json=codex_spawn())
        assert put.status_code == 204, put.text
    spawned = spawned_at(store, session_id)
    (launch,) = launches_of(store)
    assert spawned - launch.at >= timedelta(seconds=30)
    for now in (spawned + timedelta(milliseconds=100), spawned + timedelta(seconds=9, milliseconds=999)):
        report_quiet_codex_tabs(db_uri=store.db_uri, now=now)
        assert agent_row(store, session_id).state == "starting"
    assert codex_trust._next_deadline(db_uri=store.db_uri) == spawned + timedelta(seconds=10)
    report_quiet_codex_tabs(db_uri=store.db_uri, now=spawned + timedelta(seconds=10))
    row = agent_row(store, session_id)
    assert (row.state, row.state_since, row.action_code) == ("waiting_on_trust", spawned + timedelta(seconds=10),
                                                             "open_terminal")


@pytest.mark.parametrize("relaunched", [False, True])
async def test_the_trust_watcher_reports_a_quiet_codex_tab_ten_seconds_after_its_spawn(store, monkeypatch, relaunched):
    """The watcher runs as the sidecar runs it, waiting when the spawn registers. Only the spawn's deadline publish
    wakes it, on a first launch and on Start again, and nothing after the spawn does. The time counts from the
    spawn, though the go check came 30 seconds before it."""
    monkeypatch.setattr(codex_trust, "TRUST_TIMEOUT", timedelta(milliseconds=200))
    async with _client() as client:
        if relaunched:
            session_id, first = await codex_launched(client, store, trust_step=True)
            await exit_tab(client, session_id=session_id, seq=first, quitting=False, exit_code=0)
            answer = await relaunch(client=client, session_id=session_id, intent="start_again", seq=first)
            assert answer.status_code == 200, answer.text
            seq = answer.json()["launch_seq"]
        else:
            recorded_go(store, pick=CODEX_PICK)
            session_id = str(uuid4())
            seq = (await codex_check(client, session_id=session_id)).json()["launch_seq"]
        setup_took(store, seq=seq, seconds=30)
        watcher = asyncio.create_task(codex_trust.watch_codex_trust(db_uri=store.db_uri))
        try:
            # Let the watcher read that no tab is quiet yet and wait for a wake.
            await asyncio.sleep(0.3)
            put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                                   json=codex_spawn())
            assert put.status_code == 204, put.text
            assert agent_row(store, session_id).state == "starting"
            for _ in range(50):
                await asyncio.sleep(0.1)
                if agent_row(store, session_id).state == "waiting_on_trust":
                    break
        finally:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher
    row = agent_row(store, session_id)
    assert (row.state, row.state_since) == ("waiting_on_trust", spawned_at(store, session_id) + timedelta(milliseconds=200))
    assert kinds_after(store, seq).count("session.trust_pending") == 1


@pytest.mark.parametrize(("relaunched", "trust_step", "intent", "quitting", "exit_code", "spawn_trust_step", "waits"), [
    # Must hold: Start again starts Codex with the go's start line, and a relaunch of the trust step shows its
    # trust prompt again.
    ("start_again", True, "start_again", False, 0, False, True),
    ("trust_step", True, "restore", True, None, True, True),
    # Must hold: while Codex doesn't trust Cowork's hooks, desktop main runs the trust step in place of a
    # restore's resume, and only its spawn says so.
    ("restore", False, "restore", True, None, True, True),
    # Must stay free: a restore, Resume or Reopen runs `codex resume` with no start line, and Codex runs no hook
    # there until the user's first prompt.
    ("restore", False, "restore", True, None, False, False),
    ("resume", False, "resume", False, 1, False, False),
    ("reopen", False, "reopen", False, 1, False, False),
])
async def test_only_a_relaunch_with_a_start_line_or_the_trust_step_waits_on_a_quiet_codex_tab(
    store, relaunched, trust_step, intent, quitting, exit_code, spawn_trust_step, waits,
):
    async with _client() as client:
        session_id, first = await codex_launched(client, store, trust_step=trust_step)
        if intent == "reopen":
            # A reopen resumes the conversation by id, which its notes ride as the prompt, so it needs one recorded.
            with write_transaction(db_uri=store.db_uri) as db:
                tab = db.get(FactoryHostedTab, session_id)
                tab.harness_session_id = CODEX_CONVERSATION
                db.add(tab)
        await exit_tab(client, session_id=session_id, seq=first, quitting=quitting, exit_code=exit_code)
        answer = await relaunch(client=client, session_id=session_id, intent=intent, seq=first)
        assert answer.status_code == 200, answer.text
        seq = answer.json()["launch_seq"]
        assert answer.json()["trust_step"] is (relaunched == "trust_step")
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={**codex_spawn(), "trust_step": spawn_trust_step})
        assert put.status_code == 204, put.text
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(FactoryHostedTab, session_id).trust_step is spawn_trust_step
    due = spawned_at(store, session_id) + codex_trust.TRUST_TIMEOUT
    assert codex_trust._next_deadline(db_uri=store.db_uri) == (due if waits else None)
    report_quiet_codex_tabs(db_uri=store.db_uri, now=due + timedelta(minutes=5))
    row = agent_row(store, session_id)
    assert row.state == ("waiting_on_trust" if waits else "starting")
    assert kinds_after(store, seq).count("session.trust_pending") == int(waits)


async def test_codex_launch_and_restore_require_only_the_mcp_helper(store):
    from cowork.factory.contract import REPAIR_MCP_SHIM_PATH

    async with _client() as client:
        assert (await client.post(REPAIR_MCP_SHIM_PATH, headers=DESKTOP, params={"helper": "cowork-mcp"})).status_code == 204
        (store.home / "bin" / "cowork-mail").mkdir()
        session_id, seq = await codex_launched(client, store)
        await exit_tab(client, session_id=session_id, seq=seq, quitting=True, exit_code=None)
        answer = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
        assert answer.status_code == 200, answer.text


async def test_a_restored_codex_tab_reads_idle_at_its_conversations_telemetry_start(store):
    """The D6 live checks q3-b and q3-c, replayed: after Cowork quit with an Idle Codex tab, the restore runs
    ``codex resume <id>``, which sends ``codex.conversation_starts`` at once and runs no hook until the user's
    first prompt. The row reads Idle with no direction to trust the hooks, and the trust watcher leaves it."""
    async with _client() as client:
        session_id, first = await codex_launched(client, store)
        (launch,) = launches_of(store)
        scope = {"user_id": OWNER, "project_id": store.project_id, "work_item_id": launch.work_item_id,
                 "session_id": session_id, "harness": "codex_tab", "harness_session_id": CODEX_CONVERSATION,
                 "source": "hook"}
        append_event(db_uri=store.db_uri, event=SessionStarted(**scope, data={"cwd": "/work/wt"}))
        append_event(db_uri=store.db_uri, event=TurnStarted(**scope, data={"turn_index": 1, "opened_by": "user"}))
        append_event(db_uri=store.db_uri, event=TurnEnded(**scope, data={"turn_index": 1, "reason": "stop"}))
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(FactoryHostedTab, session_id).harness_session_id = CODEX_CONVERSATION
        assert (agent_row(store, session_id).state, agent_row(store, session_id).watch_level) == ("idle", "full")
        await exit_tab(client, session_id=session_id, seq=first, quitting=True, exit_code=None)
        answer = await relaunch(client=client, session_id=session_id, intent="restore", seq=first)
        assert answer.status_code == 200, answer.text
        assert answer.json()["harness_session_id"] == CODEX_CONVERSATION
        seq = answer.json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={**codex_spawn(), "harness_session_id": CODEX_CONVERSATION})
        assert put.status_code == 204, put.text
    assert agent_row(store, session_id).state == "starting"
    telemetry_started(store, session_id=session_id, seq=seq)
    report_quiet_codex_tabs(db_uri=store.db_uri, now=spawned_at(store, session_id) + timedelta(minutes=5))
    row = agent_row(store, session_id)
    assert (row.state, row.watch_level, row.watch_cause, row.harness_session_id) == ("idle", "none", None,
                                                                                     CODEX_CONVERSATION)
    assert kinds_after(store, seq) == ["session.started"]


@pytest.mark.parametrize("trust_step", [False, True])
async def test_codex_waits_after_ten_seconds_without_a_signal_then_user_end_wins(store, trust_step):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=trust_step)
        spawned = spawned_at(store, session_id)
        before = spawned + timedelta(seconds=9, milliseconds=999)
        report_quiet_codex_tabs(db_uri=store.db_uri, now=before)
        assert agent_row(store, session_id).state == "starting"
        due = spawned + timedelta(seconds=10)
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


async def test_a_codex_turn_whose_stop_fired_in_a_sidecar_outage_ends_incomplete_at_the_next_prompt(store):
    """Turn 1 ended while no sidecar listened, so the relay dropped its Stop. Turn 2's prompt closes turn 1's
    record as incomplete, before the session ends, and turn 2 completes on its own Stop."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
    launch, = launches_of(store)
    scope = {"user_id": OWNER, "project_id": store.project_id, "work_item_id": launch.work_item_id,
             "session_id": session_id, "harness": "codex_tab", "harness_session_id": CODEX_CONVERSATION,
             "source": "hook"}
    append_event(db_uri=store.db_uri, event=SessionStarted(**scope, data={"cwd": "/work/wt"}))
    append_event(db_uri=store.db_uri, event=TurnStarted(**scope, data={"turn_index": 1, "opened_by": "user"}))
    latest = events_after(db_uri=store.db_uri, after=seq)[-1].received_at
    restored = latest + timedelta(seconds=60)
    record_sidecar_restart(db_uri=store.db_uri, now=restored)

    def turn_records() -> list[tuple[int, bool]]:
        with read_transaction(db_uri=store.db_uri) as db:
            turns = db.exec(select(FactoryTurnRecordRow).where(FactoryTurnRecordRow.session_id == session_id)
                            .order_by(FactoryTurnRecordRow.turn_index)).all()
        return [(turn.turn_index, turn.complete) for turn in turns]

    assert turn_records() == []
    append_event(db_uri=store.db_uri, event=TurnStarted(**scope, at=restored + timedelta(seconds=2),
                                                        data={"turn_index": 2, "opened_by": "user"}))
    assert turn_records() == [(1, False)]
    append_event(db_uri=store.db_uri, event=TurnEnded(**scope, at=restored + timedelta(seconds=3),
                                                      data={"turn_index": 2, "reason": "stop"}))
    assert turn_records() == [(1, False), (2, True)]
    assert agent_row(store, session_id).state == "idle"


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
    assert (row.state, row.name) == ("starting", f"start-work-{short_work_item_id(store.work_item_id)}")


async def test_start_again_sets_ask_in_the_inbox_on_an_older_go_and_a_restore_keeps_it(store):
    """An older build used the go for the trust step with Ask in the Inbox off. No process ran the agent yet, so
    Start again starts it as a new go does, and the go keeps that for the agent's later restore."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store, trust_step=True)
        older = CODEX_PICK.model_copy(update={"ask_first": False})
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(AskRow, ASK).go_pick = older.model_dump(mode="json")
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=0)
        again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
        assert again.status_code == 200, again.text
        assert (again.json()["start_line"], again.json()["ask_first"]) == (START_LINE, True)
        with read_transaction(db_uri=store.db_uri) as db:
            assert GoPick.model_validate(db.get(AskRow, ASK).go_pick) == older.model_copy(update={"ask_first": True})
        seq = again.json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json=codex_spawn())
        assert put.status_code == 204, put.text
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
    assert restored.status_code == 200, restored.text
    assert (restored.json()["trust_step"], restored.json()["ask_first"]) == (False, True)


@pytest.mark.parametrize("intent", ["restore", "resume"])
async def test_a_codex_return_asks_first_without_rewriting_an_older_go(store, intent):
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        older = CODEX_PICK.model_copy(update={"ask_first": False})
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(AskRow, ASK).go_pick = older.model_dump(mode="json")
        if intent == "resume":
            await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
        restored = await relaunch(client=client, session_id=session_id, intent=intent, seq=seq)
    assert restored.status_code == 200, restored.text
    assert (restored.json()["ask_first"], restored.json()["plan_approved"]) == (True, False)
    with read_transaction(db_uri=store.db_uri) as db:
        assert GoPick.model_validate(db.get(AskRow, ASK).go_pick) == older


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


async def test_start_again_is_refused_on_a_claude_code_agent_that_reached_claude_code(store):
    """Its process ran the start line it got as its launch prompt, so nothing is owed."""
    recorded_go(store)
    session_id = str(uuid4())
    async with _client() as client:
        answer = await codex_check(client, session_id=session_id, harness="claude_code")
        seq = answer.json()["launch_seq"]
        conversation = str(uuid4())
        spawn = {**codex_spawn(), "harness_session_id": conversation}
        assert (await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                                 json=spawn)).status_code == 204
        append_event(db_uri=store.db_uri, event=SessionStarted(
            user_id=OWNER, project_id=store.project_id, session_id=session_id,
            work_item_id=store.work_item_id, harness="claude_code", source="hook", harness_session_id=conversation,
            data={"cwd": "/work/wt"},
        ))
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


async def test_a_quit_during_a_gos_trust_step_stores_no_end_and_leaves_it_to_the_restore(store, releases):
    """Must stay free: the launch opened the trust step, and a quit during it leaves the row and the launch for
    the restore, which opens the trust step again."""
    recorded_go(store, pick=CODEX_PICK)
    session_id = str(uuid4())
    async with _client() as client:
        seq = (await codex_check(client, session_id=session_id, trust_step=True)).json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={**codex_spawn(), "trust_step": True})
        assert put.status_code == 204, put.text
        report_quiet_codex_tabs(db_uri=store.db_uri, now=spawned_at(store, session_id) + timedelta(seconds=10))
        await exit_tab(client, session_id=session_id, seq=seq, quitting=True, exit_code=None)
        row = agent_row(store, session_id)
        assert (row.state, row.trust_step, row.owes_start_line) == ("waiting_on_trust", True, True)
        assert kinds_after(store, seq) == ["session.trust_pending"]
        assert [tab["session_id"] for tab in await restorable(client=client)] == [session_id]
    assert releases == []


# Codex's trust step in place of a relaunch's resume.


async def restored_idle_codex_tab(client: httpx.AsyncClient, store: Store, *, trust_step: bool,
                                  telemetry: str = "cowork") -> tuple[str, int]:
    """A Codex tab whose finished turn left it Idle on ``CODEX_CONVERSATION``, then Cowork quit, and its restore's
    process registered: desktop main's trust step in place of ``codex resume`` when ``trust_step``, as while Codex
    doesn't trust Cowork's hooks. The restore records ``telemetry``. The session id and the restore's launch seq."""
    session_id, first = await codex_launched(client, store)
    (launch,) = launches_of(store)
    scope = {"user_id": OWNER, "project_id": store.project_id, "work_item_id": launch.work_item_id,
             "session_id": session_id, "harness": "codex_tab", "harness_session_id": CODEX_CONVERSATION,
             "source": "hook"}
    append_event(db_uri=store.db_uri, event=SessionStarted(**scope, data={"cwd": "/work/wt"}))
    append_event(db_uri=store.db_uri, event=TurnStarted(**scope, data={"turn_index": 1, "opened_by": "user"}))
    append_event(db_uri=store.db_uri, event=TurnEnded(**scope, data={"turn_index": 1, "reason": "stop"}))
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryHostedTab, session_id).harness_session_id = CODEX_CONVERSATION
    assert agent_row(store, session_id).state == "idle"
    await exit_tab(client, session_id=session_id, seq=first, quitting=True, exit_code=None)
    answer = await relaunch(client=client, session_id=session_id, intent="restore", seq=first, telemetry=telemetry)
    assert answer.status_code == 200, answer.text
    assert (answer.json()["trust_step"], answer.json()["harness_session_id"]) == (False, CODEX_CONVERSATION)
    seq = answer.json()["launch_seq"]
    put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json={
        **codex_spawn(), "harness_session_id": CODEX_CONVERSATION, "trust_step": trust_step,
    })
    assert put.status_code == 204, put.text
    return session_id, seq


def replayed_row(store: Store, session_id: str) -> tuple[SessionProjection | None, SessionProjection]:
    """The agent's row reduced again from its stored events alone, as an upgrade's replay reduces it, beside the
    stored row."""
    with read_transaction(db_uri=store.db_uri) as db:
        row = None
        for event in db.exec(select(FactoryEventRow).where(FactoryEventRow.session_id == session_id)
                             .order_by(FactoryEventRow.seq)).all():
            row = reduce_session(row, event)
        stored = SessionProjection.model_validate(db.get(FactorySessionRow, session_id).projection)
    return row, stored


def asks_of(store: Store, session_id: str) -> list[tuple[str, str, str]]:
    with read_transaction(db_uri=store.db_uri) as db:
        return sorted((ask.kind, ask.state, ask.summary or "")
                      for ask in db.exec(select(AskRow).where(AskRow.session_id == session_id)).all())


async def resume_in_place_exit(client: httpx.AsyncClient, store: Store, *, session_id: str, seq: int,
                               restarted: bool) -> int:
    """Desktop main's Start again on an in-place trust step's Stopped row: intent ``resume`` on the row's
    ``launch_seq``, which after a restart is the only launch desktop main knows. Its process resumes the
    conversation, and the row reads Idle at its telemetry start. The Start again's launch seq."""
    row = agent_row(store, session_id)
    assert (row.harness, row.state, row.group, row.action_code) == ("codex_tab", "stopped", "stopped", "resume")
    assert (row.trust_step, row.owes_start_line, row.launch_seq) == (True, False, seq)
    if restarted:
        record_sidecar_restart(db_uri=store.db_uri, now=datetime.now(UTC))
    refused = await relaunch(client=client, session_id=session_id, intent="start_again", seq=row.launch_seq)
    assert (refused.status_code, refused.json()["detail"]) == (409, "not_startable_again")
    response = await relaunch(client=client, session_id=session_id, intent="resume", seq=row.launch_seq)
    assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["trust_step"], answer["start_line"], answer["harness_session_id"]) == (False, None, CODEX_CONVERSATION)
    again = answer["launch_seq"]
    row = agent_row(store, session_id)
    assert (row.state, row.trust_step, row.launch_seq) == ("starting", False, again)
    put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=again),
                           json={**codex_spawn(), "harness_session_id": CODEX_CONVERSATION})
    assert put.status_code == 204, put.text
    telemetry_started(store, session_id=session_id, seq=again)
    row = agent_row(store, session_id)
    assert (row.state, row.harness_session_id, row.conversation_count) == ("idle", CODEX_CONVERSATION, 1)
    return again


@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("waited", [False, True])
@pytest.mark.parametrize("exit_code", [0, 1, None])
async def test_a_trust_step_in_place_of_a_restores_resume_that_exits_alone_ends_stopped_and_start_again_resumes(
    store, releases, exit_code, waited, restarted,
):
    """While Codex doesn't trust Cowork's hooks, desktop main runs Codex's trust step in place of the restore's
    ``codex resume``, and only its spawn says so. Its exit alone, as when the user trusts the hooks and quits
    Codex, whatever its code, leaves the agent Stopped with Resume, keeps its folders, stores no Failed, opens no
    ended card and ends the launch, and the row reads so from its stored events alone. Desktop main's Start again
    relaunches with intent ``resume`` on the row's ``launch_seq``, while it still holds the exited tab and after a
    restart when it holds none, and the relaunch brings the agent back as a restore does."""
    async with _client() as client:
        session_id, seq = await restored_idle_codex_tab(client, store, trust_step=True)
        row = agent_row(store, session_id)
        assert (row.state, row.trust_step, row.owes_start_line) == ("starting", True, False)
        if waited:
            report_quiet_codex_tabs(db_uri=store.db_uri, now=spawned_at(store, session_id) + timedelta(seconds=10))
            assert agent_row(store, session_id).state == "waiting_on_trust"
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=exit_code)
        row = agent_row(store, session_id)
        assert (row.state, row.group, row.line_code, row.action_code) == ("stopped", "stopped", "stopped", "resume")
        assert (row.trust_step, row.owes_start_line, row.launch_seq) == (True, False, seq)
        assert releases == []
        assert kinds_after(store, seq) == [
            "adapter.degraded", *(["session.trust_pending"] if waited else []), "session.ended",
        ]
        assert asks_of(store, session_id) == []
        replayed, stored = replayed_row(store, session_id)
        assert replayed == stored
        assert await restorable(client=client) == []
        await resume_in_place_exit(client, store, session_id=session_id, seq=seq, restarted=restarted)
    assert releases == []


@pytest.mark.parametrize("intent", ["restore", "resume"])
@pytest.mark.parametrize("trusted", [False, True])
@pytest.mark.parametrize("waited", [False, True])
@pytest.mark.parametrize("exit_code", [None, 0, 1])
async def test_a_quit_during_a_trust_step_in_place_stores_no_end_and_leaves_it_to_the_restore(
    store, releases, exit_code, waited, trusted, intent,
):
    """Cowork quits while the trust step desktop main opened in place of the restore's ``codex resume`` runs. As
    for any other quit, the sidecar stores no end, keeps the folders and leaves the launch open, so the next
    start's restore relaunches the agent: desktop main opens the trust step in place again while Codex still
    doesn't trust the hooks, whose own exit then reads Stopped, or resumes the conversation once it does.
    Desktop main's Start again on the live tab stops it as a quit does, then relaunches with intent ``resume``,
    which the quit's receipt lets through as well."""
    async with _client() as client:
        session_id, seq = await restored_idle_codex_tab(client, store, trust_step=True)
        if waited:
            report_quiet_codex_tabs(db_uri=store.db_uri, now=spawned_at(store, session_id) + timedelta(seconds=10))
        await exit_tab(client, session_id=session_id, seq=seq, quitting=True, exit_code=exit_code)
        row = agent_row(store, session_id)
        assert (row.state, row.trust_step, row.owes_start_line) == (
            "waiting_on_trust" if waited else "starting", True, False,
        )
        assert kinds_after(store, seq) == ["adapter.degraded", *(["session.trust_pending"] if waited else [])]
        assert releases == []
        replayed, stored = replayed_row(store, session_id)
        assert replayed == stored
        if intent == "restore":
            record_sidecar_restart(db_uri=store.db_uri, now=datetime.now(UTC))
        (listed,) = await restorable(client=client)
        assert (listed["session_id"], listed["launch_seq"], listed["harness_session_id"]) == (
            session_id, seq, CODEX_CONVERSATION,
        )
        response = await relaunch(client=client, session_id=session_id, intent=intent, seq=seq)
        assert response.status_code == 200, response.text
        answer = response.json()
        assert (answer["trust_step"], answer["start_line"], answer["harness_session_id"]) == (False, None, CODEX_CONVERSATION)
        again = answer["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=again), json={
            **codex_spawn(), "harness_session_id": CODEX_CONVERSATION, "trust_step": not trusted,
        })
        assert put.status_code == 204, put.text
        if trusted:
            telemetry_started(store, session_id=session_id, seq=again)
            row = agent_row(store, session_id)
            assert (row.state, row.trust_step, row.harness_session_id) == ("idle", False, CODEX_CONVERSATION)
        else:
            assert (agent_row(store, session_id).state, agent_row(store, session_id).trust_step) == ("starting", True)
            await exit_tab(client, session_id=session_id, seq=again, quitting=False, exit_code=exit_code)
            await resume_in_place_exit(client, store, session_id=session_id, seq=again, restarted=True)
    assert releases == []


@pytest.mark.parametrize("quitting", [False, True])
async def test_a_trust_step_in_place_of_a_stopped_agents_resume_leaves_resume_on_its_row_or_a_quit_restores_it(
    store, releases, quitting,
):
    """Stop now leaves the row Stopped, and its Resume, the user's go, takes it out of Stopped. While Codex doesn't
    trust Cowork's hooks, that Resume's process runs the trust step in place. Its exit alone leaves the row Stopped
    with Resume, and the relaunch accepts intent ``resume`` on the row's ``launch_seq``. A quit leaves the row as
    it was, so the next start's restore resumes the conversation, as it does for any trust step a quit cut."""
    async with _client() as client:
        session_id, first = await restored_idle_codex_tab(client, store, trust_step=False)
        telemetry_started(store, session_id=session_id, seq=first)
        stopped = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id})
        assert stopped.status_code == 200, stopped.text
        await exit_tab(client, session_id=session_id, seq=first, quitting=True, exit_code=None)
        response = await relaunch(client=client, session_id=session_id, intent="resume", seq=first)
        assert response.status_code == 200, response.text
        seq = response.json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json={
            **codex_spawn(), "harness_session_id": CODEX_CONVERSATION, "trust_step": True,
        })
        assert put.status_code == 204, put.text
        await exit_tab(client, session_id=session_id, seq=seq, quitting=quitting, exit_code=None if quitting else 0)
        assert "failed" not in kinds_after(store, seq)
        replayed, stored = replayed_row(store, session_id)
        assert replayed == stored
        listed = await restorable(client=client)
        if quitting:
            assert [(tab["session_id"], tab["launch_seq"], tab["state"]) for tab in listed] == [(session_id, seq, "starting")]
            restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
            assert restored.status_code == 200, restored.text
            answer = restored.json()
            assert (answer["trust_step"], answer["start_line"], answer["harness_session_id"]) == (
                False, None, CODEX_CONVERSATION,
            )
        else:
            assert listed == []
            await resume_in_place_exit(client, store, session_id=session_id, seq=seq, restarted=quitting)
    assert releases == []


async def failed_resume(client: httpx.AsyncClient, store: Store) -> tuple[str, int]:
    """A restored Codex tab that exited alone with code 1, which reads Failed, then its Resume."""
    session_id, first = await restored_idle_codex_tab(client, store, trust_step=False)
    telemetry_started(store, session_id=session_id, seq=first)
    await exit_tab(client, session_id=session_id, seq=first, quitting=False, exit_code=1)
    assert agent_row(store, session_id).state == "failed"
    response = await relaunch(client=client, session_id=session_id, intent="resume", seq=first)
    assert response.status_code == 200, response.text
    return session_id, response.json()["launch_seq"]


async def reopen_after_end_agent(client: httpx.AsyncClient, store: Store) -> tuple[str, int]:
    """A restored Codex tab that End agent ended, then its Reopen."""
    session_id, first = await restored_idle_codex_tab(client, store, trust_step=False)
    assert (await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)).status_code == 204
    await exit_tab(client, session_id=session_id, seq=first, quitting=False, exit_code=0)
    response = await relaunch(client=client, session_id=session_id, intent="reopen", seq=first)
    assert response.status_code == 200, response.text
    return session_id, response.json()["launch_seq"]


@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("relaunched", [failed_resume, reopen_after_end_agent])
async def test_a_trust_step_in_place_of_a_resume_or_a_reopen_ends_stopped_and_start_again_resumes(
    store, releases, relaunched, restarted,
):
    """The trust step desktop main opens in place of a Resume's or a Reopen's ``codex resume`` ends as one in place
    of a restore's does: Stopped with Resume at its exit alone, no Failed, no new ended card, no folders given up,
    and Start again resumes the conversation, with or without a restart."""
    async with _client() as client:
        session_id, seq = await relaunched(client, store)
        released = list(releases)
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json={
            **codex_spawn(), "harness_session_id": CODEX_CONVERSATION, "trust_step": True,
        })
        assert put.status_code == 204, put.text
        asks, before = asks_of(store, session_id), kinds_after(store, seq)
        assert before[-1] == "adapter.degraded"
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=0)
        assert kinds_after(store, seq) == [*before, "session.ended"]
        assert (releases, asks_of(store, session_id)) == (released, asks)
        replayed, stored = replayed_row(store, session_id)
        assert replayed == stored
        await resume_in_place_exit(client, store, session_id=session_id, seq=seq, restarted=restarted)


@pytest.mark.parametrize("quitting", [False, True])
async def test_a_trust_step_in_place_of_a_start_again_still_owes_the_start_line(store, releases, quitting):
    """Must stay free: a go's trust step keeps its Start again. Desktop main's Start again on a stopped trust step
    after a restart reads no hook trust first, and while Codex still doesn't trust Cowork's hooks its process runs
    the trust step in place of the start line. The start line stays owed, so the row's Start again sends it, and
    the next start's restore after a quit opens the trust step again."""
    async with _client() as client:
        session_id, first = await codex_launched(client, store, trust_step=True)
        await exit_tab(client, session_id=session_id, seq=first, quitting=False, exit_code=0)
        response = await relaunch(client=client, session_id=session_id, intent="start_again", seq=first)
        assert (response.status_code, response.json()["start_line"]) == (200, START_LINE)
        seq = response.json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={**codex_spawn(), "trust_step": True})
        assert put.status_code == 204, put.text
        row = agent_row(store, session_id)
        assert (row.state, row.trust_step, row.owes_start_line) == ("starting", True, True)
        assert codex_trust._next_deadline(db_uri=store.db_uri) == spawned_at(store, session_id) + codex_trust.TRUST_TIMEOUT
        await exit_tab(client, session_id=session_id, seq=seq, quitting=quitting, exit_code=None if quitting else 0)
        assert "failed" not in kinds_after(store, seq)
        assert (releases, asks_of(store, session_id)) == ([], [])
        row = agent_row(store, session_id)
        assert (row.trust_step, row.owes_start_line, row.launch_seq) == (True, True, seq)
        if quitting:
            assert row.state == "starting"
            (listed,) = await restorable(client=client)
            assert listed["launch_seq"] == seq
            restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
            assert restored.status_code == 200, restored.text
            assert (restored.json()["trust_step"], restored.json()["start_line"]) == (True, None)
        else:
            assert (row.state, row.action_code) == ("stopped", "resume")
            again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=row.launch_seq)
            assert (again.status_code, again.json()["start_line"]) == (200, START_LINE)


@pytest.mark.parametrize("ended", ["stop_now", "failed_resume"])
async def test_an_ordinary_stopped_or_failed_codex_row_reads_no_trust_step(store, ended):
    """Must stay free: a Stopped or Failed row whose process ran the agent reads ``trust_step`` false and owes no
    start line, so the window's Start again for a trust step's row never shows on it."""
    async with _client() as client:
        if ended == "stop_now":
            session_id, seq = await restored_idle_codex_tab(client, store, trust_step=False)
            telemetry_started(store, session_id=session_id, seq=seq)
            stopped = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id})
            assert stopped.status_code == 200, stopped.text
            await exit_tab(client, session_id=session_id, seq=seq, quitting=True, exit_code=None)
        else:
            session_id, seq = await failed_resume(client, store)
            put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json={
                **codex_spawn(), "harness_session_id": CODEX_CONVERSATION,
            })
            assert put.status_code == 204, put.text
            telemetry_started(store, session_id=session_id, seq=seq)
            await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
    row = agent_row(store, session_id)
    assert (row.state, row.group, row.trust_step, row.owes_start_line) == (
        "stopped" if ended == "stop_now" else "failed", "stopped", False, False,
    )


@pytest.mark.parametrize(("trust_step", "state", "released"), [
    # Must hold: a trust step's exit 0 keeps the folders for Start again.
    (True, "stopped", False),
    # Must stay free: the exit code decides for a process whose own exporter keeps Cowork's telemetry out.
    (False, "done", True),
])
async def test_a_trust_step_in_place_keeps_its_folders_where_its_own_exporter_lets_exit_0_end_the_agent(
    store, releases, trust_step, state, released,
):
    """With ``user_exporter`` a Codex tab may run with no hook and no telemetry, so an exit 0 alone reads as the
    agent's end, which gives up its folders (``session_launches.reached_harness``). The trust step runs no agent."""
    async with _client() as client:
        session_id, seq = await restored_idle_codex_tab(client, store, trust_step=trust_step, telemetry="user_exporter")
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=0)
    assert agent_row(store, session_id).state == state
    assert releases == ([session_id] if released else [])


@pytest.mark.parametrize("trust_step", [True, False])
async def test_telemetry_from_a_trust_step_in_place_of_a_resume_moves_nothing(store, trust_step):
    """Must hold: the trust step carries no telemetry token and runs no agent, so a telemetry start under the
    launch's token stores nothing, as for a launch that opened the trust step. Must stay free: a restore that runs
    ``codex resume`` reads Idle at it."""
    async with _client() as client:
        session_id, seq = await restored_idle_codex_tab(client, store, trust_step=trust_step)
    telemetry_started(store, session_id=session_id, seq=seq)
    row = agent_row(store, session_id)
    assert (row.state, row.trust_step) == (("starting", True) if trust_step else ("idle", False))
    assert kinds_after(store, seq) == (["adapter.degraded"] if trust_step else ["session.started"])


@pytest.mark.parametrize(("quitting", "exit_code", "state", "ended"), [
    # Cowork quits an Idle restored tab: the row stays Idle, and the next start restores it.
    (True, None, "idle", False),
    # The restored tab exits 0 alone after it reached Codex: the agent's end, which gives up its folders and opens
    # the ended card that the trust step's exit leaves closed.
    (False, 0, "done", True),
])
async def test_a_restore_with_no_trust_step_keeps_its_quit_and_its_clean_exit(
    store, releases, quitting, exit_code, state, ended,
):
    """Must stay free: a restore whose process runs ``codex resume`` ends as it always did."""
    async with _client() as client:
        session_id, seq = await restored_idle_codex_tab(client, store, trust_step=False)
        telemetry_started(store, session_id=session_id, seq=seq)
        assert agent_row(store, session_id).state == "idle"
        await exit_tab(client, session_id=session_id, seq=seq, quitting=quitting, exit_code=exit_code)
        row = agent_row(store, session_id)
        assert (row.state, row.trust_step) == (state, False)
        assert kinds_after(store, seq) == ["session.started", *(["session.ended", "ask.opened"] if ended else [])]
        with read_transaction(db_uri=store.db_uri) as db:
            cards = db.exec(select(AskRow.kind, AskRow.summary).where(AskRow.session_id == session_id)).all()
        assert cards == ([("next_agent", "Plan ended without a hand-off.")] if ended else [])
        assert [tab["session_id"] for tab in await restorable(client=client)] == ([] if ended else [session_id])
    assert releases == ([session_id] if ended else [])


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


async def test_a_codex_tabs_relaunch_answers_the_model_the_user_picked_in_the_tab(store):
    """The answer's model is the one ``/model`` in the tab last picked, which the hook adapter stores as
    ``model.changed``. Start again passes it as ``-m``, and so does a resume through Codex's picker, beside the
    row's resume effort. ``codex resume <id>`` passes neither, since Codex then restores the conversation's saved
    model and effort."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        (launch,) = launches_of(store)
        append_event(db_uri=store.db_uri, event=ModelChanged(
            user_id=OWNER, project_id=store.project_id, work_item_id=launch.work_item_id, session_id=session_id,
            harness="codex_tab", harness_session_id=CODEX_CONVERSATION, source="hook",
            data=ModelChangedData(from_model="gpt-5.5", to_model="gpt-6-luna", by="tab"),
        ))
        await exit_tab(client, session_id=session_id, seq=seq, quitting=False, exit_code=1)
        response = await relaunch(client=client, session_id=session_id, intent="resume", seq=seq)
    assert response.status_code == 200, response.text
    assert (response.json()["model"], response.json()["resume_model"]) == ("gpt-6-luna", None)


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


@pytest.mark.parametrize("harness", ["codex_tab", "codex_engine"])
async def test_an_older_windows_codex_click_reads_back_as_it_was_sent(api, body, factory_home, harness):
    """An older window starts the agent only when the pick it reads back equals the one it clicked, Ask in the Inbox
    included, and its click held none. So the pick a window reads leaves out the Ask in the Inbox the go records."""
    clicked = {**CODEX_START_PICK, "harness": harness}
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "pick": clicked})
        assert posted.status_code == 201, posted.text
        receipt = posted.json()
        opening = await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/launch-opening", headers=START,
                                   params={"ask_id": receipt["proposal_ask_id"]})
    assert opening.status_code == 200, opening.text
    assert (opening.json()["state"], opening.json()["pick"]) == ("approved", clicked)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.get(AskRow, receipt["proposal_ask_id"]).go_pick["ask_first"] is True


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


async def test_a_codex_tab_in_a_plain_folder_keeps_the_steps_its_skill_declares(store):
    """The work item has no repository, so the tab gets no copy of the skill. Its launch still records the skill's
    steps, which hold the stage, and its memory tells the agent about them."""
    test_launch_go._your_start_work(metadata='  cowork.steps: "design: Design (stop)"\n')
    recorded_go(store, pick=CODEX_PICK)
    async with _client() as client:
        go = await codex_check(client, session_id=str(uuid4()))
    assert go.status_code == 200, go.text
    assert go.json()["plugin_skills"] == []
    (launch,) = launches_of(store)
    assert [step["id"] for step in launch.data["stage_steps"]] == [
        "draft", "ticket_draft", "design", "sign_off", "create_ticket",
    ]
    assert 'design ("Design", skill stop)' in go.json()["memory_md"]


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
    ).ask_id
    async with api as client:
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        refused = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START, json={
            "decision": "start", "opened_seq": card.opened_seq, "pick": CODEX_START_PICK, "memory_level": None,
        })
    assert (refused.status_code, refused.json()) == (422, {"detail": "unsupported_start_proposal"})


# ``cowork-mcp hooks``: the MCP server a Codex tab's hook definitions name. Without a session folder it decides
# nothing and reaches no sidecar; with one it relays each permission_request call (test_codex_permission_asks.py).

PERMISSION_FIXTURES = Path(__file__).with_name("fixtures")


def hooks_exchange(*messages: object) -> list[dict]:
    lines = b"".join((message if isinstance(message, bytes) else json.dumps(message).encode()) + b"\n"
                     for message in messages)
    output = io.BytesIO()
    mcp_bridge.run(argv=["cowork-mcp", "hooks"], named=None, source=io.BytesIO(lines), output=output)
    return [json.loads(line) for line in output.getvalue().splitlines()]


def test_with_no_session_folder_the_hooks_server_offers_one_permission_tool_that_decides_nothing():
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


def mcp_capability(store: Store, *, session_id: str, seq: int) -> str:
    """The raw mcp token of Codex tab launch ``seq``, as desktop main writes it into the session's tokens.json."""
    launch = next(launch for launch in launches_of(store) if launch.seq == seq)
    return capability_tokens.mint(purpose="mcp", session_id=session_id, scope=SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=launch.work_item_id,
        harness="codex_tab", flow_agent=launch.data["flow_agent"], launch_mode=None, launch_seq=seq,
    ))


async def test_with_a_session_folder_the_installed_shim_relays_a_permission_request(store):
    """Codex 0.173.0's calls for an MCP tool each open a card that states the tool's every argument, so each call
    waits for the Inbox alone, since Codex shows no prompt then, and the Inbox's Allow once comes back through the
    shim (``codex_0_173_permission_mcp_tools.jsonl``)."""
    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
    folder = store.home / "factory" / "sessions" / session_id
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    tokens = folder / "tokens.json"
    tokens.write_text(json.dumps({"mcp": mcp_capability(store, session_id=session_id, seq=seq)}))
    tokens.chmod(0o600)
    hook_listener.install_mcp_shim(home=store.home)
    listener = await hook_listener.serve_hook_app(create_hook_app(db_uri=store.db_uri), home=store.home)
    environment = {"PATH": os.environ.get("PATH", ""), "COWORK_SESSION_FOLDER": str(folder)}
    process = await asyncio.create_subprocess_exec(
        store.home / "bin" / "cowork-mcp", "hooks", env=environment,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    replies = {}
    try:
        # Codex keeps stdin open while its session runs. Closing it would abandon a call still in flight.
        process.stdin.write((PERMISSION_FIXTURES / "codex_0_173_permission_mcp_tools.jsonl").read_bytes())
        await process.stdin.drain()
        async with asyncio.timeout(10):
            while len(opened := [ask_id for ask_id, state in _ask_states(store, session_id) if state == "open"]) < 2:
                await asyncio.sleep(0.05)
        for ask_id in opened:
            get_ask_broker(db_uri=store.db_uri).answer(ask_id=ask_id, body={"decision": "allow_once"})
        while not {3, 4} <= replies.keys():
            line = await asyncio.wait_for(process.stdout.readline(), timeout=10)
            assert line, "the bridge exited before it answered both calls"
            reply = json.loads(line)
            replies[reply["id"]] = reply
        process.stdin.close()
        assert await asyncio.wait_for(process.wait(), timeout=10) == 0
        assert await process.stderr.read() == b""
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        await listener.stop()
    assert [replies[request_id]["result"]["content"][0]["text"] for request_id in (3, 4)] == [ALLOW] * 2
    with read_transaction(db_uri=store.db_uri) as db:
        assert {tuple(row.answerable_in) for row in db.exec(select(AskRow).where(AskRow.session_id == session_id))} == {
            ("inbox",),
        }


def _ask_states(store: Store, session_id: str) -> list[tuple[str, str]]:
    with read_transaction(db_uri=store.db_uri) as db:
        return [(row.ask_id, row.state) for row in db.exec(select(AskRow).where(AskRow.session_id == session_id))]


@pytest.mark.parametrize("harness", [harness for harness in get_args(Harness) if harness != "codex_tab"])
async def test_any_other_agents_token_gets_wrong_agent_from_the_hooks_route_and_one_security_denied(store, harness):
    """The route refuses the ``mcp`` token of every harness but a Codex tab's, a Codex engine's included."""
    scope = SessionScope(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id,
                         work_item_id=store.work_item_id, harness=harness, flow_agent="build",
                         launch_mode="own_login" if harness == "claude_code" else None)
    token = capability_tokens.mint(purpose="mcp", session_id="other-agent", scope=scope)
    call = (PERMISSION_FIXTURES / "codex_0_173_permission_shell.jsonl").read_bytes().splitlines()[4]
    transport = httpx.ASGITransport(app=create_hook_app(db_uri=store.db_uri))
    async with httpx.AsyncClient(transport=transport, base_url="http://cowork") as hooks:
        response = await hooks.post(MCP_HOOKS_PATH, content=call, headers={
            MCP_TOKEN_HEADER: token, "X-Cowork-MCP-Client": "c" * 32,
        })
    assert response.json() == {"jsonrpc": "2.0", "id": 3, "result": {
        "content": [{"type": "text", "text": "wrong_agent"}], "isError": True,
    }}
    with read_transaction(db_uri=store.db_uri) as db:
        denied = db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "security.denied")).all()
        assert not db.exec(select(AskRow)).all()
    assert [(row.session_id, row.harness, row.data) for row in denied] == [
        ("other-agent", harness, {"route": MCP_HOOKS_PATH, "reason": "wrong_agent"}),
    ]


async def test_a_codex_tab_loads_its_projects_slots_at_the_go_and_refreshes_them_on_relaunch(store, tmp_path):
    test_launch_go.plant_memory(store)
    recorded_go(store, pick=CODEX_PICK)
    session_id = str(uuid4())
    worktree = tmp_path / "worktree"
    tier = worktree / ".anton" / "memory"
    tier.mkdir(parents=True)
    (tier / "rules.md").write_text("This rule belongs to the worktree.")
    rules = store.home / "projects" / "alpha" / ".anton" / "memory" / "rules.md"
    async with _client() as client:
        go = await codex_check(client, session_id=session_id, trust_step=True)
        assert go.status_code == 200, go.text
        seq = go.json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={**codex_spawn(), "cwd": str(worktree)})
        assert put.status_code == 204, put.text
        rules.write_text("Load the project's latest rule.")
        again = await relaunch(client=client, session_id=session_id, intent="start_again", seq=seq)
    assert again.status_code == 200, again.text
    for answer, rule in ((go.json(), "Never touch the vendored folder."), (again.json(), "Load the project's latest rule.")):
        memory = answer["memory_md"]
        assert "Your job skill is" not in memory
        ordered = ("Sam, staff engineer", "Always run the tests before a commit.", rule, "The sync job retries three times.")
        assert [memory.index(text) for text in ordered] == sorted(memory.index(text) for text in ordered)
        assert "This rule belongs to the worktree." not in memory
    assert "Never touch the vendored folder." not in again.json()["memory_md"]
