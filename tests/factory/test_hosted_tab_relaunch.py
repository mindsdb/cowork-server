"""The relaunch through the real app: desktop main starts a hosted Claude Code
agent's process again on its recorded conversation, as a new launch of the
same session, after a quit, a crash, an exit alone or End agent.

Each refusal is checked on the store: a refused relaunch records no launch.
"""

import errno
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from sqlmodel import select

from cowork import capability_tokens as caps
from cowork.coding.skill_layers import read_bundle
from cowork.common import paths
from cowork.factory import events as ev
from cowork.factory import records_delete as records_delete_module
from cowork.factory import relaunch as relaunch_module
from cowork.factory.ask_broker import RELAUNCH_WITHDRAW_REASON, get_ask_broker
from cowork.factory.ask_records import Ask, Grant
from cowork.factory.claude_permission_asks import go_mode
from cowork.factory.contract import (
    ERROR_SKILL_HEADER,
    ERROR_SKILL_LAYER_HEADER,
    FACTORY_WORK_ITEMS_PATH,
    HOSTED_TAB_EXIT_PATH,
    HOSTED_TAB_PATH,
    HOSTED_TAB_RELAUNCH_PATH,
    HOSTED_TABS_RESTORABLE_PATH,
    LAUNCH_SEQ_HEADER,
    NEWEST_LAUNCH_SEQ_HEADER,
    SESSION_END_PATH,
    STOP_NOW_PATH,
)
from cowork.factory.credentials import HOOK_TOKEN_HEADER, HOOKS_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.hooks import create_hook_app
from cowork.factory.launches import hosted_skill_runtime
from cowork.factory.library import store_library_folder, write_page
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactoryHostedTab, FactoryLaunchCancellation, FactorySessionRow, FactoryWorkItemRow,
)
from cowork.factory.records import LibraryUpdateSessionRecord, launch_pick, read_session_record
from cowork.factory.records_delete import RecordsDeleteCleanupFailed, delete_agent_records, delete_all_records
from cowork.factory.session_launches import active_launch_named
from cowork.factory.session_state import SessionProjection
from cowork.factory.skill_layer_contract import FACTORY_SESSION_SKILL_FILES_PATH
from cowork.factory.snapshot import read_factory_state
from cowork.factory.starter_skills import starter_skill_names
from cowork.factory.work_item_contracts import WorkItemPatch, short_work_item_id
from cowork.factory.work_items import get_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_factory_mcp import kept_versions, library_call
from tests.factory.test_launch_go import (  # noqa: F401
    DESKTOP, HARNESS_VERSION, OWNER, PICK, REPOSITORY_FACTS_LINE, START_HEADERS, WINDOW, Store, _client, _start_request,
    _your_start_work, assert_inline_builtin, check, launches_of, plant_memory, plant_repository_facts, recorded_go, refused_skill,
    settle_processes, start_work_frame, store,
)

PID = 4242


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The relaunch routes act for the signed-in account."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


@dataclass(frozen=True)
class Agent:
    session_id: str
    launch_seq: int
    conversation: str


def seq_headers(*, seq: int) -> dict[str, str]:
    return {**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)}


def spawn_body(*, agent: Agent, pid: int = PID, permission_pick: str | None = "default") -> dict:
    return {
        "harness_session_id": agent.conversation, "pid": pid, "cwd": "/work/wt", "worktree": "wt-1",
        "extra_dirs": ["/work/other"], "resume_effort": "xhigh", "permission_pick": permission_pick, "cowork_tools": "flags",
    }


def hook_scope(*, store: Store, agent: Agent, work_item_id: str | None = None) -> dict:
    return dict(user_id=OWNER, project_id=store.project_id, session_id=agent.session_id,
                work_item_id=work_item_id, harness="claude_code", source="hook", harness_session_id=agent.conversation)


def started(*, store: Store, agent: Agent, work_item_id: str | None = None) -> None:
    """Claude Code's SessionStart, as the hook adapter records it."""
    append_event(db_uri=store.db_uri, event=ev.SessionStarted(
        **hook_scope(store=store, agent=agent, work_item_id=work_item_id), data=ev.SessionStartedData(cwd="/work/wt"),
    ))


def worked(*, store: Store, agent: Agent, turns: int, work_item_id: str | None = None) -> None:
    scope = hook_scope(store=store, agent=agent, work_item_id=work_item_id)
    for index in range(1, turns + 1):
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **scope, data=ev.TurnStartedData(turn_index=index, opened_by="user"),
        ))
        append_event(db_uri=store.db_uri, event=ev.TurnEnded(
            **scope, data=ev.TurnEndedData(turn_index=index, reason="stop"),
        ))


async def spawned(*, client: httpx.AsyncClient, agent: Agent, seq: int | None = None, pid: int = PID,
                  permission_pick: str | None = "default") -> None:
    put = await client.put(HOSTED_TAB_PATH.format(session_id=agent.session_id),
                           headers=seq_headers(seq=seq or agent.launch_seq),
                           json=spawn_body(agent=agent, pid=pid, permission_pick=permission_pick))
    assert put.status_code == 204, put.text


async def launched(*, client: httpx.AsyncClient, store: Store, turns: int = 1, headers=DESKTOP) -> Agent:
    """A Start work agent on the store's work item, its process registered, after ``turns`` turns."""
    recorded_go(store)
    session_id = str(uuid4())
    answer = await check(client, session_id=session_id, headers=headers)
    assert answer.status_code == 200, answer.text
    agent = Agent(session_id=session_id, launch_seq=answer.json()["launch_seq"], conversation=str(uuid4()))
    await spawned(client=client, agent=agent)
    started(store=store, agent=agent, work_item_id=store.work_item_id)
    worked(store=store, agent=agent, turns=turns, work_item_id=store.work_item_id)
    return agent


async def exited(*, client: httpx.AsyncClient, agent: Agent, quitting: bool, seq: int | None = None,
                 exit_code: int | None = 0, pid: int | None = PID) -> None:
    posted = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=agent.session_id),
                               headers=seq_headers(seq=seq or agent.launch_seq),
                               json={"quitting": quitting, "exit_code": exit_code, "pid": pid})
    assert posted.status_code == 204, posted.text


async def relaunch(*, client: httpx.AsyncClient, session_id: str, intent: str, seq: int | None,
                   headers: dict[str, str] | None = None, **body) -> httpx.Response:
    sent = headers if headers is not None else (seq_headers(seq=seq) if seq is not None else DESKTOP)
    return await client.post(HOSTED_TAB_RELAUNCH_PATH.format(session_id=session_id), headers=sent, json={
        "intent": intent, "harness_version": HARNESS_VERSION, "telemetry": "cowork", **body,
    })


async def restorable(*, client: httpx.AsyncClient) -> list[dict]:
    listed = await client.get(HOSTED_TABS_RESTORABLE_PATH, headers=DESKTOP)
    assert listed.status_code == 200, listed.text
    return listed.json()["tabs"]


def hosted_tab(*, store: Store, session_id: str) -> FactoryHostedTab:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(FactoryHostedTab, session_id)


def state_of(*, store: Store, session_id: str) -> str:
    (agent,) = [row for row in read_factory_state(db_uri=store.db_uri).sessions if row.session_id == session_id]
    return agent.state


def asks_of(*, store: Store, session_id: str) -> list[AskRow]:
    with read_transaction(db_uri=store.db_uri) as db:
        return list(db.exec(select(AskRow).where(AskRow.session_id == session_id)).all())


def open_permission(*, store: Store, agent: Agent) -> str:
    ask_id = f"permission-{uuid4().hex[:8]}"
    opened = get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id=ask_id, kind="permission", session_id=agent.session_id, work_item_id=store.work_item_id,
                harness="claude_code", summary="Run the tests", answerable_in=["inbox"],
                grant=Grant(type="command", command="pnpm test")),
        user_id=OWNER, project_id=store.project_id, source="hook", tool_name="Bash",
    )
    assert opened is not None
    return ask_id


@pytest.mark.parametrize("clean_quit", [True, False])
async def test_suspended_limit_is_not_an_interrupted_step(store, clean_quit):
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=0)
        turn_on(store=store, agent=agent, turn_index=1)
        append_event(db_uri=store.db_uri, event=ev.LimitReached(
            **hook_scope(store=store, agent=agent, work_item_id=store.work_item_id), data=ev.LimitReachedData(),
        ))
        assert state_of(store=store, session_id=agent.session_id) == "limit_reached"
        if clean_quit:
            await exited(client=client, agent=agent, quitting=True)
        listed, = await restorable(client=client)
        assert (listed["state"], listed["interrupted_step"]) == ("limit_reached", False)


async def test_a_restore_after_a_quit_starts_the_agent_again_on_its_conversation(store):
    plant_memory(store)
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=2)
        await exited(client=client, agent=agent, quitting=True)
        (listed,) = await restorable(client=client)
        assert listed["launch_seq"] == agent.launch_seq
        assert not listed["interrupted_step"] and not listed["conversation_empty"]
        assert (listed["launch_mode"], listed["project_id"]) == ("own_login", store.project_id)

        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert response.status_code == 200, response.text
        answer = response.json()
        first, second = launches_of(store)
        name = f"start-work-{short_work_item_id(store.work_item_id)}"
        assert answer == {
            "session_id": agent.session_id, "launch_seq": second.seq, "name": name,
            "flow_agent": "start_work", "work_item_id": store.work_item_id, "harness": "claude_code",
            "harness_session_id": agent.conversation, "launch_mode": "own_login",
            "cwd": "/work/wt", "worktree": "wt-1", "extra_dirs": ["/work/other"], "model": "claude-opus-5-5",
            "effort": "xhigh", "ultracode": True, "resume_effort": "xhigh", "resume_model": None,
            "permission_pick": "default", "permission_mode": None, "conversation_empty": False, "memory_md": answer["memory_md"],
            "memory_without_plugin": start_work_frame(store, skill_available=False) + answer["memory_md"].removeprefix(start_work_frame(store)),
            "auto_memory_directory": None,
            "extra_folders": [],
            "claude_trust": {"trusted_resources": [], "declined_resources": [], "trusted_folders": [], "declined_folders": []},
            "library_folders": [],
            # The project's Library images/, which every launch reads.
            "read_folders": [os.path.realpath(store_library_folder(db_uri=store.db_uri) / store.project_id / "images")],
            "plugin_skills": answer["plugin_skills"],
            "tab_open": True, "ports": {}, "sideload_locked": False, "hooks_locked": False, "start_line": None, "trust_step": False, "ask_first": False,
            "plan_approved": False, "pick_hint": None,
        }
        assert [skill["name"] for skill in answer["plugin_skills"]] == [
            "start-work", "findings-format", "work-item-format",
        ]
        for skill in answer["plugin_skills"]:
            assert_inline_builtin(skill)
        assert "Never touch the vendored folder." in answer["memory_md"]
        # The relaunch opens memory.md with the same frame as the go.
        assert answer["memory_md"].startswith(start_work_frame(store) + "\n\n")
        # The new launch keeps the agent's name, role, start and attempt, and names its intent.
        assert (second.source, second.harness, second.work_item_id, second.project_id) == (
            "launcher", "claude_code", store.work_item_id, store.project_id,
        )
        assert second.data == {
            **{key: first.data[key] for key in ("launch", "started_by", "attempt", "redo_of", "continues")},
            "name": name, "flow_agent": "start_work", "launch_mode": "own_login",
            "model": "claude-opus-5-5", "effort": "xhigh", "ultracode": True, "mode": "manual",
            "telemetry": "cowork", "harness_version": HARNESS_VERSION, "relaunch": "restore",
        }
        # The relaunch joins no work item and claims no go.
        item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
        assert item.session_ids == [agent.session_id]
        assert len(item.prompts) == 1

        # The new process registers on the new launch, and its start leaves the agent at its prompt.
        await spawned(client=client, agent=agent, seq=second.seq, pid=PID + 1)
        tab = hosted_tab(store=store, session_id=agent.session_id)
        assert (tab.launch_seq, tab.pid, tab.closed_at, tab.harness_session_id) == (
            second.seq, PID + 1, None, agent.conversation,
        )
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        assert state_of(store=store, session_id=agent.session_id) == "idle"
        (listed,) = await restorable(client=client)
        assert listed["launch_seq"] == second.seq


async def test_a_relaunch_names_the_work_items_repositories_and_their_fact_counts(store,
                                                                                add_work_item_project_resources,
                                                                                shared_context_off):
    plant_repository_facts(store, add_resources=add_work_item_project_resources)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    assert response.json()["memory_md"] == f"{start_work_frame(store)}\n\n{REPOSITORY_FACTS_LINE}"


@pytest.mark.parametrize(("quitting", "recovery_intent"), [(False, "restore"), (True, "restore"), (True, "resume")],
                         ids=["crash", "graceful-restore", "graceful-resume"])
async def test_hosted_restore_keeps_the_recorded_payer_until_a_personal_process_registers(store, quitting, recovery_intent):
    """A recorded hosted conversation keeps its payer on restore until the user explicitly changes it."""
    async with _client() as client:
        recorded_go(store, pick=PICK.model_copy(update={"launch_mode": "mindshub"}))
        session_id = str(uuid4())
        launch = await check(client, session_id=session_id)
        assert launch.status_code == 200, launch.text
        assert (launch.json()["launch_mode"], launch.json()["project_id"]) == ("mindshub", store.project_id)
        agent = Agent(session_id, launch.json()["launch_seq"], str(uuid4()))
        await spawned(client=client, agent=agent)
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        if quitting:
            await exited(client=client, agent=agent, quitting=True)
        assert hosted_tab(store=store, session_id=session_id).launch_mode == "mindshub"
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
        data = restored.json()
        assert (data["launch_mode"], data["project_id"], data["harness_session_id"]) == ("mindshub", store.project_id, agent.conversation)
        seq = data["launch_seq"]
        await spawned(client=client, agent=agent, seq=seq)
        if quitting:
            await exited(client=client, agent=agent, seq=seq, quitting=True)

        async def choose(payer, sequence, *, with_proof=True):
            headers = seq_headers(seq=sequence)
            if with_proof:
                headers = {**headers, **WINDOW}
            return await relaunch(client=client, session_id=session_id, seq=sequence, headers=headers,
                                  intent=recovery_intent, launch_mode=payer)

        for payer in ("own_login", "mindshub"):
            assert (await choose(payer, seq, with_proof=False)).status_code == 403
        selected = await choose("own_login", seq)
        assert (selected.status_code, selected.json()["launch_mode"]) == (200, "own_login")
        seq = selected.json()["launch_seq"]
        # Import fails before the personal process registers. Desktop closes this attempt as kept.
        await exited(client=client, agent=agent, seq=seq, quitting=True, exit_code=None, pid=None)
        assert hosted_tab(store=store, session_id=session_id).launch_mode == "mindshub"
        automatic = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
        assert automatic.status_code == 200, automatic.text
        assert (automatic.json()["launch_mode"], automatic.json()["harness_session_id"]) == ("mindshub", agent.conversation)
        seq = automatic.json()["launch_seq"]
        await spawned(client=client, agent=agent, seq=seq)
        if quitting:
            await exited(client=client, agent=agent, seq=seq, quitting=True)
        personal = await choose("own_login", seq)
        assert personal.status_code == 200, personal.text
        assert (personal.json()["launch_mode"], personal.json()["project_id"]) == ("own_login", store.project_id)
        assert personal.json()["harness_session_id"] == agent.conversation
        record = launches_of(store)[-1].data
        assert (record["launch_mode"], record["mode"], record["launch"]["launched"]["launch_mode"]) == ("own_login", "manual", "own_login")
        await spawned(client=client, agent=agent, seq=personal.json()["launch_seq"])
        assert hosted_tab(store=store, session_id=session_id).launch_mode == "own_login"


def conversation_opened(*, store: Store, agent: Agent, opened_by: str, harness_session_id: str) -> None:
    """A ``/clear``, ``/resume`` or ``/branch`` in the tab, as the hook adapter records it."""
    scope = hook_scope(store=store, agent=agent, work_item_id=store.work_item_id)
    append_event(db_uri=store.db_uri, event=ev.ConversationStarted(
        **{**scope, "harness_session_id": harness_session_id},
        data=ev.ConversationStartedData(opened_by=opened_by, previous_harness_session_id=agent.conversation),
    ))


@pytest.mark.parametrize(("opened_by", "empty"), [("clear", True), ("resume", False), ("fork", False)])
async def test_the_relaunch_answers_whether_the_newest_conversation_is_empty(store, opened_by, empty):
    """A ``/clear`` with no turn since leaves nothing to resume, so desktop main
    starts a fresh session. A ``/resume`` or ``/branch`` with no turn since
    opens on a conversation that already holds history, so it is resumed."""
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=3)
        conversation_opened(store=store, agent=agent, opened_by=opened_by, harness_session_id=str(uuid4()))
        await exited(client=client, agent=agent, quitting=True)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    assert response.json()["conversation_empty"] is empty


async def test_a_first_start_with_no_turn_is_empty_until_a_branch_takes_a_turn(store):
    """An agent that never took a turn has nothing to resume. After the fresh
    session the user branches and works a turn, so the next relaunch resumes."""
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=0)
        await exited(client=client, agent=agent, quitting=True)
        first = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert first.status_code == 200, first.text
        assert first.json()["conversation_empty"] is True

        # Desktop main started a fresh session; the user then branches and works a turn.
        fresh = Agent(session_id=agent.session_id, launch_seq=first.json()["launch_seq"], conversation=str(uuid4()))
        await spawned(client=client, agent=fresh)
        branched = Agent(session_id=agent.session_id, launch_seq=fresh.launch_seq, conversation=str(uuid4()))
        conversation_opened(store=store, agent=fresh, opened_by="fork", harness_session_id=branched.conversation)
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **hook_scope(store=store, agent=branched, work_item_id=store.work_item_id),
            data=ev.TurnStartedData(turn_index=1, opened_by="user"),
        ))
        await exited(client=client, agent=fresh, quitting=True)
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=fresh.launch_seq)
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["conversation_empty"] is False


async def test_a_restore_after_a_crash_relaunches_the_agent_whose_process_left_no_exit(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        # A crash leaves no exit receipt, so an agent that was not Stopped is not resumable.
        refused = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert (refused.status_code, refused.json()) == (409, {"detail": "not_resumable"})
        (listed,) = await restorable(client=client)
        # Desktop main's endStaleProcess (cowork's src/main/factory/restore.ts) ends a process still
        # running at this pid before the relaunch, so two processes never share one conversation.
        assert listed["pid"] == PID
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert response.status_code == 200, response.text
        seq = response.json()["launch_seq"]
        # The restored process registers, so its launch is a running agent's, which a Resume leaves alone.
        await spawned(client=client, agent=agent, seq=seq, pid=PID + 1)
        refused = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=seq)
        assert (refused.status_code, refused.json()) == (409, {"detail": "not_resumable"})
    assert len(launches_of(store)) == 2


async def test_a_crash_mid_turn_offers_resume_until_the_user_starts_a_turn(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            **hook_scope(store=store, agent=agent, work_item_id=store.work_item_id),
            data=ev.TurnStartedData(turn_index=2, opened_by="user"),
        ))
        assert state_of(store=store, session_id=agent.session_id) == "working"
        (listed,) = await restorable(client=client)
        assert listed["interrupted_step"]
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        await spawned(client=client, agent=agent, seq=response.json()["launch_seq"])
        started(store=store, agent=agent, work_item_id=store.work_item_id)
    assert state_of(store=store, session_id=agent.session_id) == "idle"
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **hook_scope(store=store, agent=agent, work_item_id=store.work_item_id),
        data=ev.TurnStartedData(turn_index=3, opened_by="user"),
    ))
    assert state_of(store=store, session_id=agent.session_id) == "working"


async def test_after_end_agent_only_a_reopen_relaunches_the_agent(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
        assert ended.status_code == 204
        await exited(client=client, agent=agent, quitting=False, exit_code=None)
        assert await restorable(client=client) == []
        for intent, detail in (("restore", "not_restorable"), ("resume", "not_resumable")):
            refused = await relaunch(client=client, session_id=agent.session_id, intent=intent, seq=agent.launch_seq)
            assert (refused.status_code, refused.json()) == (409, {"detail": detail}), intent
        assert len(launches_of(store)) == 1

        reopened = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
        assert reopened.status_code == 200, reopened.text
        seq = reopened.json()["launch_seq"]
        assert launches_of(store)[-1].data["relaunch"] == "reopen"
        # The reopened launch's spawn opens the row End agent closed.
        assert hosted_tab(store=store, session_id=agent.session_id).closed_at is not None
        await spawned(client=client, agent=agent, seq=seq)
        assert hosted_tab(store=store, session_id=agent.session_id).closed_at is None
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        assert state_of(store=store, session_id=agent.session_id) == "idle"
        assert [tab["launch_seq"] for tab in await restorable(client=client)] == [seq]


async def test_reopen_keeps_its_new_pin_while_end_is_publishing(store, monkeypatch):
    import asyncio
    import threading

    from cowork.coding.skill_layers import pinned_manifest
    from cowork.factory import session_end

    publishing, release = threading.Event(), threading.Event()
    original = session_end.notifier_for(db_uri=store.db_uri)

    def pause_after_commit():
        original.publish()
        publishing.set()
        assert release.wait(10)

    async with _client() as client:
        agent = await launched(client=client, store=store)
        monkeypatch.setattr(session_end, "notifier_for", lambda **_: SimpleNamespace(publish=pause_after_commit))
        end = asyncio.create_task(client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP))
        try:
            assert await asyncio.to_thread(publishing.wait, 10)
            await exited(client=client, agent=agent, quitting=False, exit_code=None)
            reopened = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
            assert reopened.status_code == 200, reopened.text
        finally:
            release.set()
            assert (await end).status_code == 204
    with read_transaction(db_uri=store.db_uri) as db:
        digest = db.get(FactoryEventRow, reopened.json()["launch_seq"]).skill_bundle_digest
    assert digest
    bundle, _ = pinned_manifest(hosted_skill_runtime().snapshots / agent.session_id, digest)
    assert bundle.skills


async def test_an_exit_alone_is_resumed_and_its_recovery_ask_withdrawn(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=False, exit_code=0)
        (recovery,) = [ask for ask in asks_of(store=store, session_id=agent.session_id) if ask.state == "open"]
        assert (recovery.kind, recovery.handoff["kind"]) == ("next_agent", "ended")
        assert await restorable(client=client) == []
        refused = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert (refused.status_code, refused.json()) == (409, {"detail": "not_restorable"})

        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert resumed.status_code == 200, resumed.text
    with read_transaction(db_uri=store.db_uri) as db:
        withdrawn = db.get(AskRow, recovery.ask_id)
    assert withdrawn.state == "withdrawn"
    closed = [event for event in events_after(db_uri=store.db_uri, after=0)
              if event.kind == "ask.withdrawn" and event.data.get("ask_id") == recovery.ask_id]
    # The relaunch words its own withdrawal as the ask broker words a relaunch's.
    assert [event.data["reason"] for event in closed] == [RELAUNCH_WITHDRAW_REASON]


async def test_spawn_records_each_new_process_bypass_availability_and_preserves_unknown_legacy_rows(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        assert hosted_tab(store=store, session_id=agent.session_id).bypass_available is None
        assert hosted_tab(store=store, session_id=agent.session_id).claude_config_dir is None
        previous_profile = None
        for available in (True, False):
            reopened = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
            assert reopened.status_code == 200, reopened.text
            assert (reopened.json()["launch_mode"], reopened.json().get("claude_config_dir")) == ("own_login", previous_profile)
            agent = Agent(agent.session_id, reopened.json()["launch_seq"], agent.conversation)
            previous_profile = str(store.home / f"profile-{agent.launch_seq}")
            response = await client.put(HOSTED_TAB_PATH.format(session_id=agent.session_id),
                                        headers=seq_headers(seq=agent.launch_seq),
                                        json={**spawn_body(agent=agent), "bypass_available": available,
                                              "claude_config_dir": previous_profile})
            assert response.status_code == 204, response.text
            tab = hosted_tab(store=store, session_id=agent.session_id)
            assert tab.bypass_available is available
            assert tab.claude_config_dir == previous_profile
            started(store=store, agent=agent, work_item_id=store.work_item_id)


async def test_a_restore_withdraws_the_asks_the_crashed_process_left_open(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        permission = open_permission(store=store, agent=agent)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(AskRow, permission).state == "withdrawn"
    closed = [event for event in events_after(db_uri=store.db_uri, after=0)
              if event.kind == "ask.withdrawn" and event.data.get("ask_id") == permission]
    # The relaunch words its own withdrawal as the ask broker words a relaunch's.
    assert [event.data["reason"] for event in closed] == [RELAUNCH_WITHDRAW_REASON]


async def stop_now(*, client: httpx.AsyncClient, agent: Agent) -> None:
    stopped = await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": agent.session_id})
    assert stopped.status_code == 200, stopped.text
    await settle_processes(client=client, batch=stopped.json())


async def test_a_stopped_agent_is_not_restored_and_its_resume_takes_it_out_of_stopped(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await stop_now(client=client, agent=agent)
        assert hosted_tab(store=store, session_id=agent.session_id).state == "stopped"
        await exited(client=client, agent=agent, quitting=True)
        assert await restorable(client=client) == []
        refused = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert (refused.status_code, refused.json()) == (409, {"detail": "not_restorable"})
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert resumed.status_code == 200, resumed.text
    assert state_of(store=store, session_id=agent.session_id) == "starting"


async def test_a_stopped_agent_left_by_a_crash_is_resumed_out_of_stopped(store):
    """Stop keeps the process, so a crash or a power loss leaves a Stopped
    agent's launch open with no exit receipt. A restore leaves it Stopped,
    and the user's Resume brings it back out of Stopped."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await stop_now(client=client, agent=agent)
        assert await restorable(client=client) == []
        refused = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert (refused.status_code, refused.json()) == (409, {"detail": "not_restorable"})
        assert len(launches_of(store)) == 1

        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert resumed.status_code == 200, resumed.text
    assert launches_of(store)[-1].data["relaunch"] == "resume"
    assert state_of(store=store, session_id=agent.session_id) == "starting"


async def test_a_codex_engine_session_is_never_relaunched(store):
    """Only a hosted tab's process starts again here; a Codex engine session runs in Cowork's own engine."""
    agent = Agent(session_id=str(uuid4()), launch_seq=0, conversation=str(uuid4()))
    seq = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=agent.session_id, harness="codex_engine",
        source="launcher", data=ev.SessionLaunchingData(name="build-1", flow_agent="build", mode="manual"),
    )).row.seq
    async with _client() as client:
        assert await restorable(client=client) == []
        refused = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=seq)
    assert (refused.status_code, refused.json()) == (409, {"detail": "relaunch_unsupported"})
    assert len(launches_of(store)) == 1


async def test_a_session_of_no_launch_or_of_another_account_is_not_found(store):
    others = str(uuid4())
    seq = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id="someone-else", project_id=store.project_id, session_id=others, harness="claude_code",
        source="launcher", data=ev.SessionLaunchingData(name="build-1", flow_agent="build", mode="manual"),
    )).row.seq
    async with _client() as client:
        sent = ((str(uuid4()), seq_headers(seq=1)), (others, seq_headers(seq=seq)), (others, DESKTOP))
        for session_id, headers in sent:
            refused = await relaunch(client=client, session_id=session_id, intent="reopen", seq=None, headers=headers)
            assert (refused.status_code, refused.json()) == (404, {"detail": "session_not_found"})
    assert len(launches_of(store)) == 1


async def test_the_relaunch_names_the_newest_launch(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        missing = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=None)
        assert (missing.status_code, missing.json()) == (
            428, {"detail": "X-Cowork-Launch-Seq is required for a relaunch"},
        )
        assert NEWEST_LAUNCH_SEQ_HEADER not in missing.headers
        stale = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq + 100)
        assert (stale.status_code, stale.json()) == (412, {"detail": "launch sequence does not match"})
        # The 412 names the newest launch, so desktop main can retry on it.
        assert stale.headers[NEWEST_LAUNCH_SEQ_HEADER] == str(agent.launch_seq)
        assert len(launches_of(store)) == 1
        # Two relaunches of one launch: the first wins and the second names a launch that is no longer newest.
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
        again = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert again.status_code == 412
        assert again.headers[NEWEST_LAUNCH_SEQ_HEADER] == str(restored.json()["launch_seq"])
    assert len(launches_of(store)) == 2


@pytest.mark.parametrize("stopped", [False, True], ids=["exit-alone", "stopped-then-crash"])
async def test_a_resume_whose_answer_was_lost_is_resumed_on_the_launch_it_wrote(store, stopped):
    """The sidecar writes a Resume's launch, but desktop main loses the answer
    and starts nothing, so no process registers on that launch. Its next
    Resume names the older launch, the 412 names the newest, and a Resume on
    it brings the agent back, as after a crash."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        if stopped:
            await stop_now(client=client, agent=agent)
        else:
            await exited(client=client, agent=agent, quitting=False, exit_code=137)
        lost = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert lost.status_code == 200, lost.text

        stale = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert stale.status_code == 412
        assert stale.headers[NEWEST_LAUNCH_SEQ_HEADER] == str(lost.json()["launch_seq"])
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume",
                                 seq=int(stale.headers[NEWEST_LAUNCH_SEQ_HEADER]))
        assert resumed.status_code == 200, resumed.text
        await spawned(client=client, agent=agent, seq=resumed.json()["launch_seq"], pid=PID + 1)
    assert [launch.data.get("relaunch") for launch in launches_of(store)] == [None, "resume", "resume"]
    assert hosted_tab(store=store, session_id=agent.session_id).launch_seq == resumed.json()["launch_seq"]


async def test_a_reopen_whose_answer_was_lost_is_reopened_on_the_launch_it_wrote(store):
    """After End agent, the sidecar writes a reopen's launch, but desktop main
    loses the answer and starts nothing. Its retry names the newest launch from
    the 412 and reopens the agent on it."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
        assert ended.status_code == 204
        await exited(client=client, agent=agent, quitting=False, exit_code=None)
        lost = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
        assert lost.status_code == 200, lost.text

        stale = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
        assert stale.status_code == 412
        assert stale.headers[NEWEST_LAUNCH_SEQ_HEADER] == str(lost.json()["launch_seq"])
        reopened = await relaunch(client=client, session_id=agent.session_id, intent="reopen",
                                  seq=int(stale.headers[NEWEST_LAUNCH_SEQ_HEADER]))
        assert reopened.status_code == 200, reopened.text
        await spawned(client=client, agent=agent, seq=reopened.json()["launch_seq"])
        again = await relaunch(client=client, session_id=agent.session_id, intent="reopen",
                               seq=reopened.json()["launch_seq"])
        assert (again.status_code, again.json()) == (409, {"detail": "not_reopenable"})
    assert [launch.data.get("relaunch") for launch in launches_of(store)] == [None, "reopen", "reopen"]
    assert hosted_tab(store=store, session_id=agent.session_id).closed_at is None


async def test_a_relaunch_past_its_budget_answers_503_and_writes_nothing(store, monkeypatch):
    """A relaunch whose write ends past the go check's budget rolls back, so
    desktop main's timeout never follows a committed launch, and its next
    relaunch names the same launch."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=False, exit_code=137)
        (recovery,) = [ask for ask in asks_of(store=store, session_id=agent.session_id) if ask.state == "open"]
        before = [event.seq for event in events_after(db_uri=store.db_uri, after=0)]

        with monkeypatch.context() as patch:
            patch.setattr(relaunch_module, "GO_CHECK_BUDGET_SECONDS", -1.0)
            late = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert (late.status_code, late.json()) == (503, {"detail": "relaunch_late"})
        assert [event.seq for event in events_after(db_uri=store.db_uri, after=0)] == before
        assert [ask.state for ask in asks_of(store=store, session_id=agent.session_id)
                if ask.ask_id == recovery.ask_id] == ["open"]

        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert resumed.status_code == 200, resumed.text
    assert len(launches_of(store)) == 2


async def test_a_cancelled_launch_is_never_relaunched(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        with write_transaction(db_uri=store.db_uri) as db:
            db.add(FactoryLaunchCancellation(session_id=agent.session_id, ask_id="cancelled-go"))
        assert await restorable(client=client) == []
        refused = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert (refused.status_code, refused.json()) == (409, {"detail": "launch_cancelled"})
    assert len(launches_of(store)) == 1


async def test_an_ended_agent_a_later_one_continues_is_not_reopened(store):
    """The resume preview refuses such an agent too (``session_resume._target``), so the reopen agrees with it."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
        assert ended.status_code == 204
        await exited(client=client, agent=agent, quitting=False, exit_code=None)
        append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
            user_id=OWNER, project_id=store.project_id, session_id=str(uuid4()), work_item_id=store.work_item_id,
            harness="claude_code", source="launcher", data=ev.SessionLaunchingData(
                name="start-continued", flow_agent="start_work", mode="manual", launch_mode="own_login",
                continues=agent.session_id,
            ),
        ))
        before = len(launches_of(store))
        refused = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
    assert (refused.status_code, refused.json()) == (409, {"detail": "not_reopenable"})
    assert len(launches_of(store)) == before


async def test_a_launch_still_open_is_not_reopened(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        refused = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
    assert (refused.status_code, refused.json()) == (409, {"detail": "not_reopenable"})
    assert len(launches_of(store)) == 1


async def test_a_shim_that_cannot_be_repaired_refuses_the_relaunch_as_the_sidecars_own_failure(store, monkeypatch):
    """A failed repair, as on a full disk, answers 503 as the repair route does, not a client's 409."""
    def broken(*, helper) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(relaunch_module, "reinstall_mcp_shim_if_missing", broken)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        refused = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert (refused.status_code, refused.json()) == (503, {"detail": "mcp_shim_unavailable"})
    assert len(launches_of(store)) == 1


async def test_only_desktop_main_relaunches_for_the_signed_in_account(store, monkeypatch):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        path = HOSTED_TAB_RELAUNCH_PATH.format(session_id=agent.session_id)
        for headers in ({**WINDOW, LAUNCH_SEQ_HEADER: str(agent.launch_seq)}, WINDOW):
            refused = await relaunch(
                client=client, session_id=agent.session_id, intent="restore", seq=None, headers=headers,
            )
            assert (refused.status_code, refused.json()) == (403, {"detail": "app_secret_required"})
        assert (await client.get(HOSTED_TABS_RESTORABLE_PATH, headers=WINDOW)).status_code == 403
        bad = await client.post(path, headers=seq_headers(seq=agent.launch_seq), json={"intent": "revive"})
        assert (bad.status_code, bad.json()) == (422, {"detail": "invalid launch request"})
        not_an_id = await relaunch(client=client, session_id="tab", intent="restore", seq=agent.launch_seq)
        assert not_an_id.status_code == 422
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
        signed_out = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert (signed_out.status_code, signed_out.json()) == (401, {"detail": "signed_in_account_required"})
        listed = await client.get(HOSTED_TABS_RESTORABLE_PATH, headers=DESKTOP)
        assert (listed.status_code, listed.json()) == (401, {"detail": "signed_in_account_required"})
    assert len(launches_of(store)) == 1


async def test_a_relaunch_copies_the_attempt_so_a_later_redo_counts_on(store):
    # A work item with no kind runs Start work alone, so Build's relaunch needs a kind whose flow holds Build.
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).work_kind = "feature"
    agent = Agent(session_id=str(uuid4()), launch_seq=0, conversation=str(uuid4()))
    pick = ev.HarnessPick(harness="claude_code", model="claude-opus-5-5", mode="auto", launch_mode="own_login", effort="high")
    first = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=agent.session_id, work_item_id=store.work_item_id,
        harness="claude_code", source="launcher", data=ev.SessionLaunchingData(
            name="build-3f9a1c2e-b", flow_agent="build", mode="auto", model="claude-opus-5-5", effort="high",
            launch_mode="own_login", launch=launch_pick(launched=pick), started_by="flow_step", attempt=2,
            redo_of="earlier-build", continues="earlier-start",
        ),
    )).row
    async with _client() as client:
        await spawned(client=client, agent=agent, seq=first.seq)
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True, seq=first.seq)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=first.seq,
                                  shell_effort_override="max")
        assert response.status_code == 200, response.text
    # A redo of this agent reads its newest launch's attempt, as the go check does.
    second = launches_of(store)[-1]
    assert {key: second.data[key] for key in ("attempt", "redo_of", "continues", "started_by", "launch", "mode")} == {
        key: first.data[key] for key in ("attempt", "redo_of", "continues", "started_by", "launch", "mode")
    }
    # The effort the user's shell exports overrides the pick on the launch, as at the go.
    assert (second.data["effort"], response.json()["effort"]) == ("max", "high")
    # The skills follow the work item's kind and the agent's role, as at the go.
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    skills = response.json()["plugin_skills"]
    assert [skill["name"] for skill in skills] == list(starter_skill_names(item.work_kind, "build"))
    for skill in skills:
        assert_inline_builtin(skill)


@pytest.mark.parametrize("first_run_setup", [False, True])
async def test_a_relaunch_records_claude_codes_unfinished_first_run_setup_as_desktop_main_found_it(store, first_run_setup):
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).work_kind = "feature"
    agent = Agent(session_id=str(uuid4()), launch_seq=0, conversation=str(uuid4()))
    pick = ev.HarnessPick(harness="claude_code", model="claude-opus-5-5", mode="auto", launch_mode="mindshub", effort="high")
    first = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=agent.session_id, work_item_id=store.work_item_id,
        harness="claude_code", source="launcher", data=ev.SessionLaunchingData(
            name="build-3f9a1c2e-b", flow_agent="build", mode="auto", model="claude-opus-5-5", effort="high",
            launch_mode="mindshub", launch=launch_pick(launched=pick), started_by="flow_step",
        ),
    )).row
    async with _client() as client:
        await spawned(client=client, agent=agent, seq=first.seq)
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True, seq=first.seq)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=first.seq,
                                  first_run_setup=first_run_setup)
        assert response.status_code == 200, response.text
    second = launches_of(store)[-1]
    assert second.seq != first.seq
    assert second.data.get("first_run_setup") is (True if first_run_setup else None)


def _legacy_launch_without_receipt(store, agent):
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(FactoryEventRow, agent.launch_seq)
        assert row.skill_bundle_digest
        row.skill_bundle_digest = None


@pytest.mark.parametrize("snapshot_kept", [True, False])
async def test_a_relaunch_brings_back_the_skills_the_agent_launched_with(store, snapshot_kept):
    """The agent's skills stay as they were at its go, though the user edits theirs, while the next new agent's go
    takes the edit. A session that launched before bundles has no snapshot, so its relaunch resolves the layers
    then."""
    folder = _your_start_work()
    async with _client() as client:
        agent = await launched(client=client, store=store)
        document = folder / "SKILL.md"
        document.write_text(document.read_text(encoding="utf-8").replace("My way", "My newer way"), encoding="utf-8")
        snapshot = hosted_skill_runtime().snapshots / agent.session_id
        if not snapshot_kept:
            _legacy_launch_without_receipt(store, agent)
            shutil.rmtree(snapshot)
        await exited(client=client, agent=agent, quitting=True)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        recorded_go(store, ask_id="next-start-work")
        newer = await check(client, session_id=str(uuid4()), ask_id="next-start-work")
    assert newer.status_code == 200, newer.text
    assert "My newer way to start." in newer.json()["plugin_skills"][0]["markdown"]
    assert response.status_code == 200, response.text
    start_work = response.json()["plugin_skills"][0]
    assert ("My way to start." if snapshot_kept else "My newer way to start.") in start_work["markdown"]
    # The bundle's own replaced copy comes first, so the plugin file cap never drops it.
    assert [file["path"] for file in start_work["files"]] == ["replaced/built-in.md", "references/checklist.md"]
    assert read_bundle(snapshot=snapshot).skills[0].layer == "yours"


async def test_a_relaunch_that_resolves_afresh_refuses_a_skill_that_cant_go_in_and_records_nothing(store):
    folder = _your_start_work()
    async with _client() as client:
        agent = await launched(client=client, store=store)
        snapshot = hosted_skill_runtime().snapshots / agent.session_id
        _legacy_launch_without_receipt(store, agent)
        shutil.rmtree(snapshot)
        with (folder / "data.bin").open("wb") as stream:
            stream.truncate(8 * 1024 * 1024 + 1)
        await exited(client=client, agent=agent, quitting=True)
        before = launches_of(store)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert (response.status_code, response.json()) == (409, {"detail": "skill_unavailable"})
    assert refused_skill(response=response) == {ERROR_SKILL_HEADER: "start-work", ERROR_SKILL_LAYER_HEADER: "yours"}
    assert launches_of(store) == before
    assert not snapshot.exists()


def _empty_bundle_list(*, snapshot: Path) -> None:
    (snapshot / "bundle.json").write_bytes(b"")


def _lost_bundled_skill_md(*, snapshot: Path) -> None:
    (snapshot / "start-work" / "SKILL.md").unlink()


@pytest.mark.parametrize("breaks", [_empty_bundle_list, _lost_bundled_skill_md, lambda *, snapshot: shutil.rmtree(snapshot)])
async def test_a_confirmed_pin_that_cannot_be_read_refuses_the_relaunch(store, caplog, breaks):
    folder = _your_start_work()
    async with _client() as client:
        agent = await launched(client=client, store=store)
        document = folder / "SKILL.md"
        document.write_text(document.read_text(encoding="utf-8").replace("My way", "My newer way"), encoding="utf-8")
        snapshot = hosted_skill_runtime().snapshots / agent.session_id
        breaks(snapshot=snapshot)
        await exited(client=client, agent=agent, quitting=True)
        before = launches_of(store)
        with caplog.at_level(logging.WARNING):
            response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert (response.status_code, response.json()) == (409, {"detail": "skill_unavailable"})
    assert launches_of(store) == before
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_skill_bundle_unreadable"]
    assert logged.session_id == agent.session_id


async def test_a_missing_reference_on_the_last_page_refuses_restore_and_page_read(store, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    names = [f"helper-{i:02d}" for i in range(32)]
    folder = _your_start_work(metadata=f'  cowork.requires: "{", ".join(names)}"\n')
    for name in names:
        helper = folder.parent / name
        helper.mkdir()
        (helper / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Helper\n---\nOriginal\n")
    (helper / "reference.md").write_text("Pinned reference")
    async with _client() as client:
        agent = await launched(client=client, store=store, headers={**DESKTOP, "X-Cowork-Skill-Paging": "1"})
        await exited(client=client, agent=agent, quitting=True)
        snapshot = hosted_skill_runtime().snapshots / agent.session_id
        (snapshot / names[-1] / "reference.md").unlink()
        before = launches_of(store)
        url = FACTORY_SESSION_SKILL_FILES_PATH.format(session_id=agent.session_id)
        page = await client.get(url, headers=DESKTOP, params={"offset": 32})
        restore = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        for response in (page, restore):
            assert (response.status_code, response.json()) == (409, {"detail": "skill_unavailable"})
        assert launches_of(store) == before


@pytest.mark.parametrize("snapshot_kept", [True, False])
async def test_a_relaunch_that_rolls_back_removes_only_a_snapshot_it_resolved(store, monkeypatch, snapshot_kept):
    """A late relaunch writes nothing. A snapshot it resolved afresh goes with it, so the next relaunch resolves the
    layers again rather than read back files no launch ran with, while the snapshot the agent launched with stays."""
    folder = _your_start_work()
    async with _client() as client:
        agent = await launched(client=client, store=store)
        snapshot = hosted_skill_runtime().snapshots / agent.session_id
        if not snapshot_kept:
            _legacy_launch_without_receipt(store, agent)
            shutil.rmtree(snapshot)
        await exited(client=client, agent=agent, quitting=True)
        with monkeypatch.context() as patch:
            patch.setattr(relaunch_module, "GO_CHECK_BUDGET_SECONDS", -1.0)
            late = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert (late.status_code, late.json()) == (503, {"detail": "relaunch_late"})
        assert snapshot.exists() is snapshot_kept
        document = folder / "SKILL.md"
        document.write_text(document.read_text(encoding="utf-8").replace("My way", "My newer way"), encoding="utf-8")
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    markdown = response.json()["plugin_skills"][0]["markdown"]
    assert ("My way to start." if snapshot_kept else "My newer way to start.") in markdown


@pytest.mark.parametrize(("intent", "quitting"), [("restore", True), ("resume", False)])
async def test_an_agent_started_to_update_a_page_comes_back_with_its_page_grant(store, factory_home, intent, quitting):
    """A relaunch keeps the Library page an update agent may save, as a run
    again of that agent does, so the new process saves the page as its
    writer would."""
    page_id = write_page(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id="writer",
        flow_agent="start_work", harness="claude_code", work_item_id=None, kind="findings", title="Sync job retries",
        markdown="The sync job retries three times.\n",
    ).page_id
    request = _start_request(store, text=f"Update library:{page_id} with the new retry count", update_page_id=page_id)
    async with _client() as client:
        receipt = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START_HEADERS, json=request)).json()
        session_id = str(uuid4())
        go = await check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])
        assert go.status_code == 200, go.text
        agent = Agent(session_id=session_id, launch_seq=go.json()["launch_seq"], conversation=str(uuid4()))
        await spawned(client=client, agent=agent)
        started(store=store, agent=agent, work_item_id=receipt["id"])
        await exited(client=client, agent=agent, quitting=quitting)

        response = await relaunch(client=client, session_id=session_id, intent=intent, seq=agent.launch_seq)
        assert response.status_code == 200, response.text
        await spawned(client=client, agent=agent, seq=response.json()["launch_seq"], pid=PID + 1)
        started(store=store, agent=agent, work_item_id=receipt["id"])
    first, second = launches_of(store)
    assert [(launch.data["started_by"], launch.data["update_page_id"]) for launch in (first, second)] == [
        ("library_update", page_id), ("library_update", page_id),
    ]
    record = read_session_record(db_uri=store.db_uri, session_id=session_id)
    assert isinstance(record, LibraryUpdateSessionRecord) and record.update_page_id == page_id

    # The relaunched process's own credential, on the new launch, saves the page.
    token = caps.mint(purpose="mcp", session_id=session_id, scope=caps.SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=receipt["id"],
        harness="claude_code", flow_agent=second.data["flow_agent"], launch_mode=second.data["launch_mode"],
        launch_seq=second.seq,
    ))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_hook_app(db_uri=store.db_uri)), base_url="http://cowork",
    ) as hooks:
        saved = await library_call(
            hooks, token, "library_write", kind="findings", title="Sync job retries",
            markdown="The sync job retries four times.\n", page_id=page_id, base_version=1,
        )
    assert saved == {"page_id": page_id, "version": 2, "concurrent_with": None}
    assert [(version, factory_home.stored_json(actor)) for version, _, actor in kept_versions(factory_home, page_id)] == [
        (1, {"kind": "session", "id": "writer"}), (2, {"kind": "session", "id": session_id}),
    ]


def recorded_on_the_tab(*, store: Store, agent: Agent, **fields) -> None:
    """Set fields on the agent's row, as a spawn or a hook left them."""
    with write_transaction(db_uri=store.db_uri) as db:
        tab = db.get(FactoryHostedTab, agent.session_id)
        for name, value in fields.items():
            setattr(tab, name, value)
        db.add(tab)


@pytest.mark.parametrize(("reported", "answered"), [("acceptEdits", "acceptEdits"), ("manual", None), (None, None)])
async def test_the_relaunched_tab_keeps_the_last_reported_mode(store, reported, answered):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        recorded_on_the_tab(store=store, agent=agent, permission_mode=reported)
        await exited(client=client, agent=agent, quitting=True)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert response.json()["permission_mode"] == answered
        # The new process's row keeps the last mode until its own hooks report one.
        await spawned(client=client, agent=agent, seq=response.json()["launch_seq"], pid=PID + 1)
    assert hosted_tab(store=store, session_id=agent.session_id).permission_mode == reported


async def prompted(*, store: Store, agent: Agent, launch_seq: int, mode: str, source: str) -> None:
    """A prompt in the process of launch ``launch_seq``, through the hook route, whose hooks report the
    permission mode the agent runs in, as Claude Code's own hooks do."""
    launch = next(row for row in launches_of(store) if row.seq == launch_seq)
    token = caps.mint(purpose="hooks", session_id=agent.session_id, scope=caps.SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=store.work_item_id,
        harness="claude_code", flow_agent=launch.data["flow_agent"], launch_mode=launch.data["launch_mode"],
        launch_seq=launch_seq,
    ))
    turn = {"session_id": agent.conversation, "cwd": "/work/wt", "prompt_id": f"prompt-{launch_seq}"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_hook_app(db_uri=store.db_uri)), base_url="http://cowork",
    ) as hooks:
        for hook in (
            {"hook_event_name": "SessionStart", "source": source},
            {"hook_event_name": "UserPromptSubmit", "prompt": "Plan the retry", "permission_mode": mode},
            {"hook_event_name": "Stop", "permission_mode": mode},
        ):
            posted = await hooks.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: token}, json={**turn, **hook})
            assert posted.status_code == 200, posted.text


@pytest.mark.parametrize("intent", ["restore", "resume", "reopen"])
async def test_a_relaunched_writer_goes_on_in_the_mode_it_started_in(store, intent):
    """A Build whose launch passed no permission flag started in the user's own ``acceptEdits``. Desktop main
    relaunches a writer that waits on its plan with ``--permission-mode plan``, so the new process's first hook
    reports ``plan``. The tab keeps the mode the agent first started in, and Approve plan still sets
    ``acceptEdits``."""
    # A work item with no kind runs Start work alone, so Build's relaunch needs a kind whose flow holds Build.
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).work_kind = "feature"
    agent = Agent(session_id=str(uuid4()), launch_seq=0, conversation=str(uuid4()))
    pick = ev.HarnessPick(harness="claude_code", model="claude-opus-5-5", mode="manual", launch_mode="own_login")
    first = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=agent.session_id, work_item_id=store.work_item_id,
        harness="claude_code", source="launcher", data=ev.SessionLaunchingData(
            name="build-1", flow_agent="build", mode="manual", model="claude-opus-5-5", launch_mode="own_login",
            launch=launch_pick(launched=pick), started_by="user",
        ),
    )).row
    async with _client() as client:
        await spawned(client=client, agent=agent, seq=first.seq, permission_pick=None)
        await prompted(store=store, agent=agent, launch_seq=first.seq, mode="acceptEdits", source="startup")
        if intent == "reopen":
            ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
            assert ended.status_code == 204
        await exited(client=client, agent=agent, quitting=intent == "restore", seq=first.seq,
                     exit_code=None if intent == "reopen" else 0)
        response = await relaunch(client=client, session_id=agent.session_id, intent=intent, seq=first.seq)
        assert response.status_code == 200, response.text
        second = response.json()["launch_seq"]
        await spawned(client=client, agent=agent, seq=second, pid=PID + 1,
                      permission_pick=response.json()["permission_pick"])
        await prompted(store=store, agent=agent, launch_seq=second, mode="plan", source="resume")
    with read_transaction(db_uri=store.db_uri) as db:
        tab = db.get(FactoryHostedTab, agent.session_id)
        assert (tab.launch_seq, tab.permission_pick, tab.start_permission_mode, tab.permission_mode) == (
            second, None, "acceptEdits", "plan",
        )
        assert go_mode(db=db, session_id=agent.session_id, flow_agent="build") == "acceptEdits"


@pytest.mark.parametrize(("recorded", "answered"), [("high", "high"), ("ultrathink", None), (None, None)])
async def test_the_relaunch_answers_only_a_resume_effort_claude_code_starts_at(store, recorded, answered):
    """The spawn records ``resume_effort`` as any text, so the answer narrows it
    to a start effort as it narrows the pick's, and desktop main never gets a
    level its ``--effort`` refuses."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        recorded_on_the_tab(store=store, agent=agent, resume_effort=recorded)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    assert response.json()["resume_effort"] == answered


def model_switched(*, store: Store, agent: Agent, to_model: str, source: str = "hook") -> None:
    """A model change, as the hook adapter records Claude Code's PostModelSwitch from ``/model``."""
    append_event(db_uri=store.db_uri, event=ev.ModelChanged(
        **{**hook_scope(store=store, agent=agent, work_item_id=store.work_item_id), "source": source},
        data=ev.ModelChangedData(from_model="claude-opus-5-5", to_model=to_model, by="tab"),
    ))


async def test_a_model_picked_after_the_last_turn_is_resumed_until_a_turn_runs_on_it(store):
    """``--resume`` takes the model of the conversation's last reply, so a
    ``/model`` with no turn since is answered as the resume's model, at every
    relaunch until a turn runs on it. The conversation carries it after that."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        untouched = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert (untouched.json()["model"], untouched.json()["resume_model"]) == ("claude-opus-5-5", None)
        seq = untouched.json()["launch_seq"]
        await spawned(client=client, agent=agent, seq=seq, pid=PID + 1)

        model_switched(store=store, agent=agent, to_model="claude-sonnet-5-5")
        for pid in (PID + 2, PID + 3):
            await exited(client=client, agent=agent, quitting=True, seq=seq, pid=pid - 1)
            picked = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=seq)
            assert picked.json()["resume_model"] == "claude-sonnet-5-5"
            seq = picked.json()["launch_seq"]
            await spawned(client=client, agent=agent, seq=seq, pid=pid)

        worked(store=store, agent=agent, turns=1, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True, seq=seq, pid=PID + 3)
        carried = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=seq)
    assert (carried.json()["model"], carried.json()["resume_model"]) == ("claude-sonnet-5-5", None)


async def test_a_model_change_the_pick_did_not_take_is_never_the_resume_model(store):
    """A switch from a source the agent's row does not follow leaves the pick
    as it was, so the resume names no model and keeps the conversation's own."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        model_switched(store=store, agent=agent, to_model="claude-sonnet-5-5", source="sidecar")
        await exited(client=client, agent=agent, quitting=True)
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert (response.json()["model"], response.json()["resume_model"]) == ("claude-opus-5-5", None)


async def test_a_conversation_that_is_no_session_id_is_never_relaunched(store):
    """``--resume`` takes a session id, and a hook can record any id on the
    row. Such a row is not listed, and its relaunch is refused before it
    writes a launch."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        recorded_on_the_tab(store=store, agent=agent, harness_session_id="not-a-session-id")
        assert await restorable(client=client) == []
        refused = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert (refused.status_code, refused.json()) == (409, {"detail": "conversation_unknown"})
    assert len(launches_of(store)) == 1


async def test_a_relaunch_whose_process_never_starts_ends_its_launch_and_can_be_resumed(store):
    """Desktop main's failure path: a sequenced exit with no exit code and no
    spawn for the new launch ends that launch as Failed."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        seq = restored.json()["launch_seq"]

        await exited(client=client, agent=agent, quitting=False, seq=seq, exit_code=None, pid=None)

        ends = [(event.kind, event.source, event.data.get("reason"), event.data.get("exit_code"))
                for event in events_after(db_uri=store.db_uri, after=seq) if event.kind in ("failed", "session.ended")]
        assert ends == [("failed", "launcher", "process_exit", None), ("session.ended", "launcher", "process_exit", None)]
        assert state_of(store=store, session_id=agent.session_id) == "failed"
        assert await restorable(client=client) == []
        # The row stays on the launch whose process last registered.
        assert hosted_tab(store=store, session_id=agent.session_id).launch_seq == agent.launch_seq

        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=seq)
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["harness_session_id"] == agent.conversation
    open_recovery = [ask for ask in asks_of(store=store, session_id=agent.session_id) if ask.state == "open"]
    assert open_recovery == []


def turn_on(*, store: Store, agent: Agent, turn_index: int) -> None:
    """A turn's start in the agent's conversation, as the hook adapter records it."""
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **hook_scope(store=store, agent=agent, work_item_id=store.work_item_id),
        data=ev.TurnStartedData(turn_index=turn_index, opened_by="user"),
    ))


def turn_ended(*, store: Store, agent: Agent, turn_index: int, source: str = "hook", reason: str = "stop") -> None:
    """A turn's end: Claude Code's Stop after a reply, or the agent view's end after an Esc, which sends no Stop."""
    append_event(db_uri=store.db_uri, event=ev.TurnEnded(
        **{**hook_scope(store=store, agent=agent, work_item_id=store.work_item_id), "source": source},
        data=ev.TurnEndedData(turn_index=turn_index, reason=reason),
    ))


def launched_without_a_record(*, store: Store, name: str, work_item_id: str | None = None) -> Agent:
    """A launch with no start picks, as from an older build, which writes no session record."""
    session_id = str(uuid4())
    stored = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=session_id, work_item_id=work_item_id,
        harness="claude_code", source="launcher",
        data=ev.SessionLaunchingData(name=name, flow_agent="start_work", launch_mode="own_login", mode="manual"),
    ))
    return Agent(session_id=session_id, launch_seq=stored.row.seq, conversation=str(uuid4()))


async def restored_answer(*, client: httpx.AsyncClient, agent: Agent) -> dict:
    await exited(client=client, agent=agent, quitting=True)
    response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    return response.json()


async def test_a_turn_whose_stop_lands_after_the_model_pick_keeps_the_pick_for_the_resume(store):
    """The user types ``/model`` while the reply streams in, so the turn's
    Stop arrives after the switch. That reply came from the older model."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        turn_on(store=store, agent=agent, turn_index=2)
        model_switched(store=store, agent=agent, to_model="claude-sonnet-5-5")
        turn_ended(store=store, agent=agent, turn_index=2)
        answer = await restored_answer(client=client, agent=agent)
    assert (answer["model"], answer["resume_model"]) == ("claude-sonnet-5-5", "claude-sonnet-5-5")


async def test_an_esc_before_any_reply_keeps_the_pick_for_the_resume(store):
    """A turn on the new model that the user ends with Esc before any reply
    leaves the conversation's last reply on the older model."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        model_switched(store=store, agent=agent, to_model="claude-sonnet-5-5")
        turn_on(store=store, agent=agent, turn_index=2)
        turn_ended(store=store, agent=agent, turn_index=2, source="agent_view", reason="unknown")
        answer = await restored_answer(client=client, agent=agent)
    assert answer["resume_model"] == "claude-sonnet-5-5"


async def test_a_model_picked_in_one_conversation_is_resumed_in_the_one_resumed_after_it(store):
    """``/model`` and a turn on it in conversation A, then ``/resume B`` and a
    quit with no turn: B's last reply names the older model, so the resume
    of B passes the pick."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        model_switched(store=store, agent=agent, to_model="claude-sonnet-5-5")
        turn_on(store=store, agent=agent, turn_index=2)
        turn_ended(store=store, agent=agent, turn_index=2)
        other = str(uuid4())
        conversation_opened(store=store, agent=agent, opened_by="resume", harness_session_id=other)
        # The hook adapter moves the row to the conversation a /resume opens.
        recorded_on_the_tab(store=store, agent=agent, harness_session_id=other)
        answer = await restored_answer(client=client, agent=agent)
    assert (answer["harness_session_id"], answer["resume_model"]) == (other, "claude-sonnet-5-5")


@pytest.mark.parametrize("to_model", ["--x y", "opus; rm -rf ~"])
async def test_a_model_that_is_no_model_id_is_never_answered(store, to_model):
    """A hook can report any ``to_model``, and the agent's pick takes it, so
    the answer narrows both models to an id ``--model`` takes, as it narrows
    the efforts and the modes."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        model_switched(store=store, agent=agent, to_model=to_model)
        answer = await restored_answer(client=client, agent=agent)
    assert launches_of(store)[-1].data["model"] == to_model
    assert (answer["model"], answer["resume_model"]) == (None, None)


async def test_a_session_with_no_record_is_never_read_as_an_empty_conversation(store):
    """Conversation rows exist only beside the session's record. A launch that
    wrote none, as from an older build, is resumed on its conversation rather
    than abandoned for a fresh session."""
    agent = launched_without_a_record(store=store, name="start-work-1", work_item_id=store.work_item_id)
    async with _client() as client:
        await spawned(client=client, agent=agent)
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        answer = await restored_answer(client=client, agent=agent)
    assert read_session_record(db_uri=store.db_uri, session_id=agent.session_id) is None
    assert answer["conversation_empty"] is False


async def test_one_agent_whose_launch_does_not_read_leaves_the_others_restorable(store, caplog):
    unreadable = launched_without_a_record(store=store, name="start-work-9")
    async with _client() as client:
        await spawned(client=client, agent=unreadable)
        # A launch stored by a build whose launch data this one no longer reads.
        with write_transaction(db_uri=store.db_uri) as db:
            row = db.get(FactoryEventRow, unreadable.launch_seq)
            row.data = {**row.data, "mode": "sideways"}
            db.add(row)
        agent = await launched(client=client, store=store)
        with caplog.at_level(logging.WARNING, logger="cowork.factory.relaunch"):
            listed = await restorable(client=client)
    assert [tab["session_id"] for tab in listed] == [agent.session_id]
    (skipped,) = [record for record in caplog.records
                  if record.name == "cowork.factory.relaunch" and record.levelno == logging.WARNING]
    assert (skipped.session_id, skipped.seq) == (unreadable.session_id, unreadable.launch_seq)


@pytest.mark.parametrize("intent", ["resume", "reopen"])
async def test_a_relaunch_whose_name_another_open_agent_took_takes_a_fresh_one(store, intent):
    """A closed launch frees its name, so an agent started meanwhile on the
    work item may hold it. Tools address an agent by name, so the relaunch
    takes a fresh one, and each name finds one agent."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        if intent == "reopen":
            ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
            assert ended.status_code == 204
        await exited(client=client, agent=agent, quitting=False, exit_code=None if intent == "reopen" else 137)
        base = f"start-work-{short_work_item_id(store.work_item_id)}"
        other = launched_without_a_record(store=store, name=base, work_item_id=store.work_item_id).session_id
        response = await relaunch(client=client, session_id=agent.session_id, intent=intent, seq=agent.launch_seq)
        assert response.status_code == 200, response.text
    assert response.json()["name"] == launches_of(store)[-1].data["name"] == f"{base}-b"
    names = {row.session_id: row.name for row in read_factory_state(db_uri=store.db_uri).sessions}
    assert (names[agent.session_id], names[other]) == (f"{base}-b", base)
    found = {name: active_launch_named(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, name=name)
             for name in (base, f"{base}-b")}
    assert {name: launch.session_id for name, launch in found.items() if launch is not None} == {
        base: other, f"{base}-b": agent.session_id,
    }


@pytest.mark.parametrize(("mode", "permission_mode", "ask_first"), [("manual", "default", True), ("auto", "auto", False)])
async def test_an_agent_is_relaunched_in_the_permission_mode_its_work_items_mode_started_it_in(
    store, mode, permission_mode, ask_first,
):
    """The work item's mode starts Claude Code with ``--permission-mode default`` and Ask in the Inbox in Manual,
    and with ``--permission-mode auto`` in Auto, whatever the window sent as Ask in the Inbox. Desktop main
    registers the go's permission mode as the row's ``permission_pick``, so a relaunch passes it again."""
    patch_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id,
                    patch=WorkItemPatch(mode=mode))
    recorded_go(store, pick=FactoryStartPick(
        model=PICK.model, effort=PICK.effort, ultracode=PICK.ultracode, ask_first=True,
    ).go_pick(flow_agent="start_work", mode=mode))
    async with _client() as client:
        session_id = str(uuid4())
        go = await check(client, session_id=session_id)
        assert go.status_code == 200, go.text
        assert (go.json()["permission_mode"], go.json()["mode"]) == (permission_mode, mode)
        agent = Agent(session_id=session_id, launch_seq=go.json()["launch_seq"], conversation=str(uuid4()))
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=agent.launch_seq),
                               json={**spawn_body(agent=agent), "permission_pick": go.json()["permission_mode"]})
        assert put.status_code == 204, put.text
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        answer = await restored_answer(client=client, agent=agent)
    assert hosted_tab(store=store, session_id=session_id).permission_pick == permission_mode
    assert answer["permission_pick"] == permission_mode
    # Manual's Ask in the Inbox comes back too, so the session's settings keep useAutoModeDuringPlan off. Start
    # work writes no code, so it has no plan approval to carry.
    assert (answer["ask_first"], answer["plan_approved"]) == (ask_first, False)


# --- After a records delete ----------------------------------------------------


def projection(*, store: Store, session_id: str) -> SessionProjection:
    with read_transaction(db_uri=store.db_uri) as db:
        return SessionProjection.model_validate(db.get(FactorySessionRow, session_id).projection)


@pytest.mark.parametrize(("turns", "empty"), [(2, False), (0, True)])
async def test_a_restore_after_delete_all_resumes_the_conversation_claude_code_keeps(store, turns, empty):
    """Delete all removes a running agent's records, and Claude Code keeps its
    conversation. A quit then leaves the agent restorable, and the restore
    resumes that conversation as it would have before the delete. An agent
    that took no turn still has nothing to resume."""
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=turns)
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
        await exited(client=client, agent=agent, quitting=True)
        (listed,) = await restorable(client=client)
        assert listed["harness_session_id"] == agent.conversation
        response = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    assert (response.json()["conversation_empty"], response.json()["harness_session_id"]) == (
        empty, agent.conversation,
    )


async def test_a_resume_after_a_stopped_agents_row_delete_resumes_its_conversation(store):
    """Stop keeps the process, so the row's Delete records keeps the Stopped
    agent's launch open, and the user's Resume after a quit reopens the
    conversation Claude Code keeps."""
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=2)
        await stop_now(client=client, agent=agent)
        await exited(client=client, agent=agent, quitting=True)
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id=agent.session_id)
        # The open launch keeps the skills the agent resumes with.
        assert read_bundle(snapshot=hosted_skill_runtime().snapshots / agent.session_id).skills
        response = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
    assert response.status_code == 200, response.text
    assert (response.json()["conversation_empty"], response.json()["harness_session_id"]) == (
        False, agent.conversation,
    )


async def test_a_model_picked_before_delete_all_is_resumed_until_a_turn_runs_on_it(store):
    """The delete removes the ``/model`` change and the turns before it, which
    said that the conversation's last reply names the older model. The restore
    passes the pick at every relaunch until a turn runs on it."""
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=2)
        model_switched(store=store, agent=agent, to_model="claude-sonnet-5-5")
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
        seq, pid = agent.launch_seq, PID
        for _ in range(2):
            await exited(client=client, agent=agent, quitting=True, seq=seq, pid=pid)
            restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=seq)
            assert restored.status_code == 200, restored.text
            assert (restored.json()["conversation_empty"], restored.json()["resume_model"]) == (
                False, "claude-sonnet-5-5",
            )
            seq, pid = restored.json()["launch_seq"], pid + 1
            await spawned(client=client, agent=agent, seq=seq, pid=pid)
            started(store=store, agent=agent, work_item_id=store.work_item_id)

        worked(store=store, agent=agent, turns=1, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True, seq=seq, pid=pid)
        carried = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=seq)
    assert (carried.json()["conversation_empty"], carried.json()["model"], carried.json()["resume_model"]) == (
        False, "claude-sonnet-5-5", None,
    )


async def test_a_row_delete_of_a_crashed_agent_takes_its_resume_with_its_launch(store, monkeypatch, tmp_path):
    """A process that exits alone closes its launch, so the row's Delete
    records removes the launch a Resume relaunches. The row then offers no
    Resume, and a Resume names the intent's own refusal."""
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=2)
        await exited(client=client, agent=agent, quitting=False, exit_code=137)
        assert projection(store=store, session_id=agent.session_id).action_code == "resume"
        snapshot = hosted_skill_runtime().snapshots / agent.session_id
        assert snapshot.is_dir()
        # A coding service on another folder runs too, and the snapshot still goes from the go's own folder.
        other_service = SimpleNamespace(store=SimpleNamespace(root=tmp_path / "another-code-store"))
        monkeypatch.setattr(records_delete_module, "running_coding_service", lambda: other_service)
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id=agent.session_id)
        row = projection(store=store, session_id=agent.session_id)
        assert (row.state, row.records_deleted, row.action_code) == ("failed", True, None)
        # No relaunch can use the agent's skills now.
        assert not snapshot.exists()
        for intent, refusal in (("resume", "not_resumable"), ("reopen", "not_reopenable")):
            refused = await relaunch(client=client, session_id=agent.session_id, intent=intent, seq=agent.launch_seq)
            assert (refused.status_code, refused.json()) == (409, {"detail": refusal})
    assert launches_of(store) == []


async def test_a_snapshot_the_row_delete_cant_remove_fails_the_delete_and_is_logged(store, monkeypatch, caplog):
    """The removal passes over only a snapshot already gone, so a delete that leaves the agent's skills behind says
    so, and a retry runs the step again."""
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=2)
        await exited(client=client, agent=agent, quitting=False, exit_code=137)
    snapshot = hosted_skill_runtime().snapshots / agent.session_id
    parent_stat = snapshot.parent.stat()
    rmdir = os.rmdir

    def held(path, *, dir_fd=None):
        """As Windows refuses to remove a folder a process still has open."""
        if (dir_fd is None and Path(path) == snapshot) or (
            dir_fd is not None and path == snapshot.name and os.path.samestat(os.fstat(dir_fd), parent_stat)
        ):
            raise PermissionError(errno.EACCES, "Access is denied", str(path))
        rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", held)
    monkeypatch.setattr(paths, "_HELD_FILE_RETRY_S", 0)
    with caplog.at_level(logging.ERROR), pytest.raises(RecordsDeleteCleanupFailed) as failed:
        delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id=agent.session_id)
    assert type(failed.value.__cause__) is PermissionError
    assert snapshot.is_dir()
    assert [(record.session_id, record.error_class) for record in caplog.records
            if getattr(record, "event", None) == "factory_records_delete_cleanup_failed"] == [
        (agent.session_id, "PermissionError"),
    ]


@pytest.mark.parametrize("deleted", [False, True], ids=["as_it_was", "after_its_row_delete"])
async def test_a_resumed_stopped_agent_that_never_reaches_claude_code_fails_also_after_a_delete(store, deleted):
    """A Stopped agent's resume takes its row out of Stopped, and the row
    waits for the new process's first start. A code-0 exit before it, as when the person declines a trust
    or managed-settings prompt, means Claude Code never started, so the agent
    fails. A delete runs while the agent is Stopped, since a starting agent's
    delete is refused, and the record it seeded stands for no start in the
    resume's launch, since none happened."""
    async with _client() as client:
        agent = await launched(client=client, store=store, turns=2)
        await stop_now(client=client, agent=agent)
        await exited(client=client, agent=agent, quitting=True)
        if deleted:
            delete_agent_records(db_uri=store.db_uri, user_id=OWNER, session_id=agent.session_id)
            row = projection(store=store, session_id=agent.session_id)
            assert (row.state, row.reseeded_launch_seq) == ("stopped", agent.launch_seq)
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        seq = resumed.json()["launch_seq"]
        await spawned(client=client, agent=agent, seq=seq, pid=PID + 1)
        row = projection(store=store, session_id=agent.session_id)
        assert (row.state, row.awaiting_relaunch_start) == ("starting", True)
        await exited(client=client, agent=agent, quitting=False, seq=seq, exit_code=0, pid=PID + 1)
    ends = [(event.kind, event.data.get("reason")) for event in events_after(db_uri=store.db_uri, after=seq)
            if event.kind in ("failed", "session.ended")]
    assert ends == [("failed", "process_exit"), ("session.ended", "process_exit")]
    assert state_of(store=store, session_id=agent.session_id) == "failed"
