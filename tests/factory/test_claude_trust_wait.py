"""A Claude Code agent that waits on Claude Code's folder-trust prompt, through the real app.

Desktop main names, on the spawn receipt, the folders the process will ask to trust. The agent's row and its Inbox
line name the first while the row waits on trust. Desktop main stops a waiting process keeping its folders, a
quitting exit receipt, and Start again relaunches the agent with its go's start line on a fresh conversation, since
Claude Code runs the line it got as its launch prompt only once the trust prompt clears. A relaunch leaves off each
worktree whose repository the Project now declines, and its spawn still registers.
"""

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import httpx
import pytest
from sqlmodel import select

from cowork.capability_tokens import SessionScope
from cowork.coding.project_models import RepositoryResource
from cowork.factory import claude_agent_view, launches, repository_asks
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask
from cowork.factory.claude_agent_view import HOOK_TIMEOUT, observe_agent_view
from cowork.factory.claude_trust import named_wait_folders, save_claude_trust
from cowork.factory.contract import (
    CLAUDE_TRUST_SESSION_UNKNOWN, FACTORY_PROJECT_CLAUDE_TRUST_PATH, GO_CHECK_PATH, HOSTED_TAB_PATH, SESSION_END_PATH,
    AgentViewPoll, AgentViewSession, ClaudeTrustAnswer,
    ClaudeTrustTargetKind, ClaudeTrustWaitFolder, ClaudeTrustWrite,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.first_start import FactoryStartPick, first_proposal
from cowork.factory.go_records import record_go
from cowork.factory.models import AskRow, FactoryHostedTab, FactoryWorktree
from cowork.factory.otlp_store import LaunchSwitches
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_codex_tab import PID as CODEX_PID
from tests.factory.test_codex_tab import agent_row
from tests.factory.test_codex_tab_handoffs import CODEX, codex_go, codex_registers
from tests.factory.test_handoff_answers import _branch_start, _gate, _launch, _only_card, _start_item
from tests.factory.test_hosted_tab_relaunch import Agent, exited, relaunch, restorable, seq_headers, started
from tests.factory.test_launch_go import PICK as GO_PICK
from tests.factory.test_launch_go import (  # noqa: F401
    ASK, BEARER, DESKTOP, HARNESS_VERSION, OWNER, WINDOW, _client, check, recorded_go, store,
)
from tests.factory.test_start_box import PICK
from tests.factory.test_worktrees import make_repository
from tests.factory import test_start_box

api = test_start_box.api
body = test_start_box.body

PID = 7373
#: A writer's Claude Code conversation.
CONVERSATION = str(uuid4())
WORKING = {"kind": "repository", "target": "app", "name": "app", "folder": "/work/app", "working": True,
           "answerable": True}
SHARED = {"kind": "extra_folder", "target": "/Users/me/shared", "name": "shared", "folder": "/Users/me/shared",
          "working": False, "answerable": True}
LIBRARY = {**SHARED, "target": "/Users/me/Library", "name": "Library", "folder": "/Users/me/Library", "library": True}


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The relaunch routes act for the signed-in account."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setattr(claude_agent_view, "_trackers", {})


#: The folders the agents below start in: their working folder and one more repository's.
CWD = "/work/app"
EXTRA_DIRS = ["/work/web"]


def spawn_body(*, conversation: str, trust_folders: list[dict], pid: int = PID, cwd: str = CWD,
               extra_dirs: list[str] = EXTRA_DIRS) -> dict:
    return {
        "harness_session_id": conversation, "pid": pid, "cwd": cwd, "worktree": None,
        "extra_dirs": extra_dirs, "resume_effort": "xhigh", "permission_pick": "default", "cowork_tools": "flags",
        "trust_folders": trust_folders,
    }


async def register(client: httpx.AsyncClient, *, agent: Agent, seq: int, trust_folders: list[dict],
                   pid: int = PID, cwd: str = CWD, extra_dirs: list[str] = EXTRA_DIRS) -> None:
    put = await client.put(HOSTED_TAB_PATH.format(session_id=agent.session_id), headers=seq_headers(seq=seq),
                           json=spawn_body(conversation=agent.conversation, trust_folders=trust_folders, pid=pid,
                                           cwd=cwd, extra_dirs=extra_dirs))
    assert put.status_code == 204, put.text


async def go(client: httpx.AsyncClient, store, *, trust_folders: list[dict], cwd: str = CWD,
             extra_dirs: list[str] = EXTRA_DIRS) -> tuple[Agent, str]:
    """A Start work agent whose process registered in ``cwd`` and ``extra_dirs`` with ``trust_folders``, and the go
    check's start line."""
    recorded_go(store)
    session_id = str(uuid4())
    answer = await check(client, session_id=session_id)
    assert answer.status_code == 200, answer.text
    agent = Agent(session_id=session_id, launch_seq=answer.json()["launch_seq"], conversation=str(uuid4()))
    await register(client, agent=agent, seq=agent.launch_seq, trust_folders=trust_folders, cwd=cwd,
                   extra_dirs=extra_dirs)
    return agent, answer.json()["start_line"]


def waits_on_trust(store, *, session_id: str, seq: int, pid: int = PID) -> None:
    """Claude Code's agent list leaves the process off for the hook timeout, as at its folder-trust prompt."""
    now = datetime.now(UTC) + HOOK_TIMEOUT + timedelta(seconds=1)
    observe_agent_view(db_uri=store.db_uri, now=now, poll=AgentViewPoll(polled_at=now, sessions=[
        AgentViewSession(session_id=session_id, launch_seq=seq, pid=pid, spawned_at=now - HOOK_TIMEOUT * 2, row=None),
    ]))


def trust_events(store, *, session_id: str) -> list[dict]:
    return [row.data for row in events_after(db_uri=store.db_uri, after=0)
            if row.session_id == session_id and row.kind == "session.trust_pending"]


def tab(store, session_id: str) -> FactoryHostedTab:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(FactoryHostedTab, session_id)


def unread(store) -> dict[str, tuple[str, dict]]:
    """Each Inbox entry's New line, as the window reads it."""
    return {entry.entry_key: (entry.unread_reason, entry.unread_params.model_dump(exclude_defaults=True))
            for entry in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).unread}


def snapshot_row(store, session_id: str) -> dict:
    (row,) = [row for row in read_factory_state(db_uri=store.db_uri).model_dump(mode="json")["sessions"]
              if row["session_id"] == session_id]
    return row


async def test_a_waiting_agent_names_the_first_folder_it_waits_to_trust_on_its_row_and_its_inbox_line(
    store, tmp_path, add_work_item_project_resources,
):
    add_work_item_project_resources(RepositoryResource(
        id="app", name="app", source_url="https://github.com/example/app",
        local_path=str(make_repository(tmp_path, "app")), default_branch="staging",
    ))
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING, SHARED, LIBRARY])
        assert tab(store, agent.session_id).trust_folders == [
            {**WORKING, "library": False}, {**SHARED, "library": False}, LIBRARY,
        ]
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
    # The Project holds the working repository, so its trust question answers it; it holds neither extra folder.
    assert trust_events(store, session_id=agent.session_id) == [{
        "prompt": "workspace_trust", "trust_folder": {**WORKING, "library": False}, "more_folders": 2,
        "answerable_any": True,
    }]
    row = snapshot_row(store, agent.session_id)
    assert (row["state"], row["line_code"], row["action_code"]) == ("waiting_on_trust", "waiting_on_trust", "open_terminal")
    assert (row["line_args"]["trust_folder"], row["line_args"]["more_folders"], row["line_args"]["answerable_any"]) == (
        {**WORKING, "library": False}, 2, True,
    )
    assert row["owes_start_line"] is True
    assert unread(store)[store.work_item_id] == ("trust_pending", {"agent": "start_work", "target": "app", "count": 2})


#: A repository's worktree as desktop main names it: by its path's last part, a folder Cowork made.
HASHED = {"kind": "repository", "target": "sync-app", "name": "3f9a1c0e",
          "folder": "/home/_cowork-factory/workspaces/s/3f9a1c0e", "working": True, "answerable": True}


@pytest.mark.parametrize(("sent", "shown"), [
    # The Project's repository gives the line its name.
    (HASHED, "Sync app"),
    # A repository the Project no longer holds keeps the name desktop main sent.
    ({**HASHED, "target": "gone"}, "3f9a1c0e"),
    # A worktree with no known resource names its path as its target, and nobody can answer for it. Its target is
    # never looked up as a resource, even one that reads as a resource's id.
    ({**HASHED, "target": HASHED["folder"], "answerable": False}, "3f9a1c0e"),
    ({**HASHED, "answerable": False}, "3f9a1c0e"),
    # An extra folder is never looked up as a repository, even one whose path matches a resource's id.
    ({**SHARED, "target": "sync-app"}, "shared"),
])
async def test_a_waiting_repository_shows_its_name_from_the_project_and_never_the_worktrees_folder(
    store, tmp_path, add_work_item_project_resources, sent, shown,
):
    add_work_item_project_resources(RepositoryResource(
        id="sync-app", name="Sync app", source_url="https://github.com/example/sync-app",
        local_path=str(make_repository(tmp_path, "sync-app")), default_branch="staging",
    ))
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[sent, SHARED], cwd=HASHED["folder"])
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
    folder = agent_row(store, agent.session_id).line_args.trust_folder
    assert folder.name == shown
    # Only the Project's own repository is one its trust question answers, and the Inbox names any other by its path.
    assert folder.answerable is (shown == "Sync app")
    assert unread(store)[store.work_item_id] == ("trust_pending", {
        "agent": "start_work", "target": shown, "count": 1, **({} if folder.answerable else {"folder": sent["folder"]}),
    })
    # The tab keeps what desktop main sent.
    assert tab(store, agent.session_id).trust_folders[0]["name"] == sent["name"]


@pytest.mark.parametrize("trust_folders", [[], [WORKING]])
async def test_a_spawn_with_no_folder_or_one_keeps_todays_line_or_names_no_more(store, trust_folders):
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=trust_folders)
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
    row = snapshot_row(store, agent.session_id)
    # The store's Project holds no repository app, so its trust question answers no folder.
    expected = {"trust_folder": {**WORKING, "library": False, "answerable": False}} if trust_folders else {}
    assert trust_events(store, session_id=agent.session_id) == [{"prompt": "workspace_trust", **expected}]
    assert row["line_args"] == {
        "exit_code": None, "background_tasks": 0, "recurring_crons": 0, "reason": None, "until": None, "cause": None,
        **expected,
    }
    assert unread(store)[store.work_item_id] == (
        "trust_pending", {"agent": "start_work", **({"target": "app", "folder": "/work/app"} if trust_folders else {})},
    )


async def test_claude_codes_first_run_setup_names_no_folder(store):
    async with _client() as client:
        recorded_go(store)
        session_id = str(uuid4())
        answer = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
            "ask_id": ASK, "session_id": session_id, "telemetry": "cowork", "harness_version": HARNESS_VERSION,
            "first_run_setup": True,
        })
        assert answer.status_code == 200, answer.text
        agent = Agent(session_id=session_id, launch_seq=answer.json()["launch_seq"], conversation=str(uuid4()))
        await register(client, agent=agent, seq=agent.launch_seq, trust_folders=[WORKING])
        waits_on_trust(store, session_id=session_id, seq=agent.launch_seq)
    assert trust_events(store, session_id=session_id) == [{"prompt": "first_run_setup"}]
    row = snapshot_row(store, session_id)
    assert (row["state"], "trust_folder" in row["line_args"]) == ("waiting_on_setup", False)
    assert unread(store)[store.work_item_id] == ("setup_pending", {"agent": "start_work"})


async def test_a_codex_tab_keeps_no_trust_folder_its_spawn_names(store):
    """Codex asks for no Claude Code folder trust, as ``claude_config_dir`` is none of its business either."""
    from tests.factory.test_codex_tab import CODEX_PICK, codex_check, codex_spawn

    recorded_go(store, pick=CODEX_PICK)
    session_id = str(uuid4())
    async with _client() as client:
        seq = (await codex_check(client, session_id=session_id)).json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq),
                               json={**codex_spawn(), "trust_folders": [WORKING]})
        assert put.status_code == 204, put.text
    assert tab(store, session_id).trust_folders == []


async def test_start_again_relaunches_a_waiting_go_with_its_start_line_on_a_fresh_conversation(store):
    async with _client() as client:
        agent, start_line = await go(client, store, trust_folders=[WORKING, SHARED])
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
        # Desktop main's kept stop, once the person answered the Project's trust question.
        await exited(client=client, agent=agent, quitting=True, exit_code=None, pid=PID)
        row = agent_row(store, agent.session_id)
        assert (row.state, row.owes_start_line, row.launch_seq) == ("waiting_on_trust", True, agent.launch_seq)
        assert row.line_args.trust_folder is not None
        # The stop keeps the folders the process asked about, and opens no ended card that would run a second agent.
        assert tab(store, agent.session_id).trust_folders == [{**WORKING, "library": False}, {**SHARED, "library": False}]
        assert [ask.kind for ask in read_factory_state(db_uri=store.db_uri).open_asks] == []

        again = await relaunch(client=client, session_id=agent.session_id, intent="start_again", seq=agent.launch_seq)
        assert again.status_code == 200, again.text
        answer = again.json()
        assert (answer["harness"], answer["start_line"], answer["conversation_empty"], answer["trust_step"]) == (
            "claude_code", start_line, True, False,
        )
        assert (answer["harness_session_id"], answer["extra_dirs"]) == (agent.conversation, ["/work/web"])
        assert "held_plan_go" not in answer
        second = answer["launch_seq"]
        row = agent_row(store, agent.session_id)
        assert (row.state, row.launch_seq, row.line_args.trust_folder) == ("starting", second, None)
        # A second Start again is refused only once the new process reaches Claude Code.
        assert row.owes_start_line is True

        fresh = Agent(session_id=agent.session_id, launch_seq=second, conversation=str(uuid4()))
        await register(client, agent=fresh, seq=second, trust_folders=[WORKING], pid=PID + 1)
        assert agent_row(store, agent.session_id).state == "starting"
        # Cowork quits before Claude Code starts, and its next start restores the agent.
        await exited(client=client, agent=fresh, quitting=True, exit_code=None, pid=PID + 1)
        assert [tab_["session_id"] for tab_ in await restorable(client=client)] == [agent.session_id]
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=second)
        assert restored.status_code == 200, restored.text
        # No process ran the start line, so the restore sends it, on the fresh conversation Start again began.
        assert (restored.json()["start_line"], restored.json()["conversation_empty"]) == (start_line, True)
        assert "start_line_without_plugin" not in restored.json()
        row = agent_row(store, agent.session_id)
        assert (row.state, row.launch_seq) == ("starting", restored.json()["launch_seq"])
        # The restored process never ran the start line either, so Start again still sends it, through every
        # restore and Resume that follows.
        assert row.owes_start_line is True
        again_restored = Agent(session_id=agent.session_id, launch_seq=restored.json()["launch_seq"],
                               conversation=str(uuid4()))
        await register(client, agent=again_restored, seq=again_restored.launch_seq, trust_folders=[WORKING],
                       pid=PID + 2)
        await exited(client=client, agent=again_restored, quitting=True, exit_code=None, pid=PID + 2)
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume",
                                 seq=again_restored.launch_seq)
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["start_line"] == start_line
        assert agent_row(store, agent.session_id).owes_start_line is True
        back = Agent(session_id=agent.session_id, launch_seq=resumed.json()["launch_seq"], conversation=str(uuid4()))
        await register(client, agent=back, seq=back.launch_seq, trust_folders=[WORKING], pid=PID + 3)
        started(store=store, agent=back, work_item_id=store.work_item_id)
        row = agent_row(store, agent.session_id)
        assert (row.state, row.owes_start_line) == ("idle", False)
        refused = await relaunch(client=client, session_id=agent.session_id, intent="start_again", seq=back.launch_seq)
    assert (refused.status_code, refused.json()["detail"]) == (409, "not_startable_again")


async def test_a_waiting_process_that_exits_on_its_own_owes_no_start_line(store):
    """The person declined the prompt in the terminal, or Claude Code exited at it: the launch ended, and the ended
    card's Run again starts the step again, so Start again would start a second agent."""
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING])
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
        await exited(client=client, agent=agent, quitting=False, exit_code=1, pid=PID)
        row = agent_row(store, agent.session_id)
        assert (row.state, row.owes_start_line) == ("failed", False)
        refused = await relaunch(client=client, session_id=agent.session_id, intent="start_again", seq=agent.launch_seq)
    assert (refused.status_code, refused.json()["detail"]) == (409, "not_startable_again")


async def test_a_restore_after_a_kept_stop_at_the_trust_prompt_sends_the_gos_start_line(store):
    """Cowork quit while the go's process waited on Claude Code's folder-trust prompt, so no process ran the go's
    start line: the restore at the next start sends it on the fresh conversation, as Start again would."""
    async with _client() as client:
        agent, start_line = await go(client, store, trust_folders=[WORKING])
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
        await exited(client=client, agent=agent, quitting=True, exit_code=None, pid=PID)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert restored.status_code == 200, restored.text
    answer = restored.json()
    assert (answer["start_line"], answer["conversation_empty"], answer["harness_session_id"]) == (
        start_line, True, agent.conversation,
    )
    assert "held_plan_go" not in answer


async def test_a_failed_exit_at_the_trust_prompt_resumes_with_the_gos_start_line_until_a_process_reaches_claude_code(
    store,
):
    """The person declined the prompt in the terminal, so Claude Code exited and the row reads Failed. The launch owes
    nothing, so Start again is refused, but no process ran the go's start line, so the Failed row's Resume sends it.
    Once the resumed process reaches Claude Code, a restore resumes its conversation with no line."""
    async with _client() as client:
        agent, start_line = await go(client, store, trust_folders=[WORKING])
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
        await exited(client=client, agent=agent, quitting=False, exit_code=1, pid=PID)
        assert (agent_row(store, agent.session_id).state, agent_row(store, agent.session_id).owes_start_line) == (
            "failed", False,
        )
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert resumed.status_code == 200, resumed.text
        assert (resumed.json()["start_line"], resumed.json()["conversation_empty"]) == (start_line, True)
        back = Agent(session_id=agent.session_id, launch_seq=resumed.json()["launch_seq"], conversation=str(uuid4()))
        await register(client, agent=back, seq=back.launch_seq, trust_folders=[], pid=PID + 1)
        started(store=store, agent=back, work_item_id=store.work_item_id)
        await exited(client=client, agent=back, quitting=True, exit_code=None, pid=PID + 1)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=back.launch_seq)
    assert restored.status_code == 200, restored.text
    assert restored.json()["start_line"] is None


async def proposal_go(client: httpx.AsyncClient, store, monkeypatch) -> tuple[Agent, dict]:
    """A Start work agent whose go keeps its proposal's generated head, with Cowork's skills on, so the go check
    answers a start line without Cowork's skills beside its start line, and the go check's answer. Its process
    registered and waits on Claude Code's folder-trust prompt."""
    monkeypatch.setattr(launches, "skill_switches", lambda **_: LaunchSwitches(
        sideload_locked=False, factory_plugin_enabled=None, hooks_locked=False,
    ))
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    proposal = first_proposal(item=item, pick=FactoryStartPick(model=None, effort=None, ultracode=False), images=())
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id=ASK, kind="next_agent", summary="Start work", answerable_in=["inbox"], work_item_id=item.id,
                proposal=proposal),
        user_id=OWNER, project_id=store.project_id, source="sidecar",
    )
    record_go(db_uri=store.db_uri, ask_id=ASK, pick=GO_PICK,
              start_line=proposal.start_line_heads["claude_code"] + "\n\nUser note: keep the retry count.\n",
              go_by="click")
    session_id = str(uuid4())
    answer = await check(client, session_id=session_id)
    assert answer.status_code == 200, answer.text
    assert answer.json()["start_line_without_plugin"] != answer.json()["start_line"]
    agent = Agent(session_id=session_id, launch_seq=answer.json()["launch_seq"], conversation=str(uuid4()))
    await register(client, agent=agent, seq=agent.launch_seq, trust_folders=[WORKING])
    waits_on_trust(store, session_id=session_id, seq=agent.launch_seq)
    return agent, answer.json()


async def test_start_again_and_the_restore_after_it_answer_the_gos_line_without_cowork_skills(store, monkeypatch):
    """The go stores the start line it answered for an agent that runs without Cowork's skills, and every relaunch
    that sends the go's start line answers that one beside it, so desktop main sends it when the agent runs without
    them, as at the go."""
    async with _client() as client:
        agent, go_answer = await proposal_go(client, store, monkeypatch)
        with read_transaction(db_uri=store.db_uri) as db:
            assert db.get(AskRow, ASK).go_start_line_without_plugin == go_answer["start_line_without_plugin"]
        await exited(client=client, agent=agent, quitting=True, exit_code=None, pid=PID)
        again = await relaunch(client=client, session_id=agent.session_id, intent="start_again", seq=agent.launch_seq)
        assert again.status_code == 200, again.text
        assert (again.json()["start_line"], again.json()["start_line_without_plugin"]) == (
            go_answer["start_line"], go_answer["start_line_without_plugin"],
        )
        fresh = Agent(session_id=agent.session_id, launch_seq=again.json()["launch_seq"], conversation=str(uuid4()))
        await register(client, agent=fresh, seq=fresh.launch_seq, trust_folders=[WORKING], pid=PID + 1)
        await exited(client=client, agent=fresh, quitting=True, exit_code=None, pid=PID + 1)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=fresh.launch_seq)
    assert restored.status_code == 200, restored.text
    assert (restored.json()["start_line"], restored.json()["start_line_without_plugin"]) == (
        go_answer["start_line"], go_answer["start_line_without_plugin"],
    )


@pytest.mark.parametrize(("waiting", "status"), [
    # The process may still reach Claude Code and run the line itself.
    (False, 409),
    # The row says the process waits at the prompt, where desktop main stops it before the next start.
    (True, 200),
])
async def test_start_again_on_a_live_process_waits_until_its_row_reads_waiting_on_trust(store, waiting, status):
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING])
        if waiting:
            waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
        assert agent_row(store, agent.session_id).owes_start_line is True
        again = await relaunch(client=client, session_id=agent.session_id, intent="start_again", seq=agent.launch_seq)
    assert again.status_code == status, again.text
    if not waiting:
        assert again.json()["detail"] == "not_startable_again"


@pytest.mark.parametrize("intent", ["start_again", "restore"])
async def test_a_relaunch_sends_the_line_on_an_agent_whose_session_record_is_gone(store, intent):
    """No process since the go reached Claude Code, so no conversation of the agent holds a turn, though no record
    says so: Start again, and the restore at the next start, send the go's line on a fresh conversation."""
    async with _client() as client:
        agent, start_line = await go(client, store, trust_folders=[WORKING])
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
        await exited(client=client, agent=agent, quitting=True, exit_code=None, pid=PID)
        with write_transaction(db_uri=store.db_uri) as db:
            db.connection().exec_driver_sql(
                "DELETE FROM factory_session_records WHERE session_id = ?", (agent.session_id,),
            )
        again = await relaunch(client=client, session_id=agent.session_id, intent=intent, seq=agent.launch_seq)
    assert again.status_code == 200, again.text
    assert (again.json()["start_line"], again.json()["conversation_empty"]) == (start_line, True)


def _reader_folders(store, session_id: str) -> None:
    """The folders Cowork made for a reader in the Project's two repositories, ``app`` its working folder."""
    with write_transaction(db_uri=store.db_uri) as db:
        for position, (resource, path) in enumerate((("app", "/work/app"), ("web", "/work/web"))):
            db.add(FactoryWorktree(
                owner_user_id=OWNER, session_id=session_id, project_id=store.project_id, position=position,
                kind="worktree", resource_id=resource, source_path=None, path=path, commit=None,
                created_at=datetime.now(UTC),
            ))


def _project_repositories(tmp_path, add_work_item_project_resources) -> None:
    for name in ("app", "web"):
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}",
            local_path=str(make_repository(tmp_path, name)), default_branch="staging",
        ))


def _trust(store, *, resource: str, trusted: bool) -> None:
    save_claude_trust(db_uri=store.db_uri, project_id=UUID(store.project_id), write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=resource, trusted=trusted),
    ]))


async def test_a_readers_relaunch_brings_back_a_repository_the_project_trusts_again_and_names_each_resource(
    store, tmp_path, add_work_item_project_resources,
):
    """The go left the declined repository's worktree off its spawn, so the tab never named it. The relaunch reads the
    reader's own folders, so the worktree comes back once the Project trusts its repository, and the answer names
    each folder's repository, so desktop main matches it with the Project's trust answers without a tab."""
    _project_repositories(tmp_path, add_work_item_project_resources)
    _trust(store, resource="web", trusted=False)
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING], extra_dirs=[])
        _reader_folders(store, agent.session_id)
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True, exit_code=None, pid=PID)
        declined = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert declined.status_code == 200, declined.text
        assert (declined.json()["extra_dirs"], declined.json()["worktree_resources"]) == (
            [], [{"path": "/work/app", "resource_id": "app"}],
        )
        back = Agent(session_id=agent.session_id, launch_seq=declined.json()["launch_seq"],
                     conversation=agent.conversation)
        await register(client, agent=back, seq=back.launch_seq, trust_folders=[WORKING], pid=PID + 1, extra_dirs=[])
        await exited(client=client, agent=back, quitting=True, exit_code=None, pid=PID + 1)
        _trust(store, resource="web", trusted=True)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=back.launch_seq)
    assert restored.status_code == 200, restored.text
    assert (restored.json()["extra_dirs"], restored.json()["worktree_resources"]) == (
        ["/work/web"], [{"path": "/work/app", "resource_id": "app"}, {"path": "/work/web", "resource_id": "web"}],
    )


async def test_a_readers_reopen_after_end_agent_names_the_folders_its_release_removed(
    store, tmp_path, add_work_item_project_resources,
):
    """End agent's release removed the reader's folders. Desktop main reads the reopen's answer first, then its
    restore route brings back each missing folder (``worktrees.restore_worktrees``), so the answer still names
    them."""
    _project_repositories(tmp_path, add_work_item_project_resources)
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING])
        _reader_folders(store, agent.session_id)
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        await exited(client=client, agent=agent, quitting=False, exit_code=129, pid=PID)
        with write_transaction(db_uri=store.db_uri) as db:
            for row in db.exec(select(FactoryWorktree).where(FactoryWorktree.session_id == agent.session_id)):
                row.removed_at = datetime.now(UTC)
        reopened = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
    assert reopened.status_code == 200, reopened.text
    assert (reopened.json()["cwd"], reopened.json()["extra_dirs"]) == ("/work/app", ["/work/web"])
    assert [entry["resource_id"] for entry in reopened.json()["worktree_resources"]] == ["app", "web"]


async def test_a_codex_readers_restore_names_the_folder_repository_add_gave_it(store):
    """``repository_add`` gave the reader a worktree in a second repository during its run, which its spawn never
    named, and its restore names it."""
    from tests.factory.test_codex_tab import codex_launched

    async with _client() as client:
        session_id, seq = await codex_launched(client, store)
        with write_transaction(db_uri=store.db_uri) as db:
            for position, (resource, path) in enumerate((("app", "/work/wt"), ("web", "/work/web"))):
                db.add(FactoryWorktree(
                    owner_user_id=OWNER, session_id=session_id, project_id=store.project_id, position=position,
                    kind="worktree", resource_id=resource, source_path=None, path=path, commit=None,
                    created_at=datetime.now(UTC),
                ))
        await exited(client=client, agent=Agent(session_id, seq, CONVERSATION), quitting=True, exit_code=None,
                     pid=CODEX_PID)
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
    assert restored.status_code == 200, restored.text
    assert (restored.json()["cwd"], restored.json()["extra_dirs"]) == ("/work/wt", ["/work/web"])


async def test_a_spawn_keeps_only_the_folders_to_trust_that_it_starts_in_and_still_registers(store, caplog):
    """A repository's folder outside the spawn's own, and a folder marked working that is not its working folder,
    are logged and left off the row, which keeps the rest in order. The Project's extra folders follow the
    worktrees on the ``--add-dir`` line and are in neither ``cwd`` nor ``extra_dirs``."""
    web = {**WORKING, "target": "web", "name": "web", "folder": "/work/web", "working": False}
    elsewhere = {**web, "target": "docs", "name": "docs", "folder": "/work/docs"}
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[
            WORKING, elsewhere, {**web, "working": True}, web, SHARED,
        ])
    assert tab(store, agent.session_id).trust_folders == [
        {**WORKING, "library": False}, {**web, "library": False}, {**SHARED, "library": False},
    ]
    (record,) = [record for record in caplog.records
                 if getattr(record, "event", None) == "factory_spawn_trust_folders_dropped"]
    assert (record.session_id, record.folders) == (agent.session_id, ["docs", "web"])


async def test_an_agents_relaunch_leaves_out_its_own_worktree_of_a_repository_the_project_declines(
    store, tmp_path, add_work_item_project_resources,
):
    """An agent that leases no branch folder starts in the folders Cowork made for it, and a relaunch reads them from
    its spawn, less those of a declined repository."""
    for name in ("app", "web"):
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}",
            local_path=str(make_repository(tmp_path, name)), default_branch="staging",
        ))
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING])
        with write_transaction(db_uri=store.db_uri) as db:
            for position, (resource, path) in enumerate((("app", "/work/app"), ("web", "/work/web"))):
                db.add(FactoryWorktree(
                    owner_user_id=OWNER, session_id=agent.session_id, project_id=store.project_id, position=position,
                    kind="worktree", resource_id=resource, source_path=None, path=path, commit=None,
                    created_at=datetime.now(UTC),
                ))
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True, exit_code=None, pid=PID)
        kept = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert kept.status_code == 200, kept.text
        assert kept.json()["extra_dirs"] == ["/work/web"]
        back = Agent(session_id=agent.session_id, launch_seq=kept.json()["launch_seq"], conversation=agent.conversation)
        await register(client, agent=back, seq=back.launch_seq, trust_folders=[WORKING], pid=PID + 1)
        await exited(client=client, agent=back, quitting=True, exit_code=None, pid=PID + 1)
        save_claude_trust(db_uri=store.db_uri, project_id=UUID(store.project_id), write=ClaudeTrustWrite(answers=[
            ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=target, trusted=False)
            for target in ("app", "web")
        ]))
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=back.launch_seq)
    assert restored.status_code == 200, restored.text
    # The working folder stays, though the Project declines its repository too.
    assert (restored.json()["cwd"], restored.json()["extra_dirs"]) == ("/work/app", [])


async def test_a_restore_that_waits_on_trust_after_the_agent_ran_owes_no_start_line(store):
    """Its conversation holds the start line's turn, so desktop main resumes it after the kept stop."""
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING])
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True, exit_code=None, pid=PID)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
        back = Agent(session_id=agent.session_id, launch_seq=restored.json()["launch_seq"], conversation=agent.conversation)
        await register(client, agent=back, seq=back.launch_seq, trust_folders=[WORKING], pid=PID + 1)
        waits_on_trust(store, session_id=agent.session_id, seq=back.launch_seq, pid=PID + 1)
        row = agent_row(store, agent.session_id)
        assert (row.state, row.owes_start_line) == ("waiting_on_trust", False)
        await exited(client=client, agent=back, quitting=True, exit_code=None, pid=PID + 1)
        refused = await relaunch(client=client, session_id=agent.session_id, intent="start_again", seq=back.launch_seq)
        assert (refused.status_code, refused.json()["detail"]) == (409, "not_startable_again")
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=back.launch_seq)
    assert resumed.status_code == 200, resumed.text
    assert (resumed.json()["start_line"], resumed.json()["harness_session_id"]) == (None, agent.conversation)


async def test_a_reopen_after_end_agent_owes_no_start_line_through_the_restores_after_it(store):
    """A reopen starts the agent on its own conversation, so neither it nor a restore of it owes the go's line, even
    when no process of the agent reached Claude Code."""
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING])
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
        ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        await exited(client=client, agent=agent, quitting=False, exit_code=129, pid=PID)
        reopened = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
        assert reopened.status_code == 200, reopened.text
        back = Agent(session_id=agent.session_id, launch_seq=reopened.json()["launch_seq"], conversation=agent.conversation)
        await register(client, agent=back, seq=back.launch_seq, trust_folders=[WORKING], pid=PID + 1)
        assert agent_row(store, agent.session_id).owes_start_line is False
        await exited(client=client, agent=back, quitting=True, exit_code=None, pid=PID + 1)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=back.launch_seq)
    assert restored.status_code == 200, restored.text
    assert agent_row(store, agent.session_id).owes_start_line is False


def test_a_folder_of_no_project_keeps_the_name_desktop_main_sent(store):
    folder = ClaudeTrustWaitFolder.model_validate(HASHED)
    inside = ClaudeTrustWaitFolder.model_validate(INSIDE)
    with read_transaction(db_uri=store.db_uri) as db:
        for project_id in (None, "not-a-project-id", str(uuid4())):
            named = named_wait_folders(session=db, project_id=project_id, folders=[folder, inside])
            # No Project's trust question answers either folder, and a folder inside a checkout keeps the checkout's
            # path and names its last part.
            assert named == [
                folder.model_copy(update={"answerable": False}), inside.model_copy(update={"inside_name": "sync-app"}),
            ], project_id


#: An extra folder inside a repository's checkout, which gets no lasting trust, as desktop main names it.
INSIDE = {"kind": "extra_folder", "target": "/code/sync-app/docs", "name": "docs", "folder": "/code/sync-app/docs",
          "working": False, "answerable": False, "inside": "/code/sync-app"}


@pytest.mark.parametrize(("held", "shown"), [
    # The Project's repository whose folder is the checkout gives the line its name.
    (True, "Sync app"),
    # With no such repository, the checkout's last part.
    (False, "sync-app"),
])
async def test_a_folder_inside_a_repository_names_the_projects_repository_it_sits_inside(
    store, tmp_path, add_work_item_project_resources, held, shown,
):
    checkout = make_repository(tmp_path, "sync-app")
    if held:
        add_work_item_project_resources(RepositoryResource(
            id="sync-app", name="Sync app", source_url="https://github.com/example/sync-app",
            local_path=str(checkout), default_branch="staging",
        ))
    sent = {**INSIDE, "target": str(checkout / "docs"), "folder": str(checkout / "docs"), "inside": str(checkout)}
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[sent])
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
    assert trust_events(store, session_id=agent.session_id) == [
        {"prompt": "workspace_trust", "trust_folder": {**sent, "library": False, "inside_name": shown}},
    ]
    assert snapshot_row(store, agent.session_id)["line_args"]["trust_folder"] == {
        **sent, "library": False, "inside_name": shown,
    }
    # The tab keeps the checkout desktop main sent.
    assert tab(store, agent.session_id).trust_folders == [{**sent, "library": False}]


def _wait_read(project_id: str, session_id: str) -> str:
    return FACTORY_PROJECT_CLAUDE_TRUST_PATH.format(project_id=project_id) + f"?session_id={session_id}"


def _waiting(target: str, folder: str, *, answerable: bool = True) -> dict:
    return {"kind": "repository", "target": target, "name": target, "folder": folder, "working": False,
            "answerable": answerable}


async def test_the_trust_read_for_a_waiting_agent_lists_only_the_folders_it_waits_on_in_its_order(
    store, tmp_path, add_work_item_project_resources,
):
    checkouts = {name: make_repository(tmp_path, name) for name in ("api", "web", "docs")}
    add_work_item_project_resources(*(RepositoryResource(
        id=name, name=f"mindsdb/{name}", source_url=f"https://github.com/example/{name}", local_path=str(checkout),
        default_branch="staging",
    ) for name, checkout in checkouts.items()))
    save_claude_trust(db_uri=store.db_uri, project_id=UUID(store.project_id), write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target="docs", trusted=False),
    ]))
    async with _client() as client:
        agent, _ = await go(client, store, cwd="/wt/web", extra_dirs=["/wt/docs", "/wt/gone", "/wt/api"],
                            trust_folders=[
            {**_waiting("web", "/wt/web"), "working": True},
            # A folder only the agent's terminal answers, and one the Project no longer holds, are left out.
            _waiting("docs", "/wt/docs", answerable=False),
            _waiting("gone", "/wt/gone"),
            _waiting("api", "/wt/api"),
            # A target matches on its kind as well: no extra folder of the Project is named "docs".
            {**_waiting("docs", "/wt/docs"), "kind": "extra_folder"},
        ])
        whole = await client.get(FACTORY_PROJECT_CLAUDE_TRUST_PATH.format(project_id=store.project_id), headers=BEARER)
        waited = await client.get(_wait_read(store.project_id, agent.session_id), headers=BEARER)
    assert whole.status_code == waited.status_code == 200, (whole.text, waited.text)
    assert [target["target"] for target in whole.json()["targets"]] == ["api", "web", "docs"]
    by_target = {target["target"]: target for target in whole.json()["targets"]}
    assert waited.json() == {**whole.json(), "targets": [{**by_target["web"], "working": True}, by_target["api"]]}


async def test_the_trust_read_refuses_a_session_of_another_project_or_with_no_tab_on_its_newest_launch(
    store, add_factory_project,
):
    other = add_factory_project(name="beta")

    async def refused(project_id: str, session_id: str) -> None:
        read = await client.get(_wait_read(project_id, session_id), headers=BEARER)
        assert (read.status_code, read.json()["detail"]) == (404, CLAUDE_TRUST_SESSION_UNKNOWN), session_id

    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING])
        assert (await client.get(_wait_read(store.project_id, agent.session_id), headers=BEARER)).status_code == 200
        await refused(other, agent.session_id)
        await refused(store.project_id, str(uuid4()))
        # A go whose process never spawned has no tab.
        unspawned = str(uuid4())
        recorded_go(store, ask_id="unspawned")
        assert (await check(client, session_id=unspawned, ask_id="unspawned")).status_code == 200
        await refused(store.project_id, unspawned)
        # Start again's launch, before its spawn: the tab names the launch before it.
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
        await exited(client=client, agent=agent, quitting=True, exit_code=None, pid=PID)
        again = await relaunch(client=client, session_id=agent.session_id, intent="start_again", seq=agent.launch_seq)
        assert again.status_code == 200, again.text
        await refused(store.project_id, agent.session_id)


async def test_start_again_is_refused_after_end_agent_on_a_waiting_go(store):
    async with _client() as client:
        agent, _ = await go(client, store, trust_folders=[WORKING])
        waits_on_trust(store, session_id=agent.session_id, seq=agent.launch_seq)
        ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        await exited(client=client, agent=agent, quitting=False, exit_code=129, pid=PID)
        refused = await relaunch(client=client, session_id=agent.session_id, intent="start_again", seq=agent.launch_seq)
    assert (refused.status_code, refused.json()["detail"]) == (409, "not_startable_again")


# A writer whose go prepared a branch folder in each of the Project's two repositories.

def _add_repositories(add_work_item_project_resources, tmp_path, *names: str) -> None:
    for name in names:
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}",
            local_path=str(make_repository(tmp_path, name)), default_branch="staging",
        ))


@pytest.fixture
def repositories(body, factory_home, tmp_path, add_work_item_project_resources):
    _add_repositories(add_work_item_project_resources, tmp_path, "api", "web")


async def _writer(client, body, home, *, pick: dict = PICK,
                  resources: tuple[str, ...] = ("api", "web")) -> tuple[str, int, list[dict]]:
    """A Build agent's go and its branch folders, one in each of ``resources``, before its spawn."""
    item, _ = await _start_item(client, body, "feature")
    await _gate(client, item)
    card = _only_card(home)
    assert (await _branch_start(client, card, pick=pick)).status_code == 200
    if pick.get("harness") == "codex_tab":
        session_id, seq = await codex_go(client, card.ask_id)
    else:
        session_id = await _launch(client, card.ask_id, confirm=False)
        with read_transaction(db_uri=home.db_uri) as db:
            seq = last_launch_state_in_transaction(session=db, session_id=session_id)[0].seq
    prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": card.work_item_id, "flow_agent": card.proposal.flow_agent, "ask_id": card.ask_id,
        "opened_seq": card.opened_seq, "session_id": session_id, "expected_holder_session_id": None, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    folders = prepared.json()["worktrees"]
    assert [entry["resource_id"] for entry in folders] == list(resources)
    return session_id, seq, folders


async def _writer_spawn(client, session_id: str, seq: int, folders: list[dict], *, extra: list[str]):
    return await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json={
        "harness_session_id": CONVERSATION, "pid": PID, "cwd": folders[0]["path"],
        "worktree": folders[0]["worktree_id"], "extra_dirs": extra, "resume_effort": None, "permission_pick": None,
        "cowork_tools": "flags",
    })


def decline(home, body, *, resource: str, trusted: bool = False) -> None:
    save_claude_trust(db_uri=home.db_uri, project_id=UUID(body["project_id"]), write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=resource, trusted=trusted),
    ]))



async def test_a_writers_go_and_relaunch_leave_out_a_declined_repositorys_worktree_and_their_spawns_register(
    api, body, factory_home, repositories,
):
    async with api as client:
        session_id, seq, folders = await _writer(client, body, factory_home)
        decline(factory_home, body, resource="web")
        # The go's spawn leaves the declined repository's worktree off, as desktop main does.
        assert (await _writer_spawn(client, session_id, seq, folders, extra=[])).status_code == 204
        await exited(client=client, agent=Agent(session_id, seq, CONVERSATION), quitting=False, exit_code=1, pid=PID)
        resumed = await relaunch(client=client, session_id=session_id, intent="resume", seq=seq)
        assert resumed.status_code == 200, resumed.text
        assert (resumed.json()["cwd"], resumed.json()["extra_dirs"]) == (folders[0]["path"], [])
        assert resumed.json()["claude_trust"]["declined_resources"] == ["web"]
        relaunched = resumed.json()["launch_seq"]
        assert (await _writer_spawn(client, session_id, relaunched, folders, extra=[])).status_code == 204

        # Trusted again, the repository's worktree comes back on the next relaunch, whose spawn registers with it.
        decline(factory_home, body, resource="web", trusted=True)
        await exited(client=client, agent=Agent(session_id, relaunched, CONVERSATION), quitting=True, exit_code=None,
                     pid=PID)
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=relaunched)
        assert restored.status_code == 200, restored.text
        assert restored.json()["extra_dirs"] == [folders[1]["path"]]
        spawned = await _writer_spawn(client, session_id, restored.json()["launch_seq"], folders,
                                      extra=[folders[1]["path"]])
    assert spawned.status_code == 204, spawned.text


@pytest.mark.parametrize(("extra", "registers"), [
    # Desktop main read the answers before a decline the person saved since, so it still names the worktree.
    (lambda folders: [folders[1]["path"]], True),
    # It read them before a trust saved since, so it leaves the worktree out.
    (lambda folders: [], True),
    # A folder the session holds no lease on is never passed.
    (lambda folders: [folders[1]["path"], "/tmp/elsewhere"], False),
    # The working folder is never passed as another folder, and no folder twice.
    (lambda folders: [folders[0]["path"]], False),
    (lambda folders: [folders[1]["path"], folders[1]["path"]], False),
])
async def test_a_claude_code_writers_spawn_may_leave_out_a_leased_worktree_and_names_no_other_folder(
    api, body, factory_home, repositories, extra, registers,
):
    async with api as client:
        session_id, seq, folders = await _writer(client, body, factory_home)
        decline(factory_home, body, resource="web")
        spawned = await _writer_spawn(client, session_id, seq, folders, extra=extra(folders))
    if registers:
        assert spawned.status_code == 204, spawned.text
    else:
        assert (spawned.status_code, spawned.json()["detail"]) == (404, "launch_ended")


@pytest.mark.parametrize(("extra", "registers"), [
    (lambda folders: [folders[1]["path"], folders[2]["path"]], True),
    (lambda folders: [folders[2]["path"]], True),
    # The leased folders keep their order, so Claude Code's trust prompt and the relaunch name them as the go did.
    (lambda folders: [folders[2]["path"], folders[1]["path"]], False),
])
async def test_a_claude_code_writers_spawn_keeps_its_leased_worktrees_in_their_order(
    api, body, factory_home, tmp_path, add_work_item_project_resources, extra, registers,
):
    _add_repositories(add_work_item_project_resources, tmp_path, "api", "web", "docs")
    async with api as client:
        session_id, seq, folders = await _writer(client, body, factory_home, resources=("api", "web", "docs"))
        spawned = await _writer_spawn(client, session_id, seq, folders, extra=extra(folders))
    if registers:
        assert spawned.status_code == 204, spawned.text
    else:
        assert (spawned.status_code, spawned.json()["detail"]) == (404, "launch_ended")


async def test_a_codex_writers_spawn_still_names_every_leased_folder(api, body, factory_home, repositories):
    async with api as client:
        session_id, seq, folders = await _writer(client, body, factory_home, pick=CODEX)
        decline(factory_home, body, resource="web")
        short = await _writer_spawn(client, session_id, seq, folders, extra=[])
        assert (short.status_code, short.json()["detail"]) == (404, "launch_ended")
        whole = await _writer_spawn(client, session_id, seq, folders, extra=[folders[1]["path"]])
    assert whole.status_code == 204, whole.text


async def test_a_declined_working_repository_keeps_the_working_folder(api, body, factory_home, repositories):
    async with api as client:
        session_id, seq, folders = await _writer(client, body, factory_home)
        decline(factory_home, body, resource="api")
        assert (await _writer_spawn(client, session_id, seq, folders, extra=[folders[1]["path"]])).status_code == 204
        await exited(client=client, agent=Agent(session_id, seq, CONVERSATION), quitting=True, exit_code=None,
                     pid=PID)
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
        assert restored.status_code == 200, restored.text
        assert (restored.json()["cwd"], restored.json()["extra_dirs"]) == (folders[0]["path"], [folders[1]["path"]])
        spawned = await _writer_spawn(client, session_id, restored.json()["launch_seq"], folders,
                                      extra=[folders[1]["path"]])
    assert spawned.status_code == 204, spawned.text


async def test_a_codex_writers_relaunch_keeps_every_worktree_whatever_the_projects_claude_code_answers(
    api, body, factory_home, repositories,
):
    async with api as client:
        session_id, seq, folders = await _writer(client, body, factory_home, pick=CODEX)
        decline(factory_home, body, resource="web")
        await codex_registers(client, session_id, seq, cwd=folders[0]["path"], worktree=folders[0]["worktree_id"],
                              extra_dirs=[folders[1]["path"]])
        await exited(client=client, agent=Agent(session_id, seq, CONVERSATION), quitting=True, exit_code=None,
                     pid=CODEX_PID)
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
    assert restored.status_code == 200, restored.text
    assert (restored.json()["extra_dirs"], restored.json()["claude_trust"]["declined_resources"]) == (
        [folders[1]["path"]], [],
    )


async def test_a_codex_writers_relaunch_names_the_folder_repository_add_gave_it_and_its_spawn_registers(
    api, body, factory_home, tmp_path, add_work_item_project_resources, repositories,
):
    """``repository_add`` leases the writer a branch folder in a third repository during its run, which no spawn named
    yet. The relaunch reads the writer's leases, so its spawn, which must name every leased folder, registers."""
    async with api as client:
        session_id, seq, folders = await _writer(client, body, factory_home, pick=CODEX)
        await codex_registers(client, session_id, seq, cwd=folders[0]["path"], worktree=folders[0]["worktree_id"],
                              extra_dirs=[folders[1]["path"]])
        _add_repositories(add_work_item_project_resources, tmp_path, "docs")
        scope = SessionScope(db_uri=factory_home.db_uri, user_id=OWNER, project_id=body["project_id"],
                             work_item_id=None, harness="codex_tab", flow_agent="build", launch_mode=None,
                             launch_seq=seq)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            work_item_id = db.get(FactoryHostedTab, session_id).work_item_id
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=work_item_id)
        target = repository_asks._check(session_id=session_id, scope=scope, item=item, repository="docs",
                                        reason="The docs site documents the retry setting.")
        added = repository_asks._add(session_id=session_id, scope=scope, target=target, ask_id="allowed")
        await exited(client=client, agent=Agent(session_id, seq, CONVERSATION), quitting=True, exit_code=None,
                     pid=CODEX_PID)
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
        assert restored.status_code == 200, restored.text
        assert restored.json()["extra_dirs"] == [folders[1]["path"], added.folder.worktree.path]
        await codex_registers(client, session_id, restored.json()["launch_seq"], cwd=folders[0]["path"],
                              worktree=folders[0]["worktree_id"], extra_dirs=restored.json()["extra_dirs"])
