"""Claude Code's ``disableSideloadFlags`` through the real app: the go check's and the relaunch's
``sideload_locked``, desktop main's read before a launch, and the Agents row of an agent whose launch gave it
none of Cowork's tools. Also ``hooks_locked``, which the same two answers carry from the same managed settings."""

from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest
from pydantic import JsonValue

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.project_models import RepositoryResource
from cowork.factory import events as ev
from cowork.factory.contract import HOSTED_TAB_PATH, SIDELOAD_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.go_records import GoPick, record_go
from cowork.factory.models import FactorySessionRow
from cowork.factory.otlp_observations import Observation
from cowork.factory.otlp_store import ingest_logs
from cowork.factory.session_rows import finish_managed_hook_gap
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_codex_tab import CODEX_PICK, codex_check, codex_spawn, exit_tab
from tests.factory.test_hosted_tab_relaunch import Agent, exited, relaunch, seq_headers, spawn_body, started
from tests.factory.test_launch_go import (  # noqa: F401
    BEARER, DESKTOP, OWNER, PICK, START_LINE, WINDOW, Store, _client, check, open_next_agent, recorded_go, store,
)

PID = 4242


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The read route and the relaunch act for the signed-in account."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


def report_managed_settings(*, store: Store, agent: Agent, launch_seq: int, switches: dict[str, JsonValue]) -> None:
    """Claude Code's ``managed_settings_resolved`` export for the agent's launch, through the receiver's store."""
    capability = CapabilityRecord("telemetry", agent.session_id, SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=store.work_item_id,
        harness="claude_code", flow_agent="start_work", launch_mode="own_login", launch_seq=launch_seq,
    ))
    ingest_logs(capability=capability, observations=[Observation(
        kind="managed_settings_resolved", at=datetime.now(UTC), attributes=switches, settings_sequence=1,
    )])


async def spawn(*, client: httpx.AsyncClient, agent: Agent, seq: int, cowork_tools: str, pid: int = PID) -> None:
    put = await client.put(HOSTED_TAB_PATH.format(session_id=agent.session_id), headers=seq_headers(seq=seq),
                           json={**spawn_body(agent=agent, pid=pid), "cowork_tools": cowork_tools})
    assert put.status_code == 204, put.text


async def launch(*, client: httpx.AsyncClient, store: Store, cowork_tools: str) -> Agent:
    """A Start work agent on the store's work item, its process registered with ``cowork_tools``."""
    recorded_go(store)
    session_id = str(uuid4())
    answer = await check(client, session_id=session_id)
    assert answer.status_code == 200, answer.text
    agent = Agent(session_id=session_id, launch_seq=answer.json()["launch_seq"], conversation=str(uuid4()))
    await spawn(client=client, agent=agent, seq=agent.launch_seq, cowork_tools=cowork_tools)
    return agent


def agent_row(*, store: Store, agent: Agent) -> dict:
    """The agent's row as the snapshot the desktop's Agents list reads serializes it."""
    state = read_factory_state(db_uri=store.db_uri).model_dump(mode="json")
    (row,) = [row for row in state["sessions"] if row["session_id"] == agent.session_id]
    return row


def tools_events(*, store: Store, agent: Agent) -> list:
    return [row for row in events_after(db_uri=store.db_uri, after=0)
            if row.session_id == agent.session_id and row.kind == "adapter.degraded"
            and row.data.get("reason") == "sideload_flags"]


async def test_the_go_check_and_the_relaunch_answer_the_users_sideload_lock(store):
    async with _client() as client:
        agent = await launch(client=client, store=store, cowork_tools="flags")
        report_managed_settings(store=store, agent=agent, launch_seq=agent.launch_seq,
                                switches={"disableSideloadFlags": True})

        # The relaunch reads the lock when it writes.
        await exited(client=client, agent=agent, quitting=True)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
        assert restored.json()["sideload_locked"] is True

        # So does the go check of another agent the user starts.
        other = create_work_item(
            db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
            item=WorkItemCreate(title="Document the sync job"),
        )
        open_next_agent(store, ask_id="next-docs", work_item_id=other.id)
        record_go(db_uri=store.db_uri, ask_id="next-docs", pick=PICK, start_line=START_LINE, go_by="click")
        answer = await check(client, session_id=str(uuid4()), ask_id="next-docs")
        assert answer.status_code == 200, answer.text
        assert answer.json()["sideload_locked"] is True

        # A later snapshot that turns the switch off unlocks the next relaunch.
        second = restored.json()["launch_seq"]
        await spawn(client=client, agent=agent, seq=second, cowork_tools="local_entry", pid=PID + 1)
        report_managed_settings(store=store, agent=agent, launch_seq=second, switches={"disableSideloadFlags": False})
        await exited(client=client, agent=agent, quitting=True, seq=second, pid=PID + 1)
        again = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=second)
        assert again.status_code == 200, again.text
        assert again.json()["sideload_locked"] is False


def _second_go(*, store: Store, ask_id: str, pick: GoPick = PICK) -> None:
    """A recorded go on a work item of its own."""
    item = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
                            item=WorkItemCreate(title="Document the sync job"))
    open_next_agent(store, ask_id=ask_id, work_item_id=item.id)
    record_go(db_uri=store.db_uri, ask_id=ask_id, pick=pick, start_line=START_LINE, go_by="click")


@pytest.mark.parametrize("switches", [
    {"disableAllHooks": True}, {"allowManagedHooksOnly": "true"}, {"strictPluginOnlyCustomization": ["hooks"]},
], ids=lambda switches: next(iter(switches)))
async def test_the_go_check_and_the_relaunch_answer_whether_managed_settings_stop_the_launchs_hooks(store, switches):
    async with _client() as client:
        agent = await launch(client=client, store=store, cowork_tools="flags")
        report_managed_settings(store=store, agent=agent, launch_seq=agent.launch_seq, switches=switches)
        await exited(client=client, agent=agent, quitting=True)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
        assert (restored.json()["hooks_locked"], restored.json()["sideload_locked"]) == (True, False)

        _second_go(store=store, ask_id="next-docs")
        answer = await check(client, session_id=str(uuid4()), ask_id="next-docs")
        assert answer.status_code == 200, answer.text
        assert (answer.json()["hooks_locked"], answer.json()["sideload_locked"]) == (True, False)
        # The read before a launch says nothing of hooks.
        sideload = await client.get(SIDELOAD_PATH, headers=DESKTOP)
        assert sideload.json() == {"sideload_locked": False, "project_folder": False}

        # A later snapshot without the lock lets the next relaunch pass its hooks again.
        second = restored.json()["launch_seq"]
        await spawn(client=client, agent=agent, seq=second, cowork_tools="flags", pid=PID + 1)
        report_managed_settings(store=store, agent=agent, launch_seq=second, switches={"disableSideloadFlags": True})
        await exited(client=client, agent=agent, quitting=True, seq=second, pid=PID + 1)
        again = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=second)
        assert again.status_code == 200, again.text
        assert (again.json()["hooks_locked"], again.json()["sideload_locked"]) == (False, True)


async def test_a_codex_agents_answers_never_carry_claude_codes_hooks_lock(store):
    async with _client() as client:
        claude = await launch(client=client, store=store, cowork_tools="flags")
        report_managed_settings(store=store, agent=claude, launch_seq=claude.launch_seq, switches={"disableAllHooks": True})

        _second_go(store=store, ask_id="next-codex", pick=CODEX_PICK)
        session_id = str(uuid4())
        answer = await codex_check(client, session_id=session_id, ask_id="next-codex")
        assert answer.status_code == 200, answer.text
        assert (answer.json()["harness"], answer.json()["hooks_locked"]) == ("codex_tab", False)

        seq = answer.json()["launch_seq"]
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json=codex_spawn())
        assert put.status_code == 204, put.text
        await exit_tab(client, session_id=session_id, seq=seq, quitting=True, exit_code=None)
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
        assert restored.status_code == 200, restored.text
        assert (restored.json()["harness"], restored.json()["hooks_locked"]) == ("codex_tab", False)


def _move_project(*, factory_home, path) -> None:
    """Point the Project's own folder at ``path``, as its settings do."""
    connection = factory_home.connect()
    connection.execute("UPDATE projects SET path = ?", (str(path),))
    connection.commit()
    connection.close()


async def test_the_sideload_read_answers_the_lock_and_whether_the_projects_agents_work_in_its_folder(
    store, factory_home, tmp_path, add_work_item_project_resources,
):
    async with _client() as client:
        async def read(**params) -> dict:
            response = await client.get(SIDELOAD_PATH, headers=DESKTOP, params=params)
            assert response.status_code == 200, response.text
            return response.json()

        assert await read() == {"sideload_locked": False, "project_folder": False}
        # The Project's own folder sits in Cowork's home, where no agent works, so its agents get private folders.
        assert await read(project_id=store.project_id) == {"sideload_locked": False, "project_folder": False}
        outside = tmp_path / "outside" / "alpha"
        outside.mkdir(parents=True)
        _move_project(factory_home=factory_home, path=outside)
        assert await read(project_id=store.project_id) == {"sideload_locked": False, "project_folder": True}
        # Without project_id the answer names no folder.
        assert (await read())["project_folder"] is False

        agent = await launch(client=client, store=store, cowork_tools="flags")
        report_managed_settings(store=store, agent=agent, launch_seq=agent.launch_seq,
                                switches={"disableSideloadFlags": True})
        assert await read(project_id=store.project_id) == {"sideload_locked": True, "project_folder": True}

        # A repository with a remote gives the Project's agents worktrees.
        add_work_item_project_resources(RepositoryResource(
            id="api", name="api", source_url="https://github.com/example/api", default_branch="main",
        ))
        assert await read(project_id=store.project_id) == {"sideload_locked": True, "project_folder": False}

        for missing in (str(uuid4()), "not-a-project"):
            refused = await client.get(SIDELOAD_PATH, headers=DESKTOP, params={"project_id": missing})
            assert (refused.status_code, refused.json()) == (404, {"detail": "project_not_found"})


async def test_the_sideload_read_takes_the_launch_routes_callers_only(store, monkeypatch):
    async with _client() as client:
        for headers in (BEARER, WINDOW):
            refused = await client.get(SIDELOAD_PATH, headers=headers)
            assert (refused.status_code, refused.json()) == (403, {"detail": "app_secret_required"})
        assert (await client.get(SIDELOAD_PATH, headers={k: v for k, v in DESKTOP.items() if k != "Authorization"})
                ).status_code == 401
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
        signed_out = await client.get(SIDELOAD_PATH, headers=DESKTOP)
        assert (signed_out.status_code, signed_out.json()) == (401, {"detail": "signed_in_account_required"})


async def test_an_agent_without_coworks_tools_names_the_cause_and_hooks_keep_their_watch(store):
    async with _client() as client:
        agent = await launch(client=client, store=store, cowork_tools="none")
        row = agent_row(store=store, agent=agent)
        assert (row["state"], row["watch_level"], row["watch_cause"], row["tools_cause"]) == (
            "starting", "none", None, "sideload_flags",
        )
        (event,) = tools_events(store=store, agent=agent)
        assert (event.source, event.harness, event.work_item_id) == ("launcher", "claude_code", store.work_item_id)
        assert (event.data["reason"], event.data.get("watch_level"), event.data.get("gap")) == ("sideload_flags", None, None)
        # A repeat of the same spawn stores nothing new.
        await spawn(client=client, agent=agent, seq=agent.launch_seq, cowork_tools="none")
        assert len(tools_events(store=store, agent=agent)) == 1

    # Hooks still report: they set the watch, and the cause stays.
    started(store=store, agent=agent, work_item_id=store.work_item_id)
    row = agent_row(store=store, agent=agent)
    assert (row["state"], row["watch_level"], row["watch_cause"], row["tools_cause"]) == (
        "working", "full", None, "sideload_flags",
    )
    scope = dict(user_id=OWNER, project_id=store.project_id, session_id=agent.session_id,
                 work_item_id=store.work_item_id, harness="claude_code")
    append_event(db_uri=store.db_uri, event=ev.AdapterDegraded(
        **scope, source="agent_view", data=ev.AdapterDegradedData(reason="no_hooks", watch_level="agent_list"),
    ))
    row = agent_row(store=store, agent=agent)
    assert (row["watch_level"], row["watch_cause"], row["tools_cause"]) == ("agent_list", "no_hooks", "sideload_flags")
    # The first hook after a gap resets the watch fields alone.
    with write_transaction(db_uri=store.db_uri) as db:
        assert finish_managed_hook_gap(session=db, session_id=agent.session_id, until=datetime.now(UTC), recovered=True)
    row = agent_row(store=store, agent=agent)
    assert (row["watch_level"], row["watch_cause"], row["tools_cause"]) == ("full", None, "sideload_flags")


@pytest.mark.parametrize("cowork_tools", ["flags", "local_entry"])
async def test_an_agent_with_coworks_tools_names_no_cause(store, cowork_tools):
    async with _client() as client:
        agent = await launch(client=client, store=store, cowork_tools=cowork_tools)
    assert agent_row(store=store, agent=agent)["tools_cause"] is None
    assert tools_events(store=store, agent=agent) == []


@pytest.mark.parametrize("source", ["agent_view", "sidecar", "otel"])
async def test_only_the_launcher_names_the_tools_cause(store, source):
    """Only the launcher knows which tools its launch gave the agent."""
    async with _client() as client:
        agent = await launch(client=client, store=store, cowork_tools="flags")
    append_event(db_uri=store.db_uri, event=ev.AdapterDegraded(
        user_id=OWNER, project_id=store.project_id, session_id=agent.session_id, work_item_id=store.work_item_id,
        harness="claude_code", source=source, data=ev.AdapterDegradedData(reason="sideload_flags"),
    ))
    row = agent_row(store=store, agent=agent)
    assert (row["watch_level"], row["watch_cause"], row["tools_cause"]) == ("none", None, None)


async def test_a_later_launch_with_coworks_tools_clears_the_cause_and_one_without_names_it_again(store):
    async with _client() as client:
        agent = await launch(client=client, store=store, cowork_tools="none")
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True)

        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
        second = restored.json()["launch_seq"]
        await spawn(client=client, agent=agent, seq=second, cowork_tools="local_entry", pid=PID + 1)
        assert agent_row(store=store, agent=agent)["tools_cause"] is None
        assert len(tools_events(store=store, agent=agent)) == 1

        await exited(client=client, agent=agent, quitting=True, seq=second, pid=PID + 1)
        again = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=second)
        assert again.status_code == 200, again.text
        await spawn(client=client, agent=agent, seq=again.json()["launch_seq"], cowork_tools="none", pid=PID + 2)
    assert agent_row(store=store, agent=agent)["tools_cause"] == "sideload_flags"
    assert len(tools_events(store=store, agent=agent)) == 2
    # The stored row needs no migration: the field lives in the projection's JSON.
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(FactorySessionRow, agent.session_id).projection["tools_cause"] == "sideload_flags"
