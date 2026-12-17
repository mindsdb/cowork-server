"""A Project's Shared context setting: its routes, and the line an agent that starts while it is on reads."""

from dataclasses import replace
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session, create_engine, delete

from cowork.db.session import get_engine
from cowork.factory import launch_routes
from cowork.factory.contract import FACTORY_PROJECT_SHARED_CONTEXT_PATH, GO_CHECK_PATH
from cowork.factory.credentials import MCP_TOKEN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.launch_memory import engine_memory_instructions
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.models import FactoryProjectSharedContext
from cowork.factory.shared_context import (
    SHARED_CONTEXT_INSTRUCTION, SharedContextWrite, save_shared_context, shared_context_instruction,
    shared_context_is_on,
)
from cowork.factory.write_path import read_transaction
from cowork.models.project import Project
from cowork.services.projects import ProjectNotFoundError
from tests.factory import test_anton_launch, test_start_box
from tests.factory.test_anton_launch import _go, _opening
from tests.factory.test_codex_tab import CODEX_PICK, codex_check
from tests.factory.test_engine_launch import _prepare
from tests.factory.test_hosted_tab_relaunch import exited, launched, relaunch, spawned
from tests.factory.test_launch_frame_engine import build_frame, launched_build
from tests.factory.test_launch_go import BEARER, DESKTOP, OWNER, _client, _session, check, recorded_go, store  # noqa: F401
from tests.factory.test_project_notes_template import start_and_go
from tests.factory.test_start_box import START

api = test_start_box.api
body = test_start_box.body
starts = test_anton_launch.starts
app_store = test_anton_launch.app_store


def _path(project_id: str) -> str:
    return FACTORY_PROJECT_SHARED_CONTEXT_PATH.format(project_id=project_id)


def turn(*, db_uri: str, project_id: str, enabled: bool) -> None:
    """Turn the setting on or off, as the window's PATCH does."""
    save_shared_context(db_uri=db_uri, project_id=UUID(project_id), write=SharedContextWrite(enabled=enabled))


def save_or_leave(*, db_uri: str, project_id: str, saved: bool | None) -> bool:
    """Save the setting, or leave a project that never saved it when ``saved`` is None. Answers whether it is on."""
    if saved is not None:
        turn(db_uri=db_uri, project_id=project_id, enabled=saved)
    return saved is not False


def _is_on(*, db_uri: str, project_id: str) -> bool:
    with read_transaction(db_uri=db_uri) as session:
        return shared_context_is_on(session=session, project_id=project_id)


# The setting.


async def test_the_setting_is_on_until_the_window_turns_it_off_and_on_again(api, body):
    project_id = body["project_id"]
    async with api as client:
        assert (await client.get(_path(project_id), headers=BEARER)).json() == {"project_id": project_id, "enabled": True}
        for enabled in (False, False, True):
            saved = await client.patch(_path(project_id), headers=START, json={"enabled": enabled})
            assert (saved.status_code, saved.json()) == (200, {"project_id": project_id, "enabled": enabled})
            assert (await client.get(_path(project_id), headers=BEARER)).json()["enabled"] is enabled


async def test_one_projects_setting_leaves_another_projects_on(api, body, factory_home, add_factory_project):
    other = add_factory_project(name="beta")
    async with api as client:
        await client.patch(_path(body["project_id"]), headers=START, json={"enabled": False})
        assert (await client.get(_path(other), headers=BEARER)).json()["enabled"] is True
    assert _is_on(db_uri=factory_home.db_uri, project_id=other)
    assert not _is_on(db_uri=factory_home.db_uri, project_id=body["project_id"])


def test_a_project_saved_off_stays_off_after_a_restart(store):  # noqa: F811
    """A fresh engine reads the stored row, as Cowork does after a restart, so a saved off never falls back to on."""
    turn(db_uri=store.db_uri, project_id=store.project_id, enabled=False)
    restarted = create_engine(store.db_uri)
    try:
        with Session(restarted) as session:
            assert not shared_context_is_on(session=session, project_id=store.project_id)
    finally:
        restarted.dispose()


async def test_a_caller_without_the_windows_proof_turns_nothing_on(api, body, factory_home):
    """An agent that reads the sidecar's bearer token from its environment can't share the project with itself."""
    turn(db_uri=factory_home.db_uri, project_id=body["project_id"], enabled=False)
    async with api as client:
        refused = await client.patch(_path(body["project_id"]), headers=BEARER, json={"enabled": True})
    assert refused.status_code == 403, refused.text
    assert not _is_on(db_uri=factory_home.db_uri, project_id=body["project_id"])


@pytest.mark.parametrize("token", [
    {"Authorization": "Bearer session-1-mcp"},
    {MCP_TOKEN_HEADER: "session-1-mcp"},
])
async def test_an_agents_mcp_token_turns_nothing_on(api, body, factory_home, token):
    """The switch takes the window's bearer token alone, so an agent's own token gets 401 however it sends it."""
    turn(db_uri=factory_home.db_uri, project_id=body["project_id"], enabled=False)
    async with api as client:
        refused = await client.patch(_path(body["project_id"]), headers=token, json={"enabled": True})
    assert refused.status_code == 401, refused.text
    assert not _is_on(db_uri=factory_home.db_uri, project_id=body["project_id"])


@pytest.mark.parametrize("sent", [{}, {"enabled": "true"}, {"enabled": 1}, {"enabled": None}, {"enabled": True, "x": 1}])
async def test_a_body_other_than_one_boolean_is_refused(api, body, factory_home, sent):
    turn(db_uri=factory_home.db_uri, project_id=body["project_id"], enabled=False)
    async with api as client:
        assert (await client.patch(_path(body["project_id"]), headers=START, json=sent)).status_code == 422
    assert not _is_on(db_uri=factory_home.db_uri, project_id=body["project_id"])


async def test_an_unknown_project_is_not_found_and_stores_nothing(api, body, factory_home):
    unknown = _path(str(uuid4()))
    async with api as client:
        assert (await client.get(unknown, headers=BEARER)).status_code == 404
        saved = await client.patch(unknown, headers=START, json={"enabled": True})
    assert (saved.status_code, saved.json()["detail"]) == (404, "project_not_found")
    assert factory_home.rows(sql="SELECT * FROM factory_project_shared_contexts") == []


def test_a_project_id_that_is_no_uuid_reads_as_off(store):  # noqa: F811
    assert not _is_on(db_uri=store.db_uri, project_id="project")


def test_deleting_the_project_deletes_its_setting(store):  # noqa: F811
    turn(db_uri=store.db_uri, project_id=store.project_id, enabled=True)
    with Session(get_engine(store.db_uri)) as session:
        session.exec(delete(Project).where(Project.id == UUID(store.project_id)))
        session.commit()
    with read_transaction(db_uri=store.db_uri) as session:
        assert session.get(FactoryProjectSharedContext, UUID(store.project_id)) is None
    with pytest.raises(ProjectNotFoundError):
        turn(db_uri=store.db_uri, project_id=store.project_id, enabled=True)


# The line at launch. Each agent starts twice from one state, with the setting off and on, and the line is the only
# difference between the two texts.


def _adds_the_line_alone(*, off: str, on: str) -> None:
    assert SHARED_CONTEXT_INSTRUCTION not in off
    assert on.count(SHARED_CONTEXT_INSTRUCTION) == 1
    parts = on.split("\n\n")
    parts.remove(SHARED_CONTEXT_INSTRUCTION)
    assert "\n\n".join(parts) == off


def test_the_line_names_project_context_and_never_the_other_agents_findings():
    assert "`project_context`" in SHARED_CONTEXT_INSTRUCTION
    assert "session_findings" not in SHARED_CONTEXT_INSTRUCTION
    assert {"project_context", "library_read"} <= set(TOOLS)
    assert "\n" not in SHARED_CONTEXT_INSTRUCTION


def test_an_agent_outside_a_project_gets_no_line(store):  # noqa: F811
    with read_transaction(db_uri=store.db_uri) as session:
        assert shared_context_instruction(session=session, project_id="project") == ""


async def test_a_claude_code_agents_relaunch_reads_the_setting_again(store, monkeypatch):  # noqa: F811
    """The same agent's memory file: without the line after a relaunch with the setting off, with it after one with
    the setting on, and without it again."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    texts = {}
    async with _client() as client:
        agent = await launched(client=client, store=store)
        for name, enabled in (("off", False), ("on", True), ("off again", False)):
            turn(db_uri=store.db_uri, project_id=store.project_id, enabled=enabled)
            await exited(client=client, agent=agent, quitting=True)
            answer = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
            assert answer.status_code == 200, answer.text
            texts[name] = answer.json()["memory_md"]
            agent = replace(agent, launch_seq=answer.json()["launch_seq"])
            await spawned(client=client, agent=agent)
    _adds_the_line_alone(off=texts["off"], on=texts["on"])
    assert texts["off again"] == texts["off"]


@pytest.mark.parametrize("saved", [False, True, None])
async def test_a_claude_code_go_carries_the_line_after_its_frame(store, saved):  # noqa: F811
    enabled = save_or_leave(db_uri=store.db_uri, project_id=store.project_id, saved=saved)
    recorded_go(store)
    async with _client() as client:
        answer = await check(client, session_id=_session())
    assert answer.status_code == 200, answer.text
    memory_md = answer.json()["memory_md"]
    assert (SHARED_CONTEXT_INSTRUCTION in memory_md) is enabled
    if enabled:
        assert memory_md.index("These are your stops") < memory_md.index(SHARED_CONTEXT_INSTRUCTION)
    without_the_plugin = answer.json().get("memory_without_plugin")
    assert without_the_plugin is None or (SHARED_CONTEXT_INSTRUCTION in without_the_plugin) is enabled


@pytest.mark.parametrize("saved", [False, True, None])
async def test_a_codex_tabs_memory_carries_the_line_though_it_takes_no_frame(store, saved):  # noqa: F811
    enabled = save_or_leave(db_uri=store.db_uri, project_id=store.project_id, saved=saved)
    recorded_go(store, pick=CODEX_PICK)
    async with _client() as client:
        answer = await codex_check(client, session_id=_session())
    assert answer.status_code == 200, answer.text
    assert answer.json()["memory_md"].startswith(SHARED_CONTEXT_INSTRUCTION) is enabled


@pytest.mark.parametrize("saved", [False, True, None])
async def test_a_coordinators_memory_carries_the_line(api, body, factory_home, saved):
    enabled = save_or_leave(db_uri=factory_home.db_uri, project_id=body["project_id"], saved=saved)
    async with api as client:
        go = await start_and_go(client, project_id=body["project_id"])
    assert go.answer.status_code == 200, go.answer.text
    assert (SHARED_CONTEXT_INSTRUCTION in go.answer.json()["memory_md"]) is enabled


def test_a_codex_engine_agents_instructions_carry_the_line_after_its_frame(store):  # noqa: F811
    session_id = launched_build(store)
    texts = {}
    for saved in (None, False, True):
        save_or_leave(db_uri=store.db_uri, project_id=store.project_id, saved=saved)
        texts[saved] = engine_memory_instructions(
            db_uri=store.db_uri, session_id=session_id, project_id=store.project_id, instructions="Own words.",
        )
    _adds_the_line_alone(off=texts[False], on=texts[True])
    assert texts[None] == texts[True]
    assert texts[True].startswith(f"{build_frame(store)}\n\n{SHARED_CONTEXT_INSTRUCTION}\n\nOwn words.")


def test_an_engine_session_factory_never_launched_gets_no_line(store):  # noqa: F811
    turn(db_uri=store.db_uri, project_id=store.project_id, enabled=True)
    assert SHARED_CONTEXT_INSTRUCTION not in engine_memory_instructions(
        db_uri=store.db_uri, session_id=str(uuid4()), project_id=store.project_id, instructions="Own words.",
    )


@pytest.mark.parametrize("saved", [False, True, None])
async def test_an_anton_agents_first_message_carries_the_line_before_its_start_line(
    api, body, factory_home, app_store, starts, monkeypatch, saved,
):
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    enabled = save_or_leave(db_uri=factory_home.db_uri, project_id=body["project_id"], saved=saved)
    sent = []

    async def send(*, turn, ui_locale):
        sent.append(turn.input)

    monkeypatch.setattr(launch_routes, "start_anton_turn", send)
    async with api as client:
        receipt, session_id = await _opening(client, body, starts), str(uuid4())
        await _prepare(client=client, receipt=receipt, session_id=session_id)
        go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt, session_id))
    assert go.status_code == 200, go.text
    (message,) = sent
    parts = message.split("\n\n")
    assert (SHARED_CONTEXT_INSTRUCTION in parts) is enabled
    if enabled:
        assert parts[0].startswith("You are the Plan agent on work item ")
        assert parts.index(SHARED_CONTEXT_INSTRUCTION) == len(parts) - 2
