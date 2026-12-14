"""An Anton agent reaches Cowork's Factory tools as built-in Anton tools (cowork.factory.anton_bridge),
and its Agents row names the Library page it saved last.

The agent's chat is the caller: the bridge reads its launch at each call, and
the registry's own validation, handlers and refusals answer it, so a call
answers as the same call over MCP does.
"""

import asyncio
import dataclasses
import json
import re
from types import SimpleNamespace
from uuid import uuid4

import pytest
from anton.core.tools import tool_defs
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef
from pydantic import Field

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import anton_events, events, mcp_tools
from cowork.factory.anton_bridge import (
    LEFT_OUT,
    LIBRARY_REPORT_LINE,
    agent_prompt,
    agent_scope,
    agent_tools,
)
from cowork.factory.event_stream import append_event
from cowork.factory.library import trash_page
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_tools import Tool, ToolInput
from cowork.factory.records import launch_pick
from cowork.factory.schemas import LatestPage
from cowork.factory.session_end import end_session
from cowork.factory.snapshot import read_factory_state
from cowork.harnesses.anton_harness import harness
from tests.factory.test_anton_events import USER, launch_anton


@pytest.fixture
def store(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


def _tools(store, session_id: str) -> dict[str, ToolDef]:
    scope = agent_scope(db_uri=store.db_uri, session_id=session_id)
    return {tool.name: tool for tool in agent_tools(scope=scope, session_id=session_id)}


def _call(tools: dict[str, ToolDef], name: str, arguments: dict) -> ToolOutcome:
    outcome = asyncio.run(tools[name].handler(None, arguments))
    assert isinstance(outcome, ToolOutcome)
    return outcome


def _findings(title="Retry limits", markdown="# Retry limits\n\nThree jobs retry.", **more) -> dict:
    return {"kind": "findings", "title": title, "markdown": markdown, **more}


class EchoInput(ToolInput):
    note: str = Field(min_length=1)


def _echo(caller, args: EchoInput) -> dict:
    return {"session": caller.session_id, "agent": caller.scope.flow_agent, "note": args.note}


ECHO = Tool(
    name="echo_for_test", description="Answers the caller and its note.", input_model=EchoInput,
    allowed_agents=frozenset({"start_work", "coordinator"}), annotations={"readOnlyHint": True}, handler=_echo,
)


def test_a_tool_the_registry_gains_reaches_the_next_turn_and_answers_as_over_mcp(store, factory_work_item_project,
                                                                                    monkeypatch):
    session_id = launch_anton(store=store, project=factory_work_item_project)
    assert "echo_for_test" not in _tools(store, session_id)
    monkeypatch.setitem(mcp_tools.TOOLS, ECHO.name, ECHO)

    tools = _tools(store, session_id)

    assert tools["echo_for_test"].description == ECHO.description
    assert tools["echo_for_test"].input_schema == EchoInput.model_json_schema()
    outcome = _call(tools, "echo_for_test", {"note": "hello"})
    over_mcp = asyncio.run(ECHO.respond(
        capability=CapabilityRecord("mcp", session_id, agent_scope(db_uri=store.db_uri, session_id=session_id)),
        arguments={"note": "hello"},
    ))
    assert over_mcp == {"content": [{"type": "text", "text": outcome.content}], "isError": False}
    assert outcome.ok is True
    assert json.loads(outcome.content) == {"session": session_id, "agent": "start_work", "note": "hello"}


def test_an_anton_agent_gets_every_tool_its_scope_allows_but_ask_user_and_permission_request(
    store, factory_work_item_project, monkeypatch,
):
    # Offered to every harness, the two still never reach Anton.
    for name in LEFT_OUT:
        ungated = dataclasses.replace(ECHO, name=name, allowed_harnesses=None)
        monkeypatch.setitem(mcp_tools.TOOLS, name, ungated)
    session_id = launch_anton(store=store, project=factory_work_item_project)
    scope = agent_scope(db_uri=store.db_uri, session_id=session_id)

    names = set(_tools(store, session_id))

    expected = {tool.name for tool in mcp_tools.TOOLS.values() if tool.allows(scope)} - LEFT_OUT
    assert names == expected
    assert {"library_read", "library_write", "resume_card_write", "step_done", "session_close"} <= names
    assert not names & LEFT_OUT
    # memory_read and memory_propose answer MCP harnesses only, as the registry gates them.
    assert not names & {"memory_read", "memory_propose"}


def test_no_bridged_tool_shares_a_name_with_an_anton_tool(store, factory_work_item_project):
    # Anton's registry keeps the first tool of a name, so a clash would drop one silently.
    antons = {value.name for value in vars(tool_defs).values() if isinstance(value, ToolDef)}
    session_id = launch_anton(store=store, project=factory_work_item_project, coordinator=True)

    assert not set(_tools(store, session_id)) & antons


def test_a_coordinator_gets_its_tools_but_step_done(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project, coordinator=True)

    names = set(_tools(store, session_id))

    assert "library_write" in names
    assert "step_done" not in names


def test_a_composer_chat_gets_no_tool_and_no_prompt_line(store):
    composer_chat = str(uuid4())

    scope = agent_scope(db_uri=store.db_uri, session_id=composer_chat)

    assert scope is None
    assert agent_tools(scope=scope, session_id=composer_chat) == []
    assert agent_prompt(scope) == ""


def test_another_harness_agent_is_no_anton_agent(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project, harness="claude_code")

    assert agent_scope(db_uri=store.db_uri, session_id=session_id) is None


def test_the_prompt_line_sends_reports_to_the_library_and_keeps_create_artifact_for_files(
    store, factory_work_item_project,
):
    agent = agent_scope(db_uri=store.db_uri, session_id=launch_anton(store=store, project=factory_work_item_project))
    coordinator = agent_scope(
        db_uri=store.db_uri, session_id=launch_anton(store=store, project=factory_work_item_project, coordinator=True),
    )
    no_item = dataclasses.replace(agent, work_item_id=None)

    assert agent_prompt(agent) == "\n" + LIBRARY_REPORT_LINE
    assert agent_prompt(coordinator) == "\n" + LIBRARY_REPORT_LINE
    assert agent_prompt(no_item) == ""
    assert "`library_write`" in LIBRARY_REPORT_LINE
    assert "`create_artifact`" in LIBRARY_REPORT_LINE


def test_every_tool_the_prompt_line_names_exists(store, factory_work_item_project):
    antons = {value.name for value in vars(tool_defs).values() if isinstance(value, ToolDef)}
    session_id = launch_anton(store=store, project=factory_work_item_project)
    named = set(re.findall(r"`([a-z_]+)`", LIBRARY_REPORT_LINE))

    assert named <= antons | set(_tools(store, session_id))


def test_an_agent_writes_and_updates_its_own_page_and_reads_it(store, factory_work_item_project):
    tools = _tools(store, launch_anton(store=store, project=factory_work_item_project))

    written = _call(tools, "library_write", _findings())
    page = json.loads(written.content)
    updated = _call(tools, "library_write", _findings(markdown="# Retry limits\n\nFour jobs retry.",
                                                      page_id=page["page_id"], base_version=page["version"]))
    read = _call(tools, "library_read", {"address": page["page_id"]})

    assert written.ok and updated.ok and read.ok
    assert json.loads(updated.content)["version"] == page["version"] + 1
    assert "Four jobs retry." in read.content


def test_an_agent_cannot_name_another_session_or_an_unknown_field(store, factory_work_item_project):
    tools = _tools(store, launch_anton(store=store, project=factory_work_item_project))

    named = _call(tools, "library_write", _findings(session_id=str(uuid4())))
    wrong_type = _call(tools, "library_read", {"address": 7})

    assert (named.content, named.ok) == ("invalid_argument", False)
    assert (wrong_type.content, wrong_type.ok) == ("invalid_argument", False)


def test_a_second_anton_agent_cannot_save_the_first_agents_page(store, factory_work_item_project):
    first = _tools(store, launch_anton(store=store, project=factory_work_item_project))
    second = _tools(store, launch_anton(store=store, project=factory_work_item_project))
    page = json.loads(_call(first, "library_write", _findings()).content)

    refused = _call(second, "library_write", _findings(page_id=page["page_id"], base_version=page["version"]))

    assert (refused.content, refused.ok) == ("not_your_page", False)


@pytest.mark.parametrize("kind", ["readme", "context", "state", "log", "resume"])
def test_an_agent_cannot_write_a_protected_kind(store, factory_work_item_project, kind):
    tools = _tools(store, launch_anton(store=store, project=factory_work_item_project))

    refused = _call(tools, "library_write", {"kind": kind, "title": "Notes", "markdown": "# Notes"})

    assert (refused.content, refused.ok) == ("not_your_page", False)


def test_a_launch_that_ended_since_the_turn_began_answers_unknown_session(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project)
    tools = _tools(store, session_id)
    end_session(db_uri=store.db_uri, session_id=session_id)

    refused = _call(tools, "library_write", _findings())

    assert (refused.content, refused.ok) == ("unknown_session", False)
    assert _tools(store, session_id) == {}


def test_the_harness_reads_the_scope_from_the_registered_factory_store(store, factory_work_item_project, monkeypatch):
    session_id = launch_anton(store=store, project=factory_work_item_project)

    monkeypatch.setattr(anton_events, "_registered", None)
    assert asyncio.run(harness._factory_agent_scope(session_id)) is None

    monkeypatch.setattr(anton_events, "_registered", SimpleNamespace(db_uri=store.db_uri))
    scope = asyncio.run(harness._factory_agent_scope(session_id))
    assert scope == agent_scope(db_uri=store.db_uri, session_id=session_id)
    assert isinstance(scope, SessionScope) and scope.harness == "anton"


def test_a_launch_replaced_since_the_turn_began_answers_unknown_session(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project, coordinator=True)
    tools = _tools(store, session_id)
    launched = agent_scope(db_uri=store.db_uri, session_id=session_id)
    pick = events.HarnessPick(harness="anton", model="m", mode="manual")
    append_event(db_uri=store.db_uri, event=events.SessionLaunching(
        user_id=USER, project_id=factory_work_item_project, session_id=session_id, harness_session_id=session_id,
        work_item_id=None, harness="anton", source="launcher",
        data=events.SessionLaunchingData(name="Anton", flow_agent="coordinator", model="m", mode="manual",
                                         launch=launch_pick(launched=pick), started_by="user"),
    ))
    assert agent_scope(db_uri=store.db_uri, session_id=session_id).launch_seq > launched.launch_seq

    refused = _call(tools, "library_write", _findings())

    assert (refused.content, refused.ok) == ("unknown_session", False)
    assert _call(_tools(store, session_id), "library_write", _findings()).ok


def _row(store, session_id: str, *, owner=USER):
    row, = (row for row in read_factory_state(db_uri=store.db_uri, owner_user_id=owner).sessions
            if row.session_id == session_id)
    return row


def test_an_agents_row_names_the_page_it_saved_last(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project)
    tools = _tools(store, session_id)
    assert _row(store, session_id).latest_page is None

    first = json.loads(_call(tools, "library_write", _findings(title="Retry limits")).content)
    second = json.loads(_call(tools, "library_write", {"kind": "plan", "title": "Retry plan", "markdown": "# Plan"}).content)

    assert _row(store, session_id).latest_page == LatestPage(page_id=second["page_id"], title="Retry plan")
    assert _row(store, session_id, owner=None).latest_page is None
    # A page moved to the Trash no longer counts, and the one saved before it shows again.
    trash_page(db_uri=store.db_uri, owner_user_id=USER, page_id=second["page_id"])
    assert _row(store, session_id).latest_page == LatestPage(page_id=first["page_id"], title="Retry limits")


def test_a_resume_card_is_not_the_page_an_agent_wrote(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project)
    tools = _tools(store, session_id)

    card = _call(tools, "resume_card_write", {"markdown": "# Where I stopped"})

    assert card.ok
    assert _row(store, session_id).latest_page is None


def test_each_agents_row_names_its_own_page(store, factory_work_item_project):
    first_id = launch_anton(store=store, project=factory_work_item_project)
    second_id = launch_anton(store=store, project=factory_work_item_project)
    page = json.loads(_call(_tools(store, first_id), "library_write", _findings()).content)

    assert _row(store, first_id).latest_page == LatestPage(page_id=page["page_id"], title="Retry limits")
    assert _row(store, second_id).latest_page is None


def test_an_anton_agent_reads_its_work_item_and_reports_its_sign_off_with_step_done(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project)
    scope = agent_scope(db_uri=store.db_uri, session_id=session_id)
    tools = _tools(store, session_id)

    item = _call(tools, "work_item_get", {"work_item_id": scope.work_item_id})
    early = _call(tools, "step_done", {"next": "build", "summary": "Found why make test fails"})
    signed = _call(tools, "step_done", {"agent_step": "sign_off", "summary": "Found why make test fails"})

    assert item.ok and json.loads(item.content)["id"] == scope.work_item_id
    # The registry's own flow answers: Start work signs off before it hands off.
    assert not early.ok and early.content.startswith("sign_off_required")
    assert signed.ok, signed.content
