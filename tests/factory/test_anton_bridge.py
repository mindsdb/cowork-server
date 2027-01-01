"""An Anton agent reaches Cowork's Factory tools as built-in Anton tools (cowork.factory.anton_bridge),
and its Agents row names the Library page it saved last.

The agent's chat is the caller: the bridge reads its launch at each call, and
the registry's own validation, handlers and refusals answer it, so a call
answers as the same call over MCP does.
"""

import asyncio
import dataclasses
import json
import logging
import re
from uuid import uuid4

import pytest
from anton.core.tools import tool_defs
from anton.core.tools.registry import ToolOutcome
from anton.core.tools.tool_defs import ToolDef
from pydantic import Field
from sqlmodel import col, select

from cowork.capability_tokens import CapabilityRecord
from cowork.common.settings.user_settings import UserSettings
from cowork.factory import anton_bridge, events, mcp_tools, memory_reads
from cowork.factory.anton_bridge import (
    LEFT_OUT,
    LIBRARY_REPORT_LINE,
    agent_prompt,
    agent_scope,
    agent_tools,
)
from cowork.factory.event_stream import append_event
from cowork.factory.findings_document import findings_page_id
from cowork.factory.library import trash_page
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_tools import Tool, ToolInput
from cowork.factory.models import FactoryEventRow, LibraryPageRow
from cowork.factory.records import launch_pick
from cowork.factory.schemas import LatestPage
from cowork.factory.session_end import end_session
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction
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


def _over_mcp(store, session_id: str, name: str, arguments: dict) -> dict:
    """The same call over MCP, from a token minted for the agent's launch."""
    capability = CapabilityRecord("mcp", session_id, agent_scope(db_uri=store.db_uri, session_id=session_id))
    return asyncio.run(mcp_tools.TOOLS[name].respond(capability=capability, arguments=arguments))


def _as_mcp(outcome: ToolOutcome) -> dict:
    """``outcome`` as an MCP ``tools/call`` result."""
    return {"content": [{"type": "text", "text": outcome.content}], "isError": not outcome.ok}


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
    assert _over_mcp(store, session_id, "echo_for_test", {"note": "hello"}) == _as_mcp(outcome)
    assert outcome.ok is True
    assert json.loads(outcome.content) == {"session": session_id, "agent": "start_work", "note": "hello"}


def _broken(caller, args: EchoInput) -> dict:
    raise RuntimeError(f"database is locked for {args.note}")


def test_a_tool_that_fails_with_no_refusal_answers_a_fixed_text_and_logs_its_traceback(
    store, factory_work_item_project, monkeypatch, caplog,
):
    broken = dataclasses.replace(ECHO, name="broken_for_test", handler=_broken)
    monkeypatch.setitem(mcp_tools.TOOLS, broken.name, broken)
    session_id = launch_anton(store=store, project=factory_work_item_project)
    tools = _tools(store, session_id)

    with caplog.at_level(logging.ERROR, logger=anton_bridge.__name__):
        outcome = _call(tools, broken.name, {"note": "the secret table"})

    # The agent never reads the exception's own text, and the server log keeps it.
    assert (outcome.content, outcome.ok) == ("internal_error", False)
    failure, = [record for record in caplog.records if record.name == anton_bridge.__name__]
    assert (failure.levelno, failure.event, failure.operation, failure.tool, failure.conversation_id) == (
        logging.ERROR, "operation_failed", "anton_tool_call", broken.name, session_id,
    )
    assert failure.exc_info[0] is RuntimeError and "the secret table" in str(failure.exc_info[1])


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
    # An Anton agent reads its memory with memory_read, and writes memory through Anton's own Cortex.
    assert "memory_read" in names
    assert "memory_propose" not in names


def test_an_anton_agent_reads_its_projects_memory_and_is_refused_what_its_scope_cant_read(
    store, factory_work_item_project, monkeypatch,
):
    monkeypatch.setattr(memory_reads, "get_user_settings", lambda scope: UserSettings(memory_mode="copilot"))
    rules = store.home / "projects" / "alpha" / ".anton" / "memory" / "rules.md"
    rules.parent.mkdir(parents=True)
    rules.write_text("## Always\n- Name the repository.\n")
    session_id = launch_anton(store=store, project=factory_work_item_project)
    tools = _tools(store, session_id)
    # The work item holds no repository, so a repository read is refused with a hint that says so.
    repository = {"scope": "repository", "repo": "mindsdb/cowork-server"}

    read = _call(tools, "memory_read", {"scope": "project", "slot": "rules"})
    refused = {
        "no profile in project memory": _call(tools, "memory_read", {"scope": "project", "slot": "profile"}),
        "another project": _call(tools, "memory_read", {"scope": "project", "slot": "rules", "project": str(uuid4())}),
    }
    no_repository = _call(tools, "memory_read", repository)

    assert (json.loads(read.content), read.ok) == ({"markdown": "## Always\n- Name the repository.\n", "version": None},
                                                   True)
    for case, outcome in refused.items():
        assert (outcome.content, outcome.ok) == ("invalid_argument", False), case
    assert (no_repository.content, no_repository.ok) == (
        "invalid_argument: your work item has no repository whose remote can name a facts folder, so it has no "
        "repository facts",
        False,
    )
    assert _over_mcp(store, session_id, "memory_read", repository) == _as_mcp(no_repository)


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
    assert agent_prompt(scope=scope) == ""


def test_another_harness_agent_is_no_anton_agent(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project, harness="claude_code")

    assert agent_scope(db_uri=store.db_uri, session_id=session_id) is None


def test_the_prompt_line_sends_reports_to_the_library_and_leaves_a_file_the_user_asks_for_to_the_artifact_rules(
    store, factory_work_item_project,
):
    agent = agent_scope(db_uri=store.db_uri, session_id=launch_anton(store=store, project=factory_work_item_project))
    coordinator = agent_scope(
        db_uri=store.db_uri, session_id=launch_anton(store=store, project=factory_work_item_project, coordinator=True),
    )
    no_item = dataclasses.replace(agent, work_item_id=None)

    # On a line of its own, so it never runs into the paragraph after it.
    assert agent_prompt(scope=agent) == "\n" + LIBRARY_REPORT_LINE + "\n"
    assert agent_prompt(scope=coordinator) == "\n" + LIBRARY_REPORT_LINE + "\n"
    assert agent_prompt(scope=no_item) == ""
    assert "`library_write`" in LIBRARY_REPORT_LINE
    # A report the user asks for as a file follows Anton's own artifact rules, which send it to generate_artifact.
    assert ("When the user asks for a file, such as a PDF, a CSV, an HTML report, a dashboard, a chart or an app, "
            "make it with your artifact tools as your artifact rules say.") in LIBRARY_REPORT_LINE
    assert "never" not in LIBRARY_REPORT_LINE


def test_every_tool_the_prompt_line_names_exists(store, factory_work_item_project):
    antons = {value.name for value in vars(tool_defs).values() if isinstance(value, ToolDef)}
    session_id = launch_anton(store=store, project=factory_work_item_project)
    named = set(re.findall(r"`([a-z_]+)`", LIBRARY_REPORT_LINE))

    assert named <= antons | set(_tools(store, session_id))


def _pages(store) -> list[tuple]:
    """Each analysis page and its head, including the shared work-item findings."""
    with read_transaction(db_uri=store.db_uri) as db:
        rows = db.exec(select(LibraryPageRow).where(LibraryPageRow.kind != "user_story")
                       .order_by(col(LibraryPageRow.created_at))).all()
        return [
            (row.page_id, row.owner_user_id, row.project_id, row.work_item_id, row.writer_session_id, row.head_version)
            for row in rows
        ]


def _reports(store) -> list[tuple]:
    """Each ``report.written`` event's session, harness, project and work item, with the page and version it names."""
    with read_transaction(db_uri=store.db_uri) as db:
        rows = db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "report.written")
                       .order_by(col(FactoryEventRow.seq))).all()
        return [
            (row.session_id, row.harness, row.project_id, row.work_item_id, row.data["page_id"], row.data["version"])
            for row in rows
        ]


def test_an_agent_updates_its_work_items_findings_and_reads_them(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project)
    item_id = agent_scope(db_uri=store.db_uri, session_id=session_id).work_item_id
    tools = _tools(store, session_id)

    written = _call(tools, "library_write", _findings())
    page = json.loads(written.content)
    # The work item owns the page. Each report records the session that contributed its version.
    assert page["page_id"] == findings_page_id(item_id)
    assert _pages(store) == [(page["page_id"], USER, factory_work_item_project, item_id, None, 2)]
    assert _reports(store) == [(session_id, "anton", factory_work_item_project, item_id, page["page_id"], 2)]
    updated = _call(tools, "library_write", _findings(markdown="# Retry limits\n\nFour jobs retry.",
                                                      page_id=page["page_id"], base_version=page["version"]))
    read = _call(tools, "library_read", {"address": page["page_id"]})

    assert written.ok and updated.ok and read.ok
    assert json.loads(updated.content)["version"] == page["version"] + 1
    assert "Four jobs retry." in read.content
    assert _pages(store) == [(page["page_id"], USER, factory_work_item_project, item_id, None, 3)]
    assert _reports(store) == [(session_id, "anton", factory_work_item_project, item_id, page["page_id"], version)
                               for version in (2, 3)]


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


@pytest.mark.parametrize("kind", ["readme", "context", "state", "log", "resume", "prompt", "source"])
def test_an_agent_cannot_write_a_protected_kind(store, factory_work_item_project, kind):
    tools = _tools(store, launch_anton(store=store, project=factory_work_item_project))
    page = json.loads(_call(tools, "library_write", _findings()).content)
    before = (_call(tools, "library_read", {"address": page["page_id"]}).content, _pages(store))

    for arguments in (
        {"kind": kind, "title": "Notes", "markdown": "# Notes"},
        _findings(kind=kind, markdown="# Planted", page_id=page["page_id"], base_version=page["version"]),
    ):
        refused = _call(tools, "library_write", arguments)

        assert (refused.content, refused.ok) == ("not_your_page", False), arguments
        # The agent's page keeps its head version and text, and no page appears.
        assert (_call(tools, "library_read", {"address": page["page_id"]}).content, _pages(store)) == before


def test_a_launch_that_ended_since_the_turn_began_answers_unknown_session(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project)
    tools = _tools(store, session_id)
    end_session(db_uri=store.db_uri, session_id=session_id)

    refused = _call(tools, "library_write", _findings())

    assert (refused.content, refused.ok) == ("unknown_session", False)
    assert _tools(store, session_id) == {}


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
    assert _row(store, session_id).latest_page == LatestPage(page_id=first["page_id"], title="Findings · My work")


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

    assert _row(store, first_id).latest_page == LatestPage(page_id=page["page_id"], title="Findings · My work")
    assert _row(store, second_id).latest_page is None


def test_an_anton_agent_reads_its_work_item_and_reports_its_sign_off_with_step_done(store, factory_work_item_project):
    session_id = launch_anton(store=store, project=factory_work_item_project)
    scope = agent_scope(db_uri=store.db_uri, session_id=session_id)
    tools = _tools(store, session_id)
    hand_off = {"next": "build", "summary": "Found why make test fails"}

    item = _call(tools, "work_item_get", {"work_item_id": scope.work_item_id})
    early = _call(tools, "step_done", hand_off)
    early_over_mcp = _over_mcp(store, session_id, "step_done", hand_off)
    signed = _call(tools, "step_done", {"agent_step": "sign_off", "summary": "Found why make test fails"})

    assert item.ok and json.loads(item.content)["id"] == scope.work_item_id
    # The registry's own flow answers: Start work signs off before it hands off. The refusal carries its hint, in
    # the same words as over MCP.
    assert not early.ok and early.content.startswith("sign_off_required: ")
    assert early_over_mcp == _as_mcp(early)
    assert signed.ok, signed.content
