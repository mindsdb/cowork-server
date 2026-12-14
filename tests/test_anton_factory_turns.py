"""A real Anton turn lists Cowork's Factory tools and the Library line only for a Factory agent's chat
(cowork.factory.anton_bridge, wired in AntonHarness._build_turn_session).

Each turn is built by the real harness, with build_chat_session returning its config, as test_docs_turns does. The
Factory store is a separate database under ``tmp_path``, registered as the running server registers it.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from uuid import UUID

import pytest
from anton.core.tools.registry import ToolRegistry
from pydantic import SecretStr

from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_open_session
from cowork.factory import anton_bridge, anton_events, events
from cowork.factory.anton_bridge import LIBRARY_REPORT_LINE
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.records import launch_pick
from cowork.harnesses.anton_harness import harness
from cowork.services.conversations import ConversationService

pytestmark = pytest.mark.asyncio


@pytest.fixture
def factory_store(tmp_path, monkeypatch) -> str:
    db_uri = f"sqlite:///{tmp_path / 'factory.db'}"
    run_factory_migrations(db_uri=db_uri)
    monkeypatch.setattr(anton_events, "_registered", SimpleNamespace(db_uri=db_uri))
    return db_uri


@pytest.fixture
def conversation_id(monkeypatch) -> str:
    settings = UserSettings(
        _env_file=None,
        planning_provider=Provider.MINDS_CLOUD,
        coding_provider=Provider.MINDS_CLOUD,
        router_provider=Provider.MINDS_CLOUD,
        episodic_memory=False,
        minds_api_key=SecretStr("mdb-key"),
        minds_url="https://api.mindshub.ai",
    )
    monkeypatch.setattr("cowork.common.settings.user_settings.get_user_settings", lambda: settings)
    monkeypatch.setattr(harness, "build_chat_session", lambda config: config)
    monkeypatch.setattr("anton.core.datasources.data_vault.LocalDataVault", None)
    monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "false")
    with get_open_session() as db:
        return str(ConversationService(ScopedSession(db, LOCAL_SCOPE)).create_conversation(topic="factory").id)


async def _turn(conversation_id: str, *, interactive: bool = True):
    """The turn's ChatSessionConfig, as the real harness builds it for this chat."""
    with get_open_session() as db:
        conversation = ConversationService(ScopedSession(db, LOCAL_SCOPE)).get_conversation(UUID(conversation_id))
        return (await harness.AntonHarness()._build_chat_session(conversation, interactive=interactive)).session


def _launch_coordinator(db_uri: str, session_id: str) -> None:
    pick = events.HarnessPick(harness="anton", model="m", mode="manual")
    append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id="user", project_id="project", session_id=session_id, harness_session_id=session_id,
        work_item_id=None, harness="anton", source="launcher",
        data=events.SessionLaunchingData(name="Anton", flow_agent="coordinator", model="m", mode="manual",
                                         launch=launch_pick(launched=pick), started_by="user"),
    ))


def _factory_tools(config) -> set[str]:
    return {tool.name for tool in config.tools} & set(TOOLS)


async def test_a_composer_chat_turn_gets_no_factory_tool_and_no_line(factory_store, conversation_id):
    config = await _turn(conversation_id)

    assert _factory_tools(config) == set()
    assert LIBRARY_REPORT_LINE not in config.system_prompt_context.suffix


async def test_a_factory_agents_turn_gets_the_tools_and_the_line_and_a_call_reaches_the_registry(
    factory_store, conversation_id,
):
    _launch_coordinator(factory_store, conversation_id)

    config = await _turn(conversation_id)

    assert {"library_read", "library_write", "resume_card_write", "work_item_list"} <= _factory_tools(config)
    assert "ask_user" not in _factory_tools(config)
    assert LIBRARY_REPORT_LINE in config.system_prompt_context.suffix
    registry = ToolRegistry()
    for tool in config.tools:
        registry.register_tool(tool)
    missing = await registry.dispatch_tool(None, "library_read", {"address": "pg_" + "0" * 32})
    named = await registry.dispatch_tool(None, "library_write", {
        "kind": "findings", "title": "T", "markdown": "# T", "session_id": "someone-else",
    })
    assert (missing.content, missing.ok) == ("not_found", False)
    assert (named.content, named.ok) == ("invalid_argument", False)


async def test_a_turn_the_agents_records_dont_follow_gets_no_factory_tool(factory_store, conversation_id):
    _launch_coordinator(factory_store, conversation_id)

    config = await _turn(conversation_id, interactive=False)

    assert _factory_tools(config) == set()
    assert LIBRARY_REPORT_LINE not in config.system_prompt_context.suffix


async def test_a_failed_launch_read_still_answers_the_chat_without_factory_tools(
    factory_store, conversation_id, monkeypatch, caplog,
):
    _launch_coordinator(factory_store, conversation_id)

    def unreadable(**_):
        raise OSError("database is locked")

    monkeypatch.setattr(anton_bridge, "agent_scope", unreadable)

    with caplog.at_level(logging.WARNING):
        config = await _turn(conversation_id)

    assert _factory_tools(config) == set()
    assert any(record.__dict__.get("operation") == "read_anton_launch" for record in caplog.records)
