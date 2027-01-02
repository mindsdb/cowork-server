"""A real Anton turn lists Cowork's Factory tools and the Library line only for a Factory agent's chat
(cowork.factory.anton_bridge, wired in AntonHarness._build_turn_session), under the launch its records name.

Each turn is built by the real harness, with build_chat_session returning its config, as test_docs_turns does, in a
turn the turn registry starts. The Factory store is a separate database under ``tmp_path``, and its Anton adapter
follows the registry's turns, registered as the running server registers it. Anton's own prompt builder renders a
turn's system prompt, and Anton's ChatSession registers a turn's tools.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator
from functools import partial
from uuid import UUID

import pytest
from anton.core.llm.prompt_builder import SESSION_CONTEXT_MARKER, ChatSystemPromptBuilder
from anton.core.session import ChatSession
from anton.core.tools.recall_skill import handle_recall_skill
from anton.core.tools.registry import ToolRegistry
from anton.core.tools.tool_defs import CREATE_ARTIFACT_TOOL, GENERATE_ARTIFACT_TOOL, LIST_ARTIFACTS_TOOL
from pydantic import SecretStr

from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_open_session
from cowork.factory import anton_events, events
from cowork.factory.anton_bridge import LIBRARY_REPORT_LINE, agent_scope, agent_tools
from cowork.factory.anton_events import close_anton_hooks, register_anton_hooks
from cowork.factory.anton_launch import AntonTooOld, AntonTurnWorkspace, installed_anton_version, verified_anton_skills
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.records import launch_pick
from cowork.factory.work_item_contracts import FlowAgent
from cowork.harnesses.anton_harness import harness
from cowork.services.conversations import ConversationService
from cowork.streaming.buffer import FileStreamBuffer
from cowork.streaming.registry import RunRegistry, TurnLifecycle
from tests._fakes import opens
from tests._turn_hooks import WRITE_WAIT_SECONDS, isolated_hooks
from tests._turns import build_factory_turns_on_an_older_anton

pytestmark = pytest.mark.asyncio

#: A Library address no page holds.
MISSING_PAGE = "pg_" + "0" * 32


@pytest.fixture
def factory_store(tmp_path, monkeypatch) -> Iterator[str]:
    """A Factory store whose Anton adapter follows every turn the registry starts, as the server's start registers
    it."""
    db_uri = f"sqlite:///{tmp_path / 'factory.db'}"
    run_factory_migrations(db_uri=db_uri)
    monkeypatch.setattr(anton_events, "_registered", None)
    with isolated_hooks():
        register_anton_hooks(db_uri=db_uri, drain_seconds=WRITE_WAIT_SECONDS)
        yield db_uri
        close_anton_hooks(timeout_seconds=WRITE_WAIT_SECONDS)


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
    build_factory_turns_on_an_older_anton(monkeypatch)
    monkeypatch.setattr("anton.core.datasources.data_vault.LocalDataVault", None)
    monkeypatch.setenv("ANTON_SCRATCHPAD_PERSIST_SESSION", "false")
    with get_open_session() as db:
        return str(ConversationService(ScopedSession(db, LOCAL_SCOPE)).create_conversation(topic="factory").id)


async def _turn(conversation_id: str, *, tmp_path, interactive: bool = True,
                before_build: Callable[[], object] | None = None, workspace: AntonTurnWorkspace | None = None):
    """The turn's ChatSessionConfig, as the real harness builds it for this chat in a turn the turn registry starts.
    ``before_build`` runs in the turn after the adapter read the chat's launch, before the harness builds the turn."""
    lifecycle = TurnLifecycle(interactive=interactive, harness="anton")
    config = asyncio.get_running_loop().create_future()

    async def produce(buffer):
        try:
            if before_build is not None:
                before_build()
            with get_open_session() as db:
                service = ConversationService(ScopedSession(db, LOCAL_SCOPE))
                conversation = service.get_conversation(UUID(conversation_id))
                built = await harness.AntonHarness()._build_chat_session(
                    conversation, interactive=interactive, factory_workspace=workspace,
                )
            config.set_result(built.session)
        except Exception as error:
            config.set_exception(error)
        await buffer.close("completed")

    handle = await RunRegistry().start(
        conversation_id=conversation_id, turn_id=1, produce=produce, lifecycle=lifecycle,
        open_buffer=opens(FileStreamBuffer(tmp_path / f"turn-{lifecycle.identity.run_id}.jsonl")),
    )
    await handle.task
    # The observation's end runs in the task's done callback.
    await asyncio.sleep(0)
    return config.result()


async def _dispatch(config, name: str, arguments: dict):
    """The turn's call of its tool ``name``, as Anton's registry dispatches it."""
    registry = ToolRegistry()
    for tool in config.tools:
        registry.register_tool(tool)
    return await registry.dispatch_tool(None, name, arguments)


def _launch(*, db_uri: str, session_id: str, work_item_id: str | None = None, flow_agent: FlowAgent | None = None) -> None:
    """Launch the chat's Anton agent: a Start work agent on ``work_item_id``, or the coordinator with none."""
    pick = events.HarnessPick(harness="anton", model="m", mode="manual")
    append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id="user", project_id="project", session_id=session_id, harness_session_id=session_id,
        work_item_id=work_item_id, harness="anton", source="launcher",
        data=events.SessionLaunchingData(name="Anton", flow_agent=flow_agent or ("start_work" if work_item_id else "coordinator"),
                                         model="m", mode="manual", launch=launch_pick(launched=pick),
                                         started_by="user"),
    ))


def _factory_tools(config) -> set[str]:
    return {tool.name for tool in config.tools} & set(TOOLS)


async def test_a_composer_chat_turn_gets_no_factory_tool_and_no_line(factory_store, conversation_id, tmp_path):
    config = await _turn(conversation_id, tmp_path=tmp_path)

    assert _factory_tools(config) == set()
    assert LIBRARY_REPORT_LINE not in config.system_prompt_context.suffix


async def _recall(config, skill):
    result = await handle_recall_skill(ChatSession(config), {"label": skill})
    return result if isinstance(result, str) else result.content


async def test_factory_skill_recall_uses_the_pinned_helper_after_resume(factory_store, conversation_id, tmp_path, monkeypatch):
    from cowork.coding.skill_layers import SkillLayers
    from cowork.coding.skill_runtime import resolve_factory_graph
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.factory.launches import hosted_skill_runtime
    from cowork.services.skills import SkillService
    from tests.test_factory_skill_layers import skill_md, write

    label = "release-helper"
    settings = get_app_settings()
    monkeypatch.setattr(settings.skill, "root_dir", str(tmp_path / "library"))
    monkeypatch.setattr(settings.coding, "root_dir", str(tmp_path / "coding"))
    monkeypatch.setattr(harness, "links_apply_to", lambda _: False)

    def pin_and_edit():
        own = SkillService(LOCAL_SCOPE)
        write(own.root / "coordinator", text=skill_md(name="coordinator", claims="coordinator",
                                                      metadata={"cowork.requires": label}))
        helper = write(own.root / label, text=skill_md(name=label, claims=None, body="Record the original release."))
        graph = resolve_factory_graph(work_kind=None, flow_agent="coordinator", harness="anton", layers=SkillLayers(own=own))
        hosted_skill_runtime().resolve(conversation_id, None, factory_graph=graph)
        helper.write_text(skill_md(name=label, claims=None, body="Record the edited release."))

    await asyncio.to_thread(pin_and_edit)

    ordinary = await _turn(conversation_id, tmp_path=tmp_path)
    assert "Record the edited release." in await _recall(ordinary, label)
    for _ in range(2):
        _launch(db_uri=factory_store, session_id=conversation_id)
        config = await _turn(conversation_id, tmp_path=tmp_path)
        assert "Record the original release." in await _recall(config, label)
        assert config.settings.skills_extra_roots.index(harness.HOST_SKILLS_DIR) < next(
            i for i, root in enumerate(config.settings.skills_extra_roots) if root.name == "factory-skills"
        )


async def test_anton_build_recalls_its_pinned_role_helpers_and_native_tools(factory_store, conversation_id, tmp_path, monkeypatch):
    from cowork.coding.skill_layers import SkillLayers, pinned_manifest
    from cowork.coding.skill_runtime import resolve_factory_graph
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.factory.launches import hosted_skill_runtime
    from cowork.services.skills import SkillService
    from tests.test_factory_skill_layers import skill_md, write

    try:
        installed_anton_version()
    except AntonTooOld as error:
        pytest.skip(f"Anton writer workspaces require a capable runtime ({error.problem}).")
    settings = get_app_settings()
    monkeypatch.setattr(settings.skill, "root_dir", str(tmp_path / "library"))
    monkeypatch.setattr(settings.coding, "root_dir", str(tmp_path / "coding"))
    own = SkillService(LOCAL_SCOPE)
    write(own.root / "feature", text=skill_md(name="feature", claims="feature", metadata={"cowork.agents": "build: build-alt"}))
    write(own.root / "build-alt", text=skill_md(name="build-alt", claims=None, metadata={"cowork.requires": "build-helper"},
                                                 body="Use the selected Build role."))
    helper = write(own.root / "build-helper", text=skill_md(name="build-helper", claims=None, body="Use the original helper."))
    graph = await asyncio.to_thread(resolve_factory_graph, work_kind="feature", flow_agent="build", harness="anton",
                                    layers=SkillLayers(own=own))
    runtime = hosted_skill_runtime()
    await asyncio.to_thread(runtime.resolve, conversation_id, None, factory_graph=graph)
    _, digest = pinned_manifest(runtime.snapshots / conversation_id)
    folder = tmp_path / "writer"
    folder.mkdir()
    _launch(db_uri=factory_store, session_id=conversation_id, work_item_id="item", flow_agent="build")
    for resumed in (False, True):
        if resumed:
            helper.write_text(skill_md(name="build-helper", claims=None, body="The helper was edited."))
        pinned = verified_anton_skills(conversation_id, digest)
        workspace = AntonTurnWorkspace(folders=(folder,), ports={}, flow_agent="build", pinned_skills=pinned)
        config = await _turn(conversation_id, tmp_path=tmp_path, workspace=workspace)
        assert "Use the selected Build role." in await _recall(config, "build-alt")
        assert "Use the original helper." in await _recall(config, "build-helper")
        assert "request_credentials" in await _recall(config, "connect-datasource")
        assert "# Anton pull requests" in await _recall(config, "anton-git-pr")


async def test_anton_refuses_the_turn_when_a_required_link_cannot_be_created(
    factory_store, conversation_id, tmp_path, monkeypatch,
):
    from cowork.services import skill_links

    _launch(db_uri=factory_store, session_id=conversation_id, work_item_id="item")
    skills = tuple((name, tmp_path / name) for name in ("a-role", "z-helper"))
    for _, path in skills:
        path.mkdir()
    make_link = skill_links._make_dir_link

    def fail_helper(link, target):
        if link.parent.name == "factory-skills" and link.name == "z-helper":
            raise OSError("required helper link failed")
        return make_link(link, target)

    monkeypatch.setattr(skill_links, "_make_dir_link", fail_helper)
    workspace = AntonTurnWorkspace(folders=(tmp_path,), ports={}, flow_agent="start_work", pinned_skills=skills)
    with pytest.raises(OSError, match="required helper link failed"):
        await _turn(conversation_id, tmp_path=tmp_path, workspace=workspace)


async def test_a_work_item_agents_turn_gets_its_tools_and_the_line_on_a_line_of_its_own(
    factory_store, conversation_id, tmp_path,
):
    _launch(db_uri=factory_store, session_id=conversation_id, work_item_id="item")

    config = await _turn(conversation_id, tmp_path=tmp_path)

    assert {"library_write", "resume_card_write", "step_done", "memory_read"} <= _factory_tools(config)
    assert not _factory_tools(config) & {"ask_user", "memory_propose", "work_item_list"}
    assert "\n" + LIBRARY_REPORT_LINE + "\n" in config.system_prompt_context.suffix


async def test_the_line_follows_antons_artifact_rules_in_the_rendered_prompt(factory_store, conversation_id, tmp_path):
    _launch(db_uri=factory_store, session_id=conversation_id, work_item_id="item")
    config = await _turn(conversation_id, tmp_path=tmp_path)

    # Anton's own builder, with the artifact tools Anton registers for a Cowork turn beside the turn's own tools.
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="Monday, December 14, 2026 (UTC)", system_prompt_context=config.system_prompt_context,
        proactive_dashboards=config.proactive_dashboards, act_first=config.act_first, output_dir="/project/out",
        tool_defs=[CREATE_ARTIFACT_TOOL, LIST_ARTIFACTS_TOOL, GENERATE_ARTIFACT_TOOL, *config.tools],
        chart_blocks=True, volatile_marker=True,
    )

    line = prompt.index("\n" + LIBRARY_REPORT_LINE + "\n")
    # Anton's single-call artifact rules sit in the prompt's body. The line follows them in the suffix, after
    # Cowork's artifact workflow, so a file the user asks for still goes to the artifact tools.
    assert prompt.index("For a new report, dashboard") < prompt.index(SESSION_CONTEXT_MARKER) < line
    assert prompt.index("Never write to the legacy `.anton/output/` directory") < line


@pytest.mark.parametrize("work_item_id", ["item", None], ids=["work_item_agent", "coordinator"])
async def test_every_factory_tool_survives_into_the_turns_tool_registry(
    factory_store, conversation_id, tmp_path, work_item_id,
):
    # Anton registers its own tools first and keeps the first tool of a name, so a clash would drop a Factory tool.
    _launch(db_uri=factory_store, session_id=conversation_id, work_item_id=work_item_id)
    config = await _turn(conversation_id, tmp_path=tmp_path)
    scope = agent_scope(db_uri=factory_store, session_id=conversation_id)
    names = {tool.name for tool in agent_tools(scope=scope, session_id=conversation_id)}
    bridged = [tool for tool in config.tools if tool.name in names]

    session = ChatSession(config)
    session._build_tools()
    registered = session.tool_registry.get_tool_defs()

    # No other tool of the turn shares a Factory tool's name, and each Factory tool is the one Anton keeps.
    assert names and sorted(tool.name for tool in bridged) == sorted(names)
    assert all(any(kept is tool for kept in registered) for tool in bridged)


async def test_a_factory_agents_turn_gets_the_tools_and_the_line_and_a_call_reaches_the_registry(
    factory_store, conversation_id, tmp_path,
):
    _launch(db_uri=factory_store, session_id=conversation_id)

    config = await _turn(conversation_id, tmp_path=tmp_path)

    assert {"library_read", "library_write", "resume_card_write", "work_item_list"} <= _factory_tools(config)
    assert "ask_user" not in _factory_tools(config)
    assert LIBRARY_REPORT_LINE in config.system_prompt_context.suffix
    missing = await _dispatch(config, "library_read", {"address": MISSING_PAGE})
    named = await _dispatch(config, "library_write", {
        "kind": "findings", "title": "T", "markdown": "# T", "session_id": "someone-else",
    })
    assert (missing.content, missing.ok) == ("not_found", False)
    assert (named.content, named.ok) == ("invalid_argument", False)


async def test_a_turn_the_agents_records_dont_follow_gets_no_factory_tool(factory_store, conversation_id, tmp_path):
    _launch(db_uri=factory_store, session_id=conversation_id)

    config = await _turn(conversation_id, tmp_path=tmp_path, interactive=False)

    assert _factory_tools(config) == set()
    assert LIBRARY_REPORT_LINE not in config.system_prompt_context.suffix


async def test_a_turn_whose_launch_read_fails_still_answers_with_no_factory_tool_and_no_line(
    factory_store, conversation_id, tmp_path, monkeypatch, caplog,
):
    _launch(db_uri=factory_store, session_id=conversation_id, work_item_id="item")

    def unreadable(**_):
        raise OSError("database is locked")

    # The adapter's read at the turn's start fails. The turn reads no launch of its own, so it gets no tool, as its
    # records get nothing.
    monkeypatch.setattr(anton_events, "read_anton_launch", unreadable)

    with caplog.at_level(logging.WARNING, logger=anton_events.__name__):
        config = await _turn(conversation_id, tmp_path=tmp_path)

    assert _factory_tools(config) == set()
    assert LIBRARY_REPORT_LINE not in config.system_prompt_context.suffix
    warning, = [record for record in caplog.records if record.name == anton_events.__name__]
    assert (warning.levelno, warning.event, warning.operation) == (
        logging.WARNING, "operation_failed", "read_anton_launch",
    )


async def test_a_turns_tools_act_under_the_launch_its_records_name_when_a_relaunch_lands_before_it_builds(
    factory_store, conversation_id, tmp_path,
):
    _launch(db_uri=factory_store, session_id=conversation_id)
    relaunch = partial(_launch, db_uri=factory_store, session_id=conversation_id)

    # The relaunch commits after the adapter read the first launch at the turn's start.
    config = await _turn(conversation_id, tmp_path=tmp_path, before_build=relaunch)

    # The turn's records name the first launch, which the relaunch replaced, so its tools answer as that launch's.
    assert LIBRARY_REPORT_LINE in config.system_prompt_context.suffix
    pinned = await _dispatch(config, "library_read", {"address": MISSING_PAGE})
    assert (pinned.content, pinned.ok) == ("unknown_session", False)
    # The next turn reads the relaunch, and its call reaches the registry.
    later = await _dispatch(await _turn(conversation_id, tmp_path=tmp_path), "library_read", {"address": MISSING_PAGE})
    assert (later.content, later.ok) == ("not_found", False)
