"""Factory worktrees in Anton's desktop turn builder and scratchpad teardown."""

import asyncio
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from anton.core import session as anton_session
from anton.core.memory.skills import SkillStore
from sqlmodel import SQLModel

from cowork.coding.control_errors import StateConflict
from cowork.common import chat_session
from cowork.common.settings import user_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import anton_events, anton_launch
from cowork.factory.anton_launch import AntonTurnWorkspace
from cowork.factory.engine_branch_use import branch_workspace_use, engine_transfer
from cowork.harnesses.anton_harness import harness
from cowork.services.conversations import ConversationService
from tests import test_harness_scratchpad_teardown as teardown
from tests._turns import close_turn, stub_turn_settings

turns = teardown.turns


async def test_factory_and_ordinary_turns_build_with_their_own_paths_ports_and_approvals(
    factory_home, factory_work_item_project, monkeypatch,
):
    stub_turn_settings(monkeypatch)
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))
    monkeypatch.setattr("anton.core.datasources.data_vault.LocalDataVault", None)
    monkeypatch.setenv("ANTON_WRITE_APPROVAL", "false")
    saved = user_settings.get_user_settings()
    before = saved.model_dump()
    # The server still runs ordinary chats with its older locked Anton. Exercise
    # the paired config contract there too, using the real config when installed.
    if "worktree_dirs" not in anton_session.ChatSessionConfig.__dataclass_fields__:
        @dataclass
        class PairedConfig(anton_session.ChatSessionConfig):
            cell_working_directory: Path | None = field(default=None, kw_only=True)
            worktree_dirs: tuple[Path, ...] = field(default=(), kw_only=True)

        monkeypatch.setattr(anton_session, "ChatSessionConfig", PairedConfig)

    sandbox_calls = []
    approval_calls = []
    elicitor = harness.build_elicitor

    def desktop_policy(**kwargs):
        sandbox_calls.append(kwargs)
        return object()

    def turn_elicitor(conversation_id, *, interactive, write_approval):
        approval_calls.append(write_approval)
        return elicitor(conversation_id, interactive=interactive, write_approval=write_approval)

    monkeypatch.setattr(harness, "build_seatbelt_sandbox", desktop_policy)
    monkeypatch.setattr(harness, "build_elicitor", turn_elicitor)
    checkout = factory_home.home / "worktrees"
    folders = (checkout / "first", checkout / "second")
    for folder in folders:
        folder.mkdir(parents=True)
    workspace = AntonTurnWorkspace(folders=folders, ports={"APP_PORT": 6142}, flow_agent="build")
    built = []
    try:
        with db_session.get_open_session(factory_home.db_uri) as db:
            service = ConversationService(ScopedSession(db, LOCAL_SCOPE))
            for resolved in (workspace, None):
                chat = service.create_conversation(topic="Turn", project_id=UUID(factory_work_item_project), harness="anton")
                project = Path(chat.project.path)
                dotenv = project / ".anton" / ".env"
                if resolved is workspace:
                    dotenv.parent.mkdir(parents=True, exist_ok=True)
                    dotenv.write_text("APP_PORT=4100\nPROJECT_ONLY=yes\n")
                built.append(await harness.AntonHarness()._build_chat_session(chat, factory_workspace=resolved))

        factory, ordinary = (turn.session for turn in built)
        assert factory.workspace.base == ordinary.workspace.base == project
        assert factory.cell_working_directory == folders[0]
        assert ordinary.cell_working_directory is None
        assert factory.worktree_dirs == folders
        assert ordinary.worktree_dirs == ()
        for config, has_git_skill in ((factory, True), (ordinary, False)):
            store = SkillStore(root=config.settings.skills_root, extra_roots=config.settings.skills_extra_roots)
            skill = store.load("anton-git-pr")
            assert (skill is not None) == has_git_skill
            if skill:
                assert "pr_create_draft" in skill.declarative_md
        assert factory.workspace_env_overlay == {"APP_PORT": "6142", "PROJECT_ONLY": "yes"}
        assert ordinary.workspace_env_overlay == {"APP_PORT": "4100", "PROJECT_ONLY": "yes"}
        for config, directory in ((factory, folders[0]), (ordinary, project)):
            assert f"working directory is {directory}." in config.system_prompt_context.suffix
        assert [(call["project_dir"], call.get("worktree_dirs", ())) for call in sandbox_calls] == [
            (project, folders), (project, ()),
        ]
        assert approval_calls == [True, False]
        assert saved.model_dump() == before
        assert all(not (folder / ".anton").exists() for folder in folders)
    finally:
        for turn in built:
            # The temporary Factory home owns the scratch folders for both turns.
            await close_turn(turn.session, None)
            if turn.turn_scratch_dir is not None:
                assert turn.turn_scratch_dir.parent == factory_home.home / "tmp"


@pytest.mark.parametrize("failure", [False, True], ids=["completed", "failed"])
async def test_factory_branch_transfer_waits_for_scratchpad_exit(turns, factory_home, monkeypatch, failure):
    # The teardown fixture supplies the harness with a real child blocked on stdin.
    # Give that turn a branch lease, and keep its close in progress past the reply.
    store = factory_home.db_uri
    key = {"db_uri": store, "session_id": "conv-1"}
    may_close = asyncio.Event()
    close_started = asyncio.Event()
    close = teardown._ChildPad.close
    backend_closing = asyncio.Event()
    may_stop_backend = asyncio.Event()

    async def stop_worktree_backends(session):
        backend_closing.set()
        await may_stop_backend.wait()
        backend = session._tracked_backends["dash"]["proc"]
        backend.terminate()
        await backend.wait()

    monkeypatch.setattr(teardown._Session, "close_worktree_backends", stop_worktree_backends, raising=False)

    async def delayed_close(pad):
        close_started.set()
        await may_close.wait()
        await close(pad)

    @contextmanager
    def lease(*, db_uri, conversation_id, project_id):
        assert (db_uri, conversation_id, project_id) == (store, key["session_id"], "proj-1")
        with branch_workspace_use(**key):
            yield AntonTurnWorkspace(folders=(factory_home.home,), ports={})

    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: store)
    monkeypatch.setattr(anton_launch, "anton_turn_workspace", lease)
    monkeypatch.setattr(teardown._ChildPad, "close", delayed_close)
    try:
        with pytest.raises(RuntimeError, match="model call failed") if failure else nullcontext():
            await teardown._drain(turns.run(teardown._raises if failure else teardown._completes))
        await asyncio.wait_for(close_started.wait(), teardown.EXIT_BOUND_S)
        assert turns.pads[0].proc.returncode is None
        with pytest.raises(StateConflict), engine_transfer(**key):
            pytest.fail("the worktree was transferred while its scratchpad was still running")
        may_close.set()
        await asyncio.wait_for(backend_closing.wait(), teardown.EXIT_BOUND_S)
        assert turns.pads[0].proc.returncode is not None
        backend = turns.sessions[0]._tracked_backends["dash"]["proc"]
        assert backend.returncode is None
        with pytest.raises(StateConflict), engine_transfer(**key):
            pytest.fail("the worktree was transferred while its artifact backend was still running")
    finally:
        may_close.set()
        may_stop_backend.set()
        await chat_session.drain_scratchpad_closes()
    with engine_transfer(**key):
        assert backend.returncode is not None


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError], ids=["error", "cancelled"])
async def test_second_pad_keeps_the_checkout_after_interrupted_cleanup(factory_home, failure, monkeypatch):
    monkeypatch.setattr(chat_session, "_CLOSE_RETRY_SECONDS", 0.02)
    released = asyncio.Event()
    key = {"db_uri": factory_home.db_uri, "session_id": "factory-agent"}
    lease = branch_workspace_use(**key)
    lease.__enter__()
    closed = []
    may_close_second = False

    class Manager:
        async def close_all(self):
            if "first" not in closed:
                closed.append("first")
            if not may_close_second:
                raise failure("second pad is still running")
            closed.append("second")

    async def release():
        assert closed == ["first", "second"]
        lease.__exit__(None, None, None)
        released.set()

    try:
        task = chat_session.close_session_scratchpads(
            SimpleNamespace(_scratchpads=Manager()), owner="two pads", after_close=release,
        )
        await asyncio.wait([task])
        assert task.cancelled() or isinstance(task.exception(), RuntimeError)
        assert closed == ["first"]
        with pytest.raises(StateConflict), engine_transfer(**key):
            pytest.fail("The second pad still holds this agent's checkout")
        may_close_second = True
        await asyncio.wait_for(released.wait(), timeout=2)
    finally:
        may_close_second = True
        await chat_session.drain_scratchpad_closes()
    with engine_transfer(**key):
        assert closed == ["first", "second"]
