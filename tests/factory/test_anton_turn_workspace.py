"""Factory worktrees in Anton's desktop turn builder and scratchpad teardown."""

import asyncio
import logging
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
from cowork.db.units import DatabaseBusy
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import anton_events, anton_launch
from cowork.factory.anton_launch import AntonTurnWorkspace
from cowork.factory.engine_branch_use import branch_workspace_use, engine_transfer
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.worktree_file_routes import SessionWorkingFolders
from cowork.harnesses.anton_harness import harness
from cowork.harnesses.anton_harness.stream_formatter import TurnContext
from cowork.services.conversations import ConversationService
from tests import test_harness_scratchpad_teardown as teardown
from tests._turns import close_turn, stub_turn_settings

turns = teardown.turns


@pytest.mark.parametrize("flow_agent", ["build", "debug"])
async def test_factory_and_ordinary_turns_build_with_their_own_paths_and_ports(
    factory_home, factory_work_item_project, monkeypatch, flow_agent,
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

    def desktop_policy(**kwargs):
        sandbox_calls.append(kwargs)
        return object()

    monkeypatch.setattr(harness, "build_seatbelt_sandbox", desktop_policy)
    checkout = factory_home.home / "worktrees"
    folders = (checkout / "first", checkout / "second")
    for folder in folders:
        folder.mkdir(parents=True)
    images = factory_home.home / "library" / "p1" / "images"
    images.mkdir(parents=True)
    workspace = AntonTurnWorkspace(
        folders=folders, ports={"APP_PORT": 6142}, flow_agent=flow_agent, read_folders=(images,),
    )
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
                assert "Cowork opens no draft PR for an Anton agent" in skill.declarative_md
        assert factory.workspace_env_overlay == {"APP_PORT": "6142", "PROJECT_ONLY": "yes"}
        assert ordinary.workspace_env_overlay == {"APP_PORT": "4100", "PROJECT_ONLY": "yes"}
        for config, sentence in ((factory, f"working directory is {folders[0]}: "),
                                 (ordinary, f"working directory is {project} — ")):
            assert sentence in config.system_prompt_context.suffix
        assert [(call["project_dir"], call.get("worktree_dirs", ())) for call in sandbox_calls] == [
            (project, folders), (project, ()),
        ]
        # Only the Factory turn reads its project's images/, read-only.
        assert [images in call["read_only_dirs"] for call in sandbox_calls] == [True, False]
        assert saved.model_dump() == before
        # Anton's own state stays in the Project: a checkout's .anton holds only the ignore file the turn writes.
        assert all([path.name for path in (folder / ".anton").iterdir()] == [".gitignore"] for folder in folders)
    finally:
        for turn in built:
            # The temporary Factory home owns the scratch folders for both turns.
            await close_turn(turn.session, None)
            if turn.turn_scratch_dir is not None:
                assert turn.turn_scratch_dir.parent == factory_home.home / "tmp"


def workspace_observer(conversation_id, *, committed=True):
    return SimpleNamespace(launch=SimpleNamespace(scope=SimpleNamespace(session_id=conversation_id)),
                           usage_context=nullcontext, wait_for_opener=lambda: committed)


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
    monkeypatch.setattr(anton_events, "turn_observer", lambda: workspace_observer(key["session_id"]))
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


@pytest.mark.parametrize("factory", [True, False], ids=["factory", "ordinary"])
async def test_a_factory_turn_hands_the_formatter_its_sessions_working_folders(turns, factory_home, monkeypatch, factory):
    """The formatter lists a Factory agent's checkout image by the path the session's worktree file route serves, for
    the account that route serves; an ordinary chat in the same store gets none."""
    store = factory_home.db_uri

    @contextmanager
    def lease(*, db_uri, conversation_id, project_id):
        yield AntonTurnWorkspace(folders=(factory_home.home,), ports={}) if factory else None

    async def stop_worktree_backends(_session):
        return None

    monkeypatch.setattr(teardown._Session, "close_worktree_backends", stop_worktree_backends, raising=False)
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: store)
    monkeypatch.setattr(anton_launch, "anton_turn_workspace", lease)
    monkeypatch.setattr(anton_events, "turn_observer", lambda: workspace_observer("conv-1") if factory else None)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    try:
        events = await teardown._drain(turns.run(teardown._completes))
    finally:
        await chat_session.drain_scratchpad_closes()

    (context,) = [event for event in events if isinstance(event, TurnContext)]
    expected = SessionWorkingFolders(db_uri=store, owner="owner", session_id="conv-1") if factory else None
    assert context.working_folders == expected


@pytest.mark.parametrize("owner", [None, "another-chat", "conv-1"], ids=["no-observer", "another-turn", "uncommitted"])
async def test_factory_turn_without_its_usage_observer_retries_before_provider_construction(
    turns, factory_home, monkeypatch, owner,
):
    released = []
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: factory_home.db_uri)
    monkeypatch.setattr(anton_events, "turn_observer", lambda: workspace_observer(owner, committed=False) if owner else None)

    @contextmanager
    def workspace(**kwargs):
        try:
            yield AntonTurnWorkspace(folders=(factory_home.home,), ports={})
        finally:
            released.append(kwargs["conversation_id"])

    monkeypatch.setattr(anton_launch, "anton_turn_workspace", workspace)
    with pytest.raises(DatabaseBusy) as retry:
        await teardown._drain(turns.run(teardown._completes))
    assert retry.value.status_code == 503
    assert turns.sessions == [] and released == ["conv-1"]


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


async def test_a_failing_factory_close_backs_off_and_warns_once(monkeypatch, caplog):
    """A Factory close that keeps failing keeps its checkout and tries again, each time twice as long after the
    last, up to the cap, and only its first failure logs a warning with its traceback."""
    monkeypatch.setattr(chat_session, "_CLOSE_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(chat_session, "_CLOSE_RETRY_MAX_SECONDS", 0.04)
    loop = asyncio.get_running_loop()
    rounds: list[float] = []
    may_close = False
    closed = asyncio.Event()

    class Manager:
        def __init__(self):
            self.calls = 0

        async def close_all(self):
            # Each round closes twice before it gives up: once, then once more for a pad the first left running.
            self.calls += 1
            if self.calls % 2:
                rounds.append(loop.time())
            if not may_close:
                raise RuntimeError("a pad won't exit")

    async def release():
        closed.set()

    with caplog.at_level(logging.DEBUG, logger="cowork.common.chat_session"):
        try:
            chat_session.close_session_scratchpads(
                SimpleNamespace(_scratchpads=Manager()), owner="stuck pad", after_close=release,
            )
            async with asyncio.timeout(5):
                while len(rounds) < 5:
                    await asyncio.sleep(0.005)
        finally:
            may_close = True
            await asyncio.wait_for(closed.wait(), timeout=2)
            await chat_session.drain_scratchpad_closes()
    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert [(record.getMessage(), record.exc_info is not None) for record in warnings] == [
        ("Closing the scratchpads of stuck pad failed", True),
    ]
    # The waits between the first five rounds, all of which failed.
    waits = [later - earlier for earlier, later in zip(rounds[:5], rounds[1:5])]
    assert all(wait >= expected for wait, expected in zip(waits, (0.01, 0.02, 0.04, 0.04), strict=True)), waits
