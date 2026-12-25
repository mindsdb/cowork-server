"""The local engine takes its Factory identity from a committed launcher event."""

import hashlib
import json
import stat
import sys
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi import Request

from cowork import capability_tokens
from cowork.coding.approvals import ApprovalBroker
from cowork.coding.contracts import CodingSession, SessionCreateRequest, SessionStatus, WorkspaceKind
from cowork.coding.engines.codex_config import prepare_launch
from cowork.coding.engines.registry import CodingEngineRegistry
from cowork.coding.runtime import RuntimeManager
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import engine_mcp, events, token_routes
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.write_path import writer_lock
from tests.support.coding.service_fakes import CREDS, FakeEngine, repository, service_with, wait_for_status


class LocalEngine(FakeEngine):
    id = "codex"

    def open_session(self, **kwargs):
        self.approval_handler = kwargs["approval_handler"]
        return super().open_session(**kwargs)


@pytest.fixture
def store(factory_home, monkeypatch):
    monkeypatch.setattr(capability_tokens, "_records", {})
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


def _launch(*, db_uri, session_id, project_id="project", work_item_id="work", flow_agent="build", **overrides):
    launch = events.SessionLaunching(
        user_id="user", project_id=project_id, session_id=session_id, work_item_id=work_item_id,
        harness="codex_engine", source="launcher",
        data=events.SessionLaunchingData(name="agent", mode="manual", flow_agent=flow_agent),
    )
    return append_event(db_uri=db_uri, event=launch.model_copy(update=overrides)).row.seq


def _task(*, session_id="engine-1", project_id="project"):
    return CodingSession(
        id=session_id, title="Task", engine_id="codex", engine_adapter_version="1", model="m",
        source_path="/source", workspace_path="/workspace", workspace_kind=WorkspaceKind.git_worktree,
        project_id=project_id, skill_roots=[],
    )


def _manager(*, store, engine):
    registry = CodingEngineRegistry()
    registry.register(engine)
    return RuntimeManager(
        store.home / "coding", registry, lambda session_id: lambda method, params: {"task": session_id},
        factory_db_uri=store.db_uri,
    )


def _read_bundle(file):
    data = file.read_bytes()
    if sys.platform == "win32":
        from cowork.factory.windows_mcp import unprotect

        data = unprotect(data)
    return json.loads(data)


def _servers(config):
    launch = prepare_launch(config, Path("/workspace"), "http://localhost")
    return tomllib.loads("\n".join(launch.config_overrides))["mcp_servers"]


@pytest.mark.parametrize(("work_item_id", "flow_agent"), [("work", "build"), (None, "coordinator")])
def test_factory_engine_and_direct_project_task(store, work_item_id, flow_agent):
    engine = LocalEngine()
    manager = _manager(store=store, engine=engine)
    task = _task()
    seq = _launch(db_uri=store.db_uri, session_id=task.id, work_item_id=work_item_id, flow_agent=flow_agent)
    folder = store.home / "factory" / "sessions" / task.id
    try:
        runtime = manager.open(task, CREDS)
        assert manager.open(task, CREDS) is runtime
        assert engine.approval_handler("item/commandExecution/requestApproval", {}) == {"task": task.id}
        config = engine.configs[-1]
        launch = prepare_launch(config, Path("/workspace"), "http://localhost")
        servers = _servers(config)
        assert set(servers) == {"cowork"}
        assert "read GitHub and Linear through the cowork MCP server" in launch.thread_params["developerInstructions"]
        token_file = folder / "tokens.json"
        if sys.platform != "win32":
            assert stat.S_IMODE(folder.stat().st_mode) == 0o700
            assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
        bundle = _read_bundle(token_file)
        assert bundle["runtime_owned"] is True
        token = bundle["mcp"]
        prefix = ["-I", "-m", "cowork.factory.windows_mcp"] if sys.platform == "win32" else []
        assert servers["cowork"] == {
            "command": sys.executable if sys.platform == "win32" else str(store.home / "bin" / "cowork-mcp"),
            "args": [*prefix, str(folder), hashlib.sha256(token.encode()).hexdigest()],
            "enabled": True, "required": True, "startup_timeout_sec": 30, "tool_timeout_sec": 86_400,
            "default_tools_approval_mode": "approve",
        }
        if sys.platform == "win32":
            assert token.encode() not in token_file.read_bytes()
        assert token not in repr((config, launch))
        record = capability_tokens.lookup(token=token, db_uri=store.db_uri)
        assert record.session_id == task.id
        assert record.scope.user_id == "user"
        assert record.scope.project_id == "project"
        assert record.scope.flow_agent == flow_agent
        assert record.scope.launch_seq == seq
        runtime.close()
        manager.discard_if_closed(task.id, runtime)
        assert capability_tokens.lookup(token=token, db_uri=store.db_uri) is None
        assert not token_file.exists()
        manager.open(task, CREDS)
        current = _read_bundle(token_file)["mcp"]
        assert current != token
        manager.close_session(task.id)
        assert capability_tokens.lookup(token=current, db_uri=store.db_uri) is None
        assert not token_file.exists()
        direct = _task(session_id="direct-1")
        manager.open(direct, CREDS)
        config = engine.configs[-1]
        assert set(_servers(config)) == {"mindshub_code"}
        assert not (folder.parent / direct.id).exists()
    finally:
        manager.close_all()


def test_factory_task_needs_both_its_store_and_committed_launch(store):
    task = _task().model_copy(update={"factory_owned": True})
    for uri, reason in ((None, "requires the local Factory store"), (store.db_uri, "no committed engine launch")):
        with pytest.raises(RuntimeError, match=reason), engine_mcp.engine_mcp_server(db_uri=uri, session=task):
            pytest.fail("an unbound Factory task opened")


def test_approval_time_fork_leaves_factory_credentials_with_parent(store):
    engine = LocalEngine()
    manager = _manager(store=store, engine=engine)
    parent = _task()
    parent.engine_session_id = "parent-thread"
    parent.pending_approval = ApprovalBroker.describe("item/commandExecution/requestApproval", {})
    child = _task(session_id="child")
    _launch(db_uri=store.db_uri, session_id=parent.id)
    folder = store.home / "factory" / "sessions"
    try:
        runtime = manager.open(parent, CREDS)
        parent_requests = engine.approval_handler
        parent_token = _read_bundle(folder / parent.id / "tokens.json")["mcp"]
        with manager.session_lock(parent.id), manager.fork_thread(parent=parent, child=child, credentials=CREDS) as thread:
            child.engine_session_id = thread
            writer = engine.configs[-1]
            assert writer.fork_from_thread_id == parent.engine_session_id
            assert writer.factory_mcp is None
            assert not writer.project_linked
            assert engine.approval_handler("item/commandExecution/requestApproval", {}) == {"task": child.id}
            assert capability_tokens.lookup(token=writer.inference_api_key, db_uri=None).session_id == child.id
        assert capability_tokens.lookup(token=writer.inference_api_key, db_uri=None) is None
        assert capability_tokens.lookup(token=parent_token, db_uri=store.db_uri).session_id == parent.id
        assert manager.open(parent, CREDS) is runtime
        assert parent_requests("item/commandExecution/requestApproval", {}) == {"task": parent.id}
        manager.open(child, CREDS)
        assert set(_servers(engine.configs[-1])) == {"mindshub_code"}
        assert not (folder / child.id).exists()
    finally:
        manager.close_all()


def test_non_launcher_event_does_not_claim_a_direct_task(store):
    engine = LocalEngine()
    manager = _manager(store=store, engine=engine)
    task = _task()
    _launch(session_id=task.id, db_uri=store.db_uri, source="engine")
    try:
        manager.open(task, CREDS)
        assert set(_servers(engine.configs[-1])) == {"mindshub_code"}
        assert not (store.home / "factory" / "sessions").exists()
    finally:
        manager.close_all()


@pytest.mark.parametrize("changes", [
    {"harness": "claude_code"}, {"work_item_id": None}, {"project_id": "another"},
])
def test_conflicting_factory_launch_cannot_open_as_a_direct_task(store, changes):
    engine = LocalEngine()
    manager = _manager(store=store, engine=engine)
    task = _task()
    _launch(session_id=task.id, db_uri=store.db_uri, **changes)
    try:
        with pytest.raises(RuntimeError, match="Factory"):
            manager.open(task, CREDS)
        assert not engine.configs
        assert not (store.home / "factory" / "sessions").exists()
    finally:
        manager.close_all()


def test_first_engine_open_waits_for_its_launcher_to_commit(store, tmp_path, monkeypatch):
    engine = LocalEngine()
    service = service_with(tmp_path, engine, factory_db_uri=store.db_uri)
    waiting = threading.Event()
    real_lock = engine_mcp.writer_lock

    def track_lock(**kwargs):
        waiting.set()
        return real_lock(**kwargs)

    monkeypatch.setattr(engine_mcp, "writer_lock", track_lock)
    with writer_lock(db_uri=store.db_uri):
        created = service.create_session(
            SessionCreateRequest(path=str(repository(tmp_path)), prompt="Help with this task"),
            CREDS, engine.id, "gpt",
        )
        assert waiting.wait(timeout=5)
        assert not engine.opened.is_set()
        _launch(session_id=created.id, db_uri=store.db_uri)
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.configs[-1].factory_mcp.args[-2] == str(store.home / "factory" / "sessions" / created.id)
    assert set(_servers(engine.configs[-1])) == {"cowork"}
    service.close_all()


def test_server_open_failure_revokes_mcp_and_removes_its_file(store):
    engine = LocalEngine()
    manager = _manager(store=store, engine=engine)
    task = _task()
    _launch(session_id=task.id, db_uri=store.db_uri)
    folder = store.home / "factory" / "sessions" / task.id
    seen = []

    def fail_open(**_):
        token = _read_bundle(folder / "tokens.json")["mcp"]
        assert capability_tokens.lookup(token=token, db_uri=store.db_uri)
        seen.append(token)
        raise RuntimeError("engine failed")

    engine.open_session = fail_open
    with pytest.raises(RuntimeError, match="engine failed"):
        manager.open(task, CREDS)
    assert capability_tokens.lookup(token=seen[0], db_uri=store.db_uri) is None
    assert not (folder / "tokens.json").exists()
    assert not capability_tokens._records


def test_ending_a_launch_before_reopen_does_not_mint_another_token(store):
    engine = LocalEngine()
    manager = _manager(store=store, engine=engine)
    task = _task()
    _launch(session_id=task.id, db_uri=store.db_uri)
    manager.open(task, CREDS)
    manager.close_session(task.id)
    append_event(db_uri=store.db_uri, event=events.SessionEnded(
        user_id="user", project_id=task.project_id, session_id=task.id, harness="codex_engine",
        source="launcher", data=events.ReasonData(reason="ended"),
    ))
    try:
        with pytest.raises(RuntimeError, match="no active Codex engine launch"):
            manager.open(task, CREDS)
        assert len(engine.configs) == 1
        assert not (store.home / "factory" / "sessions" / task.id / "tokens.json").exists()
    finally:
        manager.close_all()


@pytest.mark.parametrize("change", [{"user_id": "another"}, {"work_item_id": "another"}])
def test_a_replaced_factory_agent_cannot_reuse_the_original_engine_thread(store, change):
    engine = LocalEngine()
    manager = _manager(store=store, engine=engine)
    task = _task()
    try:
        _launch(session_id=task.id, db_uri=store.db_uri)
        original = manager.open_for_turn(task, CREDS)
        _launch(session_id=task.id, db_uri=store.db_uri, **change)
        with pytest.raises(RuntimeError, match="different Factory agent"):
            manager.open_for_turn(task, CREDS)
        assert not original.is_closed
        assert engine.existing_ids == [None]
    finally:
        manager.close_all()


def test_old_runtime_close_preserves_replacement_engine_credentials(store):
    first_engine, second_engine = LocalEngine(), LocalEngine()
    first = _manager(store=store, engine=first_engine)
    second = _manager(store=store, engine=second_engine)
    task = _task()
    file = store.home / "factory" / "sessions" / task.id / "tokens.json"
    try:
        first_seq = _launch(session_id=task.id, db_uri=store.db_uri)
        first.open(task, CREDS)
        first_token = _read_bundle(file)["mcp"]
        assert capability_tokens.lookup(token=first_token, db_uri=store.db_uri).scope.launch_seq == first_seq
        second_seq = _launch(session_id=task.id, db_uri=store.db_uri)
        second.open(task, CREDS)
        second_token = _read_bundle(file)["mcp"]
        for engine, token in ((first_engine, first_token), (second_engine, second_token)):
            assert engine.configs[0].factory_mcp.args[-2:] == (str(file.parent), hashlib.sha256(token.encode()).hexdigest())
        first.close_all()
        assert capability_tokens.lookup(token=first_token, db_uri=store.db_uri) is None
        assert capability_tokens.lookup(token=first_engine.configs[0].inference_api_key, db_uri=None) is None
        assert _read_bundle(file)["mcp"] == second_token
        assert capability_tokens.lookup(token=second_token, db_uri=store.db_uri).scope.launch_seq == second_seq
        assert capability_tokens.lookup(token=second_engine.configs[0].inference_api_key, db_uri=None)
    finally:
        first.close_all()
        second.close_all()


def test_engine_close_preserves_replacement_hosted_launch(store):
    manager = _manager(store=store, engine=LocalEngine())
    task = _task()
    _launch(session_id=task.id, db_uri=store.db_uri)
    manager.open(task, CREDS)
    file = store.home / "factory" / "sessions" / task.id / "tokens.json"
    token = _read_bundle(file)["mcp"]
    scope = capability_tokens.lookup(token=token, db_uri=store.db_uri).scope
    seq = _launch(session_id=task.id, db_uri=store.db_uri, harness="claude_code")
    replacement = capability_tokens.mint(
        purpose="mcp", session_id=task.id, scope=replace(scope, harness="claude_code", launch_seq=seq),
    )
    manager.close_all()
    assert capability_tokens.lookup(token=replacement, db_uri=store.db_uri).expires_at is None


@pytest.mark.parametrize("unconditional_close", [False, True], ids=["matching-sequence", "all-launches"])
def test_stale_hosted_close_preserves_replacement_engine(store, unconditional_close):
    task = _task()
    manager = _manager(store=store, engine=LocalEngine())
    hosted_seq = _launch(session_id=task.id, db_uri=store.db_uri, harness="claude_code")
    hook = "hosted-hook"
    registration = token_routes.put_tokens(
        session_id=task.id, db_uri=store.db_uri, launch_seq=hosted_seq, request=Request({"type": "http", "headers": []}),
        body=token_routes.SessionHashes({"hooks": hashlib.sha256(hook.encode()).hexdigest()}),
    )
    assert registration.status_code == 204
    try:
        engine_seq = _launch(session_id=task.id, db_uri=store.db_uri)
        manager.open(task, CREDS)
        file = store.home / "factory" / "sessions" / task.id / "tokens.json"
        token = _read_bundle(file)["mcp"]
        # The hosted DELETE read its launch sequence before the engine opened.
        assert capability_tokens.revoke_session(session_id=task.id, db_uri=store.db_uri, launch_seq=hosted_seq) == 1
        assert capability_tokens.lookup(token=hook, db_uri=store.db_uri).expires_at is not None
        assert capability_tokens.lookup(token=token, db_uri=store.db_uri).scope.launch_seq == engine_seq
        capability_tokens.revoke_session(
            session_id=task.id, db_uri=store.db_uri, launch_seq=None if unconditional_close else engine_seq,
        )
        assert capability_tokens.lookup(token=token, db_uri=store.db_uri) is None
    finally:
        manager.close_all()


def test_shutdown_during_open_revokes_the_token_and_removes_its_file(store):
    engine = LocalEngine(block_open=True)
    manager = _manager(store=store, engine=engine)
    task = _task()
    _launch(session_id=task.id, db_uri=store.db_uri)
    with ThreadPoolExecutor(max_workers=1) as executor:
        opening = executor.submit(manager.open, task, CREDS)
        try:
            assert engine.opened.wait(timeout=3)
            file = store.home / "factory" / "sessions" / task.id / "tokens.json"
            token = _read_bundle(file)["mcp"]
            assert capability_tokens.lookup(token=token, db_uri=store.db_uri)
            manager.close_all()
        finally:
            engine.release_open.set()
        with pytest.raises(RuntimeError, match="shutting down"):
            opening.result(timeout=3)
    assert not file.exists()
    assert capability_tokens.lookup(token=token, db_uri=store.db_uri) is None


def test_a_link_in_place_of_the_session_folder_is_refused(store, tmp_path):
    manager = _manager(store=store, engine=LocalEngine())
    task = _task()
    _launch(session_id=task.id, db_uri=store.db_uri)
    sessions = store.home / "factory" / "sessions"
    sessions.mkdir(parents=True)
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(tmp_path), str(sessions / task.id))
    else:
        (sessions / task.id).symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError):
        manager.open(task, CREDS)
    assert not (tmp_path / "tokens.json").exists()
    assert not capability_tokens._records


def test_ordinary_desktop_store_and_shared_modes(empty_factory_database, factory_home, monkeypatch):
    assert engine_mcp.desktop_engine_store() is None
    with factory_home.connect():
        pass
    assert engine_mcp.desktop_engine_store() is None
    run_factory_migrations(db_uri=factory_home.db_uri)
    assert engine_mcp.desktop_engine_store() == factory_home.db_uri
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "true")
    get_app_settings.cache_clear()
    assert engine_mcp.desktop_engine_store() is None
