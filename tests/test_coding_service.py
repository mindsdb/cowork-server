from __future__ import annotations

import concurrent.futures
import contextlib
import itertools
import logging
import subprocess
import sys
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.testclient import TestClient

from tests.support.coding.service_fakes import (
    CREDS,
    copy_folders_without_git,
    FakeEngine,
    FakeSession,
    git,
    repository,
    service_with,
    wait_for_run_to_follow,
    wait_for_status,
    wait_for_turn_thread,
    wait_for_workspace,
    wait_for_steerable_turn,
    wait_for_steers,
)

from cowork.coding.engines.base import SteerOutcome
from cowork.coding.session_factory import FactoryTaskWorkspace
from cowork.coding.engines.codex_events import map_codex_notification
from cowork.coding.contracts import (
    CancelTurnRequest,
    CodingEvent,
    CodingSession,
    DeliveryRecord,
    EventType,
    InputReference,
    PendingApproval,
    PermissionMode,
    QueuedInstruction,
    QueueRunRequest,
    SessionCreateRequest,
    SessionStatus,
    SessionUpdateRequest,
    SourceContext,
    TaskCapabilities,
    TaskWorkspace,
    TerminalPage,
    TerminalStatus,
    TerminalTab,
    WorkspaceKind,
    utc_now,
    WorkspaceMode,
)
from cowork.api.v1.endpoints import coding
from cowork.api.v1.endpoints.guards import require_local
from cowork.coding.context import is_context_exhaustion_error
from cowork.coding.control_errors import NoActiveTurn, StateConflict, WaitStopped, WrapUpInstruction
from cowork.factory.input_contracts import EngineSubmission
from cowork.coding.control_models import (
    CodeTask,
    Computer,
    ComputerCapabilities,
    ComputerStatus,
    RunStatus,
    RuntimeEvent,
    TaskCapability,
    TaskRun,
    WorkspaceStatus,
)
from cowork.db.scoped import get_tenant_scope
from cowork.db.session import get_session
from cowork.coding.project_models import (
    DraftPullRequestRequest,
    DraftPullRequestSpec,
    ProjectCommand,
    ProjectCreateRequest,
    ProjectFolder,
    ProjectEnvironment,
    ProjectUpdateRequest,
    PublishRequest,
    PullRequestActionRequest,
    CodeProject,
    LocalFolderResource,
    RepositoryResource,
)
from cowork.coding.project_service import CodeProjectService
from cowork.coding.remote_execution import RemoteExecutionCoordinator
from cowork.coding import service as coding_service_module
from cowork.coding.store import CodingStore
from cowork.coding.turns import EventBuffer, finish_turn, mark_running, terminal_status
from cowork.coding.workspace import WorkspaceError

#: How long a test waits for the fake engine to start. The wait returns as soon as it starts; a loaded CI
#: runner can take more than a second (shard 14 of cowork-server#1170).
ENGINE_START_TIMEOUT = 10


pytestmark = pytest.mark.usefixtures("desktop_project_catalogue")


def test_event_buffer_preserves_terminal_phase_when_coalescing_deltas() -> None:
    emitted: list[CodingEvent] = []
    buffer = EventBuffer(emitted.append)
    buffer.add(CodingEvent(type=EventType.command, title="Run tests", phase="started", item_id="cmd-1"))
    buffer.add(CodingEvent(type=EventType.command, text="tests passed", phase="progress", item_id="cmd-1"))
    buffer.add(CodingEvent(type=EventType.command, title="Run tests", phase="completed", item_id="cmd-1"))
    buffer.flush()

    assert len(emitted) == 1
    assert emitted[0].phase == "completed"
    assert emitted[0].title == "Run tests"
    assert emitted[0].text == "tests passed"


def test_terminal_status_distinguishes_interruption_from_user_cancel() -> None:
    assert terminal_status("interrupted", cancel_requested=False) == SessionStatus.interrupted
    assert terminal_status("interrupted", cancel_requested=True) == SessionStatus.cancelled


@pytest.mark.parametrize(
    "message",
    [
        "maximum context length exceeded",
        "context_length_exceeded",
        "too many tokens for this request",
        "the model context window limit reached",
        "ran out of room in the model's context window",
    ],
)
def test_context_exhaustion_errors_are_recognized(message: str) -> None:
    assert is_context_exhaustion_error(message)


def test_unrelated_engine_failures_are_not_treated_as_context_exhaustion() -> None:
    assert not is_context_exhaustion_error("adapter stream disconnected")


def test_task_creation_requires_exactly_one_project_or_folder() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        SessionCreateRequest(prompt="Build it")
    with pytest.raises(ValueError, match="exactly one"):
        SessionCreateRequest(path="/folder", project_id="project", prompt="Build it")


def test_service_startup_survives_a_task_referencing_an_invalid_project(
    tmp_path: Path,
    monkeypatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    root = tmp_path / "coding"
    CodingStore(root).save_session(CodingSession(
        id="task-with-invalid-project",
        title="Recover this task",
        engine_id="fake",
        engine_adapter_version="1",
        model="fake-model",
        status=SessionStatus.completed,
        project_id="invalid-project",
        source_path=str(workspace),
        workspace_path=str(workspace),
        workspace_kind=WorkspaceKind.local_copy,
    ))
    original_get = CodeProjectService.get

    def invalid_project(self, project_id: str):
        if project_id == "invalid-project":
            raise ValueError("stored project no longer passes validation")
        return original_get(self, project_id)

    monkeypatch.setattr(CodeProjectService, "get", invalid_project)

    service = service_with(tmp_path, FakeEngine())

    assert service.get_session("task-with-invalid-project").project_id == "invalid-project"


def stored_local_session(tmp_path: Path, status: SessionStatus) -> CodingSession:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = CodingSession(
        id="stored-task",
        title="Stored task",
        engine_id="fake",
        engine_adapter_version="1",
        model="fake-model",
        status=status,
        source_path=str(workspace),
        workspace_path=str(workspace),
        workspace_kind=WorkspaceKind.local_copy,
    )
    CodingStore(tmp_path / "coding").save_session(session)
    return session


@pytest.mark.parametrize("during_open", [False, True], ids=["idle", "during-open"])
def test_disconnect_retires_only_its_runtime_credentials(tmp_path, monkeypatch, during_open):
    from cowork import capability_tokens

    task = stored_local_session(tmp_path, SessionStatus.completed).model_copy(update={"skill_roots": []})
    engine = FakeEngine()
    manager = service_with(tmp_path, engine).runtimes
    opened = []
    open_session = engine.open_session

    def tracked_open(**kwargs):
        runtime = open_session(**kwargs)
        opened.append((runtime, kwargs["on_closed"], kwargs["config"].inference_api_key))
        if during_open and len(opened) == 1:
            runtime.close()
        return runtime

    monkeypatch.setattr(engine, "open_session", tracked_open)
    if during_open:
        with pytest.raises(RuntimeError, match="disconnected during startup"):
            manager.open(task, CREDS)
    else:
        runtime = manager.open(task, CREDS)
        assert capability_tokens.verify(token=opened[0][2], purpose="inference") is not None
        runtime.close()

    old, notify_closed, old_token = opened[0]
    assert capability_tokens.verify(token=old_token, purpose="inference") is None
    replacement = manager.open(task, CREDS)
    notify_closed(old)
    assert manager.open(task, CREDS) is replacement
    assert capability_tokens.verify(token=opened[1][2], purpose="inference") is not None


def test_concurrent_first_requests_share_one_coding_service(monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.factory import engine_mcp

    built: list[object] = []
    stores: list[str] = []

    def desktop_store() -> str:
        uri = "sqlite:///factory.db"
        stores.append(uri)
        return uri

    class SlowService:
        def __init__(self, _root: Path, *, factory_db_uri: str | None) -> None:
            assert factory_db_uri == "sqlite:///factory.db"
            time.sleep(0.05)
            built.append(self)

    monkeypatch.setattr(coding_service_module, "CodingService", SlowService)
    monkeypatch.setattr(engine_mcp, "desktop_engine_store", desktop_store)
    monkeypatch.setattr(
        coding_service_module,
        "get_app_settings",
        lambda: SimpleNamespace(coding=SimpleNamespace(root_dir="unused")),
    )
    coding_service_module.get_coding_service.cache_clear()
    try:
        barrier = threading.Barrier(8)

        def first_request() -> object:
            barrier.wait()
            return coding_service_module.get_coding_service()

        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            services = list(pool.map(lambda _: first_request(), range(8)))
    finally:
        coding_service_module.get_coding_service.cache_clear()

    assert len(built) == 1
    assert len(stores) == 1
    assert all(item is built[0] for item in services)


def test_task_bound_to_a_duplicate_local_computer_recovers_on_restart(tmp_path: Path) -> None:
    session = stored_local_session(tmp_path, SessionStatus.completed)
    service = service_with(tmp_path, FakeEngine())
    local_id = service.control.local_computer.id
    remote, _ = service.control.register_runtime(
        service.control.issue_registration_token(),
        "Build computer",
        service.control.local_computer.capabilities,
    )
    # Reproduce what a lost first-start race left behind: a second local
    # record that never heartbeats, with the task and a project folder on it.
    duplicate = service.control.store.save_computer(Computer(
        id="computer-duplicate",
        name="This computer",
        is_local=True,
        status=ComputerStatus.offline,
        capabilities=service.control.local_computer.capabilities,
    ))
    bound = service.get_session(session.id)
    service.control.store.update_run(bound.run_id, lambda run: setattr(run, "computer_id", duplicate.id))
    for workspace in service.control.store.list_workspaces(bound.run_id):
        workspace.computer_id = duplicate.id
        service.control.store.save_workspace(workspace)
    service.store.save_session(
        service.store.load_session(session.id).model_copy(update={"computer_id": duplicate.id}),
        touch_updated_at=False,
    )
    service.project_store.save(CodeProject(
        id="stranded-project",
        name="Stranded",
        resources=[LocalFolderResource(id="notes", name="Notes", path=str(tmp_path), computer_id=duplicate.id)],
    ))
    service.close_all()

    restarted = service_with(tmp_path, FakeEngine())

    recovered = restarted.get_session(session.id)
    assert restarted.control.local_computer.id == local_id
    assert recovered.computer_id == local_id
    assert recovered.computer_is_local
    assert recovered.computer_status == "online"
    assert restarted.control.continue_task(recovered.task_id, recovered.run_id).computer_id == local_id
    assert restarted.project_store.get("stranded-project").resources[0].computer_id == local_id
    listed = {item.id: item for item in restarted.control.list_computers().items}
    assert [item.id for item in listed.values() if item.is_local] == [local_id]
    assert remote.id in listed


def test_repaired_project_task_can_fork_without_expanding_its_frozen_scope(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Scoped", default_engine_id="fake", default_model="fake-model",
        folders=[ProjectFolder(id="repo", name="Repo", path=str(repo))],
        environment=ProjectEnvironment(port_names=[]),
    ))
    session = service.create_session(
        SessionCreateRequest(project_id=project.id, prompt="Go", workspace_mode=WorkspaceMode.in_place),
        CREDS, "fake", "fake-model",
    )
    session = wait_for_status(service, session.id, SessionStatus.completed)
    snapshot = service.control.store.get_task(session.task_id).execution_project.model_dump(mode="json")
    old_id = service.control.local_computer.id
    # A newer live project must not replace the task's frozen resources.
    changed = service.project_store.get(project.id)
    changed.resources.append(LocalFolderResource(id="later", name="Later", path=str(tmp_path), computer_id=old_id))
    service.project_store.save(changed)
    service.close_all()
    (service.control.root / "control" / "local-computer-id").write_text("computer-survivor\n")

    for _ in range(2):
        service = service_with(tmp_path, FakeEngine())
        repaired = service.control.store.get_task(session.task_id).execution_project.model_dump(mode="json")
        expected = {**snapshot, "resources": [
            {**resource, "computer_id": "computer-survivor"} for resource in snapshot["resources"]
        ]}
        assert repaired == expected
        child = service.fork_session(session.id, CREDS)
        assert child.computer_id == "computer-survivor"
        assert child.resource_ids == ["repo"]
        service.close_all()


def test_finishing_a_turn_with_a_pending_approval_completes_the_run(tmp_path: Path) -> None:
    session = stored_local_session(tmp_path, SessionStatus.ready)
    service = service_with(tmp_path, FakeEngine())
    pending = PendingApproval(id="approval-1", method="command", kind="command", title="Run it", detail="ls", risk="low", scope="once")
    service._emit(session.id, CodingEvent(type=EventType.session, phase="started"), mark_running)
    service._emit(session.id, CodingEvent(type=EventType.approval, phase="pending"), lambda current: service._open_approval(current, pending))
    run_id = service.get_session(session.id).run_id
    assert service.control.store.get_run(run_id).status == RunStatus.awaiting_approval

    service._emit(session.id, CodingEvent(type=EventType.session, phase="completed"), lambda current: finish_turn(current, SessionStatus.completed))

    assert service.control.store.get_run(run_id).status == RunStatus.completed
    assert service.get_session(session.id).pending_approval is None


def test_invalid_run_transition_during_emit_is_logged_with_both_statuses(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    session = stored_local_session(tmp_path, SessionStatus.completed)
    service = service_with(tmp_path, FakeEngine())

    with caplog.at_level(logging.ERROR, logger="cowork.coding.service"):
        service._emit(session.id, CodingEvent(type=EventType.session, phase="started"), mark_running)

    (record,) = [item for item in caplog.records if "synchronize" in item.getMessage()]
    assert record.levelno == logging.ERROR
    assert "from completed to running" in record.getMessage()
    assert service.control.store.get_run(service.get_session(session.id).run_id).status == RunStatus.completed


def test_emit_logs_projection_conflicts_and_propagates_unexpected_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = stored_local_session(tmp_path, SessionStatus.ready)
    service = service_with(tmp_path, FakeEngine())
    failures = iter([StateConflict("Coding session has not been linked to a Task Run"), ValueError("unexpected")])

    def failing_sync(_session) -> None:
        raise next(failures)

    monkeypatch.setattr(service.control, "sync_session", failing_sync)

    service._emit(session.id, CodingEvent(type=EventType.session, phase="started"), mark_running)
    with pytest.raises(ValueError, match="unexpected"):
        service._emit(session.id, CodingEvent(type=EventType.session, phase="progress"))


@pytest.mark.parametrize(("mode", "refused"), [(PermissionMode.workspace, True), (PermissionMode.full_access, False)])
def test_a_sandboxed_task_is_refused_in_a_folder_the_windows_sandbox_never_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: PermissionMode, refused: bool,
) -> None:
    from cowork.coding import check_sandbox

    (tmp_path / ".config").mkdir()
    repo = repository(tmp_path / ".config")
    monkeypatch.setattr(check_sandbox, "sandbox_excluded_folder", lambda path: tmp_path / ".config" if ".config" in str(path) else None)
    service = service_with(tmp_path, FakeEngine())
    request = SessionCreateRequest(path=str(repo), prompt="Go", permission_mode=mode)

    if refused:
        with pytest.raises(WorkspaceError, match="keeps the sandbox out of"):
            service.create_session(request, CREDS, "fake", "fake-model")
        assert service.list_sessions().items == []
    else:
        created = service.create_session(request, CREDS, "fake", "fake-model")
        wait_for_status(service, created.id, SessionStatus.completed)


def test_completed_task_persists_events_and_reuses_live_engine_runtime(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    service.submit_turn(created.id, "Second turn", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)

    assert engine.existing_ids == [None]
    assert engine.prompts == ["First turn", "Second turn"]
    assert engine.closed == 0
    events = service.events(created.id).items
    assert [event.text for event in events if event.type == EventType.user_message] == ["First turn", "Second turn"]
    assert service.get_session(created.id).event_count == len(events)


def test_remote_runtime_claims_a_portable_task_without_receiving_local_paths(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    registration = service.control.issue_registration_token()
    remote, _ = service.control.register_runtime(
        registration,
        "Build computer",
        ComputerCapabilities(
            platform="linux",
            architecture="test",
            runtime_version="test-runtime",
            agent_engines=["fake"],
            shells=["bash"],
        ),
    )
    code_project = service.projects.create(ProjectCreateRequest(
        name="Portable project",
        resources=[RepositoryResource(
            id="repo",
            name="Repo",
            source_url="https://example.test/repo.git",
            local_path=str(repo),
        )],
    ))
    created = service.create_session(
        SessionCreateRequest(
            workspace_mode=WorkspaceMode.worktree,
            project_id=code_project.id,
            computer_id=remote.id,
            prompt="Build remotely",
            engine_id="fake",
        ),
        CREDS,
        "fake",
        "fake-model",
    )

    assert engine.prompts == []
    assert service.control.store.get_run(created.run_id or "").status == RunStatus.queued
    leased = service.control.acquire_lease(remote.id)
    assert leased is not None
    run, lease_id = leased
    task = service.control.store.get_task(run.task_id)
    runtime_project = service.control.runtime_project(code_project, task.resource_scope, remote.id)
    repository_resource = runtime_project.resources[0]
    assert isinstance(repository_resource, RepositoryResource)
    assert repository_resource.local_path is None
    assert repository_resource.source_url == "https://example.test/repo.git"

    def send(seq: int, status: str) -> None:
        service.accept_runtime_event(RuntimeEvent(
            run_id=run.id,
            computer_id=remote.id,
            lease_id=lease_id,
            epoch=run.epoch,
            seq=seq,
            kind="status",
            payload={"status": status},
        ))

    send(1, "ready")
    send(2, "running")
    service.accept_runtime_event(RuntimeEvent(
        run_id=run.id,
        computer_id=remote.id,
        lease_id=lease_id,
        epoch=run.epoch,
        seq=3,
        kind="event",
        payload={"event": {
            "type": "agent_message",
            "title": "Agent",
            "text": "Remote work is complete.",
            "phase": "completed",
        }},
    ))
    send(4, "completed")
    assert service.get_session(created.id).status == SessionStatus.completed
    assert any(event.text == "Remote work is complete." for event in service.events(created.id).items)

    continued = service.submit_turn(created.id, "One more change", CREDS)
    assert continued.run_id != run.id
    assert service.control.store.get_run(continued.run_id or "").status == RunStatus.queued


def test_compatibility_events_cannot_overwrite_a_remote_runtime_lifecycle(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    registration = service.control.issue_registration_token()
    remote, _ = service.control.register_runtime(
        registration,
        "Build computer",
        ComputerCapabilities(
            platform="linux",
            architecture="test",
            runtime_version="test-runtime",
            agent_engines=["fake"],
            shells=["bash"],
        ),
    )
    project = service.projects.create(ProjectCreateRequest(
        name="Portable project",
        resources=[RepositoryResource(
            id="repo",
            name="Repo",
            source_url="https://example.test/repo.git",
            local_path=str(repo),
        )],
    ))
    created = service.create_session(
        SessionCreateRequest(
            workspace_mode=WorkspaceMode.worktree,
            project_id=project.id,
            computer_id=remote.id,
            prompt="Build remotely",
            engine_id="fake",
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    assert created.task_capabilities.files is False
    assert created.task_capabilities.review is False  # Legacy runtimes fail closed until they advertise support.
    with pytest.raises(RuntimeError, match="Task files stay on the computer"):
        service.workspace_files(created.id)
    with pytest.raises(RuntimeError, match="Task files stay on the computer"):
        service.workspace_resources(created.id)
    with pytest.raises(RuntimeError, match="Task files stay on the computer"):
        service.workspace_entries(created.id, "repo")
    with pytest.raises(RuntimeError, match="Task files stay on the computer"):
        service.workspace_file(created.id, "repo", "README.md")
    with pytest.raises(RuntimeError, match="Task files stay on the computer"):
        service.workspace_search(created.id, "README")
    leased = service.control.acquire_lease(remote.id)
    assert leased is not None
    run, lease_id = leased
    service.accept_runtime_event(RuntimeEvent(
        run_id=run.id,
        computer_id=remote.id,
        lease_id=lease_id,
        epoch=run.epoch,
        seq=1,
        kind="status",
        payload={"status": "ready"},
    ))
    service.accept_runtime_event(RuntimeEvent(
        run_id=run.id,
        computer_id=remote.id,
        lease_id=lease_id,
        epoch=run.epoch,
        seq=2,
        kind="status",
        payload={"status": "running"},
    ))

    queued = service.queue_turn(created.id, "No longer needed")
    service.accept_runtime_event(RuntimeEvent(
        run_id=run.id,
        computer_id=remote.id,
        lease_id=lease_id,
        epoch=run.epoch,
        seq=3,
        kind="status",
        payload={"status": "ready"},
    ))
    session = service.store.load_session(created.id)
    session.status = SessionStatus.completed
    service.store.save_session(session)
    service.remove_queued_turn(created.id, queued.queued_instructions[0].id)

    canonical = service.control.store.get_run(run.id)
    assert canonical.status == RunStatus.ready
    assert canonical.lease_id == lease_id
    assert canonical.last_event_seq == 3


def test_remote_approval_text_is_redacted_before_reaching_the_ui() -> None:
    run = TaskRun(id="run", task_id="task", computer_id="remote", status=RunStatus.awaiting_approval)
    pending, event = RemoteExecutionCoordinator._coding_event(run, RuntimeEvent(
        run_id=run.id,
        computer_id=run.computer_id,
        lease_id="lease",
        epoch=1,
        seq=1,
        kind="approval",
        payload={
            "approvalId": "approval",
            "params": {
                "title": "Use token=secret-value",
                "command": "Authorization: Bearer secret-value",
                "cwd": "/tmp/password=secret-value",
            },
        },
    ))

    assert pending is not None
    assert pending.title == "Use token=[redacted]"
    assert pending.detail == "Authorization: Bearer [redacted]"
    assert pending.cwd == "/tmp/password=[redacted]"
    assert "secret-value" not in event.model_dump_json()


def test_remote_cancel_is_deduplicated_per_turn_not_per_runtime_epoch(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    registration = service.control.issue_registration_token()
    remote, _ = service.control.register_runtime(
        registration,
        "Build computer",
        ComputerCapabilities(
            platform="linux",
            architecture="test",
            runtime_version="test-runtime",
            agent_engines=["fake"],
            shells=["bash"],
        ),
    )
    project = service.projects.create(ProjectCreateRequest(
        name="Portable project",
        resources=[RepositoryResource(
            id="repo",
            name="Repo",
            source_url="https://example.test/repo.git",
            local_path=str(repo),
        )],
    ))
    created = service.create_session(
        SessionCreateRequest(
            workspace_mode=WorkspaceMode.worktree,
            project_id=project.id,
            computer_id=remote.id,
            prompt="First turn",
            engine_id="fake",
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    leased = service.control.acquire_lease(remote.id)
    assert leased is not None
    run, lease_id = leased
    initial = service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
    service.control.acknowledge_command(run.id, initial[0].id, remote.id, lease_id, run.epoch)

    def status(seq: int, value: str) -> None:
        service.accept_runtime_event(RuntimeEvent(
            run_id=run.id,
            computer_id=remote.id,
            lease_id=lease_id,
            epoch=run.epoch,
            seq=seq,
            kind="status",
            payload={"status": value},
        ))

    status(1, "ready")
    status(2, "running")
    with pytest.raises(StateConflict, match="remote runtime"):
        service.cancel(created.id, expected_turn_id="turn-1")
    assert service.control.claim_commands(run.id, remote.id, lease_id, run.epoch) == []
    service.cancel(created.id)
    service.cancel(created.id)
    first_cancel = service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
    assert [command.kind for command in first_cancel] == ["cancel"]
    service.control.acknowledge_command(run.id, first_cancel[0].id, remote.id, lease_id, run.epoch)

    status(3, "ready")
    service.submit_turn(created.id, "Second turn", CREDS)
    next_start = service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
    assert [command.kind for command in next_start] == ["start"]
    service.control.acknowledge_command(run.id, next_start[0].id, remote.id, lease_id, run.epoch)
    status(4, "running")
    service.cancel(created.id)
    second_cancel = service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
    assert [command.kind for command in second_cancel] == ["cancel"]
    assert second_cancel[0].idempotency_key != first_cancel[0].idempotency_key


def test_active_remote_task_must_stop_before_deletion(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    registration = service.control.issue_registration_token()
    remote, _ = service.control.register_runtime(
        registration,
        "Build computer",
        ComputerCapabilities(
            platform="linux",
            architecture="test",
            runtime_version="test-runtime",
            agent_engines=["fake"],
            shells=["bash"],
        ),
    )
    project = service.projects.create(ProjectCreateRequest(
        name="Portable project",
        resources=[RepositoryResource(
            id="repo",
            name="Repo",
            source_url="https://example.test/repo.git",
            local_path=str(repo),
        )],
    ))
    created = service.create_session(
        SessionCreateRequest(
            workspace_mode=WorkspaceMode.worktree,
            project_id=project.id,
            computer_id=remote.id,
            prompt="Keep working",
            engine_id="fake",
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    run = service.control.store.get_run(created.run_id or "")
    service.control.set_run_status(run.id, RunStatus.preparing)
    service.control.set_run_status(run.id, RunStatus.ready)
    service.control.set_run_status(run.id, RunStatus.running)
    service.store.update_session(
        created.id,
        lambda current: setattr(current, "run_status", RunStatus.running.value),
    )

    with pytest.raises(RuntimeError, match="Wait for the remote agent"):
        service.delete_session(created.id)

    assert service.get_session(created.id).id == created.id
    assert service.control.store.get_run(run.id).task_id == created.task_id


def test_deleting_task_survives_a_moved_source_repository(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Inspect it"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    workspace = Path(service.get_session(created.id).workspace_path)
    repo.rename(tmp_path / "moved")

    service.delete_session(created.id)

    with pytest.raises(KeyError):
        service.get_session(created.id)
    with pytest.raises(KeyError):
        service.control.store.get_run(created.run_id or "")
    assert not workspace.exists()


def test_deleting_a_changed_folder_copy_task_leaves_no_recovery_data(tmp_path: Path) -> None:
    folder = tmp_path / "plain-folder"
    folder.mkdir()
    (folder / "notes.txt").write_text("v1\n", encoding="utf-8")
    service = service_with(tmp_path, FakeEngine())
    copy_folders_without_git(service.workspaces)
    created = service.create_session(
        SessionCreateRequest(path=str(folder), prompt="Edit it", workspace_mode=WorkspaceMode.worktree),
        CREDS,
        "fake",
        "fake-model",
    )
    created = wait_for_status(service, created.id, SessionStatus.completed)
    assert created.workspace_kind == WorkspaceKind.local_copy
    workspace = Path(created.workspace_path)
    (workspace / "notes.txt").write_text("v2\n", encoding="utf-8")
    recovery = service.workspaces.snapshots_root / created.id

    service.delete_session(created.id)

    assert not workspace.exists()
    assert not recovery.exists()
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "v1\n"


def test_deleting_a_released_task_removes_its_saved_recovery_data(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Edit it", workspace_mode=WorkspaceMode.worktree),
        CREDS,
        "fake",
        "fake-model",
    )
    created = wait_for_status(service, created.id, SessionStatus.completed)
    (Path(created.workspace_path) / "draft.txt").write_text("unsaved\n", encoding="utf-8")
    service.retention.release(created.id)
    recovery = service.workspaces.snapshots_root / created.id
    # Releasing keeps the task's changes so reopening it can restore them.
    assert recovery.is_dir()

    service.delete_session(created.id)

    assert not recovery.exists()


def test_remote_runtime_reuses_one_run_for_follow_ups_and_persisted_queue(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    registration = service.control.issue_registration_token()
    remote, _ = service.control.register_runtime(
        registration,
        "Build computer",
        ComputerCapabilities(
            platform="linux",
            architecture="test",
            runtime_version="test-runtime",
            agent_engines=["fake"],
            shells=["bash"],
            task_capabilities=[TaskCapability.slash_commands],
        ),
    )
    project = service.projects.create(ProjectCreateRequest(
        name="Portable project",
        resources=[RepositoryResource(
            id="repo",
            name="Repo",
            source_url="https://example.test/repo.git",
            local_path=str(repo),
        )],
    ))
    created = service.create_session(
        SessionCreateRequest(
            workspace_mode=WorkspaceMode.worktree,
            project_id=project.id,
            computer_id=remote.id,
            prompt="Build remotely",
            engine_id="fake",
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    leased = service.control.acquire_lease(remote.id)
    assert leased is not None
    run, lease_id = leased
    initial = service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
    assert [item.kind for item in initial] == ["start"]
    service.control.acknowledge_command(run.id, initial[0].id, remote.id, lease_id, run.epoch)

    def event(seq: int, kind: str, payload: dict[str, object]) -> None:
        service.accept_runtime_event(RuntimeEvent(
            run_id=run.id,
            computer_id=remote.id,
            lease_id=lease_id,
            epoch=run.epoch,
            seq=seq,
            kind=kind,
            payload=payload,
        ))

    event(1, "status", {"status": "ready"})
    event(2, "status", {"status": "running"})
    service.steer(created.id, "/status")
    immediate = service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
    assert [item.kind for item in immediate] == ["agent_command"]
    assert immediate[0].payload["command"] == "status"
    service.control.acknowledge_command(run.id, immediate[0].id, remote.id, lease_id, run.epoch)
    queued = service.queue_turn(created.id, "Run this after the current work")
    assert [item.prompt for item in queued.queued_instructions] == ["Run this after the current work"]
    event(3, "turn_completed", {"status": "completed"})

    resumed = service.get_session(created.id)
    assert resumed.run_id == run.id
    assert resumed.queued_instructions == []
    event_count = len(service.events(created.id).items)
    event(4, "checkpoint", {"waiting": "start", "workspaceReady": True})
    assert len(service.events(created.id).items) == event_count
    assert service.get_session(created.id).status == SessionStatus.completed
    commands = service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
    assert len(commands) == 1
    assert commands[0].kind == "start"
    assert commands[0].payload == {
        "prompt": "Run this after the current work",
        "engine_prompt": "Run this after the current work",
        "command": "",
        "goal_action": "",
        "goal_objective": None,
    }

    service.control.acknowledge_command(run.id, commands[0].id, remote.id, lease_id, run.epoch)
    event(5, "status", {"status": "running"})
    event(6, "turn_completed", {"status": "completed"})
    follow_up = service.submit_turn(created.id, "/review", CREDS)
    assert follow_up.run_id == run.id
    commands = service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
    assert len(commands) == 1
    assert commands[0].payload == {
        "prompt": "/review",
        "engine_prompt": "/review",
        "command": "review",
        "goal_action": "",
        "goal_objective": None,
    }


def test_remote_run_state_is_projected_and_can_be_restored(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    registration = service.control.issue_registration_token()
    remote, _ = service.control.register_runtime(
        registration,
        "Build computer",
        ComputerCapabilities(
            platform="linux",
            architecture="test",
            runtime_version="test-runtime",
            agent_engines=["fake"],
            shells=["bash"],
        ),
    )
    project = service.projects.create(ProjectCreateRequest(
        name="Portable project",
        resources=[RepositoryResource(
            id="repo",
            name="Repo",
            source_url="https://example.test/repo.git",
            local_path=str(repo),
        )],
    ))
    created = service.create_session(
        SessionCreateRequest(
            workspace_mode=WorkspaceMode.worktree,
            project_id=project.id,
            computer_id=remote.id,
            prompt="Build remotely",
            engine_id="fake",
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    assert created.run_status == "queued"
    assert created.computer_name == "Build computer"
    assert created.computer_status == "online"

    leased = service.control.acquire_lease(remote.id)
    assert leased is not None
    run, _ = leased
    run.lease_expires_at = utc_now() - timedelta(seconds=1)
    service.control.store.save_run(run)
    service.expire_stale_state()
    interrupted = service.get_session(created.id)
    assert interrupted.run_status == "recovering"
    assert interrupted.last_error == "The computer stopped responding. The task can be resumed safely."

    restored = service.recover(created.id)
    assert restored.run_status == "recovering"
    assert restored.runtime_epoch == 3
    assert restored.computer_id == remote.id


def remote_task(tmp_path: Path, service, prompt: str = "Build remotely"):
    """Register a connected computer and queue one portable task on it."""
    repo = repository(tmp_path)
    remote, _ = service.control.register_runtime(
        service.control.issue_registration_token(),
        "Build computer",
        ComputerCapabilities(
            platform="linux",
            architecture="test",
            runtime_version="test-runtime",
            agent_engines=["fake"],
            shells=["bash"],
        ),
    )
    project = service.projects.create(ProjectCreateRequest(
        name="Portable project",
        resources=[RepositoryResource(
            id="repo",
            name="Repo",
            source_url="https://example.test/repo.git",
            local_path=str(repo),
        )],
    ))
    created = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, computer_id=remote.id, prompt=prompt, engine_id="fake"),
        CREDS,
        "fake",
        "fake-model",
    )
    return created, remote


def test_a_runtime_cannot_lease_a_remote_task_before_its_session_is_saved(tmp_path: Path, monkeypatch) -> None:
    service = service_with(tmp_path, FakeEngine())
    factory = service.session_factory
    build_settings = factory.remote_settings
    polls: list[concurrent.futures.Future] = []

    def poll_while_creating(*args, **kwargs):
        # The run is queued by now and its session is not saved yet.
        computer_id = service.control.store.list_runs()[0].computer_id
        poll = executor.submit(service.remote.acquire_lease, computer_id)
        with pytest.raises(concurrent.futures.TimeoutError):
            poll.result(timeout=0.2)
        polls.append(poll)
        return build_settings(*args, **kwargs)

    monkeypatch.setattr(factory, "remote_settings", poll_while_creating)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        created, _ = remote_task(tmp_path, service)
        lease = polls[0].result(timeout=5)

    assert lease.task.id == created.task_id


def runtime_event(service, run: TaskRun, lease_id: str, seq: int, kind: str, payload: dict[str, object]) -> TaskRun:
    return service.accept_runtime_event(RuntimeEvent(
        run_id=run.id,
        computer_id=run.computer_id,
        lease_id=lease_id,
        epoch=run.epoch,
        seq=seq,
        kind=kind,
        payload=payload,
    ))


def test_cancel_during_remote_approval_completes_the_turn(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "running"})
    runtime_event(service, run, lease_id, 3, "status", {"status": "awaiting_approval"})
    runtime_event(service, run, lease_id, 4, "approval", {"approvalId": "approval-1", "method": "command"})

    service.cancel(created.id)
    runtime_event(service, run, lease_id, 5, "turn_completed", {"status": "cancelled"})

    assert {command.kind for command in service.control.store.list_commands(run.id)} == {"start", "cancel"}
    assert service.control.store.get_run(run.id).status == RunStatus.ready
    session = service.get_session(created.id)
    assert session.status == SessionStatus.cancelled
    assert session.pending_approval is None


def test_release_workspace_timeout_reports_the_offline_computer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})

    def never_answers(_run_id: str, _command_id: str, timeout: float = 20.0):
        raise RuntimeError("The selected computer did not answer in time")

    monkeypatch.setattr(service.control, "wait_for_command", never_answers)
    with pytest.raises(RuntimeError, match="did not release this task workspace; retry when it is online"):
        service.remote.release_workspace(service.get_session(created.id))

    assert service.control.store.get_run(run.id).status == RunStatus.ready
    assert {command.kind for command in service.control.store.list_commands(run.id)} == {"start", "release"}


def test_a_remote_terminal_wait_raises_wait_stopped_soon_after_stop(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, _remote = remote_task(tmp_path, service)
    service.store.update_session(
        created.id,
        lambda current: current.terminal_tabs.append(TerminalTab(id="terminal-1", label="Terminal 1")),
        touch_updated_at=False,
    )
    stop = threading.Event()
    stopped: list[float] = []

    def wait(read) -> None:
        try:
            read()
        except WaitStopped:
            stopped.append(time.monotonic())

    for read in (
        lambda: service.wait_for_terminal_tab(created.id, "terminal-1", 0, 15.0, stop=stop),
        lambda: service.wait_for_terminal(created.id, 0, 15.0, stop=stop),
    ):
        stop.clear()
        stopped.clear()
        waiter = threading.Thread(target=wait, args=(read,))
        waiter.start()
        time.sleep(0.2)
        stopped_at = time.monotonic()
        stop.set()
        waiter.join(timeout=2)

        assert stopped, "the remote terminal wait did not stop"
        assert stopped[0] - stopped_at < 0.2


def spy_on_control_store_writes(store, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    writes: list[str] = []

    def recording(name: str, original):
        def spy(*args, **kwargs):
            writes.append(name)
            return original(*args, **kwargs)

        return spy

    for name in dir(store):
        if name.startswith(("save_", "update_", "claim_", "create_", "delete_", "consume_", "prune")):
            monkeypatch.setattr(store, name, recording(name, getattr(store, name)))
    return writes


def test_listing_sessions_performs_no_control_plane_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_with(tmp_path, FakeEngine(), expiry_interval_seconds=3600)
    created, remote = remote_task(tmp_path, service)
    run, _ = service.control.acquire_lease(remote.id)
    service.control.store.update_run(run.id, lambda current: setattr(current, "lease_expires_at", utc_now() - timedelta(seconds=1)))
    stale = service.control.store.get_computer(remote.id)
    stale.last_seen_at = utc_now() - timedelta(minutes=5)
    service.control.store.save_computer(stale)
    template = service.store.load_session(created.id)
    for index in range(49):
        task = CodeTask(id=f"task-{index}", title=f"Task {index}")
        clone = TaskRun(id=f"run-{index}", task_id=task.id, computer_id=service.control.local_computer.id)
        service.control.store.create_task_run(task, clone, [])
        service.store.save_session(template.model_copy(update={"id": task.id, "task_id": task.id, "run_id": clone.id}))
    writes = spy_on_control_store_writes(service.control.store, monkeypatch)

    listed = service.list_sessions()

    assert len(listed.items) == 50
    assert writes == []
    assert service.control.store.get_run(run.id).status == RunStatus.preparing

    service.expire_stale_state()
    assert service.control.store.get_run(run.id).status == RunStatus.recovering
    assert service.control.store.get_computer(remote.id).status.value == "offline"


def test_expiry_runs_on_a_timer_and_stops_with_the_service(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine(), expiry_interval_seconds=0.01)
    _, remote = remote_task(tmp_path, service)
    run, _ = service.control.acquire_lease(remote.id)
    service.control.store.update_run(run.id, lambda current: setattr(current, "lease_expires_at", utc_now() - timedelta(seconds=1)))

    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and service.control.store.get_run(run.id).status != RunStatus.recovering:
        time.sleep(0.01)
    assert service.control.store.get_run(run.id).status == RunStatus.recovering

    service.close_all()
    service._expiry_thread.join(timeout=1)
    assert not service._expiry_thread.is_alive()


def test_close_all_leaves_no_expiry_thread_behind(tmp_path: Path) -> None:
    before = {thread.ident for thread in threading.enumerate() if thread.name == "coding-expiry"}
    service = service_with(tmp_path, FakeEngine())
    assert service._expiry_thread.is_alive()

    service.close_all()

    survivors = [thread for thread in threading.enumerate() if thread.name == "coding-expiry" and thread.ident not in before]
    assert survivors == []


def acknowledge(service, run: TaskRun, lease_id: str, command, error: str | None = None):
    return service.acknowledge_runtime_command(
        run.id, command.id, run.computer_id, lease_id, run.epoch, None, error,
    )


def command_results(service, session_id: str) -> list[CodingEvent]:
    return [item for item in service.events(session_id).items if item.type == EventType.command_result]


def test_concurrent_duplicate_acks_surface_one_command_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "running"})
    service.steer(created.id, "Change direction")
    (steer,) = [item for item in service.control.claim_commands(run.id, remote.id, lease_id, run.epoch) if item.kind == "steer"]
    store = service.control.store
    original_get_command = store.get_command
    both_read_before_either_acks = threading.Barrier(2, timeout=0.5)
    reads = itertools.count()

    def get_command(command_id: str):
        if next(reads) < 2:
            with contextlib.suppress(threading.BrokenBarrierError):
                both_read_before_either_acks.wait()
        return original_get_command(command_id)

    monkeypatch.setattr(store, "get_command", get_command)
    acks = [threading.Thread(target=acknowledge, args=(service, run, lease_id, steer, "rejected")) for _ in range(2)]
    for thread in acks:
        thread.start()
    for thread in acks:
        thread.join(timeout=5)

    assert service.control.store.get_command(steer.id).acked_at is not None
    assert len(command_results(service, created.id)) == 1


def test_rejected_remote_command_is_surfaced_once_as_a_redacted_command_result(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "running"})
    service.steer(created.id, "Change direction")
    (steer,) = [item for item in service.control.claim_commands(run.id, remote.id, lease_id, run.epoch) if item.kind == "steer"]

    acknowledge(service, run, lease_id, steer, error="adapter rejected steer: Authorization: Bearer secret-token")
    acknowledge(service, run, lease_id, steer, error="adapter rejected steer: Authorization: Bearer secret-token")

    (result,) = command_results(service, created.id)
    assert result.title == "Steer rejected"
    assert result.phase == "failed"
    assert result.data == {"command": "steer", "commandId": steer.id}
    assert "secret-token" not in result.text
    assert result.text == "adapter rejected steer: Authorization: Bearer [redacted]"
    assert result.turn_id is None


def test_successful_turn_commands_report_completion_but_operations_stay_silent(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "running"})
    service.cancel(created.id)
    operation = service.control.queue_command(run.id, "operation", {"operation": "diff"}, "operation-diff-1")
    claimed = {item.kind: item for item in service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)}

    acknowledge(service, run, lease_id, claimed["start"])
    acknowledge(service, run, lease_id, claimed["cancel"])
    acknowledge(service, run, lease_id, operation, error="The task execution workspace is no longer available")

    (result,) = command_results(service, created.id)
    assert (result.title, result.phase, result.text) == ("Cancel accepted", "completed", "")
    assert result.data == {"command": "cancel", "commandId": claimed["cancel"].id}


def test_a_remote_turn_that_failed_shows_as_failed_and_keeps_its_queue(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "running"})
    service.queue_turn(created.id, "Run this after the current work")

    runtime_event(service, run, lease_id, 3, "turn_completed", {
        "status": "completed", "outcome": "failed", "error": "Model refused the request",
    })

    session = service.get_session(created.id)
    assert session.status == SessionStatus.failed
    assert session.last_error == "Model refused the request"
    assert len(session.queued_instructions) == 1
    last = service.store.events_after(created.id)[-1]
    assert (last.title, last.phase, last.text) == ("Coding agent failed", "failed", "Model refused the request")


def test_a_remote_turn_from_an_older_worker_still_completes(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "running"})

    runtime_event(service, run, lease_id, 3, "turn_completed", {"status": "completed"})

    assert service.get_session(created.id).status == SessionStatus.completed


def test_failed_queued_start_is_reported_without_requeuing_the_instruction(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "running"})
    queued = service.queue_turn(created.id, "Run this after the current work")
    instruction_id = queued.queued_instructions[0].id
    runtime_event(service, run, lease_id, 3, "turn_completed", {"status": "completed"})
    assert service.get_session(created.id).queued_instructions == []
    (start,) = [
        item for item in service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
        if item.idempotency_key == f"queued-turn-{instruction_id}"
    ]

    acknowledge(service, run, lease_id, start, error="The engine could not start the turn")

    (result,) = command_results(service, created.id)
    assert (result.title, result.phase) == ("Turn rejected", "failed")
    assert result.data["commandId"] == start.id
    assert service.get_session(created.id).queued_instructions == []


@pytest.mark.parametrize("outcome", [SessionStatus.cancelled, SessionStatus.failed])
def test_stopped_queue_needs_an_explicit_send_for_the_same_head(tmp_path: Path, outcome: SessionStatus) -> None:
    engine = FakeEngine(block_until_cancel=outcome == SessionStatus.cancelled)
    if outcome == SessionStatus.failed:
        engine.block_until_release = True
        engine.turn_failure_message = "Turn failed"
    service = service_with(tmp_path, engine)
    task = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="First"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=2)
    head = service.queue_turn(task.id, "Follow up").queued_instructions[0].id
    if outcome == SessionStatus.cancelled:
        service.cancel(task.id)
    else:
        engine.release_events.set()
    wait_for_status(service, task.id, outcome)
    wait_for_turn_thread(task.id)

    for expected in (None, head):
        with pytest.raises(StateConflict, match="Choose Send"):
            service.run_next_queued(task.id, CREDS, expected)
    assert engine.prompts == ["First"]
    assert service.get_session(task.id).queued_instructions[0].id == head
    engine.block_until_cancel = False
    engine.turn_failure_message = ""
    service.run_next_queued(task.id, CREDS, head, user_requested=True)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.prompts == ["First", "Follow up"]


def test_queue_run_accepts_an_optional_body_over_http(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "running"})
    queued = service.queue_turn(created.id, "Run this after the current work")
    instruction_id = queued.queued_instructions[0].id
    runtime_event(service, run, lease_id, 3, "turn_completed", {"status": "cancelled"})
    monkeypatch.setattr(coding, "_service", lambda: service)
    monkeypatch.setattr(coding, "_settings", lambda _session, _scope: None)
    monkeypatch.setattr(coding, "_credentials", lambda _settings, _scope: CREDS)
    app = FastAPI()
    app.include_router(coding.router, prefix="/api/v1/coding")
    app.dependency_overrides[require_local] = lambda: None
    app.dependency_overrides[get_session] = lambda: None
    app.dependency_overrides[get_tenant_scope] = lambda: None

    with TestClient(app) as client:
        stale = client.post(f"/api/v1/coding/sessions/{created.id}/queue/run", json={"instruction_id": "not-the-head"})
        url = f"/api/v1/coding/sessions/{created.id}/queue/run"
        assert client.post(url).status_code == 409
        assert client.post(url, json={"instruction_id": instruction_id}).status_code == 409
        assert client.post(url, json={"user_requested": True}).status_code == 409
        started = client.post(url, json={"instruction_id": instruction_id, "user_requested": True})
        bodiless = client.post(f"/api/v1/coding/sessions/{created.id}/queue/run")

    assert stale.status_code == 409
    assert started.status_code == 200
    assert CodingSession.model_validate(started.json()).queued_instructions == []
    assert bodiless.status_code == 200
    assert len([item for item in service.control.store.list_commands(run.id) if item.kind == "start"]) == 2


def test_queue_run_with_an_instruction_id_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "running"})
    queued = service.queue_turn(created.id, "Run this after the current work")
    instruction_id = queued.queued_instructions[0].id
    runtime_event(service, run, lease_id, 3, "turn_completed", {"status": "cancelled"})
    assert [item.id for item in service.get_session(created.id).queued_instructions] == [instruction_id]
    monkeypatch.setattr(coding, "_service", lambda: service)
    monkeypatch.setattr(coding, "_settings", lambda _session, _scope: None)
    monkeypatch.setattr(coding, "_credentials", lambda _settings, _scope: CREDS)

    def run_queued(body: QueueRunRequest | None) -> CodingSession:
        return coding.run_next_queued(created.id, session=None, scope=None, body=body)

    with pytest.raises(HTTPException) as stale:
        run_queued(QueueRunRequest(instruction_id="not-the-head", user_requested=True))
    assert stale.value.status_code == 409
    assert [item.id for item in service.get_session(created.id).queued_instructions] == [instruction_id]

    started = run_queued(QueueRunRequest(instruction_id=instruction_id, user_requested=True))
    assert started.queued_instructions == []
    starts = [item for item in service.control.store.list_commands(run.id) if item.idempotency_key == f"queued-turn-{instruction_id}"]
    assert len(starts) == 1

    with pytest.raises(HTTPException) as repeated:
        run_queued(QueueRunRequest(instruction_id=instruction_id))
    assert repeated.value.status_code == 409
    assert service.get_session(created.id).queued_instructions == []
    assert len([item for item in service.control.store.list_commands(run.id) if item.kind == "start"]) == 2
    assert run_queued(None).queued_instructions == []


def test_continuing_a_task_persists_the_durable_session_not_the_projected_view(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 2, "status", {"status": "completed"})
    projected = service.get_session(created.id)
    assert (projected.run_status, projected.computer_name) == ("completed", "Build computer")

    continued = service.submit_turn(created.id, "One more change", CREDS)

    durable = service.store.load_session(created.id)
    assert durable.run_id == continued.run_id != run.id
    assert durable.status == SessionStatus.ready
    assert (durable.run_status, durable.computer_name, durable.computer_status) == (None, None, None)
    assert durable.computer_is_local is True
    assert durable.task_capabilities == TaskCapabilities()
    assert continued.run_status == "queued"


def test_follow_up_after_a_released_remote_run_reprovisions_its_workspaces(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "workspace", {"items": [{
        "folder_id": "repo",
        "folder_name": "Repo",
        "source_path": "/remote/source",
        "workspace_path": "/remote/worktrees/repo",
        "workspace_kind": "git_worktree",
        "base_revision": "abc123",
    }]})
    runtime_event(service, run, lease_id, 2, "status", {"status": "ready"})
    runtime_event(service, run, lease_id, 3, "status", {"status": "completed"})
    released = service.control.store.list_workspaces(run.id)
    assert [(item.status, item.path) for item in released] == [(WorkspaceStatus.released, "")]

    continued = service.submit_turn(created.id, "One more change", CREDS)
    lease = service.remote.acquire_lease(remote.id)

    assert lease is not None
    assert lease.run.id == continued.run_id != run.id
    assert lease.run.workspace_resume_mode == "prepare"
    assert [(item.resource_id, item.status, item.path) for item in lease.workspaces] == [
        ("repo", WorkspaceStatus.pending, ""),
    ]


def test_interrupted_local_task_resumes_on_a_follow_up_run(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.block_until_release = True
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long-running turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)
    service.prepare_shutdown()
    engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.interrupted)
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline and created.id in service._running:
        time.sleep(0.01)
    interrupted_run = service.control.store.get_run(created.run_id or "")
    assert interrupted_run.status == RunStatus.interrupted

    restarted = service_with(tmp_path, FakeEngine())
    resumed = restarted.submit_turn(created.id, "Pick up where you left off", CREDS)
    wait_for_status(restarted, created.id, SessionStatus.completed)

    assert resumed.run_id != interrupted_run.id
    finished = wait_for_run_to_follow(restarted, created.id)
    assert finished.run_status == "completed"
    assert finished.runtime_epoch == interrupted_run.epoch + 1
    assert restarted.control.store.get_run(interrupted_run.id).status == RunStatus.interrupted


def test_failed_adapter_stream_closes_the_runtime_before_another_turn_can_reuse_it(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.events_error = True
    service = service_with(tmp_path, engine)

    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Start work"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.failed)

    assert engine.closed == 1
    assert service.get_session(created.id).last_error == "adapter stream disconnected"


def test_codex_retry_notice_does_not_replace_terminal_failure_message(tmp_path, monkeypatch):
    def retry_then_fail(self, turn_id):
        yield map_codex_notification("error", {
            "turnId": turn_id, "willRetry": True, "error": {"message": "Reconnecting... 1/2"},
        })
        yield map_codex_notification("turn/completed", {
            "turn": {"id": turn_id, "status": "failed", "error": {"message": "Model rejected the request"}},
        })

    monkeypatch.setattr(FakeSession, "events", retry_then_fail)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="Start work"), CREDS, "fake", "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.failed)

    assert service.get_session(created.id).last_error == "Model rejected the request"
    assert any(event.text == "Reconnecting... 1/2" for event in service.events(created.id).items)


def test_old_turn_stream_failure_keeps_the_replacement_terminal(tmp_path, monkeypatch):
    reading = threading.Event()
    release = threading.Event()

    def delayed_failure(self, turn_id):
        reading.set()
        assert release.wait(timeout=5)
        raise RuntimeError("app-server closed stdout")

    monkeypatch.setattr(FakeSession, "events", delayed_failure)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="Start work"), CREDS, "fake", "fake-model",
    )
    try:
        assert reading.wait(timeout=5)
        task = service.get_session(created.id)
        service.runtimes.open(task, CREDS).close()
        terminal_id = "replacement-terminal"
        service.runtimes.start_terminal(task, CREDS, terminal_id, 80, 24)
        replacement = service.runtimes.open(task, CREDS)
    finally:
        release.set()
    wait_for_status(service, created.id, SessionStatus.failed)
    wait_for_turn_thread(created.id)

    assert service.runtimes.open(task, CREDS) is replacement
    assert service.runtimes.terminal_is_running(task.id, terminal_id)


def test_credit_exhaustion_is_reported_with_a_stable_code_and_the_technical_detail(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.events_error = True
    engine.events_error_message = (
        '{"error": {"message": "Your wallet has no balance to cover the model \'gpt\'.", '
        '"type": "invalid_request_error", "code": "insufficient_credits", "upstream_status": 402}}'
    )
    service = service_with(tmp_path, engine)

    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Start work"), CREDS, "fake", "gpt"
    )
    wait_for_status(service, created.id, SessionStatus.failed)

    failed = service.get_session(created.id)
    error = [event for event in service.events(created.id).items if event.type == EventType.error][-1]
    assert failed.last_error == "This model needs credits. Add credits or choose another model."
    assert error.text == failed.last_error
    assert error.data == {
        "code": "insufficient_credits",
        "detail": engine.events_error_message,
        "model": "gpt",
    }
    assert engine.closed == 1


def test_a_turn_codex_reports_as_failed_is_classified_at_its_terminal_event(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.turn_failure_message = (
        '{"error": {"message": "Invalid API key", "type": "invalid_request_error", '
        '"code": "model_authentication_failed", "upstream_status": 401}}'
    )
    service = service_with(tmp_path, engine)

    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Start work"), CREDS, "fake", "gpt"
    )
    wait_for_status(service, created.id, SessionStatus.failed)

    failed = service.get_session(created.id)
    events = service.events(created.id).items
    terminal = [event for event in events if event.type == EventType.session and event.data.get("status") == "failed"][-1]
    raw = [event for event in events if event.type == EventType.error][-1]
    assert failed.last_error == (
        "Your sign-in does not match this server. Sign in again, or switch back to the environment you signed into."
    )
    assert terminal.text == failed.last_error
    assert terminal.data == {
        "status": "failed",
        "code": "model_authentication_failed",
        "detail": engine.turn_failure_message,
        "model": "gpt",
    }
    assert raw.text == engine.turn_failure_message
    assert raw.data == {}


def test_local_context_exhaustion_recovers_ready_with_a_fresh_agent_session(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.events_error = True
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Use all the context"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.failed)
    failed = wait_for_run_to_follow(service, created.id)
    original_workspace = failed.workspace_path
    assert failed.engine_session_id == "engine-session-1"
    context_error = (
        "Codex ran out of room in the model's context window. "
        "Start a new thread or clear earlier history before retrying."
    )
    service.store.update_session(
        created.id,
        lambda current: setattr(current, "last_error", "The coding agent stopped unexpectedly"),
    )
    run = service.control.store.get_run(created.run_id or "")
    run.last_error = context_error
    service.control.store.save_run(run)

    [option] = service.recovery_plan(created.id).options
    assert (option.computer.id, option.mode) == (service.control.local_computer.id, "restore")
    restored = service.recover(created.id, option.computer.id)

    assert restored.status == SessionStatus.ready
    assert restored.run_status == RunStatus.ready.value
    assert restored.engine_session_id is None
    assert restored.last_error is None
    assert restored.workspace_path == original_workspace
    assert any(
        event.title == "Agent context refreshed"
        and "workspace" in event.text
        and "preserved" in event.text
        for event in service.events(created.id).items
    )


def test_a_folder_without_git_is_worked_in_place_and_never_copied(tmp_path: Path) -> None:
    folder = tmp_path / "plain-folder"
    folder.mkdir()
    service = service_with(tmp_path, FakeEngine())

    # Older clients still send the copy flag; it no longer makes a copy.
    created = service.create_session(
        SessionCreateRequest(path=str(folder), prompt="Use the folder", allow_folder_copy=True),
        CREDS,
        "fake",
        "fake-model",
    )
    created = wait_for_status(service, created.id, SessionStatus.completed)

    assert created.workspace_mode == WorkspaceMode.in_place
    assert created.workspace_kind == WorkspaceKind.direct_folder
    assert created.workspace_path == str(folder.resolve())
    ready = next(event for event in service.events(created.id).items if event.title == "Task workspace ready")
    assert "Initialize Git to review them" in (ready.text or "")
    with pytest.raises(WorkspaceError, match="Initialize Git to use a Worktree"):
        service.create_session(
            SessionCreateRequest(path=str(folder), prompt="Isolate it", workspace_mode=WorkspaceMode.worktree),
            CREDS,
            "fake",
            "fake-model",
        )


def test_repository_without_commits_can_start_a_coding_session_in_place(tmp_path: Path) -> None:
    repo = tmp_path / "unborn-repo"
    repo.mkdir()
    git(repo, "init")
    (repo / "README.md").write_text("uncommitted source\n", encoding="utf-8")
    service = service_with(tmp_path, FakeEngine())

    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Start from this folder"),
        CREDS,
        "fake",
        "fake-model",
    )
    created = wait_for_status(service, created.id, SessionStatus.completed)

    assert created.workspace_kind == WorkspaceKind.direct_folder
    assert created.workspace_path == str(repo.resolve())
    assert created.base_revision is None


def test_git_mutation_cannot_race_a_new_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    entered_mutation = threading.Event()
    release_mutation = threading.Event()
    original = service.workspaces.create_branch

    def blocking_branch(workspace_path: str, name: str):
        entered_mutation.set()
        assert release_mutation.wait(timeout=1)
        return original(workspace_path, name)

    monkeypatch.setattr(service.workspaces, "create_branch", blocking_branch)
    branch_thread = threading.Thread(target=lambda: service.create_branch(created.id, "review-race"))
    branch_thread.start()
    assert entered_mutation.wait(timeout=1)

    try:
        with pytest.raises(RuntimeError, match="being updated"):
            service.submit_turn(created.id, "Second turn", CREDS)
        assert engine.prompts == ["First turn"]
    finally:
        release_mutation.set()
        branch_thread.join(timeout=1)

    assert not branch_thread.is_alive()


def test_permission_mode_persists_and_reaches_engine(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)

    created = service.create_session(
        SessionCreateRequest(
            path=str(repo),
            prompt="Work within the repository",
            permission_mode=PermissionMode.workspace,
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    assert service.get_session(created.id).permission_mode == PermissionMode.workspace
    assert engine.permission_modes == [PermissionMode.workspace]


@pytest.mark.parametrize("reply_lost", [False, True])
def test_factory_cancel_only_interrupts_its_original_engine_turn(tmp_path: Path, monkeypatch, reply_lost: bool) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(SessionCreateRequest(path=str(repo), prompt="First"), CREDS, "fake", "fake-model")
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    engine.block_until_cancel = True
    service.submit_turn(created.id, "Second", CREDS)
    wait_for_steerable_turn(service, created.id)

    monkeypatch.setattr(coding, "_service", lambda: service)
    with pytest.raises(HTTPException) as refused:
        coding.cancel(created.id, BackgroundTasks(), CancelTurnRequest(expected_turn_id="turn-1"))
    assert refused.value.status_code == 409
    assert engine.cancels == []
    assert not service._running[created.id].cancel_requested
    request = CancelTurnRequest(expected_turn_id="turn-2")
    if reply_lost:
        original = FakeSession.cancel

        def interrupt_then_lose_reply(session, turn_id):
            original(session, turn_id)
            raise RuntimeError("engine reply lost")

        monkeypatch.setattr(FakeSession, "cancel", interrupt_then_lose_reply)
        # The route answers its 502 as a response, so a background task it adds still runs.
        uncertain = coding.cancel(created.id, BackgroundTasks(), request)
        assert (uncertain.status_code, uncertain.body) == (
            502, b'{"detail":"The engine cancellation could not be confirmed"}')
    else:
        coding.cancel(created.id, BackgroundTasks(), request)
    wait_for_status(service, created.id, SessionStatus.cancelled)
    assert engine.cancels == ["turn-2"]
    assert created.id not in service._maintenance


def test_cancel_during_engine_start_is_not_lost(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_open=True, block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.opened.wait(timeout=1)

    service.cancel(created.id)
    engine.release_open.set()
    wait_for_status(service, created.id, SessionStatus.cancelled)

    assert engine.cancels == ["turn-1"]
    assert engine.closed == 0
    assert service.get_session(created.id).last_error is None
    events = service.events(created.id).items
    assert [event.seq for event in events] == list(range(1, len(events) + 1))
    assert service.get_session(created.id).event_count == len(events)


def test_task_runtime_closes_on_delete_and_service_shutdown(tmp_path: Path) -> None:
    first_repo = repository(tmp_path)
    second_repo = tmp_path / "second-repo"
    second_repo.mkdir()
    git(second_repo, "init")
    git(second_repo, "config", "user.email", "cowork@example.invalid")
    git(second_repo, "config", "user.name", "Cowork Test")
    (second_repo / "README.md").write_text("second\n", encoding="utf-8")
    git(second_repo, "add", ".")
    git(second_repo, "commit", "-m", "base")
    engine = FakeEngine()
    service = service_with(tmp_path, engine)

    first = service.create_session(
        SessionCreateRequest(path=str(first_repo), prompt="First task"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, first.id, SessionStatus.completed)
    service.delete_session(first.id)
    assert engine.closed == 1

    # A closed adapter is replaced lazily for the next task and is reaped at
    # application shutdown even when its last turn is idle.
    second = service.create_session(
        SessionCreateRequest(path=str(second_repo), prompt="Second task"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, second.id, SessionStatus.completed)
    service.close_all()
    assert engine.closed == 2


def test_service_shutdown_marks_an_active_turn_interrupted(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.block_until_release = True
    service = service_with(tmp_path, engine)

    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long-running turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    assert service.prepare_shutdown() == 1
    assert service.prepare_shutdown() == 0
    service.close_all()
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline and created.id in service._running:
        time.sleep(0.01)

    restored = service.get_session(created.id)
    assert restored.status == SessionStatus.interrupted
    assert restored.last_error is None
    assert created.id not in service._running
    assert sum(event.title == "Task interrupted" for event in service.events(created.id).items) == 1


def test_a_stream_that_raises_once_shutdown_closes_its_runtime_leaves_the_task_interrupted(tmp_path: Path) -> None:
    """The app's shutdown asks every running turn to cancel and to stop as
    interrupted, then closes the runtimes, and a closed Codex client makes the
    turn's stream raise. The task stays interrupted, with its resume notice,
    after close_all and after a restart; it is not "Task stopped"."""
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.block_until_release = True
    engine.events_error_when_closed = True
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long-running turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    service.close_all()
    wait_for_turn_thread(created.id)

    closed = wait_for_run_to_follow(service, created.id)
    assert (closed.status, closed.run_status) == (SessionStatus.interrupted, "interrupted")
    titles = [event.title for event in service.events(created.id).items]
    assert "Task interrupted" in titles
    assert "Task stopped" not in titles
    restarted = service_with(tmp_path, FakeEngine())
    after_restart = restarted.get_session(created.id)
    assert (after_restart.status, after_restart.run_status) == (SessionStatus.interrupted, "interrupted")


def test_a_restart_after_the_server_died_mid_turn_interrupts_the_run_too(tmp_path: Path) -> None:
    """A server that dies before close_all leaves the task and its run
    running. The next start marks the task interrupted, and its run follows,
    so the task reads as interrupted and not as working."""
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.block_until_release = True
    # The first server never gets past this turn while the test runs, as if
    # it had died there.
    engine.release_timeout = 60
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long-running turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)
    running = wait_for_run_to_follow(service, created.id)
    assert (running.status, running.run_status) == (SessionStatus.running, "running")

    restarted = service_with(tmp_path, FakeEngine())

    after_restart = restarted.get_session(created.id)
    assert (after_restart.status, after_restart.run_status) == (SessionStatus.interrupted, "interrupted")


@pytest.mark.parametrize(
    ("run_status", "session_status", "expected", "new_notices"),
    [
        (RunStatus.ready, SessionStatus.running, RunStatus.interrupted, 1),
        (RunStatus.running, SessionStatus.interrupted, RunStatus.interrupted, 0),
        (RunStatus.interrupted, SessionStatus.awaiting_approval, RunStatus.interrupted, 1),
        (RunStatus.recovering, SessionStatus.ready, RunStatus.interrupted, 1),
        (RunStatus.running, SessionStatus.completed, RunStatus.completed, 0),
        (RunStatus.completed, SessionStatus.completed, RunStatus.completed, 0),
        (RunStatus.ready, SessionStatus.ready, RunStatus.ready, 0),
    ],
)
def test_restart_reconciles_partial_local_writes_once(
    tmp_path: Path, run_status: RunStatus, session_status: SessionStatus, expected: RunStatus, new_notices: int,
) -> None:
    legacy = stored_local_session(tmp_path, SessionStatus.ready)
    first = service_with(tmp_path, FakeEngine())
    session = first.store.load_session(legacy.id)
    run = first.control.store.get_run(session.run_id)
    run.status = run_status
    if run_status == RunStatus.interrupted:
        run.lease_id = "old-local-lease"
        run.lease_expires_at = utc_now() + timedelta(minutes=1)
    saved = first.control.store.save_run(run)
    session.status = session_status
    if session_status == SessionStatus.awaiting_approval:
        session.active_turn_id = "turn"
        session.pending_approval = PendingApproval(
            id="approval", method="command", kind="command", title="Run", detail="ls", risk="low", scope="once",
        )
    first.store.save_session(session)

    previous = saved
    for restart in range(2):
        restarted = service_with(tmp_path, FakeEngine())
        recovered = restarted.get_session(session.id)
        durable = restarted.control.store.get_run(run.id)
        assert durable.lease_id is None
        assert durable.lease_expires_at is None
        if restart or (run_status == expected and saved.lease_id is None):
            assert durable == previous
        previous = durable
        assert recovered.run_status == recovered.status.value == expected.value
        assert recovered.active_turn_id is None
        assert recovered.pending_approval is None
        assert [event.title for event in restarted.events(session.id).items].count("Task interrupted") == new_notices


def test_retry_after_an_interrupted_startup_keeps_one_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = stored_local_session(tmp_path, SessionStatus.running)
    save_session = CodingStore.save_session

    def stop_during_recovery(store, current, **kwargs):
        if current.status == SessionStatus.interrupted:
            raise OSError("stopped after appending the interruption notice")
        save_session(store, current, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(CodingStore, "save_session", stop_during_recovery)
        with pytest.raises(OSError, match="after appending"):
            service_with(tmp_path, FakeEngine())

    restarted = service_with(tmp_path, FakeEngine())
    restored = restarted.get_session(session.id)
    assert (restored.status, restored.run_status) == (SessionStatus.interrupted, "interrupted")
    assert [event.title for event in restarted.events(session.id).items] == ["Task interrupted"]
    assert restored.event_count == 1


def test_restart_interrupts_a_local_run_saved_before_its_session(tmp_path: Path) -> None:
    first = service_with(tmp_path, FakeEngine())
    run = first.control.store.save_run(TaskRun(
        id="run-before-session", task_id="task", computer_id=first.control.local_computer.id, status=RunStatus.preparing,
    ))

    restarted = service_with(tmp_path, FakeEngine())

    assert restarted.control.store.get_run(run.id).status == RunStatus.interrupted
    assert restarted.control.list_computers().items[0].active_run_count == 0


def test_recreated_build_leases_the_original_project_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = service_with(tmp_path, FakeEngine())
    portable_task, remote = remote_task(tmp_path, first)
    assert first.remote.acquire_lease(remote.id).task.id == portable_task.id
    project = first.projects.get(portable_task.project_id)
    environment = ProjectEnvironment(variables={"APP_STAGE": "review"})
    first.projects.update(project.id, ProjectUpdateRequest(
        environment=environment,
        resources=[*project.resources, RepositoryResource(
            id="extra", name="Unselected repository", source_url="https://example.test/extra.git",
        )],
    ))
    repo = tmp_path / "repo"
    (repo / "AGENTS.md").write_text("Run the project checks before delivery.\n", encoding="utf-8")
    git(repo, "add", "AGENTS.md")
    git(repo, "commit", "-m", "Project guidance")
    git(repo, "branch", "review-playbook")
    first.playbooks.configure(project.id, str(repo), "review-playbook")
    request = SessionCreateRequest(
        project_id=project.id, resource_ids=["repo"], computer_id=remote.id,
        prompt="Build", engine_id="fake", workspace_mode="worktree",
    )
    original = first.create_session(request, CREDS, "fake", "fake-model")
    ordinary = first.remote.acquire_lease(remote.id)
    assert ordinary.task.id == original.id
    pending = first.session_factory.begin(
        request.model_copy(update={"computer_id": first.control.local_computer.id}),
        CREDS, "fake", "fake-model",
    )
    first.projects.update(project.id, ProjectUpdateRequest(environment=ProjectEnvironment(variables={"APP_STAGE": "later"})))
    first.playbooks.set_enabled(project.id, [])
    restarted = service_with(tmp_path, FakeEngine())
    [option] = restarted.recovery_plan(pending.session_id).options
    assert (option.computer.id, option.mode, option.recommended) == (remote.id, "recreate", True)

    def fail_save(*_args, **_kwargs):
        raise OSError("could not persist worker settings")

    with monkeypatch.context() as patch:
        patch.setattr(restarted.store, "save_session", fail_save)
        with pytest.raises(OSError, match="worker settings"):
            restarted.recover(pending.session_id, option.computer.id, allow_recreate=True)
    assert restarted.remote.acquire_lease(remote.id) is None
    assert restarted.get_session(pending.session_id).run_status == "interrupted"
    moved = restarted.recover(pending.session_id, option.computer.id, allow_recreate=True)
    assert (moved.computer_id, moved.run_status) == (remote.id, RunStatus.recovering.value)
    recreated = restarted.remote.acquire_lease(remote.id)
    assert recreated.task.id == moved.id
    assert recreated.execution.environment == ordinary.execution.environment == {"APP_STAGE": "review"}
    assert recreated.execution.developer_instructions == ordinary.execution.developer_instructions
    assert "Run the project checks before delivery." in recreated.execution.developer_instructions
    assert "Unselected repository" not in recreated.execution.developer_instructions


def test_legacy_build_without_a_workspace_or_snapshot_stays_on_its_original_computer(tmp_path: Path) -> None:
    first = service_with(tmp_path, FakeEngine())
    session, worker = remote_task(tmp_path, first)
    task = first.control.store.get_task(session.task_id)
    task.execution_project = None
    first.control.store.save_task(task)
    # Before snapshots, recovery could move an unprepared remote task to the desktop.
    run = first.control.store.get_run(session.run_id)
    run.computer_id = first.control.local_computer.id
    run.status = RunStatus.recovering
    first.control.store.save_run(run)
    first.store.update_session(session.id, lambda current: setattr(current, "computer_id", run.computer_id))

    restarted = service_with(tmp_path, FakeEngine())
    before = restarted.control.store.get_run(run.id)
    assert restarted.recovery_plan(session.id).options == []
    with pytest.raises(RuntimeError, match="resources that only exist on its original computer"):
        restarted.recover(session.id, worker.id, allow_recreate=True)
    assert restarted.control.store.get_task(task.id).execution_project is None
    assert restarted.control.store.get_run(run.id) == before
    assert restarted.remote.acquire_lease(worker.id) is None


@pytest.mark.parametrize("prepared", [False, True])
def test_plan_recovery_only_reopens_a_prepared_local_workspace(tmp_path: Path, prepared: bool) -> None:
    first = service_with(tmp_path, FakeEngine())
    portable_task, remote = remote_task(tmp_path, first)
    local_id = first.control.local_computer.id
    pending = first.session_factory.begin(SessionCreateRequest(
        project_id=portable_task.project_id, computer_id=local_id, task_mode="plan", prompt="Plan", engine_id="fake",
    ), CREDS, "fake", "fake-model")
    if prepared:
        first.session_factory.complete(pending, lambda: False, deleted=lambda: False)
    restarted = service_with(tmp_path, FakeEngine())
    options = restarted.recovery_plan(pending.session_id).options
    assert [(option.computer.id, option.mode) for option in options] == ([(local_id, "restore")] if prepared else [])
    with pytest.raises(RuntimeError, match="Plan mode"):
        restarted.recover(pending.session_id, remote.id, allow_recreate=True)
    if prepared:
        reopened = restarted.recover(pending.session_id)
        assert (reopened.computer_id, reopened.task_mode, reopened.run_status) == (local_id, "plan", "ready")
    else:
        with pytest.raises(RuntimeError, match="no prepared workspace"):
            restarted.recover(pending.session_id)
        assert restarted.get_session(pending.session_id).run_status == "interrupted"


@pytest.mark.parametrize(("field", "value", "refusal"), [
    ("task_mode", "plan", "Plan mode"),
    # A Factory agent that writes no code runs in build mode, and still only on this computer.
    ("factory_owned", True, "A Factory agent"),
])
def test_old_assignment_cannot_recover_or_lease_a_local_only_task_on_a_worker(
    tmp_path: Path, field: str, value: object, refusal: str,
) -> None:
    service = service_with(tmp_path, FakeEngine())
    task, remote = remote_task(tmp_path, service)
    service.store.update_session(task.id, lambda current: setattr(current, field, value))
    run = service.control.store.get_run(task.run_id)
    run.status = RunStatus.recovering
    service.control.store.save_run(run)
    assert service.recovery_plan(task.id).options == []
    with pytest.raises(RuntimeError, match=refusal):
        service.recover(task.id, remote.id, allow_recreate=True)
    assert service.remote.acquire_lease(remote.id) is None
    stopped = service.control.store.get_run(run.id)
    assert stopped.status == RunStatus.failed and stopped.lease_id is None


def test_restart_preserves_a_remote_approval_even_with_a_stale_session_computer(tmp_path: Path) -> None:
    first = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, first)
    run, lease = first.control.acquire_lease(remote.id)
    runtime_event(first, run, lease, 1, "status", {"status": "ready"})
    runtime_event(first, run, lease, 2, "status", {"status": "running"})
    runtime_event(first, run, lease, 3, "status", {"status": "awaiting_approval"})
    runtime_event(first, run, lease, 4, "approval", {"approvalId": "approval-1", "method": "command"})
    before = first.control.store.get_run(run.id)
    session = first.store.load_session(created.id)
    session.computer_id = "stale-owner"
    first.store.save_session(session)

    restarted = service_with(tmp_path, FakeEngine())

    assert restarted.control.store.get_run(run.id) == before
    assert restarted.store.load_session(created.id) == session
    assert restarted.get_session(created.id).pending_approval.id == "approval-1"
    runtime_event(restarted, run, lease, 5, "turn_completed", {"status": "completed"})
    assert restarted.get_session(created.id).status == SessionStatus.completed


def test_terminal_replays_output_and_shares_runtime_across_turns(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    started = service.start_terminal(created.id, CREDS, 120, 40)
    assert started.status.value == "running"
    assert engine.terminal_size == (120, 40)
    assert engine.terminal_output is not None
    engine.terminal_output("aGVsbG8=", "stdout", False)

    replay = service.terminal(created.id)
    assert [item.data_base64 for item in replay.items] == ["aGVsbG8="]
    assert service.terminal(created.id, after=replay.next_seq).items == []

    service.submit_turn(created.id, "Second turn", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.existing_ids == [None]
    assert service.terminal(created.id).status.value == "running"

    service.write_terminal(created.id, "bHMK")
    service.resize_terminal(created.id, 90, 24)
    service.stop_terminal(created.id)
    assert engine.terminal_writes == [(engine.terminal_process_id, "bHMK")]
    assert engine.terminal_size == (90, 24)
    assert engine.terminal_stops == [engine.terminal_process_id]


def test_terminal_start_failure_is_not_left_running(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    engine.terminal_start_error = True

    with pytest.raises(RuntimeError, match="terminal secret-ish failure"):
        service.start_terminal(created.id, CREDS, 100, 30)
    failed = service.terminal(created.id)
    assert failed.status.value == "failed"
    assert failed.error == "Terminal process failed to start"


def test_task_terminals_run_independently_and_keep_their_names(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    task_updated_at = service.get_session(created.id).updated_at

    first = service.create_terminal_tab(created.id)
    second = service.create_terminal_tab(created.id)
    assert (first.label, second.label) == ("Terminal 1", "Terminal 2")
    second = service.rename_terminal_tab(created.id, second.id, "Dev server")
    assert second.label == "Dev server"
    restored = service_with(tmp_path, FakeEngine())
    assert [item.label for item in restored.terminals(created.id).items] == [
        "Terminal 1", "Dev server"
    ]

    service.start_terminal_tab(created.id, first.id, CREDS, 100, 30)
    service.start_terminal_tab(created.id, second.id, CREDS, 120, 40)
    first_process, second_process = engine.terminal_process_ids
    assert first_process != second_process
    assert engine.terminal_sizes == {first_process: (100, 30), second_process: (120, 40)}

    engine.terminal_outputs[first_process]("Zmlyc3Q=", "stdout", False)
    engine.terminal_outputs[second_process]("c2Vjb25k", "stdout", False)
    assert [item.data_base64 for item in service.terminal_tab(created.id, first.id).items] == ["Zmlyc3Q="]
    assert [item.data_base64 for item in service.terminal_tab(created.id, second.id).items] == ["c2Vjb25k"]

    service.write_terminal_tab(created.id, first.id, "bHMK")
    service.resize_terminal_tab(created.id, second.id, 90, 24)
    assert engine.terminal_writes[-1] == (first_process, "bHMK")
    assert engine.terminal_sizes[second_process] == (90, 24)

    engine.terminal_exits[first_process](0, None)
    states = {item.id: item for item in service.terminals(created.id).items}
    assert states[first.id].status.value == "exited"
    assert states[second.id].status.value == "running"

    service.delete_terminal_tab(created.id, first.id)
    service.delete_terminal_tab(created.id, second.id)
    assert service.terminals(created.id).items == []
    assert second_process in engine.terminal_stops
    assert service.get_session(created.id).updated_at == task_updated_at


def test_a_local_terminal_wait_returns_soon_after_stop(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    tab = service.create_terminal_tab(created.id)
    service.start_terminal_tab(created.id, tab.id, CREDS, 100, 30)
    stop = threading.Event()
    returned: list[float] = []
    pages: list[TerminalPage] = []

    def wait(read) -> None:
        pages.append(read())
        returned.append(time.monotonic())

    for read in (
        lambda: service.wait_for_terminal_tab(created.id, tab.id, 0, 15.0, stop=stop),
        lambda: service.wait_for_terminal(created.id, 0, 15.0, stop=stop),
    ):
        stop.clear()
        returned.clear()
        pages.clear()
        waiter = threading.Thread(target=wait, args=(read,))
        waiter.start()
        time.sleep(0.2)
        stopped_at = time.monotonic()
        stop.set()
        waiter.join(timeout=2)

        assert returned, "the local terminal wait did not return after stop"
        assert returned[0] - stopped_at < 0.5
        assert (pages[0].status, pages[0].items) == (TerminalStatus.running, [])


def test_terminal_start_reads_config_after_acquiring_runtime_lock(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    tab = service.create_terminal_tab(created.id)

    runtime_lock = service.runtimes.session_lock(created.id)
    runtime_lock.acquire()
    errors: list[BaseException] = []

    def start_terminal() -> None:
        try:
            service.start_terminal_tab(created.id, tab.id, CREDS, 100, 30)
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    thread = threading.Thread(target=start_terminal)
    thread.start()
    time.sleep(0.05)
    service.runtimes.close_locked(created.id)
    service.store.update_session(
        created.id,
        lambda current: setattr(current, "model", "updated-model"),
    )
    runtime_lock.release()
    thread.join(timeout=1)

    assert not thread.is_alive()
    assert errors == []
    assert engine.configs[-1].model == "updated-model"


def test_goal_command_uses_engine_goal_lifecycle(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    service.submit_turn(created.id, "/goal Finish the migration and keep tests green", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)

    assert engine.goals == ["Finish the migration and keep tests green"]
    assert engine.prompts == ["First turn"]


def test_goal_command_supports_view_edit_pause_resume_and_clear(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    service.submit_turn(created.id, "/goal set Ship the migration", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    service.submit_turn(created.id, "/goal edit Ship the migration with Windows tests", CREDS)
    service.submit_turn(created.id, "/goal pause", CREDS)
    service.submit_turn(created.id, "/goal", CREDS)
    assert engine.goal == {
        "objective": "Ship the migration with Windows tests",
        "status": "paused",
    }

    service.submit_turn(created.id, "/goal resume", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.goal_resumes == 1
    service.submit_turn(created.id, "/goal clear", CREDS)
    assert engine.goal is None
    assert engine.prompts == ["First turn"]


def test_status_answers_at_once_and_compact_runs_as_a_turn_of_its_own(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.goal = {"objective": "Ship it", "status": "active", "tokensUsed": 42}
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    service.store.update_session(created.id, lambda session: setattr(session, "factory_owned", True))

    service.submit_turn(created.id, "/status", CREDS)
    assert service.submit_turn(created.id, "/compact", CREDS).status == SessionStatus.running
    wait_for_turn_thread(created.id)

    assert service.get_session(created.id).status == SessionStatus.completed
    assert engine.prompts == ["First turn"]
    assert engine.compactions == 1
    items = service.events(created.id).items
    assert "Goal (active): Ship it" in "\n".join(event.text for event in items)
    assert [(event.title, event.data) for event in items if event.turn_id == "compact-1"] == [
        ("Agent started", {"command": "compact"}),
        ("Context compaction", {"type": "contextCompaction", "trigger": "manual"}),
        ("Task completed", {"status": "completed", "factory_terminal_status": "completed"}),
    ]
    assert not [event for event in items if event.title == "Compaction started"]


def test_a_queued_read_only_command_does_not_continue_a_completed_task(tmp_path: Path) -> None:
    # The queued form of D7: /status typed while the task was still working is
    # delivered after the turn completes and must leave the task Completed.
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(SessionCreateRequest(path=str(repo), prompt="Start work"), CREDS, "fake", "gpt")
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    before = service.get_session(created.id)
    queued = QueuedInstruction(id="queued-status", prompt="/status")
    service.store.update_session(created.id, lambda session: session.queued_instructions.append(queued))

    after = service.run_next_queued(created.id, CREDS, queued.id)

    assert after.status == SessionStatus.completed
    assert after.run_id == before.run_id
    assert after.queued_instructions == []
    status_events = [event for event in service.events(created.id).items if event.title == "Task status"]
    assert len(status_events) == 1
    assert status_events[0].text.startswith("Status: completed")


def test_queue_continues_after_an_immediate_command_without_reusing_its_id(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    first = QueuedInstruction(id="queued-status", prompt="/status")
    second = QueuedInstruction(id="queued-turn", prompt="Second turn")
    service.store.update_session(
        created.id,
        lambda session: session.queued_instructions.extend([first, second]),
    )

    started = service.run_next_queued(created.id, CREDS, first.id)
    assert started.status == SessionStatus.running
    wait_for_status(service, created.id, SessionStatus.completed)

    assert engine.prompts == ["First turn", "Second turn"]
    assert service.get_session(created.id).queued_instructions == []


def test_a_compaction_holds_the_turn_until_it_ends_and_queued_work_follows_as_its_own_turn(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    engine.block_compact = True

    service.submit_turn(created.id, "/compact", CREDS)
    assert engine.compact_started.wait(timeout=ENGINE_START_TIMEOUT)

    assert service.get_session(created.id).status == SessionStatus.running
    with pytest.raises(RuntimeError, match="already has a running turn"):
        service.submit_turn(created.id, "Do not race compaction", CREDS)
    # Codex refuses to steer a compaction turn, so the instruction waits in the queue.
    with pytest.raises(StateConflict, match="Wait for the compaction to finish"):
        service.steer(created.id, "Steer into the compaction")
    with pytest.raises(RuntimeError, match="Queue /compact"):
        service.steer(created.id, "/compact")
    service.steer(created.id, "/status")
    service.queue_turn(created.id, "After compaction")

    engine.release_compact.set()
    deadline = time.monotonic() + 3
    while engine.prompts != ["First turn", "After compaction"] and time.monotonic() < deadline:
        time.sleep(0.01)
    wait_for_turn_thread(created.id)

    assert engine.prompts == ["First turn", "After compaction"]
    assert engine.compactions == 1
    assert engine.steers == []
    # The queued prompt opens its own turn once the compaction's turn ends.
    after = [(event.title, event.text, event.turn_id) for event in service.events(created.id).items][-5:]
    assert after[:3] == [
        ("Context compaction", "", "compact-1"),
        ("Task completed", "", "compact-1"),
        ("You", "After compaction", None),
    ]
    assert service.get_session(created.id).status == SessionStatus.completed


def test_a_compact_sent_while_a_prompt_turn_runs_is_refused(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    engine.block_until_release = True
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=2)

    with pytest.raises(RuntimeError, match="already has a running turn"):
        service.submit_turn(created.id, "/compact", CREDS)
    with pytest.raises(RuntimeError, match="Queue /compact"):
        service.steer(created.id, "/compact")

    engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    assert engine.compactions == 0


def test_unsupported_slash_command_is_explained_without_starting_a_turn(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    with pytest.raises(ValueError, match=r"/teleport is not supported by Fake"):
        service.submit_turn(created.id, "/teleport", CREDS)
    assert engine.prompts == ["First turn"]


def test_client_commands_and_unexpected_arguments_never_leak_into_model_turns(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    with pytest.raises(ValueError, match="opens a Code workspace control"):
        service.submit_turn(created.id, "/permissions please", CREDS)
    with pytest.raises(ValueError, match="does not accept an argument"):
        service.submit_turn(created.id, "/status verbose", CREDS)
    service.submit_turn(created.id, "/goal\tset Ship with Windows coverage", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)

    assert engine.goals == ["Ship with Windows coverage"]
    assert engine.prompts == ["First turn"]


def test_review_command_uses_codex_native_review_lifecycle(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    service.submit_turn(created.id, "/review", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)

    assert engine.reviews == 1
    assert engine.prompts == ["First turn"]


def test_task_controls_persist_and_restart_idle_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding import runtime as runtime_module

    monkeypatch.setattr(runtime_module, "_zdr_known_on", lambda _credentials: False)
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    updated = service.update_session_config(
        created.id,
        SessionUpdateRequest(
            model="other-model",
            permission_mode=PermissionMode.full_access,
            reasoning_effort="high",
            service_tier="priority",
            personality="friendly",
            network_access=False,
            web_search=True,
        ),
    )
    assert updated.model == "other-model"
    assert updated.permission_mode == PermissionMode.full_access
    assert updated.network_access is True
    assert updated.web_search is True
    assert engine.closed == 1

    service.submit_turn(created.id, "Second turn", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    config = engine.configs[-1]
    assert config.model == "other-model"
    assert config.reasoning_effort == "high"
    assert config.service_tier == "priority"
    assert config.personality == "friendly"
    assert config.network_access is True
    assert config.web_search is True



@pytest.mark.parametrize(("state", "web_search"), [("on", False), ("off", True), ("unknown", True)])
def test_zdr_turns_off_codex_web_search_only_when_known_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str, web_search: bool,
) -> None:
    # Codex runs on MindsHub, which drops web search under ZDR; a failed read keeps it.
    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState

    asked: list[str] = []

    async def zdr_state_quietly(*, bearer_token, org_id, user_id):
        asked.append(bearer_token)
        return ZdrState(state)

    monkeypatch.setattr(mindshub_zdr, "zdr_state_quietly", zdr_state_quietly)
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn", web_search=False), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.configs[-1].web_search is False
    assert asked == []

    service.update_session_config(created.id, SessionUpdateRequest(web_search=True))
    engine.is_closed = False
    service.submit_turn(created.id, "Second turn", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)

    assert engine.configs[-1].web_search is web_search
    assert asked == [CREDS.minds_api_key]


def _reopening_engine() -> FakeEngine:
    """A FakeEngine whose reopened runtime is live again after a restart closed the last one."""
    engine = FakeEngine()
    open_session = engine.open_session

    def reopen(**kwargs):
        engine.is_closed = False
        return open_session(**kwargs)

    engine.open_session = reopen
    return engine


@pytest.mark.parametrize(("later", "restarted"), [("on", True), ("off", False), ("unknown", False)])
def test_reused_codex_runtime_drops_web_search_once_zdr_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: str, restarted: bool,
) -> None:
    # A runtime opened before ZDR came on restarts without web search at the next turn, resuming its thread.
    from dataclasses import replace

    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState

    state = {"zdr": "off"}
    asked: list[tuple[str, str, str]] = []

    async def zdr_state_quietly(*, bearer_token, org_id, user_id):
        asked.append((bearer_token, org_id, user_id))
        return ZdrState(state["zdr"])

    monkeypatch.setattr(mindshub_zdr, "zdr_state_quietly", zdr_state_quietly)
    creds = replace(CREDS, org_id="org-1", user_id="user-1")
    repo = repository(tmp_path)
    engine = _reopening_engine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), creds, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    service.update_session_config(created.id, SessionUpdateRequest(web_search=True))
    service.submit_turn(created.id, "Second turn", creds)
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.configs[-1].web_search is True
    opens, closes = len(engine.configs), engine.closed

    state["zdr"] = later
    service.submit_turn(created.id, "Third turn", creds)
    wait_for_status(service, created.id, SessionStatus.completed)

    assert asked[-1] == (CREDS.minds_api_key, "org-1", "user-1")
    assert engine.prompts[-1] == "Third turn"
    if restarted:
        assert engine.closed == closes + 1
        assert len(engine.configs) == opens + 1
        assert engine.configs[-1].web_search is False
        assert engine.existing_ids[-1] == "engine-session-1"
    else:
        assert engine.closed == closes
        assert len(engine.configs) == opens


def _web_search_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A task whose runtime runs with web search on while ZDR is off; flip ``state["zdr"]`` to change it."""
    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState

    state = {"zdr": "off"}

    async def zdr_state_quietly(*, bearer_token, org_id, user_id):
        return ZdrState(state["zdr"])

    monkeypatch.setattr(mindshub_zdr, "zdr_state_quietly", zdr_state_quietly)
    engine = _reopening_engine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    service.update_session_config(created.id, SessionUpdateRequest(web_search=True))
    service.submit_turn(created.id, "Second turn", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.configs[-1].web_search is True
    return service, engine, created, state


def _run_turn(service, session_id: str, prompt: str) -> None:
    service.submit_turn(session_id, prompt, CREDS)
    wait_for_status(service, session_id, SessionStatus.completed)


def test_zdr_restart_waits_for_a_running_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A restart would kill the terminal, so the runtime keeps web search until the terminal stops.
    service, engine, created, state = _web_search_task(tmp_path, monkeypatch)
    service.start_terminal(created.id, CREDS, 120, 40)
    opens, closes = len(engine.configs), engine.closed

    state["zdr"] = "on"
    _run_turn(service, created.id, "Third turn")
    assert (len(engine.configs), engine.closed) == (opens, closes)
    assert service.terminal(created.id).status.value == "running"

    engine.terminal_exit(0, None)
    _run_turn(service, created.id, "Fourth turn")
    assert engine.closed == closes + 1
    assert engine.configs[-1].web_search is False


def test_zdr_restart_resumes_the_runtimes_own_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A task that only ran commands (a first /goal) hasn't saved its thread id; the restart must not start afresh.
    service, engine, created, state = _web_search_task(tmp_path, monkeypatch)
    unsaved = service.get_session(created.id).model_copy(update={"engine_session_id": None})
    state["zdr"] = "on"

    service.runtimes.open(unsaved, CREDS, recheck_zdr=True)

    assert engine.configs[-1].web_search is False
    assert engine.existing_ids[-1] == "engine-session-1"


def test_zdr_restart_falls_back_to_the_tasks_thread_when_the_runtimes_cant_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A command-opened thread may have no history yet; the reopen then uses the task's own id.
    service, engine, created, state = _web_search_task(tmp_path, monkeypatch)
    unsaved = service.get_session(created.id).model_copy(update={"engine_session_id": None})
    open_session = engine.open_session
    attempts: list[str | None] = []

    def resume_fails_once(**kwargs):
        attempts.append(kwargs["existing_session_id"])
        if len(attempts) == 1:
            raise RuntimeError("no rollout for this thread")
        return open_session(**kwargs)

    engine.open_session = resume_fails_once
    state["zdr"] = "on"

    service.runtimes.open(unsaved, CREDS, recheck_zdr=True)

    assert attempts == ["engine-session-1", None]
    assert engine.configs[-1].web_search is False


def test_zdr_restart_uses_the_orgs_recent_answer_when_mindshub_cant_say(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The real ZDR read runs; MindsHub answers unknown and the org's recent "on" answer stands in.
    from dataclasses import replace

    from cowork.services import mindshub_teams
    from cowork.services.mindshub_teams import MindsHubPermissions, ZdrState

    answer = {"value": MindsHubPermissions(zdr_mode="off", organization_id="org-1")}

    async def cached_read(_cache, **_kwargs):
        return answer["value"]

    monkeypatch.setattr(mindshub_teams, "_cached_read", cached_read)
    creds = replace(CREDS, org_id="org-1", user_id="user-1")
    engine = _reopening_engine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="First turn", web_search=True),
        creds, "fake", "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.configs[-1].web_search is True

    answer["value"] = MindsHubPermissions()
    mindshub_teams._org_zdr_seen["org-1"] = (ZdrState.ON, time.monotonic())
    service.submit_turn(created.id, "Second turn", creds)
    wait_for_status(service, created.id, SessionStatus.completed)

    assert engine.closed == 1
    assert engine.configs[-1].web_search is False


def test_reused_codex_runtime_without_web_search_skips_the_zdr_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState

    asked: list[str] = []

    async def zdr_state_quietly(*, bearer_token, org_id, user_id):
        asked.append(bearer_token)
        return ZdrState.ON

    monkeypatch.setattr(mindshub_zdr, "zdr_state_quietly", zdr_state_quietly)
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn", web_search=False), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    service.submit_turn(created.id, "Second turn", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)

    assert asked == []
    assert engine.closed == 0
    assert len(engine.configs) == 1


def _task_with_a_running_turn(tmp_path: Path, engine: FakeEngine, mode: PermissionMode):
    engine.block_until_release = True
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="First turn", permission_mode=mode),
        CREDS, "fake", "fake-model",
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)
    return service, created


@pytest.mark.parametrize(("before", "after"), [
    (PermissionMode.supervised, PermissionMode.full_access),
    (PermissionMode.full_access, PermissionMode.supervised),
])
def test_a_permission_chosen_mid_turn_starts_with_the_next_turn(
    tmp_path: Path, before: PermissionMode, after: PermissionMode,
) -> None:
    engine = _reopening_engine()
    service, created = _task_with_a_running_turn(tmp_path, engine, before)

    updated = service.update_session_config(created.id, SessionUpdateRequest(permission_mode=after))
    assert (updated.permission_mode, updated.next_permission_mode) == (before, after)
    assert engine.closed == 0
    # Queued work is the next turn, with nothing sent by hand in between.
    service.queue_turn(created.id, "Second turn")
    engine.release_events.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and engine.prompts[-1] != "Second turn":
        time.sleep(0.01)
    wait_for_status(service, created.id, SessionStatus.completed)

    assert [config.permission_mode for config in engine.configs] == [before, after]
    settled = service.get_session(created.id)
    assert (settled.permission_mode, settled.next_permission_mode) == (after, None)
    assert settled.network_access is True


def test_permission_changed_after_reservation_waits_for_the_following_turn(tmp_path: Path, monkeypatch) -> None:
    engine = _reopening_engine()
    service, created = _task_with_a_running_turn(tmp_path, engine, PermissionMode.supervised)
    engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.completed)

    # Hold the worker after the server has accepted the turn but before it opens the runtime.
    release = threading.Event()
    execute = service.turns.execute

    def delayed_execute(*args, **kwargs):
        assert release.wait(timeout=5)
        execute(*args, **kwargs)

    monkeypatch.setattr(service.turns, "execute", delayed_execute)
    service.submit_turn(created.id, "Second turn", CREDS)
    try:
        service.update_session_config(created.id, SessionUpdateRequest(permission_mode=PermissionMode.full_access))
    finally:
        release.set()
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.configs[-1].permission_mode == PermissionMode.supervised
    assert service.get_session(created.id).next_permission_mode == PermissionMode.full_access
    _run_turn(service, created.id, "Third turn")
    assert engine.configs[-1].permission_mode == PermissionMode.full_access


def test_choosing_the_running_permission_again_drops_the_change(tmp_path: Path) -> None:
    engine = _reopening_engine()
    service, created = _task_with_a_running_turn(tmp_path, engine, PermissionMode.supervised)

    service.update_session_config(created.id, SessionUpdateRequest(permission_mode=PermissionMode.full_access))
    back = service.update_session_config(created.id, SessionUpdateRequest(permission_mode=PermissionMode.supervised))
    assert back.next_permission_mode is None
    engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.completed)
    _run_turn(service, created.id, "Second turn")
    assert len(engine.configs) == 1


def test_only_the_permission_can_change_mid_turn(tmp_path: Path) -> None:
    engine = _reopening_engine()
    service, created = _task_with_a_running_turn(tmp_path, engine, PermissionMode.supervised)

    with pytest.raises(RuntimeError, match="Wait for the active turn"):
        service.update_session_config(
            created.id, SessionUpdateRequest(permission_mode=PermissionMode.full_access, model="other-model")
        )
    assert service.get_session(created.id).next_permission_mode is None
    engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.completed)


def test_a_chosen_permission_waits_for_the_task_terminal(tmp_path: Path) -> None:
    # Applying it restarts the runtime, which would end the terminal.
    engine = _reopening_engine()
    service, created = _task_with_a_running_turn(tmp_path, engine, PermissionMode.supervised)
    service.update_session_config(created.id, SessionUpdateRequest(permission_mode=PermissionMode.full_access))
    engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.completed)

    service.start_terminal(created.id, CREDS, 120, 40)
    with pytest.raises(RuntimeError, match="Stop the task terminal"):
        service.submit_turn(created.id, "Second turn", CREDS)
    engine.terminal_exit(0, None)
    _run_turn(service, created.id, "Second turn")
    assert engine.configs[-1].permission_mode == PermissionMode.full_access


def test_task_controls_clear_the_effort_only_on_an_explicit_null(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    service.update_session_config(created.id, SessionUpdateRequest(reasoning_effort="max"))

    kept = service.update_session_config(created.id, SessionUpdateRequest(model="other-model"))
    assert kept.reasoning_effort == "max"

    cleared = service.update_session_config(
        created.id, SessionUpdateRequest(model="no-levels-model", reasoning_effort=None)
    )
    assert cleared.model == "no-levels-model"
    assert cleared.reasoning_effort is None

def test_steering_reaches_active_engine_and_is_recorded(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    service.steer(created.id, "Focus on tests")
    wait_for_steers(engine)
    assert engine.steers == [("turn-1", "Focus on tests")]
    assert service.events(created.id).items[-1].text == "Focus on tests"
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


def test_a_steer_codex_has_not_confirmed_is_recorded_and_followed(tmp_path: Path) -> None:
    # When Codex does not answer turn/steer in time the instruction is still in
    # flight. Record it as unconfirmed and report what finally happened, rather
    # than rejecting it and inviting the user to send it twice.
    repo = repository(tmp_path)
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    engine.steer_pending = SteerOutcome()
    service.steer(created.id, "Focus on tests")
    recorded = service.events(created.id).items[-1]
    assert recorded.type == EventType.user_message
    assert recorded.title == "Follow-up (unconfirmed)"
    assert recorded.phase == "pending"
    assert recorded.text == "Focus on tests"

    engine.steer_pending.settle(False, "turn is not active")
    failed = service.events(created.id).items[-1]
    assert failed.type == EventType.error
    assert failed.title == "Follow-up not delivered"
    assert "Send it again" in failed.text

    engine.steer_pending = SteerOutcome()
    queued = service.queue_turn(created.id, "Also add a README")
    instruction_id = queued.queued_instructions[0].id
    after = service.steer_queued_turn(created.id, instruction_id)
    assert after.queued_instructions == []  # in flight, not re-queued: it must not run twice
    engine.steer_pending.settle(True)
    delivered = service.events(created.id).items[-1]
    assert delivered.type == EventType.command_result
    assert delivered.title == "Follow-up delivered"

    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


def test_steering_during_engine_start_is_queued(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_open=True, block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.opened.wait(timeout=1)

    service.steer(created.id, "Focus on tests")
    engine.release_open.set()
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    wait_for_steers(engine)
    assert engine.steers == [("turn-1", "Focus on tests")]
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


def test_native_turn_commands_must_be_queued_while_another_turn_runs(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    with pytest.raises(RuntimeError, match=r"Queue /review"):
        service.steer(created.id, "/review")
    with pytest.raises(RuntimeError, match=r"Queue /init"):
        service.steer(created.id, "/init")
    with pytest.raises(RuntimeError, match="Queue this goal command"):
        service.steer(created.id, "/goal set Ship it")

    assert engine.steers == []
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


def test_attachmentless_command_is_rejected_before_it_enters_the_queue(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    attachment = repo / "notes.txt"
    attachment.write_text("context\n", encoding="utf-8")
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    with pytest.raises(ValueError, match=r"/review does not accept file attachments"):
        service.queue_turn(
            created.id,
            "/review",
            attachments=[InputReference(name="notes.txt", path=str(attachment))],
        )

    assert service.get_session(created.id).queued_instructions == []
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


def test_queued_instruction_runs_as_the_next_turn_and_is_persisted(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    engine.block_until_release = True
    engine.started.clear()
    service.submit_turn(created.id, "Long second turn", CREDS)
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    queued = service.queue_turn(created.id, "Run this after the current work")
    assert [item.prompt for item in queued.queued_instructions] == ["Run this after the current work"]
    assert service.events(created.id).items[-1].title == "Queued next"

    engine.release_events.set()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and len(engine.prompts) < 3:
        time.sleep(0.01)
    assert engine.prompts == ["First turn", "Long second turn", "Run this after the current work"]
    wait_for_status(service, created.id, SessionStatus.completed)
    finished = wait_for_run_to_follow(service, created.id)
    assert finished.queued_instructions == []
    assert finished.run_id != queued.run_id
    assert finished.run_status == "completed"


def test_queued_instruction_can_be_removed_before_it_runs(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    queued = service.queue_turn(created.id, "No longer needed")
    instruction_id = queued.queued_instructions[0].id
    updated = service.remove_queued_turn(created.id, instruction_id)
    assert updated.queued_instructions == []

    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)
    assert engine.prompts == ["Long turn"]


def test_queued_instruction_can_be_promoted_to_the_active_turn(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    queued = service.queue_turn(created.id, "Focus on the Windows build now")
    instruction_id = queued.queued_instructions[0].id
    updated = service.steer_queued_turn(created.id, instruction_id)

    wait_for_steers(engine)
    assert updated.queued_instructions == []
    assert engine.steers == [("turn-1", "Focus on the Windows build now")]
    assert service.events(created.id).items[-1].text == "Focus on the Windows build now"
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


def test_non_steerable_queued_command_remains_queued(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)

    queued = service.queue_turn(created.id, "/review")
    instruction_id = queued.queued_instructions[0].id
    with pytest.raises(RuntimeError, match=r"Queue /review"):
        service.steer_queued_turn(created.id, instruction_id)

    assert [item.id for item in service.get_session(created.id).queued_instructions] == [instruction_id]
    assert engine.steers == []
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


def test_failed_queue_promotion_restores_the_instruction(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model"
    )
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)
    wait_for_steerable_turn(service, created.id)

    queued = service.queue_turn(created.id, "Try this immediately")
    instruction_id = queued.queued_instructions[0].id
    engine.steer_error = True
    with pytest.raises(RuntimeError, match="adapter rejected steer"):
        service.steer_queued_turn(created.id, instruction_id)

    restored = service.get_session(created.id).queued_instructions
    assert [item.id for item in restored] == [instruction_id]
    assert engine.steers == []
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


#: A Factory Stop's wrap-up text, as cowork.factory.engine_wrap_up queues it.
WRAP_UP_TEXT = "Write your resume card, then stop."
WRAP_UP = EngineSubmission(launch_seq=1, spans=[], wrap_up_attempt_id="attempt-1")


def _queued_prompts(service, session_id: str) -> list[str]:
    return [item.prompt for item in service.get_session(session_id).queued_instructions]


def _wait_for_prompts(engine: FakeEngine, count: int) -> None:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and len(engine.prompts) < count:
        time.sleep(0.01)


def test_queue_turn_refuses_a_task_with_no_turn_running_with_no_active_turn(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model")
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    with pytest.raises(NoActiveTurn):
        service.queue_turn(created.id, WRAP_UP_TEXT, factory_input=WRAP_UP, first=True)


def test_a_wrap_up_text_runs_next_and_neither_the_queue_nor_a_go_runs_after_it(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    builds: list[str] = []
    service.turns._send_factory_build = lambda session_id, credentials: builds.append(session_id)
    service._wrap_up_is_current = lambda session_id, attempt_id: attempt_id == "attempt-1"
    created = service.create_session(SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model")
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    # A turn with no wrap-up behind it offers a pending go its build turn.
    assert builds == [created.id]
    builds.clear()

    engine.block_until_release = True
    engine.started.clear()
    service.submit_turn(created.id, "Long second turn", CREDS)
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)
    service.queue_turn(created.id, "Queued before the Stop")
    service.queue_turn(created.id, WRAP_UP_TEXT, factory_input=WRAP_UP, first=True)
    assert _queued_prompts(service, created.id) == [WRAP_UP_TEXT, "Queued before the Stop"]

    engine.release_events.set()
    _wait_for_prompts(engine, 3)
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    assert engine.prompts == ["First turn", "Long second turn", WRAP_UP_TEXT]
    assert _queued_prompts(service, created.id) == ["Queued before the Stop"]
    assert builds == []


def test_a_wrap_up_text_whose_stop_ended_is_dropped_and_the_queue_goes_on(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    service._wrap_up_is_current = lambda session_id, attempt_id: False
    created = service.create_session(SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model")
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)

    engine.block_until_release = True
    engine.started.clear()
    service.submit_turn(created.id, "Long second turn", CREDS)
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)
    service.queue_turn(created.id, "Queued before the Stop")
    service.queue_turn(created.id, WRAP_UP_TEXT, factory_input=WRAP_UP, first=True)

    engine.release_events.set()
    _wait_for_prompts(engine, 3)
    wait_for_status(service, created.id, SessionStatus.completed)
    wait_for_turn_thread(created.id)
    assert engine.prompts == ["First turn", "Long second turn", "Queued before the Stop"]
    assert _queued_prompts(service, created.id) == []
    assert "Queued instruction removed" in [event.title for event in service.events(created.id).items]


def test_remove_and_steer_refuse_a_wrap_up_text(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model")
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)
    wait_for_steerable_turn(service, created.id)
    queued = service.queue_turn(created.id, WRAP_UP_TEXT, factory_input=WRAP_UP, first=True)
    instruction_id = queued.queued_instructions[0].id

    with pytest.raises(WrapUpInstruction, match="Use Stop to end it without its note"):
        service.remove_queued_turn(created.id, instruction_id)
    with pytest.raises(WrapUpInstruction, match="Use Stop to end it without its note"):
        service.steer_queued_turn(created.id, instruction_id)
    assert _queued_prompts(service, created.id) == [WRAP_UP_TEXT]
    assert engine.steers == []
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


def test_a_turn_that_ends_any_way_but_completed_withdraws_the_wrap_up_text(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(SessionCreateRequest(path=str(repo), prompt="Long turn"), CREDS, "fake", "fake-model")
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)
    service.queue_turn(created.id, "Queued before the Stop")
    service.queue_turn(created.id, WRAP_UP_TEXT, factory_input=WRAP_UP, first=True)

    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)
    wait_for_turn_thread(created.id)
    assert _queued_prompts(service, created.id) == ["Queued before the Stop"]
    assert engine.prompts == ["Long turn"]


def test_turn_accepts_native_file_references_and_workspace_mentions(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    source = repo / "src"
    source.mkdir()
    referenced = source / "feature.py"
    referenced.write_text("VALUE = 1\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "add feature")
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(
            path=str(repo),
            prompt="Inspect the referenced file",
            attachments=[InputReference(name="src/feature.py", path=str(referenced))],
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    created = wait_for_status(service, created.id, SessionStatus.completed)

    assert len(engine.attachments[0]) == 1
    assert engine.attachments[0][0].name == "src/feature.py"
    assert engine.attachments[0][0].path == str(Path(created.workspace_path, "src", "feature.py"))
    assert service.workspace_files(created.id, "feature") == [{
        "name": "src/feature.py",
        "path": str(Path(created.workspace_path, "src", "feature.py")),
        "kind": "mention",
    }]

    service.submit_turn(
        created.id,
        "Inspect the source folder",
        CREDS,
        [InputReference(name="src/", path=str(source), kind="mention")],
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.attachments[1][0].name == "src/"
    assert engine.attachments[1][0].path == str(Path(created.workspace_path, "src"))
    assert service.workspace_files(created.id, "src")[0] == {
        "name": "src/",
        "path": str(Path(created.workspace_path, "src")),
        "kind": "mention",
    }


def test_a_messages_attachments_are_recorded_with_it(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    notes = tmp_path / "notes.txt"
    notes.write_text("context\n", encoding="utf-8")
    shot = tmp_path / "screen.png"
    shot.write_bytes(b"png")
    engine = FakeEngine()
    service = service_with(tmp_path, engine)

    def user_messages(session_id: str) -> list:
        return [item for item in service.events(session_id).items if item.type == EventType.user_message]

    created = service.create_session(
        SessionCreateRequest(
            path=str(repo),
            prompt="Use the notes",
            attachments=[
                InputReference(name="notes.txt", path=str(notes)),
                InputReference(name="screen.png", path=str(shot), kind="local_image"),
            ],
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    assert user_messages(created.id)[0].data == {"attachments": [
        {"name": "notes.txt", "kind": "mention"},
        {"name": "screen.png", "kind": "local_image"},
    ]}

    engine.block_until_release = True
    engine.started.clear()
    service.submit_turn(created.id, "Again", CREDS, [InputReference(name="notes.txt", path=str(notes))])
    assert engine.started.wait(timeout=ENGINE_START_TIMEOUT)
    assert user_messages(created.id)[-1].data == {"attachments": [{"name": "notes.txt", "kind": "mention"}]}

    service.steer(created.id, "Look here too", [InputReference(name="screen.png", path=str(shot), kind="local_image")])
    wait_for_steers(engine)
    assert user_messages(created.id)[-1].data["attachments"] == [{"name": "screen.png", "kind": "local_image"}]

    queued = service.queue_turn(created.id, "Then this", [InputReference(name="notes.txt", path=str(notes))])
    assert user_messages(created.id)[-1].data == {
        "queueId": queued.queued_instructions[0].id,
        "attachments": [{"name": "notes.txt", "kind": "mention"}],
    }
    # Nothing beyond the label and kind: no disk path in the timeline.
    assert all(str(tmp_path) not in str(item.data) for item in user_messages(created.id))
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)


def test_a_message_without_attachments_records_none(tmp_path: Path) -> None:
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="Plain"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    first = next(item for item in service.events(created.id).items if item.type == EventType.user_message)
    assert first.data == {}


def test_missing_attachment_is_rejected_before_a_turn_starts(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)

    with pytest.raises(ValueError, match="Attached file is unavailable"):
        service.create_session(
            SessionCreateRequest(
                path=str(repo),
                prompt="Read it",
                attachments=[InputReference(name="missing.txt", path=str(repo / "missing.txt"))],
            ),
            CREDS,
            "fake",
            "fake-model",
        )
    assert engine.prompts == []


def test_task_can_be_renamed_archived_and_restored(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="First turn"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    renamed = service.rename_session(created.id, "  Clear   task name  ")
    assert renamed.title == "Clear task name"
    assert service.set_archived(created.id, True).archived is True
    assert service.list_sessions().items == []
    assert [item.id for item in service.list_sessions(include_archived=True).items] == [created.id]
    assert service.set_archived(created.id, False).archived is False
    assert [item.id for item in service.list_sessions().items] == [created.id]


def test_task_pin_is_persisted_without_changing_activity_order(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Pin this task"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    before = service.get_session(created.id).updated_at

    pinned = service.set_pinned(created.id, True)

    assert pinned.pinned is True
    assert pinned.updated_at == before
    assert service.get_session(created.id).pinned is True
    assert service.set_pinned(created.id, False).pinned is False


def test_fork_copies_conversation_and_working_changes_to_an_independent_worktree(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    parent = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Build the feature"), CREDS, "fake", "fake-model"
    )
    parent = wait_for_status(service, parent.id, SessionStatus.completed)
    changed = Path(parent.workspace_path, "README.md")
    changed.write_text("forked work\n", encoding="utf-8")
    service.set_pinned(parent.id, True)

    child = service.fork_session(parent.id, CREDS)

    assert child.id != parent.id
    assert child.task_id != parent.task_id
    assert child.run_id != parent.run_id
    assert service.control.store.get_task(child.task_id).id == child.task_id
    assert service.control.store.get_run(child.run_id).task_id == child.task_id
    assert child.workspace_path != parent.workspace_path
    assert child.pinned is False
    assert Path(child.workspace_path, "README.md").read_text(encoding="utf-8") == "forked work\n"
    assert child.engine_session_id == "forked-engine-session-1"
    assert engine.closed == 1
    child_events = service.events(child.id).items
    assert any(event.text == "Build the feature" for event in child_events)
    assert child_events[-1].title == "Task forked"

    service.delete_session(parent.id)
    assert Path(child.workspace_path).is_dir()


def test_fork_refuses_to_stop_a_running_parent_terminal(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    parent = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Build the feature"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, parent.id, SessionStatus.completed)
    terminal = service.create_terminal_tab(parent.id)
    service.start_terminal_tab(parent.id, terminal.id, CREDS, 100, 30)

    with pytest.raises(StateConflict, match="Stop running terminals before forking"):
        service.fork_session(parent.id, CREDS)

    assert service.terminal_tab(parent.id, terminal.id).status.value == "running"
    assert engine.closed == 0


def test_fork_writes_the_durable_session_without_the_control_plane_projection(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    parent = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Build the feature"), CREDS, "fake", "fake-model"
    )
    wait_for_status(service, parent.id, SessionStatus.completed)

    child = service.fork_session(parent.id, CREDS)

    stored = service.store.load_session(child.id)
    assert (stored.run_status, stored.computer_name, stored.computer_status) == (None, None, None)
    assert stored.task_capabilities == service.store.load_session(parent.id).task_capabilities
    assert child.run_status == "completed"


def test_tasks_inheriting_a_legacy_default_model_run_with_the_catalog_id(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Legacy model",
        folders=[ProjectFolder(id="repo", name="Repo", path=str(repo))],
        default_engine_id="fake",
        default_model="gpt-5.6-sol",
    ))

    from_project = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Use the project default"),
        CREDS,
        "fake",
        "gpt-5.6-sol",
    )
    from_settings = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Use the settings default", workspace_mode=WorkspaceMode.worktree), CREDS, "fake", "gpt-5.6-sol"
    )
    explicit = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Use an unknown id", model="fable", workspace_mode=WorkspaceMode.worktree), CREDS, "fake", "gpt"
    )

    assert (from_project.model, from_settings.model, explicit.model) == ("gpt", "gpt", "fable")


def test_a_project_default_reasoning_effort_applies_unless_the_task_chooses_its_own(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Effort defaults",
        folders=[ProjectFolder(id="repo", name="Repo", path=str(repo))],
        default_engine_id="fake",
        default_model="fake-model",
        default_reasoning_effort="low",
    ))

    inherited = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Use the project default"), CREDS, "fake", "fake-model"
    )
    chosen = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Pick my own", reasoning_effort="xhigh"), CREDS, "fake", "fake-model"
    )

    assert inherited.reasoning_effort == "low"
    assert chosen.reasoning_effort == "xhigh"
    wait_for_status(service, inherited.id, SessionStatus.completed)
    wait_for_status(service, chosen.id, SessionStatus.completed)


def test_effort_levels_follow_what_the_gateway_advertises_for_the_task_model(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Effort levels",
        folders=[ProjectFolder(id="repo", name="Repo", path=str(repo))],
        default_engine_id="fake",
        default_model="fake-model",
        default_reasoning_effort="max",
    ))
    levels = SimpleNamespace(
        ids=["fake-model", "fake-small"],
        efforts={
            "fake-model": {"efforts": ["low", "high", "max"], "default": "high"},
            "fake-small": {"efforts": ["low", "high"], "default": "low"},
        },
    )

    with pytest.raises(ValueError, match='Reasoning effort "xhigh" isn\'t available for fake-model. It offers: low, high, max.'):
        service.create_session(
            SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Ask for a level it lacks", reasoning_effort="xhigh"),
            CREDS, "fake", "fake-model", model_levels=levels,
        )
    assert service.list_sessions(False).items == []

    inherited = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Inherit max"), CREDS, "fake", "fake-model", model_levels=levels
    )
    other_model = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="A model without max", model="fake-small"),
        CREDS, "fake", "fake-model", model_levels=levels,
    )

    assert inherited.reasoning_effort == "max"
    assert other_model.reasoning_effort is None
    wait_for_status(service, inherited.id, SessionStatus.completed)
    wait_for_status(service, other_model.id, SessionStatus.completed)


def test_approved_engine_picks_preserve_clears_and_code_clients_keep_inheriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Approved picks", folders=[ProjectFolder(id="repo", name="Repo", path=str(repo))],
        default_engine_id="fake", default_model="project-model", default_reasoning_effort="high",
        environment=ProjectEnvironment(port_names=[]),
    ))
    levels = SimpleNamespace(ids=["project-model", "engine-model"], efforts={
        "project-model": {"efforts": ["high"]}, "engine-model": {"efforts": ["low"]},
    })
    common = {"project_id": project.id, "workspace_mode": "in_place", "prompt": "Start the task"}
    for fields, expected in [
        ({}, ("project-model", "high")),
        ({"model": "project-model", "reasoning_effort": None}, ("project-model", None)),
        ({"model": None, "reasoning_effort": "low"}, ("engine-model", "low")),
        ({"model": None, "reasoning_effort": None}, ("engine-model", None)),
    ]:
        task = service.create_session(SessionCreateRequest(**common, **fields), CREDS, "fake", "engine-model",
                                      model_levels=levels)
        assert (task.model, task.reasoning_effort) == expected
        wait_for_status(service, task.id, SessionStatus.completed, timeout=30)
    with pytest.raises(ValueError, match="isn't available for engine-model"):
        service.create_session(SessionCreateRequest(**common, model=None, reasoning_effort="high"),
                               CREDS, "fake", "engine-model", model_levels=levels)

    monkeypatch.setattr(coding, "_service", lambda: service)
    monkeypatch.setattr(coding, "_settings", lambda *_: SimpleNamespace(coding_agent_engine="fake", coding_agent_model="engine-model"))
    monkeypatch.setattr(coding, "_credentials", lambda *_: CREDS)
    monkeypatch.setattr(coding, "_model_levels", lambda _: levels)
    monkeypatch.setattr(coding, "CodeSkillService", lambda _: None)
    app = FastAPI()
    app.add_api_route("/sessions", coding.create_session, methods=["POST"])
    app.dependency_overrides[get_session] = lambda: None
    app.dependency_overrides[get_tenant_scope] = lambda: None
    with TestClient(app) as client:
        schema = app.openapi()["paths"]["/sessions"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        assert schema["$ref"] == "#/components/schemas/SessionCreateRequest"
        response = client.post("/sessions", json={**common, "model": None, "reasoning_effort": None})
        assert response.status_code == 200, response.text
        task = CodingSession.model_validate(response.json())
        assert (task.model, task.reasoning_effort) == ("project-model", "high")
        wait_for_status(service, task.id, SessionStatus.completed, timeout=30)


def test_a_task_never_runs_on_a_router_model(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Router",
        folders=[ProjectFolder(id="repo", name="Repo", path=str(repo))],
        default_engine_id="fake",
        default_model="auto",
    ))

    # Picked for the task, inherited from the project, or the settings default: all refused.
    for request, default in (
        (SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Pick it", model="auto"), "fake-model"),
        (SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Inherit it"), "fake-model"),
        (SessionCreateRequest(path=str(repo), prompt="Default"), "auto"),
    ):
        with pytest.raises(ValueError, match="Code can't run on it"):
            service.create_session(request, CREDS, "fake", default, routers=frozenset({"auto"}))
    assert service.list_sessions(False).items == []

    fixed = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Fixed", model="fake-model"),
        CREDS, "fake", "fake-model", routers=frozenset({"auto"}),
    )
    wait_for_status(service, fixed.id, SessionStatus.completed)


def test_legacy_folder_fork_leaves_edits_and_allocates_no_child(tmp_path: Path) -> None:
    source = tmp_path / "plain"
    source.mkdir()
    (source / "file.txt").write_text("original")
    service = service_with(tmp_path, FakeEngine())
    copy_folders_without_git(service.workspaces)
    task = service.create_session(
        SessionCreateRequest(path=str(source), prompt="Edit", workspace_mode=WorkspaceMode.worktree),
        CREDS, "fake", "fake-model",
    )
    parent = wait_for_status(service, task.id, SessionStatus.completed)
    wait_for_turn_thread(parent.id)
    assert parent.workspace_kind == WorkspaceKind.local_copy
    edit = Path(parent.workspace_path) / "file.txt"
    edit.write_text("edited")
    before = {task.id for task in service.control.store.list_tasks()}

    with pytest.raises(StateConflict, match="legacy folder copy"):
        service.fork_session(parent.id, CREDS)

    assert {task.id for task in service.control.store.list_tasks()} == before
    assert {session.id for session in service.store.list_sessions()} == {parent.id}
    assert edit.read_text() == "edited"
    assert (source / "file.txt").read_text() == "original"


def test_failed_fork_preparation_does_not_leave_control_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Fork cleanup",
        folders=[ProjectFolder(id="repo", name="Repo", path=str(repo))],
        default_engine_id="fake",
        default_model="fake-model",
    ))
    parent = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Prepare parent"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, parent.id, SessionStatus.completed)
    before = {task.id for task in service.control.store.list_tasks()}

    def fail_fork(*_args, **_kwargs):
        raise WorkspaceError("simulated fork failure")

    monkeypatch.setattr(service.project_workspaces, "fork", fail_fork)

    with pytest.raises(WorkspaceError, match="simulated fork failure"):
        service.fork_session(parent.id, CREDS)

    assert {task.id for task in service.control.store.list_tasks()} == before
    assert {session.id for session in service.store.list_sessions()} == {parent.id}


def test_project_fork_keeps_every_folder_change_isolated_and_reviewable(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "plan.txt").write_text("base\n", encoding="utf-8")
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    copy_folders_without_git(service.workspaces)
    project = service.projects.create(
        ProjectCreateRequest(
            name="Product",
            folders=[
                ProjectFolder(id="app", name="App", path=str(repo)),
                ProjectFolder(id="notes", name="Notes", path=str(notes)),
            ],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )
    parent = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Build across both folders"),
        CREDS,
        "fake",
        "fake-model",
    )
    parent = wait_for_status(service, parent.id, SessionStatus.completed)
    (Path(parent.workspaces[0].workspace_path) / "README.md").write_text("parent app\n", encoding="utf-8")
    (Path(parent.workspaces[1].workspace_path) / "plan.txt").write_text("parent notes\n", encoding="utf-8")

    child = service.fork_session(parent.id, CREDS)

    assert child.task_id != parent.task_id
    assert child.run_id != parent.run_id
    assert service.control.store.get_task(child.task_id).id == child.task_id
    assert service.control.store.get_run(child.run_id).task_id == child.task_id
    assert child.project_id == project.id
    assert len(child.workspaces) == 2
    assert all(item.workspace_path != parent.workspaces[index].workspace_path for index, item in enumerate(child.workspaces))
    assert (Path(child.workspaces[0].workspace_path) / "README.md").read_text(encoding="utf-8") == "parent app\n"
    assert (Path(child.workspaces[1].workspace_path) / "plan.txt").read_text(encoding="utf-8") == "parent notes\n"
    assert {(item.folder_name, item.path) for item in service.diff(child.id)} == {
        ("App", "README.md"),
        ("Notes", "plan.txt"),
    }
    assert child.allocated_ports["PORT"] != parent.allocated_ports["PORT"]
    assert child.workspaces[1].workspace_path in child.additional_dirs
    assert child.workspaces[1].workspace_path in child.developer_instructions
    assert engine.forked_workspaces[-1] == child.workspaces[0].workspace_path
    assert engine.forked_additional_dirs[-1] == tuple(child.additional_dirs)


def test_existing_task_can_adopt_commands_added_to_the_project_later(tmp_path: Path) -> None:
    app = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(
        ProjectCreateRequest(
            name="Late checks",
            folders=[ProjectFolder(id="app", name="App", path=str(app))],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )
    early = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Started before any checks existed"),
        CREDS,
        "fake",
        "fake-model",
    )
    early = wait_for_status(service, early.id, SessionStatus.completed)
    assert service.validate_project(early.id) == []

    live = service.projects.get(project.id)
    service.projects.update(project.id, ProjectUpdateRequest(resources=[
        resource.model_copy(update={
            "commands": [
                ProjectCommand(
                    id="late-check",
                    label="Late check",
                    argv=[sys.executable, "-c", "print('late')"],
                    phase="validate",
                ),
                ProjectCommand(id="serve", label="Serve", argv=[sys.executable, "-m", "http.server"], phase="run"),
            ],
        })
        for resource in live.resources
    ]))

    # The snapshot still rules until the user asks for the new commands.
    assert service.validate_project(early.id) == []
    assert service.project_action_page(early.id).items == []

    summary = service.refresh_project_commands(early.id)

    assert (summary.validate_count, summary.run_count) == (1, 1)
    results = service.validate_project(early.id)
    assert [(result["label"], result["return_code"]) for result in results] == [("Late check", 0)]
    assert [item.id for item in service.project_action_page(early.id).items] == ["serve"]
    assert service.get_session(early.id).resource_ids == early.resource_ids
    assert any(event.title == "Project commands updated" for event in service.events(early.id).items)

    # New tasks keep receiving the saved commands without any extra step.
    late = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Started after"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, late.id, SessionStatus.completed)
    assert [result["label"] for result in service.validate_project(late.id)] == ["Late check"]


def test_refreshing_commands_reaches_a_leased_remote_worker_before_reporting_success(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    run, lease_id = service.control.acquire_lease(remote.id)
    runtime_event(service, run, lease_id, 1, "status", {"status": "ready"})
    live = service.projects.get(created.project_id)
    check = ProjectCommand(id="late-check", label="Late check", argv=["npm", "test"], phase="validate")
    service.projects.update(live.id, ProjectUpdateRequest(resources=[
        resource.model_copy(update={"commands": [check]}) for resource in live.resources
    ]))

    outcome: dict[str, object] = {}

    def refresh() -> None:
        try:
            outcome["summary"] = service.refresh_project_commands(created.id)
        except Exception as exc:  # noqa: BLE001 - surfaced through the assertion below
            outcome["error"] = exc

    worker = threading.Thread(target=refresh)
    worker.start()
    deadline = time.monotonic() + 5
    pushed = None
    while pushed is None and time.monotonic() < deadline:
        pushed = next((
            item for item in service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)
            if item.kind == "operation" and item.payload.get("operation") == "refresh_project"
        ), None)
        if pushed is None:
            time.sleep(0.02)
    assert pushed is not None, "the refresh never reached the leased worker"
    # The worker receives exactly the commands that were saved, keyed by resource.
    assert pushed.payload["commands"] == {"repo": [check.model_dump(mode="json")]}
    # Success is not reported until the worker has taken the commands.
    assert worker.is_alive()

    service.acknowledge_runtime_command(run.id, pushed.id, run.computer_id, lease_id, run.epoch, {"resources": 1}, None)
    worker.join(timeout=5)

    assert "error" not in outcome, outcome.get("error")
    summary = outcome["summary"]
    assert (summary.validate_count, summary.run_count) == (1, 0)
    task = service.control.store.get_task(created.task_id)
    assert [command.id for command in task.execution_project.resources[0].commands] == ["late-check"]


def test_refreshing_commands_for_an_unleased_remote_run_only_updates_the_snapshot(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    created, remote = remote_task(tmp_path, service)
    live = service.projects.get(created.project_id)
    check = ProjectCommand(id="late-check", label="Late check", argv=["npm", "test"], phase="validate")
    service.projects.update(live.id, ProjectUpdateRequest(resources=[
        resource.model_copy(update={"commands": [check]}) for resource in live.resources
    ]))

    summary = service.refresh_project_commands(created.id)

    assert (summary.validate_count, summary.run_count) == (1, 0)
    run, lease_id = service.control.acquire_lease(remote.id)
    kinds = [item.kind for item in service.control.claim_commands(run.id, remote.id, lease_id, run.epoch)]
    assert "operation" not in kinds
    # The lease itself carries the refreshed snapshot, so nothing needed pushing.
    lease = service.control.store.get_task(created.task_id)
    assert [command.id for command in lease.execution_project.resources[0].commands] == ["late-check"]


def test_scoped_task_validation_and_fork_use_immutable_project_snapshot(tmp_path: Path) -> None:
    app = repository(tmp_path)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text("base\n", encoding="utf-8")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(
        ProjectCreateRequest(
            name="Scoped",
            folders=[
                ProjectFolder(
                    id="app",
                    name="App",
                    path=str(app),
                    commands=[ProjectCommand(
                        id="snapshot-check",
                        label="Snapshot check",
                        argv=[sys.executable, "-c", "print('snapshot')"],
                        phase="validate",
                    )],
                ),
                ProjectFolder(
                    id="docs",
                    name="Docs",
                    path=str(docs),
                    commands=[ProjectCommand(
                        id="unscoped-check",
                        label="Unscoped check",
                        argv=[sys.executable, "-c", "raise SystemExit(1)"],
                        phase="validate",
                    )],
                ),
            ],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )
    parent = service.create_session(
        SessionCreateRequest(
            workspace_mode=WorkspaceMode.worktree,
            project_id=project.id,
            resource_ids=["app"],
            prompt="Work only on the app",
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    parent = wait_for_status(service, parent.id, SessionStatus.completed)

    live = service.projects.get(project.id)
    changed_resources = [
        resource.model_copy(update={
            "commands": [ProjectCommand(
                id="live-check",
                label="Live check",
                argv=[sys.executable, "-c", "raise SystemExit(1)"],
                phase="validate",
            )]
        })
        if resource.id == "app"
        else resource
        for resource in live.resources
    ]
    service.projects.update(project.id, ProjectUpdateRequest(resources=changed_resources))

    results = service.validate_project(parent.id)
    child = service.fork_session(parent.id, CREDS)

    assert [(result["label"], result["return_code"]) for result in results] == [("Snapshot check", 0)]
    assert parent.resource_ids == ["app"]
    assert [workspace.folder_id for workspace in parent.workspaces] == ["app"]
    assert child.resource_ids == ["app"]
    assert [workspace.folder_id for workspace in child.workspaces] == ["app"]
    assert child.task_id != parent.task_id
    assert child.run_id != parent.run_id


def test_project_runtime_opens_in_primary_workspace_and_keeps_other_folders_available(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "plan.txt").write_text("base\n", encoding="utf-8")
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    copy_folders_without_git(service.workspaces)
    project = service.projects.create(
        ProjectCreateRequest(
            name="Product",
            folders=[
                ProjectFolder(id="app", name="App", path=str(repo)),
                ProjectFolder(id="notes", name="Notes", path=str(notes)),
            ],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )

    task = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Build across both folders"),
        CREDS,
        "fake",
        "fake-model",
    )
    task = wait_for_status(service, task.id, SessionStatus.completed)

    primary = task.workspaces[0].workspace_path
    secondary = task.workspaces[1].workspace_path
    assert engine.opened_workspaces[-1] == primary
    assert engine.configs[-1].additional_dirs == (secondary,)


def test_project_delivery_is_planned_then_explicitly_publishes_a_draft_pr(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", str(remote))
    git(repo, "remote", "add", "origin", str(remote))
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    project = service.projects.create(
        ProjectCreateRequest(
            name="Delivery",
            folders=[ProjectFolder(id="app", name="App", path=str(repo))],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )
    task = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Prepare delivery"),
        CREDS,
        "fake",
        "fake-model",
    )
    task = wait_for_status(service, task.id, SessionStatus.completed)
    (Path(task.workspace_path) / "README.md").write_text("delivery\n", encoding="utf-8")

    assert service.delivery_plan(task.id).items[0].status == "needs_commit"
    service.commit(task.id, "Prepare delivery")
    assert service.delivery_plan(task.id).items[0].status == "ready"

    class Integrations:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def create_draft_pull_request(self, _project, **kwargs):
            self.calls.append(kwargs)
            return "https://github.example/draft/1"

        def git_push_credentials(self, _project, repository_url, _connection_name):
            return SimpleNamespace(remote_url=repository_url, environment={})

    integrations = Integrations()
    with pytest.raises(WorkspaceError, match="Confirm"):
        service.create_draft_pull_requests(
            task.id,
            DraftPullRequestRequest(title="Delivery"),
            integrations,  # type: ignore[arg-type]
        )
    records = service.create_draft_pull_requests(
        task.id,
        DraftPullRequestRequest(title="Delivery", confirmed=True),
        integrations,  # type: ignore[arg-type]
    )

    assert records[0].status == "published"
    assert records[0].external_url == "https://github.example/draft/1"
    assert integrations.calls[0]["head"] == task.workspaces[0].task_branch
    assert service.get_session(task.id).deliveries[0].action == "draft_pull_request"
    assert service.delivery_plan(task.id).items[0].status == "published"


def test_pull_request_actions_are_limited_to_deliveries_linked_to_the_task(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    project = service.projects.create(ProjectCreateRequest(
        name="Delivery authorization",
        folders=[ProjectFolder(id="app", name="App", path=str(repo))],
        default_engine_id="fake",
        default_model="fake-model",
    ))
    task = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Prepare delivery"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, task.id, SessionStatus.completed)

    class Integrations:
        def __init__(self) -> None:
            self.requests: list[PullRequestActionRequest] = []

        def pull_request_action(self, _project, request):
            self.requests.append(request)
            return SimpleNamespace(url=request.target_url)

    integrations = Integrations()
    request = PullRequestActionRequest(
        target_url="https://github.example/pulls/7",
        action="ready",
        confirmed=True,
    )
    with pytest.raises(WorkspaceError, match="not linked"):
        service.pull_request_action(task.id, request, integrations)  # type: ignore[arg-type]
    assert integrations.requests == []

    service.record_delivery(task.id, DeliveryRecord(
        provider="github",
        action="draft_pull_request",
        target_url="https://github.example/repository",
        status="published",
        external_url="https://github.example/pulls/7/",
        connection_name="Team GitHub",
    ))
    service.pull_request_action(task.id, request, integrations)  # type: ignore[arg-type]

    assert integrations.requests[0].connection_name == "Team GitHub"


def test_external_updates_are_limited_to_work_items_linked_to_the_task(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Source authorization",
        folders=[ProjectFolder(id="app", name="App", path=str(repo))],
        default_engine_id="fake",
        default_model="fake-model",
    ))
    task = service.create_session(
        SessionCreateRequest(
            workspace_mode=WorkspaceMode.worktree,
            project_id=project.id,
            prompt="Implement the issue",
            source_contexts=[SourceContext(
                provider="linear",
                kind="issue",
                url="https://linear.example/ENG-7",
                connection_name="Team Linear",
            )],
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, task.id, SessionStatus.completed)

    class Integrations:
        def __init__(self) -> None:
            self.requests: list[PublishRequest] = []

        def publish(self, _project, request):
            self.requests.append(request)
            return DeliveryRecord(
                provider=request.provider,
                action=request.action,
                target_url=request.target_url,
                status="published",
            )

    integrations = Integrations()
    with pytest.raises(WorkspaceError, match="not linked"):
        service.publish_task_update(
            task.id,
            PublishRequest(
                provider="linear",
                action="progress",
                target_url="https://linear.example/ENG-99",
                text="Progress",
                confirmed=True,
            ),
            integrations,  # type: ignore[arg-type]
        )
    assert integrations.requests == []

    service.publish_task_update(
        task.id,
        PublishRequest(
            provider="linear",
            action="progress",
            target_url="https://linear.example/ENG-7/",
            text="Progress",
            confirmed=True,
        ),
        integrations,  # type: ignore[arg-type]
    )
    assert integrations.requests[0].connection_name == "Team Linear"


def test_project_delivery_can_publish_a_selected_repository_with_its_own_copy(tmp_path: Path) -> None:
    first_root, second_root = tmp_path / "first", tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    first = repository(first_root)
    second = repository(second_root)
    for index, repo in enumerate((first, second), start=1):
        remote = tmp_path / f"remote-{index}.git"
        git(tmp_path, "init", "--bare", str(remote))
        git(repo, "remote", "add", "origin", str(remote))
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Multi-repository delivery",
        folders=[
            ProjectFolder(id="frontend", name="Frontend", path=str(first)),
            ProjectFolder(id="server", name="Server", path=str(second)),
        ],
        default_engine_id="fake",
        default_model="fake-model",
    ))
    task = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Prepare both repositories"),
        CREDS,
        "fake",
        "fake-model",
    )
    task = wait_for_status(service, task.id, SessionStatus.completed)
    for workspace in task.workspaces:
        (Path(workspace.workspace_path) / "README.md").write_text(f"{workspace.folder_name}\n", encoding="utf-8")
    service.commit(task.id, "Prepare delivery")

    class Integrations:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def create_draft_pull_request(self, _project, **kwargs):
            self.calls.append(kwargs)
            return "https://github.example/draft/selected"

        def git_push_credentials(self, _project, repository_url, _connection_name):
            return SimpleNamespace(remote_url=repository_url, environment={})

    integrations = Integrations()
    records = service.create_draft_pull_requests(
        task.id,
        DraftPullRequestRequest(
            title="Shared title",
            body="Shared body",
            confirmed=True,
            drafts=[DraftPullRequestSpec(
                folder_id="server",
                title="Server-specific title",
                body="Server-specific reviewer context",
            )],
        ),
        integrations,  # type: ignore[arg-type]
    )

    assert [(record.folder_id, record.status) for record in records] == [("server", "published")]
    assert integrations.calls[0]["title"] == "Server-specific title"
    assert integrations.calls[0]["body"] == "Server-specific reviewer context"


def test_removing_code_setup_discards_the_playbook_cache_and_keeps_the_project(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    (repo / "AGENTS.md").write_text("Keep tests green.\n", encoding="utf-8")
    git(repo, "add", "AGENTS.md")
    git(repo, "commit", "-m", "guidance")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Playbook",
        folders=[ProjectFolder(id="app", name="App", path=str(repo))],
        default_engine_id="fake",
        default_model="fake-model",
    ))
    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    service.playbooks.configure(project.id, str(repo), branch)
    cache = service.playbooks.root / project.id

    service.delete_project(project.id)

    assert not cache.exists()
    remaining = service.projects.get(project.id)
    assert remaining.id == project.id
    assert remaining.playbook is None
    assert remaining.resources == []
    assert repo.is_dir()


def test_failed_project_setup_is_visible_to_the_agent_without_stranding_the_task(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    project = service.projects.create(
        ProjectCreateRequest(
            name="Recoverable",
            folders=[ProjectFolder(
                id="app",
                name="App",
                path=str(repo),
                commands=[ProjectCommand(
                    id="setup",
                    label="Install dependencies",
                    argv=["git", "definitely-not-a-command"],
                    phase="setup",
                )],
            )],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )

    task = service.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Recover and finish the feature"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, task.id, SessionStatus.completed)

    restored = service.get_session(task.id)
    assert engine.prompts == ["Recover and finish the feature"]
    assert "Install dependencies" in engine.configs[0].developer_instructions
    assert Path(restored.workspace_path).is_dir()
    assert any(event.title == "Install dependencies" and event.phase == "failed" for event in service.events(task.id).items)


def test_project_task_resumes_same_workspaces_and_ports_after_service_restart(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    notes = tmp_path / "notes"
    notes.mkdir()
    engine = FakeEngine()
    first = service_with(tmp_path, engine)
    copy_folders_without_git(first.workspaces)
    project = first.projects.create(
        ProjectCreateRequest(
            name="Restart",
            folders=[
                ProjectFolder(id="app", name="App", path=str(repo)),
                ProjectFolder(id="notes", name="Notes", path=str(notes)),
            ],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )
    task = first.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="First turn"),
        CREDS,
        "fake",
        "fake-model",
    )
    task = wait_for_status(first, task.id, SessionStatus.completed)
    original_paths = [item.workspace_path for item in first.get_session(task.id).workspaces]
    original_ports = first.get_session(task.id).allocated_ports
    original_engine_session_id = first.get_session(task.id).engine_session_id
    first.close_all()

    restarted_engine = FakeEngine()
    restarted = service_with(tmp_path, restarted_engine)
    copy_folders_without_git(restarted.workspaces)
    loaded = restarted.get_session(task.id)
    restarted.submit_turn(task.id, "Continue", CREDS)
    wait_for_status(restarted, task.id, SessionStatus.completed)
    next_task = restarted.create_session(
        SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Parallel task"),
        CREDS,
        "fake",
        "fake-model",
    )
    next_task = wait_for_workspace(restarted, next_task.id)

    assert [item.workspace_path for item in loaded.workspaces] == original_paths
    assert loaded.allocated_ports == original_ports
    assert restarted_engine.existing_ids[0] == original_engine_session_id
    assert next_task.allocated_ports["PORT"] != original_ports["PORT"]


def test_steering_while_an_approval_is_pending_is_refused_and_keeps_the_queue(tmp_path: Path) -> None:
    session = stored_local_session(tmp_path, SessionStatus.ready)
    service = service_with(tmp_path, FakeEngine())
    pending = PendingApproval(id="approval-1", method="command", kind="command", title="Run it", detail="npm install", risk="low", scope="once")
    service._emit(session.id, CodingEvent(type=EventType.session, phase="started"), mark_running)
    service._emit(session.id, CodingEvent(type=EventType.approval, phase="pending"), lambda current: service._open_approval(current, pending))
    queued = QueuedInstruction(id="queued-readme", prompt="Also add a README")
    service.store.update_session(session.id, lambda current: current.queued_instructions.append(queued))

    with pytest.raises(StateConflict, match="Resolve the pending approval first"):
        service.steer(session.id, "Change direction")

    current = service.get_session(session.id)
    assert current.pending_approval is not None
    assert [item.id for item in current.queued_instructions] == [queued.id]
    assert current.status == SessionStatus.awaiting_approval


def test_a_read_only_command_does_not_continue_a_completed_task(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(SessionCreateRequest(path=str(repo), prompt="Start work"), CREDS, "fake", "gpt")
    wait_for_status(service, created.id, SessionStatus.completed)
    before = service.get_session(created.id)

    service.submit_turn(created.id, "/status", CREDS)

    after = service.get_session(created.id)
    status_events = [event for event in service.events(created.id).items if event.title == "Task status"]
    assert after.status == SessionStatus.completed
    assert after.run_id == before.run_id
    assert len(status_events) == 1
    assert status_events[0].text.startswith("Status: completed")
    assert status_events[0].data["command"] == "status"


def test_a_task_on_a_folder_without_git_starts_read_only_until_writes_are_allowed(tmp_path: Path) -> None:
    folder = tmp_path / "plain-folder"
    folder.mkdir()
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(folder), prompt="Edit a file"), CREDS, "fake", "fake-model"
    )
    created = wait_for_status(service, created.id, SessionStatus.completed)

    assert created.writes_allowed is False
    assert engine.configs[-1].writes_allowed is False
    ready = next(event for event in service.events(created.id).items if event.title == "Task workspace ready")
    assert "Until you allow writes" in (ready.text or "")

    allowed = service.update_session_config(created.id, SessionUpdateRequest(writes_allowed=True))
    assert allowed.writes_allowed is True
    assert engine.closed == 1
    service.submit_turn(created.id, "Edit it now", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.configs[-1].writes_allowed is True


def test_a_repository_without_commits_starts_read_only(tmp_path: Path) -> None:
    repo = tmp_path / "unborn"
    repo.mkdir()
    git(repo, "init")
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Edit a file"), CREDS, "fake", "fake-model"
    )

    assert wait_for_status(service, created.id, SessionStatus.completed).writes_allowed is False


@pytest.mark.parametrize("mode", [WorkspaceMode.in_place, WorkspaceMode.worktree])
def test_a_task_on_a_git_repository_keeps_write_access(tmp_path: Path, mode: WorkspaceMode) -> None:
    repo = repository(tmp_path)
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Edit a file", workspace_mode=mode), CREDS, "fake", "fake-model"
    )
    created = wait_for_status(service, created.id, SessionStatus.completed)

    assert created.writes_allowed is True
    assert engine.configs[-1].writes_allowed is True
    ready = next(event for event in service.events(created.id).items if event.title == "Task workspace ready")
    assert "Until you allow writes" not in (ready.text or "")


@pytest.mark.parametrize("full_delete", [False, True])
@pytest.mark.parametrize("first", ["create", "delete"])
def test_task_start_and_project_removal_reserve_the_same_project(tmp_path, monkeypatch, first, full_delete):
    import asyncio
    from uuid import UUID
    from cowork.api.v1.endpoints import projects as projects_api
    from cowork.db.scoped import LOCAL_SCOPE

    service = service_with(tmp_path, FakeEngine())
    repo = repository(tmp_path)
    project = service.projects.create(ProjectCreateRequest(
        name="Work", folders=[ProjectFolder(id="repo", name="Repo", path=str(repo))],
        default_engine_id="fake", default_model="fake-model", environment=ProjectEnvironment(port_names=[]),
    ))
    monkeypatch.setattr(coding_service_module, "get_coding_service", lambda: service)
    entered, resume = threading.Event(), threading.Event()

    def pause():
        entered.set()
        assert resume.wait(10)

    if first == "create":
        original = service.control.create_task_run

        def before_persist(*args, **kwargs):
            pause()
            return original(*args, **kwargs)

        monkeypatch.setattr(service.control, "create_task_run", before_persist)
    elif full_delete:
        async def before_final_delete(*args, **kwargs):
            await asyncio.to_thread(pause)

        monkeypatch.setattr(projects_api, "_take_down_published_pages", before_final_delete)
    else:
        original = service.project_has_tasks

        def before_setup_delete(*args, **kwargs):
            pause()
            return original(*args, **kwargs)

        monkeypatch.setattr(service, "project_has_tasks", before_setup_delete)

    def create():
        return service.create_session(
            SessionCreateRequest(project_id=project.id, prompt="Go", workspace_mode=WorkspaceMode.in_place),
            CREDS, "fake", "fake-model",
        )

    def delete():
        if full_delete:
            return asyncio.run(projects_api.delete_project(UUID(project.id), LOCAL_SCOPE, principal=None))
        return service.delete_project(project.id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as workers:
        winner = workers.submit(create if first == "create" else delete)
        try:
            assert entered.wait(10)
            if first == "delete":
                with pytest.raises(StateConflict, match="being removed"):
                    create()
            elif full_delete:
                with pytest.raises(HTTPException) as exc:
                    delete()
                assert exc.value.status_code == 409
            else:
                with pytest.raises(StateConflict, match="task is starting"):
                    delete()
        finally:
            resume.set()
        result = winner.result(timeout=10)
    if first == "create":
        wait_for_status(service, result.id, SessionStatus.completed)
        assert service.project_has_tasks(project.id)
        assert service.projects.get(project.id).resources
    else:
        assert not service.project_has_tasks(project.id)
        with pytest.raises(KeyError if full_delete else ValueError):
            create()


def test_fork_of_a_pre_import_task_keeps_the_canonical_owner_and_resource_mapping(tmp_path):
    from uuid import UUID
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import unit_session
    from cowork.factory.models import CodeProjectAlias

    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    original = service.projects.create(ProjectCreateRequest(name="Unrelated Project"))
    imported = service.projects.create(ProjectCreateRequest(
        name="Imported Project", folders=[ProjectFolder(id="old", name="Repo", path=str(repo))],
        default_engine_id="fake", default_model="fake-model", environment=ProjectEnvironment(port_names=[]),
    ))
    parent = service.create_session(
        SessionCreateRequest(project_id=imported.id, prompt="Go", workspace_mode=WorkspaceMode.in_place),
        CREDS, "fake", "fake-model",
    )
    parent = wait_for_status(service, parent.id, SessionStatus.completed)
    service.store.update_session(parent.id, lambda item: setattr(item, "project_id", original.id))
    task = service.control.store.get_task(parent.task_id)
    task.project_id = original.id
    task.execution_project.id = original.id
    service.control.store.save_task(task)
    imported.resources[0].id = "new"
    imported.resources[0].commands = [ProjectCommand(id="check", label="Check", argv=["check"], phase="validate")]
    service.project_store.save(imported)
    with unit_session(scope=LOCAL_SCOPE) as db:
        db.add(CodeProjectAlias(
            legacy_id=original.id, legacy_uuid=UUID(original.id), project_id=UUID(imported.id),
            resource_ids={"old": "new"}, preferred=True, collision=True, imported_at=utc_now(),
        ))

    child = service.fork_session(parent.id, CREDS)
    assert child.project_id == imported.id
    saved_task = service.control.store.get_task(child.task_id)
    assert saved_task.project_id == imported.id
    assert saved_task.execution_project.id == original.id
    assert saved_task.execution_project.resources[0].id == "old"
    assert service.refresh_project_commands(child.id).validate_count == 1
    assert service.project_has_tasks(imported.id)
    assert not service.project_has_tasks(original.id)


def test_all_resources_of_a_large_import_are_recorded_for_a_connected_computer(tmp_path):
    from uuid import UUID
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import unit_session
    from cowork.models.project import Project
    from cowork.services.project_repositories import ProjectRepositoryService

    service = service_with(tmp_path, FakeEngine())
    remote, _ = service.control.register_runtime(
        service.control.issue_registration_token(), "Build computer",
        ComputerCapabilities(platform="linux", architecture="test", runtime_version="test", agent_engines=["fake"]),
    )
    imported = service.projects.create(ProjectCreateRequest(name="Merged", default_engine_id="fake"))
    resources = [
        RepositoryResource(id=f"repo-{i}", name=f"Repo {i}", source_url=f"https://example.test/repo-{i}.git")
        for i in range(65)
    ]
    with unit_session(scope=LOCAL_SCOPE) as db:
        ProjectRepositoryService(db).stage_resources(db.get(Project, UUID(imported.id)), resources, importing=True)

    session = service.create_session(
        SessionCreateRequest(project_id=imported.id, computer_id=remote.id, prompt="Work"),
        CREDS, "fake", "fake-model",
    )
    assert session.resource_ids == [item.id for item in resources]
    assert service.get_session(session.id).resource_ids == session.resource_ids
    snapshot = service.control.store.get_task(session.task_id).execution_project
    assert [item.id for item in snapshot.resources] == session.resource_ids


def test_chat_only_desktop_can_delete_a_project_without_starting_code(tmp_path, monkeypatch):
    import asyncio
    from uuid import UUID
    from cowork.api.v1.endpoints import projects as projects_api
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import unit_session
    from cowork.services.projects import ProjectService

    with unit_session(scope=LOCAL_SCOPE) as db:
        identifier = str(ProjectService(db).create_project("Chat").id)
    monkeypatch.setattr(coding_service_module, "get_coding_service", lambda: pytest.fail("unexpected runtime"))
    asyncio.run(projects_api.delete_project(UUID(identifier), LOCAL_SCOPE, principal=None))
    assert not (tmp_path / "coding" / "control").exists()


@pytest.mark.parametrize("unreadable", ["session", "task", "task-directory"])
def test_project_removals_preserve_data_when_task_ownership_cannot_be_read(tmp_path, monkeypatch, unreadable):
    import asyncio
    import errno
    from uuid import UUID
    from cowork.api.v1.endpoints import projects as projects_api
    from cowork.db.scoped import LOCAL_SCOPE

    coding_root = tmp_path / "coding"
    project = CodeProjectService(coding_root).create(ProjectCreateRequest(name="Protected", resources=[
        RepositoryResource(id="src", name="Source", source_url="https://example.test/source.git"),
    ]))
    saved = stored_local_session(tmp_path, SessionStatus.completed)
    saved.project_id = project.id
    saved.workspace_kind = WorkspaceKind.direct_folder
    CodingStore(coding_root).save_session(saved)
    service = service_with(tmp_path, FakeEngine())
    monkeypatch.setattr(coding_service_module, "get_coding_service", lambda: service)
    tasks = tmp_path / "coding" / "control" / "tasks"
    paths = {
        "session": tmp_path / "coding" / "sessions" / saved.id / "session.json",
        "task": tasks / f"{saved.id}.json",
        "task-directory": tasks,
    }
    operation = "iterdir" if unreadable == "task-directory" else "read_text"
    original = getattr(Path, operation)

    def fail_one_read(path, *args, **kwargs):
        if path == paths[unreadable]:
            raise OSError(errno.EIO, "temporary catalogue read error")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as disk:
        disk.setattr(Path, operation, fail_one_read)
        with pytest.raises(StateConflict, match="Could not verify"):
            service.delete_project(project.id)
        with pytest.raises(HTTPException) as exc:
            asyncio.run(projects_api.delete_project(UUID(project.id), LOCAL_SCOPE, principal=None))
        assert exc.value.status_code == 409
        assert service.projects.get(project.id).resources
    assert service.project_has_tasks(project.id)
    service.delete_session(saved.id)
    service.delete_project(project.id)
    assert service.projects.get(project.id).resources == []
    asyncio.run(projects_api.delete_project(UUID(project.id), LOCAL_SCOPE, principal=None))
    with pytest.raises(KeyError):
        service.projects.get(project.id)


@pytest.mark.parametrize("previous", ["no-control-task", "incorrect-backfill", "frozen-before-import"])
@pytest.mark.parametrize("all_resources", [True, False], ids=["all-legacy-resources", "selected-resource"])
def test_saved_task_uuid_collision_backfill_preserves_owner_and_scope(tmp_path, monkeypatch, previous, all_resources):
    import asyncio
    from uuid import UUID
    from cowork.api.v1.endpoints import projects as projects_api
    from cowork.coding.control_store import LocalControlPlaneStore
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.db.units import unit_session
    from cowork.factory.models import CodeProjectAlias

    coding_root = tmp_path / "coding"
    projects = CodeProjectService(coding_root)
    unrelated = projects.create(ProjectCreateRequest(name="Chat Project", resources=[
        RepositoryResource(id="chat", name="Chat", source_url="https://example.test/chat.git"),
    ]))
    validator = ProjectCommand(id="check", label="Check", argv=["check"], phase="validate")
    imported = projects.create(ProjectCreateRequest(name="Imported Project", resources=[
        RepositoryResource(id="new-id", name="Code", source_url="https://example.test/code.git",
                           commands=[validator]),
        RepositoryResource(id="merged", name="Other", source_url="https://example.test/another.git"),
    ]))
    session = stored_local_session(tmp_path, SessionStatus.completed)
    session.project_id = unrelated.id
    session.resource_ids = ["original-id"]
    session.scope_all_project_resources = all_resources
    CodingStore(coding_root).save_session(session)
    with unit_session(scope=LOCAL_SCOPE) as db:
        db.add(CodeProjectAlias(
            legacy_id=unrelated.id, legacy_uuid=UUID(unrelated.id), project_id=UUID(imported.id),
            resource_ids={"original-id": "new-id"}, preferred=True, collision=True, imported_at=utc_now(),
        ))
    if previous != "no-control-task":
        task = CodeTask(id=session.id, title=session.title, project_id=unrelated.id, execution_project=unrelated)
        if previous == "frozen-before-import":
            task.created_at = session.created_at
            task.execution_project = CodeProject(id=unrelated.id, name="Frozen", resources=[
                RepositoryResource(id="original-id", name="Persisted", source_url="https://example.test/frozen.git"),
            ])
        LocalControlPlaneStore(coding_root).save_task(task)

    service = service_with(tmp_path, FakeEngine())
    monkeypatch.setattr(coding_service_module, "get_coding_service", lambda: service)
    projected = service.get_session(session.id)
    task = service.control.store.get_task(projected.task_id)
    assert projected.project_id == imported.id
    assert projected.resource_ids == ["original-id"]
    expected_url = "https://example.test/frozen.git" if previous == "frozen-before-import" else "https://example.test/code.git"
    assert [(item.id, item.source_url) for item in task.execution_project.resources] == [("original-id", expected_url)]
    assert service.refresh_project_commands(session.id).validate_count == 1
    with pytest.raises(HTTPException) as exc:
        asyncio.run(projects_api.delete_project(UUID(imported.id), LOCAL_SCOPE, principal=None))
    assert exc.value.status_code == 409
    asyncio.run(projects_api.delete_project(UUID(unrelated.id), LOCAL_SCOPE, principal=None))
    assert service.get_session(session.id).project_id == imported.id


def _factory_start(
    tmp_path: Path, permission_mode: PermissionMode, task_mode: str, computer_id: str | None = None, writes_code: bool = False,
):
    engine = FakeEngine()
    engine.id = "codex"
    service = service_with(tmp_path, engine)
    project = service.projects.create(ProjectCreateRequest(name="Factory project", resources=[
        LocalFolderResource(id="repo", name="Repo", path=str(tmp_path), computer_id=service.control.local_computer.id),
    ]))
    folder = TaskWorkspace(
        folder_id="repo", folder_name="Repo", source_path=str(tmp_path), workspace_path=str(tmp_path),
        workspace_kind=WorkspaceKind.direct_folder,
    )
    reservation = FactoryTaskWorkspace(
        session_id=str(uuid.uuid4()), folders=(folder,), skill_names=(), before_start=lambda digest: None, start_failed=lambda: None,
        permission_mode=permission_mode, writes_code=writes_code,
    )
    return lambda: service.session_factory.begin(SessionCreateRequest(
        project_id=project.id, prompt="Start work", engine_id="codex", workspace_mode=WorkspaceMode.in_place,
        permission_mode=permission_mode, task_mode=task_mode, computer_id=computer_id,
    ), CREDS, "codex", "gpt", factory_workspace=reservation)


@pytest.mark.parametrize(("permission_mode", "task_mode", "writes_code"), [
    # Plan mode's instructions keep an agent that writes no code from calling Cowork's tools.
    (PermissionMode.read_only, "plan", False),
    # An agent that writes no code stays Read only.
    (PermissionMode.supervised, "build", False),
    (PermissionMode.full_access, "build", False),
    (PermissionMode.workspace, "plan", False),
    # An agent that writes code plans first, in any mode.
    (PermissionMode.read_only, "build", True),
    (PermissionMode.supervised, "build", True),
])
def test_a_factory_start_takes_only_the_approved_codex_task_mode(tmp_path: Path, permission_mode, task_mode, writes_code) -> None:
    with pytest.raises(ValueError, match="approved local Codex task"):
        _factory_start(tmp_path, permission_mode, task_mode, writes_code=writes_code)()


def test_a_factory_agent_in_build_mode_still_runs_only_on_this_computer(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="A Factory agent runs only on this computer"):
        _factory_start(tmp_path, PermissionMode.read_only, "build", computer_id="another-computer")()


def test_a_factory_task_on_this_computer_never_moves_to_the_only_eligible_worker(tmp_path: Path, monkeypatch) -> None:
    # A Code task restores on the one eligible computer; a Factory agent keeps its workspace here.
    service = service_with(tmp_path, FakeEngine())
    task, remote = remote_task(tmp_path, service)
    service.store.update_session(task.id, lambda current: setattr(current, "factory_owned", True))
    run = service.control.store.get_run(task.run_id)
    run.status, run.computer_id = RunStatus.interrupted, service.control.local_computer.id
    service.control.store.save_run(run)
    monkeypatch.setattr(service.control, "eligible_computers", lambda *_args: [remote])
    with pytest.raises(RuntimeError, match="unavailable to restore"):
        service.recover(task.id)
    assert service.control.store.get_run(run.id).computer_id == service.control.local_computer.id


@pytest.mark.parametrize("command", ["/goal set Ship the fix", "/goal clear", "/review", "/init"])
def test_a_factory_agent_takes_only_compact_and_status(tmp_path: Path, command: str) -> None:
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="Start", engine_id="fake"), CREDS, "fake", "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    service.store.update_session(created.id, lambda current: setattr(current, "factory_owned", True))
    with pytest.raises(ValueError, match="takes only /compact and /status"):
        service.submit_turn(created.id, command, CREDS)
    with pytest.raises(ValueError, match="takes only /compact and /status"):
        service.queue_turn(created.id, command)
    if command == "/goal clear":
        # A goal action that runs at once is steered, not queued.
        with pytest.raises(ValueError, match="takes only /compact and /status"):
            service.steer(created.id, command)
    service.submit_turn(created.id, "Read the work item", CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
