"""Each task's workspace size is measured in the background and served from memory."""

from __future__ import annotations

import os
import threading
from datetime import timedelta
from pathlib import Path

from tests.support.coding.service_fakes import CREDS, FakeEngine, copy_folders_without_git, git, repository, service_with, wait_for_status
from tests.support.waits import HANG_SECONDS

import pytest

from cowork.coding.contracts import SessionCreateRequest, SessionStatus, WorkspaceKind, WorkspaceMode
from cowork.coding.project_models import ProjectCreateRequest, ProjectFolder
from cowork.coding.workspace import UsageRoots
from cowork.coding.workspace_usage import WorkspaceUsage, tree_bytes


pytestmark = pytest.mark.usefixtures("desktop_project_catalogue")



def write(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def test_a_tree_is_measured_without_following_links_or_counting_hard_links_twice(tmp_path: Path) -> None:
    root = tmp_path / "task"
    write(root / "a.bin", 64 * 1024)
    os.link(root / "a.bin", root / "same.bin")
    outside = tmp_path / "outside"
    write(outside / "big.bin", 1024 * 1024)
    (root / "link").symlink_to(outside, target_is_directory=True)

    measured = tree_bytes(root)

    assert 64 * 1024 <= measured < 1024 * 1024


def test_a_symlinked_task_root_is_not_followed(tmp_path: Path) -> None:
    workspaces = tmp_path / "workspaces"
    workspaces.mkdir()
    outside = tmp_path / "checkout"
    write(outside / "big.bin", 1024 * 1024)
    (workspaces / "task-1").symlink_to(outside, target_is_directory=True)
    usage = WorkspaceUsage(lambda: roots(workspaces), lambda: ["task-1"])

    page = usage.measure()

    assert tree_bytes(workspaces / "task-1") == 0
    assert page.items[0].bytes == 0
    assert page.total_bytes == 0


def roots(*workspace: Path, recovery: tuple[Path, ...] = ()) -> UsageRoots:
    return UsageRoots(workspace=tuple(workspace), recovery=recovery)


def test_each_task_is_measured_across_every_managed_folder(tmp_path: Path) -> None:
    workspaces, baselines, snapshots = tmp_path / "workspaces", tmp_path / "baselines", tmp_path / "snapshots"
    write(workspaces / "task-1" / "app" / "file", 100_000)
    write(baselines / "task-1" / "file", 50_000)
    write(snapshots / "task-1" / "local-release" / "after" / "file", 30_000)
    write(workspaces / "task-2" / "file", 10_000)
    usage = WorkspaceUsage(
        lambda: roots(workspaces, baselines, recovery=(snapshots,)), lambda: ["task-1", "task-2", "not a valid key"],
    )

    page = usage.measure()

    items = {item.session_id: item for item in page.items}
    assert items["task-1"].bytes >= 180_000
    assert 30_000 <= items["task-1"].recovery_bytes < 100_000
    assert 10_000 <= items["task-2"].bytes < 150_000 and items["task-2"].recovery_bytes == 0
    assert items["not a valid key"].bytes == 0
    assert page.removed_task_bytes == 0
    assert page.total_bytes == sum(item.bytes for item in page.items)
    assert page.measured_at is not None


def test_storage_left_by_removed_tasks_is_counted_apart(tmp_path: Path) -> None:
    workspaces, snapshots = tmp_path / "workspaces", tmp_path / "snapshots"
    write(workspaces / "task-1" / "file", 10_000)
    write(snapshots / "gone" / "local-copy" / "file", 40_000)
    usage = WorkspaceUsage(lambda: roots(workspaces, recovery=(snapshots,)), lambda: ["task-1"])

    page = usage.measure()

    assert [item.session_id for item in page.items] == ["task-1"]
    assert page.removed_task_bytes >= 40_000
    assert page.total_bytes == page.items[0].bytes + page.removed_task_bytes


def test_asking_for_usage_answers_at_once_and_measures_in_the_background(tmp_path: Path) -> None:
    started, release = threading.Event(), threading.Event()

    def slow_ids():
        started.set()
        assert release.wait(timeout=HANG_SECONDS)
        return ["task-1"]

    usage = WorkspaceUsage(lambda: roots(tmp_path), slow_ids)

    first = usage.snapshot()
    assert first.measured_at is None and first.measuring
    assert started.wait(timeout=HANG_SECONDS)
    assert usage.snapshot().measuring  # one measurement at a time
    release.set()
    thread = usage._thread
    if thread is not None:
        thread.join(timeout=3)

    settled = usage.snapshot()
    assert settled.measured_at is not None and not settled.measuring
    assert [item.session_id for item in settled.items] == ["task-1"]


def test_a_fresh_measurement_is_reused(tmp_path: Path) -> None:
    calls = []
    usage = WorkspaceUsage(lambda: roots(tmp_path), lambda: calls.append(1) or [], max_age=timedelta(hours=1))
    usage.measure()

    page = usage.snapshot()

    assert not page.measuring
    assert len(calls) == 1


def test_a_task_missing_from_the_last_measurement_is_measured_again(tmp_path: Path) -> None:
    ids = ["task-1"]
    usage = WorkspaceUsage(lambda: roots(tmp_path), lambda: list(ids), max_age=timedelta(hours=1))
    usage.measure()
    ids.append("task-2")

    assert not usage.snapshot("task-1").measuring
    assert usage.snapshot("task-2").measuring
    thread = usage._thread
    if thread is not None:
        thread.join(timeout=3)
    assert {item.session_id for item in usage.snapshot("task-2").items} == {"task-1", "task-2"}


def join_measurement(usage: WorkspaceUsage) -> None:
    thread = usage._thread
    if thread is not None:
        thread.join(timeout=3)


def test_a_task_measured_while_preparing_is_measured_again_once_ready(tmp_path: Path) -> None:
    workspaces = tmp_path / "workspaces"
    usage = WorkspaceUsage(lambda: roots(workspaces), lambda: ["task-1"], max_age=timedelta(hours=1))
    assert usage.measure().items[0].bytes == 0  # the workspace is not written yet
    write(workspaces / "task-1" / "file", 1024 * 1024)
    assert not usage.snapshot("task-1").measuring

    usage.invalidate()

    assert usage.snapshot("task-1").measuring
    join_measurement(usage)
    settled = usage.snapshot("task-1")
    assert not settled.measuring
    assert settled.items[0].bytes >= 1024 * 1024


def test_a_measurement_that_overlaps_an_invalidation_is_not_trusted(tmp_path: Path) -> None:
    started, release = threading.Event(), threading.Event()

    def slow_ids():
        started.set()
        assert release.wait(timeout=HANG_SECONDS)
        return ["task-1"]

    usage = WorkspaceUsage(lambda: roots(tmp_path), slow_ids, max_age=timedelta(hours=1))
    usage.snapshot()
    assert started.wait(timeout=HANG_SECONDS)
    usage.invalidate()  # the workspace became ready mid-measurement
    release.set()
    join_measurement(usage)

    assert usage.snapshot().measuring
    join_measurement(usage)


def test_preparing_a_task_invalidates_the_last_measurement(tmp_path: Path) -> None:
    folder = tmp_path / "notes"
    write(folder / "big.bin", 300_000)
    service = service_with(tmp_path, FakeEngine())
    copy_folders_without_git(service.workspaces)
    service.workspace_usage.measure()

    wait_for_status(
        service,
        service.create_session(
            SessionCreateRequest(path=str(folder), prompt="Go", workspace_mode=WorkspaceMode.worktree), CREDS, "fake", "fake-model",
        ).id,
        SessionStatus.completed,
    )

    usage = service.workspace_usage
    assert usage._measured_generation != usage._generation


def test_a_request_once_the_path_is_visible_measures_again_while_setup_runs(tmp_path: Path) -> None:
    (tmp_path / "one").mkdir()
    repo = repository(tmp_path / "one")
    write(repo / "data.bin", 200_000)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "data")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="One",
        folders=[ProjectFolder(id="one", name="One", path=str(repo))],
        default_engine_id="fake",
        default_model="fake-model",
    ))
    factory = service.session_factory
    preparing, prepare_released = threading.Event(), threading.Event()
    in_setup, setup_released = threading.Event(), threading.Event()
    prepare, run_setup = factory._prepare_local_session, factory._run_setup

    def paused_prepare(*args, **kwargs):
        preparing.set()
        assert prepare_released.wait(timeout=10)
        return prepare(*args, **kwargs)

    def paused_setup(*args, **kwargs):
        in_setup.set()
        assert setup_released.wait(timeout=10)
        return run_setup(*args, **kwargs)

    factory._prepare_local_session = paused_prepare
    factory._run_setup = paused_setup
    session_id = service.create_session(SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Go"), CREDS, "fake", "fake-model").id
    try:
        assert preparing.wait(timeout=10)
        usage = service.workspace_usage
        # Measured before the workspace exists.
        assert {item.session_id: item.bytes for item in usage.measure().items}[session_id] == 0
        prepare_released.set()
        assert in_setup.wait(timeout=10)
        assert service.get_session(session_id).workspace_path  # the client has seen the path

        assert usage.snapshot(session_id).measuring
        join_measurement(usage)
        assert {item.session_id: item.bytes for item in usage.snapshot(session_id).items}[session_id] >= 200_000
    finally:
        prepare_released.set()
        setup_released.set()
    wait_for_status(service, session_id, SessionStatus.completed)


def test_the_service_reports_a_worktree_task_and_the_total(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    write(repo / "data.bin", 200_000)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "data")
    service = service_with(tmp_path, FakeEngine())
    session = wait_for_status(
        service,
        service.create_session(SessionCreateRequest(path=str(repo), workspace_mode=WorkspaceMode.worktree, prompt="Go"), CREDS, "fake", "fake-model").id,
        SessionStatus.completed,
    )

    page = service.workspace_usage.measure()

    sizes = {item.session_id: item.bytes for item in page.items}
    assert sizes[session.id] >= 200_000
    assert page.total_bytes >= sizes[session.id]


def test_deleting_a_folder_copy_frees_its_storage(tmp_path: Path) -> None:
    folder = tmp_path / "notes"
    write(folder / "big.bin", 300_000)
    service = service_with(tmp_path, FakeEngine())
    copy_folders_without_git(service.workspaces)
    # Left by a task deleted before deletes cleared recovery data.
    write(service.workspaces.snapshots_root / "deleted-earlier" / "local-copy" / "old.bin", 50_000)
    session = wait_for_status(
        service,
        service.create_session(
            SessionCreateRequest(path=str(folder), prompt="Go", workspace_mode=WorkspaceMode.worktree), CREDS, "fake", "fake-model",
        ).id,
        SessionStatus.completed,
    )
    assert session.workspace_kind == WorkspaceKind.local_copy
    (Path(session.workspace_path) / "edit.txt").write_text("unsaved work\n", encoding="utf-8")

    service.delete_session(session.id)
    assert service.workspaces.pending_removals.wait(30)
    page = service.workspace_usage.measure()

    assert session.id not in {item.session_id for item in page.items}
    # Only the earlier leftover still counts; the task just deleted kept nothing.
    assert 50_000 <= page.removed_task_bytes < 300_000


def test_a_project_task_is_measured_across_its_folders(tmp_path: Path) -> None:
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    first, second = repository(tmp_path / "one"), repository(tmp_path / "two")
    for repo, size in ((first, 120_000), (second, 80_000)):
        write(repo / "data.bin", size)
        git(repo, "add", ".")
        git(repo, "commit", "-m", "data")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Two",
        folders=[ProjectFolder(id="one", name="One", path=str(first)), ProjectFolder(id="two", name="Two", path=str(second))],
        default_engine_id="fake",
        default_model="fake-model",
    ))
    session = wait_for_status(
        service,
        service.create_session(SessionCreateRequest(workspace_mode=WorkspaceMode.worktree, project_id=project.id, prompt="Go"), CREDS, "fake", "fake-model").id,
        SessionStatus.completed,
    )

    page = service.workspace_usage.measure()

    assert {item.session_id: item.bytes for item in page.items}[session.id] >= 200_000


def test_the_endpoint_answers_at_once_and_accepts_the_viewed_task(tmp_path: Path, monkeypatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from cowork.api.v1.endpoints import coding
    from cowork.api.v1.router import api_router
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    engine = FakeEngine()
    service = service_with(tmp_path / "coding", engine)
    monkeypatch.setattr(coding, "_service", lambda: service)
    app = FastAPI()
    app.state.engine = engine
    app.include_router(api_router)
    try:
        with TestClient(app, client=("127.0.0.1", 12345)) as client:
            response = client.get("/api/v1/coding/workspace-usage", params={"session_id": "task-1"})
            assert response.status_code == 200
            body = response.json()
            assert body["measured_at"] is None and body["measuring"] is True
            assert body["removed_task_bytes"] == 0
    finally:
        get_app_settings.cache_clear()
