from contextlib import ExitStack
from pathlib import Path
import re
import shlex
import sys

import pytest
from pydantic import ValidationError

from tests.support.coding.service_fakes import CREDS, FakeEngine, service_with, wait_for_status, wait_for_workspace
from test_coding_projects import git, repository
from cowork.coding.contracts import SessionCreateRequest, SessionStatus
from cowork.coding.control_models import TaskResourceScope
from cowork.coding.integrations import GitPushCredentials
from cowork.coding.project_models import (
    CodeProject,
    LocalFolderResource,
    ProjectCreateRequest,
    ProjectFolder,
    RepositoryResource,
)
from cowork.coding.project_workspaces import ProjectWorkspaceManager
from cowork.coding.repository_setup import RepositorySetupService, task_project
from cowork.coding.repository_setup_models import ProjectBranch, TaskRepositorySetup
from cowork.coding.workspace import WorkspaceError, WorkspaceManager


pytestmark = pytest.mark.usefixtures("desktop_project_catalogue")


def project_for(*repos: Path) -> CodeProject:
    return CodeProject(
        id="project",
        name="Example",
        resources=[
            RepositoryResource(
                id=repo.name, name=repo.name, local_path=str(repo), computer_id="local"
            )
            for repo in repos
        ],
    )


def test_status_and_diff_leave_head_index_and_files_untouched(tmp_path):
    repo = repository(tmp_path, "app")
    git(repo, "branch", "staging")
    (repo / "README.md").write_text("staged\n")
    git(repo, "add", ".")
    (repo / "README.md").write_text("unstaged\n")
    (repo / "new file.txt").write_text("new\n")
    index = (repo / ".git/index").read_bytes()
    head = git(repo, "rev-parse", "HEAD")
    service = RepositorySetupService(WorkspaceManager(tmp_path / "runtime"), "local")
    status = service.status(project_for(repo))[0]
    assert status.local and status.available and status.change_count == 2
    assert "staging" in status.branches
    assert "new file.txt" in status.changes
    assert len(service.diff(project_for(repo), "app")) == 2
    assert (repo / ".git/index").read_bytes() == index
    assert git(repo, "rev-parse", "HEAD") == head
    assert (repo / "README.md").read_text() == "unstaged\n"


@pytest.mark.parametrize("include", [False, True])
def test_prepare_copies_changes_only_when_requested_without_staging_source(
    tmp_path, include
):
    repo = repository(tmp_path, "app")
    (repo / ".gitignore").write_text("ignored.txt\n")
    (repo / "remove.txt").write_text("remove me\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "files")
    (repo / "README.md").write_text("staged\n")
    git(repo, "add", ".")
    (repo / "README.md").write_text("unstaged\n")
    (repo / "new file.txt").write_text("untracked\n")
    (repo / "binary.bin").write_bytes(b"\x00\xff\x80")
    (repo / "ignored.txt").write_text("private\n")
    (repo / "remove.txt").unlink()
    index = (repo / ".git/index").read_bytes()
    head = git(repo, "rev-parse", "HEAD")
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    prepared = manager.prepare(
        "task",
        project_for(repo),
        TaskRepositorySetup(branch="feat/example", include_local_changes=include),
    )
    target = Path(prepared.primary.workspace_path)
    assert git(target, "branch", "--show-current") == "feat/example"
    assert (target / "README.md").read_text() == ("unstaged\n" if include else "app\n")
    assert (target / "new file.txt").exists() == include
    assert (target / "remove.txt").exists() != include
    if include:
        assert (target / "binary.bin").read_bytes() == b"\x00\xff\x80"
    assert not (target / "ignored.txt").exists()
    assert (repo / ".git/index").read_bytes() == index
    assert git(repo, "rev-parse", "HEAD") == head
    assert git(repo, "branch", "--show-current") != "feat/example"


def test_selected_base_branch_and_subset_do_not_change_project_defaults(tmp_path):
    first = repository(tmp_path, "first")
    second = repository(tmp_path, "second")
    git(first, "branch", "staging")
    (first / "later.txt").write_text("later")
    git(first, "add", ".")
    git(first, "commit", "-m", "later")
    original = project_for(first, second)
    options = TaskRepositorySetup(base_branches={"first": "staging"}, branch="feat/new")
    selected = task_project(original, options, ["first"])
    selected.resources = [selected.resources[0]]
    prepared = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime")).prepare(
        "task", selected, options
    )
    assert not (Path(prepared.primary.workspace_path) / "later.txt").exists()
    assert original.resources[0].default_branch is None
    assert prepared.primary.base_branch == "staging"
    assert len(prepared.workspaces) == 1


@pytest.mark.parametrize(
    "branch", ["--orphan", "bad name", "../oops", "x..y", "x.lock"]
)
def test_invalid_branch_cleans_up_worktree(tmp_path, branch):
    repo = repository(tmp_path, "app")
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    with pytest.raises(WorkspaceError):
        manager.prepare("task", project_for(repo), TaskRepositorySetup(branch=branch))
    assert len(git(repo, "worktree", "list", "--porcelain").split("worktree ")) == 2


def test_branch_collision_in_second_repo_rolls_back_first_without_deleting_existing_branch(
    tmp_path,
):
    first, second = repository(tmp_path, "first"), repository(tmp_path, "second")
    git(second, "switch", "-c", "feat/existing")
    existing = git(second, "rev-parse", "feat/existing")
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    with pytest.raises(WorkspaceError):
        manager.prepare(
            "task",
            project_for(first, second),
            TaskRepositorySetup(branch="feat/existing"),
        )
    assert "feat/existing" not in git(first, "branch", "--list")
    assert git(second, "rev-parse", "feat/existing") == existing
    assert not list(manager.workspaces.worktrees_root.glob("task/*"))


def test_explicit_existing_branch_is_reused_and_preserved_on_rollback(tmp_path):
    first, second = repository(tmp_path, "first"), repository(tmp_path, "second")
    git(first, "switch", "-c", "feat/kept")
    (first / "earlier.txt").write_text("work from before this task")
    git(first, "add", "earlier.txt")
    git(first, "commit", "-m", "Earlier work")
    git(first, "switch", "-")
    original = git(first, "rev-parse", "feat/kept")
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    prepared = manager.prepare("task", project_for(first, second), TaskRepositorySetup(branch="feat/kept"))
    assert [w.reused_task_branch for w in prepared.workspaces] == [True, False]
    # The reused branch's diff starts at its own head, so its earlier commits aren't this task's.
    assert [w.base_revision for w in prepared.workspaces] == [original, git(second, "rev-parse", "HEAD")]
    assert not manager.workspaces.diff(prepared.workspaces[0].workspace_path, prepared.workspaces[0].base_revision)
    for workspace in prepared.workspaces:
        assert git(Path(workspace.workspace_path), "branch", "--show-current") == "feat/kept"
    manager.cleanup("task", list(prepared.workspaces))
    for workspace in prepared.workspaces:
        manager.rollback_task_branch(workspace)
    assert git(first, "rev-parse", "feat/kept") == original
    assert not git(second, "branch", "--list", "feat/kept")

    git(second, "switch", "-c", "feat/kept")
    (first / "local-draft.txt").write_text("keep me")
    with pytest.raises(WorkspaceError):
        manager.prepare("retry", project_for(first, second), TaskRepositorySetup(branch="feat/kept"))
    assert git(first, "rev-parse", "feat/kept") == original
    assert git(first, "status", "--porcelain") == "?? local-draft.txt"
    assert (first / "local-draft.txt").read_text() == "keep me"
    assert not list(manager.workspaces.worktrees_root.glob("retry/*"))


@pytest.mark.parametrize("exists", [False, True])
def test_a_failed_checkout_only_rolls_back_a_new_branch(tmp_path, exists):
    source = repository(tmp_path, "app")
    if exists:
        git(source, "branch", "feat/checkout")
    # A required filter that fails, as git-lfs's does without git-lfs on PATH.
    # Cowork runs no repository hook itself, so a post-checkout hook can't fail it.
    git(source, "config", "filter.lfs-missing.smudge", "sh -c 'exit 1'")
    git(source, "config", "filter.lfs-missing.clean", "cat")
    git(source, "config", "filter.lfs-missing.required", "true")
    (source / ".git" / "info" / "attributes").write_text("* filter=lfs-missing\n")
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    with pytest.raises(WorkspaceError):
        manager.prepare("failed", project_for(source), TaskRepositorySetup(branch="feat/checkout"))
    assert bool(git(source, "branch", "--list", "feat/checkout")) == exists
    assert git(source, "worktree", "list", "--porcelain").count("worktree ") == 1


@pytest.mark.parametrize("failure", ["branch-collision", "port-exhaustion"])
def test_partial_project_fork_releases_its_branches_worktrees_and_ports(tmp_path, monkeypatch, failure):
    first, second = repository(tmp_path, "first"), repository(tmp_path, "second")
    project = project_for(first, second)
    project.environment.port_names = []
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    parent = manager.prepare_in_place("parent", project)
    # A fork starts at the parent's current HEAD, even after a newer commit.
    git(first, "commit", "--allow-empty", "-m", "parent advanced")
    branch = "cowork/example/child"
    if failure == "branch-collision":
        git(second, "branch", branch)
    original = git(second, "branch", "--list", "--format=%(objectname)", branch)
    monkeypatch.setattr(manager.ports, "_bindable", lambda _port: True)
    manager.ports.last = manager.ports.first
    with pytest.raises(WorkspaceError):
        manager.fork("child", project.name, list(parent.workspaces), ["PORT", "API_PORT"])

    assert not git(first, "branch", "--list", branch)
    assert git(second, "branch", "--list", "--format=%(objectname)", branch) == original
    assert not (manager.workspaces.worktrees_root / "child").exists()
    assert manager.ports.allocate("next-task", ["PORT"]) == {"PORT": manager.ports.first}


@pytest.mark.parametrize("publish", [False, True], ids=["rollback", "published"])
def test_project_fork_preserves_moved_and_published_branches(tmp_path, publish):
    first, second = repository(tmp_path, "first"), repository(tmp_path, "second")
    project = project_for(first, second)
    project.environment.port_names = []
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    parent = manager.prepare_in_place("parent", project)

    with ExitStack() as rollback:
        child = manager.fork("child", project.name, list(parent.workspaces), [], rollback=rollback)
        rollback.callback(manager.cleanup, "child", list(child.workspaces), keep_recovery=False)
        first_branch = child.primary.task_branch
        changed = child.workspaces[1]
        git(Path(changed.workspace_path), "commit", "--allow-empty", "-m", "keep this commit")
        moved = git(second, "rev-parse", changed.task_branch)
        if publish:
            rollback.pop_all()
            manager.cleanup("child", list(child.workspaces), keep_recovery=False)

    assert bool(git(first, "branch", "--list", first_branch)) == publish
    assert git(second, "rev-parse", changed.task_branch) == moved


def test_conflicting_local_changes_fail_without_touching_either_checkout(tmp_path):
    repo = repository(tmp_path, "app")
    git(repo, "branch", "old")
    (repo / "README.md").write_text("new commit\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "new")
    (repo / "README.md").write_text("my work\n")
    manager = WorkspaceManager(tmp_path / "runtime")
    index = (repo / ".git/index").read_bytes()
    with pytest.raises(WorkspaceError, match="conflict"):
        manager.prepare("task", str(repo), "old", include_local_changes=True)
    assert (repo / "README.md").read_text() == "my work\n"
    assert (repo / ".git/index").read_bytes() == index
    assert not (manager.worktrees_root / "task").exists()


def test_task_choices_cannot_escape_resource_scope(tmp_path):
    repo = repository(tmp_path, "app")
    with pytest.raises(WorkspaceError, match="included"):
        task_project(
            project_for(repo),
            TaskRepositorySetup(base_branches={"other": "main"}),
            ["app"],
        )
    with pytest.raises(ValidationError, match="Code Project"):
        SessionCreateRequest(
            path=str(repo), prompt="hello", repository_setup=TaskRepositorySetup()
        )


def test_unavailable_and_remote_repositories_are_truthful_and_never_inspect_foreign_paths(
    tmp_path,
):
    repo = repository(tmp_path, "app")
    project = project_for(repo)
    project.resources[0].computer_id = "another-computer"
    service = RepositorySetupService(WorkspaceManager(tmp_path / "runtime"), "local")
    assert not service.status(project)[0].local
    with pytest.raises(WorkspaceError, match="original computer"):
        service.diff(project, "app")
    project.resources[0].computer_id = "local"
    project.resources[0].local_path = str(tmp_path / "missing")
    assert not service.status(project)[0].available
    project.resources[0].source_url = "https://github.com/example/app.git"
    status = service.status(project)[0]
    assert status.available and not status.local
    assert status.detail == "Downloaded when the task starts"


def test_empty_repository_diff_reports_the_limitation_instead_of_claiming_no_changes(
    tmp_path,
):
    repo = tmp_path / "empty"
    repo.mkdir()
    git(repo, "init")
    (repo / "new.txt").write_text("untracked")
    service = RepositorySetupService(WorkspaceManager(tmp_path / "runtime"), "local")
    assert service.status(project_for(repo))[0].change_count == 1
    with pytest.raises(WorkspaceError, match="no commits"):
        service.diff(project_for(repo), repo.name)


def test_oversized_changes_fail_without_altering_source_or_leaking_worktree(
    tmp_path, monkeypatch
):
    repo = repository(tmp_path, "app")
    (repo / "large.txt").write_text("a large patch")
    manager = WorkspaceManager(tmp_path / "runtime")
    index = (repo / ".git/index").read_bytes()
    monkeypatch.setattr("cowork.coding.workspace.MAX_TOTAL_DIFF_BYTES", 8)
    with pytest.raises(WorkspaceError, match="too large"):
        manager.prepare("task", str(repo), include_local_changes=True)
    assert (repo / ".git/index").read_bytes() == index
    assert (repo / "large.txt").read_text() == "a large patch"
    assert not (manager.worktrees_root / "task").exists()


def test_include_local_changes_never_copies_untracked_repository_cache_files(tmp_path):
    remote = repository(tmp_path, "remote")
    project = CodeProject(
        id="p",
        name="Remote",
        resources=[
            RepositoryResource(id="remote", name="Remote", source_url=str(remote))
        ],
    )
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    first = manager.prepare("first", project)
    Path(first.primary.source_path, "cache-only.txt").write_text("internal")
    second = manager.prepare(
        "second", project, TaskRepositorySetup(include_local_changes=True)
    )
    assert not Path(second.primary.workspace_path, "cache-only.txt").exists()


@pytest.mark.parametrize("include", [False, True])
def test_missing_selected_checkout_cannot_silently_exclude_requested_local_changes(tmp_path, include):
    repo = repository(tmp_path, "app")
    remote = repository(tmp_path, "remote")
    project = project_for(repo)
    project.resources[0].source_url = str(remote)
    (repo / "uncommitted.txt").write_text("keep my work")
    moved = tmp_path / "moved"
    repo.rename(moved)
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    options = TaskRepositorySetup(include_local_changes=include)
    if include:
        with pytest.raises(WorkspaceError, match="local checkout.*unavailable"):
            manager.prepare("task", project, options)
        assert not (manager.workspaces.root / "repositories").exists()
        assert not (manager.workspaces.worktrees_root / "task").exists()
    else:
        prepared = manager.prepare("task", project, options)
        assert Path(prepared.primary.workspace_path, "README.md").read_text() == "remote\n"
    assert (moved / "uncommitted.txt").read_text() == "keep my work"


@pytest.mark.parametrize("reject_patch", [False, True])
@pytest.mark.parametrize("linked_worktree", [False, True])
def test_copy_keeps_temporary_blobs_out_of_source_objects(tmp_path, monkeypatch, reject_patch, linked_worktree):
    repo = repository(tmp_path, "app with spaces")
    source = repo
    if linked_worktree:
        source = tmp_path / "linked"
        git(repo, "worktree", "add", "--detach", str(source), "HEAD")
    (source / "README.md").write_text("modified working file\n")
    (source / "new.bin").write_bytes(b"\x00\xff\x80" * 1024)
    objects = repo / ".git" / "objects"
    before = {str(path.relative_to(objects)): path.read_bytes() for path in objects.rglob("*") if path.is_file()}
    manager = WorkspaceManager(tmp_path / "runtime")
    if reject_patch:
        monkeypatch.setattr("cowork.coding.workspace.MAX_TOTAL_DIFF_BYTES", 8)
        with pytest.raises(WorkspaceError, match="too large"):
            manager.prepare("task", str(source), include_local_changes=True)
    else:
        prepared = manager.prepare("task", str(source), include_local_changes=True)
        assert (prepared.workspace_path / "new.bin").read_bytes() == (source / "new.bin").read_bytes()
        assert (prepared.workspace_path / "README.md").read_text() == "modified working file\n"
    after = {str(path.relative_to(objects)): path.read_bytes() for path in objects.rglob("*") if path.is_file()}
    assert after == before


def test_local_folders_are_never_copied_and_cannot_receive_branch_overrides(tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "note.md").write_text("original")
    project = CodeProject(
        id="p",
        name="Notes",
        resources=[
            LocalFolderResource(
                id="notes", name="Notes", path=str(folder), computer_id="local"
            )
        ],
    )
    with pytest.raises(WorkspaceError, match="repositories"):
        task_project(
            project, TaskRepositorySetup(base_branches={"notes": "main"}), None
        )
    # A worktree needs Git, and the folder is never copied instead.
    with pytest.raises(WorkspaceError, match="Notes: This folder isn't a Git repository"):
        ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime")).prepare(
            "task", project, TaskRepositorySetup()
        )
    assert (folder / "note.md").read_text() == "original"


@pytest.mark.parametrize("tracked", [False, True])
def test_copy_preserves_worktree_representation_of_filtered_files(tmp_path, tracked):
    repo = repository(tmp_path, "filtered")
    (repo / ".gitattributes").write_text("*.filtered filter=qa\n")
    for name, before, after in (
        ("clean", "WORKTREE:", "CANONICAL:"),
        ("smudge", "CANONICAL:", "WORKTREE:"),
    ):
        command = shlex.join([
            Path(sys.executable).as_posix(), "-c",
            f"import sys; sys.stdout.buffer.write(sys.stdin.buffer.read().replace(b'{before}', b'{after}'))",
        ])
        git(repo, "config", f"filter.qa.{name}", command)
    git(repo, "config", "filter.qa.required", "true")
    path = repo / "sample.filtered"
    if tracked:
        path.write_text("WORKTREE:old\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "filter attributes")
    if tracked:
        assert git(repo, "show", "HEAD:sample.filtered").strip() == "CANONICAL:old"
    path.write_text("WORKTREE:new\n")
    index = (repo / ".git/index").read_bytes()
    prepared = WorkspaceManager(tmp_path / "runtime").prepare(
        "task", str(repo), include_local_changes=True,
    )
    assert (prepared.workspace_path / path.name).read_bytes() == path.read_bytes()
    assert (repo / ".git/index").read_bytes() == index


def test_copy_rejects_untracked_embedded_repositories_without_losing_files(tmp_path):
    repo = repository(tmp_path, "outer")
    nested = repository(repo, "nested")
    (nested / "untracked.txt").write_text("keep this too")
    index = (repo / ".git/index").read_bytes()
    manager = WorkspaceManager(tmp_path / "runtime")
    with pytest.raises(WorkspaceError, match="embedded repositor"):
        manager.prepare("task", str(repo), include_local_changes=True)
    assert (repo / ".git/index").read_bytes() == index
    assert (nested / "README.md").read_text() == "nested\n"
    assert (nested / "untracked.txt").read_text() == "keep this too"
    assert not (manager.worktrees_root / "task").exists()


@pytest.mark.parametrize("origin", [None, "local-only-base", "shared-base"])
def test_real_session_factory_persists_choices_and_restores_named_workspace(tmp_path, origin):
    repo = repository(tmp_path, "app")
    if origin:
        remote = repository(tmp_path, "remote")
        git(repo, "remote", "add", "origin", str(remote))
        if origin == "shared-base":
            git(remote, "branch", "staging")
    git(repo, "branch", "staging")
    (repo / "README.md").write_text("staged work\n")
    git(repo, "add", ".")
    (repo / "README.md").write_text("unstaged work\n")
    (repo / "new.txt").write_text("user work")
    index = (repo / ".git/index").read_bytes()
    head = git(repo, "rev-parse", "HEAD")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(
        ProjectCreateRequest(
            name="Example",
            folders=[ProjectFolder(id="app", name="App", path=str(repo))],
        )
    )
    options = TaskRepositorySetup(
        branch="feat/session",
        base_branches={"app": "staging"},
        include_local_changes=True,
    )
    session = service.create_session(
        SessionCreateRequest(
            project_id=project.id,
            prompt="Read files",
            engine_id="fake",
            repository_setup=options,
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    session = wait_for_workspace(service, session.id)
    stored = service.control.store.get_task(session.id)
    assert stored.repository_setup == options
    assert stored.execution_project.resources[0].default_branch == "staging"
    assert stored.execution_project.resources[0].local_path == str(repo.resolve())
    assert stored.execution_project.resources[0].computer_id == service.control.local_computer.id
    assert service.projects.get(project.id).resources[0].default_branch is None
    assert service.projects.get(project.id).resources[0].computer_id == project.resources[0].computer_id
    if origin:
        assert project.resources[0].computer_id is None
    assert Path(session.workspace_path, "README.md").read_text() == "unstaged work\n"
    assert (repo / ".git/index").read_bytes() == index
    assert git(repo, "rev-parse", "HEAD") == head
    assert git(repo, "branch", "--show-current") != "feat/session"
    assert Path(session.workspace_path, "new.txt").read_text() == "user work"
    assert session.workspaces[0].task_branch == "feat/session"
    records = service.control.store.list_workspaces(session.run_id)
    restored = service.project_workspaces.restore(
        session.id, stored.execution_project, records
    )
    assert restored.primary.task_branch == "feat/session"
    assert Path(restored.primary.workspace_path, "new.txt").read_text() == "user work"
    assert all(
        option.computer.id == session.computer_id
        for option in service.control.recovery_plan(session.run_id).options
    )


def test_task_setup_never_rebinds_a_checkout_owned_by_another_computer(tmp_path):
    project = project_for(repository(tmp_path, "app"))
    project.resources[0].computer_id = "other"
    project.resources[0].source_url = "https://github.com/example/app.git"
    service = service_with(tmp_path, FakeEngine())
    selected = task_project(
        project, TaskRepositorySetup(), None,
        local_computer_id=service.control.local_computer.id,
    )
    assert selected.resources[0].computer_id == "other"
    runtime = service.control.runtime_project(selected, TaskResourceScope(), service.control.local_computer.id)
    assert runtime.resources[0].local_path is None
    assert project.resources[0].local_path is not None


@pytest.mark.parametrize("inside_other_repository", [False, True])
def test_task_setup_rejects_a_saved_checkout_replaced_by_a_directory(tmp_path, inside_other_repository):
    parent = repository(tmp_path, "parent") if inside_other_repository else tmp_path
    repo = repository(parent, "app")
    remote = repository(tmp_path, "remote")
    git(repo, "remote", "add", "origin", str(remote))
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Example", folders=[ProjectFolder(id="app", name="App", path=str(repo))],
    ))
    assert project.resources[0].computer_id is None
    moved = tmp_path / "original-checkout"
    repo.rename(moved)
    repo.mkdir()
    (repo / "unrelated.txt").write_text("not the selected repository")
    original_index = (moved / ".git/index").read_bytes()
    created = service.create_session(
        SessionCreateRequest(project_id=project.id, prompt="Read files", engine_id="fake",
                             repository_setup=TaskRepositorySetup(include_local_changes=True)),
        CREDS, "fake", "fake-model",
    )
    # The first logged exception on a worker loads the provider SDKs before the status is saved.
    failed = wait_for_status(service, created.id, SessionStatus.failed, timeout=30)
    assert re.search("no longer.*Git checkout", failed.last_error or "")
    assert (repo / "unrelated.txt").read_text() == "not the selected repository"
    assert (moved / ".git/index").read_bytes() == original_index
    assert not list(service.project_workspaces.workspaces.worktrees_root.rglob("unrelated.txt"))


@pytest.mark.parametrize("endpoint", ["status", "diff", "branches", "base_branches"])
def test_repository_inspection_never_exposes_a_replacement_parent_checkout(tmp_path, endpoint):
    parent = repository(tmp_path, "parent")
    git(parent, "branch", "parent-only")
    (parent / "unrelated.txt").write_text("not part of the selected repository")
    repo = repository(parent, "app")
    project = project_for(repo)
    repo.rename(tmp_path / "original-checkout")
    repo.mkdir()
    service = RepositorySetupService(WorkspaceManager(tmp_path / "runtime"), "local")
    if endpoint == "status":
        status = service.status(project)[0]
        assert not status.available
        assert not status.local
        assert status.branches == []
        assert status.changes == []
        assert status.change_count == 0
    elif endpoint == "base_branches":
        with pytest.raises(WorkspaceError, match="selected Git checkout"):
            service.base_branches(project.resources[0], clone_credentials=no_credentials)
    else:
        with pytest.raises(WorkspaceError, match="selected Git checkout"):
            getattr(service, endpoint)(project, "app")


def test_remote_target_rejected_before_any_task_is_created(tmp_path):
    repo = repository(tmp_path, "app")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(
        ProjectCreateRequest(
            name="Example",
            folders=[ProjectFolder(id="app", name="App", path=str(repo))],
        )
    )
    with pytest.raises(ValueError, match="this computer"):
        service.create_session(
            SessionCreateRequest(
                project_id=project.id,
                computer_id="other",
                prompt="Read",
                repository_setup=TaskRepositorySetup(branch="feat/test"),
            ),
            CREDS,
            "codex",
            "gpt",
        )
    assert not service.store.list_sessions()


def test_remote_branch_selection_works_on_the_first_clone_and_next_task(tmp_path):
    remote = repository(tmp_path, "remote")
    git(remote, "branch", "staging")
    (remote / "later.txt").write_text("later")
    git(remote, "add", ".")
    git(remote, "commit", "-m", "later")
    project = CodeProject(
        id="p",
        name="Remote",
        resources=[
            RepositoryResource(id="remote", name="Remote", source_url=str(remote))
        ],
    )
    manager = WorkspaceManager(tmp_path / "runtime")
    inspection = RepositorySetupService(manager, "local")
    assert "staging" in inspection.branches(project, "remote")
    assert not inspection.status(project)[0].local
    options = TaskRepositorySetup(base_branches={"remote": "staging"})
    project = task_project(project, options, None)
    for number in range(2):
        prepared = ProjectWorkspaceManager(manager).prepare(
            f"task-{number}", project, options
        )
        assert not Path(prepared.primary.workspace_path, "later.txt").exists()
        assert prepared.primary.base_branch == "staging"


def cloned_checkout(tmp_path: Path) -> Path:
    """A clone whose ``staging`` is behind ``origin``'s, with a branch only it
    has, one only ``origin`` has, and one only another remote has."""
    upstream = repository(tmp_path, "upstream")
    for branch in ("staging", "feat/on-origin"):
        git(upstream, "branch", branch)
    checkout = tmp_path / "app"
    git(tmp_path, "clone", "-q", str(upstream), str(checkout))
    git(checkout, "branch", "staging", "origin/staging")
    git(checkout, "branch", "feat/only-here")
    fork = repository(tmp_path, "fork")
    git(fork, "branch", "fix/on-fork")
    git(checkout, "remote", "add", "fork", str(fork))
    git(upstream, "checkout", "-q", "staging")
    (upstream / "later.txt").write_text("later")
    git(upstream, "add", ".")
    git(upstream, "commit", "-m", "later")
    git(checkout, "fetch", "-q", "--all")
    return checkout


def no_credentials() -> None:
    return None


def test_a_checkouts_base_branches_show_each_name_once(tmp_path):
    checkout = cloned_checkout(tmp_path)
    head = git(checkout, "branch", "--show-current").strip()
    service = RepositorySetupService(WorkspaceManager(tmp_path / "runtime"), "local")
    resource = RepositoryResource(id="unsaved", name="App", local_path=str(checkout), computer_id="local")
    assert service.base_branches(resource, clone_credentials=no_credentials) == [
        ProjectBranch(name="feat/on-origin", remote="origin"),
        ProjectBranch(name="feat/only-here", local=True),
        ProjectBranch(name=head, local=True, remote="origin"),
        ProjectBranch(name="staging", local=True, remote="origin"),
    ]


def test_every_listed_base_branch_starts_a_worktree(tmp_path):
    checkout = cloned_checkout(tmp_path)
    manager = WorkspaceManager(tmp_path / "runtime")
    resource = RepositoryResource(id="app", name="App", local_path=str(checkout), computer_id="local")
    branches = RepositorySetupService(manager, "local").base_branches(resource, clone_credentials=no_credentials)
    starts = {
        branch.name: manager.prepare(f"task-{index}", str(checkout), branch.name, base_remote=branch.remote).base_revision
        for index, branch in enumerate(branches)
    }
    # The local staging is behind, and the pick starts from origin's.
    assert starts["staging"] == git(checkout, "rev-parse", "refs/remotes/origin/staging").strip()
    assert starts["staging"] != git(checkout, "rev-parse", "refs/heads/staging").strip()


def test_a_new_task_lists_both_copies_of_a_branch_and_no_remote_head(tmp_path):
    checkout = cloned_checkout(tmp_path)
    assert git(checkout, "symbolic-ref", "refs/remotes/origin/HEAD").strip()
    service = RepositorySetupService(WorkspaceManager(tmp_path / "runtime"), "local")
    project = project_for(checkout)
    for branches in (service.branches(project, "app"), service.status(project)[0].branches):
        assert {"staging", "origin/staging", "fork/fix/on-fork"} <= set(branches)
        assert not {"origin", "origin/HEAD"} & set(branches)


def test_a_repository_with_no_checkout_lists_its_sources_branches(tmp_path):
    upstream = repository(tmp_path, "upstream")
    git(upstream, "branch", "staging")
    head = git(upstream, "branch", "--show-current").strip()
    service = RepositorySetupService(WorkspaceManager(tmp_path / "runtime"), "local")
    unsaved = RepositoryResource(id="unsaved", name="App", source_url=str(upstream))
    listed = service.base_branches(unsaved, clone_credentials=no_credentials)
    assert listed == [ProjectBranch(name=name) for name in sorted([head, "staging"])]
    # A row that clones through an account lists what that account's address answers.
    elsewhere = unsaved.model_copy(update={"source_url": str(tmp_path / "missing")})
    credentials = GitPushCredentials(remote_url=str(upstream), environment={})
    assert service.base_branches(elsewhere, clone_credentials=lambda: credentials) == listed
    with pytest.raises(WorkspaceError, match="missing"):
        service.base_branches(elsewhere, clone_credentials=no_credentials)


def test_a_checkout_on_another_computer_with_no_remote_says_why_it_lists_nothing(tmp_path):
    repo = repository(tmp_path, "app")
    service = RepositorySetupService(WorkspaceManager(tmp_path / "runtime"), "local")
    resource = RepositoryResource(id="app", name="App", local_path=str(repo), computer_id="other")
    with pytest.raises(WorkspaceError, match="unavailable on this computer"):
        service.base_branches(resource, clone_credentials=no_credentials)


@pytest.mark.parametrize("through_account", [True, False])
def test_the_branches_route_reads_through_the_rows_account(tmp_path, monkeypatch, through_account):
    from cowork.api.v1.endpoints import coding as endpoints

    upstream = repository(tmp_path, "upstream")
    head = git(upstream, "branch", "--show-current").strip()
    asked = []

    class Integrations:
        def git_clone_credentials(self, *, repository_url, connection_name):
            asked.append((repository_url, connection_name))
            return GitPushCredentials(remote_url=str(upstream), environment={})

    monkeypatch.setattr(endpoints, "_service", lambda: service_with(tmp_path, FakeEngine()))
    page = endpoints.list_project_resource_branches(
        RepositoryResource(
            id="unsaved", name="App", source_url=str(upstream), connector_name="github-work",
            use_connector_for_clone=through_account,
        ),
        Integrations(),
    )
    assert [branch.name for branch in page.items] == [head]
    assert asked == ([(str(upstream), "github-work")] if through_account else [])


def test_include_local_changes_on_an_unborn_branch_layers_working_files_over_the_staged_baseline(tmp_path):
    repo = tmp_path / "new"
    repo.mkdir()
    git(repo, "init")
    (repo / "notes").write_text("staged")
    git(repo, "add", "notes")
    (repo / "notes").write_text("edited after staging")
    (repo / "extra").write_text("untracked")
    index = (repo / ".git/index").read_bytes()
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))

    prepared = manager.prepare("task", project_for(repo), TaskRepositorySetup(include_local_changes=True))
    task = Path(prepared.primary.workspace_path)
    assert git(task, "show", "HEAD:notes") == "staged"
    assert (task / "notes").read_text() == "edited after staging"
    assert (task / "extra").read_text() == "untracked"
    assert (repo / ".git/index").read_bytes() == index


def test_sandboxed_reads_get_their_private_index_and_objects_from_the_coding_root(tmp_path, monkeypatch):
    # On Windows a sandboxed Git read runs under another account, which can
    # open the coding root but not a tempfile folder.
    repo = tmp_path / "new"
    repo.mkdir()
    git(repo, "init")
    (repo / "notes").write_text("staged")
    git(repo, "add", "notes")
    (repo / "notes").write_text("edited after staging")
    workspaces = WorkspaceManager(tmp_path / "runtime")
    private: list[Path] = []
    run = workspaces.git.run

    def record(cwd, *args, **options):
        environment = options.get("environment") or {}
        if args[:1] in {("diff",), ("status",)}:
            private.extend(Path(environment[name]) for name in ("GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY") if name in environment)
        return run(cwd, *args, **options)

    monkeypatch.setattr(workspaces.git, "run", record)

    ProjectWorkspaceManager(workspaces).prepare("task", project_for(repo), TaskRepositorySetup(include_local_changes=True))

    # The staged baseline's index, then the local changes' index and objects.
    assert len(private) == 3
    root = workspaces.root.resolve()
    assert all(path.resolve().is_relative_to(root) for path in private)
    assert list(workspaces.scratch_root.iterdir()) == []


def test_empty_repository_never_silently_ignores_branch_or_exclude_choice(tmp_path):
    repo = tmp_path / "empty"
    repo.mkdir()
    git(repo, "init")
    (repo / "uncommitted.txt").write_text("new")
    manager = ProjectWorkspaceManager(WorkspaceManager(tmp_path / "runtime"))
    for options in (
        TaskRepositorySetup(),
        TaskRepositorySetup(branch="feat/new", include_local_changes=True),
    ):
        with pytest.raises(WorkspaceError, match="no commits"):
            manager.prepare("task", project_for(repo), options)
    # A worktree needs a commit, so even without branch choices nothing is copied.
    with pytest.raises(WorkspaceError, match="Make a first commit"):
        manager.prepare("task", project_for(repo), TaskRepositorySetup(include_local_changes=True))


def test_failure_after_preparation_removes_only_the_new_unmodified_branch(
    tmp_path, monkeypatch
):
    repo = repository(tmp_path, "app")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(
        ProjectCreateRequest(
            name="Example",
            folders=[ProjectFolder(id="app", name="App", path=str(repo))],
        )
    )

    def fail(*args, **kwargs):
        raise RuntimeError("skill resolution failed")

    monkeypatch.setattr(service.session_factory.skills, "resolve", fail)
    created = service.create_session(
        SessionCreateRequest(
            project_id=project.id,
            prompt="Read",
            engine_id="fake",
            repository_setup=TaskRepositorySetup(branch="feat/retry"),
        ),
        CREDS,
        "fake",
        "fake-model",
    )
    failed = wait_for_status(service, created.id, SessionStatus.failed)
    assert "skill resolution failed" in (failed.last_error or "")
    assert failed.workspace_path == ""
    assert "feat/retry" not in git(repo, "branch", "--list")
    assert len(git(repo, "worktree", "list", "--porcelain").split("worktree ")) == 2
