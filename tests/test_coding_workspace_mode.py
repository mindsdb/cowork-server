"""The server chooses and records each task's workspace mode."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from tests.support.coding.service_fakes import CREDS, FakeEngine, git, repository, service_with, wait_for_status, wait_for_workspace

from cowork.coding.contracts import (
    CodingSession, SessionCreateRequest, SessionStatus, SessionUpdateRequest, WorkspaceKind, WorkspaceMode, WorkspaceReasonCode,
)
from cowork.coding.workspace import WorkspaceError
from cowork.coding.project_models import ProjectCreateRequest, ProjectFolder, ProjectUpdateRequest
from cowork.coding.workspace_mode import (
    WorkspaceModeUnavailable, resolve_workspace_mode, supported_workspace_modes, workspace_mode_options,
)


pytestmark = pytest.mark.usefixtures("desktop_project_catalogue")


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_a_task_here_works_in_the_folder_unless_it_asks_for_a_worktree(platform: str) -> None:
    assert resolve_workspace_mode(
        None, None, runs_locally=True, org_mode=False, platform=platform,
    ) == WorkspaceMode.in_place


@pytest.mark.parametrize(
    ("runs_locally", "org_mode", "platform"),
    [(False, False, "darwin"), (True, True, "darwin"), (False, True, "darwin"), (True, False, "win32")],
)
def test_where_in_place_is_unavailable_a_task_defaults_to_a_worktree(
    runs_locally: bool, org_mode: bool, platform: str,
) -> None:
    assert resolve_workspace_mode(
        None, None, runs_locally=runs_locally, org_mode=org_mode, platform=platform,
    ) == WorkspaceMode.worktree


def test_an_explicit_worktree_is_honoured_everywhere() -> None:
    for runs_locally, org_mode in [(True, False), (False, False), (True, True)]:
        assert resolve_workspace_mode(
            WorkspaceMode.worktree, WorkspaceMode.in_place, runs_locally=runs_locally, org_mode=org_mode,
        ) == WorkspaceMode.worktree


@pytest.mark.parametrize(("runs_locally", "org_mode"), [(False, False), (True, True)])
def test_an_in_place_request_is_refused_where_there_is_no_user_checkout(runs_locally: bool, org_mode: bool) -> None:
    assert WorkspaceMode.in_place not in supported_workspace_modes(runs_locally=runs_locally, org_mode=org_mode)
    with pytest.raises(ValueError, match="run in an isolated worktree"):
        resolve_workspace_mode(WorkspaceMode.in_place, None, runs_locally=runs_locally, org_mode=org_mode)


def test_a_project_default_the_computer_cannot_honour_falls_back_instead_of_failing() -> None:
    assert resolve_workspace_mode(
        None, WorkspaceMode.in_place, runs_locally=False, org_mode=False,
    ) == WorkspaceMode.worktree


def test_older_clients_copy_flag_still_validates_under_either_name() -> None:
    legacy = SessionCreateRequest.model_validate({"path": "/tmp/x", "prompt": "Go", "allow_direct_folder": True})
    current = SessionCreateRequest.model_validate({"path": "/tmp/x", "prompt": "Go", "allow_folder_copy": True})
    assert legacy.allow_folder_copy is True
    assert current.allow_folder_copy is True
    assert SessionCreateRequest(path="/tmp/x", prompt="Go").allow_folder_copy is False


def test_a_new_folder_task_records_its_resolved_mode(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())

    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Build it"), CREDS, "fake", "fake-model",
    )

    assert created.workspace_mode == WorkspaceMode.in_place
    prepared = wait_for_workspace(service, created.id)
    assert prepared.workspace_mode == WorkspaceMode.in_place
    assert prepared.workspace_kind == WorkspaceKind.direct_folder


@pytest.mark.parametrize(("choice", "expected"), [({}, True), ({"web_search": False}, False)])
def test_a_new_task_searches_the_web_unless_told_not_to_and_keeps_command_network_off(
    tmp_path: Path, choice: dict, expected: bool,
) -> None:
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="Build it", **choice), CREDS, "fake", "fake-model",
    )

    prepared = wait_for_workspace(service, created.id)
    assert (prepared.web_search, prepared.network_access) == (expected, False)
    # A task saved before the default keeps web search off.
    stored = prepared.model_dump(exclude={"web_search"})
    assert not type(prepared).model_validate(stored).web_search


def test_an_unsupported_in_place_task_is_refused_before_anything_is_prepared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("cowork.coding.workspace_mode._IN_PLACE_PLATFORMS", frozenset())
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())

    with pytest.raises(ValueError, match="not available on this platform"):
        service.create_session(
            SessionCreateRequest(path=str(repo), prompt="Build it", workspace_mode=WorkspaceMode.in_place),
            CREDS,
            "fake",
            "fake-model",
        )

    assert service.list_sessions().items == []


def test_a_project_task_records_its_mode_and_the_project_default_can_be_cleared(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Modes",
        folders=[ProjectFolder(id="app", name="App", path=str(repo))],
        default_engine_id="fake",
        default_model="fake-model",
        default_workspace_mode=WorkspaceMode.worktree,
    ))
    assert service.projects.get(project.id).default_workspace_mode == WorkspaceMode.worktree

    created = service.create_session(
        SessionCreateRequest(project_id=project.id, prompt="Build it"), CREDS, "fake", "fake-model",
    )
    assert wait_for_workspace(service, created.id).workspace_mode == WorkspaceMode.worktree

    service.projects.update(project.id, ProjectUpdateRequest(default_workspace_mode=None))
    assert service.projects.get(project.id).default_workspace_mode is None


def test_a_task_saved_before_modes_existed_still_loads(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    created = service.create_session(
        SessionCreateRequest(path=str(repo), prompt="Build it", workspace_mode=WorkspaceMode.worktree),
        CREDS, "fake", "fake-model",
    )
    wait_for_workspace(service, created.id)
    raw = json.loads(service.store._meta_path(created.id).read_text(encoding="utf-8"))
    raw.pop("workspace_mode")

    legacy = CodingSession.model_validate(raw)

    assert legacy.workspace_mode is None
    assert legacy.workspace_kind == WorkspaceKind.git_worktree


def test_the_composer_learns_which_modes_a_new_task_can_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Modes",
        folders=[ProjectFolder(id="app", name="App", path=str(repo))],
        default_engine_id="fake",
        default_model="fake-model",
    ))

    monkeypatch.setattr("cowork.coding.workspace_mode._IN_PLACE_PLATFORMS", frozenset({sys.platform}))
    folder = service.workspace_mode_options(None, None)
    assert folder.supported == [WorkspaceMode.worktree, WorkspaceMode.in_place]
    assert folder.default == WorkspaceMode.in_place
    assert service.workspace_mode_options(project.id, None).supported == [WorkspaceMode.worktree, WorkspaceMode.in_place]
    assert service.workspace_mode_options(None, "another-computer").supported == [WorkspaceMode.worktree]

    monkeypatch.setattr("cowork.coding.workspace_mode._IN_PLACE_PLATFORMS", frozenset())
    unavailable = service.workspace_mode_options(None, None)
    assert unavailable.supported == [WorkspaceMode.worktree]
    assert "not available on this platform" in (unavailable.in_place_unavailable_reason or "")
    assert unavailable.in_place_unavailable_code == WorkspaceReasonCode.in_place_unsupported_platform


@pytest.mark.parametrize("kind", ["repository", "plain", "repositories", "empty repository"])
def test_the_modes_offered_for_a_folder_are_the_modes_creation_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    monkeypatch.setattr("cowork.coding.workspace_mode._IN_PLACE_PLATFORMS", frozenset({sys.platform}))
    if kind == "repository":
        folder = repository(tmp_path)
    else:
        folder = tmp_path / "folder"
        folder.mkdir()
        (folder / "notes.md").write_text("notes\n", encoding="utf-8")
        if kind == "repositories":
            (folder / "app").mkdir()
            repository(folder / "app")
        if kind == "empty repository":
            git(folder, "init")
    service = service_with(tmp_path, FakeEngine())

    options = service.workspace_mode_options(None, None, str(folder))

    # Every folder can be worked in, and that is the default.
    assert options.default == WorkspaceMode.in_place
    for mode in (WorkspaceMode.worktree, WorkspaceMode.in_place):
        request = SessionCreateRequest(path=str(folder), prompt="Go", workspace_mode=mode)
        if mode in options.supported:
            created = service.create_session(request, CREDS, "fake", "fake-model")
            wait_for_status(service, created.id, SessionStatus.completed)
        else:
            with pytest.raises((RuntimeError, ValueError, WorkspaceError), match="Worktree"):
                service.create_session(request, CREDS, "fake", "fake-model")
    assert (WorkspaceMode.worktree in options.supported) == (kind == "repository")
    assert WorkspaceMode.in_place in options.supported
    if kind in {"plain", "repositories"}:
        assert "Initialize Git" in (options.worktree_unavailable_reason or "")
        assert options.worktree_unavailable_code == WorkspaceReasonCode.not_a_repository
        assert options.can_initialize_git is True
    elif kind == "empty repository":
        assert "first commit" in (options.worktree_unavailable_reason or "")
        assert options.can_initialize_git is False
        assert options.worktree_unavailable_code == WorkspaceReasonCode.no_commits
    if kind == "repository":
        assert options.worktree_unavailable_code is None


def test_where_in_place_is_unavailable_a_folder_without_git_has_no_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("cowork.coding.workspace_mode._IN_PLACE_PLATFORMS", frozenset())
    folder = tmp_path / "plain"
    folder.mkdir()
    service = service_with(tmp_path, FakeEngine())

    options = service.workspace_mode_options(None, None, str(folder))

    assert options.supported == []
    assert options.default is None
    assert options.can_initialize_git is True
    with pytest.raises(WorkspaceError, match="Initialize Git to use a Worktree") as raised:
        service.create_session(SessionCreateRequest(path=str(folder), prompt="Go"), CREDS, "fake", "fake-model")
    assert raised.value.reason == WorkspaceReasonCode.not_a_repository


def test_initializing_git_offers_a_worktree_after_a_first_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("cowork.coding.workspace_mode._IN_PLACE_PLATFORMS", frozenset({sys.platform}))
    folder = tmp_path / "plain"
    folder.mkdir()
    inner = repository(folder)
    (folder / "notes.md").write_text("notes\n", encoding="utf-8")
    service = service_with(tmp_path, FakeEngine())

    options = service.initialize_git(str(folder))

    assert (folder / ".git").is_dir()
    # Nothing is committed for the user, and the inner repository stays its own.
    assert options.can_initialize_git is False
    assert "first commit" in (options.worktree_unavailable_reason or "")
    assert (inner / ".git").is_dir()
    # A second request must not commit under the user's files and hide them from the task.
    with pytest.raises(WorkspaceError, match="already in a Git repository"):
        service.initialize_git(str(folder))
    with pytest.raises(WorkspaceError, match="already in a Git repository"):
        service.initialize_git(str(inner))

    git(folder, "add", "notes.md")
    git(folder, "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-m", "first")
    assert WorkspaceMode.worktree in service.workspace_mode_options(None, None, str(folder)).supported


def _windows_like(monkeypatch: pytest.MonkeyPatch) -> None:
    # Windows offers only worktrees, so a folder without a commit has no mode at all.
    monkeypatch.setattr("cowork.coding.workspace_mode._IN_PLACE_PLATFORMS", frozenset())


def _head_tree_is_empty(folder: Path) -> bool:
    listed = subprocess.run(
        ["git", "ls-tree", "HEAD"], cwd=folder, check=True, capture_output=True, text=True,
    )
    return listed.stdout == ""


def test_initializing_git_in_an_empty_folder_makes_a_starting_commit_a_worktree_can_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _windows_like(monkeypatch)
    folder = tmp_path / "new project"
    folder.mkdir()
    service = service_with(tmp_path, FakeEngine())
    assert service.workspace_mode_options(None, None, str(folder)).can_initialize_git is True

    options = service.initialize_git(str(folder))

    assert options.supported == [WorkspaceMode.worktree]
    assert options.can_initialize_git is False
    assert _head_tree_is_empty(folder)
    created = service.create_session(SessionCreateRequest(path=str(folder), prompt="Go"), CREDS, "fake", "fake-model")
    wait_for_status(service, created.id, SessionStatus.completed)


def test_an_empty_repository_can_be_initialized_for_a_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _windows_like(monkeypatch)
    repo = tmp_path / "clean"
    repo.mkdir()
    git(repo, "init")
    service = service_with(tmp_path, FakeEngine())
    assert service.workspace_mode_options(None, None, str(repo)).can_initialize_git is True
    assert service.initialize_git(str(repo)).supported == [WorkspaceMode.worktree]
    assert _head_tree_is_empty(repo)


def test_a_staged_project_starts_without_changing_its_unborn_branch_or_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _windows_like(monkeypatch)
    staged = tmp_path / "staged"
    staged.mkdir()
    git(staged, "init")
    (staged / "draft.md").write_text("draft\n", encoding="utf-8")
    git(staged, "add", "draft.md")
    service = service_with(tmp_path, FakeEngine())

    project = service.projects.create(ProjectCreateRequest(
        name="Staged", default_engine_id="fake", default_model="fake-model",
        folders=[ProjectFolder(id="draft", name="Draft", path=str(staged))],
    ))
    (staged / "draft.md").write_text("unstaged edit\n", encoding="utf-8")
    (staged / "private.txt").write_text("untracked\n", encoding="utf-8")
    run = service.workspaces.git.run
    status_before = run(staged, "status", "--porcelain").stdout
    index_before = (staged / ".git/index").read_bytes()
    assert service.workspace_mode_options(project.id, None).supported == [WorkspaceMode.worktree]
    created = service.create_session(SessionCreateRequest(project_id=project.id, prompt="Go"), CREDS, "fake", "fake-model")
    task = wait_for_status(service, created.id, SessionStatus.completed)
    worktree = Path(task.workspace_path)
    assert (worktree / "draft.md").read_text() == "draft\n"
    assert not (worktree / "private.txt").exists()
    assert run(worktree, "status", "--porcelain").stdout == ""
    assert run(staged, "rev-parse", "--verify", "HEAD", check=False).returncode != 0
    assert (staged / ".git/index").read_bytes() == index_before
    assert run(staged, "status", "--porcelain").stdout == status_before
    assert (staged / "draft.md").read_text() == "unstaged edit\n"
    assert (staged / "private.txt").read_text() == "untracked\n"


def test_initialize_git_preserves_a_concurrent_first_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "project"
    folder.mkdir()
    service = service_with(tmp_path, FakeEngine())
    run = service.workspaces.git.run

    def concurrent_commit(cwd, *args, **kwargs):
        if args[:2] == ("update-ref", "HEAD"):
            (folder / "user.txt").write_text("user work", encoding="utf-8")
            git(folder, "add", "user.txt")
            git(folder, "-c", "user.name=User", "-c", "user.email=user@example.org", "commit", "-m", "User commit")
        return run(cwd, *args, **kwargs)

    monkeypatch.setattr(service.workspaces.git, "run", concurrent_commit)
    assert WorkspaceMode.worktree in service.initialize_git(str(folder)).supported
    assert run(folder, "show", "HEAD:user.txt").stdout == "user work"


def test_initializing_git_for_a_project_unblocks_its_first_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _windows_like(monkeypatch)
    folder = tmp_path / "MindsHub-analytics"
    folder.mkdir()
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="mindshub analytics",
        folders=[ProjectFolder(id="analytics", name="MindsHub-analytics", path=str(folder))],
        default_engine_id="fake",
        default_model="fake-model",
    ))

    before = service.workspace_mode_options(project.id, None)
    assert before.supported == []
    assert before.can_initialize_git is True

    after = service.initialize_git(None, project.id)

    assert after.supported == [WorkspaceMode.worktree]
    assert after.can_initialize_git is False
    created = service.create_session(
        SessionCreateRequest(project_id=project.id, prompt="Create a README for this project"),
        CREDS, "fake", "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)


def test_a_project_is_offered_initialize_git_only_when_it_unblocks_every_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _windows_like(monkeypatch)
    empty = tmp_path / "empty"
    empty.mkdir()
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "todo.md").write_text("todo\n", encoding="utf-8")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="Mixed",
        folders=[
            ProjectFolder(id="empty", name="Empty", path=str(empty)),
            ProjectFolder(id="notes", name="Notes", path=str(notes)),
        ],
        default_engine_id="fake",
        default_model="fake-model",
    ))

    assert service.workspace_mode_options(project.id, None).can_initialize_git is False
    # The notes folder would still wait for a first commit, so nothing is changed.
    service.initialize_git(None, project.id)
    assert not (empty / ".git").exists()
    assert not (notes / ".git").exists()


def test_a_mode_this_computer_cannot_prepare_is_refused_with_a_code() -> None:
    with pytest.raises(WorkspaceModeUnavailable) as raised:
        resolve_workspace_mode(WorkspaceMode.in_place, None, runs_locally=False, org_mode=False)
    assert raised.value.reason == WorkspaceReasonCode.in_place_other_computer

    options = workspace_mode_options(None, runs_locally=False, org_mode=False)
    assert options.in_place_unavailable_code == WorkspaceReasonCode.in_place_other_computer
    # Older clients still read the sentence.
    assert "another computer" in (options.in_place_unavailable_reason or "")



@pytest.mark.parametrize("in_project", [False, True])
def test_windows_missing_git_is_detected_and_rechecked_before_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_project: bool,
) -> None:
    from types import SimpleNamespace
    from cowork.coding import service as service_module, workspace as workspace_module

    _windows_like(monkeypatch)
    monkeypatch.setattr(service_module, "sys", SimpleNamespace(platform="win32"))
    folder = tmp_path / "new folder"
    folder.mkdir()
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="New project", folders=[ProjectFolder(id="app", name="App", path=str(folder))],
        default_engine_id="fake", default_model="fake-model",
    )) if in_project else None
    project_id = project.id if project else None
    real_executable = workspace_module._git_executable
    monkeypatch.setattr(workspace_module, "_git_executable", lambda: str(tmp_path / "missing-git"))

    for _ in range(2):
        options = service.workspace_mode_options(project_id, None, str(folder) if not project else None)
        assert options.supported == []
        assert options.default is None
        assert options.worktree_unavailable_code == WorkspaceReasonCode.git_unavailable
        assert "not installed" in options.worktree_unavailable_reason
        assert options.can_initialize_git is False
    assert not (folder / ".git").exists()
    assert service.list_sessions().items == []
    # A fresh check discovers Git, but does not initialize or start anything.
    monkeypatch.setattr(workspace_module, "_git_executable", real_executable)
    options = service.workspace_mode_options(project_id, None, str(folder) if not project else None)
    assert options.worktree_unavailable_code == WorkspaceReasonCode.not_a_repository
    assert options.can_initialize_git is True
    assert not (folder / ".git").exists()
    assert service.list_sessions().items == []
    options = service.initialize_git(str(folder) if not project else None, project_id)
    assert options.supported == [WorkspaceMode.worktree]
    created = service.create_session(SessionCreateRequest(
        project_id=project_id, path=str(folder) if not project else None, prompt="Create a README",
    ), CREDS, "fake", "fake-model")
    assert wait_for_workspace(service, created.id).workspace_kind == WorkspaceKind.git_worktree


def test_missing_git_does_not_remove_local_mode_on_mac(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from cowork.coding import service as service_module, workspace as workspace_module

    monkeypatch.setattr(service_module, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr("cowork.coding.workspace_mode._IN_PLACE_PLATFORMS", frozenset({sys.platform}))
    monkeypatch.setattr(workspace_module, "_git_executable", lambda: str(tmp_path / "missing-git"))
    folder = tmp_path / "plain"
    folder.mkdir()
    service = service_with(tmp_path, FakeEngine())

    options = service.workspace_mode_options(None, None, str(folder))

    assert options.supported == [WorkspaceMode.in_place]
    assert options.default == WorkspaceMode.in_place
    assert options.worktree_unavailable_code == WorkspaceReasonCode.not_a_repository


@pytest.mark.parametrize("in_project", [False, True])
def test_windows_local_consent_is_bound_to_one_folder_and_retries_safely(tmp_path, monkeypatch, in_project):
    from types import SimpleNamespace
    from cowork.coding import service as service_module, windows_local, workspace, workspace_mode

    windows = SimpleNamespace(platform="win32")
    for module in (service_module, windows_local, workspace_mode):
        monkeypatch.setattr(module, "sys", windows)
    folder = tmp_path / "new folder"
    folder.mkdir()
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(ProjectCreateRequest(
        name="New project", folders=[ProjectFolder(id="app", name="App", path=str(folder))],
        default_engine_id="fake", default_model="fake-model",
    )) if in_project else None
    project_id = project.id if project else None
    path = None if project else str(folder)
    monkeypatch.setattr(workspace, "_git_executable", lambda: str(tmp_path / "missing-git"))
    calls = []

    def setup(root):
        calls.append(root)
        if len(calls) == 1:
            raise RuntimeError("Cancelled")

    monkeypatch.setattr(windows_local, "_setup", setup)
    monkeypatch.setattr(windows_local.WindowsLocal, "status", lambda self: "ready")
    before = service.workspace_mode_options(project_id, None, path)
    assert before.windows_local_setup and not before.supported and not calls
    with pytest.raises(RuntimeError, match="did not complete"):
        service.setup_windows_local(path, project_id)
    assert not service.workspace_mode_options(project_id, None, path).supported
    options = service.setup_windows_local(path, project_id)
    assert options.windows_local_ready and not options.windows_local_setup
    assert options.supported == [WorkspaceMode.in_place]
    assert options.default == WorkspaceMode.in_place
    assert not service.workspace_mode_options(project_id, "another-machine", path).windows_local_ready
    assert not (folder / ".git").exists()
    assert not service.list_sessions().items
    folder.rename(tmp_path / "old")
    folder.mkdir()
    assert service.workspace_mode_options(project_id, None, path).windows_local_setup


def test_windows_parent_grants_are_shared_and_released_after_failure(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from cowork.coding import windows_ancestors as acl

    calls = []

    @contextmanager
    def grant(path):
        calls.append(("grant", path))
        try:
            yield
        finally:
            calls.append(("restore", path))

    monkeypatch.setattr(acl, "_grant", grant)
    with pytest.raises(RuntimeError, match="cancel"):
        with acl._shared(tmp_path):
            with acl._shared(tmp_path):
                assert calls == [("grant", tmp_path)]
            assert calls == [("grant", tmp_path)]
            raise RuntimeError("cancel")
    assert calls == [("grant", tmp_path), ("restore", tmp_path)]


def test_windows_local_consent_survives_restart_and_not_a_replaced_folder(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cowork.coding import windows_local

    monkeypatch.setattr(windows_local, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(windows_local, "_setup", lambda root: None)
    root, folder = tmp_path / "root", tmp_path / "project"
    folder.mkdir()
    windows_local.WindowsLocal(root).enable(folder)
    restarted = windows_local.WindowsLocal(root)
    assert restarted.has_consent(folder)
    monkeypatch.setattr(restarted, "status", lambda: "ready")
    assert restarted.configured(folder)
    identity = windows_local.folder_key(folder, root)[1:]
    folder.rename(tmp_path / "old")
    folder.mkdir()
    assert not restarted.configured(folder)
    with pytest.raises(ValueError, match="folder has changed"):
        restarted.enable(folder, expected_identity=identity)


def test_a_refused_restore_moves_its_journal_aside_and_does_not_block_later_grants(tmp_path, monkeypatch):
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace
    from cowork.coding import windows_ancestors as acl

    sid, other = "S-1-5-21-sandbox", "S-1-5-21-user"
    win = SimpleNamespace(ACCESS_ALLOWED_ACE_TYPE=0, LookupAccountName=lambda *_: (sid,))
    monkeypatch.setitem(sys.modules, "win32security", win)
    monkeypatch.setitem(sys.modules, "ntsecuritycon", SimpleNamespace(FILE_READ_ATTRIBUTES=0x80))
    monkeypatch.setenv("COMPUTERNAME", "PC")
    record = tmp_path / "lease.json"
    record.write_text(json.dumps({"path": str(tmp_path), "identity": acl._identity(tmp_path), "before": "x"}))

    @contextmanager
    def exclusive(path):
        yield record

    # Someone else's rule now sits beside ours, so restoring would overwrite it.
    state = ("owner", 0, [((0, 0), 0x80, sid), ((0, 0), 0x1F01FF, other)])
    monkeypatch.setattr(acl, "_exclusive", exclusive)
    monkeypatch.setattr(acl, "_state", lambda path: state)
    monkeypatch.setattr(acl, "_replace", lambda *_: pytest.fail("must not rewrite the ACL"))
    with acl._grant(tmp_path):
        pass
    assert not record.exists() and record.with_suffix(".refused").exists()
    with acl._grant(tmp_path):
        pass


@pytest.mark.parametrize("rules", [
    [(0, 0x1F01FF)], [(3, 0x1F01FF)], [(0x10, 0x80)], [(0x0B, 0x80)],
    [(0, 0x80), (0, 0x80)], [(0, 0x80), (0, 0x1F01FF)],
])
def test_windows_local_rejects_custom_sandbox_rules(tmp_path, monkeypatch, rules):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from cowork.coding import windows_ancestors as acl

    sid = "offline"
    win = SimpleNamespace(ACCESS_ALLOWED_ACE_TYPE=0, LookupAccountName=lambda *_: (sid,))
    monkeypatch.setitem(sys.modules, "win32security", win)
    monkeypatch.setitem(sys.modules, "ntsecuritycon", SimpleNamespace(FILE_READ_ATTRIBUTES=0x80))
    monkeypatch.setenv("COMPUTERNAME", "PC")
    monkeypatch.setattr(acl, "_exclusive", lambda path: nullcontext(tmp_path / "lease.json"))
    entries = [((0, flags), mask, sid) for flags, mask in rules]
    monkeypatch.setattr(acl, "_state", lambda path: ("owner", 0, entries))
    monkeypatch.setattr(acl, "_replace", lambda *_: pytest.fail("must not change existing rules"))
    with pytest.raises(RuntimeError, match="custom Windows sandbox rule"):
        with acl._grant(tmp_path):
            pytest.fail("must not borrow custom rules")


@pytest.mark.parametrize("status", ["notConfigured", "updateRequired", "error"])
def test_windows_local_reoffers_setup_when_provisioning_is_lost(tmp_path, monkeypatch, status):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from cowork.coding import service as service_module, windows_local, workspace, workspace_mode

    for module in (service_module, windows_local, workspace_mode):
        monkeypatch.setattr(module, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(workspace, "_git_executable", lambda: str(tmp_path / "missing-git"))
    folder = tmp_path / "project"
    folder.mkdir()
    service = service_with(tmp_path, FakeEngine())
    root = service.workspaces.root
    setup = []
    monkeypatch.setattr(windows_local, "_setup", lambda root: setup.append(root))
    windows_local.WindowsLocal(root).enable(folder)
    service.session_factory.windows_local = windows_local.WindowsLocal(root)

    def probe(root, *, timeout):
        if status == "error":
            raise OSError("sandbox unavailable")
        return nullcontext((status, None))

    monkeypatch.setattr(windows_local, "_client", probe)
    monkeypatch.setattr(windows_local, "_readiness", lambda client: client)
    options = service.workspace_mode_options(None, None, str(folder))
    assert options.windows_local_setup and not options.windows_local_ready
    assert not options.supported and setup == [root]
    status = "ready"
    repaired = service.setup_windows_local(str(folder), None)
    assert setup == [root, root]
    assert repaired.windows_local_ready and repaired.supported == [WorkspaceMode.in_place]
    assert not repaired.windows_local_setup



def test_windows_local_repairs_existing_session_without_opening_runtime(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cowork.coding import windows_local

    monkeypatch.setattr(windows_local, "sys", SimpleNamespace(platform="win32"))
    service = service_with(tmp_path, FakeEngine())
    folder = tmp_path / "project"
    folder.mkdir()
    local = service.session_factory.windows_local
    session = SimpleNamespace(
        workspace_path=str(folder), windows_local_identity=windows_local.folder_key(folder, local.root)[1:],
        task_capabilities=SimpleNamespace(platform_settings=True),
    )
    monkeypatch.setattr(service, "_prepared_session", lambda sid: session)
    monkeypatch.setattr(service, "_is_remote", lambda session: False)
    monkeypatch.setattr(service.runtimes, "open", lambda *_: pytest.fail("cannot open a broken runtime"))
    monkeypatch.setattr(local, "status", lambda: "notConfigured")
    calls = []
    monkeypatch.setattr(windows_local, "_setup", lambda root: calls.append(root))
    assert service.platform_status("task", CREDS).windows_sandbox == "notConfigured"
    assert not calls
    assert service.setup_windows_sandbox("task", CREDS).windows_sandbox == "ready"
    assert calls == [local.root] and local.has_consent(folder)
    folder.rename(tmp_path / "old")
    folder.mkdir()
    with pytest.raises(ValueError, match="folder has changed"):
        service.setup_windows_sandbox("task", CREDS)
    assert calls == [local.root]


@pytest.fixture
def windows_local_task(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cowork.coding import windows_local, workspace_mode

    for module in (windows_local, workspace_mode):
        monkeypatch.setattr(module, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(windows_local, "_setup", lambda root: None)
    monkeypatch.setattr(windows_local.WindowsLocal, "status", lambda self: "ready")
    engine = FakeEngine()
    engine.id = "codex"
    service = service_with(tmp_path, engine)
    folder = tmp_path / "project"
    folder.mkdir()
    service.session_factory.windows_local.enable(folder)
    return service, folder


def test_windows_local_failed_consent_save_never_enables_folder(windows_local_task, monkeypatch):
    import os

    service, folder = windows_local_task
    local = service.session_factory.windows_local
    other = folder.parent / "other"
    other.mkdir()

    def denied(*args):
        raise PermissionError("cannot save")

    monkeypatch.setattr(os, "replace", denied)
    with pytest.raises((PermissionError, RuntimeError), match="save"):
        local.enable(other)
    assert not local.has_consent(other)
    assert local.has_consent(folder)


def test_windows_local_rejects_inherited_full_access_before_preparing(windows_local_task):
    service, folder = windows_local_task
    project = service.projects.create(ProjectCreateRequest(
        name="Local", folders=[ProjectFolder(id="app", name="App", path=str(folder))],
        default_engine_id="codex", default_model="fake-model", permission_mode="full_access",
    ))
    with pytest.raises(ValueError, match="Windows Local"):
        service.session_factory.begin(SessionCreateRequest(
            project_id=project.id, prompt="Build", workspace_mode="in_place",
        ), CREDS, "codex", "fake-model")
    assert not service.list_sessions().items


def test_windows_local_cannot_switch_to_reapproved_replacement_during_preparation(windows_local_task):
    service, folder = windows_local_task
    factory = service.session_factory
    pending = factory.begin(SessionCreateRequest(
        path=str(folder), prompt="Build", workspace_mode="in_place",
    ), CREDS, "codex", "fake-model")
    folder.rename(folder.parent / "original")
    folder.mkdir()
    factory.windows_local.enable(folder)
    with pytest.raises(ValueError, match="folder changed"):
        factory.complete(pending, lambda: False, deleted=lambda: False)


def test_a_windows_local_task_shows_web_search_off(windows_local_task):
    service, folder = windows_local_task
    created = service.create_session(
        SessionCreateRequest(path=str(folder), prompt="Build", workspace_mode="in_place"), CREDS, "codex", "fake-model",
    )
    assert created.windows_local_identity is not None and not created.web_search
    assert not wait_for_workspace(service, created.id).web_search
    with pytest.raises(ValueError, match="Web search is unavailable"):
        service.update_session_config(created.id, SessionUpdateRequest(web_search=True, network_access=False))
    assert not service.get_session(created.id).web_search


def test_windows_local_rechecks_identity_after_pinning_before_any_grant(windows_local_task, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from cowork.coding import windows_ancestors, windows_local
    from cowork.coding.contracts import PermissionMode

    service, folder = windows_local_task
    session = SimpleNamespace(
        workspace_path=str(folder), windows_local_identity=windows_local.folder_key(folder, service.root)[1:],
        workspace_mode=WorkspaceMode.in_place, permission_mode=PermissionMode.workspace, engine_id="codex",
        network_access=False, additional_dirs=[], factory_owned=False,
    )

    @contextmanager
    def pin(path):
        path.rename(path.parent / "original")
        path.mkdir()
        yield

    monkeypatch.setattr(windows_ancestors, "_pin", pin)
    monkeypatch.setattr(windows_ancestors, "_parents", lambda path: [path.parent])
    monkeypatch.setattr(windows_ancestors, "_grant", lambda path: pytest.fail("granted a replacement folder"))
    with pytest.raises(RuntimeError, match="folder.*changed"):
        with service.runtimes.turn_access(session):
            pytest.fail("opened a replacement folder")


def test_a_factory_agent_works_in_its_own_folders_without_windows_local(windows_local_task, monkeypatch):
    """Factory prepares a Factory agent's folders itself and starts it in place
    there, so its runtime needs no Windows Local identity, while a Code task in
    place on Windows still does."""
    from types import SimpleNamespace
    from cowork.coding import windows_ancestors
    from cowork.coding.contracts import PermissionMode

    service, folder = windows_local_task
    monkeypatch.setattr(windows_ancestors, "_grant", lambda path: pytest.fail("granted a Factory agent's folder"))
    task = dict(
        workspace_path=str(folder), windows_local_identity=None, workspace_mode=WorkspaceMode.in_place,
        permission_mode=PermissionMode.workspace, engine_id="codex", network_access=False, additional_dirs=[],
    )
    with service.runtimes.turn_access(SimpleNamespace(**task, factory_owned=True)):
        pass
    with pytest.raises(RuntimeError, match="verified folder"):
        with service.runtimes.turn_access(SimpleNamespace(**task, factory_owned=False)):
            pytest.fail("opened an unverified folder")
