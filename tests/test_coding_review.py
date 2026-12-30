"""Review invariants shared across desktop platforms."""

from pathlib import Path

import pytest

from tests.support.coding.service_fakes import CREDS, FakeEngine, git, repository, service_with, wait_for_status

from cowork.coding.contracts import SessionCreateRequest, SessionStatus, WorkspaceMode
from cowork.coding.workspace import WorkspaceError, WorkspaceManager


def test_review_versions_guard_the_file_and_standalone_handoff(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    service = service_with(tmp_path, FakeEngine())
    task = wait_for_status(
        service,
        service.create_session(SessionCreateRequest(path=str(repo), prompt="Isolated", workspace_mode=WorkspaceMode.worktree), CREDS, "fake", "fake-model").id,
        SessionStatus.completed,
    )
    file = Path(task.workspace_path) / "README.md"
    file.write_text("reviewed\n")
    row, = service.diff(task.id)
    assert row.review_version
    file.write_text("changed outside review\n")
    with pytest.raises(RuntimeError, match="changed since review"):
        service.review_file_action(task.id, row.folder_id, row.path, "discard", row.review_version)
    with pytest.raises(RuntimeError, match="changed since review"):
        service.apply_to_source(task.id, {row.folder_id or "": row.review_version})
    assert file.read_text() == "changed outside review\n"
    latest, = service.diff(task.id)
    service.apply_to_source(task.id, {latest.folder_id or "": latest.review_version})
    assert (repo / "README.md").read_text() == "changed outside review\n"


def test_review_detects_index_only_changes_and_reuses_status(tmp_path: Path) -> None:
    from unittest.mock import patch

    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    base = manager.git.run(repo, "rev-parse", "HEAD").stdout.strip()
    file = repo / "README.md"
    file.write_text("first index\n")
    git(repo, "add", ".")
    first = manager.git.run(repo, "rev-parse", ":README.md").stdout.strip()
    file.write_text("second index\n")
    git(repo, "add", ".")
    file.write_text("working\n")
    with patch.object(type(manager.git), "run", autospec=True, side_effect=type(manager.git).run) as run:
        row, = manager.diff(str(repo), base)
        commands = [call.args[2:] for call in run.call_args_list]
        assert sum(args[0] == "status" for args in commands) == 2
        # Git LFS discovery legitimately uses ls-files --cached. The extra
        # index diff is the redundant read that porcelain v2 replaces.
        assert not any(args[0] == "diff" and "--cached" in args for args in commands)
    # Change only the staged blob while leaving both the worktree stat and XY codes intact.
    git(repo, "update-index", "--cacheinfo", "100644", first, "README.md")
    with pytest.raises(WorkspaceError, match="changed since review"):
        manager.check_review(repo, base, row.review_version)


def test_review_detects_an_edit_beyond_the_preview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    base = manager.git.run(repo, "rev-parse", "HEAD").stdout.strip()
    monkeypatch.setattr("cowork.coding.workspace.MAX_DIFF_FILES", 1)
    (repo / "a.txt").write_text("visible")
    (repo / "z.txt").write_text("omitted")
    row, notice = manager.diff(str(repo), base)
    assert notice.status == "…"
    (repo / "z.txt").write_text("new content")
    with pytest.raises(WorkspaceError, match="changed since review"):
        manager.check_review(repo, base, row.review_version)


@pytest.mark.parametrize("versioned", [True, False])
def test_review_protects_ignored_replacement_at_rename_source(tmp_path: Path, versioned: bool) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    base = manager.git.run(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / ".git" / "info" / "exclude").write_text("README.md\n")
    git(repo, "mv", "README.md", "notes.md")
    row, = manager.diff(str(repo), base)
    source = repo / "README.md"
    source.write_text("external edit\n")
    index = manager.git.run(repo, "write-tree").stdout
    with pytest.raises(WorkspaceError, match="changed since review|original rename path"):
        manager.review_file_action(
            str(repo), row.path, "discard", base_revision=base,
            expected_version=row.review_version if versioned else None,
        )
    latest, = manager.diff(str(repo), base)
    assert latest.review_version != row.review_version
    with pytest.raises(WorkspaceError, match="original rename path"):
        manager.review_file_action(str(repo), row.path, "discard", base_revision=base, expected_version=latest.review_version)
    assert source.read_text() == "external edit\n"
    assert (repo / "notes.md").read_text() == "base\n"
    assert manager.git.run(repo, "write-tree").stdout == index


@pytest.mark.parametrize("action", ["stage", "unstage", "discard"])
def test_review_refuses_recursive_directory_actions(tmp_path: Path, action: str) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    base = manager.git.run(repo, "rev-parse", "HEAD").stdout.strip()
    folder = repo / "README.md"
    folder.unlink()
    folder.mkdir()
    for child in ("a", "b"):
        (folder / child).write_text(child)
    if action == "unstage":
        git(repo, "add", ".")
    row = next(item for item in manager.diff(str(repo), base) if item.path == folder.name)
    index = manager.git.run(repo, "write-tree").stdout
    with pytest.raises(WorkspaceError, match="directory"):
        manager.review_file_action(str(repo), row.path, action, base_revision=base, expected_version=row.review_version)
    assert manager.git.run(repo, "write-tree").stdout == index
    assert [(folder / child).read_text() for child in ("a", "b")] == ["a", "b"]


@pytest.mark.parametrize("versioned", [True, False])
def test_review_rename_ignores_disabled_status_renames(tmp_path: Path, versioned: bool) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    base = manager.git.run(repo, "rev-parse", "HEAD").stdout.strip()
    git(repo, "config", "status.renames", "false")
    git(repo, "mv", "README.md", "notes.md")
    row, = manager.diff(str(repo), base)
    assert row.path == "notes.md" and row.staged
    manager.review_file_action(
        str(repo), row.path, "unstage", base_revision=base,
        expected_version=row.review_version if versioned else None,
    )
    assert not manager.git.run(repo, "diff", "--cached", "--name-only").stdout
    assert (repo / "notes.md").read_text() == "base\n"
