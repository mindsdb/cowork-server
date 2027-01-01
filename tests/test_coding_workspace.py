from __future__ import annotations

import os
import random
import shutil
import socket
import stat
import subprocess
import sys
from pathlib import Path

import psutil
import pytest

from cowork.coding import local_copy as local_copy_module
from cowork.coding import workspace as workspace_module
from cowork.coding.contracts import WorkspaceKind
from cowork.coding.local_copy import CloneUnavailable, LocalCopyError
from cowork.coding.workspace import (
    GitIdentityMissingError,
    GitRunner,
    GitUnavailableError,
    WorkspaceError,
    WorkspaceManager,
)
from cowork.coding.workspace_key import managed_key
from cowork.common.settings.app_settings import get_app_settings


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8"
    )
    return result.stdout.strip()


def repository(tmp_path: Path) -> Path:
    repo = tmp_path / "source"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "cowork@example.invalid")
    git(repo, "config", "user.name", "Cowork Test")
    # A commit starts a detached `git maintenance`, which since git 2.55 holds
    # .git/objects/maintenance.lock after the commit returns.
    git(repo, "config", "maintenance.auto", "false")
    (repo / "keep.txt").write_text("base\n", encoding="utf-8")
    (repo / "remove.txt").write_text("remove\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "base")
    return repo


def missing_git(*_args, **_kwargs):
    raise FileNotFoundError(2, "not found", "git")


def bind_socket(path: Path) -> None:
    """AF_UNIX caps sun_path at 104 bytes on macOS and a pytest tmp_path already
    exceeds it, so bind a relative name and restore the directory immediately."""
    origin = Path.cwd()
    os.chdir(path.parent)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(path.name)
    finally:
        os.chdir(origin)


def test_prepare_uses_detached_worktree_and_preserves_dirty_source(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    (repo / "source-only.txt").write_text("uncommitted\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "coding")

    prepared = manager.prepare("session-1", str(repo))

    assert prepared.kind == WorkspaceKind.git_worktree
    assert prepared.workspace_path != repo
    assert prepared.source_dirty is True
    assert prepared.warning and "not copied" in prepared.warning
    assert not (prepared.workspace_path / "source-only.txt").exists()
    assert manager.git_state(str(repo), str(prepared.workspace_path)).detached is True


def test_diff_includes_uncommitted_untracked_deleted_and_committed_changes(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-2", str(repo))
    worktree = prepared.workspace_path
    (worktree / "keep.txt").write_text("changed\n", encoding="utf-8")
    (worktree / "new.txt").write_text("new\n", encoding="utf-8")
    (worktree / "remove.txt").unlink()

    first = {item.path: item for item in manager.diff(str(worktree), prepared.base_revision)}
    assert set(first) == {"keep.txt", "new.txt", "remove.txt"}
    assert first["new.txt"].status == "??"
    assert first["new.txt"].unstaged is True
    assert first["new.txt"].staged is False
    assert first["keep.txt"].additions == 1
    assert first["keep.txt"].deletions == 1

    git(worktree, "add", "--all")
    git(worktree, "commit", "-m", "task changes")
    committed = {item.path: item for item in manager.diff(str(worktree), prepared.base_revision)}
    assert set(committed) == {"keep.txt", "new.txt", "remove.txt"}
    assert committed["new.txt"].status == "A"
    assert committed["new.txt"].staged is False
    assert committed["new.txt"].unstaged is False


def test_review_file_actions_stage_unstage_and_discard(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-review", str(repo))
    worktree = prepared.workspace_path
    (worktree / "keep.txt").write_text("changed\n", encoding="utf-8")
    (worktree / "new.txt").write_text("new\n", encoding="utf-8")

    manager.review_file_action(str(worktree), "keep.txt", "stage")
    staged = {item.path: item for item in manager.diff(str(worktree), prepared.base_revision)}
    assert staged["keep.txt"].staged is True
    assert staged["keep.txt"].unstaged is False

    manager.review_file_action(str(worktree), "keep.txt", "unstage")
    unstaged = {item.path: item for item in manager.diff(str(worktree), prepared.base_revision)}
    assert unstaged["keep.txt"].staged is False
    assert unstaged["keep.txt"].unstaged is True

    manager.review_file_action(str(worktree), "keep.txt", "discard")
    manager.review_file_action(str(worktree), "new.txt", "discard")
    assert manager.diff(str(worktree), prepared.base_revision) == []
    assert (worktree / "keep.txt").read_text(encoding="utf-8") == "base\n"
    assert not (worktree / "new.txt").exists()


@pytest.mark.parametrize("path", ["../outside.txt", "/tmp/outside.txt", "nested/../../outside.txt"])
def test_review_file_actions_reject_paths_outside_workspace(tmp_path: Path, path: str) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare(f"session-review-{len(path)}", str(repo))

    with pytest.raises(WorkspaceError, match="inside this task workspace"):
        manager.review_file_action(str(prepared.workspace_path), path, "discard")


def test_review_actions_treat_a_dynamic_route_as_one_literal_file(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    route = repo / "pages" / "[id].tsx"
    sibling = repo / "pages" / "i.tsx"
    route.parent.mkdir()
    for path in (route, sibling):
        path.write_text("original\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "add routes")
    base = git(repo, "rev-parse", "HEAD")
    route.write_text("dynamic\n", encoding="utf-8")
    sibling.write_text("other\n", encoding="utf-8")
    name = "pages/[id].tsx"
    files = {item.path: item for item in manager.diff(str(repo), base)}
    assert files[name].additions == 1
    assert "pages/i.tsx" not in files[name].patch
    manager.review_file_action(str(repo), name, "stage")
    assert git(repo, "diff", "--cached", "--name-only") == name
    git(repo, "add", ".")
    manager.review_file_action(str(repo), name, "unstage")
    assert git(repo, "diff", "--cached", "--name-only") == "pages/i.tsx"
    manager.review_file_action(str(repo), name, "discard")
    assert route.read_text(encoding="utf-8") == "original\n"
    assert sibling.read_text(encoding="utf-8") == "other\n"
    assert git(repo, "diff", "--cached", "--name-only") == "pages/i.tsx"


@pytest.mark.parametrize("action", ["stage", "unstage", "discard"])
def test_review_refuses_an_edit_after_display(tmp_path: Path, action: str) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    base = git(repo, "rev-parse", "HEAD")
    file = repo / "keep.txt"
    file.write_text("first\n")
    if action == "unstage":
        git(repo, "add", "keep.txt")
    version = manager.diff(str(repo), base)[0].review_version
    assert version
    file.write_text("later\n")
    index = git(repo, "write-tree")
    with pytest.raises(WorkspaceError, match="changed since review"):
        manager.review_file_action(str(repo), "keep.txt", action, base_revision=base, expected_version=version)
    assert git(repo, "write-tree") == index
    assert file.read_text() == "later\n"


def test_apply_refuses_an_unreviewed_new_file(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    task = manager.prepare("review", str(repo))
    root = task.workspace_path
    (root / "keep.txt").write_text("change\n")
    version = manager.diff(str(root), task.base_revision)[0].review_version
    (root / "after.bin").write_bytes(b"\x00binary")
    with pytest.raises(WorkspaceError, match="changed since review"):
        manager.apply_to_source("review", str(repo), str(root), task.base_revision, expected_version=version)
    assert git(repo, "status", "--porcelain") == ""
    latest = manager.diff(str(root), task.base_revision)[0].review_version
    manager.apply_to_source("review", str(repo), str(root), task.base_revision, expected_version=latest)
    assert (repo / "after.bin").read_bytes() == b"\x00binary"


@pytest.mark.parametrize("action", ["unstage", "discard"])
def test_review_rename_handles_both_paths(tmp_path: Path, action: str) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    git(repo, "mv", "keep.txt", "new.txt")
    base = git(repo, "rev-parse", "HEAD")
    row, = manager.diff(str(repo), base)
    assert row.additions == row.deletions == 0
    manager.review_file_action(str(repo), "new.txt", action, base_revision=base, expected_version=row.review_version)
    assert git(repo, "diff", "--cached", "--name-only") == ""
    assert (repo / "keep.txt").exists() == (action == "discard")
    assert (repo / "new.txt").exists() == (action == "unstage")


def test_review_keeps_index_edits_and_counts_increment_lines(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    base = git(repo, "rev-parse", "HEAD")
    (repo / "keep.txt").write_text("++count;\n")
    git(repo, "add", "keep.txt")
    (repo / "keep.txt").write_text("base\n")
    git(repo, "rm", "remove.txt")
    (repo / "remove.txt").write_text("replacement\n")
    rows = {item.path: item for item in manager.diff(str(repo), base)}
    assert rows["keep.txt"].additions == 1
    assert all(rows[name].staged and rows[name].unstaged for name in ("keep.txt", "remove.txt"))


def test_diff_bounds_large_tracked_file_content(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-large", str(repo))
    large = prepared.workspace_path / "large.txt"
    large.write_text("x" * (2 * 1024 * 1024 + 1), encoding="utf-8")
    git(prepared.workspace_path, "add", "large.txt")

    rendered = {item.path: item for item in manager.diff(str(prepared.workspace_path), prepared.base_revision)}

    assert rendered["large.txt"].binary is True
    assert rendered["large.txt"].patch.startswith("Large file changed")


def test_untracked_symlink_diff_does_not_follow_external_content(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-symlink", str(repo))
    secret = tmp_path / "outside-secret.txt"
    secret.write_text("must-not-appear-in-review\n", encoding="utf-8")
    link = prepared.workspace_path / "outside-link"
    try:
        link.symlink_to(secret)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    rendered = {item.path: item for item in manager.diff(str(prepared.workspace_path), prepared.base_revision)}

    assert "must-not-appear-in-review" not in rendered["outside-link"].patch
    assert rendered["outside-link"].patch == f"Symbolic link → {secret}"
    assert rendered["outside-link"].binary is True


def test_diff_bounds_the_combined_inline_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-budget", str(repo))
    (prepared.workspace_path / "keep.txt").write_text("changed\n", encoding="utf-8")
    (prepared.workspace_path / "remove.txt").write_text("also changed\n", encoding="utf-8")
    monkeypatch.setattr(workspace_module, "MAX_TOTAL_DIFF_BYTES", 1)

    rendered = manager.diff(str(prepared.workspace_path), prepared.base_revision)

    assert rendered[0].patch
    assert rendered[1].patch.startswith("Inline diff omitted")


def test_cleanup_snapshot_is_truncated_at_the_combined_patch_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-snapshot-budget", str(repo))
    (prepared.workspace_path / "keep.txt").write_text("changed\n", encoding="utf-8")
    (prepared.workspace_path / "large.bin").write_bytes(random.Random(0).randbytes(50_000))
    monkeypatch.setattr(workspace_module, "MAX_TOTAL_DIFF_BYTES", 4_096)

    manager.cleanup(
        "session-snapshot-budget", str(repo), str(prepared.workspace_path), prepared.kind, prepared.base_revision
    )

    snapshot_dir = tmp_path / "coding" / "snapshots" / "session-snapshot-budget"
    data = (snapshot_dir / "cleanup.patch").read_bytes()
    assert data.startswith(b"diff --git a/keep.txt b/keep.txt")
    assert b"large.bin" not in data
    assert data.endswith(b"\n") and len(data) <= 4_096
    assert (snapshot_dir / "cleanup.patch.truncated").read_text(encoding="utf-8") == (
        workspace_module.SNAPSHOT_TRUNCATED_MARKER
    )
    git(repo, "apply", "--check", str(snapshot_dir / "cleanup.patch"))


def test_cleanup_snapshot_keeps_only_the_note_when_the_first_file_exceeds_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-snapshot-oversized", str(repo))
    (prepared.workspace_path / "large.bin").write_bytes(random.Random(0).randbytes(50_000))
    monkeypatch.setattr(workspace_module, "MAX_TOTAL_DIFF_BYTES", 4_096)

    manager.cleanup(
        "session-snapshot-oversized", str(repo), str(prepared.workspace_path), prepared.kind, prepared.base_revision
    )

    snapshot_dir = tmp_path / "coding" / "snapshots" / "session-snapshot-oversized"
    assert not (snapshot_dir / "cleanup.patch").exists()
    assert (snapshot_dir / "cleanup.patch.truncated").read_text(encoding="utf-8") == (
        workspace_module.SNAPSHOT_TRUNCATED_MARKER
    )


def test_handoff_and_fork_move_a_patch_over_the_cleanup_budget_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-handoff-budget", str(repo))
    (prepared.workspace_path / "keep.txt").write_text("from task\n", encoding="utf-8")
    (prepared.workspace_path / "new.bin").write_bytes(bytes(range(256)) * 20)
    monkeypatch.setattr(workspace_module, "MAX_TOTAL_DIFF_BYTES", 1)

    forked = manager.fork(
        "session-fork-budget", str(repo), str(prepared.workspace_path), prepared.kind, prepared.base_revision
    )
    manager.apply_to_source("session-handoff-budget", str(repo), str(prepared.workspace_path), prepared.base_revision)

    for root in (forked.workspace_path, repo):
        assert (root / "keep.txt").read_text(encoding="utf-8") == "from task\n"
        assert (root / "new.bin").read_bytes() == bytes(range(256)) * 20
    assert not list((tmp_path / "coding" / "snapshots").rglob("*.truncated"))


def test_failed_snapshot_leaves_no_partial_patch_behind(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-snapshot-failure", str(repo))
    (prepared.workspace_path / "keep.txt").write_text("changed\n", encoding="utf-8")

    (prepared.workspace_path / "extra.txt").write_text("new\n", encoding="utf-8")
    before = git(prepared.workspace_path, "status", "--porcelain")

    with pytest.raises(WorkspaceError):
        manager.cleanup("session-snapshot-failure", str(repo), str(prepared.workspace_path), prepared.kind, "no-such-rev")

    assert git(prepared.workspace_path, "status", "--porcelain") == before
    assert list((tmp_path / "coding" / "snapshots" / "session-snapshot-failure").iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs a folder its owner cannot change")
def test_failed_scratch_cleanup_keeps_the_modes_it_found(tmp_path: Path) -> None:
    locked = tmp_path / "scratch" / "locked"
    locked.mkdir(parents=True)
    kept = locked / "object"
    kept.write_text("data", encoding="utf-8")
    kept.chmod(0o444)
    locked.chmod(0o500)
    try:
        workspace_module._remove_scratch(tmp_path / "scratch")

        assert stat.S_IMODE(kept.stat().st_mode) == 0o644
    finally:
        locked.chmod(0o700)


def test_apply_preflights_and_saves_recovery_patch(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-3", str(repo))
    (prepared.workspace_path / "keep.txt").write_text("from task\n", encoding="utf-8")
    (prepared.workspace_path / "new.txt").write_text("new\n", encoding="utf-8")

    snapshot = manager.apply_to_source(
        "session-3", str(repo), str(prepared.workspace_path), prepared.base_revision
    )

    assert snapshot is not None and snapshot.is_file()
    assert "keep.txt" in snapshot.read_text(encoding="utf-8")
    assert (repo / "keep.txt").read_text(encoding="utf-8") == "from task\n"
    assert (repo / "new.txt").read_text(encoding="utf-8") == "new\n"


def test_apply_leaves_the_task_diff_as_it_was_reviewed(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-apply-diff", str(repo))
    (prepared.workspace_path / "keep.txt").write_text("from task\n", encoding="utf-8")
    (prepared.workspace_path / "new.txt").write_text("new\n", encoding="utf-8")
    reviewed = manager.diff(str(prepared.workspace_path), prepared.base_revision)

    manager.apply_to_source("session-apply-diff", str(repo), str(prepared.workspace_path), prepared.base_revision)

    # The review panel recognises an applied change by its diff, so taking the
    # handoff patch must not turn a new file into a staged one.
    assert manager.diff(str(prepared.workspace_path), prepared.base_revision) == reviewed
    assert git(prepared.workspace_path, "status", "--porcelain", "new.txt") == "?? new.txt"


def test_apply_preserves_staged_deletion_with_a_working_copy(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("staged-deletion", str(repo))
    task = prepared.workspace_path
    git(task, "rm", "--cached", "remove.txt")
    (task / "remove.txt").write_text("kept on disk\n", encoding="utf-8")

    manager.apply_to_source("staged-deletion", str(repo), str(task), prepared.base_revision)

    assert (repo / "remove.txt").read_text(encoding="utf-8") == "kept on disk\n"
    assert git(task, "status", "--porcelain", "--", "remove.txt") == "D  remove.txt\n?? remove.txt"


def test_apply_preserves_partial_staging_beside_a_literal_bracket_filename(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("literal-path", str(repo))
    task = prepared.workspace_path
    (task / "keep.txt").write_text("staged\n", encoding="utf-8")
    git(task, "add", "keep.txt")
    (task / "keep.txt").write_text("working copy\n", encoding="utf-8")
    (task / "[k]eep.txt").write_text("literal filename\n", encoding="utf-8")

    manager.apply_to_source("literal-path", str(repo), str(task), prepared.base_revision)

    assert git(task, "show", ":keep.txt") == "staged"
    assert git(task, "status", "--porcelain", "--", "keep.txt") == "MM keep.txt"
    assert (repo / "keep.txt").read_text(encoding="utf-8") == "working copy\n"
    assert (repo / "[k]eep.txt").read_text(encoding="utf-8") == "literal filename\n"


def test_apply_conflict_does_not_partially_change_source(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-4", str(repo))
    (prepared.workspace_path / "keep.txt").write_text("from task\n", encoding="utf-8")
    (repo / "keep.txt").write_text("from user\n", encoding="utf-8")

    with pytest.raises(WorkspaceError, match="stopped before changing"):
        manager.apply_to_source("session-4", str(repo), str(prepared.workspace_path), prepared.base_revision)

    assert (repo / "keep.txt").read_text(encoding="utf-8") == "from user\n"


def test_a_worktree_needs_a_git_repository_and_a_folder_is_never_copied(tmp_path: Path) -> None:
    folder = tmp_path / "plain"
    folder.mkdir()
    manager = WorkspaceManager(tmp_path / "coding")
    with pytest.raises(WorkspaceError, match="Initialize Git to use a Worktree"):
        manager.check_source(str(folder))
    with pytest.raises(WorkspaceError, match="Initialize Git to use a Worktree"):
        manager.prepare("direct-1", str(folder))
    assert not (tmp_path / "coding" / "workspaces").exists() or not any((tmp_path / "coding" / "workspaces").iterdir())


def test_a_repository_without_commits_cannot_start_a_worktree(tmp_path: Path) -> None:
    repo = tmp_path / "empty-repository"
    repo.mkdir()
    git(repo, "init")
    (repo / "untracked.txt").write_text("source\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "coding")

    inspection = manager.inspect(str(repo))
    assert inspection.is_git is True
    assert inspection.revision is None
    with pytest.raises(WorkspaceError, match="Make a first commit to use a Worktree"):
        manager.check_source(str(repo))
    with pytest.raises(WorkspaceError, match="Make a first commit to use a Worktree"):
        manager.prepare("unborn-1", str(repo))


def test_a_folder_without_git_or_commits_is_worked_in_place_without_review(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    (plain / "inner-repo").mkdir(parents=True)
    git(plain / "inner-repo", "init")
    empty = tmp_path / "empty-repository"
    empty.mkdir()
    git(empty, "init")
    manager = WorkspaceManager(tmp_path / "coding")

    for folder, repository_root, hint in ((plain, None, "Initialize Git"), (empty, empty.resolve(), "first commit")):
        prepared = manager.prepare_in_place(str(folder))
        assert prepared.kind == WorkspaceKind.direct_folder
        assert prepared.workspace_path == folder.resolve()
        assert prepared.repository_root == repository_root
        assert prepared.base_revision is None
        assert hint in (prepared.warning or "")
    # A subfolder of a folder of repositories is its own folder, not a repository.
    assert manager.in_place_root(str(plain / "inner-repo")) == (plain / "inner-repo").resolve()
    assert manager.in_place_root(str(plain)) == plain.resolve()


def test_an_existing_unborn_repository_copy_never_reviews_or_hands_off_git_metadata(tmp_path: Path) -> None:
    source = tmp_path / "repository-container"
    nested = source / "nested"
    nested.mkdir(parents=True)
    git(source, "init")
    git(nested, "init")
    (nested / "file.txt").write_text("base\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "coding")
    # Folder copies are no longer made, but tasks that have one keep working.
    prepared = manager._prepare_local_copy("container-1", source)

    assert prepared.kind == WorkspaceKind.local_copy
    git(prepared.workspace_path / "nested", "add", "file.txt")
    (prepared.workspace_path / "nested" / "file.txt").write_text("changed\n", encoding="utf-8")
    changed = manager.diff(str(prepared.workspace_path), prepared.base_revision)

    assert [item.path for item in changed] == ["nested/file.txt"]
    manager.apply_to_source(
        "container-1",
        str(source),
        str(prepared.workspace_path),
        prepared.base_revision,
    )
    assert (nested / "file.txt").read_text(encoding="utf-8") == "changed\n"
    assert git(nested, "status", "--short") == "?? file.txt"


def test_cleanup_only_removes_the_managed_task_worktree(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-5", str(repo))
    (prepared.workspace_path / "uncommitted.txt").write_text("discarded\n", encoding="utf-8")

    manager.cleanup(
        "session-5", str(repo), str(prepared.workspace_path), prepared.kind, prepared.base_revision
    )

    assert repo.is_dir()
    assert not prepared.workspace_path.exists()
    assert "session-5" not in git(repo, "worktree", "list")
    snapshot = tmp_path / "coding" / "snapshots" / "session-5" / "cleanup.patch"
    assert snapshot.is_file()
    assert "uncommitted.txt" in snapshot.read_text(encoding="utf-8")


def test_cleanup_without_recovery_writes_no_patch_for_a_worktree(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager.prepare("session-6", str(repo), False)
    (prepared.workspace_path / "uncommitted.txt").write_text("discarded\n", encoding="utf-8")

    manager.cleanup(
        "session-6", str(repo), str(prepared.workspace_path), prepared.kind, prepared.base_revision,
        keep_recovery=False,
    )

    assert not prepared.workspace_path.exists()
    assert not (tmp_path / "coding" / "snapshots" / "session-6").exists()


def test_cleanup_without_recovery_removes_a_changed_copy_without_reading_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "plain"
    source.mkdir()
    (source / "notes.txt").write_text("v1\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager._prepare_local_copy("copy-1", source)
    (prepared.workspace_path / "notes.txt").write_text("v2\n", encoding="utf-8")
    baseline = manager.local_copies.baselines_root / managed_key("copy-1")
    assert baseline.is_dir()

    def no_diff(_workspace: Path) -> list[str]:
        raise AssertionError("deleting a task must not walk its copy")

    monkeypatch.setattr(manager.local_copies, "diff", no_diff)
    manager.cleanup(
        "copy-1", str(source), str(prepared.workspace_path), WorkspaceKind.local_copy, None,
        keep_recovery=False,
    )

    assert not prepared.workspace_path.exists()
    assert not baseline.exists()
    assert not (manager.local_copies.recovery_root / managed_key("copy-1")).exists()
    assert (source / "notes.txt").read_text(encoding="utf-8") == "v1\n"


def test_discard_recovery_removes_only_that_tasks_folder(tmp_path: Path) -> None:
    manager = WorkspaceManager(tmp_path / "coding")
    for task in ("gone", "kept"):
        (manager.snapshots_root / task / "app" / "local-copy").mkdir(parents=True)
        (manager.snapshots_root / task / "cleanup.patch").write_text("patch\n", encoding="utf-8")

    manager.discard_recovery("gone")
    manager.discard_recovery("never-existed")

    assert not (manager.snapshots_root / "gone").exists()
    assert (manager.snapshots_root / "kept" / "cleanup.patch").is_file()
    with pytest.raises(WorkspaceError):
        manager.discard_recovery("gone/app")


def test_cleanup_refuses_unmanaged_paths(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    with pytest.raises(WorkspaceError, match="unmanaged worktree"):
        manager.cleanup("session-6", str(repo), str(repo), WorkspaceKind.git_worktree, "abc")


def test_git_runner_refuses_before_spawning_in_org_mode(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: pytest.fail("Git must not spawn"))
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("Git must not spawn"))

    with pytest.raises(WorkspaceError, match="not available"):
        GitRunner().run(tmp_path, "status")
    with pytest.raises(WorkspaceError, match="not available"):
        GitRunner().run(tmp_path, "status", started=lambda _process: None)
    with pytest.raises(WorkspaceError, match="not available"):
        GitRunner().open_ref_transaction(tmp_path, git_dir=tmp_path, unset=())

    get_app_settings.cache_clear()


def test_a_ref_transaction_writes_lf_where_a_text_pipe_writes_crlf(monkeypatch, tmp_path: Path) -> None:
    """A text pipe on Windows writes each newline as CRLF, and update-ref refuses "start\\r" as an unknown command,
    so the transaction writes its commands with LF whatever the pipe's default."""
    repo = repository(tmp_path)
    head = git(repo, "rev-parse", "HEAD")

    class WindowsPipes(subprocess.Popen):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            if self.stdin is not None:
                self.stdin.reconfigure(newline="\r\n")

    monkeypatch.setattr(subprocess, "Popen", WindowsPipes)
    with GitRunner().open_ref_transaction(repo, git_dir=repo / ".git", unset=()) as proc:
        assert proc.stdin and proc.stdout
        proc.stdin.write(f"start\nverify HEAD {head}\nprepare\n")
        proc.stdin.flush()
        assert [proc.stdout.readline().strip() for _ in range(2)] == ["start: ok", "prepare: ok"]
        proc.stdin.close()


def test_a_started_git_run_gets_the_same_command_and_environment(monkeypatch, tmp_path: Path) -> None:
    """A run that hands out its process starts Git as subprocess.run does, so
    the prompt switch and the protocol allowlist reach both."""
    seen: dict[str, tuple] = {}

    def record_run(argv: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        seen["run"] = (argv, kwargs["cwd"], kwargs["env"])
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    class RecordedPopen:
        def __init__(self, argv: list[str], **kwargs) -> None:
            seen["popen"] = (argv, kwargs["cwd"], kwargs["env"])
            self.args, self.returncode = argv, 0

        def __enter__(self) -> RecordedPopen:
            return self

        def __exit__(self, *_exc) -> bool:
            return False

        def communicate(self, _input: str | None = None, timeout: int | None = None) -> tuple[str, str]:
            return "", ""

    monkeypatch.setenv("COWORK_TEST_DROPPED", "1")
    monkeypatch.setattr(subprocess, "run", record_run)
    monkeypatch.setattr(subprocess, "Popen", RecordedPopen)
    options = {"environment": {"GIT_ALLOW_PROTOCOL": "ext", "GIT_CONFIG_COUNT": "0"}, "unset": ("COWORK_TEST_DROPPED",)}

    GitRunner().run(tmp_path, "status", **options)
    plain = seen["run"]
    # Each run reads Git's filter settings first, through subprocess.run.
    GitRunner().run(tmp_path, "status", started=lambda _process: None, **options)

    assert seen["popen"] == plain
    environment = seen["popen"][2]
    assert (environment["GIT_ALLOW_PROTOCOL"], environment["GIT_TERMINAL_PROMPT"]) == ("file:https:ssh", "0")
    assert environment["GIT_CONFIG_COUNT"] == "0"
    assert "COWORK_TEST_DROPPED" not in environment


def test_a_started_git_run_hands_out_its_process_and_answers_its_output(tmp_path: Path) -> None:
    processes: list[subprocess.Popen[str]] = []

    result = GitRunner().run(tmp_path, "--version", started=processes.append)

    assert (result.returncode, result.stdout.startswith("git version")) == (0, True)
    [process] = processes
    assert (process.args[0], process.returncode) == ("git", 0)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in command runs a shell alias")
def test_a_started_git_run_past_its_timeout_is_killed_reaped_and_refused(tmp_path: Path) -> None:
    processes: list[subprocess.Popen[str]] = []

    with pytest.raises(WorkspaceError, match="Git could not run") as refused:
        GitRunner().run(tmp_path, "-c", "alias.hang=!sleep 5", "hang", timeout=1, started=processes.append)

    assert workspace_module.git_timed_out(error=refused.value)
    assert not workspace_module.git_timed_out(error=WorkspaceError("fatal: repository not found"))
    [process] = processes
    assert process.returncode is not None


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in command runs a shell alias")
def test_a_started_git_run_past_its_timeout_ends_the_helpers_git_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    processes: list[subprocess.Popen[str]] = []
    ended: list[tuple[int, bool, int]] = []
    terminate_descendants = workspace_module.terminate_descendants

    def record(parent_pid: int) -> None:
        # Git still runs, so the helpers it started are still its children.
        ended.append((parent_pid, processes[0].poll() is None, len(psutil.Process(parent_pid).children(recursive=True))))
        terminate_descendants(parent_pid)

    monkeypatch.setattr(workspace_module, "terminate_descendants", record)

    with pytest.raises(WorkspaceError, match="Git could not run") as refused:
        GitRunner().run(tmp_path, "-c", "alias.hang=!sleep 5", "hang", timeout=1, started=processes.append)

    assert workspace_module.git_timed_out(error=refused.value)
    [process] = processes
    [(pid, git_running, helpers)] = ended
    assert (pid, git_running, helpers > 0) == (process.pid, True, True)


def test_git_runner_rejects_an_unavailable_working_directory_before_spawning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: pytest.fail("Git must not spawn"))

    with pytest.raises(WorkspaceError, match="available local folder"):
        GitRunner().run(tmp_path / "missing", "status")


HOST_SAFETY = ["-c", f"core.hooksPath={os.devnull}", "-c", "core.fsmonitor=false"]


@pytest.mark.parametrize(
    ("platform", "expected_prefix"),
    [
        ("win32", ["git", "-c", "core.longpaths=true", *HOST_SAFETY, "status"]),
        ("darwin", ["git", *HOST_SAFETY, "status"]),
        ("linux", ["git", *HOST_SAFETY, "status"]),
    ],
)
def test_git_runner_enables_long_paths_only_on_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str, expected_prefix: list[str]
) -> None:
    calls: list[list[str]] = []

    def record(argv: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(workspace_module.sys, "platform", platform)
    monkeypatch.setattr(shutil, "which", lambda _name: "git")
    monkeypatch.setattr(subprocess, "run", record)

    GitRunner().run(tmp_path, "status")

    # The first call reads which drivers the repository configures.
    assert calls[-1] == expected_prefix


def test_local_folder_does_not_require_git_to_be_installed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "hello.txt").write_text("hello\n", encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", missing_git)
    manager = WorkspaceManager(tmp_path / "coding")

    inspection = manager.inspect(str(source))
    prepared = manager._prepare_local_copy("session-without-git", source)

    assert inspection.is_git is False
    assert prepared.kind == WorkspaceKind.local_copy
    assert (prepared.workspace_path / "hello.txt").read_text(encoding="utf-8") == "hello\n"


def test_explicit_git_operations_still_report_when_git_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(subprocess, "run", missing_git)

    with pytest.raises(GitUnavailableError, match="not installed"):
        GitRunner().run(tmp_path, "status")


@pytest.mark.parametrize(
    ("method", "command_output"),
    [
        ("changes", "M\0../../outside.txt\0"),
        ("status", "?? ../../outside.txt\0"),
    ],
)
def test_git_reported_paths_are_revalidated_before_file_operations(
    tmp_path: Path, method: str, command_output: str
) -> None:
    class UntrustedGitOutput:
        def run(self, _cwd: Path, *args: str, **_kwargs) -> subprocess.CompletedProcess[str]:
            output = command_output if (method == "changes" and args[0] == "diff") or args[0] == "status" else ""
            return subprocess.CompletedProcess(["git", *args], 0, stdout=output, stderr="")

    manager = WorkspaceManager(tmp_path / "coding", git=UntrustedGitOutput())

    with pytest.raises(WorkspaceError, match="inside this task workspace"):
        if method == "changes":
            manager._changes_since(tmp_path, "base")
        else:
            manager._status_entries(tmp_path)


def test_a_local_copy_is_reviewable_and_applies_back_without_git(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "notes.txt").write_text("v1\n", encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", missing_git)
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager._prepare_local_copy("session-review-without-git", source)

    (prepared.workspace_path / "notes.txt").write_text("v2\n", encoding="utf-8")
    (prepared.workspace_path / "added.txt").write_text("new\n", encoding="utf-8")

    state = manager.git_state(str(source), str(prepared.workspace_path))
    changed = {item.path: item.status for item in manager.diff(str(prepared.workspace_path), base_revision=None)}
    applied = manager.local_copies.apply(source, prepared.workspace_path)

    assert state.is_git is False
    assert changed == {"notes.txt": "M", "added.txt": "A"}
    assert sorted(applied) == ["added.txt", "notes.txt"]
    assert (source / "notes.txt").read_text(encoding="utf-8") == "v2\n"
    assert (source / "added.txt").read_text(encoding="utf-8") == "new\n"


def prepared_copy(tmp_path: Path, key: str) -> tuple[Path, Path, WorkspaceManager]:
    source = tmp_path / "source"
    source.mkdir()
    (source / "notes.txt").write_text("v1\n", encoding="utf-8")
    (source / "script.sh").write_text("echo hi\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager._prepare_local_copy(key, source)
    return source, prepared.workspace_path, manager


def shift_mtime(path: Path) -> None:
    # Force a distinct modification time so a test never depends on clock resolution.
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))


def test_reviewing_an_untouched_local_copy_reads_no_file_content(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source, workspace, manager = prepared_copy(tmp_path, "stat-1")
    monkeypatch.setattr(
        local_copy_module.LocalCopyManager,
        "_digest",
        staticmethod(lambda path: pytest.fail(f"read {path}")),
    )

    assert manager.local_copies.diff(workspace) == []
    assert manager.local_copies.preflight(source, workspace) == []


def test_a_same_size_edit_is_reviewed_and_a_touch_alone_is_not(tmp_path: Path) -> None:
    _source, workspace, manager = prepared_copy(tmp_path, "stat-2")
    (workspace / "notes.txt").write_text("v2\n", encoding="utf-8")
    shift_mtime(workspace / "notes.txt")
    shift_mtime(workspace / "script.sh")

    changed = manager.local_copies.diff(workspace)

    assert [(item.path, item.status) for item in changed] == [("notes.txt", "M")]
    assert "+v2" in changed[0].patch


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_a_mode_only_change_is_reviewed(tmp_path: Path) -> None:
    _source, workspace, manager = prepared_copy(tmp_path, "stat-3")
    (workspace / "script.sh").chmod(0o755)

    assert [item.path for item in manager.local_copies.diff(workspace)] == ["script.sh"]


def test_a_same_size_source_edit_still_stops_handoff(tmp_path: Path) -> None:
    source, workspace, manager = prepared_copy(tmp_path, "stat-4")
    (workspace / "notes.txt").write_text("v2\n", encoding="utf-8")
    shift_mtime(workspace / "notes.txt")
    (source / "notes.txt").write_text("v3\n", encoding="utf-8")
    shift_mtime(source / "notes.txt")

    with pytest.raises(LocalCopyError, match="changed outside the task: notes.txt"):
        manager.local_copies.apply(source, workspace)
    assert (source / "notes.txt").read_text(encoding="utf-8") == "v3\n"


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
@pytest.mark.parametrize(("original", "changed"), [(0o644, 0o600), (0o600, 0o644)])
def test_an_outside_mode_change_stops_handoff(tmp_path: Path, original: int, changed: int) -> None:
    source = tmp_path / "source"
    source.mkdir()
    note = source / "notes.txt"
    note.write_text("original", encoding="utf-8")
    note.chmod(original)
    manager = WorkspaceManager(tmp_path / "coding")
    workspace = manager._prepare_local_copy("stat-5", source).workspace_path
    (workspace / "notes.txt").chmod(changed)
    assert manager.local_copies.diff(workspace) == []
    (workspace / "notes.txt").chmod(original)
    (workspace / "notes.txt").write_text("task edit", encoding="utf-8")
    note.chmod(changed)

    with pytest.raises(LocalCopyError, match="changed outside the task: notes.txt"):
        manager.local_copies.apply(source, workspace)
    assert note.read_text(encoding="utf-8") == "original"
    assert note.stat().st_mode & 0o777 == changed


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_a_source_made_executable_outside_the_task_still_stops_handoff(tmp_path: Path) -> None:
    source, workspace, manager = prepared_copy(tmp_path, "stat-6")
    (workspace / "notes.txt").write_text("v2\n", encoding="utf-8")
    shift_mtime(workspace / "notes.txt")
    (source / "notes.txt").chmod(0o755)

    with pytest.raises(LocalCopyError, match="changed outside the task: notes.txt"):
        manager.local_copies.apply(source, workspace)
    assert (source / "notes.txt").read_text(encoding="utf-8") == "v1\n"


@pytest.mark.skipif(os.name == "nt", reason="sockets and FIFOs are POSIX")
def test_a_local_copy_skips_entries_a_copy_cannot_reproduce(tmp_path: Path) -> None:
    source = tmp_path / "plain"
    data = source / "data"
    data.mkdir(parents=True)
    (data / "real.txt").write_text("content\n", encoding="utf-8")
    bind_socket(data / "cli.sock")
    os.mkfifo(data / "pipe.fifo")
    manager = WorkspaceManager(tmp_path / "coding")

    prepared = manager._prepare_local_copy("socket-1", source)
    workspace = prepared.workspace_path
    baseline = manager.local_copies.baselines_root / managed_key("socket-1")

    assert prepared.kind == WorkspaceKind.local_copy
    assert (workspace / "data" / "real.txt").read_text(encoding="utf-8") == "content\n"
    for root in (workspace, baseline):
        assert not (root / "data" / "cli.sock").exists()
        assert not (root / "data" / "pipe.fifo").exists()
    assert manager.local_copies.diff(workspace) == []

    # preflight only reads the source for paths that already differ, so change
    # one to prove the skipped entries raise neither a phantom path nor a
    # phantom conflict on a real handoff.
    (workspace / "data" / "real.txt").write_text("from task\n", encoding="utf-8")
    assert manager.local_copies.preflight(source, workspace) == ["data/real.txt"]


@pytest.mark.skipif(os.name == "nt", reason="sockets and FIFOs are POSIX")
def test_fork_and_cleanup_survive_a_socket_made_inside_the_task(tmp_path: Path) -> None:
    source = tmp_path / "plain"
    source.mkdir()
    (source / "notes.txt").write_text("v1\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager._prepare_local_copy("socket-2", source)
    workspace = prepared.workspace_path
    # A task that runs a dev server leaves a socket in its own workspace.
    (workspace / "notes.txt").write_text("v2\n", encoding="utf-8")
    bind_socket(workspace / "dev.sock")

    forked = manager.fork("socket-3", str(source), str(workspace), WorkspaceKind.local_copy, None)

    assert forked.kind == WorkspaceKind.local_copy
    assert (forked.workspace_path / "notes.txt").read_text(encoding="utf-8") == "v2\n"
    assert not (forked.workspace_path / "dev.sock").exists()

    # A non-empty diff is what makes cleanup take its recovery-snapshot copy.
    recovery = manager.local_copies.recovery_root / managed_key("socket-2") / "local-copy"
    manager.cleanup("socket-2", str(source), str(workspace), WorkspaceKind.local_copy, None)

    assert not workspace.exists()
    assert (recovery / "notes.txt").read_text(encoding="utf-8") == "v2\n"
    assert not (recovery / "dev.sock").exists()


def disable_clone(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, Path]]:
    """Make every clone attempt report the filesystem as unable to clone."""
    attempts: list[tuple[Path, Path]] = []

    def unavailable(source: Path, target: Path) -> None:
        attempts.append((source, target))
        raise CloneUnavailable(45, "Operation not supported", str(source))

    monkeypatch.setattr(local_copy_module, "_clone_tree", unavailable)
    return attempts


@pytest.mark.skipif(os.name == "nt", reason="sockets and FIFOs are POSIX")
def test_a_local_copy_falls_back_to_a_byte_copy_when_the_filesystem_cannot_clone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "plain"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "notes.txt").write_text("v1\n", encoding="utf-8")
    (source / "link").symlink_to("nested/notes.txt")
    bind_socket(source / "cli.sock")
    attempts = disable_clone(monkeypatch)
    manager = WorkspaceManager(tmp_path / "coding")

    prepared = manager._prepare_local_copy("fallback-1", source)
    workspace = prepared.workspace_path
    baseline = manager.local_copies.baselines_root / managed_key("fallback-1")

    assert len(attempts) == 2
    for root in (workspace, baseline):
        assert (root / "nested" / "notes.txt").read_text(encoding="utf-8") == "v1\n"
        assert os.readlink(root / "link") == "nested/notes.txt"
        assert not (root / "cli.sock").exists()
    assert manager.local_copies.diff(workspace) == []


def test_a_failed_clone_leaves_no_partial_tree_behind_the_byte_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "plain"
    source.mkdir()
    (source / "notes.txt").write_text("v1\n", encoding="utf-8")

    def partial_clone(_source: Path, target: Path) -> None:
        target.mkdir()
        (target / "stale.txt").write_text("half-cloned\n", encoding="utf-8")
        raise CloneUnavailable(28, "No space left on device", str(_source))

    monkeypatch.setattr(local_copy_module, "_clone_tree", partial_clone)
    manager = WorkspaceManager(tmp_path / "coding")

    prepared = manager._prepare_local_copy("partial-1", source)

    assert sorted(path.name for path in prepared.workspace_path.iterdir()) == ["notes.txt"]


@pytest.mark.skipif(os.name == "nt", reason="FIFOs and directory modes are POSIX")
@pytest.mark.parametrize("clone", [True, False])
def test_a_special_file_in_a_read_only_directory_is_skipped(
    clone: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "plain"
    locked = source / "locked"
    locked.mkdir(parents=True)
    (locked / "notes.txt").write_text("v1\n", encoding="utf-8")
    os.mkfifo(locked / "pipe.fifo")
    locked.chmod(0o555)
    if not clone:
        disable_clone(monkeypatch)
    manager = WorkspaceManager(tmp_path / "coding")
    try:
        prepared = manager._prepare_local_copy("locked-1", source)
        baseline = manager.local_copies.baselines_root / managed_key("locked-1")
        for root in (prepared.workspace_path, baseline):
            assert (root / "locked" / "notes.txt").read_text(encoding="utf-8") == "v1\n"
            assert not (root / "locked" / "pipe.fifo").exists()
            # The copy keeps the source's directory mode.
            assert stat.S_IMODE((root / "locked").stat().st_mode) == 0o555
    finally:
        for directory in tmp_path.rglob("locked"):
            directory.chmod(0o755)


@pytest.mark.skipif(os.name == "nt", reason="directory modes are POSIX")
def test_a_failed_copy_with_read_only_directories_can_be_retried(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "plain"
    locked = source / "locked"
    locked.mkdir(parents=True)
    (locked / "notes.txt").write_text("v1\n", encoding="utf-8")
    locked.chmod(0o555)
    manager = WorkspaceManager(tmp_path / "coding")
    real_copy_tree = local_copy_module.LocalCopyManager._copy_tree.__func__
    calls = 0

    def fail_second_copy(cls, copy_source: Path, target: Path) -> None:
        nonlocal calls
        calls += 1
        real_copy_tree(cls, copy_source, target)
        if calls == 2:
            raise OSError(28, "No space left on device", str(target))

    try:
        monkeypatch.setattr(local_copy_module.LocalCopyManager, "_copy_tree", classmethod(fail_second_copy))
        with pytest.raises(WorkspaceError):
            manager._prepare_local_copy("retry-1", source)
        monkeypatch.undo()

        # Both partial trees, read-only directories included, were removed.
        prepared = manager._prepare_local_copy("retry-1", source)
        assert (prepared.workspace_path / "locked" / "notes.txt").read_text(encoding="utf-8") == "v1\n"
    finally:
        for directory in tmp_path.rglob("locked"):
            directory.chmod(0o755)


@pytest.mark.skipif(sys.platform != "darwin", reason="clonefile is macOS only")
def test_a_local_copy_on_apfs_is_a_copy_on_write_clone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = tmp_path / "plain"
    source.mkdir()
    (source / "notes.txt").write_text("v1\n", encoding="utf-8")
    real_clone = local_copy_module._clone_tree
    cloned: list[Path] = []

    def spy(clone_source: Path, target: Path) -> None:
        real_clone(clone_source, target)
        cloned.append(target)

    monkeypatch.setattr(local_copy_module, "_clone_tree", spy)
    monkeypatch.setattr(shutil, "copytree", lambda *_args, **_kwargs: pytest.fail("byte copy used on APFS"))
    manager = WorkspaceManager(tmp_path / "coding")

    prepared = manager._prepare_local_copy("clone-1", source)
    baseline = manager.local_copies.baselines_root / managed_key("clone-1")
    (prepared.workspace_path / "notes.txt").write_text("v2\n", encoding="utf-8")

    assert cloned == [baseline, prepared.workspace_path]
    # Copy-on-write: a task edit never reaches the source or the baseline.
    assert (source / "notes.txt").read_text(encoding="utf-8") == "v1\n"
    assert (baseline / "notes.txt").read_text(encoding="utf-8") == "v1\n"
    assert [item.path for item in manager.local_copies.diff(prepared.workspace_path)] == ["notes.txt"]


@pytest.mark.parametrize("failure", ["collected", "immediate"])
def test_a_local_copy_that_fails_reports_the_path_it_failed_on(
    failure: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "plain"
    source.mkdir()
    (source / "notes.txt").write_text("v1\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "coding")
    target = str(source / "notes.txt")

    def failing_copytree(*_args, **_kwargs):
        # Built here rather than in the parametrize list, which is evaluated at
        # collection time and would share one exception across the whole run.
        if failure == "collected":
            raise shutil.Error([(target, "managed-destination", "[Errno 28] No space left on device")])
        raise FileNotFoundError(2, "No such file or directory", target)

    disable_clone(monkeypatch)
    monkeypatch.setattr(shutil, "copytree", failing_copytree)

    with pytest.raises(WorkspaceError, match="notes.txt") as raised:
        manager._prepare_local_copy("copy-fail-1", source)

    # The destination is a managed path under the coding root; a caller cannot
    # act on it, so it stays out of the message.
    assert "managed-destination" not in str(raised.value)


@pytest.mark.skipif(os.name == "nt", reason="sockets and FIFOs are POSIX")
def test_handoff_refuses_to_replace_a_live_special_file_in_the_source(tmp_path: Path) -> None:
    source = tmp_path / "plain"
    data = source / "data"
    data.mkdir(parents=True)
    bind_socket(data / "cli.sock")
    os.mkfifo(data / "pipe.fifo")
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager._prepare_local_copy("collide-1", source)

    # Neither entry was copied, so a task file at the same path looks like a
    # clean addition to every manifest.
    (prepared.workspace_path / "data" / "cli.sock").write_text("agent output\n", encoding="utf-8")
    (prepared.workspace_path / "data" / "pipe.fifo").write_text("agent output\n", encoding="utf-8")

    with pytest.raises(LocalCopyError, match="cli.sock"):
        manager.local_copies.apply(source, prepared.workspace_path)

    assert stat.S_ISSOCK((data / "cli.sock").lstat().st_mode)
    assert stat.S_ISFIFO((data / "pipe.fifo").lstat().st_mode)


def test_handoff_refuses_a_source_entry_it_cannot_inspect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "plain"
    source.mkdir()
    (source / "notes.txt").write_text("v1\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "coding")
    prepared = manager._prepare_local_copy("inspect-1", source)
    (prepared.workspace_path / "notes.txt").write_text("v2\n", encoding="utf-8")

    blinded = source / "notes.txt"
    real_lstat = Path.lstat

    def refuse_lstat(self: Path):
        if self == blinded:
            raise PermissionError(13, "Permission denied", str(self))
        return real_lstat(self)

    monkeypatch.setattr(Path, "lstat", refuse_lstat)

    with pytest.raises(LocalCopyError, match="could not be inspected"):
        manager.local_copies.apply(source, prepared.workspace_path)

    assert (source / "notes.txt").read_text(encoding="utf-8") == "v1\n"


def test_a_copy_error_with_shredded_arguments_still_becomes_a_task_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "plain"
    source.mkdir()
    (source / "notes.txt").write_text("v1\n", encoding="utf-8")
    manager = WorkspaceManager(tmp_path / "coding")

    def failing_copytree(*_args, **_kwargs):
        # CPython's _copytree does errors.extend(err.args[0]), so a nested
        # SameFileError shreds its message into a list of single characters.
        raise shutil.Error(list("'/a/notes.txt' and '/b/notes.txt' are the same file"))

    disable_clone(monkeypatch)
    monkeypatch.setattr(shutil, "copytree", failing_copytree)

    with pytest.raises(WorkspaceError):
        manager._prepare_local_copy("shredded-1", source)


def isolate_git_identity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point Git at an empty global config and forbid the guessed identity, as a fresh Windows account behaves."""
    global_config = tmp_path / "gitconfig"
    global_config.write_text("[user]\n\tuseConfigOnly = true\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(global_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for variable in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL", "EMAIL"):
        monkeypatch.delenv(variable, raising=False)
    return global_config


def test_identity_check_passes_for_a_repository_that_names_its_author(tmp_path: Path) -> None:
    repo = repository(tmp_path)
    WorkspaceManager(tmp_path / "coding").check_git_identity(str(repo))


def test_identity_check_names_the_missing_fields_before_any_commit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    isolate_git_identity(monkeypatch, tmp_path)
    repo = repository(tmp_path)
    git(repo, "config", "--unset", "user.email")

    with pytest.raises(GitIdentityMissingError) as raised:
        WorkspaceManager(tmp_path / "coding").check_git_identity(str(repo))

    assert raised.value.missing == ["user.email"]
    assert raised.value.code == "git_identity_missing"
    assert "email" in str(raised.value) and "nothing in the task is lost" in str(raised.value)

    git(repo, "config", "--unset", "user.name")
    with pytest.raises(GitIdentityMissingError) as raised:
        WorkspaceManager(tmp_path / "coding").check_git_identity(str(repo))
    assert raised.value.missing == ["user.name", "user.email"]
    assert "name and email" in str(raised.value)


def test_setting_the_identity_fills_only_what_is_unset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    global_config = isolate_git_identity(monkeypatch, tmp_path)
    manager = WorkspaceManager(tmp_path / "coding")
    assert manager.git_identity().missing == ["user.name", "user.email"]

    written = manager.set_git_identity("Ian Unsworth", "ian@example.invalid")

    assert (written.name, written.email) == ("Ian Unsworth", "ian@example.invalid")
    assert "useConfigOnly" in global_config.read_text(encoding="utf-8")

    # A second call never overwrites what is already configured.
    kept = manager.set_git_identity("Someone Else", "else@example.invalid")
    assert (kept.name, kept.email) == ("Ian Unsworth", "ian@example.invalid")

    # And the repository that failed before now passes the check.
    repo = repository(tmp_path)
    git(repo, "config", "--unset", "user.email")
    git(repo, "config", "--unset", "user.name")
    manager.check_git_identity(str(repo))


def test_a_direct_folder_commit_stops_before_staging_without_an_identity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    isolate_git_identity(monkeypatch, tmp_path)
    repo = repository(tmp_path)
    git(repo, "config", "--unset", "user.email")
    (repo / "keep.txt").write_text("changed\n", encoding="utf-8")

    with pytest.raises(GitIdentityMissingError):
        WorkspaceManager(tmp_path / "coding").commit(str(repo), "Change keep")

    # Nothing was staged, so the working tree reads exactly as before.
    assert git(repo, "diff", "--cached", "--name-only") == ""
    assert git(repo, "status", "--short") == "M keep.txt"


def test_an_author_only_environment_is_still_a_missing_identity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    isolate_git_identity(monkeypatch, tmp_path)
    repo = repository(tmp_path)
    git(repo, "config", "--unset", "user.name")
    git(repo, "config", "--unset", "user.email")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Only Author")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "author@example.invalid")

    with pytest.raises(GitIdentityMissingError) as raised:
        WorkspaceManager(tmp_path / "coding").check_git_identity(str(repo))

    assert raised.value.missing == ["user.name", "user.email"]



@pytest.mark.parametrize(("env_key", "relative"), [
    ("ProgramFiles", "Git/cmd/git.exe"),
    ("ProgramFiles(x86)", "Git/cmd/git.exe"),
    ("LOCALAPPDATA", "Programs/Git/cmd/git.exe"),
])
def test_windows_finds_git_installed_after_the_server_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_key: str, relative: str,
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(workspace_module, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(env_key, str(tmp_path))
    monkeypatch.setenv("PATH", "/stale")
    assert workspace_module._git_executable() == "git"
    assert os.environ["PATH"] == "/stale"

    executable = tmp_path / relative
    executable.parent.mkdir(parents=True)
    executable.touch()

    # Plain "git" calls and later child processes find it through PATH.
    assert workspace_module._git_executable() == "git"
    assert os.environ["PATH"] == os.pathsep.join([str(executable.parent), "/stale"])
    # Once Git is on PATH, nothing is added again.
    monkeypatch.setattr(shutil, "which", lambda _name: str(executable))
    assert workspace_module._git_executable() == "git"
    assert os.environ["PATH"] == os.pathsep.join([str(executable.parent), "/stale"])


def test_git_installation_fallback_is_windows_only_and_ignores_relative_locations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    executable = tmp_path / "Git/cmd/git.exe"
    executable.parent.mkdir(parents=True)
    executable.touch()
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setenv("PATH", "/stale")
    monkeypatch.setattr(workspace_module, "sys", SimpleNamespace(platform="darwin"))
    assert workspace_module._git_executable() == "git"
    monkeypatch.setattr(workspace_module, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setenv("ProgramFiles", ".")
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.chdir(tmp_path)
    assert workspace_module._git_executable() == "git"
    assert os.environ["PATH"] == "/stale"


@pytest.mark.parametrize("collision", [True, False])
def test_project_branch_failure_preserves_every_checkout(tmp_path: Path, collision: bool) -> None:
    first = repository(tmp_path)
    second = tmp_path / "second"
    git(tmp_path, "clone", str(first), str(second))
    manager = WorkspaceManager(tmp_path / "coding")
    original = git(first, "branch", "--show-current")
    (first / "keep.txt").write_text("local edit\n", encoding="utf-8")
    if collision:
        git(second, "branch", "feature")
    else:
        # A ref prefix blocks the second switch even after exact-name preflight.
        git(second, "branch", "feature/other")
        git(first, "switch", "--detach")
    with pytest.raises(WorkspaceError):
        manager.create_branches([str(first), str(second)], "feature")
    assert git(first, "branch", "--show-current") == (original if collision else "")
    assert git(first, "branch", "--list", "feature") == ""
    assert (first / "keep.txt").read_text() == "local edit\n"
    assert git(second, "branch", "--list", "feature*") == ("feature" if collision else "feature/other")
    assert len(manager.create_branches([str(first), str(second)], "other")) == 2
    assert all(git(folder, "branch", "--show-current") == "other" for folder in (first, second))


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_rollback_preserves_a_permission_change_after_apply(tmp_path: Path):
    source, workspace, manager = prepared_copy(tmp_path, "rollback-mode")
    (workspace / "notes.txt").write_text("task edit", encoding="utf-8")
    paths = manager.local_copies.apply(source, workspace)
    path = source / "notes.txt"
    mode = (path.stat().st_mode & 0o777) ^ 0o040
    path.chmod(mode)
    with pytest.raises(LocalCopyError, match="permissions changed outside the task"):
        manager.local_copies.rollback_checked(source, workspace, paths)
    assert path.stat().st_mode & 0o777 == mode
    assert path.read_text(encoding="utf-8") == "task edit"


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
@pytest.mark.parametrize("task_mode", [0o644, 0o600])
def test_a_permission_change_between_preflight_and_apply_survives_rollback(tmp_path: Path, task_mode: int):
    source = tmp_path / "source"
    source.mkdir()
    note = source / "notes.txt"
    note.write_text("original", encoding="utf-8")
    note.chmod(0o644)
    copies = WorkspaceManager(tmp_path / "coding").local_copies
    task = copies.prepare("checked-mode", source).workspace
    (task / note.name).write_text("task edit", encoding="utf-8")
    (task / note.name).chmod(task_mode)
    paths = copies.preflight(source, task)
    note.chmod(0o600)
    for operation in (copies.apply_checked, copies.rollback_checked):
        with pytest.raises(LocalCopyError, match="permissions changed outside the task"):
            operation(source, task, paths)
        assert stat.S_IMODE(note.stat().st_mode) == 0o600
        assert note.read_text(encoding="utf-8") == "original"
