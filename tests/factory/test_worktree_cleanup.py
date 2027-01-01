import os

import pytest

from cowork.factory import worktree_cleanup, worktrees
from cowork.factory.worktree_cleanup import WorktreeRemovals, prune_workspace_parent
from cowork.factory.worktree_roots import FACTORY_FOLDER, prepare_managed_root

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Factory pins external folders on POSIX")


@pytest.fixture
def root(tmp_path):
    selected = tmp_path / "chosen"
    selected.mkdir()
    root = selected / FACTORY_FOLDER
    prepare_managed_root(root)
    return root


def test_queue_restarts_and_removes_only_its_own_entries(root, monkeypatch):
    queue = WorktreeRemovals(root)
    monkeypatch.setattr(queue, "_start", lambda: None)
    source = root / "workspaces" / "agent" / "repo"
    source.mkdir(parents=True, mode=0o700)
    (source / "work").write_text("queued")
    assert queue.discard(source) and not source.exists()
    retained = queue.root / "unrelated"
    retained.write_text("keep")
    restarted = WorktreeRemovals(root)
    assert restarted.wait(10)
    assert list(queue.root.iterdir()) == [retained]
    assert retained.read_text() == "keep"


def test_failed_queue_rename_leaves_the_recorded_folder_for_retry(root, monkeypatch):
    queue = WorktreeRemovals(root)
    source = root / "workspaces" / "agent" / "repo"
    source.mkdir(parents=True, mode=0o700)
    (source / "work").write_text("dirty")

    def busy(*args):
        raise PermissionError("busy")

    with monkeypatch.context() as blocked:
        blocked.setattr(worktree_cleanup, "dir_rename", busy)
        with pytest.raises(OSError, match="could not be moved"):
            queue.discard(source)
    assert (source / "work").read_text() == "dirty"
    assert list(queue.root.iterdir()) == []
    assert queue.discard(source)
    assert queue.wait(10)
    assert not source.exists()


def test_prune_removes_only_the_empty_session_parent(root):
    roots = [root / name / "agent" for name in ("workspaces", "worktrees", "copies", "baselines")]
    for path in roots:
        path.mkdir(parents=True, exist_ok=True)
    prune_workspace_parent(root, "agent")
    assert not roots[0].exists()
    assert all(path.is_dir() for path in roots[1:])


def test_cached_manager_recreates_missing_internal_directories(root):
    manager = worktrees._manager(root)
    (root / "pending-removal-errors").rmdir()
    assert worktrees._manager(root) is manager
    assert (root / "pending-removal-errors").is_dir()
