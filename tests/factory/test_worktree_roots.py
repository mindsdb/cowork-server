from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from cowork.factory.worktree_roots import (
    FACTORY_FOLDER,
    WorktreeFolderError,
    check_existing_manager_dirs,
    checked_pick,
    prepare_managed_root,
    private_folders,
    validate_pick,
    verified_managed_root,
)

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the Factory desktop picker uses POSIX folder ownership")


def test_pick_is_read_only_and_factory_only_changes_permissions_on_its_own_levels(tmp_path: Path):
    selected = tmp_path / "picked"
    selected.mkdir(mode=0o755)
    neighbor = selected / "user-worktree"
    neighbor.mkdir()
    note = neighbor / "notes.txt"
    note.write_text("my uncommitted edit")
    before = selected.stat()
    alias = tmp_path / "alias"
    alias.symlink_to(selected, target_is_directory=True)

    canonical = validate_pick(str(alias))
    assert canonical == selected.resolve()
    assert list(selected.iterdir()) == [neighbor]
    root = canonical / FACTORY_FOLDER
    prepare_managed_root(root)
    private_folders(root, "workspaces", "agent", "repo")
    verified_managed_root(root)
    assert stat.S_IMODE(selected.stat().st_mode) == stat.S_IMODE(before.st_mode)
    assert note.read_text() == "my uncommitted edit"
    for owned in [root, *root.rglob("*")]:
        assert stat.S_IMODE(owned.stat().st_mode) == 0o700
        assert owned.stat().st_uid == os.geteuid()


@pytest.mark.parametrize("where", ["_cowork-factory", "_cowork-factory/workspaces",
                                  "_cowork-factory/workspaces/agent", "_cowork-factory/pending-removal"])
def test_factory_refuses_a_link_in_a_managed_path(tmp_path: Path, where: str):
    selected = tmp_path / "picked"
    target = tmp_path / "user-files"
    target.mkdir(mode=0o755)
    note = target / "notes.txt"
    note.write_text("keep")
    before = target.stat()
    link = selected / where
    link.parent.mkdir(parents=True)
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(WorktreeFolderError):
        root = selected / FACTORY_FOLDER
        prepare_managed_root(root)
        private_folders(root, "workspaces", "agent", "repo")
    assert list(target.iterdir()) == [note]
    assert note.read_text() == "keep"
    assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE(before.st_mode)


@pytest.mark.parametrize("namespace", [False, True])
def test_pick_refuses_a_git_checkout_in_either_location(tmp_path: Path, namespace: bool):
    pick = tmp_path / "picked"
    repo = pick / FACTORY_FOLDER if namespace else pick.parent
    pick.mkdir()
    repo.mkdir(exist_ok=True)
    (repo / ".git").write_text("gitdir: /example")
    with pytest.raises(WorktreeFolderError, match="outside a Git checkout") as error:
        validate_pick(str(pick))
    assert error.value.code == "worktrees_folder_git"


def test_saved_location_refuses_a_changed_link(tmp_path: Path):
    pick = tmp_path / "picked"
    pick.mkdir()
    saved = validate_pick(str(pick))
    pick.rename(tmp_path / "moved")
    pick.symlink_to(tmp_path / "moved", target_is_directory=True)
    with pytest.raises(WorktreeFolderError):
        checked_pick(str(saved))
    assert not (pick / FACTORY_FOLDER).exists()


def test_pick_inside_factory_storage_cannot_share_its_lifecycle(tmp_path: Path):
    selected = tmp_path / "picked"
    selected.mkdir()
    root = selected / FACTORY_FOLDER
    prepare_managed_root(root)
    for proposed in (root, root / "workspaces", root / "pending-removal"):
        with pytest.raises(WorktreeFolderError) as refusal:
            validate_pick(str(proposed))
        assert refusal.value.code == "worktrees_folder_private"
    assert validate_pick(str(selected)) == selected


def test_inspection_of_an_existing_namespace_preserves_its_permissions_and_contents(tmp_path: Path):
    root = tmp_path / FACTORY_FOLDER
    check_existing_manager_dirs(root)
    assert not root.exists()
    root.mkdir(mode=0o755)
    child = root / "snapshots"
    child.mkdir(mode=0o755)
    modes = [path.stat().st_mode for path in (root, child)]
    assert validate_pick(str(tmp_path)) == tmp_path
    check_existing_manager_dirs(root)
    assert list(root.iterdir()) == [child]
    assert [path.stat().st_mode for path in (root, child)] == modes
    (root / "workspaces").touch()
    with pytest.raises(WorktreeFolderError):
        validate_pick(str(tmp_path))


def test_pick_requires_ownership_even_when_the_directory_is_writable(tmp_path: Path, monkeypatch):
    pick = tmp_path / "shared"
    pick.mkdir(mode=0o777)
    assert os.access(pick, os.W_OK)
    # Model a different effective user without changing ownership on the host running the tests.
    other = pick.stat().st_uid + 1
    monkeypatch.setattr(os, "geteuid", lambda: other)
    with pytest.raises(WorktreeFolderError) as refusal:
        validate_pick(str(pick))
    assert refusal.value.code == "worktrees_folder_unwritable"
    assert not (pick / FACTORY_FOLDER).exists()
