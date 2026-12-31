"""Artifact folders move only through folders opened without following a link.

A task's move, a comparison side's carry, a conversation's give-back and an
artifact's give-back all move folders with ``artifact_move.move_pinned_folder``.
An agent can write to ``.anton/artifacts`` or, when running in process, the
whole project folder. Each test plants what an agent could write, a link at a
folder on the way, a link or a folder at the chosen name, or a folder swapped
in while the move runs. The first half drives the move on real folders; the
second drives the services and the routes that call it.
"""
from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
from pathlib import Path
from typing import NamedTuple
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session, select

from cowork.common.paths import pinned_dir
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.conversation import Conversation
from cowork.models.project import Project
from cowork.models.task_object import TaskObject
from cowork.services import artifact_move
from cowork.services.artifact_move import FolderMoveRefused, candidate_names, move_pinned_folder
from cowork.services.projects import ProjectService
from test_private_projects import (  # noqa: F401 - fixtures
    ALICE,
    BOB,
    _access,
    _create,
    _engine,
    _h,
    _owned_artifact,
    _owner_of,
    _project_root_artifact,
    _scope,
    _share,
    _share_row,
    _svc,
    client,
    db,
    org,
)


def _folder(parent: Path, name: str, *, artifact_id: UUID | None = None) -> Path:
    folder = parent / name
    (folder / "assets").mkdir(parents=True)
    (folder / "index.html").write_text(f"<html>{name}</html>")
    (folder / "assets" / "chart.js").write_text("draw()")
    metadata = {"slug": name, "name": name, "type": "html-app"}
    if artifact_id is not None:
        metadata["id"] = str(artifact_id)
    (folder / "metadata.json").write_text(json.dumps(metadata))
    return folder


def _move(source: Path, name: str, dest: Path, *, across_volumes: bool = False, **kwargs) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    with pinned_dir(source) as src, pinned_dir(dest) as dst:
        return move_pinned_folder(
            source=src,
            name=name,
            dest=dst,
            names=candidate_names(name, prefix="1234abcd"),
            across_volumes=across_volumes,
            **kwargs,
        )


# ── the move ──────────────────────────────────────────────────────────────


def test_a_dangling_link_at_the_first_free_name_counts_as_taken(tmp_path):
    """``Path.exists`` calls a dangling link free, and ``shutil.move`` then
    failed on it, so a project delete answered 500."""
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    dest.mkdir()
    os.symlink(tmp_path / "nowhere", dest / "chart")

    landed = _move(source, "chart", dest)

    assert landed == "1234abcd-chart"
    assert (dest / landed / "assets" / "chart.js").read_text() == "draw()"
    assert (dest / "chart").is_symlink()
    assert not (source / "chart").exists()


def test_a_looping_link_at_the_first_free_name_counts_as_taken(tmp_path):
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    dest.mkdir()
    os.symlink("chart", dest / "chart")

    assert _move(source, "chart", dest) == "1234abcd-chart"


def test_a_link_to_a_folder_at_the_chosen_name_is_never_moved_into(tmp_path):
    """``shutil.move`` into a link to a folder moves the source inside the
    link's target, which can be another project's folder."""
    source, dest, elsewhere = tmp_path / "src", tmp_path / "dst", tmp_path / "another-project"
    _folder(source, "chart")
    dest.mkdir()
    elsewhere.mkdir()
    os.symlink(elsewhere, dest / "chart")

    landed = _move(source, "chart", dest)

    assert landed == "1234abcd-chart"
    assert list(elsewhere.iterdir()) == []


def test_an_entry_that_appears_after_the_name_is_chosen_takes_the_next_name(tmp_path, monkeypatch):
    """An agent can make the chosen name between the ``lstat`` and the rename.
    The rename fails on a folder that isn't empty, and the move takes the
    next name; it never lands inside that folder."""
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    dest.mkdir()
    real_rename = artifact_move.dir_rename
    planted = []

    def plant_then_rename(src, src_name, dst, dst_name):
        if not planted:
            planted.append(dst_name)
            _folder(dest, dst_name)
        real_rename(src, src_name, dst, dst_name)

    monkeypatch.setattr(artifact_move, "dir_rename", plant_then_rename)
    landed = _move(source, "chart", dest)

    assert planted == ["chart"]
    assert landed == "1234abcd-chart"
    assert (dest / "chart" / "index.html").read_text() == "<html>chart</html>"
    assert not (dest / "chart" / "chart").exists()
    assert (dest / landed / "metadata.json").is_file()


def test_two_moves_of_the_same_name_never_nest(tmp_path):
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source / "a", "chart")
    _folder(source / "b", "chart")

    first = _move(source / "a", "chart", dest)
    second = _move(source / "b", "chart", dest)

    assert (first, second) == ("chart", "1234abcd-chart")
    assert sorted(p.name for p in (dest / "chart").iterdir()) == ["assets", "index.html", "metadata.json"]


def test_a_folder_swapped_in_during_the_move_is_put_back_and_the_move_refused(tmp_path, monkeypatch):
    """The folder the move opened must be the folder that lands. When an
    agent swaps another folder in at the name before the rename, the rename
    moves that one: it goes back, and nothing stays in the destination."""
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    real_rename = artifact_move.dir_rename

    def swap_then_rename(src, src_name, dst, dst_name):
        if src_name == "chart" and dst_name == "chart" and not (source / "kept").exists():
            os.rename(source / "chart", source / "kept")
            _folder(source, "chart")
            (source / "chart" / "index.html").write_text("<html>impostor</html>")
        real_rename(src, src_name, dst, dst_name)

    monkeypatch.setattr(artifact_move, "dir_rename", swap_then_rename)
    with pytest.raises(FolderMoveRefused):
        _move(source, "chart", dest)

    assert list(dest.iterdir()) == []
    assert (source / "chart" / "index.html").read_text() == "<html>impostor</html>"
    assert (source / "kept" / "index.html").read_text() == "<html>chart</html>"


def test_a_link_in_place_of_the_folder_is_refused(tmp_path):
    source, dest, elsewhere = tmp_path / "src", tmp_path / "dst", tmp_path / "another-project"
    _folder(elsewhere, "secret")
    source.mkdir()
    os.symlink(elsewhere / "secret", source / "chart")

    with pytest.raises(FolderMoveRefused):
        _move(source, "chart", dest)

    assert list(dest.iterdir()) == []
    assert (elsewhere / "secret" / "index.html").is_file()


def test_a_folder_that_holds_another_artifact_than_expected_does_not_move(tmp_path):
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart", artifact_id=uuid4())

    with pytest.raises(FileNotFoundError):
        _move(source, "chart", dest, expected_id=uuid4().hex)

    assert (source / "chart" / "index.html").is_file()
    assert list(dest.iterdir()) == []


def test_a_gone_folder_raises_file_not_found(tmp_path):
    (tmp_path / "src").mkdir()
    with pytest.raises(FileNotFoundError):
        _move(tmp_path / "src", "chart", tmp_path / "dst")


def test_a_rename_whose_result_cannot_be_verified_is_not_a_missing_artifact(tmp_path, monkeypatch):
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    real_rename = artifact_move.dir_rename

    def move_then_displace(src, name, dst, candidate):
        real_rename(src, name, dst, candidate)
        (dest / candidate).rename(dest / "displaced")

    monkeypatch.setattr(artifact_move, "dir_rename", move_then_displace)
    with pytest.raises(artifact_move.FolderMoveUnverified) as error:
        _move(source, "chart", dest)

    assert error.value.destination_name == "chart"
    assert (dest / "displaced" / "index.html").is_file()


def _cross_volumes(monkeypatch):
    real_rename = artifact_move.dir_rename

    def exdev(src, src_name, dst, dst_name):
        if src is not dst:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_rename(src, src_name, dst, dst_name)

    monkeypatch.setattr(artifact_move, "dir_rename", exdev)


def test_a_move_across_volumes_is_refused_where_only_a_rename_may_move_it(tmp_path, monkeypatch):
    """Cowork web keeps every project on one file store: a move that would
    copy is refused rather than copied."""
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    _cross_volumes(monkeypatch)

    with pytest.raises(FolderMoveRefused):
        _move(source, "chart", dest, across_volumes=False)

    assert (source / "chart" / "assets" / "chart.js").is_file()
    assert list(dest.iterdir()) == []


@pytest.mark.skipif(os.name == "nt", reason="creating a link needs a privilege the runner may not hold")
def test_a_move_across_volumes_copies_through_the_pinned_folders(tmp_path, monkeypatch):
    """A desktop project can sit on another volume. The copy preserves
    links without following them and removes the verified original."""
    source, dest, elsewhere = tmp_path / "src", tmp_path / "dst", tmp_path / "outside"
    folder = _folder(source, "chart")
    elsewhere.mkdir()
    (elsewhere / "private.txt").write_text("not this")
    os.symlink(elsewhere / "private.txt", folder / "assets" / "link.txt")
    _cross_volumes(monkeypatch)

    landed = _move(source, "chart", dest, across_volumes=True)

    assert landed == "chart"
    assert (dest / "chart" / "assets" / "chart.js").read_text() == "draw()"
    assert (dest / "chart" / "assets" / "link.txt").is_symlink()
    assert not (source / "chart").exists()
    assert (elsewhere / "private.txt").read_text() == "not this"


@pytest.mark.skipif(os.name == "nt", reason="FIFOs require POSIX")
def test_a_fifo_refuses_the_whole_cross_volume_move(tmp_path, monkeypatch):
    source, dest = tmp_path / "src", tmp_path / "dst"
    folder = _folder(source, "chart")
    os.mkfifo(folder / "assets" / "events")
    _cross_volumes(monkeypatch)

    with pytest.raises(FolderMoveRefused):
        _move(source, "chart", dest, across_volumes=True)

    assert (folder / "assets" / "events").is_fifo()
    assert (folder / "assets" / "chart.js").read_text() == "draw()"
    assert list(dest.iterdir()) == []


@pytest.mark.parametrize("change", ["late file", "edited source", "edited copy", "replaced destination"])
def test_a_changed_tree_aborts_the_cross_volume_move_before_any_source_removal(tmp_path, monkeypatch, change):
    source, dest = tmp_path / "src", tmp_path / "dst"
    folder = _folder(source, "chart")
    target = dest / "chart"
    _cross_volumes(monkeypatch)
    real_copy = artifact_move._copy_file

    def change_after_copy(src, dst, name, info, copied):
        real_copy(src, dst, name, info, copied)
        if name == "metadata.json":
            if change == "late file":
                (folder / "assets" / "late.txt").write_text("new")
            elif change == "edited source":
                (folder / "index.html").write_text("edited")
            elif change == "edited copy":
                (target / "index.html").write_text("new work")
            else:
                target.rename(dest / "moved")
                target.mkdir()
                (target / "index.html").write_text("new work")

    monkeypatch.setattr(artifact_move, "_copy_file", change_after_copy)
    with pytest.raises(FolderMoveRefused):
        _move(source, "chart", dest, across_volumes=True)

    assert (folder / "assets" / "chart.js").read_text() == "draw()"
    assert (folder / "metadata.json").is_file()
    assert (folder / "index.html").read_text() == ("edited" if change == "edited source" else "<html>chart</html>")
    if change == "late file":
        assert (folder / "assets" / "late.txt").read_text() == "new"
    if change in {"edited copy", "replaced destination"}:
        assert (target / "index.html").read_text() == "new work"
    else:
        assert list(dest.iterdir()) == []


@pytest.mark.parametrize("changed", [False, True])
def test_cross_volume_copy_compares_handle_timestamps_to_each_other(tmp_path, monkeypatch, changed):
    from types import SimpleNamespace

    source, dest = tmp_path / "src", tmp_path / "dst"
    folder = _folder(source, "chart")
    _cross_volumes(monkeypatch)
    metadata = (folder / "metadata.json").stat()
    real_fstat = os.fstat
    reads = 0

    def handle_stat(fd):
        nonlocal reads
        value = real_fstat(fd)
        if not os.path.samestat(metadata, value):
            return value
        reads += 1
        return SimpleNamespace(
            st_dev=value.st_dev, st_ino=value.st_ino, st_mode=value.st_mode, st_size=value.st_size,
            st_mtime_ns=value.st_mtime_ns, st_ctime_ns=value.st_ctime_ns + (reads if changed else 1),
        )

    monkeypatch.setattr(os, "fstat", handle_stat)
    if changed:
        with pytest.raises(FolderMoveRefused):
            _move(source, "chart", dest, across_volumes=True)
        assert (folder / "metadata.json").is_file()
        assert list(dest.iterdir()) == []
    else:
        assert _move(source, "chart", dest, across_volumes=True) == "chart"
        assert (dest / "chart" / "metadata.json").is_file()
        assert not folder.exists()


def test_a_cross_volume_write_error_rolls_back_the_partial_file(tmp_path, monkeypatch):
    source, dest = tmp_path / "src", tmp_path / "dst"
    folder = _folder(source, "chart")
    _cross_volumes(monkeypatch)

    def disk_full(reader, writer):
        writer.write(reader.read(2))
        writer.flush()
        raise OSError(errno.ENOSPC, "Disk full")

    monkeypatch.setattr(artifact_move.shutil, "copyfileobj", disk_full)
    with pytest.raises(OSError) as error:
        _move(source, "chart", dest, across_volumes=True)
    assert error.value.errno == errno.ENOSPC
    assert (folder / "assets" / "chart.js").read_text() == "draw()"
    assert list(dest.iterdir()) == []


def test_cross_volume_cleanup_leaves_new_work_that_arrives_after_verification(tmp_path, monkeypatch):
    source, dest = tmp_path / "src", tmp_path / "dst"
    folder = _folder(source, "chart")
    _cross_volumes(monkeypatch)
    real_unlink = artifact_move.dir_unlink

    def add_work_during_removal(parent, name):
        if name == "chart.js":
            (folder / "assets" / "late.txt").write_text("keep me")
        real_unlink(parent, name)

    monkeypatch.setattr(artifact_move, "dir_unlink", add_work_during_removal)
    assert _move(source, "chart", dest, across_volumes=True) == "chart"
    assert (folder / "assets" / "late.txt").read_text() == "keep me"
    assert (dest / "chart" / "assets" / "chart.js").read_text() == "draw()"


def test_every_candidate_name_fits_and_keeps_its_number():
    """A long slug's numbered names are cut before the number, so they differ;
    cutting after it made every candidate the same name."""
    slug = "x" * 250
    names = candidate_names(slug, prefix="1234abcd")
    first = [next(names) for _ in range(4)]

    assert first[0] == slug
    assert first[1] == f"1234abcd-{slug}"[:255]
    assert first[2].endswith("-2") and first[3].endswith("-3")
    assert all(len(name) <= 255 for name in first)
    assert len(set(first)) == 4


def test_a_name_that_is_not_one_folder_is_refused(tmp_path):
    for bad in ("..", "../escape", "a/b", "", "a\\b"):
        with pytest.raises(ValueError):
            _move(tmp_path, bad, tmp_path / "dst")


def test_a_move_across_volumes_copies_every_byte(tmp_path, monkeypatch):
    """The copy a desktop install makes across volumes, which goes by path on
    Windows: every byte arrives, a CRLF and a 0x1A among them, and the
    original goes."""
    source, dest = tmp_path / "src", tmp_path / "dst"
    folder = _folder(source, "chart")
    (folder / "assets" / "logo.bin").write_bytes(b"line\r\n\x1aend")
    _cross_volumes(monkeypatch)

    landed = _move(source, "chart", dest, across_volumes=True)

    assert landed == "chart"
    assert (dest / "chart" / "assets" / "logo.bin").read_bytes() == b"line\r\n\x1aend"
    assert not (source / "chart").exists()


def test_a_whole_copy_whose_original_cant_all_be_removed_is_the_move(tmp_path, monkeypatch):
    """The copy is checked whole before the original goes, so an original
    that can't all be removed stays behind, logged, and the copy is the
    folder. Read as a taken name, that error copied the half-removed original
    again under the next name."""
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    _cross_volumes(monkeypatch)
    removals = []

    real_rmdir = artifact_move.dir_rmdir

    def fail_to_remove(parent, name):
        if name == "chart":
            removals.append(name)
            raise OSError(errno.ENOTEMPTY, "Directory not empty")
        real_rmdir(parent, name)

    monkeypatch.setattr(artifact_move, "dir_rmdir", fail_to_remove)

    landed = _move(source, "chart", dest, across_volumes=True)

    assert landed == "chart"
    assert removals == ["chart"]
    assert [entry.name for entry in dest.iterdir()] == ["chart"]
    assert (dest / "chart" / "assets" / "chart.js").read_text() == "draw()"


@pytest.mark.parametrize("code", [errno.EIO, errno.EACCES, errno.EXDEV])
def test_a_rename_that_fails_for_another_reason_than_a_taken_name_is_tried_once(tmp_path, monkeypatch, code):
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    renames = []

    def fail(_src, _name, _dst, candidate):
        renames.append(candidate)
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(artifact_move, "dir_rename", fail)

    with pytest.raises(OSError):
        _move(source, "chart", dest)

    assert renames == ["chart"]
    assert (source / "chart" / "index.html").is_file()


def test_a_name_taken_at_every_rename_gives_up_after_a_bounded_number(tmp_path, monkeypatch):
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    renames = []

    def taken(_src, _name, _dst, candidate):
        renames.append(candidate)
        raise FileExistsError(errno.EEXIST, "File exists")

    monkeypatch.setattr(artifact_move, "dir_rename", taken)

    with pytest.raises(FolderMoveRefused):
        _move(source, "chart", dest)

    assert len(renames) == len(set(renames)) == artifact_move.RENAME_ATTEMPTS
    assert (source / "chart" / "index.html").is_file()


def test_an_occupied_name_search_has_its_own_bound(tmp_path, monkeypatch):
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")
    dest.mkdir()
    limit = artifact_move.RENAME_ATTEMPTS + 4
    monkeypatch.setattr(artifact_move, "OCCUPIED_NAME_LIMIT", limit)
    names = candidate_names("chart", prefix="1234abcd")
    for _ in range(limit):
        (dest / next(names)).mkdir()

    with pytest.raises(FolderMoveRefused):
        _move(source, "chart", dest)

    assert (source / "chart" / "index.html").is_file()
    (dest / f"1234abcd-chart-{limit - 1}").rmdir()
    assert _move(source, "chart", dest) == f"1234abcd-chart-{limit - 1}"


def test_a_destination_gone_during_the_move_is_refused_not_called_a_gone_artifact(tmp_path, monkeypatch):
    """A caller reads FileNotFoundError as "the artifact is gone", and the
    project delete then deletes it with the project."""
    source, dest = tmp_path / "src", tmp_path / "dst"
    _folder(source, "chart")

    def destination_gone(*_args):
        raise FileNotFoundError(errno.ENOENT, "No such file or directory")

    monkeypatch.setattr(artifact_move, "dir_rename", destination_gone)

    with pytest.raises(FolderMoveRefused):
        _move(source, "chart", dest)

    assert (source / "chart" / "index.html").is_file()


@pytest.mark.parametrize("metadata", ["garbage", "link", "fifo"])
def test_metadata_that_holds_no_id_holds_no_expected_artifact(tmp_path, metadata):
    """Agent code writes the metadata: whatever stands in its place is not the
    artifact the caller resolved, and is left as it was."""
    if metadata != "garbage" and os.name == "nt":
        pytest.skip("links and FIFOs need POSIX")
    source, dest = tmp_path / "src", tmp_path / "dst"
    artifact_id = uuid4()
    document = _folder(source, "chart", artifact_id=artifact_id) / "metadata.json"
    if metadata == "garbage":
        document.write_text("{not json")
    elif metadata == "link":
        elsewhere = tmp_path / "elsewhere.json"
        elsewhere.write_text(document.read_text())
        document.unlink()
        os.symlink(elsewhere, document)
    else:
        document.unlink()
        os.mkfifo(document)

    with pytest.raises(FileNotFoundError):
        _move(source, "chart", dest, expected_id=artifact_id.hex)

    assert (source / "chart" / "index.html").is_file()
    assert list(dest.iterdir()) == []
    if metadata == "garbage":
        assert document.read_text() == "{not json"


def test_checking_the_artifact_id_writes_nothing_into_the_folder(tmp_path):
    """A folder from before full ids gets its id derived, not written: the
    check reads, and the move leaves the metadata as it found it."""
    from cowork.services.artifact_identity import read_full_id

    source, dest = tmp_path / "src", tmp_path / "dst"
    document = _folder(source, "chart") / "metadata.json"
    before = document.read_bytes()
    with pinned_dir(source / "chart") as folder:
        derived, _metadata = read_full_id(folder)

    assert _move(source, "chart", dest, expected_id=derived) == "chart"
    assert (dest / "chart" / "metadata.json").read_bytes() == before


def test_every_candidate_name_fits_in_bytes_without_splitting_a_character():
    """A file system counts a name's length in bytes: 85 CJK characters are
    255 of them, and a prefix or a number would push past the limit."""
    slug = "\u56fe" * 85
    names = candidate_names(slug, prefix="1234abcd")
    first = [next(names) for _ in range(4)]

    assert first[0] == slug
    assert all(len(os.fsencode(name)) <= 255 for name in first)
    assert first[1].startswith("1234abcd-\u56fe")
    assert first[2].endswith("-2") and first[3].endswith("-3")
    assert len(set(first)) == 4


# ── the services ──────────────────────────────────────────────────────────


def _replace_with_link(folder: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if folder.exists():
        shutil.rmtree(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, folder)


def _personal(db, source: Project, owner: str) -> Project:  # noqa: F811
    from cowork.services.project_give_back import personal_project_for

    alice = _svc(db, ALICE)
    return personal_project_for(alice, owner, source, access=_access(alice))


@pytest.mark.parametrize("level", [".anton", ".anton/artifacts"])
def test_giving_an_artifact_back_refuses_a_link_on_the_way_to_the_source(db, tmp_path, level):  # noqa: F811
    """Before, the move followed the link and gave back whatever the link
    reached, another project's folder included."""
    from cowork.services.project_give_back import give_back_artifact

    alice = _svc(db, ALICE)
    project = alice.create_project("team-work")
    _share(db, project, org=True)
    elsewhere = tmp_path / "another-project"
    _folder(elsewhere / "artifacts", "bobs-chart")
    _owned_artifact(db, project, BOB, "bobs-chart")
    linked = Path(project.path) / level
    _replace_with_link(linked, elsewhere if level == ".anton" else elsewhere / "artifacts")

    with pytest.raises(FolderMoveRefused):
        give_back_artifact(alice, project, "bobs-chart", BOB, access=_access(alice))

    assert (elsewhere / "artifacts" / "bobs-chart" / "index.html").is_file()


@pytest.mark.parametrize("level", [".anton", ".anton/artifacts"])
def test_giving_an_artifact_back_refuses_a_link_on_the_way_to_the_destination(db, tmp_path, level):  # noqa: F811
    """Before, the destination folder was made and moved into through the
    link, so the artifact landed wherever it pointed."""
    from cowork.services.project_give_back import give_back_artifact

    alice = _svc(db, ALICE)
    project = alice.create_project("team-work")
    _share(db, project, org=True)
    _owned_artifact(db, project, BOB, "bobs-chart")
    personal = _personal(db, project, BOB)
    elsewhere = tmp_path / "another-project"
    _replace_with_link(Path(personal.path) / level, elsewhere)

    with pytest.raises(FolderMoveRefused):
        give_back_artifact(alice, project, "bobs-chart", BOB, access=_access(alice))

    assert (Path(project.path) / ".anton" / "artifacts" / "bobs-chart" / "index.html").is_file()
    assert _owner_of(db, project.id, "bobs-chart") == BOB
    assert not any(elsewhere.rglob("index.html"))


def _bobs_task(db, project: Project, slug: str) -> Conversation:  # noqa: F811
    from cowork.services.conversations import ConversationService

    session = ScopedSession(Session(db), _scope(BOB))
    conversation = ConversationService(session).create_conversation(topic="bob", project_id=project.id)
    _owned_artifact(db, project, BOB, slug, conversation_id=conversation.id)
    return conversation


def _rows(db, conversation: Conversation) -> list[tuple[UUID, str]]:  # noqa: F811
    with Session(db) as raw:
        return sorted(
            (row.project_id, row.ref)
            for row in raw.exec(select(TaskObject).where(TaskObject.conversation_id == conversation.id)).all()
        )


@pytest.mark.parametrize("end", ["source", "destination"])
def test_a_task_move_moves_nothing_and_retargets_nothing_through_a_linked_artifacts_folder(db, tmp_path, end):  # noqa: F811
    from cowork.services.task_objects import TaskObjectService

    bob = _svc(db, BOB)
    source = bob.create_project("from")
    dest = bob.create_project("to")
    conversation = _bobs_task(db, source, "chart")
    elsewhere = tmp_path / "another-project"
    if end == "source":
        _folder(elsewhere / "artifacts", "chart")
        _replace_with_link(Path(source.path) / ".anton", elsewhere)
    else:
        _replace_with_link(Path(dest.path) / ".anton", elsewhere)
    before = _rows(db, conversation)

    session = ScopedSession(Session(db), _scope(BOB))
    moved = TaskObjectService(session).relocate_to_project(
        session.get(Conversation, conversation.id), session.get(Project, source.id), session.get(Project, dest.id)
    )

    assert moved == 0
    assert _rows(db, conversation) == before == [(source.id, "chart")]
    if end == "source":
        assert (elsewhere / "artifacts" / "chart" / "index.html").is_file()
    else:
        assert not any(elsewhere.rglob("index.html"))


def test_a_task_move_skips_an_artifact_whose_folder_is_a_link_and_keeps_its_row(db, tmp_path):  # noqa: F811
    from cowork.services.task_objects import TaskObjectService

    bob = _svc(db, BOB)
    source = bob.create_project("from")
    dest = bob.create_project("to")
    conversation = _bobs_task(db, source, "chart")
    _replace_with_link(Path(source.path) / ".anton" / "artifacts" / "chart", tmp_path / "another-project")

    session = ScopedSession(Session(db), _scope(BOB))
    moved = TaskObjectService(session).relocate_to_project(
        session.get(Conversation, conversation.id), session.get(Project, source.id), session.get(Project, dest.id)
    )

    assert moved == 0
    assert _rows(db, conversation) == [(source.id, "chart")]
    assert not (Path(dest.path) / ".anton" / "artifacts" / "chart").exists()


def test_a_task_move_lands_beside_a_dangling_link_and_follows_the_folder(db):  # noqa: F811
    from cowork.services.task_objects import TaskObjectService

    bob = _svc(db, BOB)
    source = bob.create_project("from")
    dest = bob.create_project("to")
    conversation = _bobs_task(db, source, "chart")
    dest_artifacts = Path(dest.path) / ".anton" / "artifacts"
    dest_artifacts.mkdir(parents=True, exist_ok=True)
    os.symlink(Path(dest.path) / "nowhere", dest_artifacts / "chart")

    session = ScopedSession(Session(db), _scope(BOB))
    moved = TaskObjectService(session).relocate_to_project(
        session.get(Conversation, conversation.id), session.get(Project, source.id), session.get(Project, dest.id)
    )

    landed = f"{str(conversation.id)[:8]}-chart"
    assert moved == 1
    assert _rows(db, conversation) == [(dest.id, landed)]
    assert (dest_artifacts / landed / "index.html").is_file()
    assert _owner_of(db, dest.id, landed) == BOB


def _bobs_workspace(project: Project, conversation: Conversation) -> Path:
    workspace = Path(project.path) / "conversations" / str(conversation.id)
    (workspace / ".anton").mkdir(parents=True)
    (workspace / "notes.md").write_text("bob's notes")
    return workspace


def test_a_conversation_whose_workspace_cant_move_stays_with_it(db, tmp_path):  # noqa: F811
    """Before, the failed workspace move was swallowed and the conversation
    went to the destination anyway, so a project delete removed its
    workspace with the old project."""
    from cowork.services.project_give_back import give_back_conversation

    alice = _svc(db, ALICE)
    project = alice.create_project("team-work")
    _share(db, project, org=True)
    conversation = _bobs_task(db, project, "chart")
    _bobs_workspace(project, conversation)
    personal = _personal(db, project, BOB)
    _replace_with_link(Path(personal.path) / "conversations", tmp_path / "another-project")

    session = ScopedSession(Session(db), _scope(ALICE))
    with pytest.raises(FolderMoveRefused):
        give_back_conversation(
            ProjectService(session),
            session.get(Conversation, conversation.id),
            session.get(Project, project.id),
            session.get(Project, personal.id),
        )

    with Session(db) as raw:
        assert raw.get(Conversation, conversation.id).project_id == project.id
    assert _rows(db, conversation) == [(project.id, "chart")]
    assert (Path(project.path) / "conversations" / str(conversation.id) / "notes.md").is_file()
    assert not any((tmp_path / "another-project").iterdir())


@pytest.mark.parametrize("fail_first_verification", [False, True])
def test_a_conversation_given_back_takes_its_workspace(db, monkeypatch, fail_first_verification):  # noqa: F811
    from cowork.services.project_give_back import give_back_conversation

    alice = _svc(db, ALICE)
    project = alice.create_project("team-work")
    _share(db, project, org=True)
    conversation = _bobs_task(db, project, "chart")
    _bobs_workspace(project, conversation)
    personal = _personal(db, project, BOB)
    workspace = Path(personal.path) / "conversations" / str(conversation.id)
    real_lstat = artifact_move.dir_lstat
    failed = False

    def transient_error(parent, name):
        nonlocal failed
        if fail_first_verification and not failed and parent.path / name == workspace and workspace.is_dir():
            failed = True
            raise OSError(errno.EIO, "Input/output error")
        return real_lstat(parent, name)

    monkeypatch.setattr(artifact_move, "dir_lstat", transient_error)

    session = ScopedSession(Session(db), _scope(ALICE))
    give_back_conversation(
        ProjectService(session),
        session.get(Conversation, conversation.id),
        session.get(Project, project.id),
        session.get(Project, personal.id),
    )

    assert failed == fail_first_verification
    assert (workspace / "notes.md").read_text() == "bob's notes"
    with Session(db) as raw:
        assert raw.get(Conversation, conversation.id).project_id == personal.id
    assert not (Path(project.path) / "conversations" / str(conversation.id)).exists()
    assert (Path(personal.path) / ".anton" / "artifacts" / "chart").is_dir()


def test_a_conversation_given_back_again_joins_the_workspace_already_there(db):  # noqa: F811
    """A conversation given back, then moved back by its owner, can run turns
    in the shared project again, so both projects hold a workspace for it.
    Its files join the one already there (what is there wins), and it moves.
    Refused, it held up the project's delete for good."""
    from cowork.services.project_give_back import give_back_conversation

    alice = _svc(db, ALICE)
    project = alice.create_project("team-work")
    _share(db, project, org=True)
    conversation = _bobs_task(db, project, "chart")
    workspace = _bobs_workspace(project, conversation)
    (workspace / "later.md").write_text("after the move back")
    personal = _personal(db, project, BOB)
    there = Path(personal.path) / "conversations" / str(conversation.id)
    there.mkdir(parents=True)
    (there / "earlier.md").write_text("from before")
    (there / "notes.md").write_text("kept")

    session = ScopedSession(Session(db), _scope(ALICE))
    give_back_conversation(
        ProjectService(session),
        session.get(Conversation, conversation.id),
        session.get(Project, project.id),
        session.get(Project, personal.id),
    )

    assert (there / "earlier.md").read_text() == "from before"
    assert (there / "notes.md").read_text() == "kept"
    assert (there / "later.md").read_text() == "after the move back"
    with Session(db) as raw:
        assert raw.get(Conversation, conversation.id).project_id == personal.id


def test_a_conversation_whose_workspace_cant_move_holds_back_nothing_else_of_the_persons(db, tmp_path):  # noqa: F811
    """A person's listing gives back each conversation on its own: one whose
    workspace can't move stays, and their other conversations and their
    schedules still go."""
    from datetime import datetime, timezone

    from cowork.models.schedule import Schedule
    from cowork.services.conversations import ConversationService
    from cowork.services.project_give_back import give_back_stranded, stranded_project_ids
    from test_private_projects import ORG

    project = _svc(db, ALICE).create_project("team-work")
    project_id = project.id
    _share(db, project, users=[BOB])
    bobs = ConversationService(ScopedSession(Session(db), _scope(BOB)))
    stuck = bobs.create_conversation(topic="stuck", project_id=project_id)
    free = bobs.create_conversation(topic="free", project_id=project_id)
    _replace_with_link(Path(project.path) / "conversations" / str(stuck.id), tmp_path / "another-project")
    with Session(db) as raw:
        raw.add(Schedule(
            title="bob", prompt="hi", cadence="daily", next_run_at=datetime.now(timezone.utc),
            project_id=project_id, model="m", org_id=ORG, created_by=BOB,
        ))
        raw.commit()

    _share(db, project)
    bob = _svc(db, BOB)
    assert give_back_stranded(bob, stranded_project_ids(bob, {p.id for p in bob.list_projects()}), access=_access(bob)) == 1

    with Session(db) as raw:
        assert raw.get(Conversation, stuck.id).project_id == project_id
        personal = raw.get(Project, raw.get(Conversation, free.id).project_id)
        assert personal.display_name == "personal-team-work"
        assert {schedule.project_id for schedule in raw.exec(select(Schedule)).all()} == {personal.id}


def test_a_task_move_that_cant_look_for_one_artifact_still_moves_the_others(db, monkeypatch):  # noqa: F811
    """An error reading one name leaves that row pointing at it; it no longer
    stops the move after some folders went, with their rows left behind."""
    from cowork.services import task_objects
    from cowork.services.task_objects import TaskObjectService

    bob = _svc(db, BOB)
    source = bob.create_project("from")
    dest = bob.create_project("to")
    conversation = _bobs_task(db, source, "chart")
    _owned_artifact(db, source, BOB, "table", conversation_id=conversation.id)
    real_is_absent = task_objects.is_absent

    def unreadable(folder, name):
        if name == "chart":
            raise OSError(errno.EIO, "Input/output error")
        return real_is_absent(folder, name)

    monkeypatch.setattr(task_objects, "is_absent", unreadable)

    session = ScopedSession(Session(db), _scope(BOB))
    moved = TaskObjectService(session).relocate_to_project(
        session.get(Conversation, conversation.id), session.get(Project, source.id), session.get(Project, dest.id)
    )

    assert moved == 1
    assert _rows(db, conversation) == sorted([(source.id, "chart"), (dest.id, "table")])
    assert (Path(source.path) / ".anton" / "artifacts" / "chart" / "index.html").is_file()
    assert (Path(dest.path) / ".anton" / "artifacts" / "table" / "index.html").is_file()


@pytest.mark.skipif(os.name == "nt", reason="the stray-skill check tells a skill from a link, which needs links")
def test_a_stray_skill_never_moves_through_a_linked_drafts_folder(tmp_path):
    from cowork.services.task_objects import finalize_turn_skill_drafts

    project = tmp_path / "project"
    stray = project / "skills" / "my-skill"
    stray.mkdir(parents=True)
    (stray / "SKILL.md").write_text("---\nname: my-skill\ndescription: d\n---\nbody")
    elsewhere = tmp_path / "another-project"
    _replace_with_link(project / ".anton", elsewhere)

    finalize_turn_skill_drafts(project, {}, set())

    assert (stray / "SKILL.md").is_file()
    assert not any(elsewhere.rglob("SKILL.md"))



@pytest.mark.skipif(os.name == "nt", reason="the stray-skill check tells a skill from a link, which needs links")
def test_a_stray_skill_is_never_taken_out_of_a_linked_skills_folder(tmp_path):
    from cowork.services.task_objects import finalize_turn_skill_drafts

    project = tmp_path / "project"
    project.mkdir()
    elsewhere = tmp_path / "another-project"
    stray = elsewhere / "my-skill"
    stray.mkdir(parents=True)
    (stray / "SKILL.md").write_text("---\nname: my-skill\ndescription: d\n---\nbody")
    os.symlink(elsewhere, project / "skills")

    finalize_turn_skill_drafts(project, {}, set())

    assert (stray / "SKILL.md").is_file()
    assert not (project / ".anton" / "skill_drafts" / "my-skill").exists()


def test_a_stray_skill_whose_name_is_taken_in_drafts_takes_the_next_name(tmp_path):
    from cowork.services.task_objects import _relocate_stray_skills

    project = tmp_path / "project"
    stray = project / "skills" / "my-skill"
    stray.mkdir(parents=True)
    (stray / "SKILL.md").write_text("new")
    taken = project / ".anton" / "skill_drafts" / "my-skill"
    taken.mkdir(parents=True)
    (taken / "SKILL.md").write_text("older draft")

    _relocate_stray_skills(project, ["my-skill"])

    assert (taken / "SKILL.md").read_text() == "older draft"
    assert (project / ".anton" / "skill_drafts" / "my-skill-2" / "SKILL.md").read_text() == "new"
    assert not stray.exists()


# ── the routes ────────────────────────────────────────────────────────────


def _alices_shared_project(client, org) -> dict:  # noqa: F811
    created = _create(client, org, ALICE)
    _share_row(org, created["id"], ALICE, everyone=True)
    return created


class _Made(NamedTuple):
    id: UUID
    path: str


def _bobs_personal(org: str, created: dict) -> _Made:  # noqa: F811
    from cowork.services.project_give_back import personal_project_for

    session = ScopedSession(Session(_engine()), TenantScope(org_mode=True, org_id=org, user_id=ALICE))
    try:
        service = ProjectService(session)
        personal = personal_project_for(service, BOB, service.get_project(UUID(created["id"])), access=_access(service))
        return _Made(id=personal.id, path=personal.path)
    finally:
        session.close()


def test_a_project_delete_gives_back_beside_a_dangling_link(client, org):  # noqa: F811
    """The case a partial fix fails: a broken link at the first free name
    made the delete answer 500 before."""
    created = _alices_shared_project(client, org)
    _project_root_artifact(created, org, BOB, "bobs-chart")
    personal = _bobs_personal(org, created)
    artifacts = Path(personal.path) / ".anton" / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    os.symlink(Path(personal.path) / "nowhere", artifacts / "bobs-chart")

    deleted = client.delete(f"/api/v1/projects/{created['id']}", headers=_h(org, ALICE))

    assert deleted.status_code == 204, deleted.text
    landed = f"{str(personal.id)[:8]}-bobs-chart"
    assert (artifacts / landed / "index.html").is_file()
    assert (artifacts / "bobs-chart").is_symlink()


def test_a_project_delete_stops_with_a_message_when_work_cant_move(client, org, tmp_path):  # noqa: F811
    created = _alices_shared_project(client, org)
    _project_root_artifact(created, org, BOB, "bobs-chart")
    personal = _bobs_personal(org, created)
    _replace_with_link(Path(personal.path) / ".anton", tmp_path / "another-project")

    refused = client.delete(f"/api/v1/projects/{created['id']}", headers=_h(org, ALICE))

    assert refused.status_code == 409, refused.text
    assert "was not deleted" in refused.json()["detail"]
    with Session(_engine()) as raw:
        assert raw.get(Project, UUID(created["id"])) is not None
    assert (Path(created["path"]) / ".anton" / "artifacts" / "bobs-chart" / "index.html").is_file()
    assert not any((tmp_path / "another-project").iterdir())


def test_a_project_delete_answers_503_when_the_file_store_fails(client, org, monkeypatch):  # noqa: F811
    created = _alices_shared_project(client, org)
    _project_root_artifact(created, org, BOB, "bobs-chart")

    def fail(*_args):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(artifact_move, "dir_rename", fail)
    failed = client.delete(f"/api/v1/projects/{created['id']}", headers=_h(org, ALICE))

    assert failed.status_code == 503, failed.text
    assert "Try again" in failed.json()["detail"]
    with Session(_engine()) as raw:
        assert raw.get(Project, UUID(created["id"])) is not None


def test_giving_back_an_artifact_that_changed_after_it_was_found_moves_nothing(client, org, monkeypatch):  # noqa: F811
    """The return finds the artifact by id, then moves it in a unit of its
    own; the folder must still hold that artifact there. Before, the move
    answered 200 with whatever then sat at the folder's name."""
    from cowork.api.v1.endpoints import artifacts as artifacts_ep

    created = _alices_shared_project(client, org)
    _project_root_artifact(created, org, BOB, "bobs-chart")
    artifacts = Path(created["path"]) / ".anton" / "artifacts"
    artifact_id = uuid4()
    metadata = json.loads((artifacts / "bobs-chart" / "metadata.json").read_text())
    (artifacts / "bobs-chart" / "metadata.json").write_text(json.dumps({**metadata, "id": str(artifact_id)}))
    real_resolve = artifacts_ep.resolve_artifact_for_request

    def swap():
        os.rename(artifacts / "bobs-chart", artifacts / "kept")
        _folder(artifacts, "bobs-chart", artifact_id=uuid4())

    async def resolve_then_swap(*args, **kwargs):
        found = await real_resolve(*args, **kwargs)
        # Off the event loop, as a pod's write would be.
        await asyncio.to_thread(swap)
        return found

    monkeypatch.setattr(artifacts_ep, "resolve_artifact_for_request", resolve_then_swap)
    res = client.post(
        f"/api/v1/projects/{created['id']}/artifacts/{artifact_id.hex}/remove",
        json={"action": "return"},
        headers=_h(org, ALICE),
    )

    assert res.status_code == 404, res.text
    assert (artifacts / "bobs-chart" / "index.html").is_file()
    assert (artifacts / "kept" / "index.html").is_file()
