"""What a publish into a project's own Library folder reads and keeps: the
re-read that ties the replace to the very file it checked, the attributes
of the file it replaces, the images it copies, and the reads a start, a list
and an Undo make of the folder."""

import errno
import logging
import os
import sqlite3
import sys
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.exc import OperationalError

from cowork.common import paths
from cowork.factory import library, library_actions, library_purge, watched_files
from cowork.factory.contract import LIBRARY_MAX_FILE_BYTES
from cowork.factory.library_action_contracts import LibraryActionPage, LibraryActionRequest
from cowork.factory.write_path import write_transaction
from tests.factory.test_library_own_folder_files import _edit, _listed, _own_folder, _pending, _versions
from tests.factory.test_library_project_folder import (  # noqa: F401  (earlier_pages is a fixture)
    OWNER,
    PNG,
    _delete_archived,
    _keeps_file,
    _put,
    _row,
    _save,
    _set_folder,
    _store_page,
    earlier_pages,
)
from tests.test_dir_atomic_write import ATTRIBUTES, attribute, set_attribute

POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="folder descriptors on POSIX")


@pytest.fixture
def swapping_volume(tmp_path) -> None:
    """Skip unless the volume under ``tmp_path`` swaps two names in one step
    (``dir_swap``), as APFS and ext4 do, which the re-read after the swap
    needs."""
    probe = tmp_path / "swap probe"
    probe.mkdir()
    (probe / "a").write_bytes(b"a")
    (probe / "b").write_bytes(b"b")
    try:
        with paths.pinned_dir(probe) as folder:
            paths.dir_swap(folder, "a", "b")
    except OSError as error:
        if error.errno not in paths.NO_EXCLUSIVE_PUBLISH_ERRNOS:
            raise
        pytest.skip("The volume can't swap two names in one step")
    finally:
        for name in ("a", "b"):
            (probe / name).unlink()
        probe.rmdir()


def _save_in_place(*, file: Path, body: bytes) -> None:
    """Save ``body`` to ``file`` as an editor that writes in place does."""
    with open(file, "r+b") as stream:
        stream.truncate(0)
        stream.write(body)


def _the_editor_saves_after_the_last_check(*, monkeypatch, file: Path, body: bytes, how: str) -> list[str]:
    """Have the person's editor save ``body`` to ``file`` right after the
    write's first read of that file lets it replace the file, so the save
    lands between that read and the rename. Returns the names that each read
    in the file's folder checked."""
    holds = library._holds_bytes_that
    read: list[str] = []

    def then_the_editor_saves(*, folder, name, check):
        allowed = holds(folder=folder, name=name, check=check)
        if folder.path == file.parent:
            read.append(name)
            if len(read) == 1:
                (_edit if how == "renames-its-file-over-it" else _save_in_place)(file=file, body=body)
        return allowed

    monkeypatch.setattr(library, "_holds_bytes_that", then_the_editor_saves)
    return read


# --- The re-read that ties the replace to the very file it checked -----------


@pytest.mark.usefixtures("swapping_volume")
@pytest.mark.parametrize("how", ["renames-its-file-over-it", "writes-in-place"])
def test_an_editor_save_that_lands_between_the_publishs_last_read_and_its_rename_stays(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, how,
):
    """The coordinator saves a listed context.md, and the publish finds the
    file holding the version Cowork kept, as it must to replace it. The
    person's editor then saves, after that read and before the rename. The
    publish swaps its copy in and reads the very file the swap took out,
    which holds the person's words, so it swaps that file back: the words
    stay at the page's path, the pending write waits, and the next check
    keeps them as a version. A plain rename in place of the swap would
    replace the words, and no version would hold them."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="context.md", body=b"# Context\n")
    _pending(db_uri=db_uri, page_id=page_id, body=b"# Context\n\nThe coordinator's line.\n")
    words = b"# Context\n\nThe person's own words.\n"

    with monkeypatch.context() as patch:
        read = _the_editor_saves_after_the_last_check(monkeypatch=patch, file=file, body=words, how=how)
        library.publish_pending_page(db_uri=db_uri, page_id=page_id)

    assert read[0] == "context.md" and paths.is_staged_copy(read[1], of="context.md")
    assert file.read_bytes() == words
    assert sorted(entry.name for entry in folder.iterdir()) == ["context.md"]
    assert _row(db_uri=db_uri, page_id=page_id).pending_version is not None
    assert library.check_page_file(db_uri=db_uri, page_id=page_id) == "kept"
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external"), (2, "user"), (3, "external")]
    assert file.read_bytes() == words


@pytest.mark.usefixtures("swapping_volume")
def test_a_save_that_takes_the_path_while_a_publish_swaps_back_stays_beside_it_through_a_delete(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """The window saves a listed note while the person's editor saves it
    twice: once after the publish's first read, which the read after the
    swap finds, and once between the swap and the swap back, which the swap
    back moves out of the note's path. That newer save goes to a name of
    its own beside the note, which no staged copy's clean-up reads. The
    person archives the page and deletes it, and both saves stay."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="notes/plan.md", body=b"# Plan\n")
    _pending(db_uri=db_uri, page_id=page_id, body=b"# Plan\n\nThe window's line.\n")
    first, second = b"# Plan\n\nThe first save.\n", b"# Plan\n\nThe second save.\n"
    swap = paths.dir_swap
    swaps: list[str] = []

    def a_second_save_lands_before_the_swap_back(d, one, other):
        swaps.append(one)
        if len(swaps) == 2:
            _edit(file=file, body=second)
        swap(d, one, other)

    with monkeypatch.context() as patch:
        _the_editor_saves_after_the_last_check(monkeypatch=patch, file=file, body=first, how="renames-its-file-over-it")
        patch.setattr(paths, "dir_swap", a_second_save_lands_before_the_swap_back)
        library.publish_pending_page(db_uri=db_uri, page_id=page_id)

    kept, = (entry for entry in file.parent.iterdir() if entry != file)
    assert (file.read_bytes(), kept.read_bytes()) == (first, second)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    assert _delete_archived(db_uri=db_uri) == 1
    assert {entry.name: entry.read_bytes() for entry in file.parent.iterdir()} == {file.name: first, kept.name: second}


@pytest.mark.usefixtures("swapping_volume")
def test_a_refused_saves_put_back_leaves_an_edit_that_lands_before_its_rename(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, monkeypatch,
):
    """A Save replaced an earlier copy of a page with its head, and its write
    then failed, so the put-back gives the earlier version back. The person's
    editor saves the file after the put-back's read and before its rename:
    the put-back swaps its copy in, finds the person's words in the file the
    swap took out, and swaps them back, so they stay."""
    folder = tmp_path / "notes"
    path = next(path for path in earlier_pages if path.startswith("findings/"))
    file = _put(folder=folder, path=path, body=b"finding v1")
    with write_transaction(db_uri=factory_home.db_uri) as session:
        copy = library.copy_pages_into_folder_in_transaction(
            session=session, project_id=factory_work_item_project, folder=folder,
            store=library.store_library_folder(db_uri=factory_home.db_uri), at=datetime.now(UTC),
        )
    assert file.read_bytes() == b"finding v2"
    words = b"The person's own words."
    _the_editor_saves_after_the_last_check(monkeypatch=monkeypatch, file=file, body=words, how="renames-its-file-over-it")

    copy.put_back()

    assert file.read_bytes() == words
    assert sorted(entry.name for entry in file.parent.iterdir()) == [file.name]


def test_a_refused_saves_put_back_leaves_a_file_the_person_put_at_the_name_with_the_same_bytes(
    factory_home, factory_work_item_project, earlier_pages, tmp_path,
):
    """A Save made a page's file, and its write then failed, so the put-back
    removes the file. Before it does, the person's editor saves the file by
    renaming its own copy over it, with the very same bytes. That file is
    the person's, not the one the copy wrote, so it stays. The put-back
    checks the very file the copy wrote (``file_identity``); a check of the
    bytes alone would remove the person's file."""
    folder = tmp_path / "notes"
    folder.mkdir()
    with write_transaction(db_uri=factory_home.db_uri) as session:
        copy = library.copy_pages_into_folder_in_transaction(
            session=session, project_id=factory_work_item_project, folder=folder,
            store=library.store_library_folder(db_uri=factory_home.db_uri), at=datetime.now(UTC),
        )
    path = next(path for path in earlier_pages if path.startswith("findings/"))
    file = folder / path
    _edit(file=file, body=file.read_bytes())
    theirs = os.lstat(file).st_ino

    copy.put_back()

    assert file.read_bytes() == earlier_pages[path]
    assert os.lstat(file).st_ino == theirs
    left = {str(entry.relative_to(folder)) for entry in folder.rglob("*") if entry.is_file()}
    assert left == {path}


def test_a_refused_saves_put_back_leaves_an_edit_that_lands_before_the_copy_reads_its_files_identity(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, monkeypatch,
):
    """A Save made a page's file. The person's editor renamed its own file
    over it, with other words, right after the copy's write and before the
    copy read the file's identity, so the copy took the person's file for
    the one it wrote. The Save's write then failed, so the put-back removes
    what the copy made. The person's file holds other bytes than the head
    the copy wrote, so it stays; a check of the identity alone would remove
    it, and no version holds it."""
    folder = tmp_path / "notes"
    folder.mkdir()
    path = next(path for path in earlier_pages if path.startswith("findings/"))
    file = folder / path
    words = b"The person's own words."
    write = library.dir_atomic_write

    def then_the_editor_saves(pinned, name, **options):
        write(pinned, name, **options)
        if name == file.name:
            _edit(file=file, body=words)

    with monkeypatch.context() as patch:
        patch.setattr(library, "dir_atomic_write", then_the_editor_saves)
        with write_transaction(db_uri=factory_home.db_uri) as session:
            copy = library.copy_pages_into_folder_in_transaction(
                session=session, project_id=factory_work_item_project, folder=folder,
                store=library.store_library_folder(db_uri=factory_home.db_uri), at=datetime.now(UTC),
            )

    copy.put_back()

    assert file.read_bytes() == words
    left = {str(entry.relative_to(folder)) for entry in folder.rglob("*") if entry.is_file()}
    assert left == {path}


def _the_person_removes_it_right_after_the_write(*, monkeypatch, file: Path) -> list[bytes]:
    """Have the person remove ``file`` right after Cowork's write of it lands,
    before the publish looks at the name again. Returns the bytes the write
    left there, once it has."""
    write = library.dir_atomic_write
    written: list[bytes] = []

    def then_the_person_removes_it(pinned, name, **options):
        write(pinned, name, **options)
        if pinned.path == file.parent and name == file.name:
            written.append(file.read_bytes())
            file.unlink()

    monkeypatch.setattr(library, "dir_atomic_write", then_the_person_removes_it)
    return written


@pytest.mark.parametrize("by", ["publish", "restore-file"])
def test_a_publish_whose_file_the_person_removes_right_after_its_write_still_counts(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, by,
):
    """The window's save of a listed note, or Restore file of it, writes the
    note's file, and the person removes the file right after the write. The
    write landed, so the publish counts: the pending marker clears and
    Restore file answers no error. A publish that failed there would keep
    the marker, and the next one would write the file again over the
    person's removal."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="notes/plan.md", body=b"# Plan\n")
    _pending(db_uri=db_uri, page_id=page_id, body=b"# Plan\n\nThe window's line.\n")

    with monkeypatch.context() as patch:
        written = _the_person_removes_it_right_after_the_write(monkeypatch=patch, file=file)
        if by == "publish":
            library.publish_pending_page(db_uri=db_uri, page_id=page_id)
        else:
            library.restore_page_file(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, confirmed=False)

    assert written == [b"# Plan\n\nThe window's line.\n"]
    assert _row(db_uri=db_uri, page_id=page_id).pending_version is None
    library.publish_pending_page(db_uri=db_uri, page_id=page_id)
    assert not file.exists()


def test_a_refused_saves_put_back_leaves_a_file_the_copy_could_not_look_at_after_its_write(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, monkeypatch,
):
    """A Save made a page's file, and the person removed it right after the
    write, before the copy looked at the name, so the copy goes on with no
    identity for the file. The person then puts the same bytes back at the
    name, and the Save's write fails. No file matches a missing identity, so
    the put-back leaves the person's file."""
    folder = tmp_path / "notes"
    folder.mkdir()
    path = next(path for path in earlier_pages if path.startswith("findings/"))
    file = folder / path

    with monkeypatch.context() as patch:
        written = _the_person_removes_it_right_after_the_write(monkeypatch=patch, file=file)
        with write_transaction(db_uri=factory_home.db_uri) as session:
            copy = library.copy_pages_into_folder_in_transaction(
                session=session, project_id=factory_work_item_project, folder=folder,
                store=library.store_library_folder(db_uri=factory_home.db_uri), at=datetime.now(UTC),
            )
    file.write_bytes(written[0])

    copy.put_back()

    assert file.read_bytes() == written[0]


@pytest.mark.parametrize("page", ["made-by-cowork", "listed", "in-the-store"])
def test_a_delete_keeps_a_staged_copy_that_holds_no_version_of_the_page_beside_its_file(
    factory_home, factory_work_item_project, tmp_path, page,
):
    """A publish swapped its copy in, and the sidecar died before it read the
    file the swap took out, which held a save the person made after the
    publish's first read. That save sits under the copy's hidden name, beside
    a copy that an earlier crashed publish left, which holds a stored version
    of the page. In a project's own Library folder, the person archives the
    page and deletes it: the copy with the stored version goes, and the save
    gets a visible name of its own beside the file, whether the page's file
    goes or stays. In the store's Library folder, where the page's file goes
    whatever it holds, every staged copy goes with it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    if page == "in-the-store":
        page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
        file = library.store_library_folder(db_uri=db_uri) / project / _row(db_uri=db_uri, page_id=page_id).path
    elif page == "listed":
        folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
        page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="notes/plan.md", body=b"# source\n")
    else:
        folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
        page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
        file = folder / _row(db_uri=db_uri, page_id=page_id).path
    words = b"# source\n\nThe person's save that landed after the publish's first read.\n"
    for body in (b"# source\n", words):
        file.with_name(f"{paths._staged_copy_prefix(file.name)}{uuid4().hex[:16]}.tmp").write_bytes(body)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    assert _delete_archived(db_uri=db_uri) == 1

    left = {entry.name: entry.read_bytes() for entry in file.parent.iterdir()}
    if page == "in-the-store":
        assert left == {}
        return
    kept = {name: body for name, body in left.items() if paths.is_kept_name(name, of=file.name)}
    # A listed file's first version is external. Neither copy is safe to discard.
    assert sorted(kept.values()) == ([b"# source\n", words] if page == "listed" else [words])
    assert left == {**kept, **({file.name: b"# source\n"} if page == "listed" else {})}


@POSIX_ONLY
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root reads any file")
def test_a_delete_keeps_a_staged_copy_it_cannot_read_beside_the_file(factory_home, factory_work_item_project, tmp_path):
    """A staged copy beside a page's file that the sidecar may not read may
    hold the person's words, so the Delete gives it a kept name, as it does a
    copy that holds no version, and the page still goes."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    file = folder / _row(db_uri=db_uri, page_id=page_id).path
    staged = file.with_name(f"{paths._staged_copy_prefix(file.name)}{uuid4().hex[:16]}.tmp")
    staged.write_bytes(b"# source\n")
    staged.chmod(0)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)

    assert _delete_archived(db_uri=db_uri) == 1

    (kept,) = file.parent.iterdir()
    assert paths.is_kept_name(kept.name, of=file.name)
    kept.chmod(0o600)
    assert kept.read_bytes() == b"# source\n"


def test_a_delete_settles_the_next_staged_copy_after_one_that_went_since_its_scan(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Two staged copies sit beside a page's file, and one goes right after
    the Delete scans the folder, as another sidecar's delete of the same
    page would remove it. The Delete skips that one and still gives the
    other, which holds the person's words, a kept name."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    file = folder / _row(db_uri=db_uri, page_id=page_id).path
    words = b"# source\n\nThe person's words.\n"
    # The scan lists entries in no set order, so each copy's name decides which one goes.
    copies = [file.with_name(f"{paths._staged_copy_prefix(file.name)}{digit * 16}.tmp") for digit in "0f"]
    for copy, body in zip(copies, (b"# source\n", words)):
        copy.write_bytes(body)
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    scan = library_purge.dir_scandir

    def one_goes_after_the_scan(pinned):
        with scan(pinned) as found:
            entries = sorted(found, key=lambda entry: entry.name)
        if pinned.path == file.parent and copies[0].exists():
            copies[0].unlink()
        return _Entries(entries)

    monkeypatch.setattr(library_purge, "dir_scandir", one_goes_after_the_scan)

    assert _delete_archived(db_uri=db_uri) == 1

    (kept,) = file.parent.iterdir()
    assert paths.is_kept_name(kept.name, of=file.name) and kept.read_bytes() == words


@pytest.mark.parametrize("failure", ["gone-after-read", "name-too-long"])
def test_a_delete_settles_the_next_copy_when_the_first_publish_fails(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, failure, caplog,
):
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    keep = failure == "name-too-long"
    if keep:
        page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="plan.md", body=b"# Plan\n")
    else:
        page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
        file = folder / _row(db_uri=db_uri, page_id=page_id).path
    for digit in "0f":
        file.with_name(f"{paths._staged_copy_prefix(file.name)}{digit * 16}.tmp").write_bytes(b"editor save")
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    publish = library_purge._publish_set_aside
    attempts = []

    def race(*, folder, aside, name):
        attempts.append(aside)
        if len(attempts) == 1:
            if keep:
                raise OSError(errno.ENAMETOOLONG, "name too long")
            (file.parent / aside).unlink()
        return publish(folder=folder, aside=aside, name=name)

    monkeypatch.setattr(library_purge, "_publish_set_aside", race)
    assert _delete_archived(db_uri=db_uri) == 1
    assert len(attempts) == 2
    assert (file.parent / attempts[0]).exists() is keep
    if keep:
        assert any(record.name == library_purge.logger.name and record.levelno == logging.WARNING
                   and getattr(record, "error_class", None) == "OSError" for record in caplog.records)
    kept, = [f for f in file.parent.iterdir() if paths.is_kept_name(f.name, of=file.name)]
    assert kept.read_bytes() == b"editor save"


class _Entries(list):
    """A list of scanned entries that a ``with`` block takes as ``dir_scandir``'s iterator."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


# --- The replaced file's attributes ------------------------------------------


@ATTRIBUTES
def test_a_publish_over_a_listed_file_keeps_its_extended_attributes(factory_home, factory_work_item_project, tmp_path):
    """A note the person keeps in the folder carries a Finder tag, an
    extended attribute. The window's save replaces the file through a
    rename, and the new file keeps the tag."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="notes/plan.md", body=b"# Plan\n")
    set_attribute(file, b"Red")
    inode = os.lstat(file).st_ino

    _save(db_uri=db_uri, page_id=page_id, body=b"# Plan\n\nThe next step.\n")

    assert file.read_bytes() == b"# Plan\n\nThe next step.\n"
    assert os.lstat(file).st_ino != inode
    assert attribute(file) == b"Red"


# --- The pasted images a publish copies ----------------------------------------


def _stored_image(*, factory_home, project_id: str, data: bytes) -> str:
    """Put an image in the project's ``images/`` in the store's Library folder, as a paste stores it."""
    name = f"{uuid4().hex}.png"
    images = library.store_library_folder(db_uri=factory_home.db_uri) / project_id / library.PASTED_IMAGES_DIRNAME
    images.mkdir(parents=True, exist_ok=True)
    (images / name).write_bytes(data)
    return name


def test_a_stale_marker_restores_a_missing_image_without_replacing_the_listed_file(
    factory_home, factory_work_item_project, tmp_path,
):
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    name = _stored_image(factory_home=factory_home, project_id=project, data=PNG)
    link = library.pasted_image_link(page_path="plan.md", name=name)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="plan.md",
                            body=f"# Plan\n\n![Pasted]({link})\n".encode())
    before = file.stat()
    with write_transaction(db_uri=db_uri) as session:
        page = session.get(library.LibraryPageRow, page_id)
        page.pending_version = page.head_version
        session.add(page)
    image = folder / library.PASTED_IMAGES_DIRNAME / name
    assert not image.exists()
    library.list_pages(db_uri=db_uri, owner_user_id=OWNER, project_id=project)
    assert image.read_bytes() == PNG
    assert file.stat().st_ino == before.st_ino
    assert file.stat().st_mtime_ns == before.st_mtime_ns
    assert _row(db_uri=db_uri, page_id=page_id).pending_version is None


def test_a_publish_reads_no_image_the_folder_already_holds(factory_home, factory_work_item_project, tmp_path, monkeypatch):
    """A page links a pasted image the store holds. Its first publish into
    the project's own Library folder copies the image there. Every later
    publish runs under the writer lock and reads no image byte, since the
    folder's ``images/`` already holds a regular file of the image's size
    under its name."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project)
    name = _stored_image(factory_home=factory_home, project_id=project, data=PNG)
    link = library.pasted_image_link(page_path=_row(db_uri=db_uri, page_id=page_id).path, name=name)
    _save(db_uri=db_uri, page_id=page_id, body=f"# findings\n\n![Pasted]({link})\n".encode())
    copied = folder / library.PASTED_IMAGES_DIRNAME / name
    assert copied.read_bytes() == PNG
    before = os.lstat(copied)
    read = library._image_file
    reads: list[str] = []

    def recorded(*, folder, name):
        reads.append(name)
        return read(folder=folder, name=name)

    monkeypatch.setattr(library, "_image_file", recorded)
    _save(db_uri=db_uri, page_id=page_id, body=f"# findings\n\n![Pasted]({link})\n\nA second line.\n".encode())

    assert reads == []
    assert (copied.read_bytes(), os.lstat(copied).st_ino) == (PNG, before.st_ino)


@POSIX_ONLY
def test_a_publish_still_reads_an_image_whose_copy_kept_its_staged_name(
    factory_home, factory_work_item_project, tmp_path,
):
    """A copy that a crash cut short between its hard link and the unlink of
    its staged name left the image with that second name, which the image
    route refuses. The image's size alone doesn't count it as copied: the
    next publish reads it, finds the image's bytes, and unlinks the staged
    name."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project)
    name = _stored_image(factory_home=factory_home, project_id=project, data=PNG)
    link = library.pasted_image_link(page_path=_row(db_uri=db_uri, page_id=page_id).path, name=name)
    _save(db_uri=db_uri, page_id=page_id, body=f"# findings\n\n![Pasted]({link})\n".encode())
    copied = folder / library.PASTED_IMAGES_DIRNAME / name
    staged = copied.with_name(f"{paths._staged_copy_prefix(name)}{'0' * 16}.tmp")
    os.link(copied, staged)

    _save(db_uri=db_uri, page_id=page_id, body=f"# findings\n\n![Pasted]({link})\n\nA second line.\n".encode())

    assert not staged.exists()
    assert (copied.read_bytes(), os.lstat(copied).st_nlink) == (PNG, 1)


#: A pasted image's name (``IMAGE_ID``) that no store holds.
UNSTORED = f"{'0' * 32}.png"


def _unstored_link(*, page_path: str) -> str:
    return f"![x]({library.pasted_image_link(page_path=page_path, name=UNSTORED)})"


def test_a_publish_that_links_an_image_the_store_lacks_makes_no_images_folder(
    factory_home, factory_work_item_project, tmp_path,
):
    """A note the person keeps at the top of the folder links
    ``images/<32 hex>.png``, as a pasted image's link reads, but the store
    holds no such image. A save of the note publishes it and makes no
    ``images/`` folder, which would stay empty in the person's folder."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    body = f"# To do\n\n{_unstored_link(page_path='todo.md')}\n".encode()
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="todo.md", body=body)

    _save(db_uri=db_uri, page_id=page_id, body=body + b"\nOne more line.\n")

    assert file.read_bytes() == body + b"\nOne more line.\n"
    assert sorted(entry.name for entry in folder.iterdir()) == ["todo.md"]


def test_a_publish_that_links_an_image_over_the_limit_makes_no_images_folder(
    factory_home, factory_work_item_project, tmp_path,
):
    """The store's ``images/`` holds a file under a pasted image's name that
    is over ``LIBRARY_MAX_FILE_BYTES``, which no paste stores. The copy
    leaves it out, so a publish that links it makes no ``images/``."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project)
    name = _stored_image(factory_home=factory_home, project_id=project, data=b"\0" * (LIBRARY_MAX_FILE_BYTES + 1))
    link = library.pasted_image_link(page_path=_row(db_uri=db_uri, page_id=page_id).path, name=name)

    _save(db_uri=db_uri, page_id=page_id, body=f"# findings\n\n![Pasted]({link})\n".encode())

    assert not (folder / library.PASTED_IMAGES_DIRNAME).exists()


@pytest.mark.parametrize("held", ["a-file", pytest.param("a-link", marks=POSIX_ONLY)])
def test_a_save_whose_stores_images_folder_is_not_a_folder_copies_the_pages_and_makes_no_images_folder(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, held,
):
    """The project's ``images/`` in the store's Library folder is a file, or
    a link, which no paste makes and no copy reads through. A page links a
    pasted image there all the same. The Save copies the pages and makes no
    ``images/`` in the new folder."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    path = next(path for path in earlier_pages if path.startswith("findings/"))
    page_id, = (page_id for (page_id,) in factory_home.rows(
        sql="SELECT page_id FROM library_pages WHERE path = ?", parameters=(path,),
    ))
    _save(db_uri=db_uri, page_id=page_id, body=f"# findings\n\n{_unstored_link(page_path=path)}\n".encode())
    images = library.store_library_folder(db_uri=db_uri) / project / library.PASTED_IMAGES_DIRNAME
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / UNSTORED).write_bytes(PNG)
    if held == "a-file":
        images.write_bytes(b"not a folder")
    else:
        images.symlink_to(elsewhere, target_is_directory=True)
    folder = tmp_path / "notes"
    folder.mkdir()

    with write_transaction(db_uri=db_uri) as session:
        library.copy_pages_into_folder_in_transaction(
            session=session, project_id=project, folder=folder, store=library.store_library_folder(db_uri=db_uri),
            at=datetime.now(UTC),
        )

    assert (folder / path).exists()
    assert not (folder / library.PASTED_IMAGES_DIRNAME).exists()


def test_an_earlier_copy_that_goes_right_before_the_copys_rename_refuses_the_copy(
    factory_home, factory_work_item_project, earlier_pages, tmp_path, monkeypatch,
):
    """An earlier copy of a page sits at its path, and the person removes it
    after the copy's check and before its rename. The read right before the
    rename finds no file it may replace, so the copy refuses with the
    page's path, as for a file that changed."""
    folder = tmp_path / "notes"
    path = next(path for path in earlier_pages if path.startswith("findings/"))
    file = _put(folder=folder, path=path, body=b"finding v1")
    write = library.dir_atomic_write

    def removed_first(pinned, name, **options):
        if name == file.name:
            file.unlink()
        write(pinned, name, **options)

    monkeypatch.setattr(library, "dir_atomic_write", removed_first)
    with pytest.raises(library.LibraryError) as refused:
        with write_transaction(db_uri=factory_home.db_uri) as session:
            library.copy_pages_into_folder_in_transaction(
                session=session, project_id=factory_work_item_project, folder=folder,
                store=library.store_library_folder(db_uri=factory_home.db_uri), at=datetime.now(UTC),
            )

    assert (refused.value.code, refused.value.details) == ("library_folder_file_exists", {"path": path})
    assert not file.exists()


def test_a_save_whose_pages_link_an_image_the_store_lacks_makes_no_images_folder(
    factory_home, factory_work_item_project, earlier_pages, tmp_path,
):
    """A page's head links ``images/<32 hex>.png`` though the store holds no
    such image. The Save's copy writes the page into the new folder and makes
    no ``images/`` folder there."""
    db_uri = factory_home.db_uri
    path = next(path for path in earlier_pages if path.startswith("findings/"))
    page_id, = (page_id for (page_id,) in factory_home.rows(
        sql="SELECT page_id FROM library_pages WHERE path = ?", parameters=(path,),
    ))
    _save(db_uri=db_uri, page_id=page_id, body=f"# findings\n\n{_unstored_link(page_path=path)}\n".encode())
    folder = tmp_path / "notes"
    folder.mkdir()

    with write_transaction(db_uri=db_uri) as session:
        library.copy_pages_into_folder_in_transaction(
            session=session, project_id=factory_work_item_project, folder=folder,
            store=library.store_library_folder(db_uri=db_uri), at=datetime.now(UTC),
        )

    assert (folder / path).exists()
    assert not (folder / library.PASTED_IMAGES_DIRNAME).exists()


# --- What a start, a list and an Undo read -----------------------------------

#: A folder at depth in the project's own Library folder, as an archive of old notes sits.
DEEP = "archive/2025/q4"


@POSIX_ONLY
def test_the_start_check_opens_each_folder_on_the_way_once_for_all_its_files(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Five listed notes sit three folders down in the project's own Library
    folder. The start check opens the folder and each one on the way to it
    once for all five files, and still keeps the one the person edited while
    the sidecar was down."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    pages = [
        _listed(db_uri=db_uri, project_id=project, folder=folder, path=f"{DEEP}/note {index}.md", body=b"# Note\n")
        for index in range(5)
    ]
    edited_id, edited = pages[2]
    _edit(file=edited, body=b"# Note\n\nEdited while Cowork was closed.\n")
    child = watched_files.open_pinned_child
    opened: list[str] = []

    def recorded(d, name, **options):
        opened.append(name)
        return child(d, name, **options)

    monkeypatch.setattr(watched_files, "open_pinned_child", recorded)
    library.capture_outside_edits(db_uri=db_uri)

    assert opened[:4] == [folder.name, *DEEP.split("/")]
    # The edited file's own check under the writer lock opens the way once more to stamp it and once to read it.
    assert len(opened) == 12
    assert _versions(home=factory_home, page_id=edited_id) == [(1, "external"), (2, "external")]
    assert all(_versions(home=factory_home, page_id=page_id) == [(1, "external")] for page_id, _ in pages[:2])


def test_a_start_check_another_writer_stops_names_the_pages_it_left_unchecked(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog,
):
    """Four listed notes sit in one folder, and the person edited three of
    them while the sidecar was down. The start check keeps the first edit,
    and then another process holds the writer. Its warning names the two
    edited pages it didn't check; the unchanged one was checked with no
    lock. That one is the page the check reads last, so a count of the pages
    after the one the writer stopped at would name three."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    pages = sorted(
        _listed(db_uri=db_uri, project_id=project, folder=folder, path=f"notes/note {index}.md", body=b"# Note\n")
        for index in range(4)
    )
    for _, file in pages[:3]:
        _edit(file=file, body=b"# Note\n\nEdited while Cowork was closed.\n")
    capture = library._capture_outside_edit
    captured: list[str] = []

    def busy_after_the_first(**arguments):
        if captured:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise OperationalError(None, None, error)
        captured.append(arguments["page"].page_id)
        return capture(**arguments)

    monkeypatch.setattr(library, "_capture_outside_edit", busy_after_the_first)
    with caplog.at_level(logging.WARNING, logger=library.__name__):
        library.capture_outside_edits(db_uri=db_uri)

    warning, = (record for record in caplog.records if record.name == library.__name__)
    assert (warning.event, warning.unchecked_pages) == ("factory_library_start_check_busy", 2)
    assert len(captured) == 1


def test_a_list_reads_each_archived_file_again_only_once_it_changed(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Three pages Cowork made in the project's own Library folder sit in
    Archived, and the window lists them again and again. The first list
    reads each file whole to say what its Delete leaves. The next one reads
    none, since no file changed. Once the person edits one, the list reads
    that one alone, and its dialog says the file stays."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    pages = [_store_page(db_uri=db_uri, project_id=project, kind="source") for _ in range(3)]
    for page_id in pages:
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    read = library_purge._whole_file
    reads: list[str] = []

    def recorded(*, folder, name):
        reads.append(name)
        return read(folder=folder, name=name)

    monkeypatch.setattr(library_purge, "_whole_file", recorded)

    assert [_keeps_file(db_uri=db_uri, page_id=page_id) for page_id in pages] == [False, False, False]
    assert len(reads) == 3
    reads.clear()
    assert [_keeps_file(db_uri=db_uri, page_id=page_id) for page_id in pages] == [False, False, False]
    assert reads == []
    edited = folder / _row(db_uri=db_uri, page_id=pages[1]).path
    _edit(file=edited, body=b"# source\n\nThe person's notes.\n")

    assert _keeps_file(db_uri=db_uri, page_id=pages[1])
    assert reads == [edited.name]


def test_a_list_keeps_only_the_digests_it_read_last(factory_home, factory_work_item_project, tmp_path, monkeypatch):
    """A list keeps the digests of the files it read for the next list, up
    to ``_LISTED_DIGESTS_MAX``, and drops the ones read longest ago."""
    monkeypatch.setattr(library_purge, "_listed_digests", OrderedDict())
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    pages = [_store_page(db_uri=db_uri, project_id=project, kind="source") for _ in range(3)]
    for page_id in pages:
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    monkeypatch.setattr(library_purge, "_LISTED_DIGESTS_MAX", 2)
    digest = library_purge._listed_file_digest
    read: list[str] = []

    def recorded(*, folder, name, page_id):
        read.append(page_id)
        return digest(folder=folder, name=name, page_id=page_id)

    monkeypatch.setattr(library_purge, "_listed_file_digest", recorded)

    _keeps_file(db_uri=db_uri, page_id=pages[0])

    assert sorted(read) == sorted(pages)
    assert [page_id for page_id, _ in library_purge._listed_digests] == read[1:]


def test_a_list_keeps_a_digest_it_read_again_over_one_it_read_once(tmp_path, monkeypatch):
    """With room for two digests, a list reads files a and b, then a again,
    which it answers from its digest with no byte read, and then c. The
    digest it dropped for c is b's, the one read longest ago, not a's,
    which the second list used."""
    monkeypatch.setattr(library_purge, "_listed_digests", OrderedDict())
    monkeypatch.setattr(library_purge, "_LISTED_DIGESTS_MAX", 2)
    for name in "abc":
        (tmp_path / f"{name}.md").write_bytes(name.encode())
    read = library_purge._whole_file
    reads: list[str] = []

    def recorded(*, folder, name):
        reads.append(name)
        return read(folder=folder, name=name)

    monkeypatch.setattr(library_purge, "_whole_file", recorded)
    with paths.pinned_dir(tmp_path) as folder:
        for name in "abac":
            library_purge._listed_file_digest(folder=folder, name=f"{name}.md", page_id=name)

    assert reads == ["a.md", "b.md", "c.md"]
    assert [page_id for page_id, _ in library_purge._listed_digests] == ["a", "c"]


def test_a_list_tries_no_publish_while_the_projects_own_folder_is_away(
    factory_home, factory_work_item_project, tmp_path, caplog,
):
    """The project's own Library folder sits on a drive the person
    unplugged, and a save waits behind its pending marker. A list takes no
    writer for it and logs nothing, since the publish can only fail. Once
    the drive is back, the next list publishes it."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    drive = tmp_path / "Work SSD"
    folder = drive / "Team notes"
    folder.mkdir(parents=True)
    _set_folder(db_uri=db_uri, project_id=project, folder=folder)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="notes/x.md", body=b"# First\n")
    unplugged = drive.rename(tmp_path / "Work SSD, unplugged")
    _pending(db_uri=db_uri, page_id=page_id, body=b"# Second\n")

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        for _ in range(3):
            library.list_pages(db_uri=db_uri, owner_user_id=OWNER, project_id=project)

    assert [record.event for record in caplog.records if record.name == library.__name__] == []
    assert _row(db_uri=db_uri, page_id=page_id).pending_version is not None
    unplugged.rename(drive)
    library.list_pages(db_uri=db_uri, owner_user_id=OWNER, project_id=project)
    assert (_row(db_uri=db_uri, page_id=page_id).pending_version, file.read_bytes()) == (None, b"# Second\n")


def test_a_list_still_tries_the_publish_of_a_page_whose_folder_row_names_no_folder(
    factory_home, factory_work_item_project, caplog,
):
    """A project's folder row holds a relative path, which no Library folder
    can be. The list answers all the same and tries the page's publish,
    which logs what is wrong."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id = _store_page(db_uri=db_uri, project_id=project)
    _set_folder(db_uri=db_uri, project_id=project, folder=Path("Team notes"))
    _pending(db_uri=db_uri, page_id=page_id, body=b"# findings\n\nA line.\n")

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        listed = library.list_pages(db_uri=db_uri, owner_user_id=OWNER, project_id=project)

    assert [item.page_id for item in listed] == [page_id]
    assert "factory_library_publish_pending" in [
        record.event for record in caplog.records if record.name == library.__name__
    ]


@POSIX_ONLY
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root reads any folder")
def test_the_start_check_logs_each_page_of_a_folder_it_cannot_read_and_none_of_a_folder_that_went(
    factory_home, factory_work_item_project, tmp_path, caplog,
):
    """The start check reads each folder's files through the folder opened
    once. A folder the sidecar may not read logs a warning for each of its
    pages, and a folder the person removed holds no edit, so it logs
    nothing."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    locked = [
        _listed(db_uri=db_uri, project_id=project, folder=folder, path=f"locked/note {index}.md", body=b"# Note\n")[0]
        for index in range(2)
    ]
    _listed(db_uri=db_uri, project_id=project, folder=folder, path="gone/note.md", body=b"# Note\n")
    (folder / "gone" / "note.md").unlink()
    (folder / "gone").rmdir()
    (folder / "locked").chmod(0o000)
    try:
        with caplog.at_level(logging.WARNING, logger=library.__name__):
            library.capture_outside_edits(db_uri=db_uri)
    finally:
        (folder / "locked").chmod(0o755)

    warnings = [
        (record.event, record.page_id, record.error_class) for record in caplog.records if record.name == library.__name__
    ]
    assert sorted(warnings) == sorted(("factory_library_start_check", page_id, "PermissionError") for page_id in locked)


@POSIX_ONLY
@pytest.mark.skipif(sys.platform != "win32" and os.geteuid() == 0, reason="root reads any file")
def test_the_start_check_logs_a_file_it_cannot_read_and_still_keeps_the_next_files_edit(
    factory_home, factory_work_item_project, tmp_path, caplog,
):
    """Two listed notes share a folder. The sidecar may not read the one
    the check reads first, and the person edited the other while the
    sidecar was down. The start check logs the first and goes on to keep
    the second's edit."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    (locked_id, locked), (edited_id, edited) = sorted(
        _listed(db_uri=db_uri, project_id=project, folder=folder, path=f"notes/note {index}.md", body=b"# Note\n")
        for index in range(2)
    )
    _edit(file=edited, body=b"# Note\n\nEdited while Cowork was closed.\n")
    locked.chmod(0o000)
    try:
        with caplog.at_level(logging.WARNING, logger=library.__name__):
            library.capture_outside_edits(db_uri=db_uri)
    finally:
        locked.chmod(0o644)

    warnings = [
        (record.event, record.page_id, record.error_class) for record in caplog.records if record.name == library.__name__
    ]
    assert warnings == [("factory_library_start_check", locked_id, "PermissionError")]
    assert _versions(home=factory_home, page_id=edited_id) == [(1, "external"), (2, "external")]


@POSIX_ONLY
def test_the_start_check_reads_no_file_through_a_folder_that_became_a_link(
    factory_home, factory_work_item_project, tmp_path, caplog,
):
    """A listed note's folder is now a link to a folder elsewhere, which
    holds an edited copy of the note. The start check opens no folder
    through a link, so it reads no file there: it keeps no version and logs
    nothing, as for a folder that went. The note's next open names the
    link."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, _ = _listed(db_uri=db_uri, project_id=project, folder=folder, path="linked/note.md", body=b"# Note\n")
    elsewhere = (folder / "linked").rename(tmp_path / "elsewhere")
    _edit(file=elsewhere / "note.md", body=b"# Note\n\nEdited elsewhere.\n")
    (folder / "linked").symlink_to(elsewhere, target_is_directory=True)

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        library.capture_outside_edits(db_uri=db_uri)

    assert [record.event for record in caplog.records if record.name == library.__name__] == []
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external")]


def test_the_start_check_keeps_a_file_an_editor_writes_while_the_check_reads_it(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """The person's editor writes a listed note in place while the start
    check reads it with no lock, so the read finds the file changed under it
    and no whole body to hash. The check takes the writer for it all the
    same, as for a file that differs from its head, and that check keeps
    the person's words as a version."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="note.md", body=b"# Note\n")
    words = b"# Note\n\nWritten while the start check read it.\n"
    read = library_purge.read_bounded
    reads: list[int] = []

    def the_editor_writes_meanwhile(fd, size, *rest):
        reads.append(fd)
        if len(reads) == 1:
            _save_in_place(file=file, body=words)
        return read(fd, size, *rest)

    monkeypatch.setattr(library_purge, "read_bounded", the_editor_writes_meanwhile)
    library.capture_outside_edits(db_uri=db_uri)

    assert _versions(home=factory_home, page_id=page_id) == [(1, "external"), (2, "external")]
    assert file.read_bytes() == words


def test_the_start_check_takes_no_writer_for_a_file_over_the_size_limit(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A listed note grew over the size limit while the sidecar was down.
    The start check reads no body of it to compare and takes no writer for
    it, since no version can keep it; its next open names the size."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id, file = _listed(db_uri=db_uri, project_id=project, folder=folder, path="note.md", body=b"# Note\n")
    _edit(file=file, body=b"# Note\n" + b"x" * library.LIBRARY_MAX_BODY_BYTES)
    capture = library._capture_outside_edit
    captured: list[str] = []

    def recorded(**arguments):
        captured.append(arguments["page"].page_id)
        return capture(**arguments)

    monkeypatch.setattr(library, "_capture_outside_edit", recorded)
    library.capture_outside_edits(db_uri=db_uri)

    assert captured == []
    assert _versions(home=factory_home, page_id=page_id) == [(1, "external")]


def test_an_undo_of_an_archive_reads_the_folder_rows_once_and_each_head_once(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """The person archives four pages of a project with its own Library
    folder in one selection and clicks the toast's Undo. The Undo reads the
    Library folders once for all four pages, and each page's head once, for
    its asks and its images alike."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    pages = [_store_page(db_uri=db_uri, project_id=project, kind="findings") for _ in range(4)]
    request = LibraryActionRequest(
        request_id=uuid4(), project_id=project, action="trash",
        pages=[LibraryActionPage(page_id=page_id, head_version=1) for page_id in pages],
    )
    library_actions.apply_action(db_uri=db_uri, owner=OWNER, request=request)
    roots, head = library.library_roots, library._head_body
    calls: list[str] = []

    def roots_read(**arguments):
        calls.append("roots")
        return roots(**arguments)

    def head_read(**arguments):
        calls.append(arguments["page"].page_id)
        return head(**arguments)

    monkeypatch.setattr(library, "library_roots", roots_read)
    monkeypatch.setattr(library_actions, "library_roots", roots_read)
    monkeypatch.setattr(library, "_head_body", head_read)

    undone = library_actions.undo_action(db_uri=db_uri, owner=OWNER, project=project, action_id=request.request_id)

    assert sorted(undone.changed_page_ids) == sorted(pages)
    assert calls.count("roots") == 1
    assert sorted(call for call in calls if call != "roots") == sorted(pages)
