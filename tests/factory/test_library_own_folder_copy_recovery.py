"""Recover interrupted copies on volumes without hard links or exclusive renames."""

import errno
import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tracemalloc
from pathlib import Path
from uuid import uuid4

import pytest

from cowork.common import paths
from cowork.common.paths import rejoined_path
from cowork.factory import library, library_purge, write_path
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from tests.factory.library_own_folder_deletes import (
    SET_ASIDE,
    _Crash,
    _OneInodeNumber,
    _archived_page_in_own_folder,
    _crash_after_the_move,
    _delete_refusal,
    _downgrade_here,
    _files_in,
    _fingerprint,
    _left_in,
    _logged,
    _marker,
    _warnings,
)
from tests.factory.test_factory_lineage import LIBRARY_FOLDER_ROLLBACK
from tests.factory.test_library_own_folder_files import (
    FOLDING_VOLUMES_VAR,
    POSIX_ONLY,
    _edit,
    _factory_alembic,
    _own_folder,
)
from tests.factory.test_library_project_folder import OWNER, _delete_archived, _row, _store_page


def _links_files(place: Path) -> bool:
    """Whether the volume ``place`` is on gives a file a second name by a hard link."""
    probe = place / f"link-{uuid4().hex[:8]}"
    probe.write_bytes(b"")
    try:
        os.link(probe, probe.with_name(f"{probe.name}-2"))
    except OSError as error:
        if error.errno not in paths.NO_EXCLUSIVE_PUBLISH_ERRNOS:
            raise
        return False
    else:
        probe.with_name(f"{probe.name}-2").unlink()
        return True
    finally:
        probe.unlink()


def _no_exclusive_publish(**_arguments) -> None:
    raise OSError(errno.ENOTSUP, "Operation not supported")


def _one_name_per_file(_folder) -> bool:
    """``dir_one_name_per_file`` as exFAT and FAT32 on macOS answer it."""
    return True


@pytest.fixture
def one_name_per_file(monkeypatch) -> None:
    """The settle reads the test's folder as on a volume that gives a file one name only, such as exFAT and FAT32 on
    macOS, the only volumes where a put-back copies a file and a kill can cut the copy short
    (``_remove_cut_short_copies``)."""
    monkeypatch.setattr(library_purge, "dir_one_name_per_file", _one_name_per_file)


@POSIX_ONLY
def test_a_volume_that_links_files_reads_as_one_that_gives_a_file_more_than_one_name(tmp_path, monkeypatch):
    """``dir_one_name_per_file`` asks the volume how many links a file may have. The test's own folder, on a volume
    that links files, such as APFS, answers more than one, and so does a folder with no descriptor, as on Windows. A
    volume that answers no limit, or an error, counts as one that links files. Each folder ``FOLDING_VOLUMES_VAR``
    names on a volume that links no file, such as a mounted exFAT or FAT32 disk image on a Mac, answers one."""
    assert _links_files(tmp_path)
    with paths.pinned_dir(tmp_path) as folder:
        assert not paths.dir_one_name_per_file(folder)
        with monkeypatch.context() as patch:
            patch.setattr(os, "fpathconf", lambda _fd, _name: 1)
            assert paths.dir_one_name_per_file(folder)
            patch.setattr(os, "fpathconf", lambda _fd, _name: -1)
            assert not paths.dir_one_name_per_file(folder)
            patch.setattr(os, "fpathconf", _no_link_limit)
            assert not paths.dir_one_name_per_file(folder)
    assert not paths.dir_one_name_per_file(paths.PinnedDir(None, tmp_path))
    for place in filter(None, os.environ.get(FOLDING_VOLUMES_VAR, "").split(os.pathsep)):
        if not _links_files(rejoined_path(place)):
            with paths.pinned_dir(rejoined_path(place)) as folder:
                assert paths.dir_one_name_per_file(folder)


def _no_link_limit(_fd, _name) -> int:
    raise OSError(errno.EINVAL, "Invalid argument")


@pytest.fixture
def no_link_place(tmp_path, monkeypatch, request, record_property) -> Path:
    """A place for a project's Library folder on a volume with no hard link and no exclusive rename, where the delete
    puts a file back by a copy: a new folder on the first folder ``FOLDING_VOLUMES_VAR`` names whose volume links no
    file, such as a mounted exFAT or FAT32 disk image on a Mac, else ``tmp_path``, with the delete's exclusive publish
    refused as such a volume refuses it, and the volume read as one that gives a file one name only
    (``dir_one_name_per_file``), as such a volume answers. The test's ``no_link_place`` property says which."""
    for place in filter(None, os.environ.get(FOLDING_VOLUMES_VAR, "").split(os.pathsep)):
        if not _links_files(rejoined_path(place)):
            folder = rejoined_path(place) / f"notes-{uuid4().hex[:8]}"
            folder.mkdir()
            request.addfinalizer(lambda: shutil.rmtree(folder, ignore_errors=True))
            record_property("no_link_place", place)
            return folder
    record_property("no_link_place", "tmp_path, with the exclusive publish refused")
    monkeypatch.setattr(library_purge, "dir_publish_exclusively", _no_exclusive_publish)
    monkeypatch.setattr(library_purge, "dir_one_name_per_file", _one_name_per_file)
    return tmp_path


@pytest.mark.parametrize("publish", ["link", "copy"])
@pytest.mark.parametrize("taken", ["name", "kept-name"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_crash_between_a_put_backs_link_or_copy_and_its_unlink_leaves_one_visible_name(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, request, taken, next_run, publish,
):
    """The person edits the file after the window's list was read, so the Delete dialog said the file goes. The
    delete puts the person's edit back by a hard link, or by a copy on a volume with no hard link, such as exFAT,
    then unlinks the hidden name. A crash between the two leaves the hidden name and a visible name on one
    file, or on two files with the same bytes, at the page's name or, when a file took that name meanwhile, at a
    kept name. The next start, Restore, delete or downgrade finds that the visible name holds the hidden file, so it
    unlinks only the hidden name and makes no second kept name of the same bytes."""
    db_uri = factory_home.db_uri
    place = request.getfixturevalue("no_link_place") if publish == "copy" else tmp_path
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=place)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    landed = b"# source\n\nA sync's copy that landed during the delete.\n"
    _edit(file=file, body=words)

    class Crash(BaseException):
        pass

    unlink, check = library_purge._unlink_unless_gone, library_purge._holds_a_stored_version

    def crash_on_the_hidden_name(*, folder, name):
        if SET_ASIDE.fullmatch(name):
            raise Crash
        unlink(folder=folder, name=name)

    def landed_meanwhile(**arguments):
        file.write_bytes(landed)
        return check(**arguments)

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_unlink_unless_gone", crash_on_the_hidden_name)
        if taken == "kept-name":
            patch.setattr(library_purge, "_holds_a_stored_version", landed_meanwhile)
        with pytest.raises(Crash):
            library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    left = _files_in(file.parent)
    [aside] = [name for name in left if SET_ASIDE.fullmatch(name)]
    visible = set(left) - {aside}
    [twin] = [name for name in visible if left[name] == words == left[aside]]
    assert os.path.samefile(file.parent / aside, file.parent / twin) == (publish == "link")

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    elif next_run == "restore":
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    elif next_run == "delete":
        assert _delete_archived(db_uri=db_uri) == 1
    else:
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        assert down.returncode == 0, down.stdout + down.stderr

    left = _files_in(file.parent)
    assert set(left) == visible
    assert all(os.stat(file.parent / name).st_nlink == 1 for name in left)
    if taken == "name":
        assert left == {file.name: words}
    else:
        [kept] = visible - {file.name}
        assert (left[file.name], left[kept]) == (landed, words)


@pytest.mark.parametrize("next_run", ["start", "downgrade"])
def test_a_crash_between_a_put_backs_copy_and_its_unlink_leaves_one_visible_name_for_a_file_over_the_read_limit(
    factory_home, factory_work_item_project, no_link_place, monkeypatch, next_run,
):
    """The person's edit is over the 2 MiB that a page's file may hold (``LIBRARY_MAX_BODY_BYTES``), made after the
    window's list was read, so the Delete dialog said the file goes. The delete puts it back by a copy on a volume with no hard link, such as exFAT, and a crash comes before it unlinks the hidden
    name. The twin check compares the two files whatever their size, so the next start or downgrade unlinks only
    the hidden name, and no kept name of the same bytes appears."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=no_link_place,
    )
    words = b"# source\n\n" + b"The person's long notes.\n" * (LIBRARY_MAX_BODY_BYTES // 24 + 10)
    assert len(words) > LIBRARY_MAX_BODY_BYTES
    _edit(file=file, body=words)
    unlink = library_purge._unlink_unless_gone

    def crash_on_the_hidden_name(*, folder, name):
        if SET_ASIDE.fullmatch(name):
            raise _Crash
        unlink(folder=folder, name=name)

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_unlink_unless_gone", crash_on_the_hidden_name)
        with pytest.raises(_Crash):
            library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    left = _files_in(file.parent)
    [aside] = [name for name in left if SET_ASIDE.fullmatch(name)]
    assert left == {aside: words, file.name: words}

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    else:
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
        assert down.returncode == 0, down.stdout + down.stderr

    assert _files_in(file.parent) == {file.name: words}


def _no_hard_link(*_arguments, **_keywords) -> None:
    raise OSError(errno.ENOTSUP, "Operation not supported")


def _settle_by_copy(*, db_uri: str, page_id: str, next_run: str) -> None:
    """Run the next start, Restore, delete or downgrade in this process, where a put-back goes by a copy: the
    downgrade's hard link is refused, as a volume with no hard link refuses it, and the delete's is refused too where
    the test's place has links (``no_link_place``)."""
    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    elif next_run == "restore":
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    elif next_run == "delete":
        _delete_archived(db_uri=db_uri)
    else:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "link", _no_hard_link)
            _downgrade_here(db_uri=db_uri)


#: How large an edit the memory test puts back by a copy.
LARGE_EDIT_BYTES = 32 << 20


@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_put_back_by_copy_holds_a_chunk_in_memory_whatever_the_files_size(
    factory_home, factory_work_item_project, no_link_place, monkeypatch, record_property, next_run,
):
    """A crash after the delete moved the person's 32 MiB edit aside, then a sync's copy takes the page's name. On a
    volume with no hard link, such as exFAT, the next start, Restore, delete or downgrade puts the edit back beside
    the copy under a kept name by a copy. Each copy creates its file with ``O_EXCL`` before it reads a byte, so the
    taken name costs no read, and it goes a chunk at a time, so what the run holds in memory at its peak stays far
    below the file's size, where a copy of the whole file at once held it twice."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=no_link_place,
    )
    line = b"The person's long notes.\n"
    words = b"# source\n\n" + line * (LARGE_EDIT_BYTES // len(line))
    landed = b"# source\n\nA sync's copy that took the name, other bytes.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    file.write_bytes(landed)

    tracemalloc.start()
    try:
        _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    record_property("peak_bytes", peak)

    left = _files_in(file.parent)
    [kept] = set(left) - {file.name}
    assert (left[file.name], left[kept]) == (landed, words)
    # tracemalloc counts the whole process, so a busy CI worker's other threads add a few MiB (9 MiB seen); a
    # whole-file copy holds at least the file's 32 MiB, so half of it still tells the two apart.
    assert peak < LARGE_EDIT_BYTES // 2, f"the run held {peak >> 20} MiB at its peak"


@pytest.mark.parametrize("meanwhile", ["write-fails", "edit-changes", "sync-takes-the-name"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_put_back_copy_that_stops_between_its_chunks_leaves_the_whole_edit_under_its_hidden_name(
    factory_home, factory_work_item_project, no_link_place, monkeypatch, next_run, meanwhile,
):
    """A crash after the delete moved the person's edit of four chunks aside. On a volume with no hard link, such as
    exFAT, the next start, Restore, delete or downgrade puts it back at the page's name by a copy, and between the
    copy's chunks its write fails, as a disk error or a crash there makes it, or the person's editor writes to the
    moved file, or a sync renames its own file over the part-written copy and then the write fails, on a volume that
    reports one inode number for every file. While the copy is part-written, the whole edit is still under its hidden
    name. A copy that fails or whose source changed removes the file it made, and only that file, compared as it is
    when the copy stops: a new file on exFAT and FAT32 takes another inode number once its first bytes are written.
    The page's marker still records the hidden file, or the downgrade refuses and names it, so the next start or
    downgrade puts the whole edit back, at the page's name or beside the sync's file under a kept name."""
    from alembic.util import CommandError

    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=no_link_place,
    )
    line = b"The person's long notes.\n"
    words = b"# source\n\n" + line * (4 * 65536 // len(line))
    later = b"\nA line the person's editor wrote meanwhile.\n"
    landed = b"# source\n\nA sync's copy that took the name, other bytes.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    marker = _marker(db_uri=db_uri, page_id=page_id)
    during: list[dict[str, bytes]] = []
    fdopen, lstat, fstat = os.fdopen, os.lstat, os.fstat

    class StopsAtItsSecondWrite:
        """A new file's stream whose second write first notes what the folder holds, then fails, lets the person's
        editor write to the moved file, or lets a sync take the name and then fails."""

        def __init__(self, stream) -> None:
            self._stream, self._writes = stream, 0

        def __getattr__(self, name: str):
            return getattr(self._stream, name)

        def __enter__(self):
            return self

        def __exit__(self, *raised) -> None:
            self._stream.__exit__(*raised)

        def write(self, data: bytes) -> int:
            self._writes += 1
            if self._writes == 2:
                during.append(_files_in(file.parent))
                if meanwhile == "edit-changes":
                    with open(file.parent / aside, "ab") as editor:
                        editor.write(later)
                else:
                    if meanwhile == "sync-takes-the-name":
                        synced = file.with_name(".sync-download")
                        synced.write_bytes(landed)
                        synced.replace(file)
                    raise OSError(errno.EIO, "Input/output error")
            return self._stream.write(data)

    def stopping_fdopen(fd, mode="r", *arguments, **keywords):
        stream = fdopen(fd, mode, *arguments, **keywords)
        return StopsAtItsSecondWrite(stream) if "w" in mode else stream

    with monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", stopping_fdopen)
        if meanwhile == "sync-takes-the-name":
            patch.setattr(os, "lstat", lambda *arguments, **keywords: _OneInodeNumber(lstat(*arguments, **keywords)))
            patch.setattr(os, "fstat", lambda fd: _OneInodeNumber(fstat(fd)))
        if next_run == "downgrade":
            with pytest.raises(CommandError) as refused:
                _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)
        else:
            _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)

    [seen] = during
    assert seen[aside] == words
    assert words.startswith(seen[file.name]) and len(seen[file.name]) < len(words)
    edit = words + later if meanwhile == "edit-changes" else words
    taken = {file.name: landed} if meanwhile == "sync-takes-the-name" else {}
    assert _files_in(file.parent) == {aside: edit, **taken}
    assert _marker(db_uri=db_uri, page_id=page_id) == marker
    if next_run == "downgrade":
        reason = (
            "EAGAIN: it changed while the downgrade copied it: run the downgrade again" if meanwhile == "edit-changes"
            else "EIO: fix that error"
        )
        assert f"(page {page_id}, {reason})" in str(refused.value)

    _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run="downgrade" if next_run == "downgrade" else "start")

    left = _files_in(file.parent)
    if taken:
        [kept] = set(left) - {file.name}
        assert (left[file.name], left[kept]) == (landed, edit)
    else:
        assert left == {file.name: edit}
    if next_run != "downgrade":
        assert _marker(db_uri=db_uri, page_id=page_id) is None


@pytest.mark.parametrize("sync", ["renames-its-file-over-it", "removes-it"])
@pytest.mark.parametrize("where", ["name", "kept-name"])
@pytest.mark.parametrize("next_run", ["start", "restore", "delete", "downgrade"])
def test_a_sync_that_takes_a_put_back_copys_name_while_the_copy_runs_never_costs_the_edit(
    factory_home, factory_work_item_project, no_link_place, monkeypatch, next_run, where, sync,
):
    """A crash after the delete moved the person's edit of four chunks aside. On a volume with no hard link, such as
    exFAT, the next start, Restore, delete or downgrade puts it back by a copy: at the page's name (``name``), or under
    a kept name beside a sync's file that already holds the page's name (``kept-name``). Between the copy's chunks, a
    sync renames its own file over the name the copy is writing, or removes it, so the copy's writes go on into a
    file no name holds. Each copy counts only while its name still holds the file it wrote, compared after its last
    write, since a new file on exFAT and FAT32 takes another inode number once its first bytes are written. So the
    hidden name stays, and the put-back goes on as for a name taken before the copy. From the page's name, the edit
    goes back under a kept name beside the sync's file. Where the sync removed its file instead, the start, a
    Restore and the delete's first write settle the hidden file as for a taken name, so the edit gets the free page's
    name, and the downgrade gives it a kept name. From a kept name, the edit stays under its hidden name, which the
    page's marker still records, or the downgrade refuses and names it, as when files have both names. The next start
    or downgrade then puts it back under another kept name."""
    from alembic.util import CommandError

    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(
        db_uri=db_uri, project_id=factory_work_item_project, tmp_path=no_link_place,
    )
    line = b"The person's long notes.\n"
    words = b"# source\n\n" + line * (4 * 65536 // len(line))
    landed = b"# source\n\nA sync's copy that took the name, other bytes.\n"
    synced = b"# source\n\nThe sync's next copy, which it renamed over the put-back.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    marker = _marker(db_uri=db_uri, page_id=page_id)
    before = {file.name: landed} if where == "kept-name" else {}
    if before:
        file.write_bytes(landed)
    took: list[str] = []
    fdopen = os.fdopen

    class TakenAtItsSecondWrite:
        """A new file's stream whose second write first lets a sync take the name the copy writes, once."""

        def __init__(self, stream) -> None:
            self._stream, self._writes = stream, 0

        def __getattr__(self, name: str):
            return getattr(self._stream, name)

        def __enter__(self):
            return self

        def __exit__(self, *raised) -> None:
            self._stream.__exit__(*raised)

        def write(self, data: bytes) -> int:
            self._writes += 1
            if self._writes == 2 and not took:
                [writing] = set(_files_in(file.parent)) - {aside, *before}
                if sync == "removes-it":
                    file.with_name(writing).unlink()
                else:
                    download = file.with_name(".sync-download")
                    download.write_bytes(synced)
                    download.replace(file.with_name(writing))
                took.append(writing)
            return self._stream.write(data)

    def taking_fdopen(fd, mode="r", *arguments, **keywords):
        stream = fdopen(fd, mode, *arguments, **keywords)
        return TakenAtItsSecondWrite(stream) if "w" in mode else stream

    with monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", taking_fdopen)
        if where == "kept-name" and next_run == "downgrade":
            with pytest.raises(CommandError) as refused:
                _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)
        else:
            _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run=next_run)

    [writing] = took
    assert (writing == file.name) if where == "name" else (writing != file.name)
    left = _files_in(file.parent)
    assert words in left.values(), "the edit is gone: its hidden name went while no name held the copy"
    theirs = {writing: synced} if sync == "renames-its-file-over-it" else {}
    if where == "name":
        # The put-back went on past the taken name and gave the edit a visible name.
        [kept] = set(left) - {*theirs, aside}
        assert left == {**theirs, kept: words}
        page_name_again = sync == "removes-it" and next_run in ("start", "restore", "delete")
        assert (kept == file.name) if page_name_again else (kept != file.name)
        if next_run != "downgrade":
            assert _marker(db_uri=db_uri, page_id=page_id) is None
        return
    # Files took both names, so the edit stays under its hidden name for the next run.
    assert left == {**before, **theirs, aside: words}
    if next_run == "downgrade":
        assert f"(page {page_id}, EEXIST: fix that error)" in str(refused.value)
    else:
        assert _marker(db_uri=db_uri, page_id=page_id) == marker

    _settle_by_copy(db_uri=db_uri, page_id=page_id, next_run="downgrade" if next_run == "downgrade" else "start")

    left = _files_in(file.parent)
    [kept] = set(left) - {*before, *theirs}
    assert left == {**before, **theirs, kept: words}
    if next_run != "downgrade":
        assert _marker(db_uri=db_uri, page_id=page_id) is None


# --- Recovery after a crash during a copy -------------------------------------


#: A start, killed (SIGKILL, as a crash or a closed terminal ends it) while it puts a set-aside file back by a copy
#: on a volume with no hard link and no exclusive rename: the sync of the copy, a file of the hidden file's size,
#: cuts it to its first bytes, syncs that, and kills the process, so the page's name keeps that much of the file.
START_KILLED_MID_PUT_BACK_COPY = """
import errno, os, signal, stat, sys

db_uri, size, kept = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
real_fsync = os.fsync


def cut_then_killed(fd):
    info = os.fstat(fd)
    if stat.S_ISREG(info.st_mode) and info.st_size == size:
        os.ftruncate(fd, kept)
        real_fsync(fd)
        os.kill(os.getpid(), signal.SIGKILL)
    real_fsync(fd)


def no_exclusive_publish(**_arguments):
    raise OSError(errno.ENOTSUP, "Operation not supported")


os.fsync = cut_then_killed
from cowork.factory import library_purge

library_purge.dir_publish_exclusively = no_exclusive_publish
library_purge.return_set_aside_files_at_start(db_uri=db_uri)
"""


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL is a POSIX process exit")
@pytest.mark.parametrize("next_run", ["start", "restore", "delete"])
@pytest.mark.parametrize("cut", ["before-its-first-write", "between-two-chunks"])
@pytest.mark.parametrize("held", ["edit", "version"])
def test_a_put_back_copy_cut_short_by_a_kill_goes_and_the_next_settle_puts_the_whole_file_back(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, one_name_per_file, held, cut, next_run,
):
    """A crash after the delete moved the page's file aside, then a start that puts it back by a copy, as on exFAT,
    is killed after the copy created the page's name and before its first write ends, or between two of its chunks.
    The page's name holds an empty file, or the first chunk, with the hidden file's mode. The next start, Restore or
    delete reads that file as the cut-short copy, since all its bytes are the hidden file's first bytes, removes it,
    and puts the whole file back at the page's name, so neither the person's edit nor the page's version is cut. The
    delete then removes a file that holds the page's version and keeps the edit."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    line = b"A line the person keeps in their notes.\n"
    body = b"# source\n\n" + line * (4 * 65536 // len(line))
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source", body=body)
    file = folder / _row(db_uri=db_uri, page_id=page_id).path
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    held_bytes = body + b"\nThe person's own last line.\n" if held == "edit" else body
    if held == "edit":
        _edit(file=file, body=held_bytes)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    kept = 0 if cut == "before-its-first-write" else 65536
    write_path.dispose_engines()

    killed = subprocess.run(
        [sys.executable, "-c", START_KILLED_MID_PUT_BACK_COPY, db_uri, str(len(held_bytes)), str(kept)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120, check=False,
        env=dict(os.environ),
    )

    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    assert _left_in(file.parent) == {aside: held_bytes, file.name: held_bytes[:kept]}
    assert stat.S_IMODE(file.stat().st_mode) == stat.S_IMODE((file.parent / aside).stat().st_mode)
    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
        assert _left_in(file.parent) == {file.name: held_bytes}
    elif next_run == "restore":
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        assert _left_in(file.parent) == {file.name: held_bytes}
    else:
        # The dialog read the cut-short copy, which holds no version, so the person's word is that the file goes.
        assert _delete_refusal(db_uri=db_uri, page_id=page_id, keep_file=False) == (
            "page_file_kept" if held == "edit" else None
        )
        assert _left_in(file.parent) == ({file.name: held_bytes} if held == "edit" else {})
    assert _marker(db_uri=db_uri, page_id=page_id) is None


@POSIX_ONLY
@pytest.mark.parametrize("held", ["edit", "version"])
def test_a_shorter_file_with_another_mode_at_the_pages_name_stays_as_it_is(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, one_name_per_file, held,
):
    """A crash after the delete moved the page's file aside, then a file that holds only the hidden file's first
    bytes takes the page's name, with permission bits a put-back's copy never gives it. Even on a volume that gives a
    file one name only, such as exFAT, it isn't a cut-short copy, so the next start leaves it at the page's name,
    and gives the hidden file back beside it under a kept name, or removes it while it holds a version Cowork
    wrote."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    held_bytes = words if held == "edit" else b"# source\n"
    if held == "edit":
        _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    hidden_mode = stat.S_IMODE((file.parent / aside).stat().st_mode)
    file.write_bytes(held_bytes[:4])
    file.chmod(hidden_mode ^ 0o004)

    library.recover_pending_pages(db_uri=db_uri)

    left = _left_in(file.parent)
    assert left.pop(file.name) == held_bytes[:4]
    if held == "edit":
        [(kept, body)] = left.items()
        assert re.fullmatch(r"[^/]+ \(kept [0-9a-f]{6}\)\.md", kept) and body == words
    else:
        assert left == {}
    assert _marker(db_uri=db_uri, page_id=page_id) is None


@POSIX_ONLY
@pytest.mark.parametrize("next_run", ["start", "restore", "delete"])
@pytest.mark.parametrize("held", ["edit", "version"])
def test_a_shorter_save_at_the_pages_name_stays_on_a_volume_that_links_files(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, held, next_run,
):
    """A crash after the delete moved the page's file aside, then the person's editor saves the file at the page's
    name with its last paragraph cut, with the hidden file's permission bits. On a volume that links files, such as
    APFS, a put-back never copies, so no put-back cut that file short: it is the person's. The next start, Restore or
    Delete leaves it at the page's name byte for byte, and gives the hidden file back beside it under a kept name, or
    removes it while it holds a version Cowork wrote."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    folder = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    assert _links_files(folder)
    first = b"# source\n\nThe first paragraph.\n"
    last = b"\nThe last paragraph, which the person cuts.\n"
    page_id = _store_page(
        db_uri=db_uri, project_id=project, kind="source", body=first + last if held == "version" else b"# source\n",
    )
    file = folder / _row(db_uri=db_uri, page_id=page_id).path
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    if held == "edit":
        _edit(file=file, body=first + last)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    _edit(file=file, body=first)
    file.chmod(stat.S_IMODE((file.parent / aside).stat().st_mode))
    saved = _fingerprint(file=file)

    if next_run == "start":
        library.recover_pending_pages(db_uri=db_uri)
    elif next_run == "restore":
        library.restore_trashed_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    else:
        # The dialog reads the person's shorter file, which holds no version, so it says the file stays.
        assert _delete_refusal(db_uri=db_uri, page_id=page_id) is None
        assert _row(db_uri=db_uri, page_id=page_id) is None

    assert _fingerprint(file=file) == saved
    left = _left_in(file.parent)
    assert left.pop(file.name) == first
    if held == "edit":
        [(kept, body)] = left.items()
        assert re.fullmatch(rf"{re.escape(file.stem)} \(kept [0-9a-f]{{6}}\)\.md", kept) and body == first + last
    else:
        assert left == {}
    if next_run != "delete":
        assert _marker(db_uri=db_uri, page_id=page_id) is None


def _cut_short_copy_at_the_pages_name(*, file: Path, aside: str, held_bytes: bytes) -> None:
    """What a put-back's copy cut short by a kill leaves at the page's name: the hidden file's first bytes, with the
    hidden file's permission bits."""
    file.write_bytes(held_bytes[:4])
    file.chmod(stat.S_IMODE((file.parent / aside).stat().st_mode))


def _no_exclusive_rename(*_arguments) -> None:
    raise OSError(errno.ENOTSUP, "Operation not supported")


@POSIX_ONLY
@pytest.mark.parametrize("rename", ["exclusive", "plain"])
@pytest.mark.parametrize("held", ["edit", "version"])
def test_a_settle_stopped_after_it_moved_a_cut_short_copy_leaves_it_visible_for_the_next_settle_to_remove(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, one_name_per_file, held, rename,
):
    """A put-back's copy cut short at the page's name, then a start that moves it to a new kept name to check it
    again and stops right there, as a crash does. The copy sits under that visible kept name, never under a hidden
    name no marker records, and the page keeps its marker. The next start reads the copy as cut short still, removes
    it, and puts the whole file back at the page's name. A volume with no exclusive rename, such as exFAT and FAT32
    on macOS, moves the copy by a plain rename once no entry has the kept name."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    held_bytes = words if held == "edit" else b"# source\n"
    if held == "edit":
        _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    marker = _marker(db_uri=db_uri, page_id=page_id)
    _cut_short_copy_at_the_pages_name(file=file, aside=aside, held_bytes=held_bytes)

    class Crash(BaseException):
        pass

    check = library_purge._cut_short_copy

    def stopped_at_the_second_check(**arguments):
        if arguments["other"] != file.name:
            raise Crash
        return check(**arguments)

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_cut_short_copy", stopped_at_the_second_check)
        if rename == "plain":
            patch.setattr(library_purge, "dir_rename_exclusively", _no_exclusive_rename)
        with pytest.raises(Crash):
            library.recover_pending_pages(db_uri=db_uri)

    assert _marker(db_uri=db_uri, page_id=page_id) == marker
    left = _left_in(file.parent)
    assert [name for name in left if SET_ASIDE.fullmatch(name)] == [aside]
    assert left.pop(aside) == held_bytes
    [(kept, body)] = left.items()
    assert re.fullmatch(rf"{re.escape(file.stem)} \(kept [0-9a-f]{{6}}\)\.md", kept) and body == held_bytes[:4]

    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(file.parent) == {file.name: held_bytes}
    assert _marker(db_uri=db_uri, page_id=page_id) is None


@POSIX_ONLY
@pytest.mark.parametrize("name", ["free", "taken-again"])
def test_a_file_saved_at_the_pages_name_while_a_settle_checks_a_cut_short_copy_goes_back_to_it(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, one_name_per_file, name,
):
    """A put-back's copy cut short at the page's name, then an editor's save that lands there after the next start
    read the copy as cut short and before it moved it to a kept name. The move takes the saved file, which the check
    there reads as no cut-short copy, so it goes back to the page's name, and the hidden file, which holds the page's
    version, goes. When a sync's file took the page's name again meanwhile, the saved file stays under the kept name,
    with a warning whose JSON log line names it."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    _cut_short_copy_at_the_pages_name(file=file, aside=aside, held_bytes=b"# source\n")
    saved = b"# source\n\nThe person's new words, saved just now.\n"
    synced = b"# source\n\nA sync's copy that landed during the settle.\n"
    check = library_purge._cut_short_copy
    calls = []

    def saved_meanwhile(**arguments):
        calls.append(arguments["other"])
        if len(calls) == 2 and name == "taken-again":
            file.write_bytes(synced)
        found = check(**arguments)
        if len(calls) == 1:
            _edit(file=file, body=saved)
        return found

    monkeypatch.setattr(library_purge, "_cut_short_copy", saved_meanwhile)

    with caplog.at_level(logging.WARNING, logger=library_purge.__name__):
        library.recover_pending_pages(db_uri=db_uri)

    assert calls[0] == file.name and len(calls) == 2
    assert _marker(db_uri=db_uri, page_id=page_id) is None
    left = _left_in(file.parent)
    if name == "free":
        assert left == {file.name: saved}
        assert [record for record in caplog.records if record.name == library_purge.__name__] == []
    else:
        kept = calls[1]
        assert left == {file.name: synced, kept: saved}
        assert [_logged(record) for record in caplog.records if record.name == library_purge.__name__] == [
            {"event": "factory_library_delete_kept_beside", "page_id": page_id, "kept_file": str(file.parent / kept)},
        ]


@POSIX_ONLY
@pytest.mark.parametrize("rename", ["exclusive", "plain"])
def test_a_cut_short_copy_never_moves_over_a_file_that_has_the_kept_name_it_drew(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, caplog, one_name_per_file, rename,
):
    """A put-back's copy cut short at the page's name, and the next start draws for it a kept name that a file of the
    person's already has. The move refuses rather than replace that file, by an exclusive rename or, on a volume with
    none, a look before a plain rename, so the start logs ``EEXIST`` and the page keeps its marker, and nothing in
    the folder changes. A later start draws a free kept name and puts the whole file back."""
    db_uri = factory_home.db_uri
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    _cut_short_copy_at_the_pages_name(file=file, aside=aside, held_bytes=b"# source\n")
    marker = _marker(db_uri=db_uri, page_id=page_id)
    theirs = file.with_name(f"{file.stem} (kept 0a0b0c){file.suffix}")
    theirs.write_bytes(b"The person's own file under a name like a kept one.\n")
    before = _left_in(file.parent)

    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING):
        patch.setattr(library_purge, "kept_name", lambda _name: theirs.name)
        if rename == "plain":
            patch.setattr(library_purge, "dir_rename_exclusively", _no_exclusive_rename)
        library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(file.parent) == before
    assert _marker(db_uri=db_uri, page_id=page_id) == marker
    assert _warnings(caplog=caplog, logger_name=library.__name__) == [
        ("factory_library_start_set_aside", page_id, "EEXIST"),
    ]

    library.recover_pending_pages(db_uri=db_uri)

    assert _left_in(file.parent) == {file.name: b"# source\n", theirs.name: before[theirs.name]}
    assert _marker(db_uri=db_uri, page_id=page_id) is None
