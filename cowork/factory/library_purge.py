"""Delete a Library page for good: an archived page on the user's word, or a deleted to-do's note, and give back
each file a delete left aside."""

import errno
import hashlib
import logging
import os
import re
import secrets
import stat
import threading
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from sqlmodel import Session, col, delete, select

from cowork.common.paths import (
    NO_EXCLUSIVE_PUBLISH_ERRNOS,
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_create_exclusively,
    dir_exists,
    dir_fsync,
    dir_lstat,
    dir_one_name_per_file,
    dir_open,
    dir_publish_exclusively,
    dir_rename,
    dir_rename_exclusively,
    dir_scandir,
    dir_unlink,
    file_identity,
    is_child_name,
    is_kept_name,
    is_legacy_staged_copy,
    is_staged_copy,
    kept_name,
    open_pinned_child,
    read_bounded,
)
from cowork.db.migration_backup import failure_reason
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.dialect import bound_db_uri
from cowork.factory.library import (
    LibraryFolder,
    LibraryRoots,
    PageLocation,
    PageLocationError,
    _ListedFile,
    _location,
    _own_folder,
    _page_folder,
    _store_page_location,
    _warn_and_go_on,
    page_location,
    pages_have_files,
    record_unlisted_file_in_transaction,
    store_file_holds_only,
    store_library_folder,
    untouched_project_page,
)
from cowork.factory.library_contracts import path_key
from cowork.factory.library_folder import walk_skips_folder
from cowork.factory.library_text_index import kick_text_index
from cowork.factory.models import LibraryPageRow, LibraryTraySendRow, MemorySlotVersion, PageBlobRow, PageVersionRow
from cowork.factory.write_path import startup_sessions, write_transaction

logger = logging.getLogger(__name__)


def _stored_versions(*, session: Session, page_id: str) -> frozenset[str]:
    """The sha256 of each of the page's stored versions, whose blobs a delete
    frees once no other version names them (``_delete_rows``)."""
    return frozenset(session.exec(select(PageVersionRow.sha256).where(PageVersionRow.page_id == page_id)).all())


#: Only a session's write or a person's save from the window lets Delete
#: remove the matching file. A match on an outside edit or an automatic
#: log entry alone leaves the file in the person's folder.
_COWORK_WRITERS = ("session", "user")


def _written_by_cowork():
    """The filter of the versions Cowork wrote (``_COWORK_WRITERS``)."""
    return col(PageVersionRow.actor)["kind"].as_string().in_(_COWORK_WRITERS)


def _written_versions(*, session: Session, page_id: str) -> frozenset[str]:
    """The sha256 of each of the page's versions that Cowork wrote
    (``_written_by_cowork``): the bodies whose file a delete or a give-back
    may remove from a project's own Library folder."""
    return frozenset(session.exec(
        select(PageVersionRow.sha256).where(PageVersionRow.page_id == page_id, _written_by_cowork())
    ).all())


def _unlink_unless_gone(*, folder: PinnedDir, name: str) -> None:
    try:
        dir_unlink(folder, name)
    except FileNotFoundError:
        pass


def _sync_folder(*, folder: PinnedDir, page_id: str) -> None:
    """Make the unlinks and renames durable before the write commits: a
    delete's, so a host crash can't bring the file back once its page is
    gone, and a give-back's, so it can't bring back a hidden name once the
    marker that records it is gone (``_settle_marked_file``)."""
    try:
        dir_fsync(folder)
    except OSError as error:
        # A volume that can't sync a folder only loses the unlinks' durability.
        # Raising here would leave the page archived, though its file is gone.
        logger.warning(
            "Could not sync a Library folder after a delete or a give-back",
            extra={"event": "factory_library_delete_sync", "page_id": page_id, "error_class": type(error).__name__},
        )


def _set_aside_name(name: str) -> str:
    """A new hidden name for the page's file ``name`` while the delete checks
    it (``_remove_if_stored``): ``.cowork-purge-``, the first 12 hex digits
    of the SHA-256 of the file's name, ``-``, 16 random hex digits and
    ``.purge``. A listing skips a name that starts with ``.``, and no
    clean-up removes one."""
    return f".cowork-purge-{hashlib.sha256(os.fsencode(name)).hexdigest()[:12]}-{secrets.token_hex(8)}.purge"


#: A name ``_set_aside_name`` makes.
_SET_ASIDE_NAME = re.compile(r"\.cowork-purge-[0-9a-f]{12}-[0-9a-f]{16}\.purge")


class SetAsideMarker(NamedTuple):
    """Where the delete moved a page's file to check it, as the page's row
    records it from the delete's mark (``_mark_the_move``) until the write
    that settles the file: ``set_aside_root`` and ``set_aside_path``.
    Whatever settles the file finds it from these alone, never from the
    folder rows or from where the page's file lives now."""

    #: The project's own Library folder the delete moved the file in,
    #: absolute, as the project's folder row gave it.
    root: Path
    #: The folders from ``root`` down to the one the delete moved the file in.
    folder: tuple[str, ...]
    #: The hidden name the file took there (``_set_aside_name``).
    name: str

    def path(self) -> str:
        """The hidden file's absolute path as the marker records it."""
        return str(self.root.joinpath(*self.folder, self.name))


def _marker(page: LibraryPageRow) -> SetAsideMarker | None:
    """The page's marker, or None while its row records none. A marker no
    mark writes, such as one whose path isn't a hidden name under plain
    folder names, raises ``PageLocationError``, so the page keeps it."""
    if page.set_aside_root is None or page.set_aside_path is None:
        return None
    *folder, name = page.set_aside_path.split("/")
    root = Path(page.set_aside_root)
    if not root.is_absolute() or not all(is_child_name(part) for part in folder) or not _SET_ASIDE_NAME.fullmatch(name):
        raise PageLocationError("a delete's marker that no mark writes")
    # The check above already holds each folder and the name to one bare name,
    # so ``basename`` changes none. It is here because Snyk counts a returned
    # path leaf as a sanitizer and does not count a check that refuses.
    named = []
    for part in folder:
        named.append(os.path.basename(part))
    return SetAsideMarker(root=root, folder=tuple(named), name=os.path.basename(name))


def _clear_marker(page: LibraryPageRow) -> None:
    page.set_aside_root = None
    page.set_aside_path = None


def _page_name(page: LibraryPageRow) -> str:
    """The name of the page's file: the last part of its stored path."""
    name = PurePosixPath(page.path).name
    if not is_child_name(name):
        raise PageLocationError("invalid Library file name")
    return name


def _in_the_markers_folder(*, location: PageLocation | None, marker: SetAsideMarker) -> bool:
    """Whether the page's file still lives in the folder the marker names,
    in the project's own Library folder the delete moved it in. False once no
    project's own Library folder places the page there, as after its
    project's delete, which places it in the store's Library folder, and for
    a page no Library folder places."""
    if location is None or not location.folder.picked:
        return False
    folder = location.folder
    return folder.picked_folder() == marker.root and folder.names[folder.fixed:] == marker.folder


def _whole_file(*, folder: PinnedDir, name: str) -> bytes | None:
    """The bytes of the regular file ``name`` in the pinned folder, read
    through the folder's descriptor following no link, while it is still
    that file, unchanged, once read. None for a link, a folder, a file over
    the size limit and a file that changed while it was read. Any other
    error raises, as a missing file does."""
    try:
        fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    except OSError as error:
        if error.errno == errno.ELOOP:
            return None
        raise
    try:
        read = os.fstat(fd)
        if not stat.S_ISREG(read.st_mode) or read.st_size > LIBRARY_MAX_BODY_BYTES:
            return None
        body = b"".join(read_bounded(fd, read.st_size))
        after = os.fstat(fd)
    finally:
        os.close(fd)
    same = file_identity(read) == file_identity(after) == file_identity(dir_lstat(folder, name))
    return body if same else None


def _holds_a_stored_version(*, folder: PinnedDir, name: str, stored: frozenset[str]) -> bool:
    """Whether ``name`` in the pinned folder is a regular file that holds one
    of the page's stored versions byte for byte (``stored``), read whole and
    unchanged (``_whole_file``). A link, a folder or a file over the size
    limit holds none. Any other error raises, as a missing file does."""
    body = _whole_file(folder=folder, name=name)
    return body is not None and hashlib.sha256(body).hexdigest() in stored


def _unchanged_since(*, folder: PinnedDir, name: str, fd: int, read: os.stat_result) -> None:
    """Raise unless the open file ``fd`` and ``name`` in the pinned folder
    are still the file ``read`` describes, unchanged."""
    if not file_identity(read) == file_identity(os.fstat(fd)) == file_identity(dir_lstat(folder, name)):
        raise OSError(errno.EAGAIN, "The file changed while it was copied", name)


def _publish_set_aside(*, folder: PinnedDir, aside: str, name: str) -> None:
    """Give the file at ``aside`` the name ``name`` only while no entry has
    it: by a hard link or an exclusive rename (``dir_publish_exclusively``),
    or, on a volume with neither, such as exFAT and FAT32 on macOS, by a copy
    to a file created under ``name`` with ``O_EXCL`` before a byte is read
    (``dir_create_exclusively``). The copy goes a chunk at a time, so it
    holds one chunk in memory whatever the file's size, and it counts only
    once it is synced, the file at ``aside`` is still the file it read,
    unchanged (``_unchanged_since``), and ``name`` still holds the copy.
    Only then does ``aside`` go, so a crash mid-copy leaves the whole file
    under its hidden name, and the part of the copy written so far under
    ``name``, which the next settle removes (``_remove_cut_short_copies``).
    A copy that fails part-way, or whose source
    changed meanwhile, removes the file it made and raises, and ``aside``
    stays. A name taken meanwhile, before the copy or while it runs, as a
    sync's rename over the copy takes it, raises ``FileExistsError`` and
    leaves ``aside`` as it is, and so does a copy whose name went while it
    ran. A crash between a
    hard link and the unlink leaves both names on one file, and a crash
    between the copy and the unlink leaves two files with the same bytes,
    which the next settle finds (``_given_back_already``)."""
    try:
        dir_publish_exclusively(root=folder, stage=aside, name=name)
    except OSError as error:
        if error.errno not in NO_EXCLUSIVE_PUBLISH_ERRNOS:
            raise
        fd = dir_open(folder, aside, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        try:
            read = os.fstat(fd)
            if not stat.S_ISREG(read.st_mode):
                raise error
            dir_create_exclusively(
                folder, name, chunks=read_bounded(fd, read.st_size), mode=stat.S_IMODE(read.st_mode),
                check=lambda: _unchanged_since(folder=folder, name=aside, fd=fd, read=read),
            )
        finally:
            os.close(fd)
    _unlink_unless_gone(folder=folder, name=aside)


def _put_back(*, folder: PinnedDir, place: Path, aside: str, name: str, page_id: str) -> None:
    """Put the file at ``aside`` back at ``name``, or at a visible name beside
    it (``kept_name``) when another file took ``name`` meanwhile, so both
    stay, and then the warning ``factory_library_delete_kept_beside`` names
    the kept file's absolute path (``kept_file``). When files hold both
    names, the file stays at ``aside``: the warning
    ``factory_library_delete_set_aside`` names its absolute path
    (``set_aside_file``), and ``FileExistsError`` raises, so the write that
    settles it rolls back and the page's marker still records the file. A
    delete then leaves the page archived, and the sidecar's next start puts
    the file back, and so do a Restore of the page and its next delete while
    the file is where the marker records it. ``place`` is the pinned
    folder's absolute path, which only the warnings name."""
    for target in (name, kept_name(name)):
        try:
            _publish_set_aside(folder=folder, aside=aside, name=target)
        except FileExistsError:
            continue
        if target != name:
            logger.warning(
                "Kept a file the delete checked under a name of its own, since another file took its name meanwhile",
                extra={
                    "event": "factory_library_delete_kept_beside", "page_id": page_id, "kept_file": str(place / target),
                },
            )
        return
    logger.warning(
        "Could not put back a file the delete checked, so it stays under the delete's name",
        extra={"event": "factory_library_delete_set_aside", "page_id": page_id, "set_aside_file": str(place / aside)},
    )
    raise FileExistsError(errno.EEXIST, "Another file took the name and the kept name", name)


def _settle_set_aside(
    *, folder: PinnedDir, place: Path, aside: str, name: str, stored: frozenset[str], page_id: str,
) -> bool:
    """Unlink the file at ``aside`` when it holds one of the page's stored
    versions (``_holds_a_stored_version``), and otherwise put it back
    (``_put_back``). Returns whether it went. A file gone from ``aside``
    meanwhile was settled already, or the person moved it, which makes it
    theirs, and a file that can't be read is put back before the error
    raises."""
    try:
        holds = _holds_a_stored_version(folder=folder, name=aside, stored=stored)
    except FileNotFoundError:
        return True
    except OSError:
        _put_back(folder=folder, place=place, aside=aside, name=name, page_id=page_id)
        raise
    if holds:
        dir_unlink(folder, aside)
        return True
    _put_back(folder=folder, place=place, aside=aside, name=name, page_id=page_id)
    return False


def _spelling_on_disk(*, folder: PinnedDir, name: str) -> str:
    """The name the entry that ``name`` opens has in the pinned folder: on a
    volume that folds case or Unicode form, such as APFS by default, the
    spelling the person gave the file, as ``X.md`` after they renamed
    ``x.md``. Each entry that shares ``name``'s ``path_key`` counts only
    while it is the very entry ``name`` opens, by its ``file_identity``.
    ``name`` itself when the folder lists it, or no other entry is it."""
    with dir_scandir(folder) as entries:
        alike = [entry.name for entry in entries if path_key(path=entry.name) == path_key(path=name)]
    if name in alike:
        return name
    held = file_identity(dir_lstat(folder, name))
    for other in alike:
        try:
            if file_identity(dir_lstat(folder, other)) == held:
                return other
        except FileNotFoundError:
            continue
    return name


def _remove_if_stored(
    *, folder: PinnedDir, place: Path, name: str, aside: str | None, stored: frozenset[str], page_id: str,
) -> bool:
    """Remove the page's file ``name`` only while it holds one of the page's
    versions Cowork wrote (``stored``), and only that file: move whatever
    has the name to ``aside``, the hidden name the page's marker records
    from a write already committed (``_mark_the_move``), by one rename in
    the pinned folder, check the moved file there, and unlink it or put it
    back (``_settle_set_aside``) under the spelling the entry had on disk
    before the move (``_spelling_on_disk``). Returns whether the file went
    or was gone.

    What the check reads is what the unlink removes, since both act on the
    moved file under a name only the delete knows. An editor's save, a sync
    or a rename of the page's folder that lands before the move moves along
    with it, or makes the name a new file that the check reads. One that
    lands after the move writes a new file at ``name``, which the delete never
    touches, and a put-back then takes a visible name beside it. A crash
    leaves the moved file under its hidden name, and the page's marker
    records it, so the sidecar's next start gives it back
    (``return_set_aside_files_at_start``), and so do a Restore of the page
    (``return_set_aside_files_in_transaction``) and the first write of the
    page's next delete (``settle_and_mark_in_transaction``), which find it
    where the marker records it. A missing name, a link and anything else
    but a regular file stay as they are, and so does a regular file with no
    marker to move it under (``aside`` None), one that took the name after
    the delete's mark found none."""
    try:
        if not stat.S_ISREG(dir_lstat(folder, name).st_mode) or aside is None:
            return False
        spelled = _spelling_on_disk(folder=folder, name=name)
        dir_rename(folder, name, folder, aside)
    except FileNotFoundError:
        return True
    return _settle_set_aside(folder=folder, place=place, aside=aside, name=spelled, stored=stored, page_id=page_id)


def _return_set_aside(
    *, folder: PinnedDir, place: Path, aside: str, name: str, stored: frozenset[str], page_id: str,
) -> None:
    """Give the file at ``aside``, which an earlier delete of a page that
    stays left aside, its name back while no entry has it, as the delete
    puts a file back (``_publish_set_aside``), so the page reads its file
    again. When a file took the name, settle it as the delete does
    (``_settle_set_aside``): it goes while it holds one of the page's
    stored versions byte for byte, and else it goes back beside the file
    under a kept name. A file gone from ``aside`` meanwhile stays gone."""
    try:
        _publish_set_aside(folder=folder, aside=aside, name=name)
    except FileExistsError:
        _settle_set_aside(folder=folder, place=place, aside=aside, name=name, stored=stored, page_id=page_id)
    except FileNotFoundError:
        pass


#: How many bytes of each file the twin check (``_same_bytes``) compares at a time.
_COMPARE_CHUNK_BYTES = 1 << 16


def _same_bytes(*, folder: PinnedDir, aside: str, other: str) -> bool:
    """Whether ``other`` and the file at ``aside`` in the pinned folder are
    regular files of one size that hold the very same bytes
    (``_holds_bytes_of``). A link, a folder, a file that changed while it was
    read, and a file that can't be read or is gone hold other bytes, so the
    hidden name stays."""
    return _holds_bytes_of(folder=folder, aside=aside, other=other, cut_short=False)


def _cut_short_copy(*, folder: PinnedDir, aside: str, other: str) -> bool:
    """Whether ``other`` is what a put-back's copy of the file at ``aside``
    leaves when the process ends part-way (``_publish_set_aside``): a
    regular file with the hidden file's permission bits, which the copy
    gives it before its first write, that holds fewer bytes, each the same
    as the hidden file's at the same place, none at all included
    (``_holds_bytes_of``)."""
    return _holds_bytes_of(folder=folder, aside=aside, other=other, cut_short=True)


def _holds_bytes_of(*, folder: PinnedDir, aside: str, other: str, cut_short: bool) -> bool:
    """Whether ``other`` holds the bytes of the file at ``aside`` in the
    pinned folder: all of them, in a file of the same size, or with
    ``cut_short``, the first ones only, in a smaller file with the same
    permission bits (``_cut_short_copy``). Both must be regular files. The
    bytes are compared a chunk at a time whatever their size, each file read
    through the folder's descriptor following no link while it is still that
    file, unchanged, once read. Any error of the read answers False."""
    flags = os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK
    try:
        with ExitStack() as stack:
            held = stack.enter_context(os.fdopen(dir_open(folder, aside, flags), "rb"))
            found = stack.enter_context(os.fdopen(dir_open(folder, other, flags), "rb"))
            before = os.fstat(held.fileno()), os.fstat(found.fileno())
            if not all(stat.S_ISREG(info.st_mode) for info in before):
                return False
            if cut_short:
                if (before[1].st_size >= before[0].st_size
                        or stat.S_IMODE(before[1].st_mode) != stat.S_IMODE(before[0].st_mode)):
                    return False
            elif before[0].st_size != before[1].st_size:
                return False
            remaining = before[1].st_size
            while remaining > 0:
                chunk = held.read(min(remaining, _COMPARE_CHUNK_BYTES))
                if not chunk or chunk != found.read(len(chunk)):
                    return False
                remaining -= len(chunk)
            after = os.fstat(held.fileno()), os.fstat(found.fileno())
            named = dir_lstat(folder, aside), dir_lstat(folder, other)
    except OSError:
        return False
    return all(
        file_identity(read) == file_identity(then) == file_identity(now)
        for read, then, now in zip(before, after, named, strict=True)
    )


def _given_back_already(*, folder: PinnedDir, aside: str, name: str) -> bool:
    """Whether ``name``, or a kept name beside it (``is_kept_name``),
    already holds the file at ``aside``: it is the very file, as a crash
    between a put-back's hard link and its unlink leaves it, or a regular
    file with the very same bytes (``_same_bytes``), as a crash between a
    put-back's copy and its unlink leaves it on a volume with no hard link,
    such as exFAT and FAT32 on macOS (``_publish_set_aside``). Either way
    only the hidden name goes, and no byte is lost. The very file counts
    only while the file at ``aside`` and the other file each have a second
    link, as one file under both names has, since on a volume that reports
    one inode number for every file, as some network drives on Windows do,
    ``os.path.samestat`` reads any two files as one."""
    try:
        held = dir_lstat(folder, aside)
    except FileNotFoundError:
        return False
    with dir_scandir(folder) as entries:
        names = [entry.name for entry in entries if entry.name == name or is_kept_name(entry.name, of=name)]
    for other in names:
        try:
            found = dir_lstat(folder, other)
        except FileNotFoundError:
            continue
        if held.st_nlink > 1 and found.st_nlink > 1 and os.path.samestat(held, found):
            return True
        if found.st_size == held.st_size and _same_bytes(folder=folder, aside=aside, other=other):
            return True
    return False


def _rename_to_kept_name(*, folder: PinnedDir, name: str, kept: str) -> None:
    """Move ``name`` in the pinned folder to the new kept name ``kept``
    (``kept_name``) by one rename that replaces no entry: an exclusive
    rename, or on a volume with none, such as exFAT and FAT32 on macOS, a
    plain rename once no entry has ``kept``, a name only a put-back makes,
    at random. An entry that has ``kept`` raises ``FileExistsError``."""
    try:
        dir_rename_exclusively(folder, name, folder, kept)
        return
    except OSError as error:
        if error.errno not in NO_EXCLUSIVE_PUBLISH_ERRNOS:
            raise
    try:
        dir_lstat(folder, kept)
    except FileNotFoundError:
        dir_rename(folder, name, folder, kept)
        return
    raise FileExistsError(errno.EEXIST, "Another file has the kept name", kept)


def _remove_cut_short_copies(*, folder: PinnedDir, place: Path, aside: str, name: str, page_id: str) -> None:
    """Remove each copy of the file at ``aside`` that a put-back cut short
    left at ``name`` or at a kept name beside it (``_cut_short_copy``), as
    when the process ends after a copy created its file with ``O_EXCL``
    on a volume with no hard link, such as exFAT and FAT32 on macOS
    (``_publish_set_aside``), so the settle that follows puts the whole file
    back there. Every byte such a copy holds is in the hidden file too.
    Each one moves to a new kept name first, by one rename
    (``_rename_to_kept_name``), and is checked again there, so what the
    check reads is what the unlink removes. A file that landed at the name
    meanwhile, as an editor's save, goes back to it while no entry has it,
    and else stays under the kept name, which the warning
    ``factory_library_delete_kept_beside`` names. The kept name is visible,
    and no marker records it, so a crash or an error between the rename and
    the unlink leaves a visible file, which the next settle checks again
    and removes only while it is still a cut-short copy. A kept name taken
    meanwhile raises ``FileExistsError``.

    Only a folder on a volume that gives a file one name only
    (``dir_one_name_per_file``) can hold such a copy, since a put-back
    anywhere else links or renames the file and never copies it. Anywhere
    else, as on APFS, nothing here runs: a shorter file at ``name`` is the
    person's, such as an editor's save that cut the file's last lines, so
    it stays, and the settle that follows gives the hidden file back beside
    it or removes it."""
    if not dir_one_name_per_file(folder):
        return
    with dir_scandir(folder) as entries:
        names = [entry.name for entry in entries if entry.name == name or is_kept_name(entry.name, of=name)]
    for other in names:
        if not _cut_short_copy(folder=folder, aside=aside, other=other):
            continue
        moved = kept_name(name)
        try:
            _rename_to_kept_name(folder=folder, name=other, kept=moved)
        except FileNotFoundError:
            continue
        if _cut_short_copy(folder=folder, aside=aside, other=moved):
            dir_unlink(folder, moved)
            continue
        try:
            _publish_set_aside(folder=folder, aside=moved, name=other)
        except FileExistsError:
            logger.warning(
                "Kept a file saved at a page's name during a settle under a name of its own, as another file took it",
                extra={
                    "event": "factory_library_delete_kept_beside", "page_id": page_id, "kept_file": str(place / moved),
                },
            )


#: What opening the folder a marker names answers when no folder is there
#: under that name: nothing there, a file, or a link the open never follows.
_NO_FOLDER_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})
#: What opening or reading a folder answers when the sidecar may not read
#: it, as a volume's ``.Trashes`` (mode 01333) answers even its owner.
_UNREADABLE_ERRNOS = frozenset({errno.EACCES, errno.EPERM})


class _Holder(NamedTuple):
    """The folder that holds a marker's hidden name, opened."""

    folder: PinnedDir
    #: The folders from the marker's root down to it.
    parts: tuple[str, ...]
    #: Whether it is the folder the marker names, found there before any walk.
    in_its_place: bool


def _left_out(*, error: OSError, parts: tuple[str, ...], kept: tuple[str, ...]) -> bool:
    """Whether a walk leaves out the folder at ``parts`` below a marker's
    root after ``error``: only a folder the sidecar may not open or read
    (``_UNREADABLE_ERRNOS``), as the Library's own walk leaves it out, and
    never the root or a folder on ``kept``, the marker's own path."""
    return parts != kept[:len(parts)] and error.errno in _UNREADABLE_ERRNOS


#: The most entries one walk for a marker's hidden name lists before it
#: gives up (``_holders_below``). The walk holds SQLite's writer the whole
#: time, so it stops well before the Library's own walk would
#: (``LIBRARY_FOLDER_WALK_ENTRY_LIMIT``), which holds no lock.
SET_ASIDE_SEARCH_ENTRY_LIMIT = 200_000


@dataclass
class _Visited:
    """How many entries one walk for a marker's hidden name has listed (``_holders_below``)."""

    entries: int = 0


def _holders_below(
    *, folder: PinnedDir, parts: tuple[str, ...], name: str, kept: tuple[str, ...], visited: _Visited,
) -> Iterator[_Holder]:
    """Each folder that holds ``name``, from ``folder``, at ``parts`` below a
    marker's root, down: the folder, then each folder below it, in name
    order and depth first, each opened through the folder above it following
    no link (``open_pinned_child``) and held open while the caller looks in
    it. The walk enters no link and no junction, and leaves out each folder
    ``walk_skips_folder`` names, as the Library's own walk
    (``walk_library_folder``) does, such as ``.git``, a volume's ``.Trashes``
    and ``node_modules``, and a folder below the root that the sidecar may
    not open or read (``_left_out``). It enters a folder that only the
    Library's own walk leaves out, such as the operator's managed folder, a
    folder past the depth a page's path may have, or one whose name a
    page's path can't hold: a hidden file the person moved there is still
    theirs, so it goes back there as a visible file. Any error of the root
    or of a folder on ``kept``, the marker's own path, raises, and so does
    any other error. The walk runs while the caller holds SQLite's writer,
    so once it has listed more than ``SET_ASIDE_SEARCH_ENTRY_LIMIT``
    entries, it raises ``EFBIG`` and the page keeps its marker. It reads no
    ``.gitignore`` or ``.coworkignore`` file: a hidden file the person moved
    into a folder those files name is still theirs."""
    try:
        holds = dir_exists(folder, name)
        below = []
        with dir_scandir(folder) as entries:
            for entry in entries:
                visited.entries += 1
                if visited.entries > SET_ASIDE_SEARCH_ENTRY_LIMIT:
                    raise OSError(errno.EFBIG, "The Library folder holds more entries than a walk reads", name)
                if (entry.is_dir(follow_symlinks=False) and not entry.is_junction()
                        and not walk_skips_folder(name=entry.name)):
                    below.append(entry.name)
    except OSError as error:
        if not _left_out(error=error, parts=parts, kept=kept):
            raise
        return
    if holds:
        yield _Holder(folder=folder, parts=parts, in_its_place=False)
    for child_name in sorted(below):
        try:
            child = open_pinned_child(folder, child_name)
        except OSError as error:
            if not _left_out(error=error, parts=(*parts, child_name), kept=kept):
                raise
            continue
        try:
            yield from _holders_below(
                folder=child, parts=(*parts, child_name), name=name, kept=kept, visited=visited,
            )
        finally:
            child.close()


class SetAsideElsewhere(OSError):
    """The file a page's marker records isn't at the path the marker records,
    and a Restore or a Delete for good looks nowhere else: only the
    sidecar's start walks the Library folder for it
    (``return_set_aside_files_at_start``). Its ``errno`` is ENOENT."""


def _find_set_aside(*, stack: ExitStack, marker: SetAsideMarker, walk: bool) -> _Holder | None:
    """The folder that holds the marker's hidden name, opened in ``stack``:
    the folder the marker names, when the name is there. Otherwise, with
    ``walk``, the first folder below the marker's root that a walk finds the
    name in (``_holders_below``): its 16 random hex digits make a match the
    delete's own file. None when the walk ends and no folder holds the name,
    as when the move never happened or the person moved or removed the
    file, or moved it into a folder the walk leaves out, and without
    ``walk`` whenever the folder the marker names lacks the name. A root
    that isn't there or can't be opened or read, as on a drive that is
    away, a link at the root, a folder on the marker's path that can't be
    read, and any other error of the walk raise, with or without ``walk``,
    so the page keeps its marker."""
    try:
        place = stack.enter_context(
            _page_folder(folder=_own_folder(folder=marker.root).below(*marker.folder), create=False),
        )
    except OSError as error:
        if error.errno not in _NO_FOLDER_ERRNOS:
            raise
    else:
        if dir_exists(place, marker.name):
            return _Holder(folder=place, parts=marker.folder, in_its_place=True)
        if not walk:
            return None
    root = stack.enter_context(_page_folder(folder=_own_folder(folder=marker.root), create=False))
    if not walk:
        return None
    holders = stack.enter_context(closing(
        _holders_below(folder=root, parts=(), name=marker.name, kept=marker.folder, visited=_Visited()),
    ))
    return next(holders, None)


@contextmanager
def _set_aside_folder(*, marker: SetAsideMarker, page_id: str, walk: bool) -> Iterator[_Holder | None]:
    """``_find_set_aside``, with the folders it opened held open while the
    caller settles the file. When it raises, a warning names the marker's
    root (``library_folder``) and the hidden file's recorded path
    (``set_aside_file``) first, and the error raises, so the page keeps its
    marker. Without ``walk``, a hidden file not at the path the marker
    records gets the warning ``factory_library_set_aside_elsewhere`` with
    the same fields and raises ``SetAsideElsewhere``, so the page keeps its
    marker for the sidecar's next start, whose walk looks for the file."""
    with ExitStack() as stack:
        try:
            found = _find_set_aside(stack=stack, marker=marker, walk=walk)
        except OSError as error:
            logger.warning(
                "Could not look for a file a delete set aside, so the page keeps its marker",
                extra={
                    "event": "factory_library_set_aside_unreachable", "page_id": page_id,
                    "library_folder": str(marker.root), "set_aside_file": marker.path(),
                    "reason": failure_reason(error=error),
                },
            )
            raise
        if found is None and not walk:
            logger.warning(
                "A file a delete set aside isn't where its marker records it, so the page keeps its marker for the "
                "next start",
                extra={
                    "event": "factory_library_set_aside_elsewhere", "page_id": page_id,
                    "library_folder": str(marker.root), "set_aside_file": marker.path(),
                },
            )
            raise SetAsideElsewhere(errno.ENOENT, "The file a delete set aside isn't where its marker records it")
        yield found


def _settle_marked_file(
    *, marker: SetAsideMarker, name: str, stored: frozenset[str] | None, page_id: str, walk: bool,
) -> None:
    """Give back the file the page's marker records (``_set_aside_folder``),
    so the caller's write can clear the marker. ``name`` is the name of the
    page's file. ``stored`` holds the digests of the page's versions Cowork
    wrote while the page's file still lives in the folder the marker names
    (``_in_the_markers_folder``), and is None once it doesn't, as after the
    project's delete. With ``walk``, as only the sidecar's start passes, the
    file counts wherever it is below the marker's root, and a walk that
    finds it nowhere leaves nothing to settle. Without ``walk``, as a
    Restore and a Delete for good pass, it counts only at the path the
    marker records, and anywhere else raises ``SetAsideElsewhere``, so the
    marker stays for the next start.

    First, on a volume that gives a file one name only, such as exFAT, a
    copy that an earlier put-back cut short at ``name`` or a kept name goes
    (``_remove_cut_short_copies``). A crash between the put-back's
    hard link or copy and its unlink left the file under ``name`` or a kept
    name too (``_given_back_already``): only the hidden name goes. In the
    folder the marker names, with ``stored``, the folder is still Cowork's:
    the file goes back at ``name`` first, and when a file took the name, it
    goes while it holds one of ``stored`` and else goes back beside it under
    a kept name (``_return_set_aside``). Anywhere else, as in a kind folder
    the person renamed, or without ``stored``, the file goes back beside
    where it was found, at ``name`` or under a kept name (``_put_back``),
    and nothing unlinks it. Then the folder is synced, so a host crash
    can't bring the hidden name back once the caller's write clears the
    marker (``_sync_folder``). A root that isn't there or can't be read, an
    error of the walk, and files at both ``name`` and the kept name raise,
    so the caller's write rolls back and the marker stays.
    """
    with _set_aside_folder(marker=marker, page_id=page_id, walk=walk) as found:
        if found is None:
            return
        folder, aside = found.folder, marker.name
        place = marker.root.joinpath(*found.parts)
        _remove_cut_short_copies(folder=folder, place=place, aside=aside, name=name, page_id=page_id)
        if _given_back_already(folder=folder, aside=aside, name=name):
            _unlink_unless_gone(folder=folder, name=aside)
        elif not found.in_its_place or stored is None:
            _put_back(folder=folder, place=place, aside=aside, name=name, page_id=page_id)
        else:
            _return_set_aside(folder=folder, place=place, aside=aside, name=name, stored=stored, page_id=page_id)
        _sync_folder(folder=folder, page_id=page_id)


def return_set_aside_files_in_transaction(*, session: Session, page: LibraryPageRow, walk: bool) -> None:
    """Give back the file an earlier delete of the page left under the hidden
    name the page's marker records (``_settle_marked_file``), in the
    caller's write, which holds the writer lock as the delete's own write
    does, and clear the marker. The sidecar's start runs it with ``walk``
    for each page with a marker. A Restore of the page, an Undo of its
    archive and the first write of a Delete for good
    (``settle_and_mark_in_transaction``) run it without, so they look only
    at the path the marker records and never walk the Library folder. So a
    file that a crash, or an error after the move, left under the delete's
    hidden name is a visible file again: the page's file while it sits
    where the page's file lives, or a file of the person's in the folder
    they moved it to. The marker's root and path alone find the file. A root
    that isn't there or can't be read, a file not where the marker records
    it without ``walk`` (``SetAsideElsewhere``), an error of the walk, files
    at both the page's name and the kept name (``FileExistsError``) and any
    other file error raise and leave the marker, so the sidecar's next start
    tries again."""
    marker = _marker(page)
    if marker is None:
        return
    try:
        location = _location(session=session, page=page)
    except PageLocationError:
        location = None
    stored = (
        _written_versions(session=session, page_id=page.page_id)
        if _in_the_markers_folder(location=location, marker=marker) else None
    )
    _settle_marked_file(marker=marker, name=_page_name(page), stored=stored, page_id=page.page_id, walk=walk)
    _clear_marker(page)
    session.add(page)


def return_set_aside_files_at_start(*, db_uri: str) -> None:
    """At start, before a pending write's publish (``recover_pending_pages``
    runs it first): give back the file a delete left under its hidden name,
    which a crash, or a folder that went away after the move, leaves there,
    for each page whose marker records one, archived or not, each in a
    write of its own (``return_set_aside_files_in_transaction``). Only the
    start walks the Library folder for a file not where its marker records
    it. So a page restored from Archived before its next delete reads the
    person's bytes at its file's name, and a pending write never takes a
    name whose file sits aside. Only pages with a marker are read. A root
    that isn't there or can't be read, a file error, or a writer another
    process holds is logged, and the marker stays for the next start; a
    Restore or a Delete for good of the page meanwhile gives the file back
    only while it is where the marker records it."""
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            marked = reader.exec(
                select(LibraryPageRow.page_id).where(col(LibraryPageRow.set_aside_root).is_not(None))
            ).all()
        for page_id in marked:
            with _warn_and_go_on(
                message="Could not give back a file a delete left aside", event="factory_library_start_set_aside",
                page_id=page_id,
            ), writer.begin():
                page = writer.get(LibraryPageRow, page_id)
                if page is not None:
                    return_set_aside_files_in_transaction(session=writer, page=page, walk=True)


def _own_folder_away(*, folder: LibraryFolder) -> bool:
    """Whether ``folder`` is in a project's own Library folder that isn't
    there, as on a drive the person unplugged or after the person moved the
    folder. Cowork never makes that folder, so a page's file in it is out of
    reach, not gone. The folder is opened as the delete opens it, following
    no link below its base, and only ENOENT reads as away: any other error
    is the delete's own to answer."""
    if not folder.picked:
        return False
    try:
        with _page_folder(folder=folder._replace(names=folder.names[:folder.fixed]), create=False):
            return False
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _settle_staged_copy(
    *, folder: PinnedDir, place: Path, staged: str, name: str, stored: frozenset[str], page_id: str,
) -> None:
    """Settle ``staged``, a temporary copy of the page's file ``name``
    (``is_staged_copy``) in a project's own Library folder. A copy that a
    crashed publish left before its rename holds one of the page's stored
    versions (``_holds_a_stored_version``), so it goes. Anything else there
    may be the person's: the file a publish's swap took out right before a
    crash, which may hold a save that landed after the publish's first read
    (``dir_atomic_write``), a copy a crash cut short, a link, a folder, or a
    file the delete can't read. It gets a visible name of its own beside
    ``name`` (``kept_name``), only while no entry has that name
    (``_publish_set_aside``), and the warning
    ``factory_library_delete_kept_beside`` names it (``kept_file``). A kept
    name that another entry took raises ``FileExistsError``, and the copy
    stays where it is. ``place`` is the pinned folder's absolute path, which
    only the warning names."""
    try:
        holds = _holds_a_stored_version(folder=folder, name=staged, stored=stored)
    except FileNotFoundError:
        return
    except OSError:
        # A copy the delete can't read may be the person's, so it stays as theirs.
        holds = False
    if holds:
        _unlink_unless_gone(folder=folder, name=staged)
        return
    kept = kept_name(name)
    try:
        _publish_set_aside(folder=folder, aside=staged, name=kept)
    except FileNotFoundError:
        # The person moved the copy or another process settled it after the read.
        return
    logger.warning(
        "Kept an unrecognized temporary copy beside the Library page",
        extra={"event": "factory_library_delete_kept_beside", "page_id": page_id, "kept_file": str(place / kept)},
    )


def _remove_page_file(
    *, location: PageLocation, page_id: str, keep_file: bool, stored: frozenset[str], aside: str | None = None,
) -> bool:
    """Unlink the page's file, unless ``keep_file``, and settle each
    temporary copy of it beside it (``is_staged_copy``), through the pinned
    folder and following no link. ``stored`` holds the digests of the
    page's session and user versions. In the store's Library folder, the file and each
    temporary copy, including a legacy copy, go whatever they hold. In a project's own Library folder,
    the file goes only while it holds one of them: it moves to ``aside``,
    the hidden name the page's marker records, to be checked
    (``_remove_if_stored``). A temporary copy there goes only while it holds
    one of them too, as a crashed publish's copy does, and anything else
    there, such as the person's file that a publish's swap took out right
    before a crash, gets a kept name beside the page's file
    (``_settle_staged_copy``), whether the file goes or stays. Then sync the
    folder, so the unlinks are durable before the rows go. Returns whether
    the file was kept.

    Only ENOENT reads as already gone, for a name or for a folder on the
    way: a folder on the way that isn't there holds nothing of the page, so
    a kind folder the person deleted never keeps its pages archived. The
    project's own Library folder itself is the one folder that never reads
    so: while it isn't there, as on a drive the person unplugged, the file
    is out of reach and counts as kept (``_own_folder_away``). The delete's
    first write gives back a file an earlier delete left aside before this
    runs (``settle_and_mark_in_transaction``). Any other error raises, so
    the delete answers ``page_file_unwritable`` and the page stays archived:
    a link on the way to the file is refused, not read as gone. With
    ``keep_file``, nothing of the user's is removed, so a folder the delete
    can't open or read, such as one now behind a link or one it may not
    read, holds no temporary copy it can reach: it is logged, and the delete
    goes on.
    """
    kept = keep_file
    picked = location.folder.picked
    try:
        with _page_folder(folder=location.folder, create=False) as folder:
            with dir_scandir(folder) as entries:
                copies = [
                    entry.name for entry in entries
                    if is_staged_copy(entry.name, of=location.name)
                    or (not picked and is_legacy_staged_copy(entry.name, of=location.name))
                ]
            if not kept:
                if picked:
                    kept = not _remove_if_stored(
                        folder=folder, place=location.folder.path(), name=location.name, aside=aside, stored=stored,
                        page_id=page_id,
                    )
                else:
                    _unlink_unless_gone(folder=folder, name=location.name)
            for name in copies:
                if picked:
                    try:
                        _settle_staged_copy(
                            folder=folder, place=location.folder.path(), staged=name, name=location.name,
                            stored=stored, page_id=page_id,
                        )
                    except OSError as error:
                        if not keep_file:
                            raise
                        logger.warning(
                            "Could not settle a temporary copy beside a kept Library file",
                            extra={"event": "factory_library_delete_copies_unreachable", "page_id": page_id,
                                   "error_class": type(error).__name__},
                        )
                else:
                    _unlink_unless_gone(folder=folder, name=name)
            # A file already gone may be an earlier delete's unlink that wasn't durable yet.
            _sync_folder(folder=folder, page_id=page_id)
    except FileNotFoundError:
        # A folder on the way isn't there, so nothing of the page is left in it, unless that folder is the
        # project's own Library folder, which holds the file out of reach while it is away.
        kept = kept or _own_folder_away(folder=location.folder)
    except OSError as error:
        if not keep_file:
            raise
        logger.warning(
            "Deleting a Library page whose file stays in a folder that can't be read, so a temporary copy beside "
            "its file may stay",
            extra={"event": "factory_library_delete_copies_unreachable", "page_id": page_id, "error_class": type(error).__name__},
        )
    return kept


def _archived(*, page: LibraryPageRow | None) -> bool:
    """Whether the page is there and archived, the only pages a delete takes."""
    return page is not None and page.trashed_at is not None


class PageFileKept(Exception):
    """A delete told to remove the page's file found a file it keeps, as one
    the person changed since the window's list read it: the caller's write
    rolls back, so nothing of the page goes."""


def _set_aside_in_place(*, marker: SetAsideMarker) -> bool:
    """Whether the folder the marker names may hold a file under its hidden
    name: True when it does, and when that folder can't be opened or read,
    as on a drive that is away or after the person renamed it, since the
    file may sit there out of reach."""
    try:
        with _page_folder(folder=_own_folder(folder=marker.root).below(*marker.folder), create=False) as place:
            return dir_exists(place, marker.name)
    except (OSError, PageLocationError):
        return True


def clear_own_marker_in_transaction(*, session: Session, page_id: str, marked: SetAsideMarker) -> None:
    """Clear the page's marker, in the caller's write, while it is still
    ``marked``, the one a delete's own mark wrote, once that delete's write
    rolled back, and only while the folder it names is there and holds no
    file under its hidden name (``_set_aside_in_place``): the delete's move
    never happened, as when it refused before the move, or was undone, as
    when the moved file went back under a visible name. So a later Delete or
    Restore meets no marker whose file is nowhere, which only the sidecar's
    next start would settle. A file still under the hidden name keeps the
    marker, and so does any other marker, each for its own settle."""
    page = session.get(LibraryPageRow, page_id)
    try:
        own = page is not None and _marker(page) == marked
    except PageLocationError:
        own = False
    if own and not _set_aside_in_place(marker=marked):
        _clear_marker(page)
        session.add(page)


def clear_own_marker(*, db_uri: str, page_id: str, marked: SetAsideMarker) -> None:
    """``clear_own_marker_in_transaction`` in a write of its own, which a
    delete runs once its write that deletes rolled back on a refusal. A file
    error, or a writer another process holds, is logged as the warning
    ``factory_library_delete_marker_kept``, so the delete's own refusal
    stands, and the marker stays for the sidecar's next start."""
    with _warn_and_go_on(
        message="Could not clear the marker of a delete that refused", event="factory_library_delete_marker_kept",
        page_id=page_id,
    ), write_transaction(db_uri=db_uri) as session:
        clear_own_marker_in_transaction(session=session, page_id=page_id, marked=marked)


#: How many pages one query of their stored versions names (``_stored_versions_of``).
_VERSIONS_CHUNK = 500


def _stored_versions_of(*, session: Session, page_ids: Sequence[str]) -> dict[str, frozenset[str]]:
    """The sha256 of each version Cowork wrote (``_written_by_cowork``) of
    each of ``page_ids``, by page id, read in one query per
    ``_VERSIONS_CHUNK`` pages, as the delete reads them for one page
    (``_written_versions``)."""
    found: dict[str, set[str]] = {}
    for start in range(0, len(page_ids), _VERSIONS_CHUNK):
        chunk = page_ids[start:start + _VERSIONS_CHUNK]
        for page_id, sha256 in session.exec(
            select(PageVersionRow.page_id, PageVersionRow.sha256).where(
                col(PageVersionRow.page_id).in_(chunk), _written_by_cowork(),
            )
        ):
            found.setdefault(page_id, set()).add(sha256)
    return {page_id: frozenset(digests) for page_id, digests in found.items()}


#: How many files' digests a list keeps between lists (``_listed_file_digest``).
_LISTED_DIGESTS_MAX = 4096
#: The sha256 of each archived page's file a list read whole, by the page's
#: id and the file's identity (``file_identity``) at that read, newest last.
_listed_digests: OrderedDict[tuple[str, tuple[int, int, int, int, int]], str] = OrderedDict()
_listed_digests_lock = threading.Lock()


def _listed_file_digest(*, folder: PinnedDir, name: str, page_id: str) -> str | None:
    """The sha256 of the regular file ``name`` in the pinned folder, read
    whole and unchanged (``_whole_file``), or None for a link, a folder, a
    file over the size limit and a file that changed while it was read. A
    file whose identity (``file_identity``) is the one an earlier list read
    for the same page answers that list's digest, with no byte read, so a
    list of many archived pages reads only the files that changed since.
    The identity holds the file's change time, so a file written since,
    even in place with the same size, never matches it. The
    ``_LISTED_DIGESTS_MAX`` digests read last are kept. Any other error
    raises, as a missing file does."""
    key = (page_id, file_identity(dir_lstat(folder, name)))
    with _listed_digests_lock:
        digest = _listed_digests.get(key)
        if digest is not None:
            _listed_digests.move_to_end(key)
            return digest
    body = _whole_file(folder=folder, name=name)
    if body is None:
        return None
    digest = hashlib.sha256(body).hexdigest()
    with _listed_digests_lock:
        _listed_digests[key] = digest
        while len(_listed_digests) > _LISTED_DIGESTS_MAX:
            _listed_digests.popitem(last=False)
    return digest


def _files_that_stay(
    *, folder: LibraryFolder, files: Sequence[_ListedFile], stored: Mapping[str, frozenset[str]],
) -> list[str]:
    """The id of each page among ``files``, each one Cowork made in
    ``folder``, in a project's own Library folder, whose file a delete
    leaves: a file that holds none of the page's versions Cowork wrote
    (``stored``), as after the person edited it while the page was archived,
    or isn't a regular file, read as the delete reads it
    (``_listed_file_digest``); a file or a folder the list can't read,
    as one with mode 000 or one that answers EIO, since the delete can't
    tell what it holds and keeps it; and every file while the project's own
    Library folder isn't there, as on a drive the person unplugged, since
    the delete can't reach it (``_own_folder_away``). Not a file that isn't
    there, nor any file of a folder that isn't there below the project's
    own Library folder: nothing of the page is left. The folder is opened
    once for all of them. The delete rereads the file before removing it."""
    stays = []
    try:
        with _page_folder(folder=folder, create=False) as pinned:
            for file in files:
                try:
                    digest = _listed_file_digest(folder=pinned, name=file.location.name, page_id=file.page_id)
                    if digest not in stored.get(file.page_id, frozenset()):
                        stays.append(file.page_id)
                except FileNotFoundError:
                    # Not there, so nothing stays.
                    continue
                except OSError:
                    # Can't be read, so the delete can't tell what it holds and keeps it.
                    stays.append(file.page_id)
    except FileNotFoundError:
        # The folder isn't there, so nothing stays, unless the project's own Library folder itself is away.
        if _own_folder_away(folder=folder):
            stays.extend(file.page_id for file in files)
    except OSError:
        # Can't be opened or read, so the delete can't tell what its files hold and keeps them.
        stays.extend(file.page_id for file in files)
    return stays


def delete_keeps_files(*, session: Session, roots: LibraryRoots, pages: Iterable[LibraryPageRow]) -> set[str]:
    """The id of each archived page among ``pages`` whose Delete for good,
    with nothing changed meanwhile, leaves a file at its path, which the
    window's Delete dialog says: a page whose file is the person's
    (``file_origin`` ``folder``), one listed from a project's own Library
    folder or one whose file the folder's Save found at its path, a page no
    Library folder places, and a page Cowork made in a project's own Library
    folder whose file stays (``_files_that_stay``). Not a page in the store's
    Library folder, whose file goes whatever it holds, and not a page that
    isn't archived. ``roots`` are
    the Library folders the caller read once for its whole list
    (``library_roots``). Each folder that holds such a file is opened once,
    and the pages' stored versions come in one query per
    ``_VERSIONS_CHUNK`` pages (``_stored_versions_of``), so a list reads no
    folder row, no version and no folder a page at a time."""
    keeps: set[str] = set()
    folders: dict[LibraryFolder, list[_ListedFile]] = {}
    for page in pages:
        if page.trashed_at is None:
            continue
        if page.file_origin == "folder":
            keeps.add(page.page_id)
            continue
        try:
            location = page_location(roots=roots, page=page)
        except PageLocationError:
            keeps.add(page.page_id)
            continue
        if location.folder.picked:
            folders.setdefault(location.folder, []).append(_ListedFile(page_id=page.page_id, location=location))
    stored = _stored_versions_of(
        session=session, page_ids=[file.page_id for files in folders.values() for file in files],
    )
    for folder, files in folders.items():
        keeps.update(_files_that_stay(folder=folder, files=files, stored=stored))
    return keeps


def settle_and_mark_in_transaction(
    *, session: Session, page: LibraryPageRow, keep_file: bool,
) -> SetAsideMarker | None:
    """A delete's first write, before its write that deletes: an archived
    page's (``delete_archived_page``), or a deleted to-do's note, a page not
    archived (``delete_page``). First, the file an earlier delete of the page
    left under the hidden name its marker records gets a visible name back
    and the marker clears, as a Restore gives it back, looking only at the
    path the marker records (``return_set_aside_files_in_transaction``). A
    file not there, or a marker's folder out of reach, raises, so this write
    rolls back and the page keeps that marker for the sidecar's next start,
    whose walk looks for the file. Then, without ``keep_file``, it marks the
    move (``_mark_the_move``), so the delete's write that deletes meets only
    its own marker. Returns the marker it wrote, or None, as for a page
    with no file (``pages_have_files``)."""
    if not pages_have_files():
        return None
    return_set_aside_files_in_transaction(session=session, page=page, walk=False)
    return None if keep_file else _mark_the_move(session=session, page=page)


def _mark_the_move(*, session: Session, page: LibraryPageRow) -> SetAsideMarker | None:
    """Record in the page's row where the delete moves its file, the
    project's own Library folder as its folder row gives it
    (``set_aside_root``) and the hidden file's path there
    (``set_aside_path``, ending in ``_set_aside_name``), so a file the
    delete sets aside always has a committed row that records it. A crash,
    or a folder that goes away during the delete, then leaves the marker for
    the sidecar's next start, a Restore or the next delete to settle
    (``_settle_marked_file``). Only a page whose file the delete checks, one
    Cowork made in a project's own Library folder, gets a marker, only while
    a regular file has its name, and only when it has none: the delete's
    first write gives back the file an earlier marker records first
    (``settle_and_mark_in_transaction``). A folder or a name that isn't
    there, a link and a folder at the name get none, so the delete goes on
    as for a page with nothing to check. Any other file error raises, and
    the page stays. Returns the marker it wrote, or None."""
    if page.set_aside_root is not None or page.file_origin != "cowork":
        return None
    try:
        location = _location(session=session, page=page)
    except PageLocationError:
        return None
    if not location.folder.picked:
        return None
    try:
        with _page_folder(folder=location.folder, create=False) as folder:
            if not stat.S_ISREG(dir_lstat(folder, location.name).st_mode):
                return None
    except FileNotFoundError:
        return None
    below = location.folder.names[location.folder.fixed:]
    page.set_aside_root = str(location.folder.picked_folder())
    page.set_aside_path = "/".join((*below, _set_aside_name(location.name)))
    session.add(page)
    return _marker(page)


def _aside_for_the_move(
    *, page: LibraryPageRow, location: PageLocation | None, marked: SetAsideMarker | None, stored: frozenset[str],
) -> str | None:
    """The hidden name a delete's write that deletes moves the page's file
    under (``_remove_if_stored``): the one the page's marker records, while
    the page's file lives in the folder that marker names
    (``_in_the_markers_folder``), else None. The delete's first write
    cleared any earlier marker (``settle_and_mark_in_transaction``), so a
    marker other than ``marked``, this delete's own, is one another
    sidecar's mark wrote between this delete's two writes: its file is given
    back first, found only at the path that marker records
    (``_settle_marked_file``), with ``stored`` while the page's file lives
    there, so the page's row never goes while its marker records a file.
    One found nowhere there raises ``SetAsideElsewhere``, so the caller's
    write rolls back and the page keeps that marker for the sidecar's next
    start."""
    marker = _marker(page)
    if marker is None:
        return None
    in_its_folder = _in_the_markers_folder(location=location, marker=marker)
    if marker != marked:
        _settle_marked_file(
            marker=marker, name=_page_name(page), stored=stored if in_its_folder else None, page_id=page.page_id,
            walk=False,
        )
    return marker.name if in_its_folder else None


def _remove_store_copy(*, session: Session, page: LibraryPageRow) -> None:
    """Remove the page's file in the store's Library folder, and any
    temporary copy beside it (``_remove_page_file``), for a page that lives
    in a project's own Library folder: the copy that folder's Save left
    where the page lived before (``copy_pages_into_folder_in_transaction``).
    The store's Library folder is Cowork's own, so its file goes whatever it
    holds, as for a page that lives there. A page Cowork made after the Save
    has no such file, and a stored path the store's Library folder can't
    hold, as a path at depth, names none."""
    try:
        location = _store_page_location(store=store_library_folder(db_uri=bound_db_uri(session)), page=page)
    except PageLocationError:
        return
    _remove_page_file(location=location, page_id=page.page_id, keep_file=False, stored=frozenset())


def delete_archived_page(
    *, session: Session, page_id: str, keep_file: bool, marked: SetAsideMarker | None = None,
) -> bool:
    """Delete one archived page for good under the writer lock: its file
    first, then its versions, its row and each of its blobs that no other
    version names. A crash before the commit leaves the page archived with
    its file gone, and the next delete finishes it. A page that isn't
    archived stays. Returns whether the page was deleted.

    ``keep_file`` is what the window's Delete dialog said about the file
    (``delete_keeps_files``). With it, nothing removes the page's file.
    Without it, a file the delete keeps anyway, as one the person changed
    since the list read it, a file the folder's Save found or the listing found or one no
    Library folder places, raises ``PageFileKept``, so the caller's write
    rolls back and the dialog's word holds either way. Either way, the
    delete's first write gave back a file an earlier delete left aside
    (``settle_and_mark_in_transaction``), as a Restore does: at the page's
    name, or, when another file took that name, it went while it held a
    version of the page Cowork wrote, Cowork's own bytes, and otherwise went
    back beside that file under a kept name.

    ``marked`` is the marker the delete's first write recorded, the only
    marker the page has here unless another sidecar's mark came between the
    two writes (``_aside_for_the_move``). The page goes only once a file
    another marker records is given back.

    The page's file is placed by the Library folders read under the same
    lock, so a project's own folder saved since the page was archived
    counts. In the store's Library folder, the page's file goes. In a
    project's own Library folder, which the person picked, a page Cowork
    made (``file_origin`` ``cowork``) has its file go only while the file
    holds a version of the page that Cowork wrote, byte for byte, checked on
    the very file the unlink removes (``_remove_if_stored``): nothing
    watches an archived page, so an edit made meanwhile, by an editor, a git
    pull or a sync, is in no version, and an outside edit the watcher kept
    as an ``external`` version is text Cowork never wrote, whose version
    this delete drops (``_written_versions``). The check moves the file only
    under the hidden name that the page's marker records from the delete's
    first write (``_mark_the_move``) for the folder the file lives in. Any
    other file there stays byte for byte. A page the listing found in that
    folder (``file_origin`` ``folder``) keeps its file byte for byte too.
    Only the temporary copies a crashed publish left
    beside a kept file go, when the delete can reach its folder
    (``_remove_page_file``), and the same write records its path
    (``record_unlisted_file_in_transaction``), so no listing lists the file
    again. The page's file in the store's Library folder from before that
    folder's Save goes too, whatever the dialog said (``_remove_store_copy``).
    A page whose stored path no Library folder holds, such as a page listed
    from the own folder of a project since deleted, goes with its file left
    where it is: Cowork can't reach that file, and it never deletes a file
    it can't place. Nor does it reach a file in a project's own Library
    folder that isn't there, as on a drive the person unplugged: that file
    stays, as a kept file does (``_remove_page_file``)."""
    page = session.get(LibraryPageRow, page_id)
    if not _archived(page=page):
        return False
    digests = _stored_versions(session=session, page_id=page_id)
    written = _written_versions(session=session, page_id=page_id)
    listed = page.file_origin == "folder"
    unlisted = listed
    try:
        location = _location(session=session, page=page)
    except PageLocationError:
        location = None
    aside = _aside_for_the_move(page=page, location=location, marked=marked, stored=written)
    if location is None:
        if not keep_file:
            raise PageFileKept
        logger.warning(
            "Deleting a Library page whose file no Library folder holds, so its file stays",
            extra={"event": "factory_library_delete_unplaced", "page_id": page_id},
        )
    else:
        kept = _remove_page_file(
            location=location, page_id=page_id, keep_file=listed or keep_file, stored=written,
            aside=aside,
        )
        if kept and not keep_file:
            raise PageFileKept
        if kept and location.folder.picked:
            unlisted = True
        if location.folder.picked:
            _remove_store_copy(session=session, page=page)
    if unlisted:
        record_unlisted_file_in_transaction(session=session, page=page, at=datetime.now(UTC))
    _delete_rows(session=session, page=page, digests=digests)
    logger.info("Deleted an archived Library page", extra={"event": "factory_library_page_deleted", "page_id": page_id})
    return True


def delete_page(
    *, session: Session, page: LibraryPageRow, marked: SetAsideMarker | None, record_unlisted: bool = True,
) -> None:
    """Delete one page that isn't archived for good in the caller's write,
    under the writer lock, as a deleted to-do's note goes
    (``delete_work_item_note_in_transaction``): its file first, through the
    Library folder that places it (``_remove_page_file``), then its
    versions, its row and each of its blobs that no other version names
    (``_delete_rows``). In the store's Library folder the file goes. In a
    project's own Library folder, a file the Save found stays and its path
    is recorded. A file Cowork created there goes only
    while it holds a version of the page Cowork wrote, checked on the very
    file the unlink removes under the hidden name the page's marker records
    (``_aside_for_the_move``): ``marked``, which the delete's first write
    recorded (``settle_and_mark_in_transaction``), as an archived page's
    file goes. An edit the person's editor, a pull or a sync made after the
    caller's check stays byte for byte. A file another sidecar's marker
    records is given back first, so the page's row never goes while its
    marker records a file. The page's file in the store's Library folder
    from before that folder's Save goes too (``_remove_store_copy``). A file
    the delete keeps that way, or one out of reach while that folder is
    away, raises ``PageFileKept``, so the caller's write rolls back and the
    page stays. A file the delete can't remove or give back raises
    ``OSError``, and a stored path no Library folder holds raises
    ``PageLocationError``, so the caller's write rolls back the rows.
    Without ``record_unlisted``, a file the Save or a listing found stays
    with no record, so the next listing that finds it lists it again, as
    for a listed page whose file the folder's ignore files now name
    (``library_folder._remove_ignored_listed_pages``)."""
    digests = _stored_versions(session=session, page_id=page.page_id)
    if not pages_have_files():
        _delete_rows(session=session, page=page, digests=digests)
        return
    written = _written_versions(session=session, page_id=page.page_id)
    location = _location(session=session, page=page)
    aside = _aside_for_the_move(page=page, location=location, marked=marked, stored=written)
    persons = page.file_origin == "folder"
    kept = _remove_page_file(
        location=location, page_id=page.page_id, keep_file=persons,
        stored=written,
        aside=aside,
    )
    if kept and not persons:
        raise PageFileKept
    if persons and record_unlisted:
        record_unlisted_file_in_transaction(session=session, page=page, at=datetime.now(UTC))
    if location.folder.picked:
        _remove_store_copy(session=session, page=page)
    _delete_rows(session=session, page=page, digests=digests)


class DroppedTemplate(NamedTuple):
    """A template a Save dropped, whose file in the store goes once the Save commits."""

    page_id: str
    location: PageLocation
    #: The sha256 of each of its stored versions.
    digests: frozenset[str]


def drop_untouched_project_page_in_transaction(
    *, session: Session, page: LibraryPageRow, store: Path,
) -> DroppedTemplate:
    """Delete an untouched template of one of the project's own pages
    (``untouched_project_page``) in a Library folder Save's write, so the
    person's file can take its kind: its versions, its row and its blobs
    (``_delete_rows``). Returns what names its file in the store's Library
    folder, ``store``, which the caller removes once the write commits
    (``remove_dropped_store_file``), so a Save that rolls back keeps the
    template whole. Raises ``ValueError`` for a page that isn't untouched,
    and ``PageLocationError`` for a stored path the store can't hold."""
    if not untouched_project_page(session=session, page=page, store=store):
        raise ValueError("only an untouched project page template may be dropped")
    dropped = DroppedTemplate(
        page_id=page.page_id, location=_store_page_location(store=store, page=page),
        digests=_stored_versions(session=session, page_id=page.page_id),
    )
    _delete_rows(session=session, page=page, digests=dropped.digests)
    return dropped


def remove_dropped_store_file(*, dropped: DroppedTemplate) -> None:
    """Remove a dropped template's file from the store's Library folder
    (``_remove_page_file``) after the Save that dropped it commits. A file
    that no longer holds the template, such as one an editor saved during
    the Save, and a file that can't be removed stay and are logged: no row
    names them, and nothing reads the store's copy of a page whose project
    has its own Library folder."""
    error_class = None
    if store_file_holds_only(location=dropped.location, digests=dropped.digests):
        try:
            _remove_page_file(
                location=dropped.location, page_id=dropped.page_id, keep_file=False, stored=dropped.digests,
            )
            return
        except OSError as error:
            error_class = type(error).__name__
    logger.warning(
        "Kept a dropped project page template's file",
        extra={
            "event": "factory_library_template_file_kept", "page_id": dropped.page_id, "error_class": error_class,
        },
    )


def _delete_rows(*, session: Session, page: LibraryPageRow, digests: frozenset[str]) -> None:
    """Delete the page's versions, its row and each of its blobs, of
    ``digests``, that no other version and no memory slot version names, in
    the caller's write. The page's row in the word index goes with its row
    (``LibraryPageTextRow``), and its words stay in the index's pages until
    a merge rewrites them, so this asks the index's worker for an
    ``optimize`` (``kick_text_index``). The optimize's write waits for the
    writer this write holds, so it runs once this write ends."""
    from cowork.factory.tray_reopen import withdraw_reopen

    for send in session.exec(select(LibraryTraySendRow).where(
        LibraryTraySendRow.page_id == page.page_id, LibraryTraySendRow.state == "proposed",
    )).all():
        withdraw_reopen(session=session, send=send)
    session.exec(delete(PageVersionRow).where(col(PageVersionRow.page_id) == page.page_id))
    session.delete(page)
    # Delete the versions before the blobs they name, so the blob check below sees them gone.
    session.flush()
    # Library history and memory slot history share the same content-addressed blobs.
    page_refs = select(PageVersionRow.sha256).where(col(PageVersionRow.sha256).in_(digests))
    memory_refs = select(MemorySlotVersion.sha256).where(col(MemorySlotVersion.sha256).in_(digests))
    session.exec(delete(PageBlobRow).where(
        col(PageBlobRow.sha256).in_(digests), col(PageBlobRow.sha256).not_in(page_refs.union_all(memory_refs)),
    ))
    kick_text_index(db_uri=bound_db_uri(session), optimize=True)
