"""Moving a folder from one project into another without following a link.

Every move the server makes of an artifact folder (a task's move into another
project, a comparison side's carry, a give-back into its owner's
``personal-<project>``) and of a conversation's legacy workspace goes through
``move_pinned_folder``. On POSIX, both parents are opened without following
a link and every step uses those descriptors. Windows desktop uses paths
because it has no directory descriptors. The move checks for an unoccupied
name with ``lstat`` and verifies the identity of the folder after rename.

Agent code writes entries in a project's ``.anton/artifacts`` (a Cowork web
pod mounts that folder). An agent running in process can write to the
whole project folder. A plain ``shutil.move`` into a link moves
the folder into the link's target, and ``Path.exists`` calls a dangling link
free.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
import stat
import uuid
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_lstat,
    dir_mkdir,
    dir_open,
    dir_rename,
    dir_rmdir,
    dir_scandir,
    dir_unlink,
    is_child_name,
)
from cowork.services.artifact_identity import (
    _component,
    _holds_no_id,
    _opened_child_directory,
    _opened_from_trusted_root,
    opened_artifact_root,
    read_full_id,
)

if TYPE_CHECKING:
    from cowork.models.project import Project

logger = logging.getLogger(__name__)

NAME_MAX = 255
# Renames that may each find their chosen name taken by an entry that appeared
# after the ``lstat`` chose it, before the move gives up.
RENAME_ATTEMPTS = 8
# Bound the separate cost of probing already occupied names on a file store.
OCCUPIED_NAME_LIMIT = 128


class FolderMoveRefused(OSError):
    """Nothing moved: a link or a file stands where a folder should be, the
    folder or the destination changed during the move, no free name was left,
    or the move would cross volumes where only a rename may move it."""


class FolderMoveUnverified(OSError):
    """The rename completed, but the result could not be verified or restored."""

    def __init__(self, name: str, candidate: str) -> None:
        super().__init__(f"could not verify the move of {name!r} to {candidate!r}")
        self.source_name = name
        self.destination_name = candidate


class _NameTaken(Exception):
    """The rename, or the folder a copy across volumes starts with, met an
    entry at the chosen name: the next name is tried."""


class PinnedRoots(NamedTuple):
    source: PinnedDir
    dest: PinnedDir


def _is_link_refusal(error: OSError) -> bool:
    """The open of a folder met a link (ELOOP, from ``O_NOFOLLOW``) or a file."""
    return isinstance(error, NotADirectoryError) or error.errno == errno.ELOOP


@contextmanager
def links_refused(what: str) -> Iterator[None]:
    """Turn a link or a file met while opening ``what`` into FolderMoveRefused.
    Wrap only the opens, so an error from the work after them keeps its type."""
    try:
        yield
    except FolderMoveRefused:
        raise
    except OSError as error:
        if not _is_link_refusal(error):
            raise
        raise FolderMoveRefused(f"{what} is a link or not a folder") from error


@contextmanager
def _opened_destination_child(parent: PinnedDir, name: str) -> Iterator[PinnedDir]:
    """Open a child, undoing only this call's mkdir if the open or move fails."""
    name = _child(name)
    try:
        dir_mkdir(parent, name)
    except FileExistsError:
        created = None
    else:
        # Capture identity before the open. Storage may refuse that very open.
        created = dir_lstat(parent, name)
    try:
        with _opened_child_directory(parent, name) as child:
            if created is not None and _identity(child) != (created.st_dev, created.st_ino):
                raise FolderMoveRefused(f"{name!r} changed while opening the destination")
            yield child
    except BaseException:
        if created is not None:
            try:
                if os.path.samestat(created, dir_lstat(parent, name)):
                    # Never recurse. A completed move or a concurrent writer
                    # can have filled the folder even on a failed request.
                    dir_rmdir(parent, name)
            except OSError as error:
                if error.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                    logger.warning("Could not remove empty destination folder %r", name, exc_info=True)
        raise


@contextmanager
def pinned_artifact_roots(*, source: Project, dest: Project) -> Iterator[PinnedRoots]:
    """Both projects' ``.anton/artifacts`` folders, opened from the server's
    trusted root with every folder below it opened without following a link
    (``opened_artifact_root``). Create only descendants of an existing project.
    On failure the stack unwinds those directories from the inside out.

    Raises FileNotFoundError when the source has no artifacts folder, and
    FolderMoveRefused when a folder on the way to either one is a link or a
    file, or the destination's project folder is gone.
    """
    # Lazy: artifact_ownership imports task_objects, which imports this module.
    from cowork.services.artifact_ownership import project_root_source

    source_root = project_root_source(source)
    dest_root = project_root_source(dest)
    with ExitStack() as stack:
        with links_refused("an artifacts folder"):
            src = stack.enter_context(opened_artifact_root(source_root))
            try:
                dst = stack.enter_context(_opened_from_trusted_root(Path(dest.path)))
                for name in dest_root.root_parts:
                    dst = stack.enter_context(_opened_destination_child(dst, name))
            except FileNotFoundError as error:
                raise FolderMoveRefused("the destination's artifacts folder is gone") from error
        yield PinnedRoots(src, dst)


def _fit(text: str, limit: int) -> str:
    """``text`` cut to at most ``limit`` bytes, the unit a file system counts
    a name's length in, without splitting a character."""
    while len(os.fsencode(text)) > limit:
        text = text[:-1]
    return text


def candidate_names(name: str, *, prefix: str | None = None) -> Iterator[str]:
    """``name``, then ``<prefix>-<name>`` with a prefix, then that with ``-2``,
    ``-3`` and on. Each is cut to ``NAME_MAX`` bytes before its number, so the
    number always survives the cut."""
    yield name
    base = name
    if prefix:
        base = _fit(f"{prefix}-{name}", NAME_MAX)
        yield base
    number = 2
    while True:
        tail = f"-{number}"
        yield f"{_fit(base, NAME_MAX - len(tail))}{tail}"
        number += 1


def _child(name: str) -> str:
    """One folder name, refused (ValueError) if it isn't exactly one."""
    if not is_child_name(name):
        raise ValueError(f"not a folder name: {name!r}")
    return _component(name)


def is_absent(folder: PinnedDir, name: str) -> bool:
    """Whether nothing at all holds ``name`` in ``folder``: no entry, not even
    a dangling or looping link, which ``Path.exists`` calls free. Any other
    error reading it raises."""
    try:
        dir_lstat(folder, name)
    except FileNotFoundError:
        return True
    return False


def _identity(folder: PinnedDir) -> tuple[int, int]:
    opened = os.fstat(folder.fd) if folder.fd is not None else folder.path.stat(follow_symlinks=False)
    return opened.st_dev, opened.st_ino


def _holds_artifact(folder: PinnedDir, expected_id: str) -> bool:
    """Whether ``folder``'s metadata names artifact ``expected_id``, read
    without writing anything (read_full_id). Metadata that is missing, a
    link, not a regular file or not an artifact's names none. Any other
    error reading it raises."""
    try:
        found, _metadata = read_full_id(folder)
    except ValueError:
        return False
    except OSError as error:
        if _holds_no_id(error):
            return False
        raise
    return found == expected_id


def _name_taken(error: OSError) -> bool:
    """The rename met an entry at its destination name: a folder that isn't
    empty, a file, or a link (which a rename replaces, never follows)."""
    return isinstance(error, FileExistsError) or error.errno in (
        errno.EEXIST,
        errno.ENOTEMPTY,
        errno.ENOTDIR,
        errno.EISDIR,
    )


def move_pinned_folder(
    *,
    source: PinnedDir,
    name: str,
    dest: PinnedDir,
    names: Iterable[str],
    across_volumes: bool,
    expected_id: str | None = None,
) -> str:
    """Move folder ``name`` of ``source`` into ``dest`` under the first of
    ``names`` that nothing in ``dest`` holds, and return that name.

    ``name`` is opened without following a link, and with ``expected_id``
    its metadata must carry that artifact id. The rename goes from one pinned
    folder to the other, and the folder that lands must be the one opened
    (device and inode); anything else is put back and refused. A name that an
    entry takes between the ``lstat`` and the rename moves on to the next name,
    up to ``RENAME_ATTEMPTS`` times. Already occupied names have a separate
    ``OCCUPIED_NAME_LIMIT``. A rename can't cross volumes: with
    ``across_volumes`` the folder is copied through the pinned folders and
    the original removed, as ``shutil.move`` does; without it, the move is
    refused.

    A swap of the folder at ``name`` for another before the move opens it is
    not caught here: artifact ownership is keyed by folder name, and agent
    code can write the metadata id, so the server can't tell such a swap
    from a rename. ``expected_id`` narrows it to the artifact the caller
    resolved. A rename over an empty folder an agent planted at the chosen
    name replaces that folder; Python has no ``RENAME_NOREPLACE``, and it
    gains the agent nothing. The put-back can't tell a swap at ``name``
    before the rename from one at the new name after it, so in the second
    case it brings the destination's entry back as ``name``; both folders
    are the same person's in every caller.

    Raises FileNotFoundError when ``name`` is gone or holds another artifact
    than ``expected_id``, FolderMoveRefused when nothing moved for the reasons
    above, FolderMoveUnverified when a rename could not be confirmed or
    restored, ValueError for an invalid name, and OSError on storage errors.
    """
    name = _child(name)
    with ExitStack() as stack:
        with links_refused(f"artifact folder {name!r}"):
            folder = stack.enter_context(_opened_child_directory(source, name))
        opened = _identity(folder)
        if expected_id is not None and not _holds_artifact(folder, expected_id):
            raise FileNotFoundError("Artifact identity changed before the move")
        attempts = 0
        occupied = 0
        for candidate in names:
            candidate = _child(candidate)
            if not is_absent(dest, candidate):
                occupied += 1
                if occupied >= OCCUPIED_NAME_LIMIT:
                    break
                continue
            try:
                _place(
                    source=source,
                    name=name,
                    dest=dest,
                    candidate=candidate,
                    folder=folder,
                    opened=opened,
                    across_volumes=across_volumes,
                )
            except _NameTaken as taken:
                attempts += 1
                if attempts >= RENAME_ATTEMPTS:
                    raise FolderMoveRefused(f"no free name for {name!r}") from taken.__cause__
                continue
            except FileNotFoundError as error:
                if is_absent(source, name):
                    raise
                # The folder is still there, so what went is the destination.
                raise FolderMoveRefused(f"the destination of {name!r} changed during the move") from error
            return candidate
    raise FolderMoveRefused(f"no free name for {name!r}")


def _place(
    *,
    source: PinnedDir,
    name: str,
    dest: PinnedDir,
    candidate: str,
    folder: PinnedDir,
    opened: tuple[int, int],
    across_volumes: bool,
) -> None:
    try:
        dir_rename(source, name, dest, candidate)
    except OSError as error:
        if _name_taken(error):
            raise _NameTaken from error
        if error.errno != errno.EXDEV:
            raise
        if not across_volumes:
            raise FolderMoveRefused(f"{name!r} would cross volumes") from error
        _copy_across_volumes(source=source, name=name, dest=dest, candidate=candidate, folder=folder, opened=opened)
        return
    # A failed lookup after a successful rename must not be mistaken for
    # a missing source. Reopen through the pinned parent to check again.
    try:
        landed = dir_lstat(dest, candidate)
    except OSError:
        try:
            with _opened_child_directory(dest, candidate) as moved:
                verified = _identity(moved) == opened
        except OSError as error:
            raise FolderMoveUnverified(name, candidate) from error
    else:
        verified = stat.S_ISDIR(landed.st_mode) and (landed.st_dev, landed.st_ino) == opened
    if verified:
        return
    # Something else stood at ``name`` when the rename ran: put it back.
    _put_back(source=source, name=name, dest=dest, candidate=candidate)
    raise FolderMoveRefused(f"{name!r} changed during the move")


def _put_back(*, source: PinnedDir, name: str, dest: PinnedDir, candidate: str) -> None:
    for back in (name, f"{_fit(name, NAME_MAX - 9)}-{uuid.uuid4().hex[:8]}"):
        try:
            if not is_absent(source, back):
                continue
            dir_rename(dest, candidate, source, back)
            return
        except OSError:
            continue
    raise FolderMoveUnverified(name, candidate)


class _Entry(NamedTuple):
    info: os.stat_result
    children: dict[str, _Entry] | None = None


def _check_entry(name: str, expected: os.stat_result, actual: os.stat_result) -> None:
    # Directory contents are checked separately. Removing a child during
    # cleanup changes the directory's timestamps.
    if not os.path.samestat(expected, actual) or expected.st_mode != actual.st_mode:
        raise FolderMoveRefused(f"{name!r} was replaced during the copy")
    if not stat.S_ISDIR(expected.st_mode) and (
        expected.st_size != actual.st_size
        or expected.st_mtime_ns != actual.st_mtime_ns
        or expected.st_ctime_ns != actual.st_ctime_ns
    ):
        raise FolderMoveRefused(f"{name!r} changed during the copy")


def _check_tree(parent: PinnedDir, name: str, entry: _Entry, *, remove: bool = False) -> None:
    """Verify a snapshot. Cleanup removes only recorded, unchanged entries,
    and leaves new children in place even if they arrive after verification."""
    _check_entry(name, entry.info, dir_lstat(parent, name))
    if entry.children is None:
        if remove:
            dir_unlink(parent, name)
        return
    with _opened_child_directory(parent, name) as folder:
        if _identity(folder) != (entry.info.st_dev, entry.info.st_ino):
            raise FolderMoveRefused(f"{name!r} changed during the copy")
        with dir_scandir(folder) as entries:
            if {child.name for child in entries} != entry.children.keys():
                raise FolderMoveRefused(f"the contents of {name!r} changed during the copy")
        for child, snapshot in entry.children.items():
            _check_tree(folder, child, snapshot, remove=remove)
    _check_entry(name, entry.info, dir_lstat(parent, name))
    if remove:
        dir_rmdir(parent, name)


def _copy_across_volumes(
    *,
    source: PinnedDir,
    name: str,
    dest: PinnedDir,
    candidate: str,
    folder: PinnedDir,
    opened: tuple[int, int],
) -> None:
    """Verify both trees before removing the original. Once the copy is
    complete, an original that can't all be removed stays behind, logged."""
    original = _Entry(dir_lstat(source, name), {})
    if (original.info.st_dev, original.info.st_ino) != opened:
        raise FolderMoveRefused(f"{name!r} changed before the copy")
    try:
        dir_mkdir(dest, candidate)
    except OSError as error:
        if _name_taken(error):
            raise _NameTaken from error
        raise
    copy = _Entry(dir_lstat(dest, candidate), {})
    try:
        with _opened_child_directory(dest, candidate) as target:
            _copy_children(folder, target, original, copy)
        _check_tree(source, name, original)
        _check_tree(dest, candidate, copy)
    except BaseException:
        try:
            _check_tree(dest, candidate, copy, remove=True)
        except OSError:
            logger.warning(
                "A partial copy of a moved folder could not be removed",
                exc_info=True,
                extra={"event": "folder_move_copy_left", "moved_to": candidate},
            )
        raise
    try:
        _check_tree(source, name, original, remove=True)
    except OSError:
        logger.warning(
            "The original of a folder copied across volumes could not all be removed",
            exc_info=True,
            extra={"event": "folder_move_original_left", "folder": name, "moved_to": candidate},
        )


def _copy_children(src: PinnedDir, dst: PinnedDir, original: _Entry, copy: _Entry) -> None:
    """Copy folders and files without dereferencing links. A FIFO, socket or other
    unsupported entry refuses the whole move before the original is touched."""
    assert original.children is not None and copy.children is not None
    for folder, entry in ((src, original), (dst, copy)):
        if _identity(folder) != (entry.info.st_dev, entry.info.st_ino):
            raise FolderMoveRefused("a folder changed during the copy")
    with dir_scandir(src) as entries:
        names = sorted(_child(entry.name) for entry in entries)
    for child in names:
        info = dir_lstat(src, child)
        if stat.S_ISDIR(info.st_mode):
            dir_mkdir(dst, child)
            original.children[child] = _Entry(info, {})
            copy.children[child] = _Entry(dir_lstat(dst, child), {})
            with _opened_child_directory(src, child) as inner_src, _opened_child_directory(dst, child) as inner_dst:
                _copy_children(inner_src, inner_dst, original.children[child], copy.children[child])
            continue
        if stat.S_ISREG(info.st_mode):
            _copy_file(src, dst, child, info, copy.children)
        elif stat.S_ISLNK(info.st_mode):
            if src.fd is not None and dst.fd is not None:
                target = os.readlink(child, dir_fd=src.fd)
                os.symlink(target, child, dir_fd=dst.fd)
            else:
                target = os.readlink(src.path / child)
                os.symlink(target, dst.path / child)
            written = dir_lstat(dst, child)
            linked = os.readlink(child, dir_fd=dst.fd) if dst.fd is not None else os.readlink(dst.path / child)
            if linked != target:
                raise FolderMoveRefused(f"link {child!r} changed during the copy")
            copy.children[child] = _Entry(written)
        else:
            raise FolderMoveRefused(f"cannot copy special file {child!r} across volumes")
        original.children[child] = _Entry(info)


def _copy_file(
    src: PinnedDir, dst: PinnedDir, child: str, info: os.stat_result, copied: dict[str, _Entry]
) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW
    with os.fdopen(dir_open(src, child, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK), "rb") as reader:
        # On Windows a path and its open handle can report different timestamps.
        # Match their identity, then compare each snapshot with its own API.
        opened = os.fstat(reader.fileno())
        if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(info, opened) or info.st_size != opened.st_size:
            raise FolderMoveRefused(f"{child!r} changed before the copy")
        _check_entry(child, info, dir_lstat(src, child))
        with os.fdopen(dir_open(dst, child, flags, stat.S_IMODE(info.st_mode)), "wb") as writer:
            try:
                shutil.copyfileobj(reader, writer)
                writer.flush()
                if os.utime in os.supports_fd:
                    os.utime(writer.fileno(), ns=(info.st_atime_ns, info.st_mtime_ns))
            finally:
                # Record a partial file too, so rollback can safely remove it.
                copied[child] = _Entry(os.fstat(writer.fileno()))
        _check_entry(child, opened, os.fstat(reader.fileno()))
    # Windows updates the modification time when the last writer closes.
    closed = dir_lstat(dst, child)
    if not os.path.samestat(copied[child].info, closed) or closed.st_size != info.st_size:
        raise FolderMoveRefused(f"{child!r} changed during the copy")
    copied[child] = _Entry(closed)
