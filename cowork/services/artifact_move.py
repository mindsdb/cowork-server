"""Moving a folder from one project into another without following a link.

Every move the server makes of an artifact folder (a task's move into another
project, a comparison side's carry, a give-back into its owner's
``personal-<project>``) and of a conversation's legacy workspace goes through
``move_pinned_folder``. Both parent folders are opened without following a
link before anything moves, and every step after acts on those descriptors:
the free name is chosen by ``lstat`` there, the rename goes from one
descriptor to the other, and the folder that lands is checked to be the
folder that was opened. Anything else refuses the move.

Agent code writes the entries of a project's ``.anton/artifacts`` (a Cowork
web pod mounts that folder) and, on a self-hosted install that runs it in
process, the whole project folder. A plain ``shutil.move`` into a link moves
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
    PinnedDir,
    dir_lstat,
    dir_mkdir,
    dir_open,
    dir_rename,
    dir_rmtree,
    dir_scandir,
    is_child_name,
    makedirs_below_nofollow,
    open_pinned_child,
)
from cowork.services.artifact_identity import (
    _component,
    _holds_no_id,
    _opened_child_directory,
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


class FolderMoveRefused(OSError):
    """Nothing moved: a link or a file stands where a folder should be, the
    folder or the destination changed during the move, no free name was left,
    or the move would cross volumes where only a rename may move it."""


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
def pinned_artifact_roots(*, source: Project, dest: Project) -> Iterator[PinnedRoots]:
    """Both projects' ``.anton/artifacts`` folders, opened from the server's
    trusted root with every folder below it opened without following a link
    (``opened_artifact_root``). The destination's is created first, the same
    way (``makedirs_below_nofollow``).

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
                makedirs_below_nofollow(Path(dest.path), target=Path(dest_root.base))
                dst = stack.enter_context(opened_artifact_root(dest_root))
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
    up to ``RENAME_ATTEMPTS`` times. A rename can't cross volumes: with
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
    above, ValueError for a name that isn't one folder name, and OSError when
    the file store fails.
    """
    name = _child(name)
    with ExitStack() as stack:
        with links_refused(f"artifact folder {name!r}"):
            folder = stack.enter_context(_opened_child_directory(source, name))
        opened = _identity(folder)
        if expected_id is not None and not _holds_artifact(folder, expected_id):
            raise FileNotFoundError("Artifact identity changed before the move")
        attempts = 0
        for candidate in names:
            candidate = _child(candidate)
            if not is_absent(dest, candidate):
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
    try:
        landed = dir_lstat(dest, candidate)
    except FileNotFoundError:
        landed = None
    if landed is not None and stat.S_ISDIR(landed.st_mode) and (landed.st_dev, landed.st_ino) == opened:
        return
    # Something else stood at ``name`` when the rename ran: put it back.
    if landed is not None:
        _put_back(source=source, name=name, dest=dest, candidate=candidate)
    raise FolderMoveRefused(f"{name!r} changed during the move")


def _put_back(*, source: PinnedDir, name: str, dest: PinnedDir, candidate: str) -> None:
    for back in (name, f"{_fit(name, NAME_MAX - 9)}-{uuid.uuid4().hex[:8]}"):
        if not is_absent(source, back):
            continue
        try:
            dir_rename(dest, candidate, source, back)
            return
        except OSError:
            continue
    logger.error(
        "A folder that replaced one being moved could not be put back",
        extra={"event": "folder_move_put_back_failed", "folder": name, "moved_to": candidate},
    )


def _copy_across_volumes(
    *,
    source: PinnedDir,
    name: str,
    dest: PinnedDir,
    candidate: str,
    folder: PinnedDir,
    opened: tuple[int, int],
) -> None:
    """Copy ``folder`` into ``dest`` as ``candidate`` through the pinned
    folders, then remove the original, as ``shutil.move`` does across volumes.
    A folder that changed at ``name`` meanwhile keeps its place, and the copy
    goes. Once the copy is whole, it is the folder: an original that can't
    all be removed stays behind, logged."""
    try:
        dir_mkdir(dest, candidate)
    except OSError as error:
        if _name_taken(error):
            raise _NameTaken from error
        raise
    try:
        target = open_pinned_child(dest, candidate)
        try:
            _copy_children(folder, target)
        finally:
            target.close()
        current = dir_lstat(source, name)
        if not stat.S_ISDIR(current.st_mode) or (current.st_dev, current.st_ino) != opened:
            raise FolderMoveRefused(f"{name!r} changed during the move")
    except BaseException:
        try:
            dir_rmtree(dest, candidate)
        except OSError:
            logger.warning(
                "A partial copy of a moved folder could not be removed",
                exc_info=True,
                extra={"event": "folder_move_copy_left", "moved_to": candidate},
            )
        raise
    try:
        dir_rmtree(source, name)
    except OSError:
        logger.warning(
            "The original of a folder copied across volumes could not all be removed",
            exc_info=True,
            extra={"event": "folder_move_original_left", "folder": name, "moved_to": candidate},
        )


def _copy_children(src: PinnedDir, dst: PinnedDir) -> None:
    """Copy every entry of ``src`` into ``dst``: folders and files through
    descriptors opened without following a link, links as links. Anything
    else (a socket, a FIFO) stays behind."""
    with dir_scandir(src) as entries:
        names = sorted(entry.name for entry in entries)
    for child in names:
        info = dir_lstat(src, child)
        if stat.S_ISDIR(info.st_mode):
            dir_mkdir(dst, child)
            inner_src = open_pinned_child(src, child)
            try:
                inner_dst = open_pinned_child(dst, child)
                try:
                    _copy_children(inner_src, inner_dst)
                finally:
                    inner_dst.close()
            finally:
                inner_src.close()
        elif stat.S_ISREG(info.st_mode):
            _copy_file(src, dst, child, info)
        elif stat.S_ISLNK(info.st_mode):
            if src.fd is not None and dst.fd is not None:
                os.symlink(os.readlink(child, dir_fd=src.fd), child, dir_fd=dst.fd)
            else:
                os.symlink(os.readlink(src.path / child), dst.path / child)


def _copy_file(src: PinnedDir, dst: PinnedDir, child: str, info: os.stat_result) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW
    with os.fdopen(dir_open(src, child, os.O_RDONLY | O_NOFOLLOW), "rb") as reader:
        with os.fdopen(dir_open(dst, child, flags, stat.S_IMODE(info.st_mode)), "wb") as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush()
            if os.utime in os.supports_fd:
                os.utime(writer.fileno(), ns=(info.st_atime_ns, info.st_mtime_ns))
