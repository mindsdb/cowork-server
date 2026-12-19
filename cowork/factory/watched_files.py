"""Read only regular files named by Factory records, relative to their tier or Library folder."""

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from pathlib import Path, PureWindowsPath
from typing import Literal, NamedTuple
from uuid import UUID

from cowork.common.paths import (
    O_NOFOLLOW, O_NONBLOCK, PinnedDir, dir_lstat, dir_mkdir, dir_open, is_child_name,
    open_pinned_child, pinned_dir, read_bounded,
)

FileRead = bytes | Literal["missing", "link", "too_large", "not_regular"]


# Project ids are UUIDs. This key identifies the operator tier in the slot-version table.
MANAGED_PROJECT_KEY = "managed"
# The user's standards in Cowork's home (``StandardsStore``), in the same table.
STANDARDS_KEY = "standards"
#: A repository tier's key in the slot-version table: this prefix, then the
#: lowercased host and repository path (cowork.factory.repository_memory).
REPOSITORY_KEY_PREFIX = "repo:"


def is_project_key(*, key: str) -> bool:
    """Whether a slot-version key names a Cowork project, whose id is a UUID. The global tier (""), the operator's
    (``MANAGED_PROJECT_KEY``), the standards (``STANDARDS_KEY``), a repository tier's (``REPOSITORY_KEY_PREFIX``)
    and any other key are no project."""
    try:
        UUID(key)
    except ValueError:
        return False
    return True


def memory_slot_key(*, scope: str, project_id: str, repo: str | None = None) -> str:
    """The slot-version key of a memory scope: empty for global, the project's id, the operator's, the standards'
    or a repository tier's key."""
    if scope == "repository":
        if not repo:
            raise ValueError("A repository memory item needs its repository")
        return REPOSITORY_KEY_PREFIX + repo
    if scope == "managed":
        return MANAGED_PROJECT_KEY
    if scope == "standards":
        return STANDARDS_KEY
    return project_id if scope == "project" else ""


def is_link(*, info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0))


class NotRegularFile(PermissionError):
    """The registered leaf exists, but cannot supply ordinary file bytes."""


def _check_parts(*, parts: tuple[str, ...], host_root: bool) -> tuple[str, ...]:
    """``parts``, once each is checked to be one name. Raises ``ValueError`` for any other."""
    named = []
    for index, name in enumerate(parts):
        if host_root and index == 0 and os.name != "nt":
            # A user-picked POSIX project or tier may contain a literal backslash.
            valid = name not in ("", ".", "..") and "/" not in name and "\0" not in name
        else:
            valid = is_child_name(name)
        if not valid or (os.name == "nt" and (
            ":" in name or name.endswith((".", " ")) or PureWindowsPath(name).is_reserved()
        )):
            raise ValueError("Invalid Factory file name")
        # The check above already holds the part to one name with no separator, so ``basename``
        # changes nothing. It is here because Snyk counts a returned path leaf as a sanitizer
        # and does not count a check that refuses.
        named.append(os.path.basename(name))
    return tuple(named)


def valid_parts(*, parts: tuple[str, ...]) -> bool:
    """Whether ``named_folder`` and ``open_named_file`` take each of ``parts`` as one name (``_check_parts``)."""
    try:
        _check_parts(parts=parts, host_root=False)
    except ValueError:
        return False
    return True


def memory_tier_folder(*, directory: Path, project_key: str) -> AbstractContextManager[PinnedDir]:
    root = directory.parent.parent if is_project_key(key=project_key) else directory
    if project_key == MANAGED_PROJECT_KEY:
        root = directory.parent
    elif project_key.startswith(REPOSITORY_KEY_PREFIX):
        # <global tier>/repositories/<host>/<path>: check every folder below the global tier.
        root = directory.parents[len(project_key.removeprefix(REPOSITORY_KEY_PREFIX).split("/"))]
    return named_folder(base=root.parent, parts=directory.relative_to(root.parent).parts, host_root=True)


@contextmanager
def named_folder(
    *, base: Path, parts: tuple[str, ...], create: bool = False, host_root: bool = False, fixed: int = 0,
) -> Iterator[PinnedDir]:
    """Open ``base`` following links, then each of ``parts`` below it, following
    none. With ``create``, a missing part is made, except the first ``fixed``
    parts, which must already exist."""
    parts = _check_parts(parts=parts, host_root=host_root)
    if os.name == "nt":
        from cowork.factory.windows_hunk_file import hold_workspace_directory

        folder = base.joinpath(*parts)
        # ``base`` follows links, as ``pinned_dir`` opens it below, and only ``parts`` must be ordinary folders.
        with hold_workspace_directory(
            path=folder, create_below=base.joinpath(*parts[:fixed]) if create else None, base=base,
        ):
            yield PinnedDir(None, folder)
        return
    with ExitStack() as stack:
        current = stack.enter_context(pinned_dir(base))
        for index, name in enumerate(parts):
            if create and index >= fixed:
                try:
                    dir_mkdir(current, name)
                except FileExistsError:
                    pass
            try:
                child = open_pinned_child(current, name)
            except NotADirectoryError:
                # Some kernels return ENOTDIR for O_DIRECTORY | O_NOFOLLOW on a link.
                if is_link(info=dir_lstat(current, name)):
                    raise OSError(errno.ELOOP, "Factory directory is a link") from None
                raise
            stack.callback(child.close)
            current = child
        yield current


@contextmanager
def open_named_file(*, base: Path, parts: tuple[str, ...], host_root: bool = False) -> Iterator[int]:
    """Pin a registered regular file without following links, through the last component."""
    if not parts:
        raise ValueError("A Factory file needs a registered name")
    parts = _check_parts(parts=parts, host_root=host_root)
    if os.name == "nt":
        from cowork.factory.windows_hunk_file import open_workspace_file

        with open_workspace_file(base.joinpath(*parts), base=base) as stream:
            yield stream.fileno()
        return
    with named_folder(base=base, parts=parts[:-1], host_root=host_root) as folder:
        with _open_regular_child(folder=folder, name=parts[-1]) as fd:
            yield fd


@contextmanager
def _open_regular_child(*, folder: PinnedDir, name: str) -> Iterator[int]:
    """Pin the regular file ``name`` in the open ``folder``, following no link at ``name``. POSIX only."""
    fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise NotRegularFile("Factory file is not regular")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def open_child_file(*, folder: PinnedDir, name: str, base: Path) -> Iterator[int]:
    """Pin the regular file ``name`` in ``folder``, a folder ``named_folder`` opened below ``base``, following no
    link at ``name``. The file is the one in the folder as that open found it, even when a folder on the way was
    swapped since; on Windows, which holds the folder open by its path, it is opened by its path below ``base``."""
    (name,) = _check_parts(parts=(name,), host_root=False)
    if os.name == "nt":
        from cowork.factory.windows_hunk_file import open_workspace_file

        with open_workspace_file(folder.path / name, base=base) as stream:
            yield stream.fileno()
        return
    with _open_regular_child(folder=folder, name=name) as fd:
        yield fd


class NamedFileSnapshot(NamedTuple):
    body: FileRead
    modified_ns: int | None = None


def read_named_file_snapshot(*, base: Path, parts: tuple[str, ...], limit: int, host_root: bool = False) -> NamedFileSnapshot:
    """Read the bounded body and its modification time from the same pinned file."""
    return _read_snapshot(opened=open_named_file(base=base, parts=parts, host_root=host_root), limit=limit)


def read_child_file_snapshot(*, folder: PinnedDir, name: str, base: Path, limit: int) -> NamedFileSnapshot:
    """``read_named_file_snapshot`` of the file ``name`` in the open ``folder`` (``open_child_file``)."""
    return _read_snapshot(opened=open_child_file(folder=folder, name=name, base=base), limit=limit)


def _read_snapshot(*, opened: AbstractContextManager[int], limit: int) -> NamedFileSnapshot:
    """Read the bounded body and its modification time from the file ``opened`` pins as it enters."""
    try:
        with opened as fd:
            before = os.fstat(fd)
            if before.st_size > limit:
                return NamedFileSnapshot("too_large")
            body = b"".join(read_bounded(fd, before.st_size))
            after = os.fstat(fd)
            stable = (before.st_mtime_ns, before.st_size) == (after.st_mtime_ns, after.st_size)
            return NamedFileSnapshot(body, before.st_mtime_ns if stable else None)
    except NotRegularFile:
        return NamedFileSnapshot("not_regular")
    except OSError as error:
        if error.errno == errno.ELOOP:
            return NamedFileSnapshot("link")
        if error.errno in (errno.ENOENT, errno.ENOTDIR):
            return NamedFileSnapshot("missing")
        raise


def read_named_file(*, base: Path, parts: tuple[str, ...], limit: int, host_root: bool = False) -> FileRead:
    """Return a bounded snapshot or the reason there is no body to compare."""
    return read_named_file_snapshot(base=base, parts=parts, limit=limit, host_root=host_root).body
