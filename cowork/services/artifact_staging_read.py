"""Read a conversation's artifact staging folder, which the pod writes.

Everything here is hostile input: the pod's code writes the staging folder.
Every folder is opened one component at a time without following a link,
and only regular files and folders are read.
"""
from __future__ import annotations

import errno
import json
import os
import stat
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from anton.core.artifacts import staging_contract as sc

from cowork.common.paths import (
    O_NOCTTY,
    O_NOFOLLOW,
    O_NONBLOCK,
    PinnedDir,
    dir_lstat,
    dir_open,
    dir_scandir,
    is_child_name,
    open_pinned_child,
    opened_subdir_nofollow,
    pinned_dir,
    read_bounded,
)
from cowork.services.artifact_roots import CONVERSATIONS_DIRNAME

METADATA = "metadata.json"
LINK_ERRNOS = frozenset({errno.ELOOP, errno.ENOTDIR})
#: Errors that make one staged path unreadable: the path is skipped, the rest
#: of the artifact is adopted. ENXIO is a socket opened for reading; a link
#: error here is a path whose type changed after it was listed.
UNREADABLE_PATH_ERRNOS = LINK_ERRNOS | {errno.EACCES, errno.EPERM, errno.ENXIO}
_SLUG_MAX_BYTES = 255


class StagingRefused(Exception):
    """The staged copy of an artifact can't be adopted. ``detail`` says why."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class StagingTooLarge(StagingRefused):
    """The staged copy is past a file count, byte or file size limit."""


@dataclass(frozen=True)
class StagedFile:
    size: int
    mtime_ns: int
    mode: int


@dataclass
class StagedListing:
    files: dict[str, StagedFile] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


def is_staged_slug(name: object) -> bool:
    """A slug as the staging folder may name one: one path component that is
    not a dot name, which the staging folder keeps for itself (its lock), and
    that fits a file name."""
    return (
        isinstance(name, str)
        and is_child_name(name)
        and not name.startswith(".")
        and sc.is_transportable_name(name)
        and len(name.encode("utf-8")) <= _SLUG_MAX_BYTES
    )


def staging_names(conversation_id: UUID) -> tuple[str, ...]:
    """The staging folder's path below the project folder, by component."""
    return (CONVERSATIONS_DIRNAME, str(UUID(str(conversation_id))), *sc.STAGING_RELPATH.split("/"))


def open_staging(project_path: Path, conversation_id: UUID) -> PinnedDir | None:
    """The conversation's staging folder, or None when there is none. The
    project folder is trusted; every component below it is opened without
    following a link. Raises StagingRefused for a link or a non-folder on the
    way. The caller closes the result."""
    try:
        with pinned_dir(project_path) as project:
            return open_chain(project, staging_names(conversation_id))
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            raise StagingRefused("the staging folder is a link") from exc
        raise


@contextmanager
def opened_artifacts_root(project_path: Path) -> Iterator[PinnedDir]:
    """The project's shared ``.anton/artifacts`` root, opened from the trusted
    project folder without following a link on the way."""
    with opened_subdir_nofollow(project_path, ".anton", "artifacts", create=True) as root:
        yield root


def open_chain(root: PinnedDir, parts: Sequence[str], *, create: bool = False) -> PinnedDir | None:
    """``root/<parts...>`` opened one component at a time without following a
    link, made with ``create``; None when a component is missing and
    ``create`` is off. Raises OSError (ELOOP or ENOTDIR) for a link or a
    non-folder on the way. The caller closes the result, also for empty
    ``parts``."""
    current = PinnedDir(os.dup(root.fd), root.path)
    try:
        for name in parts:
            if create:
                try:
                    os.mkdir(name, 0o755, dir_fd=current.fd)
                except FileExistsError:
                    pass
            try:
                child = open_pinned_child(current, name)
            except FileNotFoundError:
                current.close()
                return None
            current.close()
            current = child
    except BaseException:
        current.close()
        raise
    return current


def read_small_file(d: PinnedDir, name: str, max_bytes: int) -> bytes | None:
    """The bytes of the regular file ``name`` in ``d``, or None when it does
    not exist. Raises StagingTooLarge for one over ``max_bytes`` and
    StagingRefused for a link or a special file. O_NONBLOCK: a FIFO in its
    place opens at once."""
    try:
        fd = dir_open(d, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_NOCTTY)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in LINK_ERRNOS:
            raise StagingRefused(f"{name} is a link") from exc
        raise
    try:
        found = os.fstat(fd)
        if not stat.S_ISREG(found.st_mode):
            raise StagingRefused(f"{name} is not a regular file")
        if found.st_size > max_bytes:
            raise StagingTooLarge(f"{name} is larger than {max_bytes} bytes")
        return b"".join(read_bounded(fd, found.st_size))
    finally:
        os.close(fd)


def read_json_object(d: PinnedDir, name: str, max_bytes: int) -> dict[str, Any] | None:
    """The JSON object in ``name``; None when the file does not exist. Raises
    StagingRefused for anything that is not a readable JSON object."""
    raw = read_small_file(d, name, max_bytes)
    if raw is None:
        return None
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise StagingRefused(f"{name} is not JSON") from exc
    if not isinstance(document, dict):
        raise StagingRefused(f"{name} is not a JSON object")
    return document


def walk_staged(folder: PinnedDir) -> StagedListing:
    """Every regular file of a staged folder by relative path, with the paths
    that are links, special files, unreadable or deeper than
    sc.COMMIT_MAX_DEPTH in ``skipped``. Protected names are left out. Raises
    StagingTooLarge past the file count or byte limit."""
    listing = StagedListing()
    total = 0

    def visit(directory: PinnedDir, prefix: tuple[str, ...]) -> None:
        nonlocal total
        with dir_scandir(directory) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            parts = (*prefix, name)
            # Protected names first, as anton checks them: bytecode deeper than
            # the depth limit is never content and never reported.
            if sc.is_commit_protected(parts):
                continue
            relpath = "/".join(parts)
            if len(parts) > sc.COMMIT_MAX_DEPTH:
                # Reported, as anton reports it; what lies below is not read.
                listing.skipped.append(relpath)
                continue
            if not is_child_name(name) or not sc.is_transportable_path(parts):
                listing.skipped.append(relpath)
                continue
            try:
                found = dir_lstat(directory, name)
                child = open_pinned_child(directory, name) if stat.S_ISDIR(found.st_mode) else None
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno not in UNREADABLE_PATH_ERRNOS:
                    raise
                listing.skipped.append(relpath)
                continue
            if child is not None:
                try:
                    visit(child, parts)
                finally:
                    child.close()
            elif stat.S_ISREG(found.st_mode):
                listing.files[relpath] = StagedFile(found.st_size, found.st_mtime_ns, stat.S_IMODE(found.st_mode))
                total += found.st_size
                if len(listing.files) > sc.COMMIT_MAX_FILES:
                    raise StagingTooLarge(f"more than {sc.COMMIT_MAX_FILES} files")
                if total > sc.COMMIT_MAX_BYTES:
                    raise StagingTooLarge(f"more than {sc.COMMIT_MAX_BYTES} bytes")
            else:
                listing.skipped.append(relpath)

    visit(folder, ())
    return listing
