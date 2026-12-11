"""Read an artifact folder's files into memory, and write them into a new one.

Two features copy an artifact folder's files: a full-stack app copied from a
person who shared it (cowork.services.live_apps), and an artifact moved from
Cowork Desktop to the person's Cowork Cloud (cowork.services.artifact_move).
Both read with no-follow opens below a pinned folder, refuse a hard-linked
file and anything that isn't a regular file, stop at a cap before a huge tree
is read whole, and write each file with ``O_EXCL`` no-follow opens. The rules
live here once; each feature decides which files it takes.
"""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import NamedTuple

from cowork.common.paths import (
    O_NOFOLLOW,
    PinnedDir,
    dir_mkdir,
    dir_open,
    dir_scandir,
    open_pinned_child,
    read_bounded,
)

# How deep a copied tree may go.
COPY_MAX_DEPTH = 32


class CopyRefused(ValueError):
    """The folder holds something the copy rule refuses. The message names
    the path, never content."""


class BundleFile(NamedTuple):
    """One file of a copy: its path inside the artifact folder, and its bytes."""

    path: PurePosixPath
    content: bytes


class CopyCaps(NamedTuple):
    files: int
    file_bytes: int
    total_bytes: int


def check_name(name: str, *, path: PurePosixPath) -> None:
    """Refuse a path component that could escape or confuse the folder."""
    if name in {"", ".", ".."} or "/" in name or "\\" in name or "\0" in name:
        raise CopyRefused(f"{path} has a name the copy refuses")


def read_regular(folder: PinnedDir, name: str, *, path: PurePosixPath, limit: int) -> bytes | None:
    """The bytes of regular file ``name`` in ``folder``, or None when there is
    none. Refuses a link, a hard-linked file, anything but a regular file, and
    a file over ``limit`` bytes."""
    try:
        # Non-blocking, so a FIFO planted at the name can't hold the open.
        fd = dir_open(folder, name, os.O_RDONLY | O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise CopyRefused(f"{path} is a link") from None
        raise CopyRefused(f"{path} can't be read as a regular file") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise CopyRefused(f"{path} isn't a regular file")
        if info.st_nlink > 1:
            raise CopyRefused(f"{path} has a second name (a hard link)")
        if info.st_size > limit:
            raise CopyRefused(f"{path} is larger than {limit} bytes")
        return b"".join(read_bounded(fd, info.st_size))
    finally:
        os.close(fd)


def add_capped(out: list[BundleFile], file: BundleFile, *, caps: CopyCaps, what: str) -> None:
    """Add ``file`` to ``out``, refusing as soon as ``out`` passes a cap, so a
    huge tree is never read whole. ``what`` names the copy in the refusal."""
    out.append(file)
    if len(out) > caps.files:
        raise CopyRefused(f"{what} has more than {caps.files} files")
    if sum(len(copied.content) for copied in out) > caps.total_bytes:
        raise CopyRefused(f"{what}'s files are larger than {caps.total_bytes} bytes")


# Decides, before the copy rule runs, whether an entry is left out: called
# with the entry and its path in the artifact, it answers True to skip it.
SkipEntry = Callable[[os.DirEntry, PurePosixPath], bool]


def read_tree(
    folder: PinnedDir,
    path: PurePosixPath,
    *,
    depth: int,
    caps: CopyCaps,
    out: list[BundleFile],
    what: str,
    skip: SkipEntry | None = None,
) -> None:
    """Every regular file below ``folder``, at ``path`` in the artifact, into
    ``out``. A link is refused unless ``skip`` leaves it out first."""
    if depth > COPY_MAX_DEPTH:
        raise CopyRefused(f"{path} is more than {COPY_MAX_DEPTH} folders deep")
    for entry in sorted(dir_scandir(folder), key=lambda entry: entry.name):
        child = path / entry.name
        check_name(entry.name, path=child)
        if skip is not None and skip(entry, child):
            continue
        if entry.is_symlink():
            raise CopyRefused(f"{child} is a link")
        if entry.is_dir(follow_symlinks=False):
            below = open_pinned_child(folder, entry.name)
            try:
                read_tree(below, child, depth=depth + 1, caps=caps, out=out, what=what, skip=skip)
            finally:
                below.close()
            continue
        content = read_regular(folder, entry.name, path=child, limit=caps.file_bytes)
        if content is not None:
            add_capped(out, BundleFile(child, content), caps=caps, what=what)


def write_file(folder: PinnedDir, file: BundleFile) -> None:
    """Write ``file`` below ``folder``, making its parent folders, with no-follow
    opens; a file already at the path is refused (``O_EXCL``)."""
    *parents, name = file.path.parts
    opened: list[PinnedDir] = []
    here = folder
    try:
        for part in parents:
            try:
                dir_mkdir(here, part)
            except FileExistsError:
                pass
            here = open_pinned_child(here, part)
            opened.append(here)
        fd = dir_open(here, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW, 0o644)
        try:
            view = memoryview(file.content)
            while view:
                view = view[os.write(fd, view):]
        finally:
            os.close(fd)
    finally:
        for pinned in reversed(opened):
            pinned.close()
