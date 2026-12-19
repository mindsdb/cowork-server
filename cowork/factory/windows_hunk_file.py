"""Open a local workspace file while Windows holds its directory chain against redirection."""

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePath
from typing import BinaryIO, NamedTuple

from cowork.factory.watched_files import NotRegularFile
from cowork.services.artifact_files import _NAME_SURROGATE_TAG

_OPEN_REPARSE_POINT = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT


class HeldFolder(NamedTuple):
    """One folder on the way to a held path, and whether it is held as the
    folder it opens, following a link or junction, rather than refused as one."""

    path: PurePath
    follows: bool

    def refuses(self, *, attributes: int, reparse_tag: int) -> bool:
        """Whether the folder, held with ``attributes`` and, for a reparse
        point, ``reparse_tag``, is refused as a link: one that doesn't follow
        a link and is a reparse point that stands for another path, such as a
        symlink, a junction or a mount point (``_NAME_SURROGATE_TAG``). Any
        other reparse point, such as a OneDrive folder's cloud placeholder or
        a ProjFS folder, is a folder in place, as ``os.lstat`` and the
        artifact reads take it (``refuse_link_by_lstat``)."""
        return (
            not self.follows and bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            and bool(reparse_tag & _NAME_SURROGATE_TAG)
        )


def held_folders(*, path: PurePath, base: PurePath | None = None) -> list[HeldFolder]:
    """Each folder below ``path``'s anchor, down to ``path`` itself, in that
    order. With ``base``, ``path`` names a folder at or below ``base``, and
    ``base`` and each folder above it follow a link, as ``named_folder``
    opens ``base`` following links on POSIX, while no folder below ``base``
    may be a link (``HeldFolder.refuses``). With no ``base``, no folder may
    be one. Raises ``ValueError`` for a ``path`` outside ``base``."""
    if base is not None and not path.is_relative_to(base):
        raise ValueError("A held path must sit at or below its base")
    followed = 0 if base is None else len(base.parts)
    held = []
    parent = type(path)(path.anchor)
    for part in path.parts[1:]:
        parent /= part
        held.append(HeldFolder(path=parent, follows=len(parent.parts) <= followed))
    return held


@contextmanager
def hold_workspace_directory(
    *, path: Path, create_below: Path | None = None, base: Path | None = None,
) -> Iterator[None]:
    """Keep each ordinary directory fixed until its caller finishes using the
    path. With ``base``, ``base`` and each folder above it may be a link or a
    junction, and each is held as the folder it opens (``held_folders``).
    Every other folder is held as itself and refused when it is a link
    (``HeldFolder.refuses``)."""
    import ctypes
    import pywintypes
    import win32con
    import win32file

    directory_access = 0x0001 | 0x0080  # FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES
    with ExitStack() as directories:
        try:
            for folder in held_folders(path=path, base=base):
                parent = Path(folder.path)
                if create_below is not None and parent != create_below and parent.is_relative_to(create_below):
                    try:
                        parent.mkdir()
                    except FileExistsError:
                        pass
                directory_flags = win32con.FILE_FLAG_BACKUP_SEMANTICS | (0 if folder.follows else _OPEN_REPARSE_POINT)
                handle = win32file.CreateFile(str(parent), directory_access, win32con.FILE_SHARE_READ, None,
                                              win32con.OPEN_EXISTING, directory_flags, None)
                directories.callback(handle.Close)
                attributes = win32file.GetFileInformationByHandle(handle)[0]
                reparse_tag = 0
                if not folder.follows and attributes & win32con.FILE_ATTRIBUTE_REPARSE_POINT:
                    reparse_tag = win32file.GetFileInformationByHandleEx(
                        handle, win32file.FileAttributeTagInfo,
                    )["ReparseTag"]
                if folder.refuses(attributes=attributes, reparse_tag=reparse_tag):
                    raise PermissionError(errno.ELOOP, "Workspace directory is a link")
                if not attributes & win32con.FILE_ATTRIBUTE_DIRECTORY:
                    raise NotADirectoryError(errno.ENOTDIR, "Workspace path is not a directory")
        except pywintypes.error as error:
            raise ctypes.WinError(error.winerror) from error
        yield


@contextmanager
def open_workspace_file(path: Path, *, base: Path | None = None) -> Iterator[BinaryIO]:
    """Open ``path``, an ordinary file, while its folders are held
    (``hold_workspace_directory``, which takes ``base``)."""
    import ctypes
    import msvcrt
    import pywintypes
    import win32con
    import win32file

    with hold_workspace_directory(path=path.parent, base=base):
        try:
            # Keep reading this file object while an editor replaces its directory entry.
            sharing = win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE | win32con.FILE_SHARE_DELETE
            flags = win32con.FILE_FLAG_BACKUP_SEMANTICS | _OPEN_REPARSE_POINT
            handle = win32file.CreateFile(str(path), win32con.GENERIC_READ, sharing, None,
                                          win32con.OPEN_EXISTING, flags, None)
            try:
                if win32file.GetFileType(handle) != win32con.FILE_TYPE_DISK:
                    raise NotRegularFile("Workspace file is not regular")
                attributes = win32file.GetFileInformationByHandle(handle)[0]
                if attributes & win32con.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise PermissionError(errno.ELOOP, "Workspace file is a link")
                if attributes & win32con.FILE_ATTRIBUTE_DIRECTORY:
                    raise NotRegularFile("Workspace file is not regular")
                fd = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | os.O_BINARY)
            except BaseException:
                handle.Close()
                raise
            handle.Detach()
        except pywintypes.error as error:
            raise ctypes.WinError(error.winerror) from error
    with os.fdopen(fd, "rb") as stream:
        yield stream
