"""Open a local workspace file while Windows holds its directory chain against redirection."""

import errno
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO

from cowork.factory.watched_files import NotRegularFile

_OPEN_REPARSE_POINT = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT


@contextmanager
def hold_workspace_directory(*, path: Path, create_below: Path | None = None) -> Iterator[None]:
    """Keep each ordinary directory fixed until its caller finishes using the path."""
    import ctypes
    import pywintypes
    import win32con
    import win32file

    directory_access = 0x0001 | 0x0080  # FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES
    directory_flags = win32con.FILE_FLAG_BACKUP_SEMANTICS | _OPEN_REPARSE_POINT
    with ExitStack() as directories:
        try:
            parent = Path(path.anchor)
            for part in path.parts[1:]:
                parent /= part
                if create_below is not None and parent != create_below and parent.is_relative_to(create_below):
                    try:
                        parent.mkdir()
                    except FileExistsError:
                        pass
                handle = win32file.CreateFile(str(parent), directory_access, win32con.FILE_SHARE_READ, None,
                                              win32con.OPEN_EXISTING, directory_flags, None)
                directories.callback(handle.Close)
                attributes = win32file.GetFileInformationByHandle(handle)[0]
                if attributes & win32con.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise PermissionError(errno.ELOOP, "Workspace directory is a link")
                if not attributes & win32con.FILE_ATTRIBUTE_DIRECTORY:
                    raise NotADirectoryError(errno.ENOTDIR, "Workspace path is not a directory")
        except pywintypes.error as error:
            raise ctypes.WinError(error.winerror) from error
        yield


@contextmanager
def open_workspace_file(path: Path) -> Iterator[BinaryIO]:
    import ctypes
    import msvcrt
    import pywintypes
    import win32con
    import win32file

    with hold_workspace_directory(path=path.parent):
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
