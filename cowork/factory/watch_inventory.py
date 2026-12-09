"""Metadata used to recover missed native events on registered Library and memory paths."""

import ctypes
import errno
import os
import struct
import sys
from typing import NamedTuple

from cowork.common.paths import PinnedDir, dir_lstat


class FileStamp(NamedTuple):
    device: int
    inode: int
    links: int
    mode: int
    size: int
    modified: int
    changed: int

    @classmethod
    def from_stat(cls, *, info: os.stat_result) -> "FileStamp":
        return cls(info.st_dev, info.st_ino, info.st_nlink, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def child_stamp(*, folder: PinnedDir, name: str) -> FileStamp | None:
    try:
        info = dir_lstat(folder, name)
    except FileNotFoundError:
        return None
    return FileStamp.from_stat(info=info)


def directory_stamp(*, folder: PinnedDir) -> FileStamp:
    info = os.fstat(folder.fd) if folder.fd is not None else folder.path.lstat()
    return FileStamp.from_stat(info=info)


# Darwin returns ATTR_DIR_ENTRYCOUNT independently of the event queue. A count
# check doesn't open a child or enumerate a folder that handled ordinary events.
if sys.platform == "darwin":
    _fgetattrlist = ctypes.CDLL(None, use_errno=True).fgetattrlist
    _fgetattrlist.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong)
    _fgetattrlist.restype = ctypes.c_int
    _ATTR_DIR_ENTRYCOUNT = 0x2
    _ATTR_CMN_RETURNED_ATTRS = 0x80000000
    _entrycount = struct.pack("=HHIIIII", 5, 0, _ATTR_CMN_RETURNED_ATTRS, 0, _ATTR_DIR_ENTRYCOUNT, 0, 0)


def directory_count(*, folder: PinnedDir) -> int | None:
    if sys.platform != "darwin" or folder.fd is None:
        return None
    # Length, five returned attribute masks, and (when supported) the entry count.
    result = (ctypes.c_uint32 * 7)()
    if _fgetattrlist(folder.fd, _entrycount, result, ctypes.sizeof(result), 0) == 0:
        return result[6] if result[0] == ctypes.sizeof(result) and result[3] & _ATTR_DIR_ENTRYCOUNT else None
    if ctypes.get_errno() not in (errno.EINVAL, errno.ENOTSUP, errno.ENOSYS):
        raise OSError(ctypes.get_errno(), "Could not read the directory entry count")
    return None
