"""Publish a completed Library attachment to one pinned project directory without replacing a file."""

import errno
import hashlib
import os
import shutil
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import BinaryIO

from cowork.common.paths import (
    O_NOFOLLOW, O_NONBLOCK, PinnedDir, dir_fsync, dir_lstat, dir_open, dir_publish_exclusively, dir_unlink,
    is_child_name, open_pinned_child, pinned_dir,
)
from cowork.factory.library import LibraryError
from cowork.factory.library_contracts import LibraryAttachment


def valid_attachment_name(*, name: str) -> str:
    name = name.strip()
    if not is_child_name(name) or name.startswith(".") or any(ord(char) < 32 or char == "\x7f" for char in name):
        raise LibraryError("invalid_attachment_name")
    try:
        os.fsencode(name)
    except UnicodeError as error:
        raise LibraryError("invalid_attachment_name") from error
    return name


@contextmanager
def project_directory(*, path: Path) -> Iterator[PinnedDir]:
    # Match the upload's pinned store and project directory. On Windows also
    # reject directory junctions, which a simple is_symlink check can miss.
    try:
        if not is_child_name(path.name):
            raise LibraryError("attachment_unavailable")
        for directory in (path.parent, path):
            entry = directory.lstat()
            if not stat.S_ISDIR(entry.st_mode) or getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise LibraryError("attachment_unavailable")
        with pinned_dir(path.parent, nofollow_base=True) as parent, closing(open_pinned_child(parent, path.name)) as root:
            yield root
    except OSError as error:
        if error.errno == errno.ENAMETOOLONG:
            raise LibraryError("invalid_attachment_name") from error
        raise LibraryError("attachment_unavailable") from error


def directory_identity(*, root: PinnedDir) -> tuple[str, str]:
    info = os.fstat(root.fd) if root.fd is not None else root.path.lstat()
    return str(info.st_dev), str(info.st_ino)


def entry_stat(*, root: PinnedDir, name: str) -> os.stat_result | None:
    try:
        return dir_lstat(root, name)
    except FileNotFoundError:
        return None


def remove_stage(*, root: PinnedDir, name: str) -> None:
    try:
        dir_unlink(root, name)
        dir_fsync(root)
    except FileNotFoundError:
        pass


def stage_upload(
    *, root: PinnedDir, stage: str, name: str, digest: str, source: BinaryIO,
) -> LibraryAttachment:
    # A preceding process may have died during its copy, before the staged
    # identity committed. The random stage name was reserved before that copy.
    remove_stage(root=root, name=stage)
    fd = dir_open(root, stage, os.O_CREAT | os.O_EXCL | os.O_WRONLY | O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as target:
        source.seek(0)
        shutil.copyfileobj(source, target, length=256 * 1024)
        target.flush()
        os.fsync(target.fileno())
        info = os.fstat(target.fileno())
    dir_fsync(root)
    device, inode = directory_identity(root=root)
    return LibraryAttachment(name=name, sha256=digest, device=str(info.st_dev), inode=str(info.st_ino),
                             directory_device=device, directory_inode=inode)


def _matches(*, root: PinnedDir, name: str, attachment: LibraryAttachment) -> bool:
    info = entry_stat(root=root, name=name)
    if (info is None or not stat.S_ISREG(info.st_mode)
            or (str(info.st_dev), str(info.st_ino)) != (attachment.device, attachment.inode)):
        return False
    fd = dir_open(root, name, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        opened = os.fstat(stream.fileno())
        return os.path.samestat(info, opened) and hashlib.file_digest(stream, "sha256").hexdigest() == attachment.sha256


def publish_attachment(*, root: PinnedDir, stage: str, attachment: LibraryAttachment) -> None:
    if entry_stat(root=root, name=attachment.name) is None:
        if not _matches(root=root, name=stage, attachment=attachment):
            raise LibraryError("attachment_unavailable")
        try:
            dir_publish_exclusively(root=root, stage=stage, name=attachment.name)
            dir_fsync(root)
        except FileExistsError:
            raise LibraryError("project_file_exists") from None
    # A crash can leave the finished file in place before the page commit.
    # Accept only our staged file at its original identity and digest.
    if not _matches(root=root, name=attachment.name, attachment=attachment):
        raise LibraryError("project_file_exists")
