"""Helpers for tests of a desktop project's private .anton (cowork.common.private_project)."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

#: Another account's uid, as a folder another account owns reports it.
OTHER_UID = os.geteuid() + 1 if hasattr(os, "geteuid") else -1

#: nobody's uid on Linux: a real account other than the runner's, which root
#: can make a file's owner with chown.
NOBODY_UID = 65534

#: LOCAL SERVICE: an account other than the runner's, which an elevated
#: Windows runner can make a folder's owner with icacls /setowner.
LOCAL_SERVICE_SID = "S-1-5-19"


def with_uid(st: os.stat_result, uid: int) -> os.stat_result:
    """``st`` with its owner replaced by ``uid``, every other field kept."""
    return _with_field(st, stat.ST_UID, uid)


def with_gid(st: os.stat_result, gid: int) -> os.stat_result:
    """``st`` with its group replaced by ``gid``, every other field kept."""
    return _with_field(st, stat.ST_GID, gid)


def with_device(st: os.stat_result, device: int) -> os.stat_result:
    """``st`` with its device replaced by ``device``, as a mount point reports it, every other field kept."""
    return _with_field(st, stat.ST_DEV, device)


def with_inode(st: os.stat_result, inode: int) -> os.stat_result:
    """``st`` with its file number replaced by ``inode``, every other field kept."""
    return _with_field(st, stat.ST_INO, inode)


def _with_field(st: os.stat_result, index: int, value: int) -> os.stat_result:
    """``st`` with the field at ``index`` (a ``stat.ST_*`` index) replaced by ``value``."""
    values = list(st)
    values[index] = value
    extra = {
        name: getattr(st, name)
        for name in (
            "st_atime", "st_mtime", "st_ctime", "st_atime_ns", "st_mtime_ns", "st_ctime_ns",
            "st_blksize", "st_blocks", "st_rdev", "st_flags", "st_gen", "st_birthtime",
        )
        if hasattr(st, name)
    }
    return os.stat_result(values, extra)


def _as_root(*command: str) -> subprocess.CompletedProcess[bytes]:
    """Run ``command`` as root: directly when the tests run as root, else through ``sudo -n``."""
    prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
    return subprocess.run([*prefix, *command], capture_output=True, check=False)


#: How as_another_account runs a command as nobody.
_AS_NOBODY = ("sudo", "-n", "-u", "nobody")


def _skip_unless_it_runs(probe) -> None:
    """Skip unless ``probe``, a call that runs ``true`` as root or as nobody, succeeds here.

    That needs root or a ``sudo -n`` that asks no password. In Linux CI it
    fails instead: GitHub's runner has passwordless sudo, so a skip there
    would hide a guard that no longer holds.
    """
    try:
        runs = probe().returncode == 0
    except FileNotFoundError:  # no sudo installed
        runs = False
    if not runs:
        if os.environ.get("CI") and sys.platform.startswith("linux"):
            pytest.fail("Linux CI must act as another account for real, but sudo -n can't run here")
        pytest.skip("needs root or a sudo -n that asks no password, to act as another account")


@contextmanager
def owned_by_another_account(*paths: Path) -> Iterator[None]:
    """Make ``paths`` belong to nobody for real while the block runs, then give them back.

    It needs root or a ``sudo -n`` that asks no password (_skip_unless_it_runs).
    """
    _skip_unless_it_runs(lambda: _as_root("true"))
    names = [str(path) for path in paths]
    _as_root("chown", str(NOBODY_UID), *names).check_returncode()
    try:
        yield
    finally:
        _as_root("chown", str(os.geteuid()), *names).check_returncode()


@contextmanager
def owned_by_root(*paths: Path, gid: int) -> Iterator[None]:
    """Make ``paths`` belong to root and the group ``gid`` for real while the
    block runs, as a run of anton with sudo leaves a file, then give them back.

    It needs root or a ``sudo -n`` that asks no password (_skip_unless_it_runs).
    """
    _skip_unless_it_runs(lambda: _as_root("true"))
    names = [str(path) for path in paths]
    _as_root("chown", f"0:{gid}", *names).check_returncode()
    try:
        yield
    finally:
        _as_root("chown", f"{os.geteuid()}:{os.getegid()}", *names).check_returncode()


def as_another_account(script: str, *, cwd: Path, env: dict[str, str] | None = None) -> None:
    """Run each line of the shell ``script`` in ``cwd`` as nobody, a real account other than the runner's.

    Each line runs whether the one before it failed or not, as another
    account trying each way in would. ``cwd`` and the folders the lines
    touch must be ones nobody can reach. It needs a ``sudo -n`` that asks
    no password (_skip_unless_it_runs).
    """
    _skip_unless_it_runs(lambda: subprocess.run([*_AS_NOBODY, "true"], capture_output=True, check=False))
    settings = [f"{key}={value}" for key, value in (env or {}).items()]
    for line in script.strip().splitlines():
        subprocess.run([*_AS_NOBODY, "env", *settings, "sh", "-c", line], cwd=cwd, capture_output=True, check=False)


def remove_as_root(*paths: Path) -> None:
    """Remove ``paths``, and whatever another account left in them, as root."""
    _as_root("rm", "-rf", *(str(path) for path in paths))


def report_folders_as_another_accounts(monkeypatch, *, uid: int = OTHER_UID) -> None:
    """Make every open folder report another account as its owner, as a
    folder another account made does, while a file this process makes still
    reports this process's own account. That is what tells a folder another
    account owns from a mount that records no owners. With ``uid`` 0 each
    reports root, as a folder a run with sudo made does."""
    real_fstat = os.fstat

    def fstat(fd):
        st = real_fstat(fd)
        return with_uid(st, uid) if stat.S_ISDIR(st.st_mode) else st

    monkeypatch.setattr(os, "fstat", fstat)


def report_entries_as_another_accounts(
    monkeypatch, *names: str, follow: bool = False, uid: int = OTHER_UID
) -> None:
    """Make the entries ``names`` report another account as their owner when
    stat'd by name relative to a folder (dir_lstat, or dir_stat with
    ``follow``), as entries another account planted do. With ``uid`` 0 they
    report root, as entries a run with sudo left do."""
    real_stat = os.stat

    def stat_entry(path, *, dir_fd=None, follow_symlinks=True):
        st = real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        if dir_fd is not None and os.fspath(path) in names and follow_symlinks == follow:
            return with_uid(st, uid)
        return st

    def lstat_entry(path, *, dir_fd=None):
        return stat_entry(path, dir_fd=dir_fd, follow_symlinks=False)

    monkeypatch.setattr(os, "stat", stat_entry)
    monkeypatch.setattr(os, "lstat", lstat_entry)


def report_entries_as_roots(
    monkeypatch, *names: str, gid: int | None = None, link_targets: bool = False
) -> None:
    """Make the entries ``names`` report root as their owner when lstat'd by
    name relative to a folder, as entries a run of anton with sudo left do.
    With ``link_targets``, what such an entry links to reports root too. With
    ``gid``, each reports that group as well, so a test picks whether the
    user's read access comes from the group's bits or the others'."""
    real_stat = os.stat

    def stat_entry(path, *, dir_fd=None, follow_symlinks=True):
        st = real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        if dir_fd is not None and os.fspath(path) in names and (link_targets or not follow_symlinks):
            st = with_uid(st, 0)
            if gid is not None:
                st = with_gid(st, gid)
        return st

    def lstat_entry(path, *, dir_fd=None):
        return stat_entry(path, dir_fd=dir_fd, follow_symlinks=False)

    monkeypatch.setattr(os, "stat", stat_entry)
    monkeypatch.setattr(os, "lstat", lstat_entry)


def report_paths_as(monkeypatch, *paths: Path, uid: int, gid: int | None = None) -> None:
    """Make the entries at ``paths`` report ``uid`` as their owner, and ``gid``
    as their group when given, when lstat'd by their full path, as a link's
    resolution reads each entry on its way (private_project._resolve_link)."""
    real_stat = os.stat
    wanted = {os.fspath(path) for path in paths}

    def stat_path(path, *, dir_fd=None, follow_symlinks=True):
        st = real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        if dir_fd is None and not follow_symlinks and os.fspath(path) in wanted:
            st = with_uid(st, uid)
            if gid is not None:
                st = with_gid(st, gid)
        return st

    def lstat_path(path, *, dir_fd=None):
        return stat_path(path, dir_fd=dir_fd, follow_symlinks=False)

    monkeypatch.setattr(os, "stat", stat_path)
    monkeypatch.setattr(os, "lstat", lstat_path)


def report_identities_as(monkeypatch, *paths: Path, uid: int, gid: int | None = None) -> None:
    """Make the entries at ``paths`` report ``uid`` as their owner, and ``gid``
    as their group when given, however they are read: by full path, by name
    in their folder, through a link, or by descriptor. Each is known by its
    device and file number, as an entry root owns for real reports itself to
    every stat."""
    known = {(found.st_dev, found.st_ino) for found in (os.lstat(path) for path in paths)}
    real_stat = os.stat
    real_fstat = os.fstat

    def owned(st: os.stat_result) -> os.stat_result:
        if (st.st_dev, st.st_ino) not in known:
            return st
        st = with_uid(st, uid)
        return st if gid is None else with_gid(st, gid)

    def stat_any(path, *, dir_fd=None, follow_symlinks=True):
        return owned(real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks))

    def lstat_any(path, *, dir_fd=None):
        return stat_any(path, dir_fd=dir_fd, follow_symlinks=False)

    monkeypatch.setattr(os, "stat", stat_any)
    monkeypatch.setattr(os, "lstat", lstat_any)
    monkeypatch.setattr(os, "fstat", lambda fd: owned(real_fstat(fd)))


def report_devices_as(monkeypatch, *paths: Path, device: int) -> None:
    """Make the entries at ``paths`` report ``device`` as their device however
    they are read: by full path, by name in their folder, through a link, or
    by descriptor, as every file on a mount reports the mount's own device.
    Each is known by its device and file number, read now."""
    known = {(found.st_dev, found.st_ino) for found in (os.lstat(path) for path in paths)}
    real_stat = os.stat
    real_fstat = os.fstat

    def mounted(st: os.stat_result) -> os.stat_result:
        return with_device(st, device) if (st.st_dev, st.st_ino) in known else st

    def stat_any(path, *, dir_fd=None, follow_symlinks=True):
        return mounted(real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks))

    def lstat_any(path, *, dir_fd=None):
        return stat_any(path, dir_fd=dir_fd, follow_symlinks=False)

    monkeypatch.setattr(os, "stat", stat_any)
    monkeypatch.setattr(os, "lstat", lstat_any)
    monkeypatch.setattr(os, "fstat", lambda fd: mounted(real_fstat(fd)))


def windows_user_sid() -> str:
    """The SID of the account the tests run as, from the process token."""
    import win32api
    import win32con
    import win32security as security

    token = security.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)
    try:
        return security.ConvertSidToStringSid(security.GetTokenInformation(token, security.TokenUser)[0])
    finally:
        token.Close()


@contextmanager
def without_backup_privileges() -> Iterator[None]:
    """Disable SeBackupPrivilege and SeRestorePrivilege in this process's token while the block runs, and set each back as it was after.

    A desktop user's token lacks both. An elevated account, such as the CI
    runner's, holds them, and an open with backup semantics, which every
    folder open and ``os.listdir`` make on Windows, passes a folder's deny
    entry while one is enabled. A privilege the token lacks stays as it is.
    """
    import win32api
    import win32con
    import win32security as security

    token = security.OpenProcessToken(
        win32api.GetCurrentProcess(), win32con.TOKEN_ADJUST_PRIVILEGES | win32con.TOKEN_QUERY
    )
    try:
        disabled = [
            (security.LookupPrivilegeValue(None, name), 0) for name in ("SeBackupPrivilege", "SeRestorePrivilege")
        ]
        previous = security.AdjustTokenPrivileges(token, False, disabled)
        try:
            yield
        finally:
            if previous:
                security.AdjustTokenPrivileges(token, False, previous)
    finally:
        token.Close()


def windows_grants(path: Path) -> tuple[set[str], bool]:
    """The SIDs the access list at ``path`` names, and whether the list is protected."""
    import win32security as security

    descriptor = security.GetNamedSecurityInfo(str(path), security.SE_FILE_OBJECT, security.DACL_SECURITY_INFORMATION)
    acl = descriptor.GetSecurityDescriptorDacl()
    sids = {security.ConvertSidToStringSid(acl.GetAce(i)[-1]) for i in range(acl.GetAceCount())}
    protected = bool(descriptor.GetSecurityDescriptorControl()[0] & security.SE_DACL_PROTECTED)
    return sids, protected


def icacls(*arguments: str | Path) -> None:
    """Run icacls from System32 by its full path."""
    tool = Path(os.environ["SystemRoot"]) / "System32" / "icacls.exe"
    subprocess.run([str(tool), *(str(argument) for argument in arguments)], check=True, capture_output=True)
