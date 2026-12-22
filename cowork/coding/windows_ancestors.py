"""Short-lived directory attribute access for PowerShell on Windows Local turns.

Only the offline sandbox SID gets FILE_READ_ATTRIBUTES on the containers
between the user profile and the selected directory. Never inherit, list,
grant writes, follow a redirect, or restore a saved descriptor over new rules.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, suppress
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
from typing import Iterator

log = logging.getLogger(__name__)
_lock = threading.RLock()
_active: dict[Path, tuple[int, ExitStack]] = {}


def _parents(folder: Path) -> list[Path]:
    home = Path.home()
    if not folder.is_relative_to(home):
        return []
    relative = folder.relative_to(home)
    if not relative.parts or relative.parts[0].startswith(".") or relative.parts[0].lower() == "appdata":
        raise ValueError("Select a dedicated project folder.")
    return [home.joinpath(*relative.parts[:n]) for n in range(1, len(relative.parts))]


def _records() -> Path:
    return Path(os.environ["LOCALAPPDATA"]) / "MindsHub" / "windows-local-leases"


@contextmanager
def _exclusive(path: Path) -> Iterator[Path]:
    import msvcrt
    directory = _records()
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(os.path.normcase(str(path)).encode()).hexdigest()
    with (directory / (key + ".lock")).open("a+b") as handle:
        handle.seek(0)
        # A second Cowork process must not borrow and then lose this grant.
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        yield directory / (key + ".json")


@contextmanager
def _pin(folder: Path):
    import win32file
    import win32con as flags

    # 0x00200000 is FILE_FLAG_OPEN_REPARSE_POINT, absent from win32con.
    # Exclude delete sharing while inspecting a path and writing its DACL.
    with ExitStack() as stack:
        for path in [*_parents(folder), folder]:
            handle = win32file.CreateFile(
                str(path), 0, flags.FILE_SHARE_READ | flags.FILE_SHARE_WRITE, None,
                flags.OPEN_EXISTING, flags.FILE_FLAG_BACKUP_SEMANTICS | 0x00200000, None,
            )
            stack.callback(handle.Close)
            if path.is_symlink() or path.is_junction() or path.resolve(strict=True) != path:
                raise RuntimeError("The selected Windows folder changed.")
        yield


def _identity(path: Path) -> list[int]:
    info = path.stat()
    return [info.st_dev, info.st_ino]


def _state(path: Path):
    import win32security as win
    sd = win.GetFileSecurity(str(path), win.DACL_SECURITY_INFORMATION | win.OWNER_SECURITY_INFORMATION)
    acl = sd.GetSecurityDescriptorDacl()
    if acl is None or not acl.GetAceCount():
        raise RuntimeError("Cannot safely change this folder's permissions.")
    entries = [acl.GetAce(i) for i in range(acl.GetAceCount())]
    if any(entry[0][0] != win.ACCESS_ALLOWED_ACE_TYPE for entry in entries):
        raise RuntimeError("This Windows folder has custom access rules. Choose another folder.")
    return str(sd.GetSecurityDescriptorOwner()), sd.GetSecurityDescriptorControl(), entries


def _signature(state) -> str:
    owner, control, entries = state
    parts = [owner, control, [(kind, mask, str(sid)) for kind, mask, sid in entries]]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _replace(path: Path, before, after) -> None:
    import win32security as win
    acl = win.ACL()
    for (_, flags), mask, sid in after[2]:
        acl.AddAccessAllowedAceEx(win.ACL_REVISION, flags, mask, sid)
    descriptor = win.SECURITY_DESCRIPTOR()
    descriptor.SetSecurityDescriptorDacl(True, acl, False)
    if _signature(_state(path)) != _signature(before):
        raise RuntimeError("Windows folder permissions changed. Please try again.")
    win.SetFileSecurity(str(path), win.DACL_SECURITY_INFORMATION, descriptor)
    if _signature(_state(path)) != _signature(after):
        raise RuntimeError("Unable to verify Windows folder permissions.")


class RestoreRefused(RuntimeError):
    """Our rule could not be removed without overwriting someone else's change."""


def _refuse(path: Path, record: Path, message: str) -> None:
    # Keep the journal for manual cleanup, but out of the way: left in place,
    # every later grant on this folder would retry the same refused restore.
    record.replace(record.with_suffix(".refused"))
    log.warning("Windows Local left a read-attributes rule on %s: %s", path, message)
    raise RestoreRefused(message)


def _revoke(path: Path, record: Path) -> None:
    from ntsecuritycon import FILE_READ_ATTRIBUTES
    import win32security as win

    data = json.loads(record.read_text(encoding="utf8"))
    if data["path"] != str(path) or data["identity"] != _identity(path):
        _refuse(path, record, "Windows folder identity changed. Refusing permission cleanup.")
    current = _state(path)
    if _signature(current) != data["before"]:
        sid = win.LookupAccountName(None, os.environ["COMPUTERNAME"] + r"\CodexSandboxOffline")[0]
        first, *others = current[2]
        previous = (*current[:2], others)
        if (first[:2] != ((win.ACCESS_ALLOWED_ACE_TYPE, 0), FILE_READ_ATTRIBUTES)
                or str(first[2]) != str(sid) or _signature(previous) != data["before"]):
            _refuse(path, record, "Windows permissions changed independently. Refusing to overwrite them.")
        _replace(path, current, previous)
    record.unlink()


@contextmanager
def _grant(path: Path):
    import win32security as win
    from ntsecuritycon import FILE_READ_ATTRIBUTES

    with _exclusive(path) as record:
        if record.exists():
            with suppress(RestoreRefused):
                _revoke(path, record)
        sid = win.LookupAccountName(None, os.environ["COMPUTERNAME"] + r"\CodexSandboxOffline")[0]
        original = _state(path)
        rules = [(header, mask) for header, mask, ace_sid in original[2] if str(ace_sid) == str(sid)]
        if rules == [((win.ACCESS_ALLOWED_ACE_TYPE, 0), FILE_READ_ATTRIBUTES)]:
            # A refused restore can leave this exact non-inheriting rule behind.
            # Never borrow broader, inherited, inherit-only or duplicate rules.
            yield
            return
        if rules:
            raise RuntimeError("This folder already has a custom Windows sandbox rule.")
        # Write ahead. The journal never supplies an ACL, SID or permissions to apply.
        tmp = record.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8") as f:
            json.dump(dict(path=str(path), identity=_identity(path), before=_signature(original)), f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(record)
        try:
            rule = ((win.ACCESS_ALLOWED_ACE_TYPE, 0), FILE_READ_ATTRIBUTES, sid)
            _replace(path, original, (*original[:2], [rule, *original[2]]))
            yield
        finally:
            _revoke(path, record)


@contextmanager
def _shared(path: Path):
    with _lock:
        count, stack = _active.get(path, (0, ExitStack()))
        if not count:
            stack.enter_context(_grant(path))
        _active[path] = (count + 1, stack)
    try:
        yield
    finally:
        with _lock:
            count, stack = _active.pop(path)
            if count == 1:
                stack.close()
            else:
                _active[path] = (count - 1, stack)


@contextmanager
def access(folder: Path, expected_identity: tuple[int, int]):
    with ExitStack() as stack:
        stack.enter_context(_pin(folder))
        if tuple(_identity(folder)) != expected_identity:
            raise RuntimeError("The Windows Local folder has changed.")
        for path in _parents(folder):
            stack.enter_context(_shared(path))
        yield


def recover() -> None:
    """After process death the OS releases locks. Live owners remain untouched."""
    for record in _records().glob("*.json"):
        try:
            path = Path(json.loads(record.read_text(encoding="utf8"))["path"])
            if (not path.is_relative_to(Path.home()) or ".." in path.parts
                    or path not in _parents(path / "child")):
                continue
            with _lock:
                if path in _active:
                    continue
                with _exclusive(path) as expected:
                    if expected == record:
                        with _pin(path):
                            _revoke(path, record)
        except Exception:  # A damaged journal or Win32 error must not block app startup.
            log.warning("Windows Local cleanup deferred for %s", record.stem)
