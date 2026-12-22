"""Set up Codex's Windows sandbox only when the person asks for it.

Codex sets its sandbox up the first time a command needs it, which shows a
full-screen administrator prompt. Declining only fails that command, so the
next one asks again. A sandboxed command therefore waits here until ``run``,
the "Set up" button, has finished once.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from cowork.coding.contracts import PermissionMode, WorkspaceReasonCode
from cowork.coding.workspace import WorkspaceError

#: Codex's code for an administrator prompt that was declined, or timed out.
_DECLINED_CODE = "orchestrator_helper_launch_canceled"
# Covers the prompt as well as setup, so leave room for a slow approval.
_SETUP_SECONDS = 300
_MARKER = Path(".sandbox", "setup_marker.json")
_ACCOUNTS = Path(".sandbox-secrets", "sandbox_users.json")

_running = threading.Lock()
#: Homes whose last prompt was declined. Codex can ask again with both files in
#: place, for example when an account was removed, so the files can't tell.
_declined: set[Path] = set()


def _is_elevated() -> bool:
    import ctypes

    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def required(home: Path) -> bool:
    """Whether a sandboxed command using this Codex home would show the prompt."""
    if sys.platform != "win32" or _is_elevated():
        return False
    return home in _declined or not all(os.path.isfile(home / name) for name in (_MARKER, _ACCOUNTS))


def problem() -> WorkspaceError:
    return WorkspaceError(
        "Windows needs an administrator to approve the Code sandbox. Open Task settings and choose Set up "
        "under Windows sandbox, then try again.",
        reason=WorkspaceReasonCode.windows_sandbox_setup,
    )


def require(home: Path) -> None:
    if required(home):
        raise problem()


def note_output(home: Path | None, output: str | None) -> None:
    """Remember a declined prompt that a sandboxed command reported, and refuse the ones after it."""
    if home is not None and sys.platform == "win32" and _DECLINED_CODE in (output or ""):
        _declined.add(home)
        raise problem()


def _accounts_version(home: Path) -> int | None:
    try:
        return (home / _ACCOUNTS).stat().st_mtime_ns
    except OSError:
        return None


@contextmanager
def recorded(home: Path, *others: Path) -> Iterator[None]:
    """Run a setup, and keep what each Codex home says about it true.

    A full setup gives the sandbox accounts, which every home shares, new
    passwords. The ones ``others`` hold then stop working, and Codex would find
    out at their next command and show the prompt again.
    """
    before = _accounts_version(home)
    yield
    _declined.discard(home)
    if _accounts_version(home) != before:
        for other in others:
            (other / _ACCOUNTS).unlink(missing_ok=True)


def run(home: Path, *others: Path) -> None:
    """Set the sandbox up, showing the administrator prompt at most once."""
    from cowork.coding import check_sandbox

    if not required(home):
        return
    if not _running.acquire(blocking=False):
        raise RuntimeError("Windows sandbox setup is already running.")
    try:
        folder = home.parent / "sandbox-setup"
        folder.mkdir(parents=True, exist_ok=True)
        policy = check_sandbox.CheckPolicy.for_task(PermissionMode.read_only, False, sandbox_home=home)
        environment = check_sandbox.sandbox_environment(check_sandbox.check_environment(os.environ), policy)
        # Any sandboxed command makes Codex run its setup first.
        argv = check_sandbox.sandboxed_argv(["cmd.exe", "/d", "/c", "exit 0"], policy, (), for_setup=True)

        def launch(timeout: float) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                argv, cwd=str(folder), env=environment, text=True, encoding="utf-8", errors="replace",
                capture_output=True, check=False, shell=False, timeout=timeout,
            )

        with recorded(home, *others):
            try:
                result = check_sandbox.run_windows_read(folder, _SETUP_SECONDS, launch)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise WorkspaceError(f"Windows sandbox setup could not run: {exc}") from exc
            note_output(home, result.stderr)
            if result.returncode != 0:
                raise WorkspaceError(f"Windows sandbox setup failed: {result.stderr.strip()}"[:4_000])
        require(home)
    finally:
        _running.release()
