"""Run the Library watcher's native watch in a helper process.

Opening a native watch holds the interpreter that opens it. watchfiles'
constructor keeps the GIL until the system has started the watch, and on
macOS the event stream starts again for each watched path, each start taking
from milliseconds to seconds. Inside the sidecar, no request is answered for
as long as that lasts. The helper (``cowork.factory.library_watch_child``)
has an interpreter of its own, and this side only reads its lines, which
holds no GIL while it waits.
"""

from __future__ import annotations

import os
import site
import subprocess
import sys
import threading
from pathlib import Path
from typing import NamedTuple

from pydantic import ValidationError
from watchfiles import Change

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.library_watch_child import WATCH_LINE, WatchFailure, WatchRequest

CHILD_MODULE = "cowork.factory.library_watch_child"
# How long an ended helper gets to exit before it is killed.
_EXIT_GRACE_SECONDS = 2.0
_OS_ERRORS: dict[str, type[OSError]] = {
    "FileNotFoundError": FileNotFoundError,
    "PermissionError": PermissionError,
}


class ChildCommand(NamedTuple):
    """The command line the helper starts with, and its whole environment."""

    argv: list[str]
    environment: dict[str, str]


def _org_mode() -> bool:
    return get_app_settings().tenancy_mode == "org"


def child_command() -> ChildCommand:
    """The command and environment the helper starts with: the sidecar's own
    interpreter, isolated the way ``cowork.services.export_runner.child_command``
    isolates the export's process and for its reasons, running this package's
    own module."""
    user_site = bool(site.ENABLE_USER_SITE)
    names = ["HOME"] + (["SYSTEMROOT", "USERPROFILE"] if sys.platform == "win32" else [])
    environment = {name: os.environ[name] for name in names if name in os.environ}
    if user_site:
        environment["PYTHONUSERBASE"] = site.getuserbase()
    isolation = ["-E", "-P"] if user_site else ["-I"]
    return ChildCommand(argv=[sys.executable, *isolation, "-B", "-m", CHILD_MODULE], environment=environment)


def _raised(*, failure: WatchFailure) -> Exception:
    """The helper's failure as the exception a watch in this process raises for it."""
    message = f"The Library watch helper could not watch: {failure.error_class}"
    known = _OS_ERRORS.get(failure.error_class)
    if known is not None:
        return known(message)
    return OSError(message) if failure.os_error else RuntimeError(message)


class ChildWatch:
    """The helper's batches, read as watchfiles' own generator is: ``next``
    waits for a batch, and ``close`` ends the helper. ``close`` may come from
    another thread, and it ends a ``next`` that waits there.

    A helper that ends without a line, or in the middle of one, raises
    ``RuntimeError``, as does a line this side can't read."""

    def __init__(self, *, request: WatchRequest) -> None:
        if _org_mode():
            raise RuntimeError("The Library watch helper is not available on this deployment")
        command = child_command()
        self._closing = threading.Lock()
        self._process = subprocess.Popen(
            command.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=True, env=command.environment,
        )
        try:
            self._process.stdin.write(request.model_dump_json().encode("utf-8") + b"\n")
            self._process.stdin.close()
        except BaseException:
            self.close()
            raise

    def __iter__(self) -> ChildWatch:
        return self

    @property
    def ended(self) -> bool:
        """Whether the helper has exited."""
        return self._process.poll() is not None

    def __next__(self) -> set[tuple[Change, str]]:
        try:
            line = self._process.stdout.readline()
        except ValueError:
            # ``close`` closed the stream from another thread.
            line = b""
        if not line.endswith(b"\n"):
            raise RuntimeError("The Library watch helper ended")
        try:
            parsed = WATCH_LINE.validate_json(line)
            if isinstance(parsed, WatchFailure):
                raise _raised(failure=parsed)
            return {(Change(kind), path) for kind, path in parsed.changes}
        except (ValidationError, ValueError) as error:
            raise RuntimeError("The Library watch helper wrote a line this side can't read") from error

    def close(self) -> None:
        with self._closing:
            process = self._process
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=_EXIT_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except OSError:
                    pass


def watch_in_child(
    *paths: Path | str, recursive: bool, watch_filter: None, force_polling: bool, debounce: int, step: int,
    rust_timeout: int, yield_on_timeout: bool, raise_interrupt: bool, ignore_permission_denied: bool,
) -> ChildWatch:
    """``watchfiles.watch`` with the same arguments, run in the helper
    process. It takes no filter, which a helper couldn't run, and an
    interrupt never reaches this side as an exception."""
    if watch_filter is not None or raise_interrupt:
        raise ValueError("The Library watch helper takes no filter and raises no interrupt")
    return ChildWatch(request=WatchRequest(
        paths=[os.fspath(path) for path in paths], recursive=recursive, force_polling=force_polling,
        debounce=debounce, step=step, rust_timeout=rust_timeout, yield_on_timeout=yield_on_timeout,
        ignore_permission_denied=ignore_permission_denied,
    ))
