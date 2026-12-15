"""Serve the desktop hook app over a private, account-local Unix socket."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import logging
import os
import shlex
import socket
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from starlette.types import ASGIApp
from uvicorn.protocols.http.h11_impl import H11Protocol

from cowork.common.paths import O_NOFOLLOW, cowork_home, dir_atomic_write, dir_lstat, dir_open, opened_subdir_nofollow, pinned_dir
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import tenant_scope_required
from cowork.factory import mcp_bridge
from cowork.factory.windows_mcp import WindowsMcpListener
from cowork.factory.mcp_bridge import SOCKET_NAME, SOCKET_PATH_BYTES, SOCKET_POINTER, peer_uid as _peer_uid

logger = logging.getLogger(__name__)


class _SameUserHTTP(asyncio.Protocol):
    """Switch the accepted connection to HTTP only after checking its kernel credentials."""

    def __init__(self, **kwargs):
        self.http = H11Protocol(**kwargs)

    def connection_made(self, transport: asyncio.Transport) -> None:
        try:
            if _peer_uid(transport.get_extra_info("socket")) == os.geteuid():
                transport.set_protocol(self.http)
                self.http.connection_made(transport)
                return
        except OSError:
            logger.warning("Could not verify the hook socket peer")
        transport.abort()


class _HookServer(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self):
        # The API server owns the process signals.
        yield


@contextlib.contextmanager
def _private_directory(path: Path) -> Iterator[int]:
    path.mkdir(mode=0o700, exist_ok=True)
    with pinned_dir(path, nofollow_base=True) as directory:
        if directory.fd is None:
            raise OSError(errno.ENOTSUP, "Unix socket directories require descriptor-pinned access")
        info = os.fstat(directory.fd)
        if info.st_uid != os.geteuid():
            raise PermissionError(f"hook socket directory has another owner: {path}")
        os.fchmod(directory.fd, 0o700)
        yield directory.fd


def _remove_stale_socket(path: Path) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
        raise FileExistsError(f"expected an owned socket at {path}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.setblocking(False)
        if probe.connect_ex(str(path)) != errno.ECONNREFUSED:
            raise OSError(errno.EADDRINUSE, "hook socket is already in use", str(path))
    _remove_if_same(path, info)


def _publish_pointer(pointer: Path, path: Path) -> os.stat_result:
    with tempfile.NamedTemporaryFile(mode="w", dir=pointer.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            pending.write(f"{path}\n")
            pending.flush()
            temporary.replace(pointer)
            return os.fstat(pending.fileno())
        finally:
            temporary.unlink(missing_ok=True)


def _remove_if_same(path: Path, owned: os.stat_result) -> None:
    """Remove only the entry we published; another process can replace the name."""
    try:
        current = path.lstat()
        if not os.path.samestat(current, owned) or stat.S_IFMT(current.st_mode) != stat.S_IFMT(owned.st_mode):
            return
        if stat.S_ISDIR(current.st_mode):
            path.rmdir()
        else:
            path.unlink()
    except OSError as error:
        if error.errno not in {errno.ENOTEMPTY, errno.ENOENT}:
            raise


def _bind(home: Path, resources: ExitStack) -> tuple[Path, socket.socket]:
    import fcntl

    folder = home / "factory"
    folder_fd = resources.enter_context(_private_directory(folder))
    # Serialize stale-file removal, pointer publication, and cleanup across sidecars.
    fcntl.flock(folder_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = folder / SOCKET_NAME
    pointer = folder / SOCKET_POINTER
    shortened = len(os.fsencode(path)) >= SOCKET_PATH_BYTES
    if shortened:
        name = hashlib.sha256(os.fsencode(folder.resolve())).hexdigest()[:24]
        short_folder = Path("/tmp") / f"cowork-{os.geteuid()}-{name}"
        fd = resources.enter_context(_private_directory(short_folder))
        resources.callback(_remove_if_same, short_folder, os.fstat(fd))
        path = short_folder / SOCKET_NAME
    _remove_stale_socket(path)
    sock = resources.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
    sock.bind(str(path))
    resources.callback(_remove_if_same, path, path.lstat())
    path.chmod(0o600)
    sock.setblocking(False)
    if shortened:
        published = _publish_pointer(pointer, path)
        resources.callback(_remove_if_same, pointer, published)
    # Only the sidecar that owns this socket may publish its checkout's helper.
    install_mcp_shim(home=home, helper="cowork-mcp")
    try:
        install_mcp_shim(home=home, helper="cowork-mail")
    except OSError:
        logger.warning("Could not install cowork-mail for Claude Code; its launch preflight will retry")
    return path, sock


class HookListener:
    def __init__(self, path: Path, server: uvicorn.Server, task: asyncio.Task, resources: ExitStack):
        self.path = path
        self.server = server
        self.task = task
        self.resources = resources
        self._shutdown: asyncio.Task | None = None

    async def _drain(self) -> None:
        try:
            await self.task
        finally:
            await asyncio.to_thread(self.resources.close)

    async def stop(self) -> None:
        if self._shutdown is None:
            self.server.should_exit = True
            self._shutdown = asyncio.create_task(self._drain())
        await asyncio.shield(self._shutdown)


async def serve_hook_app(app: ASGIApp, *, home: Path) -> HookListener:
    resources = ExitStack()
    # Cancelling the coroutine cannot stop a thread in bind(). Wait for it to
    # finish registering the descriptors and paths before unwinding the stack.
    binding = asyncio.create_task(asyncio.to_thread(_bind, home, resources))
    listener = None
    try:
        path, sock = await asyncio.shield(binding)
        config = uvicorn.Config(
            app, http=_SameUserHTTP, ws="none", lifespan="off", proxy_headers=False,
            access_log=False, log_config=None, timeout_graceful_shutdown=2,
        )
        server = _HookServer(config)
        task = asyncio.create_task(server.serve(sockets=[sock]), name="factory-hook-listener")
        listener = HookListener(path, server, task, resources)
        while not server.started:
            if task.done():
                task.result()
                raise RuntimeError("hook server stopped before it began listening")
            await asyncio.sleep(0.01)
        logger.info("Factory hook socket listening at %s", path)
        return listener
    except BaseException:
        if listener is not None:
            await listener.stop()
        else:
            async def release_bind() -> None:
                await asyncio.gather(binding, return_exceptions=True)
                await asyncio.to_thread(resources.close)

            await asyncio.shield(release_bind())
        raise


def install_mcp_shim(*, home: Path, helper: str | None = None) -> None:
    # Keep the stable shim in process listings, even when the checkout or its
    # Python path contains spaces. Python reads the shell preamble as a string.
    command = shlex.join(mcp_bridge.shim_interpreter())
    script = os.path.abspath(mcp_bridge.__file__)
    prefix = f'#!/bin/sh\n""":"\nexec {command} "$0" "$@"\n":"""\n'
    entries = {
        "cowork-mcp": f'import runpy\nrunpy.run_path({script!r}, run_name="__main__")\n',
        "cowork-mail": (
            f'import runpy, sys\ntry:\n    wait = runpy.run_path({script!r})["mail_wait"]\n'
            'except OSError:\n    sys.exit(0)\nsys.exit(wait(sys.argv[1:]))\n'
        ),
    }
    with opened_subdir_nofollow(home, "bin", create=True) as directory:
        for name, entry in entries.items():
            if helper is not None and helper != name:
                continue
            shim = (prefix + entry).encode()
            try:
                info = dir_lstat(directory, name)
                if stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700:
                    fd = dir_open(directory, name, os.O_RDONLY | os.O_NONBLOCK | O_NOFOLLOW)
                    with os.fdopen(fd, "rb") as stream:
                        if os.path.samestat(info, os.fstat(fd)) and stream.read(len(shim) + 1) == shim:
                            continue
            except FileNotFoundError:
                pass
            dir_atomic_write(directory, name, content=shim, mode=0o700)


async def start_hook_listener(api: FastAPI, *, factory_store: str | None = None) -> HookListener | WindowsMcpListener | None:
    if tenant_scope_required() or sys.platform not in {"darwin", "linux", "win32"}:
        return None
    from cowork.factory.hooks import create_hook_app

    home = cowork_home()
    db_uri = factory_store or get_app_settings().database.uri
    # Only a factory store has the timings' table.
    app = create_hook_app(db_uri=db_uri, account_home=home, keep_timings=factory_store is not None)
    if factory_store is not None:
        from cowork.factory.claude_mail_feedback import pending_feedback

        for submit in await asyncio.to_thread(pending_feedback, db_uri):
            app.state.hook_receiver.defer_feedback(submit, recovered=True)
    api.state.hook_receiver = app.state.hook_receiver
    if sys.platform == "win32":
        listener = WindowsMcpListener(app)
    else:
        listener = await serve_hook_app(app, home=home)
    return listener


async def stop_hook_listener(listener: HookListener | WindowsMcpListener | None) -> None:
    """Keep closing the API's workers and database if socket shutdown fails."""
    if listener is None:
        return
    try:
        await listener.stop()
    except Exception:
        logger.exception("Factory hook listener stop failed", extra={"event": "factory_hook_stop_failed"})
