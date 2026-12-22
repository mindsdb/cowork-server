"""The desktop preview listener: a second uvicorn server in the API's event
loop, on 127.0.0.1 and ::1 at one port.

``*.localhost`` can resolve to ::1, where another process could otherwise
listen on the same port and receive a preview's capability, so the listener
holds both addresses or moves to another port. The sockets are bound here and
handed to uvicorn: uvicorn binds one address only, and exits the whole process
when it cannot.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import socket
from urllib.parse import quote

import uvicorn

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import tenant_scope_required
from cowork.draft_host.listener import _DraftServer
from cowork.preview_host.capability import CapabilityKeys

logger = logging.getLogger(__name__)

NO_IPV6_ERRNOS = frozenset(
    code
    for code in (getattr(errno, "EADDRNOTAVAIL", None), getattr(errno, "EAFNOSUPPORT", None), 10049, 10047)
    if code is not None
)
_ATTEMPTS = 5
_GRACEFUL_SHUTDOWN_SECONDS = 2
_current: PreviewListener | None = None


def _bind_one(family: int, host: str, port: int) -> socket.socket:
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            # Windows: SO_REUSEADDR there would let another process bind the same port.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            # POSIX: rebind right after a restart, while the old socket sits in TIME_WAIT.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        sock.bind((host, port))
        sock.listen(128)
        sock.setblocking(False)
        return sock
    except BaseException:
        sock.close()
        raise


def bind_preview_sockets(preferred: int, attempts: int = _ATTEMPTS) -> list[socket.socket]:
    port = preferred
    last: OSError | None = None
    for _ in range(attempts):
        try:
            v4 = _bind_one(socket.AF_INET, "127.0.0.1", port)
        except OSError as exc:
            last, port = exc, 0
            continue
        bound = v4.getsockname()[1]
        try:
            v6 = _bind_one(socket.AF_INET6, "::1", bound)
        except OSError as exc:
            if exc.errno in NO_IPV6_ERRNOS or getattr(exc, "winerror", None) in NO_IPV6_ERRNOS:
                return [v4]
            # Taken, by whatever error the OS names it (WSAEACCES on Windows).
            v4.close()
            last, port = exc, 0
            continue
        return [v4, v6]
    raise last or OSError("no port for the preview listener")


def preview_listener_wanted() -> bool:
    """Only on a desktop launch: elsewhere LOCAL_SCOPE is an operator view, and
    a web client could not reach a loopback port anyway."""
    return app_secret.held_handoff() is not None and not tenant_scope_required()


class PreviewListener:
    def __init__(self, server: uvicorn.Server, task: asyncio.Task, port: int, keys: CapabilityKeys) -> None:
        self.server = server
        self.task = task
        self.keys = keys
        self.port = port
        self._stopping = False
        task.add_done_callback(self._log_unplanned_stop)

    def _log_unplanned_stop(self, task: asyncio.Task) -> None:
        if self._stopping or task.cancelled():
            return
        logger.error("Preview listener stopped", extra={"event": "preview_host_stopped"}, exc_info=task.exception())

    async def stop(self) -> None:
        self._stopping = True
        self.server.should_exit = True
        await self.task


def current_preview_listener() -> PreviewListener | None:
    if _current is None or _current.task.done():
        return None
    return _current


def preview_url(source: str, ref: dict[str, str], rel_parts: tuple[str, ...]) -> str | None:
    listener = current_preview_listener()
    if listener is None:
        return None
    label, token = listener.keys.issue(source, ref)
    return f"http://{label}.localhost:{listener.port}/_t/{token}/{quote('/'.join(rel_parts), safe='/')}"


async def start_preview_listener() -> PreviewListener | None:
    global _current
    if not preview_listener_wanted():
        return None
    try:
        _current = await _start()
    except Exception:
        # The API keeps running: the app falls back to the API port's previews.
        logger.warning(
            "Preview listener did not start; previews stay on the API port",
            extra={"event": "preview_host_no_start"},
            exc_info=True,
        )
        return None
    logger.info("Preview listener listening", extra={"event": "preview_host_listening"})
    return _current


async def _start() -> PreviewListener:
    sockets = bind_preview_sockets(get_app_settings().preview_port)
    task: asyncio.Task | None = None
    try:
        from cowork.preview_host import app as preview_app

        keys = CapabilityKeys()
        port = sockets[0].getsockname()[1]
        config = uvicorn.Config(
            preview_app.create_preview_app(keys, lambda: port),
            lifespan="off",
            # None keeps the process's logging, whose access handler drops the
            # request path, and with it the capability.
            log_config=None,
            proxy_headers=False,
            timeout_graceful_shutdown=_GRACEFUL_SHUTDOWN_SECONDS,
        )
        server = _DraftServer(config)
        task = asyncio.create_task(server.serve(sockets=sockets), name="preview-listener")
        while not server.started:
            if task.done():
                task.result()
                raise RuntimeError("the preview listener stopped before it listened")
            await asyncio.sleep(0.01)
    except BaseException:
        if task is not None and not task.done():
            task.cancel()
        for sock in sockets:
            sock.close()
        raise
    return PreviewListener(server, task, port, keys)


async def stop_preview_listener(listener: PreviewListener | None) -> None:
    global _current
    if listener is None:
        return
    try:
        await listener.stop()
    except Exception:
        logger.exception("Preview listener stop failed", extra={"event": "preview_host_stop_failed"})
    finally:
        if _current is listener:
            _current = None
