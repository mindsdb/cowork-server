"""One accepted realtime connection, from hello to close."""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from functools import cache
from importlib.metadata import PackageNotFoundError, version

from starlette.websockets import WebSocketDisconnect

from cowork.common.settings.app_settings import AppSettings, get_app_settings
from cowork.realtime.connection import Connection
from cowork.realtime.hub import get_connection_hub
from cowork.realtime.limits import CLIENT_HEARTBEAT_S, WS_MAX_MESSAGE_BYTES
from cowork.realtime.tickets import TicketClaims

logger = logging.getLogger(__name__)

PONG = json.dumps({"type": "pong"})
_PING_MAX_CHARS = 64
# Client close, page gone, lease end, server restart, and a dropped link with
# no Close frame (sleep, network change, keepalive timeout).
_NORMAL_CLOSE_CODES = frozenset({1000, 1001, 4401, 1012, 1005, 1006})


@cache
def _server_version() -> str | None:
    try:
        return version("cowork-server")
    except PackageNotFoundError:
        return None


def _lease_seconds(settings: AppSettings) -> float:
    # Jitter, so connections opened together do not all come back together.
    return settings.ws_max_lifetime_s * random.uniform(0.9, 1.1)


def _is_ping(text: str) -> bool:
    if len(text) > _PING_MAX_CHARS:
        return False
    try:
        message = json.loads(text)
    except ValueError:
        return False
    return isinstance(message, dict) and message.get("type") == "ping"


def _send_ended(exc: Exception, connection: Connection) -> bool:
    """The send failed because the socket is closing, not because of a bug."""
    # WebSocketDisconnect: the peer is gone. RuntimeError after our own close:
    # Starlette refuses every send once a close message has gone out. uvicorn
    # closes on its own after a keepalive timeout without telling Starlette,
    # and then refuses the send with a message naming 'websocket.close'.
    if isinstance(exc, WebSocketDisconnect):
        return True
    return isinstance(exc, RuntimeError) and (connection.close_code is not None or "'websocket.close'" in str(exc))


async def _end_lease(connection: Connection, seconds: float) -> None:
    await asyncio.sleep(seconds)
    await connection.close(4401, "lease_expired")


async def serve_connection(websocket, claims: TicketClaims) -> None:
    settings = get_app_settings()
    hub = get_connection_hub()
    lease = _lease_seconds(settings)
    opened_at = time.time()
    connection = Connection(
        websocket=websocket,
        principal=claims.principal,
        origin=websocket.headers.get("origin", ""),
        opened_at=opened_at,
        lease_expires_at=opened_at + lease,
    )
    if not hub.register(connection, limit=settings.ws_max_connections_per_user):
        logger.warning("realtime connection refused", extra={"event": "ws_refused", "reason": "too_many_connections"})
        await connection.close(4429, "too_many_connections")
        return
    websocket.state.principal = claims.principal
    lease_task = asyncio.create_task(_end_lease(connection, lease))
    received = 0
    peer_code: int | None = None
    # False once a send found the socket closing; the loop then reads on to
    # the disconnect, which carries the peer's own close code.
    can_send = True
    try:
        try:
            await connection.send_text(json.dumps({
                "type": "hello",
                "connection_id": connection.connection_id,
                "server_version": _server_version(),
                "lease_expires_at": connection.lease_expires_at,
                "heartbeat_s": CLIENT_HEARTBEAT_S,
                "max_message_bytes": WS_MAX_MESSAGE_BYTES,
            }))
        except (WebSocketDisconnect, RuntimeError) as exc:
            if not _send_ended(exc, connection):
                raise
            can_send = False
        else:
            logger.info("realtime connection opened", extra={"event": "ws_opened", "connection_id": connection.connection_id})
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                peer_code = message.get("code")
                break
            if not can_send or connection.close_code is not None:
                # Data after a Close is discarded (RFC 6455, section 1.4).
                continue
            received += 1
            text = message.get("text")
            try:
                if text is not None and _is_ping(text):
                    await connection.send_text(PONG)
                else:
                    await hub.dispatch(connection, text if text is not None else message.get("bytes", b""))
            except Exception as exc:
                if _send_ended(exc, connection):
                    can_send = False
                    continue
                logger.exception("realtime handler failed", extra={"event": "ws_handler_failed"})
                await connection.close(1011, "handler_failed")
                break
    finally:
        lease_task.cancel()
        hub.unregister(connection)
        code = connection.close_code if connection.close_code is not None else peer_code
        # Normal ends are INFO (debugging only: deployments log WARNING and up).
        level = logging.INFO if code in _NORMAL_CLOSE_CODES else logging.WARNING
        logger.log(level, "realtime connection closed", extra={
            "event": "ws_closed",
            "connection_id": connection.connection_id,
            "close_code": code,
            "duration_ms": int((time.time() - opened_at) * 1000),
            "count": received,
        })
