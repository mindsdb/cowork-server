from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

from starlette.websockets import WebSocketDisconnect

from cowork.principal import Principal

LOCAL_USER_KEY = "local"


def send_ended(exc: Exception, connection: Connection) -> bool:
    """The send failed because the socket is closing, not because of a bug."""
    # WebSocketDisconnect: the peer is gone. RuntimeError after our own close:
    # Starlette refuses every send once a close message has gone out. uvicorn
    # closes on its own after a keepalive timeout without telling Starlette,
    # and then refuses the send with a message naming 'websocket.close'.
    if isinstance(exc, WebSocketDisconnect):
        return True
    return isinstance(exc, RuntimeError) and (connection.close_code is not None or "'websocket.close'" in str(exc))


@dataclass(eq=False)
class Connection:
    websocket: Any
    principal: Principal | None
    origin: str
    opened_at: float
    lease_expires_at: float
    connection_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    close_code: int | None = None

    @property
    def user_key(self) -> str:
        return self.principal.user_id if self.principal is not None else LOCAL_USER_KEY

    async def send_text(self, text: str) -> None:
        await self.websocket.send_text(text)

    async def send_json(self, message: dict[str, Any]) -> bool:
        """False when the socket is closing. Safe from several tasks at once: a message goes
        out whole, and a client that reads slowly holds each sender here (``realtime.protocol``)."""
        try:
            await self.send_text(json.dumps(message, ensure_ascii=False, separators=(",", ":")))
        except (WebSocketDisconnect, RuntimeError) as exc:
            if not send_ended(exc, self):
                raise
            return False
        return True

    async def send_bytes(self, data: bytes) -> None:
        await self.websocket.send_bytes(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self.close_code is not None:
            return
        self.close_code = code
        try:
            await self.websocket.close(code=code, reason=reason)
        except (RuntimeError, WebSocketDisconnect):
            # The peer closed or vanished first: Starlette refuses a second close
            # (RuntimeError) or reports the dead socket as WebSocketDisconnect(1006).
            pass
