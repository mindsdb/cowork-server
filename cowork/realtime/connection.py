from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from starlette.websockets import WebSocketDisconnect

from cowork.principal import Principal

LOCAL_USER_KEY = "local"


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
