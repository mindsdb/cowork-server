"""uvicorn's WebSocket protocol, made to wait for a client that reads slowly."""
from __future__ import annotations

from uvicorn.protocols.websockets.websockets_sansio_impl import WebSocketsSansIOProtocol


class RealtimeProtocol(WebSocketsSansIOProtocol):
    """Its ``send`` waits on ``writable``, which uvicorn itself never clears: whatever is
    sent to a client that has stopped reading would pile up in this process."""

    def pause_writing(self) -> None:
        self.writable.clear()

    def resume_writing(self) -> None:
        self.writable.set()

    def connection_lost(self, exc: Exception | None) -> None:
        self.writable.set()  # whoever waits finds the socket closed
        super().connection_lost(exc)
