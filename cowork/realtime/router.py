from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, WebSocket
from fastapi.responses import JSONResponse

from cowork.api.v1.permissions import AuthenticatedInOrgMode, WebSocketTicket, WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.principal import Principal, get_principal
from cowork.realtime.availability import websocket_available
from cowork.realtime.session import serve_connection
from cowork.realtime.tickets import TicketClaims, TicketStoreUnavailable, get_ticket_store, ticket_digest

logger = logging.getLogger(__name__)

# Mounted under api_router at /ws.
ticket_router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

# Included by create_app beside api_router, not in it: api_router's
# bind_project_viewer takes a Request, which a WebSocket route cannot give.
ws_router = APIRouter()


@ticket_router.post("/tickets", dependencies=[Depends(require(WindowProof))])
async def mint_ticket(principal: Principal | None = Depends(get_principal)) -> JSONResponse:
    if not websocket_available():
        raise HTTPException(status_code=404, detail="Not Found")
    ttl_s = get_app_settings().ws_ticket_ttl_s
    try:
        ticket = await get_ticket_store().put(TicketClaims(principal=principal, issued_at=time.time()), ttl_s=ttl_s)
    except TicketStoreUnavailable:
        raise HTTPException(status_code=503, detail="ticket_store_unavailable") from None
    logger.info("realtime ticket issued", extra={"event": "ws_ticket_issued", "ticket_digest": ticket_digest(ticket)[:8]})
    return JSONResponse({"ticket": ticket, "expires_in": ttl_s}, headers={"Cache-Control": "no-store"})


@ws_router.websocket("/api/v1/ws")
async def realtime_socket(websocket: WebSocket, claims: TicketClaims = Depends(require(WebSocketTicket))) -> None:
    # WebSocketTicket has already accepted the connection.
    await serve_connection(websocket, claims)
