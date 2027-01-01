"""The window's routes around End agent: the confirm's close check, and Cancel on an agent's own close request."""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Response

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import SESSION_CLOSE_CHECK_PATH, SESSION_CLOSE_KEEP_PATH, SessionIdText
from cowork.factory.launch_routes import factory_route
from cowork.factory.session_end import CloseCheck, CloseRequestNotFound, SessionNotFound, close_check, keep_running

router = APIRouter()


def _db_uri() -> str:
    return get_app_settings().database.uri


@router.get(factory_route(SESSION_CLOSE_CHECK_PATH), response_model=CloseCheck, responses={
    404: {"description": "session_not_found: no agent with this session id"},
})
async def get_close_check(session_id: SessionIdText) -> CloseCheck:
    """What End agent's confirm names: the asks End withdraws, a running turn, background tasks and wakeups."""
    try:
        return await asyncio.to_thread(close_check, db_uri=_db_uri(), session_id=session_id)
    except SessionNotFound:
        raise HTTPException(status_code=404, detail="session_not_found") from None


@router.post(
    factory_route(SESSION_CLOSE_KEEP_PATH), status_code=204, dependencies=[Depends(require(WindowProof))],
    responses={404: {"description": "close_request_not_found: the agent has no open close request"}},
)
async def keep_agent_running(session_id: SessionIdText) -> Response:
    """The user's Cancel on an agent's own close request: the agent keeps running."""
    try:
        await asyncio.to_thread(keep_running, db_uri=_db_uri(), session_id=session_id)
    except (SessionNotFound, CloseRequestNotFound):
        raise HTTPException(status_code=404, detail="close_request_not_found") from None
    return Response(status_code=204)
