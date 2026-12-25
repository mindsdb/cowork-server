"""The window's routes that delete Factory records: one agent's from its row
in Agents, and all of the signed-in person's from Settings.

Both take the window proof (403 ``WindowProof.REFUSAL``) and the signed-in
account (401 ``signed_in_account_required``). Only the row's route refuses an
agent, with ``RECORDS_DELETE_REFUSAL_STATUS``'s two statuses. Both answer 500
``RECORDS_DELETE_CLEANUP_FAILED`` when the delete committed and a step after
the commit failed (``RecordsDeleteCleanupFailed``), in the body's ``detail``
and in ``ERROR_CODE_HEADER``, so desktop main knows the records are gone and a
retry runs those steps again. Desktop main reads the header for the row's
route, where it sees the delete complete without its body, and the body's
detail for Delete all, where it sends the request. On either, it drops the
Terminal output of the agents the delete covered, as on a 204. A failure
before or during the commit answers an ordinary 500, with nothing deleted and
no such header.
"""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import (
    ERROR_CODE_HEADER,
    FACTORY_RECORDS_PATH,
    RECORDS_DELETE_CLEANUP_FAILED,
    RECORDS_DELETE_REFUSAL_STATUS,
    SESSION_RECORDS_PATH,
    SessionIdText,
)
from cowork.factory.launch_routes import factory_route
from cowork.factory.records_delete import (
    RecordsDeleteCleanupFailed,
    RecordsDeleteRefused,
    delete_agent_records,
    delete_all_records,
)
from cowork.factory.start_routes import start_owner

router = APIRouter()

#: The guards' refusals and the 500 for a delete that committed and whose steps after the commit failed,
#: which both routes document.
_SHARED_RESPONSES = {
    401: {"description": "signed_in_account_required: no signed-in account owns the window"},
    403: {"description": f"{WindowProof.REFUSAL}: the caller didn't prove it is the window"},
    500: {
        "description": f"{RECORDS_DELETE_CLEANUP_FAILED}: the records are gone, and a step after the delete "
                       "failed; a retry runs it again",
        "headers": {ERROR_CODE_HEADER: {
            "description": f"{RECORDS_DELETE_CLEANUP_FAILED}, as the body's detail says",
            "schema": {"type": "string"},
        }},
    },
}


def _db_uri() -> str:
    return get_app_settings().database.uri


def _cleanup_failed(*, request: Request) -> HTTPException:
    request.state._request_log_reason = RECORDS_DELETE_CLEANUP_FAILED
    return HTTPException(
        status_code=500, detail=RECORDS_DELETE_CLEANUP_FAILED,
        headers={ERROR_CODE_HEADER: RECORDS_DELETE_CLEANUP_FAILED},
    )


@router.delete(
    factory_route(SESSION_RECORDS_PATH), status_code=204, dependencies=[Depends(require(WindowProof))],
    responses={
        404: {"description": "unknown_agent: the session isn't one of the signed-in account's agents"},
        409: {"description": "agent_running: the agent isn't stopped or ended"},
        **_SHARED_RESPONSES,
    },
)
async def delete_one_agents_records(session_id: SessionIdText, request: Request) -> Response:
    """Delete records on an agent's row: its records, once it is stopped or ended."""
    owner = start_owner(request=request)
    try:
        await asyncio.to_thread(delete_agent_records, db_uri=_db_uri(), user_id=owner, session_id=session_id)
    except RecordsDeleteRefused as refusal:
        request.state._request_log_reason = refusal.reason
        raise HTTPException(status_code=RECORDS_DELETE_REFUSAL_STATUS[refusal.reason], detail=refusal.reason) from None
    except RecordsDeleteCleanupFailed:
        raise _cleanup_failed(request=request) from None
    return Response(status_code=204)


@router.delete(
    factory_route(FACTORY_RECORDS_PATH), status_code=204, dependencies=[Depends(require(WindowProof))],
    responses=_SHARED_RESPONSES,
)
async def delete_every_agents_records(request: Request) -> Response:
    """Settings' Delete all: every agent's records in this store. Running agents keep running."""
    owner = start_owner(request=request)
    try:
        await asyncio.to_thread(delete_all_records, db_uri=_db_uri(), user_id=owner)
    except RecordsDeleteCleanupFailed:
        raise _cleanup_failed(request=request) from None
    return Response(status_code=204)
