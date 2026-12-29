"""The work item page's Start for its next agent, such as Start Review, or for its current agent again.

The Start opens the ask that the agent's own hand-off would open, so it acts for the person and takes the
window's proof, as the gate does. The signed-in account owns it through ``start_owner``.
"""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import WORK_ITEM_NEXT_AGENT_PATH
from cowork.factory.handoff_answers import (
    NextAgentAnswer,
    NextAgentRefusal,
    NextAgentRefused,
    NextAgentRequest,
    open_next_agent,
)
from cowork.factory.launch_routes import factory_route
from cowork.factory.start_routes import start_owner
from cowork.factory.work_items import WorkItemNotFound

router = APIRouter(dependencies=[Depends(require(WindowProof))])
Owner = Annotated[str, Depends(start_owner)]


@router.post(
    factory_route(WORK_ITEM_NEXT_AGENT_PATH), status_code=201, response_model=NextAgentAnswer,
    responses={
        200: {"model": NextAgentAnswer, "description": "That agent's next-agent ask is already open"},
        401: {"description": "signed_in_account_required: no signed-in account in the Factory desktop"},
        404: {"description": "work_item_not_found: the work item isn't one of the signed-in account's"},
        409: {"model": NextAgentRefusal, "description": (
            "not_open: no current agent, as on a Draft or a closed, dropped or combined work item; wrong_agent: "
            "neither the current agent nor the one after it; ask_open: another hand-off ask is open, named in "
            "ask_id; go_pending: a Start is recorded and not used yet; agent_running: the current agent still "
            "runs, or a Start again of its Codex tab still applies; redo_session_unavailable: the current agent's "
            "records were deleted; sign_off_required: Scope's draft isn't signed off; draft_pr_due: the "
            "signed-off writer still owes a draft PR or the denied_draft_pr opening no longer offers Review "
            "or Send back; linear_ticket_due: "
            "Scope's signed draft still awaits Create the ticket; skill_stop_due: the person hasn't approved a stop "
            "that the current agent's skill declares"
        )},
        422: {"model": NextAgentRefusal, "description": "invalid_agent: the work item's kind doesn't run the agent"},
    },
)
async def start_next_agent(
    work_item_id: str, body: NextAgentRequest, request: Request, response: Response, owner: Owner,
) -> NextAgentAnswer | JSONResponse:
    try:
        opened = await asyncio.to_thread(
            open_next_agent, db_uri=get_app_settings().database.uri, owner=owner, work_item_id=work_item_id,
            request=body,
        )
    except WorkItemNotFound:
        raise HTTPException(status_code=404, detail="work_item_not_found") from None
    except NextAgentRefused as refused:
        request.state._request_log_reason = refused.body.error
        return JSONResponse(refused.body.model_dump(mode="json"), status_code=refused.status_code)
    if not opened.created:
        response.status_code = 200
    return NextAgentAnswer(ask_id=opened.ask_id)
