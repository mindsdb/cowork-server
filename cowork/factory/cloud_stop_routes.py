"""Org mode's Stop route. The desktop stops an agent through desktop main (``launch_routes``), so it has none."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.access import NOT_AUTHOR
from cowork.factory.caller import in_org_mode
from cowork.factory.cloud import learn_callers_teams, run_factory_write
from cowork.factory.cloud_stops import AgentStarting, NoSuchAgent, NotTheirsToStop, stop_agent
from cowork.factory.contract import SessionIdText
from cowork.factory.session_launches import LaunchSequenceError
from cowork.factory.token_routes import LaunchSequence
from cowork.principal import Principal, can_manage_org, get_principal


def _org_mode_only() -> None:
    if not in_org_mode():
        raise HTTPException(status_code=404, detail="Not Found")


router = APIRouter(dependencies=[Depends(_org_mode_only)])


@router.post("/sessions/{session_id}/stop", status_code=204, responses={
    403: {"description": "not_author: the caller sees the agent, and may not stop it"},
    404: {"description": "session_not_found: no agent the caller sees has this session id"},
    409: {"description": "agent_starting: the agent has run no turn yet"},
    412: {"description": "The launch sequence isn't the agent's newest launch"},
    428: {"description": "The agent was relaunched, and the request names no launch sequence"},
})
async def stop(
    *, session_id: SessionIdText, principal: Annotated[Principal | None, Depends(get_principal)],
    launch_seq: LaunchSequence = None,
) -> Response:
    """Stop an agent: its author, its project's owner or an organization admin. One that already stopped stays as it
    is and answers 204 too. Only the author resumes it."""
    await learn_callers_teams()
    by_admin = can_manage_org(principal)
    try:
        await run_factory_write(lambda: stop_agent(
            db_uri=get_app_settings().database.uri, session_id=session_id, launch_seq=launch_seq, by_admin=by_admin,
        ))
    except NoSuchAgent:
        raise HTTPException(status_code=404, detail="session_not_found") from None
    except NotTheirsToStop:
        raise HTTPException(status_code=403, detail=NOT_AUTHOR) from None
    except AgentStarting:
        raise HTTPException(status_code=409, detail="agent_starting") from None
    except LaunchSequenceError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from None
    return Response(status_code=204)
