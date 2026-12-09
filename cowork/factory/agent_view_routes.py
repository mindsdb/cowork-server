"""Desktop main's report of Claude Code's agent list.

The route sits on the factory's router, so it inherits ``LoopbackDesktopOnly``,
and ``BearerTokenMiddleware`` checks the bearer token. It approves nothing, so
it takes no window proof.
"""

from datetime import UTC, datetime

from fastapi import APIRouter

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.claude_agent_view import observe_agent_view
from cowork.factory.contract import AGENT_VIEW_PATH, AgentViewAnswer, AgentViewPoll
from cowork.factory.launch_routes import factory_route

router = APIRouter()


@router.post(factory_route(AGENT_VIEW_PATH), response_model=AgentViewAnswer)
def post_agent_view(*, poll: AgentViewPoll) -> AgentViewAnswer:
    """Apply one poll of the agent list, and answer each listed session's current turn."""
    return observe_agent_view(db_uri=get_app_settings().database.uri, poll=poll, now=datetime.now(UTC))
