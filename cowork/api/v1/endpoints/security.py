"""What this start found that bears on the server's security settings.

``GET /events`` returns one ``env_line_ignored`` event for each ``.env`` line
that sets a security switch the desktop app set in the launch environment,
which the server therefore ignores (``cowork.launch_switches``). The list
covers this start only. It holds such lines for any ``cowork-server`` start
whose environment sets a switch, and it is empty for a server that
``uvicorn cowork.server:app`` starts.
"""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from cowork.api.v1.permissions import LoopbackDesktopOnly, require
from cowork.launch_switches import EnvLineIgnored, ignored_env_lines

# On the router, so a route added here later inherits it: only the desktop app,
# on this machine, reads what its own launch found.
router = APIRouter(dependencies=[Depends(require(LoopbackDesktopOnly))])


class SecurityEvents(BaseModel):
    events: list[EnvLineIgnored]


@router.get("/events", response_model=SecurityEvents)
async def list_security_events() -> SecurityEvents:
    return SecurityEvents(events=list(ignored_env_lines()))
