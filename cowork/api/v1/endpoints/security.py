"""What this start found that bears on the server's security settings.

``GET /events`` returns one ``env_line_ignored`` event for each ``.env`` line
the server ignores (``cowork.launch_switches``): first each line that sets a
security switch the desktop app set in the launch environment, then each line
for a name the server doesn't read from that file: a name it takes from its
launch environment alone, such as the MindsHub auth base, or a tenancy in a
startup file outside the settings chain. A literal value equal to the
launched one is no event. A value shows as the file writes it, before
``${VAR}`` expansion, and a URL its origin alone, or nothing when it names a
``${VAR}`` or its host or port doesn't parse. The list covers the lines this start found, and each auth-base
line a settings ``.env`` file holds at the read that the start didn't find. It is empty for a server that
``uvicorn cowork.server:app`` starts.
"""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from cowork.api.v1.permissions import LoopbackDesktopOnly, require
from cowork.launch_switches import EnvLineIgnored, ignored_env_lines, launch_only_lines

# On the router, so a route added here later inherits it: only the desktop app,
# on this machine, reads what its own launch found.
router = APIRouter(dependencies=[Depends(require(LoopbackDesktopOnly))])


class SecurityEvents(BaseModel):
    events: list[EnvLineIgnored]


@router.get("/events", response_model=SecurityEvents)
async def list_security_events() -> SecurityEvents:
    return SecurityEvents(events=[*ignored_env_lines(), *launch_only_lines()])
