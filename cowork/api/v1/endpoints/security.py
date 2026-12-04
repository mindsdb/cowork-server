"""What this server found that bears on its security settings.

``GET /events`` returns one event for each ``.env`` line the server ignores
(``cowork.launch_switches``, ``cowork.common.env_lines``): first each line
that sets a security switch the desktop app set in the launch environment,
then each line for a name the server doesn't read from that file, in the
order the server found them. That is a name it takes from its launch
environment alone, such as the MindsHub auth base, a tenancy in a startup
file outside the settings chain, or an auth-base line in a settings file on
local tenancy. A settings file that is a pipe, whose lines the server can't
list, is one ``env_file_unread`` event.

A literal value equal to the launched one is no event. A value shows as the
file writes it, before ``${VAR}`` expansion, and a URL its origin alone, or
nothing when it names a ``${VAR}`` or reads as no single host. A line stays
listed after its file changes again, with the time the server first found it.
A server that ``uvicorn cowork.server:app`` starts lists only the auth-base
lines its settings dropped.
"""

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from cowork.api.v1.permissions import LoopbackDesktopOnly, require
from cowork.common.env_lines import SecurityEvent
from cowork.launch_switches import ignored_env_lines, launch_only_lines

# On the router, so a route added here later inherits it: only the desktop app,
# on this machine, reads what its own launch found.
router = APIRouter(dependencies=[Depends(require(LoopbackDesktopOnly))])


class SecurityEvents(BaseModel):
    events: list[SecurityEvent]


@router.get("/events", response_model=SecurityEvents)
async def list_security_events() -> SecurityEvents:
    return SecurityEvents(events=[*ignored_env_lines(), *launch_only_lines()])
