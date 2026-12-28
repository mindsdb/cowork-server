from __future__ import annotations

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings


def websocket_available() -> bool:
    """Whether this server serves the realtime WebSocket at all.

    Off on a server an old desktop shell started without the launch hand-off:
    there WindowProof checks nothing, and a preview frame holding the bearer
    could mint a ticket. Hiding the capability alone would not stop a frame
    that calls the ticket route directly, so the routes refuse too.
    """
    return get_app_settings().ws_enabled and not app_secret.launched_without_handoff()
