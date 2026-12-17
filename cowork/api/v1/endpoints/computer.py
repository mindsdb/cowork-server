"""/computer: Talk to your Mac (ENG-5748), for Settings and the floating widget.

GET /computer/status  whether the widget's turns can drive this Mac, and if not, why

The answer's ``reason`` is the first that applies: ``not_desktop`` off the
desktop app (org tenancy, or a server that serves several people),
``disabled`` while ``computer_control_enabled`` is off, ``not_registered``
until the app registers its bridge (``PUT /runtime-credential/computer``), and
``zdr_restricted`` under zero data retention, since the tool sends screenshots
of the Mac to the model. ZDR is read only once the other checks pass.
``permissions`` repeats what the bridge last reported about macOS's
permissions. ``decisions_model`` says what scores a step's risk ("own",
"mindshub", or null, when anton confirms every risky-looking step), and
``voice_available`` / ``voice_reason`` whether the widget can listen, under
the /voice routes' own rules, or falls back to typed input. Voice is checked
only for a computer that can otherwise run. Nothing here calls the bridge
(cowork.services.computer).
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from cowork.api.v1.endpoints import voice as voice_endpoint
from cowork.api.v1.permissions import AuthenticatedInOrgMode, require
from cowork.common.settings.user_settings import get_user_settings
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.units import run_on_unit_threads
from cowork.principal import hub_credential_for, mindshub_credential
from cowork.services import computer as computer_service
from cowork.services import mindshub_zdr, voice
from cowork.services.mindshub_teams import ZdrState

logger = logging.getLogger(__name__)

router = APIRouter()

ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]


async def _zdr_state(request: Request, scope: TenantScope, user) -> ZdrState:
    """ZDR as the turn reads it: the caller's credential, else the held MindsHub one."""
    try:
        return await mindshub_zdr.zdr_state_for(
            scope=scope, settings=user,
            org_bearer=hub_credential_for(request, org_mode=scope.org_mode, org_id=scope.org_id),
        )
    except Exception:
        logger.warning("computer: couldn't read ZDR, so the computer reads as off", exc_info=True)
        return ZdrState.UNKNOWN


# AuthenticatedInOrgMode, as /browse/status: on the web it answers
# not_desktop for a signed-in caller; the desktop has no principal.
@router.get(
    "/status", response_model=computer_service.ComputerStatus,
    dependencies=[Depends(require(AuthenticatedInOrgMode))],
)
async def computer_status(request: Request, scope: ScopeDep) -> computer_service.ComputerStatus:
    user = await run_on_unit_threads(partial(get_user_settings, scope))
    zdr = None
    voice_reason: computer_service.VoiceUnavailableReason | None = "unavailable"
    if computer_service.unavailable_reason(user, zdr=None) is None:
        zdr = await _zdr_state(request, scope, user)
        # Voice as /voice/status answers it: ZDR read with the caller's own
        # credential, then MindsHub asked whether it serves live voice.
        voice_zdr = await voice_endpoint._zdr_state(request, scope)
        live = False
        if computer_service.voice_unavailable_reason(user, zdr=voice_zdr, live_voice=True) is None:
            live = await voice.available(mindshub_credential(request))
        voice_reason = computer_service.voice_unavailable_reason(user, zdr=voice_zdr, live_voice=live)
    return computer_service.computer_status(user, zdr=zdr, voice_reason=voice_reason)
