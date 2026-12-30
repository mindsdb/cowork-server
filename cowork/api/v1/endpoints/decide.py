"""POST /api/v1/decide: the earlier apps' tool router for voice computer control (ENG-5770). The voice loop
(/api/v1/voice/next) decides on the server now, so this answers 410 with a sentence the app can say."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from cowork.api.v1.endpoints.voice import gone
from cowork.api.v1.permissions import AuthenticatedInOrgMode, require

router = APIRouter()


@router.post("", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def decide() -> None:
    raise gone()
