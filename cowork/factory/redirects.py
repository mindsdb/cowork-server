"""Count a line the user sends to a working agent: a ``redirect``.

Two paths reach it. Desktop main posts the time of an Enter on a typed line
in an agent's Terminal to ``FACTORY_REDIRECTS_PATH``, never the text. The
route asks for the window proof, so agent code holding the bearer token alone
can't count a redirect the person never sent. Code mode's ``CodingService.steer``
counts a steer the engine took (``cowork.factory.records.count_engine_steer``).
Either path writes a ``redirect`` only while the session has a session record
and was Working (``cowork.factory.records.add_redirect``).
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request

from cowork import app_secret
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import RedirectCounted, RedirectSent
from cowork.factory.records import record_redirect

router = APIRouter()


@router.post(
    "/sessions/{session_id}/redirects", dependencies=[Depends(require(WindowProof))], response_model=RedirectCounted,
)
async def count_redirect(session_id: str, sent: RedirectSent, request: Request) -> RedirectCounted:
    """Count an Enter on a typed line in the agent's Terminal."""
    # Outside a desktop launch the window proof has nothing to check, so a
    # bearer-only caller could count a line the person never sent.
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)
    recorded = await asyncio.to_thread(
        record_redirect, db_uri=get_app_settings().database.uri, session_id=session_id, at=sent.at, source="window",
    )
    return RedirectCounted(recorded=recorded)
