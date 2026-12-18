"""/voice: voice calls with the agent (ENG-4138, prototype).

GET  /voice/status   whether this deployment's MindsHub Inference serves live voice
POST /voice/session  the browser's SDP offer in, GPT-Live's answer out (cowork.services.voice); mode "dictation" for the composer mic, "computer" for the widget's push-to-talk
POST /voice/operate  a request from the call in, the app actions to take out (cowork.services.voice_operator),
                     with the round's route, model and time in X-Operator-Route / -Model / -Ms

All three act as the caller, with their own MindsHub credential. Status
answers ``available: false`` for any refusal or failure. Session keeps
MindsHub's 401, 402, 403 or 429, and answers 409 where live voice is off;
operate keeps 401, 402, 403 or 429. Either puts a code and a sentence for the
person in ``detail`` (inference's own sentence for a 402 or 429); any other
failure is 424.

Under zero data retention voice is off: its models (GPT-Live, the operator's)
aren't ZDR, so status answers unavailable and session and operate answer 403
``zdr_restricted`` without sending MindsHub anything. A ZDR status that can't
be read counts as on, with a neutral sentence rather than the ZDR one.
"""

from __future__ import annotations

import json
import logging
from functools import partial
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator

from cowork.api.v1.permissions import AuthenticatedInOrgMode, require
from cowork.common.settings.user_settings import get_user_settings
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.units import FilesystemBusy, run_efs
from cowork.harnesses.memory.policy import memory_reads_off
from cowork.principal import caller_bearer, hub_credential_for, mindshub_credential
from cowork.services import tool_router, voice, voice_memory, voice_operator
from cowork.services.memory import build_turn_memory
from cowork.services.mindshub_zdr import ZdrState, zdr_state

logger = logging.getLogger(__name__)

router = APIRouter()


# Per mode: (ZDR on, ZDR unreadable). The unreadable one keeps voice off without saying ZDR is on.
_ZDR_MESSAGES = {
    "call": (
        "Voice calls aren't available while zero data retention is on.",
        "Voice calls are unavailable right now. Try again shortly.",
    ),
    "dictation": (
        "Dictation isn't available while zero data retention is on.",
        "Dictation is unavailable right now. Try again shortly.",
    ),
    "computer": (
        "Talking to your Mac isn't available while zero data retention is on.",
        "Talking to your Mac is unavailable right now. Try again shortly.",
    ),
}


async def _zdr_state(request: Request, scope: TenantScope) -> ZdrState:
    """The caller's org's ZDR, read with their own credential; any voice use goes ahead only on OFF.
    On the web that is the gateway-checked bearer, never a client-set header for another org."""
    bearer = hub_credential_for(request, org_mode=scope.org_mode, org_id=scope.org_id)
    try:
        return await zdr_state(
            bearer_token=bearer, org_id=scope.org_id or "", user_id=scope.user_id or "",
        )
    except Exception:
        logger.warning("voice: couldn't read ZDR, so voice is off", exc_info=True)
        return ZdrState.UNKNOWN


def _refuse_under_zdr(state: ZdrState, mode: Literal["call", "dictation", "computer"] = "call") -> HTTPException:
    on_message, unknown_message = _ZDR_MESSAGES[mode]
    message = on_message if state is ZdrState.ON else unknown_message
    return HTTPException(status_code=403, detail={"code": "zdr_restricted", "message": message})


class VoiceSessionRequest(BaseModel):
    sdp: str = Field(min_length=1, max_length=voice.MAX_SDP_CHARS)
    voice: str | None = Field(default=None, max_length=32)
    # The person's IANA time zone, from their browser, so the call knows their date and time.
    timezone: str | None = Field(default=None, max_length=64)
    # "dictation": the composer's mic, which only listens (ENG-4630).
    # "computer": the floating widget's push-to-talk (ENG-5748), which only
    # listens too, with a hint that the speech is a command for the computer.
    mode: Literal["call", "dictation", "computer"] = "call"


def _person_memory(scope: TenantScope) -> dict[str, str]:
    """The person's own memory slots (profile, rules), unless memory is off.
    A read error leaves the call without memory rather than without a call."""
    try:
        settings = get_user_settings(scope)
        if memory_reads_off(memory_enabled=settings.memory_enabled, memory_mode=settings.memory_mode):
            return {}
        return build_turn_memory(scope).get("global", {})
    except Exception:
        logger.exception("voice: couldn't read memory for the call")
        return {}


class VoiceOperateRequest(BaseModel):
    messages: list[voice_operator.OperatorMessage] = Field(min_length=1, max_length=200)
    snapshot: str = Field(default="", max_length=voice_operator.MAX_SNAPSHOT_CHARS * 2)
    # The person's IANA time zone, from their browser, so dates are counted from their today.
    timezone: str | None = Field(default=None, max_length=64)
    # The widgets and inline pieces in the open chat, latest first (ENG-4684):
    # the model sees the first MAX_WIDGETS, each field cut to its bound.
    widgets: list[voice_operator.ScreenWidget] = Field(
        default_factory=list, max_length=voice_operator.MAX_WIDGETS * 2
    )
    # The client's own tools it can run (ENG-5766): the desktop app on a Mac
    # sends ["open_app", "call_contact"]. Unknown names are ignored; none
    # (older clients, the web) means none.
    capabilities: list[str] = Field(default_factory=list, max_length=16)
    # The running computer task, the client's compact TaskState (ENG-5770):
    # context for the operator's model. None when no task runs.
    task_state: dict | None = None
    # The call's own id (any client string; only letters, digits, - and _
    # are kept): the session its actions are remembered under. Without it,
    # the call's first message names the session (voice_memory.session_key).
    session_id: str | None = Field(default=None, max_length=128)

    @field_validator("task_state")
    @classmethod
    def _task_state_within_bounds(cls, value: dict | None) -> dict | None:
        if value is not None and len(json.dumps(value, default=str)) > voice_operator.MAX_TASK_STATE_CHARS * 2:
            raise ValueError(f"task_state must be at most {voice_operator.MAX_TASK_STATE_CHARS * 2} characters of JSON")
        return value


def _round_headers(model: str, ms: int, route: str = voice_operator.LLM_ROUTE) -> dict[str, str]:
    """The round's route (``decision`` or ``llm``), model and time, for
    the client to log beside its own."""
    return {"X-Operator-Route": route, "X-Operator-Model": model, "X-Operator-Ms": str(ms)}


@router.get("/status", response_model=voice.VoiceStatus, dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_status(request: Request, scope: TenantScope = Depends(get_tenant_scope)) -> voice.VoiceStatus:
    if await _zdr_state(request, scope) is not ZdrState.OFF:
        return voice.VoiceStatus(available=False)
    return voice.VoiceStatus(available=await voice.available(mindshub_credential(request)))


@router.post("/session", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_session(
    body: VoiceSessionRequest, request: Request, scope: TenantScope = Depends(get_tenant_scope)
) -> dict:
    if (zdr := await _zdr_state(request, scope)) is not ZdrState.OFF:
        raise _refuse_under_zdr(zdr, body.mode)
    context = ""
    if body.mode == "call":
        # Memory lives on the shared file store: read it in run_efs's slots and the
        # person's share of them. A busy store starts the call without memory.
        # Dictation and computer mode only transcribe, so they read none.
        try:
            memory = await run_efs(partial(_person_memory, scope), scope=scope)
        except FilesystemBusy:
            logger.warning("voice: the file store is busy, so the call starts without memory")
            memory = {}
        context = voice.voice_context(tz_name=body.timezone, memory=memory)
    try:
        return await voice.start_session(mindshub_credential(request), body.sdp, body.voice, context, body.mode)
    except voice.VoiceError as exc:
        raise HTTPException(status_code=exc.status, detail={"code": exc.code, "message": exc.message}) from exc


async def _computer_usable(scope: TenantScope, zdr: ZdrState) -> bool:
    """Whether the Mac can be operated for this call (ENG-5748): the same
    check as ``GET /computer/status`` (``computer.computer_reason``: the
    desktop app, ``computer_control_enabled``, a registered helper bridge,
    the organization's switch, ZDR), except anton's own computer tool, which
    the voice loop doesn't use. Never raises."""
    from cowork.db.units import run_on_unit_threads
    from cowork.services import computer

    async def read_zdr() -> ZdrState:
        return zdr

    try:
        user = await run_on_unit_threads(partial(get_user_settings, scope))
        reason, _zdr = await computer.computer_reason(user, read_zdr=read_zdr)
    except Exception:
        logger.warning("voice: couldn't tell whether the computer can be operated", exc_info=True)
        return False
    return reason in (None, "agent_unsupported")


@router.post("/operate", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_operate(
    body: VoiceOperateRequest, request: Request, response: Response, scope: TenantScope = Depends(get_tenant_scope)
) -> dict:
    """One operator round (``voice_operator.run_round``): the caller's
    decisions model picks among the round's own tools first, and the LLM
    (``voice_operator_model``) answers when it isn't sure. The person's
    intent about a running computer task is the client's own POST /decide
    (purpose ``voice_intent``); here the task is context only."""
    if (zdr := await _zdr_state(request, scope)) is not ZdrState.OFF:
        raise _refuse_under_zdr(zdr)
    bearer = mindshub_credential(request)
    # The caller's decisions model (their settings' and provider's): it picks
    # the round's tool first, and runs operate_computer's steps; without one
    # there's no such tool and the LLM runs every round.
    access = await tool_router.access_for(scope, bearer=bearer, org_bearer=caller_bearer(request))
    capabilities = voice_operator.usable_capabilities(
        body.capabilities, jev=access.target is not None, computer=await _computer_usable(scope, zdr),
    )
    try:
        done = await voice_operator.run_round(
            bearer, body.messages, body.snapshot, body.timezone, body.widgets,
            capabilities=capabilities, task_state=body.task_state,
            decisions=access if access.target is not None else None,
            memory=voice_memory.VoiceMemory(
                scope, voice_memory.session_key(body.session_id, body.messages),
                access if access.target is not None else None, write=voice_operator.lesson_writer(bearer),
            ),
        )
    except voice_operator.OperatorError as exc:
        raise HTTPException(
            status_code=exc.status, detail={"code": exc.code, "message": exc.message},
            headers=_round_headers(exc.model, exc.ms) if exc.model else None,
        ) from exc
    response.headers.update(_round_headers(done.model, done.ms, done.route))
    return done.answer

