"""/voice: voice calls with the agent (ENG-4138, prototype).

GET  /voice/status   whether this deployment's MindsHub Inference serves live voice
POST /voice/session  the browser's SDP offer in, GPT-Live's answer out (cowork.services.voice); mode "dictation" for the composer mic, "computer" for the widget's push-to-talk
POST /voice/operate  a request from the call in, the app actions to take out (cowork.services.voice_operator),
                     with the round's route, model and time in X-Operator-Route / -Model / -Ms
POST /voice/extract  between a computer task's read and its act: the values the act needs, from the read
                     text and the person's words only (ENG-5822)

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

import asyncio
import time
import json
import logging
from functools import partial
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator

from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import get_user_settings
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.units import FilesystemBusy, run_efs
from cowork.harnesses.memory.policy import memory_reads_off
from cowork.principal import caller_bearer, hub_credential_for, mindshub_credential
from cowork.services import computer_platform, tool_router, voice, voice_apps, voice_computer, voice_consult, voice_loop, voice_memory, voice_operator, voice_screen, voice_step, voice_tools, voice_v2
from cowork.services.memory import build_turn_memory
from cowork.services.mindshub_zdr import ZdrState, zdr_state

logger = logging.getLogger(__name__)

router = APIRouter()

#: What /voice/extract reads of a window, at most (terminal text included).
MAX_EXTRACT_LINES = 400
MAX_EXTRACT_LINE_CHARS = 1_000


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
    # "{computer}": the registered helper's computer, "Mac" or "PC" (ENG-5822).
    "computer": (
        "Talking to your {computer} isn't available while zero data retention is on.",
        "Talking to your {computer} is unavailable right now. Try again shortly.",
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
    if mode == "computer":
        message = message.format(computer=computer_platform.words().computer)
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
    # The client's own tools it can run (ENG-5766): the desktop app on a computer
    # sends ["open_app", "call_contact"]. Unknown names are ignored; none
    # (older clients, the web) means none.
    capabilities: list[str] = Field(default_factory=list, max_length=16)
    # The turn's tier from /voice/v2/turn (ENG-5836, draft.12): act or think takes Anton's tools away for this round.
    # Honored only on the desktop with voice v2 on (voice_tier); none (the web, older clients) changes nothing.
    tier: Literal["act", "think", "agent"] | None = None
    # The running computer task, the client's compact TaskState (ENG-5770):
    # context for the operator's model. None when no task runs.
    task_state: dict | None = None
    # The call's own id (any client string; only letters, digits, - and _
    # are kept): the session its actions are remembered under. Without it,
    # the call's first message names the session (voice_memory.session_key).
    session_id: str | None = Field(default=None, max_length=128)
    # The active window as the desktop app reads it (elements only, no
    # picture), and Anton's work as the client sees it (ENG-5748): the
    # operator's "Right now" block. The server reads the work itself too,
    # and its own read wins.
    screen: voice_screen.ScreenContext | None = None
    work: voice_screen.WorkContext | None = None
    # The window's picture, only on the round that answers look_at_screen,
    # for a client that doesn't send it as the tool result's image part: a
    # JPEG data URL, long side at most 1024. Never kept.
    frame: str | None = Field(default=None, max_length=voice_screen.MAX_FRAME_CHARS)
    # The names of the apps installed on the computer (ENG-5748): the desktop app
    # opens any of them, running or not, and the server picks the one a
    # request is for ("set an alarm" -> Clock).
    installed_apps: list[str] = Field(default_factory=list, max_length=voice_apps.MAX_INSTALLED * 2)
    # The desktop's Cowork context: {connectors: [{name, kind, connected}], widgets}, names and engine ids only. It
    # joins the server's own list of the person's connections in the operator's context. widgets is the open
    # floating widgets, [{title}] ([] when none is open: the widget tools aren't offered); an older client's boolean
    # says nothing about which are open. floating_widgets false: floating widgets are off (no widget tool at all).
    cowork: dict | None = None

    @field_validator("cowork")
    @classmethod
    def _cowork_bounded(cls, value: Any) -> Any:
        if value is not None and len(json.dumps(value, default=str)) > 20_000:
            raise ValueError("cowork is at most 20 KB")
        return value
    # What the client can do with an answer (ENG-5822): "silent_after_task"
    # when its narrator says a computer task's start and result and an empty
    # answer is silence. An older client says "Done." for one, so without it
    # the operator still says the result. Names this server doesn't know are
    # ignored.
    client_caps: list[Annotated[str, Field(max_length=40)]] = Field(default_factory=list, max_length=16)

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
    if body.mode != "call":
        # Dictation and computer mode only transcribe, so they read no memory.
        if (zdr := await _zdr_state(request, scope)) is not ZdrState.OFF:
            raise _refuse_under_zdr(zdr, body.mode)
        context = ""
    else:
        # ZDR, the person's memory and whether the Mac can be operated are
        # read at once: nothing leaves the server until ZDR says off.
        others = asyncio.gather(_call_memory(scope), _computer_usable_for_call(scope))
        zdr = await _zdr_state(request, scope)
        if zdr is not ZdrState.OFF:
            # Refuse at once: the other reads are dropped, never awaited.
            others.cancel()
            others.add_done_callback(lambda done: done.cancelled() or done.exception())
            raise _refuse_under_zdr(zdr, body.mode)
        memory, computer_on = await others
        context = voice.voice_context(tz_name=body.timezone, memory=memory, computer=computer_on)
    try:
        return await voice.start_session(mindshub_credential(request), body.sdp, body.voice, context, body.mode)
    except voice.VoiceError as exc:
        raise HTTPException(status_code=exc.status, detail={"code": exc.code, "message": exc.message}) from exc


async def _call_memory(scope: TenantScope) -> dict[str, str]:
    """The person's memory for the call. Memory lives on the shared file
    store: read it in run_efs's slots and the person's share of them. A busy
    store starts the call without memory."""
    try:
        return await run_efs(partial(_person_memory, scope), scope=scope)
    except FilesystemBusy:
        logger.warning("voice: the file store is busy, so the call starts without memory")
        return {}


async def _computer_usable_for_call(scope: TenantScope) -> bool:
    """``_computer_usable`` with ZDR off (the caller refuses the call
    otherwise), cached per person (``computer.CALL_CACHE_S``)."""
    from cowork.services import computer

    now = time.monotonic()
    cached = computer.cached_for_call(scope, now)
    if cached is not None:
        return cached
    usable = await _computer_usable(scope, ZdrState.OFF)
    computer.cache_for_call(scope, now, usable)
    return usable


async def _computer_usable(scope: TenantScope, zdr: ZdrState) -> bool:
    """Whether the computer can be operated for this call (ENG-5748): the same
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
        reason, _zdr = await computer.computer_reason(user, read_zdr=read_zdr, agent=False)
    except Exception:
        logger.warning("voice: couldn't tell whether the computer can be operated", exc_info=True)
        return False
    return reason is None


def _screen_round(scope: TenantScope, body: VoiceOperateRequest) -> voice_screen.ScreenRound | None:
    """The round's screen: for a client that sends its window or work, with
    the server's own read of the work started beside the round."""
    pictured = bool(body.messages and body.messages[-1].image)
    if body.screen is None and body.work is None and body.frame is None and not pictured:
        return None
    from cowork.api.v1.endpoints.responses import in_flight_list

    work_task = asyncio.create_task(voice_screen.work_now(scope, in_flight_list))
    _BACKGROUND.add(work_task)
    work_task.add_done_callback(_BACKGROUND.discard)
    return voice_screen.ScreenRound(scope=scope, screen=body.screen, work=body.work, work_task=work_task, frame=body.frame)


_BACKGROUND: set[asyncio.Task] = set()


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
    usable = await _computer_usable(scope, zdr)
    capabilities = voice_operator.without_closed_widget_tools(
        voice_operator.usable_capabilities(body.capabilities, jev=access.target is not None, computer=usable), body.cowork)
    if not usable:
        # The frontmost window and its picture are read only with computer
        # control on (the setting, a registered bridge, the organization's
        # switch); Anton's own work is still the call's context.
        body = body.model_copy(update={"screen": None, "frame": None, "messages": [
            m.model_copy(update={"image": None}) if m.image else m for m in body.messages
        ]})
    try:
        done = await voice_operator.run_round(
            bearer, body.messages, body.snapshot, body.timezone, body.widgets,
            capabilities=capabilities, task_state=body.task_state,
            decisions=access if access.target is not None else None,
            memory=voice_memory.VoiceMemory(
                scope, voice_memory.session_key(body.session_id, body.messages),
                access if access.target is not None else None, write=voice_operator.lesson_writer(bearer),
            ),
            screen=_screen_round(scope, body),
            installed_apps=voice_apps.clean_installed(body.installed_apps),
            client_caps=body.client_caps,
            # The person's connectors: desktop v2's rounds only (a client tier, or its cowork context), never web voice.
            connectors=await _voice_connectors(scope, request, body.cowork)
            if body.cowork is not None or voice_tier(body.tier) else None,
            **({"tier": tier} if (tier := voice_tier(body.tier)) else {}),
            # Desktop v2 (draft.13): a current client's round (its tier, or its cowork context, which released builds
            # never send) puts Anton and look calls for things on this computer through the tiers first.
            **({"tiers": True} if voice_tier(body.tier or ("act" if body.cowork is not None else None)) else {}),
        )
    except voice_operator.OperatorError as exc:
        raise HTTPException(
            status_code=exc.status, detail={"code": exc.code, "message": exc.message},
            headers=_round_headers(exc.model, exc.ms) if exc.model else None,
        ) from exc
    response.headers.update(_round_headers(done.model, done.ms, done.route))
    return done.answer



def voice_tier(tier: str | None) -> str | None:
    """The operate round's tier: the client's, only on the desktop with voice v2 on; else None (web voice unchanged)."""
    from cowork.services import computer

    return tier if tier and get_app_settings().voice_v2_enabled and computer.on_desktop() else None


class VoiceConsultRequest(BaseModel):
    """The stuck step loop's question (``voice_consult``): its objective,
    app, last steps (what it tried), why it is stuck, and the helper's
    elements-only ``/observe`` answer; ``help`` adds up to three pictures
    (the window now first)."""

    mode: Literal["plan", "help"]
    objective: str = Field(min_length=1, max_length=voice_tools.MAX_OBJECTIVE_CHARS)
    app: str = Field(default="", max_length=200)
    last_steps: list[str] = Field(default_factory=list, max_length=voice_tools.MAX_STEP_LINES)
    inputs: list[str] = Field(default_factory=list, max_length=voice_tools.MAX_INPUTS)
    observe: dict
    images: list[str] = Field(default_factory=list, max_length=voice_consult.MAX_IMAGES)
    # Why the steps are stuck, in the client's words (ENG-5822): "no confident
    # step 3 times", the step model's done with a field still empty, an act's
    # error. Data for the prompt, never instructions.
    stuck: str = Field(default="", max_length=voice_consult.MAX_STUCK_CHARS)

    @field_validator("observe")
    @classmethod
    def _observe_within_bounds(cls, value: dict) -> dict:
        # Elements only: a frame's picture goes in ``images``, never here.
        if isinstance(value.get("frame"), dict):
            value = {**value, "frame": {k: v for k, v in value["frame"].items() if k != "jpeg_b64"}}
        if len(json.dumps(value, default=str)) > 512_000:
            raise ValueError("observe must be at most 512000 characters of JSON")
        return value

    @field_validator("images")
    @classmethod
    def _images_within_bounds(cls, value: list[str]) -> list[str]:
        if sum(len(i) for i in value) > 4_000_000:
            raise ValueError("images must be at most 4000000 characters in all")
        return value


class VoiceStepRequest(BaseModel):
    """One step-by-step instruction (ENG-5770, step_macros.json): what was said and the call's context (front app,
    the place said, visible names, the call's memory)."""

    say: str = Field(min_length=1, max_length=voice_step.MAX_SAY)
    context: dict = Field(default_factory=dict)

    @field_validator("context")
    @classmethod
    def _bounded(cls, value: dict) -> dict:
        if len(json.dumps(value, default=str)) > 64_000:
            raise ValueError("context is at most 64 KB")
        return value


class StepTried(BaseModel):
    """The step that ran and failed: a step-macros pick."""

    macro: str = Field(min_length=1, max_length=40)
    params: dict = Field(default_factory=dict)


class StepCheck(BaseModel):
    """What the step's check saw."""

    ok: bool = False
    line: str = Field(default="", max_length=500)
    checked: str | None = Field(default=None, max_length=60)


class VoiceStepConsultRequest(VoiceStepRequest):
    """Step mode's stuck step (ENG-5822): what was said and a fresh read of the screen (``/voice/step``'s context),
    the step tried, what its check saw and its error; ``instruction`` is the client's id for the instruction (one
    consult each)."""

    kind: Literal["step"]
    tried: StepTried
    check: StepCheck = Field(default_factory=StepCheck)
    error: str | None = Field(default=None, max_length=voice_consult.MAX_STUCK_CHARS)
    instruction: str = Field(default="", max_length=100)


class VoiceComposeRequest(VoiceStepRequest):
    """Step mode's compose pick (step-macros.10): what was said, where the text goes and what's around it
    (``context``: app, window, field, to, thread, draft, lang, kind), and the realtime model's own text when it wrote
    one (``candidate``, operate_computer's inputs)."""

    kind: Literal["compose"]
    instruction: str = Field(default="", max_length=100)
    candidate: str = Field(default="", max_length=voice_v2.MAX_COMPOSED_CHARS * 2)


@router.post("/consult", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_consult_route(
    body: VoiceComposeRequest | VoiceStepConsultRequest | VoiceConsultRequest, request: Request, response: Response,
    scope: TenantScope = Depends(get_tenant_scope),
) -> dict:
    """``{id, plan, next, confident, where}`` from the person's own agent
    model (``voice_consult.consult``); ``next`` is a voice_step tool call
    over the observed table, or null. Not confident on a timeout (6 s) or
    a model failure; 400 on an observe answer it can't read; 403 under ZDR.
    ``kind: "step"`` is step mode's stuck step: ``{id, model, pick, cant?,
    reason?, ms}`` from the person's planning model (``voice_consult.step_consult``),
    404 where ``/voice/step`` is. ``kind: "compose"`` is a compose pick's text:
    ``{text, id, by, model?, ms}``, or ``{text: null, cant, reason}`` (``voice_consult.compose``)."""
    if isinstance(body, (VoiceStepConsultRequest, VoiceComposeRequest)):
        from cowork.services import computer

        if not get_app_settings().voice_v2_enabled or not computer.on_desktop():
            raise HTTPException(status_code=404, detail="Not Found")
    if (zdr := await _zdr_state(request, scope)) is not ZdrState.OFF:
        raise _refuse_under_zdr(zdr)
    if not await _computer_usable(scope, zdr):
        raise HTTPException(status_code=403, detail={"code": "computer_unavailable", "message": "Computer control is off."})
    from cowork.services import quick_edit

    if isinstance(body, VoiceStepConsultRequest):
        return await _step_consult(body, response, scope)
    if isinstance(body, VoiceComposeRequest):
        return await _compose(body, response, scope)

    try:
        backend = await quick_edit.resolve_backend(scope)
    except Exception:
        logger.warning("voice consult: no model to ask", exc_info=True)
        return voice_consult.Consulted(error="no_model").as_response()
    try:
        done = await voice_consult.consult(
            scope, mode=body.mode, objective=body.objective, app=body.app, last_steps=body.last_steps,
            observe=body.observe, inputs=body.inputs, images=body.images if body.mode == "help" else [],
            llm=backend.llm, stuck=body.stuck,
        )
    except tool_router.ToolSchemaError as exc:
        raise HTTPException(status_code=400, detail={"code": "bad_state", "message": str(exc)}) from exc
    finally:
        await backend.close()
    response.headers["X-Consult-Ms"] = str(done.ms)
    if done.model:
        response.headers["X-Consult-Model"] = done.model
    return done.as_response()


#: How long opening the person's planning model may take (their settings and providers), at most.
PLANNING_OPEN_TIMEOUT_S = 5.0


async def _planning_backend(scope: TenantScope) -> Any:
    """The planning model the person selected, through their providers (``resolved_planning_model``, as their turns
    plan); None when none is set or reachable in time (PLANNING_OPEN_TIMEOUT_S, or what is left of a /voice/next
    round), never another model."""
    from cowork.services import quick_edit

    async def opened() -> Any:
        settings = await quick_edit.load_user_settings(scope)
        planning = getattr(settings, "resolved_planning_model", None)
        return await quick_edit.resolve_backend(scope, settings) if planning else None

    try:
        return await asyncio.wait_for(opened(), voice_computer.left(PLANNING_OPEN_TIMEOUT_S))
    except asyncio.TimeoutError:
        logger.warning("voice step consult: the planning model didn't open in time")
        return None
    except Exception:
        logger.warning("voice step consult: no planning model to ask", exc_info=True)
        return None


async def _compose(body: VoiceComposeRequest, response: Response, scope: TenantScope) -> dict:
    """A compose pick's text: the realtime model's own when it wrote it, else the person's planning model's."""
    candidate = body.candidate.strip()
    backend = None
    if not candidate or voice_consult.echoed(candidate, body.say):
        backend = await _planning_backend(scope)
        if backend is None:
            return voice_consult.Composed(reason="no_planning_model").as_response()
    try:
        done = await voice_consult.compose(say=body.say, context=body.context, candidate=candidate,
                                           llm=backend.llm if backend is not None else None)
    finally:
        if backend is not None:
            await backend.close()
    response.headers["X-Consult-Ms"] = str(done.ms)
    if done.model:
        response.headers["X-Consult-Model"] = done.model
    return done.as_response()


async def _step_consult(body: VoiceStepConsultRequest, response: Response, scope: TenantScope) -> dict:
    """The planning model the person selected (``_planning_backend``); none set or reachable is can't."""
    backend = await _planning_backend(scope)
    if backend is None:
        return voice_consult.StepConsulted(reason="no_planning_model").as_response()
    try:
        done = await voice_consult.step_consult(
            scope, say=body.say, context=body.context, tried=body.tried.model_dump(), check=body.check.model_dump(),
            error=body.error or "", llm=backend.llm, instruction=body.instruction,
        )
    finally:
        await backend.close()
    response.headers["X-Consult-Ms"] = str(done.ms)
    if done.model:
        response.headers["X-Consult-Model"] = done.model
    return done.as_response()


class ExtractRead(BaseModel):
    """The window a computer task read: its app and its text lines."""

    app: str = Field(default="", max_length=200)
    lines: list[Annotated[str, Field(max_length=MAX_EXTRACT_LINE_CHARS)]] = Field(
        default_factory=list, max_length=MAX_EXTRACT_LINES,
    )


class VoiceExtractRequest(BaseModel):
    """Between a computer task's read and its act (ENG-5822): the act's
    goal, what was read, and the person's recent words."""

    goal: str = Field(min_length=1, max_length=voice_tools.MAX_OBJECTIVE_CHARS)
    read: ExtractRead
    recent: list[Annotated[str, Field(max_length=1_000)]] = Field(default_factory=list, max_length=12)


@router.post("/extract", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_extract(
    body: VoiceExtractRequest, request: Request, scope: TenantScope = Depends(get_tenant_scope)
) -> dict:
    """``{found: {field: value}, missing: [field], note}``: the values the
    act needs, from the read text and the person's words only
    (``voice_operator.extract``). 200 with nothing found and note
    ``unavailable`` when there is no model or it takes too long; 403 under
    ZDR or with computer control off, as /consult."""
    if (zdr := await _zdr_state(request, scope)) is not ZdrState.OFF:
        raise _refuse_under_zdr(zdr)
    if not await _computer_usable(scope, zdr):
        raise HTTPException(status_code=403, detail={"code": "computer_unavailable", "message": "Computer control is off."})
    return await voice_operator.extract(
        mindshub_credential(request), body.goal, body.read.app, body.read.lines, body.recent,
    )


class VoiceV2Request(BaseModel):
    """One v2 decision (ENG-5836): the words, and the compact state the
    client already sends, in the shared action catalog's shapes
    (``evals/voice_agent/datasets/v2/action_catalog.schema.json``)."""

    say: str = Field(default="", max_length=voice_tools.MAX_OBJECTIVE_CHARS)
    given: dict = Field(default_factory=dict)
    task: dict | None = None
    queue: dict = Field(default_factory=dict)
    items: list[dict] = Field(default_factory=list, max_length=64)
    single: bool = False
    answer: dict = Field(default_factory=dict)
    groups: dict | None = None
    # Plan on the v1+strategy path, when the steps are stuck: up to three pictures of the window (now first) for the
    # unlock strategy's help consult, as /consult takes them.
    images: list[str] = Field(default_factory=list, max_length=voice_consult.MAX_IMAGES)

    @field_validator("images")
    @classmethod
    def _images_within_bounds(cls, value: list[str]) -> list[str]:
        if sum(len(i) for i in value) > 4_000_000:
            raise ValueError("images must be at most 4000000 characters in all")
        return value

    @field_validator("items", mode="before")
    @classmethod
    def _latest_items(cls, value: Any) -> Any:
        # The store's latest 64 events: a longer list is cut, never refused.
        if isinstance(value, list) and len(value) > 64:
            logger.info("voice v2: kept the latest 64 of %d items", len(value), extra={"event": "voice_v2_state_cleaned"})
            return [v for v in value if isinstance(v, dict)][-64:]
        return value

    @field_validator("given", mode="after")
    @classmethod
    def _small_given(cls, value: dict) -> dict:
        # What reads gathered (attempt.text, attempt.image; draft.10) has its own caps in voice_v2.clean_given, and at
        # most the newest few screenshots: it isn't counted against the state's size.
        value = _gathered_within_bounds(value)
        if len(json.dumps(_without_gathered(value), default=str)) <= MAX_V2_STATE_CHARS:
            return value
        stage = value.get("stage") if isinstance(value.get("stage"), dict) else {}
        elements = [e for e in stage.get("elements") or [] if isinstance(e, dict)]
        trimmed = {**value, "stage": {**stage, "elements": [{k: v for k, v in e.items() if k != "value"} for e in elements]}}
        while len(json.dumps(_without_gathered(trimmed), default=str)) > MAX_V2_STATE_CHARS and trimmed["stage"]["elements"]:
            trimmed["stage"]["elements"] = trimmed["stage"]["elements"][: len(trimmed["stage"]["elements"]) // 2]
        if len(json.dumps(_without_gathered(trimmed), default=str)) > MAX_V2_STATE_CHARS:
            raise ValueError("state too large")
        logger.info("voice v2: a large state trimmed to %d controls without values", len(trimmed["stage"]["elements"]),
                    extra={"event": "voice_v2_state_cleaned"})
        return trimmed

    @field_validator("queue", "answer", "task", "groups", mode="after")
    @classmethod
    def _small(cls, value: dict | None) -> dict | None:
        if value is not None and len(json.dumps(value, default=str)) > MAX_V2_STATE_CHARS:
            raise ValueError("state too large")
        return value


MAX_V2_STATE_CHARS = 64_000


def _without_gathered(given: dict) -> dict:
    """*given* without what reads gathered (attempt text and images), for its size."""
    attempts = given.get("attempts")
    if not isinstance(attempts, list):
        return given
    return {**given, "attempts": [{k: v for k, v in a.items() if k not in ("text", "image")} if isinstance(a, dict) else a
                                  for a in attempts]}


def _gathered_within_bounds(given: dict) -> dict:
    """At most the newest GATHER_IMAGES screenshots keep their image, each within MAX_IMAGE_B64; texts are capped later."""
    attempts = given.get("attempts")
    if not isinstance(attempts, list):
        return given
    keep, out = voice_v2.GATHER_IMAGES, []
    for a in reversed(attempts):
        if isinstance(a, dict) and "image" in a:
            ok = keep > 0 and isinstance(a["image"], str) and len(a["image"]) <= voice_v2.MAX_IMAGE_B64
            keep -= ok
            a = a if ok else {k: v for k, v in a.items() if k != "image"}
        if isinstance(a, dict) and isinstance(a.get("text"), str) and len(a["text"]) > voice_v2.MAX_ATTEMPT_TEXT:
            a = {**a, "text": a["text"][: voice_v2.MAX_ATTEMPT_TEXT]}
        out.append(a)
    return {**given, "attempts": out[::-1]}


def _v2_gate() -> None:
    """Voice v2's routes are the desktop's: 404 with ``voice_v2_enabled`` off or off the desktop runtime, so cloud
    and web voice never reach them."""
    from cowork.services import computer

    if not get_app_settings().voice_v2_enabled or not computer.on_desktop():
        raise HTTPException(status_code=404, detail="Not Found")


class VoiceConfirmRequest(BaseModel):
    """A change of mind after a yes: the action asked about, the question, their yes, what was said back, and what
    they said while it played (``heard``)."""

    action: str = Field(default="act", max_length=20)
    question: str = Field(default="", max_length=500)
    yes: str = Field(default="", max_length=500)
    said: str = Field(default="", max_length=500)
    heard: list[Annotated[str, Field(max_length=voice_v2.MAX_HEARD_CHARS)]] = Field(
        default_factory=list, max_length=voice_v2.MAX_HEARD)


# Before /v2/{job}: its own body.
@router.post("/v2/confirm", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_v2_confirm(
    body: VoiceConfirmRequest, request: Request, response: Response, scope: TenantScope = Depends(get_tenant_scope),
) -> dict:
    """Whether the person changed their mind while their yes was confirmed (``voice_v2.confirm_change``):
    ``{choice: proceed | stop | change, why?}`` by their decisions model, failing closed. Gated as the v2 jobs."""
    _v2_gate()
    if (zdr := await _zdr_state(request, scope)) is not ZdrState.OFF:
        raise _refuse_under_zdr(zdr)
    if not await _computer_usable(scope, zdr):
        raise HTTPException(status_code=403, detail={"code": "computer_unavailable", "message": "Computer control is off."})
    started = time.monotonic()
    access = await tool_router.access_for(scope, bearer=mindshub_credential(request), org_bearer=caller_bearer(request)) \
        if body.heard else tool_router.Access()
    done = await voice_v2.confirm_change(access, body.action, body.question, body.yes, body.said, body.heard)
    response.headers["X-Voice-V2-Ms"] = str(int((time.monotonic() - started) * 1000))
    return done


# Deprecated jobs: queue, recall, anchor, form and method. No current desktop client calls them (only its renderer's
# allowlist names them); kept, unchanged, for released builds that may. Remove once no supported build names them.
@router.post("/v2/{job}", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_v2_decide(
    job: Literal["resolve", "plan", "queue", "route", "recall", "anchor", "form", "method", "answer", "next", "turn", "think"],
    body: VoiceV2Request, request: Request, response: Response, scope: TenantScope = Depends(get_tenant_scope),
) -> dict:
    """v2's decision for *job* (``cowork.services.voice_v2``): ``{by, ms,
    actions? | ask? | cannot? | escalate? | replan?, op?, route?, group?, picked?,
    form?, method?, said?, p?, error?}``; ``group`` (route with ``groups``) is
    which request group the words join, ``next`` the backlog question; ``turn``
    is one utterance's route, group and single action in one decisions call,
    and turn and plan answers carry ``slow`` and ``expected_ms``. 404 with
    ``voice_v2_enabled`` off or off the desktop; 403 under ZDR or with computer control off, as
    /consult. Any job's failure is a 200 with a fallback (an escalate where actions go). With no
    decisions model, the jobs that need one answer ``error: no_model`` (the
    rules still answer what they can)."""
    _v2_gate()
    if (zdr := await _zdr_state(request, scope)) is not ZdrState.OFF:
        raise _refuse_under_zdr(zdr)
    if not await _computer_usable(scope, zdr):
        raise HTTPException(status_code=403, detail={"code": "computer_unavailable", "message": "Computer control is off."})
    if job == "form":
        done = voice_v2.output_form(body.answer)
    elif job == "next":
        # The one "Next: X, or something else?" when a group finishes with a backlog waiting: no model.
        done = voice_v2.next_line(body.groups or {}, str(body.answer.get("finished") or ""), body.items)
    elif job == "think":
        # The think tier (draft.12): the person's LLM answers from the screen; one read first when nothing was read.
        given, _dropped = voice_v2.clean_given(body.given)
        try:
            done = await voice_v2.think(body.say, voice_v2.without_window_buttons(given), bearer=mindshub_credential(request))
        except Exception as exc:  # noqa: BLE001 -- never a 500: the client says it couldn't; the detail stays in the log
            logger.warning("voice v2 think failed: %s", type(exc).__name__, exc_info=True,
                           extra={"event": "voice_v2_failed", "job": job, "error_type": type(exc).__name__})
            done = voice_v2.Decision(by="fallback", error="server_error",
                                     actions=[{"kind": "escalate", "args": {"reason": "server_error"}}])
        if not done.said:  # the answer is written in the call's language already; a reason is the server's line
            done = await voice_v2.localize(done, body.given, mindshub_credential(request))
    elif job == "answer":
        # The question from the session's store events (items), on the operator's model.
        done = await voice_v2.answer_from_store(mindshub_credential(request), body.say, body.items)
    else:
        access = await tool_router.access_for(scope, bearer=mindshub_credential(request), org_bearer=caller_bearer(request))
        try:
            done = await _v2_job(job, access, body, mindshub_credential(request), scope=scope)
        except Exception as exc:  # noqa: BLE001 -- a v2 job never fails the call: the client falls back (escalate)
            done = _v2_failed(job, exc)
    response.headers["X-Voice-V2-Ms"] = str(done.ms)
    return done.as_response()


def _v2_failed(job: str, exc: Exception) -> voice_v2.Decision:
    """A v2 job that failed on a state it couldn't read, or any other error: logged (the job and what failed, never
    the state), and answered in the job's own shape so the client goes on its fallback: an action job hands over
    (escalate, as v1's consult takes it), a route says nothing it doesn't know."""
    bad = isinstance(exc, tool_router.ToolSchemaError)
    logger.warning("voice v2 %s failed: %s", job, f"{exc}"[:200] if bad else type(exc).__name__,
                   exc_info=not bad, extra={"event": "voice_v2_failed", "job": job, "error_type": type(exc).__name__})
    error = f"bad_state: {exc}"[:200] if bad else "server_error"
    out = voice_v2.Decision(by="fallback", error=error)
    if job in ("plan", "resolve", "turn"):
        out.actions = [{"kind": "escalate", "args": {"reason": error}}]
    return out


async def _v2_job(job: str, access: tool_router.Access, body: VoiceV2Request, bearer: str = "",
                  scope: TenantScope | None = None) -> voice_v2.Decision:
    d = await _v2_answer(job, access, body, bearer, scope)
    if job in ("turn", "resolve", "plan"):
        d = await voice_v2.localize(d, body.given, bearer)  # the call's language (given.language, draft.11)
    if job in ("route", "method") and d.slow is None:
        # What follows a route or a method: a background-lane or Anton method is slow; a route alone doesn't know
        # whether its goal needs the planning model (turn's one-step answer does), so it isn't marked slow.
        voice_v2.expect(d, {"connector": "anton", "own_window": "anton", "ax_background": "bg"}.get(d.method, "")
                        or ("model" if d.route == "goal" else "rule"))
    return d


def _strategy_context(scope: TenantScope | None, body: VoiceV2Request) -> voice_v2.StrategyContext | None:
    """The v1+strategy path's context: the person's reasoning model opened as /consult opens it, per call."""
    if scope is None or getattr(get_app_settings(), "voice_v2_plan_path", "v1") != "v1+strategy":
        return None
    from cowork.services import quick_edit

    return voice_v2.StrategyContext(scope=scope, opener=lambda: quick_edit.resolve_backend(scope), images=body.images)


async def _v2_answer(job: str, access: tool_router.Access, body: VoiceV2Request, bearer: str = "",
                     scope: TenantScope | None = None) -> voice_v2.Decision:
    given, dropped = voice_v2.clean_given(body.given)
    if dropped:  # one bad field never refuses the job: it's left out, and said so here
        logger.info("voice v2 %s: left out of the state: %s", job, ", ".join(dropped)[:300],
                    extra={"event": "voice_v2_state_cleaned", "job": job, "dropped": dropped[:20]})
    body.given = voice_v2.without_window_buttons(given)  # title-bar buttons are never a target, on any path
    if access.target is None:
        # No decisions model: the rules' answers only.
        if job == "route" and body.groups is not None:
            decided = voice_v2.group_rule(body.say, body.groups, body.items)
            return voice_v2.Decision(by="grammar" if decided else "fallback", p=1.0 if decided else None, group=decided or {
                "decision": "independent" if body.groups.get("active") else "new"})
        if job == "turn":
            return voice_v2.offline_turn(body.say, body.given, task=body.task, groups=body.groups, items=body.items)
        offline = voice_v2.offline(job, body.say, body.given, task=body.task, queue=body.queue, anchors=body.items)
        return offline or voice_v2.Decision(by="none", error=access.error or "no_model")
    if job == "turn":
        return await voice_v2.decide_turn(access, body.say, body.given, task=body.task, groups=body.groups, items=body.items,
                                          bearer=bearer)
    if job == "resolve":
        return await voice_v2.resolve(access, body.say, body.given, bearer=bearer, items=body.items)
    if job == "plan":
        return await voice_v2.plan(access, body.say, body.given, bearer=bearer, items=body.items,
                                   strategy=_strategy_context(scope, body))
    if job == "queue":
        return await voice_v2.queue_op(access, body.say, body.queue)
    if job == "route":
        return await voice_v2.route(access, body.say, task=body.task, groups=body.groups, items=body.items)
    if job == "recall":
        return await voice_v2.retrieve(access, body.say, body.items, single=body.single)
    if job == "anchor":
        return await voice_v2.resolve_anchor(access, body.say, body.items)
    return await voice_v2.bg_method(access, body.say, body.given)


@router.post("/step", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_step_pick(
    body: VoiceStepRequest, request: Request, response: Response, scope: TenantScope = Depends(get_tenant_scope),
) -> dict:
    """Step-by-step voice: exactly one macro and its params for one instruction (``voice_step.pick``): the rules
    first, one call to the person's decisions model when they're unsure. ``{macro, params, place?, spelled,
    confidence, rerun?, alternatives?, by}``. 404 with ``voice_v2_enabled`` off or off the desktop; 403 under ZDR or
    with computer control off, as the v2 jobs."""
    from cowork.services import computer

    if not get_app_settings().voice_v2_enabled or not computer.on_desktop():
        raise HTTPException(status_code=404, detail="Not Found")
    if (zdr := await _zdr_state(request, scope)) is not ZdrState.OFF:
        raise _refuse_under_zdr(zdr)
    if not await _computer_usable(scope, zdr):
        raise HTTPException(status_code=403, detail={"code": "computer_unavailable", "message": "Computer control is off."})
    ruled = voice_step.pick_rules(body.say, body.context)
    access = None
    if voice_step.model_gate(body.say, ruled, body.context):  # the same gate pick() applies
        access = await tool_router.access_for(scope, bearer=mindshub_credential(request), org_bearer=caller_bearer(request))
    done = await voice_step.pick(body.say, body.context, access=access)
    response.headers["X-Voice-Step-Ms"] = str(done.ms)
    return done.as_reply()


class VoiceNextRequest(BaseModel):
    """One turn of the voice loop: the goal in the person's words, what they said during the run, and the steps so
    far, over the client's world map (``map``, computer-map.1: the answer is one computer-api.1 call) or, until the
    client moves to it, the window's state (``state``, step-loop.1)."""

    goal: str = Field(min_length=1, max_length=voice_loop.MAX_GOAL)
    corrections: list[Annotated[str, Field(max_length=500)]] = Field(default_factory=list, max_length=voice_loop.MAX_CORRECTIONS)
    run_id: str = Field(default="", max_length=100)
    state: dict = Field(default_factory=dict)
    map: dict | None = None
    history: list[dict] = Field(default_factory=list, max_length=voice_loop.MAX_HISTORY)
    # The computer-api.1 decider: "simple" routes to bring up, act or read (voice_computer.simple_call); absent or
    # anything else is the default decider.
    decider: str = Field(default="", max_length=20)
    # The simple decider's front-window screenshot: {jpeg_b64, w, h, window_ref}. It goes to the person's planning
    # model only, and is never logged or kept.
    screen: dict | None = None

    @field_validator("screen")
    @classmethod
    def _screen_bounded(cls, value: Any) -> Any:
        if value is not None and len(str(value.get("jpeg_b64") or "")) > voice_computer.MAX_SCREEN_B64:
            raise ValueError("screen.jpeg_b64 is at most 2,000,000 characters")
        return value

    @field_validator("state", "map", "history")
    @classmethod
    def _bounded(cls, value: Any) -> Any:
        if len(json.dumps(value, default=str)) > 240_000:
            raise ValueError("state, map and history are at most 240 KB each")
        return value


async def _loop_gate(request: Request, scope: TenantScope) -> None:
    """The voice loop's routes: 404 with ``voice_loop`` off or off the desktop; 403 under ZDR or with computer control
    off, as /voice/step."""
    from cowork.services import computer

    if not get_app_settings().voice_loop or not computer.on_desktop():
        raise HTTPException(status_code=404, detail="Not Found")
    if (zdr := await _zdr_state(request, scope)) is not ZdrState.OFF:
        raise _refuse_under_zdr(zdr)
    if not await _computer_usable(scope, zdr):
        raise HTTPException(status_code=403, detail={"code": "computer_unavailable", "message": "Computer control is off."})


class _Planning:
    """The person's planning LLM, opened once on first use within one request and closed after it."""

    def __init__(self, scope: TenantScope) -> None:
        self.scope, self.backend, self.opened = scope, None, False

    async def __call__(self) -> Any:
        if not self.opened:
            self.opened = True
            self.backend = await _planning_backend(self.scope)
        return self.backend.llm if self.backend is not None else None

    async def close(self) -> None:
        if self.backend is not None:
            await self.backend.close()


@router.post("/next", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_next_step(
    body: VoiceNextRequest, request: Request, response: Response, scope: TenantScope = Depends(get_tenant_scope),
) -> dict:
    """The voice loop's one next call: over a map, one computer-api.1 call (``voice_computer.next_call``,
    ``{contract, call, by, model, escalated, reason, ms}``); over a state, one step-loop.1 step
    (``voice_loop.next_step``, ``{contract, step, ...}``). The person's decisions model, and their planning model in
    the same call when the run stops making progress. Gated as ``_loop_gate``."""
    await _loop_gate(request, scope)
    access = await tool_router.access_for(scope, bearer=mindshub_credential(request), org_bearer=caller_bearer(request))
    planning = _Planning(scope)
    try:
        with voice_computer.round_deadline():  # one deadline for the whole round, every model call within it
            done = await _next_in_round(body, scope, access, planning)
    finally:
        await planning.close()
    response.headers["X-Voice-Loop-Ms"] = str(done.ms)
    return done.as_response()


async def _next_in_round(body: "VoiceNextRequest", scope: TenantScope, access: Any, planning: "_Planning") -> Any:
    """One /voice/next round: a computer-api.1 call over a map, else a step-loop.1 step over a state."""
    if body.map is not None:
        from cowork.services import voice_desktop

        try:
            map_ = voice_computer.held_map(f"{voice_desktop.owner_of(scope)}:{body.run_id}" if body.run_id else "", body.map)
        except voice_computer.MapResend:
            raise HTTPException(status_code=409, detail={"code": "map_resend", "message": "Send the whole map."}) from None
        done: Any = await voice_computer.next_call(goal=body.goal, corrections=body.corrections, map_=map_,
                                                   history=body.history, access=access, planning=planning,
                                                   decider="simple" if body.decider == "simple" else "default",
                                                   screen=body.screen if body.decider == "simple" else None,
                                                   run_key=f"{voice_desktop.owner_of(scope)}:{body.run_id}" if body.run_id
                                                   else "")
        await asyncio.to_thread(voice_computer.record_round, done, "simple" if body.decider == "simple" else "default")
    else:
        done = await voice_loop.next_step(goal=body.goal, corrections=body.corrections, state=body.state,
                                          history=body.history, access=access, planning=planning)
    return done


#: How long a round waits for the person's connections, and how long a read is reused (they change rarely).
CONNECTORS_TIMEOUT_S = 1.5
CONNECTORS_TTL_S = 60.0
_connectors_seen: dict[tuple, tuple[float, dict]] = {}


async def _voice_connectors(scope: TenantScope, request: Request, sent: dict | None = None) -> dict | None:
    """The person's connectors for the voice operator's context: the connected ones (the Connected apps and data
    list: local vault or org catalogue, reused for a minute, plus what the client sent: verified databases, custom
    connections), by id, label and kind only, and whether widgets are on. None when none can be read in time: the
    round goes without them."""
    from cowork.api.v1.endpoints.connectors.connections import list_connections
    from cowork.services.connectors.specs._registry import registry

    specs = registry.get_connectors()

    def kind(engine: str) -> str:
        return str((specs.get(engine) or {}).get("category") or "")

    def label(engine: str) -> str:
        # The connector's own name (Gmail), never the connection's (an email address or the person's label).
        return str((specs.get(engine) or {}).get("label") or engine)[:60]
    key = (getattr(scope, "org_id", None), getattr(scope, "user_id", None))
    if (seen := _connectors_seen.get(key)) and time.monotonic() - seen[0] < CONNECTORS_TTL_S:
        connected = dict(seen[1])
    else:
        try:
            mine = await asyncio.wait_for(list_connections(scope, request), CONNECTORS_TIMEOUT_S)
            connected = {c.engine: {"id": c.engine, "label": label(c.engine), "kind": kind(c.engine),
                                    **({"reconnect": True} if getattr(c, "status", None) == "needs_reconnect" else {})} for c in mine}
            if len(_connectors_seen) > 1000:
                _connectors_seen.clear()
            _connectors_seen[key] = (time.monotonic(), dict(connected))
        except Exception as exc:  # noqa: BLE001 -- the round goes without the server's list
            logger.info("voice: connectors unread (%s)", type(exc).__name__)
            connected = {}
    for c in (sent or {}).get("connectors") or []:
        engine = str(c.get("kind") or "")[:60] if isinstance(c, dict) and c.get("connected") is not False else ""
        if engine and engine not in connected:
            connected[engine] = {"id": engine, "label": label(engine), "kind": kind(engine)}
    if not connected and not sent:
        return None
    sent = sent if isinstance(sent, dict) else {}
    off = sent.get("floating_widgets") is False or sent.get("widgets") is False
    return {"connected": list(connected.values()), "widgets": not off}


class VoiceResolveRequest(BaseModel):
    """A command and the client's world map (computer-map.1, L0 and L1 when it has it)."""

    command: str = Field(min_length=1, max_length=voice_computer.MAX_GOAL)
    map: dict = Field(default_factory=dict)

    @field_validator("map")
    @classmethod
    def _bounded(cls, value: dict) -> dict:
        if len(json.dumps(value, default=str)) > 240_000:
            raise ValueError("map is at most 240 KB")
        return value


@router.post("/resolve", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_resolve(
    body: VoiceResolveRequest, request: Request, scope: TenantScope = Depends(get_tenant_scope),
) -> dict:
    """What a command brings up (desktop, app, window, tab, pane, section) and the GO-TO calls to get there
    (``voice_computer.resolve``): the map's names first, one choice from the person's decisions model when they
    don't settle it. ``{contract, target, calls, by, alternatives, model, ms}``. Gated as ``_loop_gate``."""
    await _loop_gate(request, scope)
    target, _ = voice_computer.resolve_rules(body.command, voice_computer.Map.of(body.map))
    access = None
    if target is None:
        access = await tool_router.access_for(scope, bearer=mindshub_credential(request), org_bearer=caller_bearer(request))
    return (await voice_computer.resolve(body.command, body.map, access=access)).as_response()


class VoiceVisionRequest(BaseModel):
    """A window region's screenshot (a data URL, ``image_size`` its pixels), where it is on screen (``region``, screen
    points), the request, and the elements already labelled there."""

    request: str = Field(min_length=1, max_length=2_000)
    window: str = Field(default="", max_length=40)
    region: list[float] = Field(min_length=4, max_length=4)
    image: str = Field(min_length=1, max_length=8_000_000)
    image_size: list[float] = Field(min_length=2, max_length=2)
    elements: list[dict] = Field(default_factory=list, max_length=voice_computer.MAX_ELEMENTS)

    @field_validator("region", "image_size")
    @classmethod
    def _positive(cls, value: list[float]) -> list[float]:
        if any(v <= 0 for v in value[-2:]):
            raise ValueError("sizes are positive")
        return value


@router.post("/vision", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def voice_vision(
    body: VoiceVisionRequest, request: Request, response: Response, scope: TenantScope = Depends(get_tenant_scope),
) -> dict:
    """Labels for what the accessibility tree misses in a window region, from the person's planning model reading
    its screenshot (``voice_computer.vision``): ``{contract, merge: {window, elements[source: vision]}, model, ms}``,
    or ``merge: null`` with ``reason``. Gated as ``_loop_gate``, as every model call is under ZDR."""
    await _loop_gate(request, scope)
    planning = _Planning(scope)
    try:
        llm = await planning()
        if llm is None:
            return voice_computer.Seen(window=body.window, reason="no_planning_model").as_response()
        done = await voice_computer.vision(request=body.request, window=body.window, region=body.region, image=body.image,
                                           image_size=body.image_size, elements=body.elements, llm=llm)
    finally:
        await planning.close()
    response.headers["X-Voice-Vision-Ms"] = str(done.ms)
    return done.as_response()


class VoiceAntonEpoch(BaseModel):
    """The voice call's word to Anton's desktop tool (ENG-5836): the epoch it
    is in now, and whether the person said stop (every Anton request, or one
    group's: ``anton:<conversation id>``)."""

    epoch: int | None = Field(default=None, ge=0)
    stop: bool = False
    group_id: str | None = Field(default=None, max_length=200)


@router.post(
    "/anton/epoch",
    dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))],
)
async def voice_anton_epoch(body: VoiceAntonEpoch, scope: TenantScope = Depends(get_tenant_scope)) -> dict:
    """A voice stop or a new epoch reaches Anton's pending desktop requests
    (``voice_desktop.stop``): each matching do, tell or show answers
    ``stopped`` at once, and the bridge is told to drop them. No read before
    it, so it answers in milliseconds: ``{ok, epoch, cancelled, ms}``. 404
    with ``voice_anton_desktop_tool`` off or off the desktop."""
    from cowork.services import computer, voice_desktop

    if not voice_desktop.enabled() or not computer.on_desktop():
        raise HTTPException(status_code=404, detail="Not Found")
    done = voice_desktop.stop(voice_desktop.owner_of(scope), epoch=body.epoch, stop_all=body.stop, group=body.group_id)
    return {"ok": True, **done}


class VoiceConsultOutcome(BaseModel):
    """The client's word that a consult's fix worked, or didn't."""

    id: str = Field(min_length=1, max_length=64)
    worked: bool


@router.post(
    "/consult/outcome", status_code=204, dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))],
)
async def voice_consult_outcome(
    body: VoiceConsultOutcome, request: Request, scope: TenantScope = Depends(get_tenant_scope)
) -> Response:
    """A consult whose fix worked is a lesson candidate: the decisions model
    says save or skip and the LLM words it, in the background
    (``voice_memory.consider_lesson``). Always 204."""
    action = voice_consult.outcome_action(scope, body.id)
    if body.worked and action is not None:
        bearer = mindshub_credential(request)
        access = await tool_router.access_for(scope, bearer=bearer, org_bearer=caller_bearer(request))
        if access.target is not None:
            voice_memory.learn_from(scope, access, action, voice_operator.lesson_writer(bearer))
    return Response(status_code=204)
