"""POST /api/v1/decide: the tool router (ENG-5770, cowork.services.tool_router).

Two forms:

* **By purpose** (``voice_intent``, ``voice_step``): the app sends only the
  ``state``, in that purpose's shape, and the server builds the tools from it
  (``voice_tools.tools_for``), so the voice call's tool lists live only on
  the server. ``tools`` alongside a named purpose is refused (422).
* **With tools**: any other caller sends OpenAI tool schemas itself (and an
  optional free-form ``purpose`` tag for the log, e.g. ``objective_rewrite``).

A ``voice_step`` may send the computer helper's ``/observe`` answer instead of
a prebuilt state: ``{"observe", "objective", "inputs", "last_steps"}``
(ENG-5748 contract). The server ranks and cuts its element table to 25
controls (``voice_tools.candidates_from_observe``) and answers the decided
step's ``/act`` body as ``act`` (``voice_tools.act_request``; a typed input
named, not written). The picture still goes in ``images``.

The answer is OpenAI ``tool_calls`` (each with ``p``) plus ``{ms, model,
fast_path}``. ``fast_path`` true with no calls: nothing was sure enough, and
the app decides. The decisions model is the caller's
(``quick_edit.decisions_to_ask``), asked at this deployment's own inference
with the caller's credential. 403 under ZDR, 409 without a decisions model,
400 for tools (or a purpose's state) the router can't ask about.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator, model_validator

from cowork.api.v1.permissions import AuthenticatedInOrgMode, require
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.principal import caller_bearer, mindshub_credential
from cowork.services import computer, computer_platform, tool_router, voice_operator, voice_tools
from cowork.services.quick_edit import ZDR_ON_REASON

logger = logging.getLogger(__name__)

router = APIRouter()

#: The most state one decision reads, as JSON: a step's 25 controls and last
#: steps are a few kilobytes.
MAX_STATE_CHARS = 32_000
#: A voice_step state that carries the helper's /observe answer: its element
#: table runs to hundreds of items before the server cuts it to 25. Its
#: picture is never read here (it goes in ``images``).
MAX_OBSERVE_STATE_CHARS = 512_000
#: Images (data URLs) one request may carry, and their size in all. Phase 1
#: models take none, so they're dropped (``tool_router.route``); the limits
#: keep the seam bounded until the gateway's per-model limits apply.
MAX_IMAGES = 4
MAX_IMAGE_CHARS = 4 * 1024 * 1024
#: The longest the decisions model is waited on, at most.
MAX_TIMEOUT_S = 5.0


class DecideRequest(BaseModel):
    # Only without a named purpose: a named purpose's tools are built here.
    tools: list[dict[str, Any]] | None = Field(default=None, min_length=1, max_length=tool_router.MAX_TOOLS)
    state: dict[str, Any] | str
    images: list[str] = Field(default_factory=list, max_length=MAX_IMAGES)
    # Default: the purpose's (voice_tools.THRESHOLDS), else the router's.
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    timeout_seconds: float = Field(default=tool_router.DEFAULT_TIMEOUT_S, gt=0.0, le=MAX_TIMEOUT_S)
    # voice_intent or voice_step (the server builds the tools), or any other
    # tag for the log line alongside ``tools``.
    purpose: str = Field(default="", max_length=32, pattern=r"^[a-z0-9_]*$")

    @model_validator(mode="after")
    def _tools_or_a_named_purpose(self) -> "DecideRequest":
        named = self.purpose in voice_tools.PURPOSES
        if named and self.tools is not None:
            raise ValueError(f"purpose {self.purpose} builds its own tools: send only its state")
        if not named and self.tools is None:
            raise ValueError(f"send tools, or a purpose of {sorted(voice_tools.PURPOSES)}")
        return self

    @field_validator("state")
    @classmethod
    def _state_within_bounds(cls, value: dict | str) -> dict | str:
        most = MAX_STATE_CHARS
        if isinstance(value, dict) and isinstance(value.get("observe"), dict):
            # The observe answer's picture, if the client left it in: dropped
            # unread (a step's frame goes in ``images``).
            frame = value["observe"].get("frame")
            if isinstance(frame, dict) and frame.get("jpeg_b64") is not None:
                value = {**value, "observe": {**value["observe"], "frame": {**frame, "jpeg_b64": None}}}
            most = MAX_OBSERVE_STATE_CHARS
        if len(value if isinstance(value, str) else json.dumps(value, default=str)) > most:
            raise ValueError(f"state must be at most {most} characters of JSON")
        return value

    @field_validator("images")
    @classmethod
    def _images_are_data_urls(cls, value: list[str]) -> list[str]:
        if any(not i.startswith("data:image/") or ";base64," not in i for i in value):
            raise ValueError("each image is a data URL: data:image/<type>;base64,...")
        if sum(len(i) for i in value) > MAX_IMAGE_CHARS:
            raise ValueError(f"images must be at most {MAX_IMAGE_CHARS} characters in all")
        return value


# Deprecated (ENG-5836): only desktop apps released before the voice loop call this; mindsdb/cowork-server#1598 deletes it.
@router.post("", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def decide(body: DecideRequest, request: Request, scope: TenantScope = Depends(get_tenant_scope)) -> dict:
    named = body.purpose in voice_tools.PURPOSES
    state, observe = body.state, None
    # The registered helper's computer (ENG-5822): its key names for press_key.
    platform = computer_platform.current()
    try:
        if body.purpose == voice_tools.VOICE_STEP and isinstance(state, dict) and "observe" in state:
            # The helper's /observe answer: the server ranks and cuts its
            # element table, and answers the step's /act body.
            state, observe = voice_tools.observe_step_state(state)
        tools = voice_tools.tools_for(body.purpose, state, platform=platform) if named else body.tools
    except tool_router.ToolSchemaError as exc:
        raise HTTPException(400, detail={"code": "bad_state", "message": str(exc)}) from exc
    bearer = mindshub_credential(request)
    access = await tool_router.access_for(scope, bearer=bearer, org_bearer=caller_bearer(request))
    if access.target is None:
        if access.error == ZDR_ON_REASON:
            raise HTTPException(403, detail={"code": "zdr_restricted", "message": "Decisions are off under zero data retention."})
        raise HTTPException(409, detail={"code": access.error or "no_decisions_model", "message": "No decisions model serves you."})
    model = access.model
    images = body.images
    if (images or body.purpose == voice_tools.VOICE_STEP) and not await computer.screen_allowed(scope):
        # The screen (a step's element table or a picture) is read only with
        # computer control on, its bridge registered and the organization's
        # switch on.
        if body.purpose == voice_tools.VOICE_STEP:
            raise HTTPException(403, detail={"code": "computer_unavailable", "message": "Computer control is off."})
        images = []
    options = voice_tools.router_options(body.purpose, model, tools) if named else {"threshold": tool_router.DEFAULT_THRESHOLD}
    if body.threshold is not None:
        options["threshold"] = body.threshold
    try:
        result = await tool_router.route(
            target=access.target, model=model, tools=tools,
            state=voice_tools.model_state(body.purpose, state) if named else state,
            images=images, timeout_seconds=body.timeout_seconds,
            fill=voice_operator.llm_filler(bearer), purpose=body.purpose, **options,
        )
    except tool_router.ToolSchemaError as exc:
        raise HTTPException(400, detail={"code": "bad_tools", "message": str(exc)}) from exc
    answer = result.as_response()
    if body.purpose == voice_tools.VOICE_STEP:
        try:
            _finish_step_calls(answer)
        except (ValueError, KeyError, TypeError):
            logger.info("decide: a step's tab isn't a listed one", extra={"event": "decide_bad_tab"})
            answer["tool_calls"] = []
            if observe is not None:
                answer["act"] = None
            return answer
        if _reads(answer, state):
            # A reading task ends with what it read: the window's text, read
            # out by the operator's model, for the call to say.
            lines = voice_tools.readable_lines(observe, None if observe is not None else state.get("controls"))
            answer["result"] = await voice_operator.read_out(bearer, state["objective"], lines)
    if observe is not None:
        try:
            answer["act"] = _act(result, observe, platform)
        except (ValueError, KeyError, TypeError):
            # A model-filled id that isn't in the table: not sure, not a 500.
            logger.info("decide: a step's target isn't in the element table", extra={"event": "decide_bad_target"})
            answer["tool_calls"], answer["act"] = [], None
    return answer


def _finish_step_calls(answer: dict) -> None:
    """Each decided step's arguments as the client runs them (switch_tab's ``{window, tab}``)."""
    for call in answer.get("tool_calls") or []:
        fn = call["function"]
        args = voice_tools.finish_call(fn["name"], json.loads(fn["arguments"] or "{}"))
        fn["arguments"] = json.dumps(args)


def _reads(answer: dict, state: dict) -> bool:
    """Whether the decided step ends a reading task: read, or done on an objective that asks for content."""
    names = [c["function"]["name"] for c in answer.get("tool_calls") or []]
    return voice_tools.READ in names or (
        voice_tools.DONE in names and voice_tools.reads_content(str(state.get("objective") or ""))
    )


def _act(result: tool_router.RouterResult, observe: dict, platform: str = computer_platform.DARWIN) -> dict | None:
    """The decided step's ``POST /act`` body for the helper, or None (no
    call, done, ask_person). A typed input is named, not written: the client
    holds its text."""
    for call in result.tool_calls:
        fn = call["function"]
        return voice_tools.act_request(
            fn["name"], json.loads(fn["arguments"] or "{}"), observe=observe, platform=platform,
        )
    return None
