"""Responses API endpoints (OpenAI-compatible Responses API).

Streaming turns run **detached**: POST /responses starts a background
producer (see handlers.responses + cowork.streaming) that writes to a
per-turn buffer; the response tails that buffer. By default, closing the
connection does NOT stop the run — the client reconnects via GET
/responses/tail with a `from_seq` cursor and resumes from where it left off.
An originating POST with cancel_on_disconnect=true owns its run and cancels
that instance on transport loss. Tail readers never own the run. Explicit
POST /responses/cancel remains available with an optional run-instance guard.
"""
import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Annotated, NamedTuple
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints
from redis.exceptions import RedisError
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response as HTTPResponse

from cowork.agent_warmup import wait_for_request_agent_runtime
from cowork.api.v1.permissions import AuthenticatedInOrgMode, OpenByDesign, WindowProof, require
from cowork.common.logger import setup_logging
from cowork.common.settings.app_settings import TurnQueueSettings
from cowork.common.ui_locale import UI_LOCALE_HEADER, normalize_ui_locale
from cowork.db.personal_resources import PersonalResource
from cowork.db.scoped import (
    MissingTenantScopeError,
    TenantScope,
    get_tenant_scope,
    scope_from_principal,
)
from cowork.factory.cloud import FactoryCaller
from cowork.factory.contract import FACTORY_TRAY_ANTON_RESPONSE_PATH, FACTORY_TRAY_ATTEMPT_HEADER
from cowork.factory.input_contracts import TrayInput
from cowork.handlers.addon_route import (
    budget_deadline,
    clean_local_key,
    queued,
    rate_limit_refusal,
    route_addon,
    route_remote_addon,
    turn_response_ids,
    valid_text,
)
from cowork.principal import Principal, caller_bearer, get_principal
from cowork.schemas.responses import ResponsesRequest
from cowork.streaming import RunHandle, TurnInProgress, registry
from cowork.streaming.addons import MAX_ADDON_CHARS, addons
from cowork.streaming.answers import AnswerPayload, SubmitResult, broker
from cowork.streaming.backend import get_backend
from cowork.streaming.cancellation import cancel_disconnected_run, cancel_run, request_cancel
from cowork.streaming.disconnect import DisconnectStreamingResponse, DisconnectWatch
from cowork.streaming.buffer import RedisStreamBuffer
from cowork.streaming.registry import claim_held_refusal
from cowork.streaming.sse import sse_from_buffer
from cowork.streaming.turn_claim import REDIS_CALL_SECONDS, TurnClaimUnavailable, live_holder
from cowork.streaming.turn_index import TurnIndexEntry, TurnOwner, get_turn, list_turns
from cowork.streaming.turn_observers import ANSWER_SOURCE_HEADER, ANSWER_SOURCE_INBOX, AnswerNote, note_answer
from cowork.turnqueue.addons import RemoteWithdrawResult, remote_addons_ready, withdraw_remote_addon
from cowork.turnqueue.answers import RemoteAnswerResult, submit_remote_answer
from cowork.turnqueue.host_cards import submit_card_answer
from cowork.turnqueue.auth_keys import extend_turn_key
from cowork.turnqueue.redis_client import (
    STALLED_CANCEL_REASON,
    get_redis,
)


logger = setup_logging()

# Declared per route, not on the router: options_handler below has to be
# genuinely open, and a route-level dependency is ADDED to its router's rather
# than substituted for it — a router-level AuthenticatedInOrgMode would still
# run on a bare OPTIONS that reaches this route and 401 it. Every route that carries
# AuthenticatedInOrgMode below already fails closed on its own too
# (_require_streaming_scope in this module raises MissingTenantScopeError ->
# 401 exactly like ScopedSession, and POST / scopes its own sessions
# inside ResponsesHandler); declaring it makes that visible to the route
# walker instead of only to someone reading those checks.
router = APIRouter()
TenantScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]


def _require_streaming_scope(scope: TenantScope) -> None:
    """Fail closed BEFORE any registry access.

    Where conversations are partitioned (org mode, or a personal scope that
    keeps them per person) a caller with no org in scope gets 401 — exactly
    like every ScopedSession-backed endpoint. Checked up front, independent of
    whether the target turn exists, so an empty list or an unknown
    conversation_id can't mask the missing-identity case behind a 200/404.
    """
    if scope.partitioned_for(PersonalResource.CONVERSATIONS) and scope.org_id is None:
        raise MissingTenantScopeError("streaming access requires an org in scope")


def _authorized_handle(
    handle: RunHandle | None, scope: TenantScope
) -> RunHandle | None:
    """The run handle the caller is allowed to touch, or None.

    A conversation_id is not an authorization token — the registry is keyed by
    it and would otherwise hand any authenticated caller another org's live
    turn. Where conversations are shared (local mode, the operator view, or a
    personal scope that keeps them shared) it never filters. Where they are
    partitioned, a handle owned by a different org/partition or user reads as
    absent, never 403 (no existence leak). Assumes the scope was already
    validated by _require_streaming_scope.
    """
    if handle is None:
        return None
    owner = TurnOwner(org_id=handle.org_id, user_id=handle.user_id)
    return handle if _owner_matches(owner, scope) else None


def _owner_matches(owner: TurnOwner, scope: TenantScope) -> bool:
    """Whether the caller may touch a turn ``owner`` started.

    Turns are personal — a conversation belongs to its creator — so wherever
    conversations are partitioned BOTH the org (or person's partition) and the
    owning user must match. Matching the org alone let any member tail/cancel/
    answer a teammate's live turn and read its prompts and output (staging
    audit P0). Local mode never filters (single user), and neither does a
    personal scope that keeps conversations shared, nor the operator view of a
    trusted-identity deployment (LOCAL_SCOPE). Shared by the local-handle check
    and the Redis turn index so the two can't disagree.
    """
    if not scope.partitioned_for(PersonalResource.CONVERSATIONS):
        return True   # today's single-user behavior
    return owner.org_id == scope.org_id and owner.user_id == scope.user_id


class SharedTurn(NamedTuple):
    """A turn read from Redis, and whether it is still going.

    ``in_flight`` is not simply ``not buffer.is_closed``: an empty stream reads
    as closed, which is right for a truncated conversation and wrong for a turn
    enqueued moments ago.
    """

    index: TurnIndexEntry
    buffer: RedisStreamBuffer
    in_flight: bool


async def _shared_turn(
    conversation_id: str | None, scope: TenantScope
) -> SharedTurn | None:
    """The conversation's current turn read from Redis, or None.

    Used when this replica has no local handle, which on the Redis backend
    means only that some other replica started the turn. There is nothing to
    route: the buffer is readable from here. Returns None for an unknown
    conversation and for one owned by another org, so a foreign id is
    indistinguishable from a missing one.
    """
    if not conversation_id or get_backend() != "redis":
        return None
    turn = await get_turn(conversation_id)
    if turn is None or not _owner_matches(turn.owner, scope):
        return None
    buf = RedisStreamBuffer(conversation_id=conversation_id, turn_id=turn.turn_id)
    await buf.refresh()
    # Admission publishes the index before starting the producer. Until the
    # grace period is up, an empty stream means "not started yet" rather than
    # "over" (a remote worker may still be starting).
    starting = buf.latest_seq == 0 and _just_started(turn)
    return SharedTurn(index=turn, buffer=buf, in_flight=(not buf.is_closed) or starting)


def _just_started(turn: TurnIndexEntry) -> bool:
    """Whether the turn was recorded too recently for an empty stream to mean
    anything. Enqueue to first record covers pod startup, so this is generous."""
    return (time.time() - (turn.started_at or 0)) < TURN_START_GRACE_SECONDS


# Enqueue to first record: the controller has to lock the conversation, find or
# create a pod (up to two minutes), and get the first event out of it.
TURN_START_GRACE_SECONDS = 180


async def _request_cancel(correlation_id: str, *, stalled: bool = False) -> None:
    """Ask whoever is running this turn to stop.

    The controller checks this key while it streams. Writing it rather than
    messaging a replica is what makes cancel work regardless of which replica
    the request landed on.

    The cause goes in the same transaction as the flag: a stall sets it, any
    other cancel clears it. scratchpad-controller's ``_clear_cancel`` deletes
    the flag right after it publishes the cancelled reply, so the replica that
    owns the turn reads the cause, not the flag, when that reply arrives. One
    transaction means the latest cancel decides: a failed write leaves no
    stray cause behind, and a Stop after a stall saves as a Stop.
    """
    await request_cancel(
        correlation_id, reason=STALLED_CANCEL_REASON if stalled else None, client=get_redis(),
    )


# no-store (not just no-cache): a chat stream can carry secrets the model
# echoed (e.g. a raw API key embedded in generated scratchpad code), so it
# must never be written to a client's on-disk HTTP cache. See ENG-462.
_SSE_HEADERS = {
    "Cache-Control": "no-store",
    "Connection": "keep-alive",
    "Access-Control-Allow-Origin": "*",
}


# OpenByDesign, standalone reason: hardcoded CORS-preflight response, no
# identity or data involved.
@router.options("/", dependencies=[Depends(require(OpenByDesign))])
async def options_handler():
    return JSONResponse(
        content={"message": "OK"},
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "*",
            "Access-Control-Allow-Headers": "*",
        },
    )


def _conversation_key(*, conversation: str | None) -> str | None:
    """The registry's key for the conversation a request names; None for a
    request that starts a new conversation, whose id is no UUID or missing."""
    if not conversation:
        return None
    try:
        return str(UUID(conversation))
    except ValueError:
        return None  # not a conversation id: handle() starts a new conversation


async def _refuse_while_answering(*, conversation: str | None, scope: TenantScope) -> None:
    """Refuse a question into a conversation whose turn is still answering.

    Runs before any database read and before the routing gate, so the refusal
    costs no more than two Redis reads, the claim and its stream's last
    record, and a third, the turn index entry, where conversations are
    partitioned. RunRegistry.start repeats the check under its lock for a
    request that gets past this one while the running turn is still in its
    own gate. Where conversations are partitioned only the caller's own turn
    counts, so the refusal never reveals someone else's.

    On the Redis backend a turn another replica runs counts too, read from the
    conversation's turn claim (turn_claim.live_holder). Its owner comes from
    the turn index entry its run wrote, so where conversations are partitioned
    a claim whose entry does not name that run yet is left to start(). So is
    a claim this process's own last turn still holds after its task ended,
    which start() releases. Raises TurnClaimUnavailable when Redis cannot
    answer.
    """
    conversation_id = _conversation_key(conversation=conversation)
    if conversation_id is None:
        return
    _require_streaming_scope(scope)
    local = registry.get(conversation_id)
    handle = _authorized_handle(local, scope)
    if handle is not None and handle.is_answering:
        raise TurnInProgress(conversation_id=conversation_id, turn_id=handle.turn_id)
    if get_backend() != "redis":
        return
    holder = await live_holder(conversation_id=conversation_id)
    if holder is None or (local is not None and local.run_id == holder.run_id and not local.is_running):
        return
    if scope.partitioned_for(PersonalResource.CONVERSATIONS):
        try:
            async with asyncio.timeout(REDIS_CALL_SECONDS):
                turn = await get_turn(conversation_id)
        except Exception as exc:
            raise TurnClaimUnavailable(conversation_id=conversation_id) from exc
        if turn is None or turn.run_id != holder.run_id or not _owner_matches(turn.owner, scope):
            return
    raise claim_held_refusal(conversation_id=conversation_id, holder=holder)


@router.post("/", dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))])
async def responses(
    responses_request: ResponsesRequest,
    request: Request,
    principal: Principal | None = Depends(get_principal),
):
    return await _respond(responses_request, request, principal)


@router.get(FACTORY_TRAY_ANTON_RESPONSE_PATH.removeprefix("/api/v1/responses"),
            dependencies=[Depends(require(FactoryCaller)), Depends(require(WindowProof))])
async def factory_tray_ready(send_id: str, request: Request, scope: TenantScopeDep):
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.factory.start_routes import start_owner
    from cowork.factory.tray_anton import AntonTrayBusy, AntonTrayChanged, ready_conversation

    owner = start_owner(request=request)
    try:
        conversation = await asyncio.to_thread(ready_conversation, db_uri=get_app_settings().database.uri,
                                               owner=owner, send_id=send_id, attempt_id=request.headers.get(FACTORY_TRAY_ATTEMPT_HEADER, ""))
    except AntonTrayChanged:
        raise HTTPException(status_code=409, detail="tray_handoff_changed") from None
    except AntonTrayBusy:
        return {"ready": False}
    try:
        await _refuse_while_answering(conversation=conversation, scope=scope)
    except TurnInProgress:
        return {"ready": False}
    return {"ready": True}


@router.post(FACTORY_TRAY_ANTON_RESPONSE_PATH.removeprefix("/api/v1/responses"),
             dependencies=[Depends(require(FactoryCaller)), Depends(require(WindowProof))])
async def factory_tray_response(responses_request: ResponsesRequest, request: Request,
                                principal: Principal | None = Depends(get_principal)):
    """Submit the explicit Library handoff through the private conversation's ordinary turn machinery."""
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.factory.start_routes import start_owner
    from cowork.factory.tray_anton import AntonTrayAdmission, AntonTrayBusy, AntonTrayChanged

    owner = start_owner(request=request)
    attempt_id = request.headers.get(FACTORY_TRAY_ATTEMPT_HEADER)
    key = TrayInput.from_text(text=responses_request.input, attempt_id=attempt_id) if isinstance(responses_request.input, str) else None
    conversation = _conversation_key(conversation=responses_request.conversation)
    if (not attempt_id or key is None or conversation is None or responses_request.project_id is None
            or not responses_request.stream or responses_request.harness != "anton" or responses_request.cancel_on_disconnect):
        raise HTTPException(status_code=422, detail="invalid_tray_handoff")
    admission = AntonTrayAdmission(db_uri=get_app_settings().database.uri, owner=owner, key=key, attempt_id=attempt_id,
                                   session_id=conversation, project_id=str(responses_request.project_id))
    try:
        await asyncio.to_thread(admission.claim)
    except AntonTrayBusy:
        raise TurnInProgress(conversation_id=admission.session_id, turn_id=None) from None
    except AntonTrayChanged:
        raise HTTPException(status_code=409, detail="tray_handoff_changed") from None
    try:
        async def confirm():
            try:
                await asyncio.to_thread(admission.confirm)
            except AntonTrayBusy:
                raise TurnInProgress(conversation_id=admission.session_id, turn_id=None) from None
            except AntonTrayChanged:
                raise HTTPException(status_code=409, detail="tray_handoff_changed") from None

        return await _respond(responses_request, request, principal, tray_input=key, before_start=confirm)
    except TurnInProgress:
        await asyncio.to_thread(admission.release, busy=True)
        raise
    except BaseException:
        await asyncio.shield(asyncio.to_thread(admission.release, busy=False))
        raise


async def _respond(responses_request: ResponsesRequest, request: Request, principal: Principal | None, *,
                   tray_input: TrayInput | None = None, before_start: Callable[[], Awaitable[None]] | None = None):
    # No request session: the handler runs its reads as short units, so no
    # connection stays checked out for the stream this returns.
    await _refuse_while_answering(
        conversation=responses_request.conversation, scope=scope_from_principal(principal)
    )
    # From the check until its turn has started, or the request ended without
    # one, the send is pending: a turn the sidecar starts in the same chat, a
    # Factory Stop's wrap-up, goes after it rather than refusing it
    # (RunRegistry.pending_start).
    with registry.pending_start(conversation_id=_conversation_key(conversation=responses_request.conversation)):
        await wait_for_request_agent_runtime(request)
        from cowork.handlers.responses import ResponsesHandler

        handler = ResponsesHandler(
            principal=principal,
            mindshub_bearer=caller_bearer(request),
            # The app's language (ENG-4149): the agent replies in it when the
            # user's own message does not say which language to use. The app's
            # own header, never Accept-Language, which every browser sends.
            ui_locale=normalize_ui_locale(request.headers.get(UI_LOCALE_HEADER)),
        )
        if tray_input is not None:
            handler.before_start = before_start
            handler.tray_input = tray_input
            handler.adopt_missing_conversation = False
        if responses_request.cancel_on_disconnect:
            watch = DisconnectWatch(request.receive)
            try:
                result = await watch.prepare(handler.handle(responses_request))
            except ClientDisconnect:
                await watch.close()
                await cancel_disconnected_run(handler.last_run_handle)
                return HTTPResponse(status_code=204)
            except BaseException:
                await watch.close()
                raise
            handle = handler.last_run_handle
            return DisconnectStreamingResponse(
                result, watch=watch,
                on_disconnect=lambda: cancel_disconnected_run(handle),
                media_type="text/event-stream", headers=_SSE_HEADERS,
            )
        result = await handler.handle(responses_request)
        if responses_request.stream:
            # `result` is sse_from_buffer(buffer, 0); the producer is already
            # running detached in the registry.
            return StreamingResponse(result, media_type="text/event-stream", headers=_SSE_HEADERS)
        return result


@router.get("/in-flight-list", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def in_flight_list(scope: TenantScopeDep):
    """Conversations with a turn running. The renderer uses it to sync stream
    state across clients/boots. Scoped to the caller's org so it can't
    enumerate another org's live conversation ids.

    Local handles first, then the Redis index for turns other replicas
    started. On the file backend the index is empty and this is the old
    in-memory lookup.
    """
    _require_streaming_scope(scope)
    out = [
        {"conversation_id": h.conversation_id, "turn_id": h.turn_id, "latest_seq": h.buffer.latest_seq}
        for h in registry.in_flight()
        if _authorized_handle(h, scope) is not None
    ]
    if get_backend() == "redis":
        seen = {row["conversation_id"] for row in out}
        for cid, turn in await list_turns():
            if cid in seen or not _owner_matches(turn.owner, scope):
                continue
            buf = RedisStreamBuffer(conversation_id=cid, turn_id=turn.turn_id)
            await buf.refresh()
            if buf.is_closed:
                continue   # finished; only the replay buffer is left
            out.append({
                "conversation_id": cid,
                "turn_id": turn.turn_id,
                "latest_seq": buf.latest_seq,
            })
    return {"in_flight": out}


@router.get("/in-flight", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def in_flight(scope: TenantScopeDep, conversation_id: str | None = None):
    """Probe so the renderer can decide whether to open a /tail on mount.

    `latest_seq` is the count of records so far; pass `from_seq=0` to
    replay the whole turn on first reconnect, or the last-rendered seq to
    resume without re-rendering.
    """
    _require_streaming_scope(scope)
    handle = registry.get(conversation_id) if conversation_id else None
    handle = _authorized_handle(handle, scope)
    if handle is None:
        found = await _shared_turn(conversation_id, scope)
        if found is None:
            return {"in_flight": False, "has_buffer": False, "latest_seq": 0, "turn_id": None}
        # Liveness comes from the buffer's terminal record, not from a process:
        # the replica running this turn may not be the one answering.
        return {
            "in_flight": found.in_flight,
            "has_buffer": True,
            "latest_seq": found.buffer.latest_seq,
            "turn_id": found.index.turn_id,
        }
    return {
        "in_flight": handle.is_running,
        "has_buffer": True,
        "latest_seq": handle.buffer.latest_seq,
        "turn_id": handle.turn_id,
    }


class CancelRequest(BaseModel):
    conversation_id: str
    expected_run_id: UUID | None = None
    # "stalled" saves the turn as a stall rather than a Stop. "client_gone"
    # retains the disconnect cause alongside a remote cancellation request.
    # Free text keeps newer clients compatible: unknown reasons act as Stop.
    reason: str | None = None


@router.post("/cancel", dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))])
async def cancel_response(req: CancelRequest, scope: TenantScopeDep):
    """Halt the in-flight producer (Stop button), optionally matching one run.

    Fetch-abort / tab-close otherwise cancels only an originating streaming
    POST that opted in with cancel_on_disconnect=true.

    404 when no turn the caller may touch is registered — same shape as /tail,
    so a foreign-org id is indistinguishable from an unknown one (no existence
    leak) and can never cancel another org's run. The client treats 404 as
    "already done."

    On the remote backend the work is in a scratchpad pod, so cancelling the
    local producer only stops our tail: the pod would run to completion,
    spending tokens, with nobody listening. The flag is what reaches it, and
    because it is a Redis key rather than a message, it works whichever replica
    this request landed on.
    """
    _require_streaming_scope(scope)
    stalled = req.reason == STALLED_CANCEL_REASON
    handle = _authorized_handle(registry.get(req.conversation_id), scope)
    if req.expected_run_id is not None:
        expected = str(req.expected_run_id)
        if handle is not None and handle.run_id == expected:
            cancelled = await cancel_run(handle, reason=req.reason)
            return {"cancelled": cancelled, "conversation_id": req.conversation_id}
        found = await _shared_turn(req.conversation_id, scope)
        if found is None or found.index.run_id != expected:
            return JSONResponse(status_code=404, content={"status": "not_found"})
        if not found.in_flight or found.buffer.is_finishing:
            return {"cancelled": False, "conversation_id": req.conversation_id}
        await request_cancel(found.index.correlation_id, reason=req.reason, client=get_redis())
        return {"cancelled": True, "conversation_id": req.conversation_id}
    if handle is not None and get_backend() == "redis":
        turn = await get_turn(req.conversation_id)
        if turn is not None and turn.correlation_id != handle.lifecycle.identity.correlation_id:
            # RunRegistry retains finished handles for replay. A successor may
            # run on another replica; _shared_turn below authorizes its owner.
            handle = None
    if handle is not None:
        if get_backend() == "redis" or handle.lifecycle.identity.remote:
            await _request_cancel(handle.lifecycle.identity.correlation_id, stalled=stalled)
        # Before the cancel, so the producer's CancelledError handler cannot
        # miss it (see TurnLifecycle). Assigned, not only set: the latest
        # cancel decides, so a Stop after a stall cancel that the turn
        # swallowed (a running cell) saves as a Stop.
        handle.lifecycle.stalled = stalled
        cancelled = await handle.cancel()
        return {"cancelled": cancelled, "conversation_id": req.conversation_id}

    found = await _shared_turn(req.conversation_id, scope)
    if found is None or not found.in_flight:
        return JSONResponse(status_code=404, content={"status": "not_found"})
    await _request_cancel(found.index.correlation_id, stalled=stalled)
    return {"cancelled": True, "conversation_id": req.conversation_id}


# Bounds on the answer body. Not a security boundary — one server process per
# user, and the payload is the user answering their own agent — but the values
# subset check is set-based, so an unbounded list would be built and hashed
# before anything rejected it. Sized so no legitimate GUI answer can hit them:
# anton caps a choice question at MAX_OPTIONS=10 options and the broker now
# rejects duplicates, so a well-formed `values` is at most 10 entries;
# _MAX_VALUE_LENGTH clears any plausible option value (they are model-authored
# short tokens); _MAX_TEXT_LENGTH is well past what someone types into a
# free-form answer box. Exceeding these is a 422 from Pydantic rather than one
# of the spec's 400 statuses: a malformed request, not a rejected answer.
_MAX_VALUES = 64
_MAX_VALUE_LENGTH = 512
_MAX_TEXT_LENGTH = 8192


class AnswerRequest(BaseModel):
    conversation_id: str
    question_id: str
    values: list[Annotated[str, StringConstraints(max_length=_MAX_VALUE_LENGTH)]] | None = (
        Field(default=None, max_length=_MAX_VALUES)
    )
    text: str | None = Field(default=None, max_length=_MAX_TEXT_LENGTH)
    skipped: bool | None = None


# Response per answer outcome, shared by the in-process broker (SubmitResult)
# and the remote pod path (RemoteAnswerResult); both enums use these values.
_ANSWER_RESPONSES: dict[str, tuple[int, dict]] = {
    "not_found": (404, {"status": "not_found"}),
    "already_answered": (409, {"accepted": False, "status": "already_answered"}),
    "invalid_option": (400, {"status": "invalid_option"}),
    "too_large": (400, {"status": "answer_too_large"}),
}


def _answer_response(result: SubmitResult | RemoteAnswerResult):
    # Exhaustive on purpose, with a raising default: callers settle
    # authorization before this runs, so the cost of a fall-through is not an
    # access-control hole but a desynchronised UI — a new result member
    # answered as 200 {"accepted": true} while the
    # future stayed unresolved, so the card would render as delivered and the
    # turn would hang to its 300 s timeout. A 500 is the right direction for
    # "the server does not understand its own state".
    value = getattr(result, "value", None)
    if value == "accepted":
        return {"accepted": True}
    if value not in _ANSWER_RESPONSES:
        raise AssertionError(f"unhandled answer result: {result}")
    status_code, content = _ANSWER_RESPONSES[value]
    return JSONResponse(status_code=status_code, content=content)


#: anton asks its time-limit "Keep going / Stop here" question under this id
#: prefix (ChatSession._continue_question), with this value for Keep going. Its
#: step-limit and spend-ceiling questions use plain ``limit:``: those don't
#: lengthen the turn, so their answers go to the pod as given.
_TIME_LIMIT_QUESTION_PREFIX = "limit:time:"
_KEEP_GOING = "continue"
_STOP_HERE = "stop"


def _keeps_going_past_a_limit(question_id: str, values: list[str]) -> bool:
    return question_id.startswith(_TIME_LIMIT_QUESTION_PREFIX) and values == [_KEEP_GOING]


# Between the two tries of a key extension, so one blip in auth doesn't turn
# the user's Keep going into Stop here.
_KEY_EXTENSION_RETRY_PAUSE_SECONDS = 1.0


async def _extend_turn_key_window(correlation_id: str) -> bool:
    """Give a time-limited turn's key one more window before its "Keep going"
    reaches the pod. False when auth refused twice, or couldn't be reached.

    auth bounds each window, and clamps the last one to the key's lifetime,
    which covers the turn's whole time budget. Asked before the answer is
    delivered, so a duplicate answer the pod rejects extends the key to the
    same window again, which is harmless. True with no time limit: there is
    nothing to extend.
    """
    settings = TurnQueueSettings()
    if settings.time_limit_seconds <= 0:
        return True
    for attempt in range(2):
        if attempt:
            await asyncio.sleep(_KEY_EXTENSION_RETRY_PAUSE_SECONDS)
        if await extend_turn_key(
            instance_id=correlation_id, ttl_seconds=settings.turn_key_lifetime_seconds, settings=settings,
        ):
            # The decisions proxy knows the key as long as auth does.
            from cowork.services import decisions_proxy
            from cowork.turnqueue.redis_client import get_redis

            await decisions_proxy.extend(
                get_redis(), correlation_id=correlation_id, ttl_seconds=settings.turn_key_lifetime_seconds,
            )
            return True
    logger.error(
        "turn key extension failed twice; answering Stop here instead of Keep going: correlation_id=%s",
        correlation_id,
    )
    return False


@router.post("/answer", dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))])
async def answer_question(
    req: AnswerRequest,
    scope: TenantScopeDep,
    answer_source: str | None = Header(default=None, alias=ANSWER_SOURCE_HEADER),
):
    """Deliver the user's answer to a question a turn is blocked on.

    404 mirrors /cancel: no run the caller may touch, or no such pending
    question. 409 means the question takes no answer any more: somebody
    already answered (a second tab, a double click), its wait timed out, or
    anton closed it. The client's source of truth for what was chosen is the
    response.ask_user_answered event, not its own click.

    ``X-Cowork-Answer-Source: inbox`` says the person answered from the
    Inbox or the work item's page; anything else records the agent's tab.
    An accepted in-process answer goes to the answer hooks
    (turn_observers.note_answer) with the typed text's length, never the text.

    On the remote backend the question lives in a pod: the answer is queued
    in Redis for the turn's controller and the status is the pod's own
    verdict (turnqueue/answers.py).
    """
    _require_streaming_scope(scope)
    from cowork.services.content_safety import check_content
    await check_content("\n".join([req.text or "", *(req.values or [])]), purpose="input", scope=scope)
    # Keyed off the backend setting rather than local-registry presence (the
    # way /cancel and /tail check first): on the replica that owns this turn a
    # registry handle exists, but the broker it would submit to never holds a
    # pod's question — the pod is the source of truth on the remote backend —
    # so a registry-first check here would 404 on the very replica that could
    # otherwise serve the request. Remote mode also requires
    # COWORK_STREAM_BACKEND=redis: _shared_turn (used below) returns None on
    # any other stream backend, so a misconfigured deployment 404s instead of
    # silently falling through to the in-process broker.
    remote = TurnQueueSettings().is_remote
    correlation_id = None
    if remote:
        found = await _shared_turn(req.conversation_id, scope)
        if found is None or not found.in_flight:
            return JSONResponse(status_code=404, content={"status": "not_found"})
        correlation_id = found.index.correlation_id
    else:
        handle = _authorized_handle(registry.get(req.conversation_id), scope)
        if handle is None:
            return JSONResponse(status_code=404, content={"status": "not_found"})

    values = [v for v in (req.values or []) if v]
    text = (req.text or "").strip()
    skipped = bool(req.skipped)
    if skipped and (values or text):
        return JSONResponse(status_code=400, content={"status": "ambiguous_answer"})
    if not (values or text or skipped):
        return JSONResponse(status_code=400, content={"status": "empty_answer"})

    payload = AnswerPayload(values=tuple(values), text=text, skipped=skipped)

    if remote:
        if _keeps_going_past_a_limit(req.question_id, values) and not await _extend_turn_key_window(correlation_id):
            # Keep going on a key that won't last ends the turn on a model
            # 401 later; Stop here ends it now, with the time-limit summary.
            payload = payload.model_copy(update={"values": (_STOP_HERE,)})
        # The pod's wire shape names only what the person gave.
        wire = payload.model_dump(mode="json", exclude_defaults=True)
        # A card this server asked for one of its own tools is answered here;
        # the pod never heard of the question.
        card_result = await submit_card_answer(
            correlation_id=correlation_id, question_id=req.question_id, payload=wire,
        )
        if card_result is not None:
            return _answer_response(card_result)
        remote_result = await submit_remote_answer(
            conversation_id=req.conversation_id,
            correlation_id=correlation_id,
            question_id=req.question_id,
            payload=wire,
        )
        return _answer_response(remote_result)

    result = broker.submit(req.conversation_id, req.question_id, payload)
    if result is SubmitResult.ACCEPTED:
        # No await since the submit: the elicitor resumes on a later loop
        # pass, so the note lands before its response.ask_user_answered frame.
        note_answer(note=AnswerNote(
            conversation_id=req.conversation_id,
            question_id=req.question_id,
            answered_in="inbox" if answer_source == ANSWER_SOURCE_INBOX else "tab",
            answer_chars=len(text) if text else None,
            values=values,
        ))
    return _answer_response(result)


# The request bound (422 past it). A message over MAX_ADDON_CHARS but under
# this is answered queued as too_large, so the app keeps it as the next task.
_MAX_ADDON_LENGTH = 64 * 1024


class AddonRequest(BaseModel):
    conversation_id: str
    text: str = Field(max_length=_MAX_ADDON_LENGTH)
    # The person picked "Add to current task" themselves: Jev is not asked.
    force: bool = False
    # The running turn's response id as the app saw it (its response.created).
    # When sent and it is not the in-flight turn's, the message is queued as
    # no_turn: it was typed against a turn that is over.
    response_id: str | None = None
    # The app's own id for the message, echoed on every response.addon event
    # for it. Ignored, not refused, unless 1-64 of [A-Za-z0-9_-].
    local_key: str | None = None


@router.post("/addon", dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))])
async def add_to_running_turn(req: AddonRequest, scope: TenantScopeDep, request: Request):
    """A message sent while the conversation's turn runs: add it to that turn
    or tell the app to queue it as the next one (ENG-4194).

    Always 200 for a caller who may touch the turn: {"status": "added",
    "addon_id", "decided_by"} when the running turn took it, else {"status":
    "queued", "reason"} (addon_route.QueuedReason), and the app keeps it in
    its queue as today. 404 is /answer's: no turn the caller may touch. Text
    that is not valid Unicode is refused like any malformed request: bytes
    that are not UTF-8 fail body parsing (400), a lone surrogate escape fails
    request validation (422); the handler answers 400 {"status":
    "invalid_text"} should one ever get past them. The turn's stream
    carries a `response.addon` event for each added message as it is added,
    read by the model, withdrawn, or returned at turn end because the model
    never saw it; each carries the request's `local_key` when it had a valid
    one.

    On the remote backend the turn runs in a pod. Only a pod that said it
    takes messages mid-task (its "ready" step) is offered one; Jev decides
    here, before anything reaches the pod; then the message is queued for the
    pod's stdin on the turn's answer queue and the status is the pod's own
    verdict, waited for up to turnqueue.addons.ADDON_ACK_TIMEOUT_S (and never
    past the request's budget, addon_route.ADDON_BUDGET_S): "added",
    or queued as no_turn when the pod's turn refused it (it is ending) and as
    pod_timeout when no verdict came (a withdraw of it is queued too, so a
    late add can't also run as the next task).
    """
    # Every stage below answers within ADDON_BUDGET_S of here (the app waits
    # 10 s): out of time, it answers queued with that stage's reason.
    deadline = budget_deadline()
    _require_streaming_scope(scope)
    settings = TurnQueueSettings()
    remote = settings.is_remote
    if remote:
        found = await _shared_turn(req.conversation_id, scope)
        if found is None:
            return JSONResponse(status_code=404, content={"status": "not_found"})
    else:
        handle = _authorized_handle(registry.get(req.conversation_id), scope)
        if handle is None:
            return JSONResponse(status_code=404, content={"status": "not_found"})
    if not valid_text(req.text):
        return JSONResponse(status_code=400, content={"status": "invalid_text"})
    text = req.text.strip()
    from cowork.services.content_safety import check_content
    await check_content(text, purpose="input", scope=scope)
    if not text:
        return queued("empty")
    if not settings.addon_routing_enabled:
        return queued("disabled")
    if len(text) > MAX_ADDON_CHARS:
        return queued("too_large")
    if not (found.in_flight if remote else handle.is_answering):
        return queued("no_turn")
    if req.response_id is not None:
        try:
            response_ids = await turn_response_ids(found.buffer if remote else handle.buffer)
        except RedisError:
            logger.warning("[addon] could not read the turn's response id", exc_info=True)
            return queued("redis_error")
        # Only a turn whose own response id is known, and differs, is refused:
        # a buffer whose response.created this scan did not reach (the first
        # take's frames come first) says nothing about which turn it is.
        if response_ids and req.response_id not in response_ids:
            return queued("no_turn")
    if remote:
        # Before Jev or a minted key: a pod whose anton can't take the
        # message would only refuse it after both.
        try:
            ready = await remote_addons_ready(found.index.correlation_id)
        except RedisError:
            logger.warning("[addon] could not read the turn's support marker", exc_info=True)
            return queued("redis_error")
        if not ready:
            return queued("not_supported")
    else:
        channel = addons.get(req.conversation_id)
        if channel is None:
            # The turn runs an anton that can't take messages mid-turn, or is
            # not an agent turn.
            return queued("not_supported")
    refusal = await rate_limit_refusal(scope, remote=remote)
    if refusal is not None:
        return refusal
    local_key = clean_local_key(req.local_key)
    if remote:
        return await route_remote_addon(
            conversation_id=req.conversation_id,
            correlation_id=found.index.correlation_id,
            text=text,
            force=req.force,
            scope=scope,
            local_key=local_key,
            deadline=deadline,
            queue_settings=settings,
            org_bearer=caller_bearer(request),
        )
    return await route_addon(
        channel=channel, text=text, force=req.force, scope=scope, local_key=local_key, deadline=deadline,
        queue_settings=settings, org_bearer=caller_bearer(request),
    )


class AddonWithdrawRequest(BaseModel):
    conversation_id: str
    addon_id: str


_WITHDRAW_RESPONSES: dict[str, tuple[int, dict]] = {
    "withdrawn": (200, {"status": "withdrawn"}),
    "already_read": (409, {"status": "already_read"}),
    "not_found": (404, {"status": "not_found"}),
    # anton raised: whether the model has it is unknown, so the app leaves
    # the message where it is, as for a pod that did not answer.
    "internal": (503, {"status": "unavailable"}),
}


_REMOTE_WITHDRAW_RESPONSES: dict[RemoteWithdrawResult, tuple[int, dict]] = {
    **{RemoteWithdrawResult(value): response for value, response in _WITHDRAW_RESPONSES.items()
       if value in {result.value for result in RemoteWithdrawResult}},
    RemoteWithdrawResult.UNAVAILABLE: (503, {"status": "unavailable"}),
}


@router.post("/addon/withdraw", dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))])
async def withdraw_addon(req: AddonWithdrawRequest, scope: TenantScopeDep):
    """Take an added message back before the model reads it ("Move to
    queue"). 409 once the model has it; 404 for no turn the caller may touch,
    or an addon that turn does not hold (it ended and returned it).

    On the remote backend the withdraw is queued for the pod like the addon,
    and the status is the pod's verdict. When it does not come in time (or
    Redis fails) the answer is 503 {"status": "unavailable"}: the withdraw
    may still land, so the app should leave the message where it is and let
    the turn's response.addon events settle it.
    """
    _require_streaming_scope(scope)
    if TurnQueueSettings().is_remote:
        found = await _shared_turn(req.conversation_id, scope)
        if found is None or not found.in_flight:
            return JSONResponse(status_code=404, content={"status": "not_found"})
        result = await withdraw_remote_addon(
            conversation_id=req.conversation_id,
            correlation_id=found.index.correlation_id,
            addon_id=req.addon_id,
        )
        status_code, content = _REMOTE_WITHDRAW_RESPONSES[result]
        return JSONResponse(status_code=status_code, content=content)
    handle = _authorized_handle(registry.get(req.conversation_id), scope)
    channel = addons.get(req.conversation_id) if handle is not None else None
    if channel is None:
        return JSONResponse(status_code=404, content={"status": "not_found"})
    status_code, content = _WITHDRAW_RESPONSES[channel.withdraw(req.addon_id)]
    return JSONResponse(status_code=status_code, content=content)


@router.get("/tail", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def tail_response(
    scope: TenantScopeDep,
    conversation_id: str = Query(..., description="Conversation to tail."),
    from_seq: int = Query(0, ge=0, description="Resume from this seq; records with seq >= from_seq are replayed, then live-tail."),
):
    """Reconnect to an in-flight (or just-finished) turn: replay from
    `from_seq` then live-tail to the terminal record. 404 when no buffer is
    registered — the client should fall back to GET /conversations/{id}/items
    for the persisted history."""
    _require_streaming_scope(scope)
    handle = _authorized_handle(registry.get(conversation_id), scope)
    if handle is None:
        # No local handle only means another replica started this turn; its
        # buffer is readable from here.
        found = await _shared_turn(conversation_id, scope)
        if found is None:
            return JSONResponse(status_code=404, content={"status": "not_found"})
        try:
            watching: tuple[str, int] | None = (conversation_id, int(found.index["turn_id"]))
        except (KeyError, TypeError, ValueError):
            watching = None
        return StreamingResponse(
            sse_from_buffer(found.buffer, from_seq, watching=watching),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )
    return StreamingResponse(
        sse_from_buffer(handle.buffer, from_seq, watching=(handle.conversation_id, handle.turn_id)),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )
