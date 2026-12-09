"""Record each model call a Factory-started Codex engine sends through Code mode's inference proxy.

The proxy calls ``prepare`` once per request, before it sends. For an engine
session that Factory started, on a work item or as a project's coordinator,
``prepare`` keeps the call's facts on ``request.state`` and turns MindsHub's
failover off for the two test models. A Code mode task that Factory didn't
start gets neither.

The desktop app's engine-inference gate (``cowork.factory.credentials``) then
hands the proxy's response to ``observe_engine_response``, which passes every
byte on unchanged while it keeps the stream's final event. When the stream
ends, however it ends, one request record is written with the model MindsHub
says served it, since a failover can answer with another model than the one
the engine asked for.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt, TypeAdapter, ValidationError
from sqlalchemy.orm import defer
from sqlmodel import Session, col, select
from starlette.requests import Request
from starlette.responses import Response

from cowork import capability_tokens
from cowork.coding.contracts import ReasoningEffort
from cowork.coding.inference_trace import _turn_id
from cowork.factory import events
from cowork.factory.engine_events import owns_engine_launch
from cowork.factory.engine_mcp import desktop_engine_store
from cowork.factory.measurement_contracts import Maker, RequestInput, Tokens
from cowork.factory.measurement_writer import record_request
from cowork.factory.models import FactoryEventRow, FactorySessionRecordRow
from cowork.factory.price_store import current_prices
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)

#: The test models whose outages must return their own error, never another model's answer.
NO_FAILOVER_MODELS = frozenset({"glm-flash-5-3", "gpt-sol-6-1"})
ALLOW_FAILOVER_HEADER = "X-MindsHub-Allow-Failover"
SUBAGENT_HEADER = "x-openai-subagent"
LANGFUSE_SESSION_HEADER = "Langfuse-Session-Id"
UPSTREAM_STATUS_HEADER = "x-mindshub-upstream-status"
COMPACT_PATH = "responses/compact"
#: The proxy paths that are model calls; a model listing isn't one.
MODEL_CALL_PATHS = frozenset({"responses", COMPACT_PATH})
STATE_KEY = "factory_engine_call"

_TERMINAL_EVENTS = frozenset({"response.completed", "response.incomplete", "response.failed", "error"})
#: One event past this size is skipped, not buffered: no final event the stream carries is this large.
MAX_EVENT_BYTES = 16 * 1024 * 1024
#: The engine adapter copies ``turn.started`` as Codex writes it, so a request
#: can finish before its turn reaches the Factory store. The writer waits this
#: long for it.
TURN_WAIT_SECONDS = 5.0
TURN_POLL_SECONDS = 0.1
_MAX_REMEMBERED_BODIES = 4096

_EFFORT = TypeAdapter(ReasoningEffort)
QuerySource = Literal["main", "subagent", "compaction", "other"]


@dataclass(frozen=True)
class EngineSession:
    """The Factory session an engine request belongs to."""

    db_uri: str
    session_id: str
    user_id: str
    project_id: str
    work_item_id: str | None


@dataclass(frozen=True)
class EngineCall:
    """What the proxy knows about one call before MindsHub answers."""

    session: EngineSession
    #: Cowork's own id for the call, so a missing or repeated response id still gives one row.
    request_id: str
    began_at: datetime
    began_clock: float
    requested_model: str | None
    effort: str | None
    maker: Maker
    query_source: QuerySource
    #: The Langfuse session the call carried: the main thread's, or a subagent's own thread.
    langfuse_id: str | None
    engine_turn_id: str | None
    attempt: int | None


class _Fields(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _Reasoning(_Fields):
    effort: object = None


class _RequestBody(_Fields):
    model: str | None = None
    reasoning: _Reasoning | None = None


class _InputDetails(_Fields):
    cached_tokens: NonNegativeInt = 0
    cache_write_tokens: NonNegativeInt = 0


class _OutputDetails(_Fields):
    reasoning_tokens: NonNegativeInt = 0


class ResponsesUsage(_Fields):
    """MindsHub's Responses usage: ``input_tokens`` holds the whole prompt, cached and written tokens included."""

    input_tokens: NonNegativeInt = 0
    input_tokens_details: _InputDetails | None = None
    output_tokens: NonNegativeInt = 0
    output_tokens_details: _OutputDetails | None = None

    def tokens(self) -> Tokens:
        details = self.input_tokens_details or _InputDetails()
        reasoning = (self.output_tokens_details or _OutputDetails()).reasoning_tokens
        return Tokens(
            input_uncached=max(0, self.input_tokens - details.cached_tokens - details.cache_write_tokens),
            cache_read=details.cached_tokens,
            cache_write_unsplit=details.cache_write_tokens,
            output=self.output_tokens,
            reasoning_output=reasoning,
        )


class _ResponseObject(_Fields):
    model: str | None = None
    usage: ResponsesUsage | None = None


class _StreamEvent(_Fields):
    type: str | None = None
    response: _ResponseObject | None = None


@dataclass(frozen=True)
class CallOutcome:
    status: Literal["ok", "error", "canceled"]
    status_code: int | None
    served_model: str | None
    tokens: Tokens
    ended_clock: float


class FinalEventReader:
    """Keep the model and usage from a Responses stream without holding the stream.

    Server-sent events are split on blank lines. Only an event whose type ends
    the response is parsed for usage; any event that names a model updates the
    served model, so a stream cut after ``response.created`` still names it.
    """

    def __init__(self) -> None:
        self._pending = bytearray()
        #: How far ``_pending`` has been searched for a boundary, so a long event is searched once.
        self._scanned = 0
        self._skipping = False
        self.final_type: str | None = None
        self.model: str | None = None
        self.usage: ResponsesUsage | None = None

    def feed(self, chunk: bytes) -> None:
        self._pending.extend(chunk)
        while True:
            # A boundary that ends in the new bytes can start up to three bytes before them.
            end, width = _event_end(self._pending, start=max(0, self._scanned - 3))
            if end < 0:
                self._scanned = len(self._pending)
                break
            event = bytes(self._pending[:end])
            del self._pending[: end + width]
            self._scanned = 0
            if self._skipping:
                self._skipping = False
            else:
                self._read_event(event)
        if len(self._pending) > MAX_EVENT_BYTES:
            # Keep only the tail that may hold the next boundary.
            del self._pending[:-2]
            self._scanned = 0
            self._skipping = True

    def read_body(self, body: bytes) -> None:
        """A JSON reply that isn't a stream, such as a compaction's, is the response object itself."""
        self._read_payload(body, event_type="response.completed")

    def _read_event(self, event: bytes) -> None:
        data = [line[5:].lstrip() for line in event.replace(b"\r\n", b"\n").split(b"\n") if line.startswith(b"data:")]
        if data:
            self._read_payload(b"\n".join(data), event_type=None)

    def _read_payload(self, payload: bytes, *, event_type: str | None) -> None:
        try:
            raw = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        if not isinstance(raw, dict):
            return
        try:
            event = _StreamEvent.model_validate(raw) if event_type is None else _StreamEvent(
                type=event_type, response=_ResponseObject.model_validate(raw),
            )
        except ValidationError:
            return
        if event.response is not None and event.response.model:
            self.model = event.response.model
        if event.type in _TERMINAL_EVENTS:
            self.final_type = event.type
            if event.response is not None and event.response.usage is not None:
                self.usage = event.response.usage


def _event_end(buffer: bytearray, *, start: int) -> tuple[int, int]:
    ends = [(index, len(mark)) for mark in (b"\n\n", b"\r\n\r\n") if (index := buffer.find(mark, start)) >= 0]
    return min(ends) if ends else (-1, 0)


class _RepeatedBodies:
    """Count byte-identical bodies within one turn: a forced retry and a stream reconnect resend the same body."""

    def __init__(self) -> None:
        self._seen: OrderedDict[tuple[str, str, str], int] = OrderedDict()
        self._lock = threading.Lock()

    def attempt(self, *, session_id: str, turn_key: str, body: bytes) -> int | None:
        key = (session_id, turn_key, hashlib.sha256(body).hexdigest())
        with self._lock:
            count = self._seen.pop(key, 0) + 1
            self._seen[key] = count
            while len(self._seen) > _MAX_REMEMBERED_BODIES:
                self._seen.popitem(last=False)
        return count if count > 1 else None


_REPEATS = _RepeatedBodies()
_writes: set[asyncio.Task[None]] = set()
_found_store: str | None = None


def _factory_store() -> str | None:
    """The Factory store, kept once found, since ``desktop_engine_store`` checks the file and its schema.

    A store not found yet is looked for again on the next call, so one made later still counts.
    """
    global _found_store
    if _found_store is None:
        _found_store = desktop_engine_store()
    return _found_store


def factory_engine_session(*, session_id: str) -> EngineSession | None:
    """The session's Factory scope when Factory started it as a Codex engine agent, else None."""
    db_uri = _factory_store()
    if db_uri is None:
        return None
    with read_transaction(db_uri=db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=session_id)
        if launch is None or launch.harness != "codex_engine" or not owns_engine_launch(db=db, launch=launch):
            return None
        record = db.get(FactorySessionRecordRow, session_id, options=[defer(FactorySessionRecordRow.models)])
        if record is None:
            return None
        return EngineSession(db_uri=db_uri, session_id=session_id, user_id=launch.user_id,
                             project_id=launch.project_id, work_item_id=launch.work_item_id)


def _session_id(request: Request) -> str | None:
    scoped = getattr(request.state, "capability", None)
    if scoped is not None and scoped.purpose == "inference":
        return scoped.session_id
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return None
    record = capability_tokens.verify(token=token, purpose="inference")
    return record.session_id if record is not None else None


def _request_body(body: bytes) -> _RequestBody:
    try:
        return _RequestBody.model_validate_json(body)
    except ValidationError:
        return _RequestBody()


def _effort(body: _RequestBody) -> str | None:
    value = body.reasoning.effort if body.reasoning is not None else None
    try:
        return _EFFORT.validate_python(value) if isinstance(value, str) else None
    except ValidationError:
        return None


async def prepare(*, request: Request, path: str, body: bytes, headers: dict[str, str]) -> dict[str, str]:
    """Return the upstream headers for one call, and keep the call's facts for a Factory engine session."""
    session_id = _session_id(request) if path in MODEL_CALL_PATHS else None
    if session_id is None:
        return headers
    try:
        session = await asyncio.to_thread(factory_engine_session, session_id=session_id)
    except Exception:
        # A record is best-effort: the engine's call goes out unrecorded, never failed.
        logger.exception("Factory engine session lookup failed; the call goes out unrecorded",
                         extra={"session_id": session_id})
        return headers
    if session is None:
        return headers
    parsed = _request_body(body)
    subagent = request.headers.get(SUBAGENT_HEADER)
    compaction = path == COMPACT_PATH or subagent == "compact"
    maker: Maker = "subagent" if subagent == "collab_spawn" else "session"
    query_source: QuerySource = "compaction" if compaction else (
        "subagent" if maker == "subagent" else ("main" if subagent is None else "other")
    )
    engine_turn_id = _turn_id(request)
    langfuse_id = headers.get(LANGFUSE_SESSION_HEADER)
    setattr(request.state, STATE_KEY, EngineCall(
        session=session, request_id=uuid.uuid4().hex, began_at=datetime.now(UTC), began_clock=time.monotonic(),
        requested_model=parsed.model, effort=_effort(parsed), maker=maker, query_source=query_source,
        langfuse_id=langfuse_id, engine_turn_id=engine_turn_id,
        attempt=_REPEATS.attempt(session_id=session_id, turn_key=engine_turn_id or langfuse_id or "", body=body),
    ))
    if parsed.model in NO_FAILOVER_MODELS:
        return {**headers, ALLOW_FAILOVER_HEADER: "false"}
    return headers


def observe_engine_response(*, request: Request, response: Response) -> Response:
    """Read a Factory engine call's reply as it passes; any other response is returned untouched."""
    call: EngineCall | None = getattr(request.state, STATE_KEY, None)
    iterator = getattr(response, "body_iterator", None)
    if call is None or iterator is None:
        return response
    response.body_iterator = _observed(call=call, request=request, response=response, iterator=iterator)
    return response


async def _observed(*, call: EngineCall, request: Request, response: Response,
                    iterator: AsyncIterator[bytes | str]) -> AsyncIterator[bytes | str]:
    reader = FinalEventReader()
    streamed = response.headers.get("content-type", "").startswith("text/event-stream")
    body = bytearray()
    finished = False
    try:
        async for chunk in iterator:
            data = chunk.encode() if isinstance(chunk, str) else chunk
            if streamed:
                reader.feed(data)
            elif len(body) <= MAX_EVENT_BYTES:
                body.extend(data)
            yield chunk
        finished = True
    finally:
        if not streamed and finished and response.status_code == 200:
            reader.read_body(bytes(body))
        # When the engine leaves, the proxy's response sees it first and ends its
        # body, so this stream ends as if MindsHub had stopped without a final event.
        engine_left = finished and reader.final_type is None and await request.is_disconnected()
        _schedule(call=call, outcome=_outcome(response=response, reader=reader, finished=finished and not engine_left))


def _outcome(*, response: Response, reader: FinalEventReader, finished: bool) -> CallOutcome:
    ended_clock = time.monotonic()
    if response.status_code != 200:
        upstream = response.headers.get(UPSTREAM_STATUS_HEADER, "")
        return CallOutcome(status="error", status_code=int(upstream) if upstream.isdigit() else response.status_code,
                           served_model=None, tokens=Tokens(), ended_clock=ended_clock)
    tokens = reader.usage.tokens() if reader.usage is not None else Tokens()
    if reader.final_type == "response.completed":
        status: Literal["ok", "error", "canceled"] = "ok"
    elif reader.final_type is not None or finished:
        # MindsHub ended the response short of completing it, or ended the stream without saying why.
        status = "error"
    else:
        # The engine went away mid-stream: Stop now, a cancel, or a dropped connection.
        status = "canceled"
    return CallOutcome(status=status, status_code=200, served_model=reader.model, tokens=tokens,
                       ended_clock=ended_clock)


def _schedule(*, call: EngineCall, outcome: CallOutcome) -> None:
    task = asyncio.get_running_loop().create_task(write_call(call=call, outcome=outcome))
    _writes.add(task)
    task.add_done_callback(_writes.discard)


def _turn_by_engine_id(*, db: Session, session_id: str, engine_turn_id: str) -> TurnMatch | None:
    data = db.exec(select(FactoryEventRow.data).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "turn.started",
        col(FactoryEventRow.data)["engine_turn_id"].as_string() == engine_turn_id,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if data is None:
        return None
    started = events.TurnStartedData.model_validate(data)
    return TurnMatch(index=started.turn_index, compaction=started.command == "compact")


@dataclass(frozen=True)
class TurnMatch:
    index: int
    #: Code ran the turn for a /compact, so a session call in it is the compaction's.
    compaction: bool = False


def _turn_by_time(*, db: Session, session_id: str, at: datetime) -> TurnMatch | None:
    started = db.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "turn.started", FactoryEventRow.at <= at,
    ).order_by(col(FactoryEventRow.at).desc(), col(FactoryEventRow.seq).desc()).limit(1)).first()
    if started is None:
        return None
    return TurnMatch(index=started.data["turn_index"])


def find_turn(*, call: EngineCall, waited_out: bool) -> TurnMatch | None:
    """The engine turn a call falls in.

    A subagent's call names its own thread's turn, so it files under the latest
    turn that began at or before it and keeps its own query source. A session's
    call files under the turn Codex named in its turn metadata, and records
    query source ``compaction`` when Code ran that turn for a /compact. When that
    turn never arrives, the call files under the latest turn that began before
    it and keeps its own query source.
    """
    with read_transaction(db_uri=call.session.db_uri) as db:
        session_id = call.session.session_id
        if call.maker != "session":
            return _turn_by_time(db=db, session_id=session_id, at=call.began_at)
        if call.engine_turn_id is not None:
            matched = _turn_by_engine_id(db=db, session_id=session_id, engine_turn_id=call.engine_turn_id)
            if matched is not None:
                return matched
            if not waited_out:
                return None
        return _turn_by_time(db=db, session_id=session_id, at=call.began_at)


def _provider(*, db_uri: str, served_model: str | None) -> str | None:
    if served_model is None:
        return None
    with read_transaction(db_uri=db_uri) as db:
        entries = current_prices(session=db)
    providers = {entry.provider for entry in entries.values() if served_model in (entry.model, entry.alias)}
    return providers.pop() if len(providers) == 1 else None


def request_input(*, call: EngineCall, outcome: CallOutcome, turn: TurnMatch, provider: str | None) -> RequestInput:
    return RequestInput(
        session_id=call.session.session_id,
        harness_session_id=call.langfuse_id if call.maker == "session" else None,
        turn_index=turn.index, request_id=call.request_id, maker=call.maker,
        agent_id=call.langfuse_id if call.maker == "subagent" else None,
        query_source="compaction" if turn.compaction else call.query_source,
        model=outcome.served_model or call.requested_model or "unknown", requested_model=call.requested_model,
        provider=provider, effort=call.effort, began_at=call.began_at,
        latency_ms=max(0, round((outcome.ended_clock - call.began_clock) * 1000)),
        status=outcome.status, status_code=outcome.status_code, attempt=call.attempt, tokens=outcome.tokens,
        source="engine", route="mindshub",
    )


def _store(*, call: EngineCall, outcome: CallOutcome, turn: TurnMatch) -> None:
    provider = _provider(db_uri=call.session.db_uri, served_model=outcome.served_model)
    record_request(db_uri=call.session.db_uri, request=request_input(call=call, outcome=outcome, turn=turn,
                                                                     provider=provider))


async def write_call(*, call: EngineCall, outcome: CallOutcome) -> None:
    """Write one call's record once its turn is in the store. A failure here never reaches the engine."""
    try:
        deadline = time.monotonic() + TURN_WAIT_SECONDS
        while True:
            waited_out = time.monotonic() >= deadline
            turn = await asyncio.to_thread(find_turn, call=call, waited_out=waited_out)
            if turn is not None:
                break
            if waited_out:
                logger.warning("Factory engine request has no turn to file under", extra={
                    "session_id": call.session.session_id, "request_id": call.request_id,
                })
                return
            await asyncio.sleep(TURN_POLL_SECONDS)
        await asyncio.to_thread(_store, call=call, outcome=outcome, turn=turn)
    except Exception:
        logger.exception("Factory engine request record failed", extra={
            "session_id": call.session.session_id, "request_id": call.request_id,
        })


async def drain_writes() -> None:
    """Wait for the records of calls that have already ended."""
    while _writes:
        await asyncio.gather(*list(_writes))
