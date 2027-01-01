"""Process-global registry of in-flight turns (in-process backend).

One ``RunHandle`` per ``conversation_id`` — owns the detached producer
``asyncio.Task`` and the ``StreamBuffer`` it writes to. Lookup is by
``conversation_id`` (a conversation has at most one in-flight turn).

This is the **in-process** dispatch model: the run executes as a task in
this server process, decoupled from the HTTP request that started it
(closing the request never cancels the task — only an explicit
``/cancel`` does). Good for desktop + the single-instance cloud
container.

WIP — multi-instance cloud: the run moves to a separate worker pool fed
by a queue (SQS / Redis), and "the registry" becomes a shared run-status
store (Redis HSET) + a cancel channel (Redis PUBLISH). The web tier then
only enqueues + tails the shared buffer. The endpoint contract stays the
same; only this dispatch layer is swapped. See buffer.RedisStreamBuffer.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Optional
from weakref import WeakValueDictionary
from uuid import UUID, uuid4

from cowork.common.launch_environment import launch_value
from cowork.common.logger import log_context
from cowork.streaming import answers, turn_claim
from cowork.streaming.buffer import RedisStreamBuffer, StreamBuffer
from cowork.streaming.records import REASON_TO_TYPE
from cowork.streaming.turn_claim import TurnClaim, TurnClaimUnavailable
from cowork.factory.input_contracts import TrayInput
from cowork.streaming.turn_observers import TurnContext, TurnObservation, TurnPicks, observe_turn
from cowork.turnqueue.redis_client import DISCARDED_CANCEL_REASON, SYNC_CALL_BUDGET_S, redis_deadline

if TYPE_CHECKING:
    from cowork.services.mindshub_teams import ZdrState

logger = logging.getLogger(__name__)

# Reap a turn only after it makes NO progress (writes no buffer record) for this
# long. A hung producer otherwise runs forever, holding the client's shared
# stream slot so sends wedge in every conversation; boot recovery only covers a
# real restart, not a re-adopted crash-orphan sidecar, so the bound is enforced
# at runtime.
#
# IDLE, not total duration: `buffer.latest_seq` advances on every frame, so an
# actively-streaming turn resets the window and is never reaped. A total-duration
# cap would kill a long deliberate turn mid-conversation. A turn blocked on an
# `ask_user` card writes nothing, and More time can keep the card open past this
# window, so the wait counts as progress until the question's deadline
# (AnswerBroker.awaits_answer).
#
# COWORK_MAX_TURN_IDLE_SECONDS widens the window for deployments with long silent
# tool calls; a non-positive or unparseable value falls back to the default.
def _idle_bound_seconds() -> int:
    raw = launch_value("COWORK_MAX_TURN_IDLE_SECONDS")
    if raw is None:
        return 600
    try:
        val = int(raw)
    except ValueError:
        logger.warning("COWORK_MAX_TURN_IDLE_SECONDS=%r is not an int; using default 600s", raw)
        return 600
    if val <= 0:
        logger.warning("COWORK_MAX_TURN_IDLE_SECONDS=%d is not positive; using default 600s", val)
        return 600
    return val


_MAX_TURN_IDLE_SECONDS = _idle_bound_seconds()

# How often the idle watchdog samples buffer progress. Detection latency for a
# fully wedged producer is at most _MAX_TURN_IDLE_SECONDS + this.
_IDLE_POLL_SECONDS = 15

# Bound on RunRegistry.shutdown()'s wait for in-flight turns to persist their
# partial answer before the process exits. The container's stop deadline must
# cover Uvicorn's request-drain budget (2s), this wait, and teardown. With
# remote turns the wait runs before that drain, from the SIGTERM handler
# cowork.server installs, and the hosted chart's grace period counts it.
#
# A turn's end-of-turn save waits for a database connection only when the pool
# is exhausted. If that happens during shutdown, the save can wait up to
# POOL_TIMEOUT (5 s by default) and so use this whole grace. A turn still
# saving when the grace runs out goes on saving until the process exits; what
# happens to one that does not finish depends on the stream backend, see
# RunRegistry.shutdown.
TURN_SHUTDOWN_GRACE_SECONDS = 5

# How long past RunRegistry.shutdown's own bound a turn it ended may wait for
# its save before it writes its interrupted frame anyway. With remote turns,
# Uvicorn's request drain starts once that bound passes, and about 2.2 s later
# (its tick, its pause and --timeout-graceful-shutdown 2 in the image's
# command) it cuts every stream still open. The frame goes out about a second
# before that cut; the save goes on in the background.
SHUTDOWN_FRAME_SECONDS_PAST_GRACE = 1.0


class TurnInProgress(Exception):
    """A conversation already has a turn answering, so a new question is refused.

    ``turn_id`` is the turn that answers. It is None when a person's send
    that hasn't started its turn yet holds the conversation
    (RunRegistry.pending_start). Only a Factory Stop's wrap-up start is
    refused for such a send.

    The app answers it with 409 (cowork.server), which reads ``status_code``.
    """

    status_code = 409

    def __init__(self, *, conversation_id: str, turn_id: int | None) -> None:
        holder = f"is still answering turn {turn_id}" if turn_id is not None else "has a send on its way to its turn"
        super().__init__(f"conversation {conversation_id} {holder}")
        self.conversation_id = conversation_id
        self.turn_id = turn_id


class ServerShuttingDown(Exception):
    """This server is ending its turns for a shutdown, so a new one is refused.

    The app answers it with 503 and Retry-After, the refusal a server too busy
    to take a turn gives (cowork.server), which reads ``status_code``. The
    retry reaches another replica.
    """

    status_code = 503

    def __init__(self) -> None:
        super().__init__("the server is shutting down and starts no new turn")


@dataclass(frozen=True)
class RunIdentity:
    """A new instance even when a turn number is reused; never a client-supplied id."""

    run_id: str = field(default_factory=lambda: str(uuid4()))
    correlation_id: str = field(default_factory=lambda: str(uuid4()))
    remote: bool = False


@dataclass
class TurnLifecycle:
    """Shared identity and lifecycle state for a producer coroutine and its handle.

    Exists because of an ordering problem: ``registry.start()`` builds the
    producer coroutine before the ``RunHandle`` that will own it exists, so the
    coroutine cannot reach its handle. The caller creates one of these, passes it
    into the producer AND into ``start()``, and both sides then look at the
    same object — no registry lookup, which would be ambiguous (a discarded
    handle and a handle replaced by the next turn are both "not the one I
    registered", and ``reset()`` empties the map too).

    ``discarded`` means "the conversation this turn belongs to was truncated
    under it". Set from ``RunRegistry.discard``, which runs in a threadpool
    thread (the delete endpoint is a sync ``def``); a plain attribute write is
    safe there, unlike ``Task.cancel()``.

    ``discarded_elsewhere`` means the delete ran on another replica, which
    reached this turn only through its cancel flag (``note_discarded_elsewhere``).
    That delete removed the turn's stream before this turn heard of it, so
    the turn deletes its stream again before it releases its claim.

    ``shutting_down`` means "the server is exiting, not the user's own Stop".
    Set BEFORE the cancel, same ordering as ``discarded``: a producer's
    ``CancelledError`` handler checks it to persist an interrupted turn.
    ``shutdown_frame_deadline``, set with it, is the loop time by which that
    turn writes its frame, saved or not (SHUTDOWN_FRAME_SECONDS_PAST_GRACE).

    ``stalled`` means "the UI heard nothing for its idle window and gave up",
    not the user's own Stop. Set BEFORE the cancel, same ordering again: the
    producer's ``CancelledError`` handler checks it to persist a stall record.
    ``shutting_down`` and ``timed_out`` win over it.

    ``saved_question`` means "this turn's question is in the conversation".
    The producer sets it once its first unit saves the question. From then on
    a request that reads the history counts that row, so only a request that
    read it earlier can still name this turn's number; ``RunRegistry.start``
    refuses that request.

    ``question_id`` is that row, once saved. A producer the turn is handed to
    (a direct answer that delegates to the agent) reuses it rather than saving
    the question a second time.

    ``interactive`` is False for a turn no person started in the app (a
    scheduled run). Such a turn gets no "task finished" push from the
    registry; the scheduler sends its own.

    ``harness`` is the harness the request picked for the turn
    (``ResponsesHandler.harness_name``), which the turn's observers read
    before its ``response.created`` names one. None when no request picked one.

    ``picks`` is the model and effort the request picked for the turn, which
    the turn's observers read too. None when the code that started the turn
    read none.

    ``zdr`` is the org's ZDR state read at the turn's start, so its push needn't ask
    again when it ends; None when the turn couldn't read it.

    ``wrap_up_attempt_id`` names the Factory Stop wrap-up this turn was
    started for (``ResponsesHandler.wrap_up_attempt_id``), which the turn's
    observers read. None for every turn an HTTP request starts.
    ``RunRegistry.start`` refuses such a turn while a person's send into the
    conversation is pending (``RunRegistry.pending_start``).
    """

    discarded: bool = False
    discarded_elsewhere: bool = False
    shutting_down: bool = False
    shutdown_frame_deadline: float | None = None
    # Watchdog expiry is an interruption, separate from deliberate user Stop.
    timed_out: bool = False
    saved_question: bool = False
    question_id: UUID | None = None
    stalled: bool = False
    cancel_requested: bool = False
    interactive: bool = True
    harness: str | None = None
    picks: TurnPicks | None = None
    identity: RunIdentity = field(default_factory=RunIdentity)
    zdr: ZdrState | None = None
    wrap_up_attempt_id: str | None = None
    # Created only when a launcher needs the producer's first durable write before replying.
    question_or_end: asyncio.Event | None = field(default=None, repr=False, compare=False)
    before_start: Callable[[], Awaitable[None]] | None = None
    tray_input: TrayInput | None = None

    def note_zdr(self, state: ZdrState) -> None:
        """Record the ZDR state the turn read, unless one is recorded already."""
        if self.zdr is None:
            self.zdr = state

    def note_discarded_elsewhere(self) -> None:
        """Mark the turn discarded by a delete another replica served: a
        cancel whose cause is ``discarded``. Set before the cancel lands, as
        ``discarded`` is."""
        self.discarded = True
        self.discarded_elsewhere = True


@dataclass
class RunHandle:
    """One in-flight (or recently-finished) turn. Kept after the task
    completes so a returning client can still tail to the terminal
    record; GC sweeps stale handles after a grace period."""

    conversation_id: str
    turn_id: int
    buffer: StreamBuffer
    task: asyncio.Task
    created_at_monotonic: float = field(default_factory=lambda: 0.0)
    # Owning org, captured from the trusted scope that started the turn (None
    # in local mode). The tail/cancel/in-flight endpoints check it so one org
    # can't tail or cancel another org's in-flight turn; a conversation_id is
    # not an authorization token.
    org_id: str | None = None
    # Owner of the turn AND an authorization gate: conversations are personal,
    # so the tail/cancel/in-flight endpoints require BOTH org_id and user_id to
    # match (_owner_matches). Matching org alone previously let any member tail
    # or cancel a teammate's live turn and read its prompts/output (audit P0).
    user_id: str | None = None
    # Shared with the producer coroutine, see TurnLifecycle.
    lifecycle: TurnLifecycle = field(default_factory=TurnLifecycle)
    # The cross-replica claim start() took, on the Redis backend only.
    claim: TurnClaim | None = None
    # The loop time the task ended at, set by start() when it ends.
    ended_at_monotonic: float | None = None
    # The datasource connections the producer granted the turn, as
    # {id, name, connector_id, shared}:
    # empty when auth listed nothing usable, None when the turn never learned.
    # A scheduled run's report reads it (scheduler._run_evidence).
    datasource_grants: list[dict] | None = None

    @property
    def run_id(self) -> str:
        return self.lifecycle.identity.run_id

    def note_ended(self, task: asyncio.Task) -> None:
        """Done callback of ``task``: note when it ended."""
        self.ended_at_monotonic = task.get_loop().time()
        if self.lifecycle.question_or_end is not None:
            self.lifecycle.question_or_end.set()

    async def wait_for_saved_question(self) -> bool:
        """Wait for this run's first committed question, or return False when it ends before saving one."""
        if not self.lifecycle.saved_question and not self.task.done():
            if self.lifecycle.question_or_end is None:
                self.lifecycle.question_or_end = asyncio.Event()
            await self.lifecycle.question_or_end.wait()
        return self.lifecycle.saved_question

    def request_cancel(self) -> bool:
        """Signal this captured task, without waiting for its persistence to finish."""
        if not self.is_running:
            return False
        self.lifecycle.cancel_requested = True
        self.task.cancel()
        return True

    @property
    def is_running(self) -> bool:
        return not self.task.done()

    @property
    def is_answering(self) -> bool:
        """Whether the turn can still write to its stream.

        The web UI sends a queued question on its final client frame. Once
        that frame starts writing, start() waits for the internal terminal
        record instead of refusing the question.
        """
        return (
            self.is_running and not self.buffer.is_closed
            and not getattr(self.buffer, "is_finishing", False)
        )

    async def cancel(self) -> bool:
        """Request cancellation of the producer task. Returns True if a
        cancel was issued, False if the turn had already finished.

        The one thing this answers is "did this call stop a running turn". It
        does NOT report whether the producer's own teardown went cleanly, and
        it used to: an exception from `persist()` or `buffer.close()` on the
        cancellation path escaped the producer, arrived here, and was turned
        into `False`. That reads identically to "there was nothing to cancel"
        while the turn had in fact been stopped, and it discarded the
        exception, so the only symptom was a caller being told the turn was
        still running. The turn is stopped either way, so a failed teardown is
        logged and the answer stays True.
        """
        if not self.request_cancel():
            return False

        try:
            await self.task
        except asyncio.CancelledError:
            return True
        except Exception:
            # The producer was cancelled and then failed while unwinding. The
            # `finally` in the producer still seals the buffer, so the client
            # is not left hanging; what is lost is whatever persist() or
            # close() was doing, which is worth a log rather than silence.
            logger.exception(
                "[registry] producer raised while unwinding a cancel",
                extra=log_context(conversation_id=self.conversation_id),
            )
            return True
        # The task finished without surfacing the cancellation — it either
        # absorbed it (every producer catches CancelledError to persist and
        # close its buffer) or was already on its last step. A cancel was
        # still issued, which is what this returns; falling off the end here
        # returned None from a `-> bool`.
        return True


async def _stop_controller_turns(handles: list[RunHandle], *, timeout_seconds: float) -> None:
    """Write the controller's cancel flag for each remote turn, all at once.

    Waits at most ``timeout_seconds``; a write still in flight then finishes
    on its own, within request_cancel's own bound. A failed write is logged
    and never holds up the turn's interrupted save.
    """
    from cowork.streaming.cancellation import stop_controller_turn

    writes = [
        asyncio.create_task(stop_controller_turn(
            handle.lifecycle.identity.correlation_id, turn_id=handle.run_id, reason="shutdown",
        ))
        for handle in handles
    ]
    await asyncio.wait(writes, timeout=timeout_seconds)


async def _publish_run(
    *, conversation_id: str, turn_id: int, lifecycle: TurnLifecycle,
    org_id: str | None, user_id: str | None,
) -> None:
    """Record a run start() admitted in the turn index, or remove it again
    when that fails."""
    from cowork.db.units import run_to_completion
    from cowork.streaming.turn_index import record_turn

    # Publish immutable identity before either the producer or its
    # first reader can request cancellation. Dispatch never replaces it.
    async def publish() -> None:
        async with asyncio.timeout(5):
            await record_turn(
                conversation_id, turn_id=turn_id,
                run_id=lifecycle.identity.run_id,
                correlation_id=lifecycle.identity.correlation_id,
                org_id=org_id, user_id=user_id,
            )

    try:
        await run_to_completion(publish())
    except BaseException:
        # Setup can be cancelled while Redis has committed but not
        # replied. Settle that write, then remove only this instance.
        await _forget_unstarted_run(conversation_id, lifecycle.identity.run_id)
        raise


async def _forget_unstarted_run(conversation_id: str, run_id: str) -> None:
    """Remove a run start() published to the turn index but never started."""
    from cowork.streaming.turn_index import forget_run

    try:
        async with asyncio.timeout(5):
            await forget_run(conversation_id, run_id)
    except Exception:
        logger.exception("Could not remove unstarted run %s", run_id)


async def _stale_turn(
    *, conversation_id: str, turn_id: int, existing: RunHandle | None, shared: bool,
) -> int | None:
    """The turn whose saved question makes a start at ``turn_id`` stale, or
    None. See RunRegistry.start.

    With one process the local handle answers. On the Redis backend the turn
    index answers for every replica: a run stamps its entry as soon as it
    saves its question (mark_question_saved) and again before it releases its
    claim (_end_claim). This read is the early refusal. A start that passes it
    while another replica's turn saves its question, writes its final frame
    or has ended without releasing yet meets the same rule again in
    turn_claim.acquire, which reads the stamp in the transaction that takes
    the claim.

    There the index entry decides. The local handle counts only where the
    entry cannot say: when it names the handle's run with no saved-question
    stamp (both of the run's stamps failed), or when it names no run, as an
    entry an older release wrote for a channel turn does. Even then it counts only until
    STALE_START_WINDOW_SECONDS after the handle's task ended, the bound the
    stamp would have set. An entry that names another run decides for that
    run: another replica truncated the conversation, or ran a turn at this
    number that saved nothing, and every replica admits the start. No entry
    (a delete forgot it) refuses nothing. Refusing on the handle in those
    cases would refuse sends at its number on this replica alone.
    """
    local = existing is not None and existing.lifecycle.saved_question and turn_id <= existing.turn_id
    if not shared:
        return existing.turn_id if local else None
    from cowork.streaming import turn_index

    try:
        async with asyncio.timeout(turn_claim.REDIS_CALL_SECONDS):
            entry = await turn_index.get_turn(conversation_id)
    except Exception as exc:
        raise TurnClaimUnavailable(conversation_id=conversation_id) from exc
    if entry is None:
        return None
    if entry.makes_stale(turn_id=turn_id, now=time.time()):
        return entry.turn_id
    if (
        local and entry.run_id in (None, existing.run_id) and not entry.saved_question
        and _within_stale_window(existing)
    ):
        return existing.turn_id
    return None


def _within_stale_window(handle: RunHandle) -> bool:
    """Whether ``handle``'s task is running or ended less than
    STALE_START_WINDOW_SECONDS ago. A task that has ended before its done
    callback ran counts as just ended."""
    from cowork.streaming import turn_index

    ended = handle.ended_at_monotonic
    if handle.is_running or ended is None:
        return True
    return handle.task.get_loop().time() < ended + turn_index.STALE_START_WINDOW_SECONDS


def _stale_refusal(*, conversation_id: str, turn_id: int, saved_turn_id: int, shared: bool) -> TurnInProgress:
    """The refusal of a stale start, logged once: at WARNING on the Redis
    backend (``shared``), where another replica's turn can be what refuses
    it, and at INFO on the file backend, where only this process's own turn
    can."""
    logger.log(
        logging.WARNING if shared else logging.INFO,
        "Refused a turn; it read the history before an earlier turn saved its question.",
        extra={
            "event": "turn_stale_refused", "turn_id": turn_id, "saved_turn_id": saved_turn_id,
            **log_context(conversation_id=conversation_id),
        },
    )
    return TurnInProgress(conversation_id=conversation_id, turn_id=saved_turn_id)


def claim_held_refusal(*, conversation_id: str, holder: TurnClaim) -> TurnInProgress:
    """The refusal of a turn whose conversation's claim another live run
    holds, logged once with that run and its pod. For RunRegistry.start and
    the early check in POST /responses/, each the last word on the requests
    it refuses."""
    logger.warning(
        "Refused a turn; another run holds the conversation's turn claim.",
        extra={
            "event": "turn_claim_held", "turn_id": holder.turn_id,
            "holder_run_id": holder.run_id, "holder_pod": holder.pod,
            **log_context(conversation_id=conversation_id),
        },
    )
    return TurnInProgress(conversation_id=conversation_id, turn_id=holder.turn_id)


async def _stamp_saved_question(*, conversation_id: str, run_id: str, released: bool) -> None:
    """Note in ``run_id``'s turn index entry that its turn saved its
    question (turn_index.stamp_question). Bounded; a failure is logged."""
    from cowork.streaming.turn_index import stamp_question

    try:
        async with asyncio.timeout(turn_claim.REDIS_CALL_SECONDS):
            await stamp_question(conversation_id=conversation_id, run_id=run_id, released=released)
    except Exception:
        logger.warning(
            "Could not note a turn's saved question in the turn index.",
            exc_info=True,
            extra={
                "event": "turn_index_question_failed", "run_id": run_id,
                **log_context(conversation_id=conversation_id),
            },
        )


async def mark_question_saved(*, lifecycle: TurnLifecycle, conversation_id: str) -> None:
    """Note that a turn's question is now in the conversation: sets
    ``lifecycle.saved_question``.

    On the Redis backend this also stamps the run's turn index entry now, so
    from the save on every replica refuses a start at this turn's number as
    stale (turn_claim.acquire), however long this turn takes to end or to
    release its claim. A failed stamp is logged, and the release stamps
    again (_end_claim). A discarded turn's entry was forgotten with its
    conversation's turns, so it is not stamped.
    """
    lifecycle.saved_question = True
    if lifecycle.question_or_end is not None:
        lifecycle.question_or_end.set()
    from cowork.streaming.backend import get_backend

    if get_backend() != "redis" or lifecycle.discarded:
        return
    await _stamp_saved_question(conversation_id=conversation_id, run_id=lifecycle.identity.run_id, released=False)


async def _end_claim(*, conversation_id: str, claim: TurnClaim, lifecycle: TurnLifecycle) -> None:
    """Release a turn's claim, once its stream has a terminal record or the
    turn was discarded.

    First notes in the turn index that the turn saved its question, again if
    mark_question_saved already did, so the stamp is there from the moment
    the claim is gone even when the first one failed. This stamp carries the
    release time, from which the stamp refuses stale starts for
    turn_index.STALE_START_WINDOW_SECONDS more. A discarded turn's entry is
    normally gone with its conversation's turns, and stamp_question writes no
    entry that is gone or names another run; the stamp lands only on an
    entry the delete could not forget, and bounds how long it refuses sends.

    Failures are logged; a release that fails is tried again until the claim
    lapses (turn_claim.release_quietly).
    """
    if lifecycle.saved_question:
        await _stamp_saved_question(conversation_id=conversation_id, run_id=claim.run_id, released=True)
    await turn_claim.release_quietly(conversation_id=conversation_id, run_id=claim.run_id)


async def _remove_stream_deleted_elsewhere(buffer: StreamBuffer, *, conversation_id: str) -> None:
    """Delete the stream of a turn whose conversation another replica deleted.

    That delete removed the stream before this turn heard of it, so a record
    the turn wrote in between recreated the stream with no terminal record,
    and the next turn at this number would keep it. Run before the turn's
    claim is released, which keeps every other run off the stream until then.
    Bounded; a failure is logged, and the stream expires with its TTL.
    """
    if not isinstance(buffer, RedisStreamBuffer):
        return
    try:
        async with asyncio.timeout(turn_claim.REDIS_CALL_SECONDS):
            await buffer.remove()
    except Exception:
        logger.warning(
            "Could not remove the stream of a turn whose conversation another replica deleted.",
            exc_info=True,
            extra={"event": "turn_buffers_remove_failed", **log_context(conversation_id=conversation_id)},
        )


async def _seal_interrupted(handle: RunHandle) -> None:
    """End the stream of a turn whose task ended at shutdown without a
    terminal record, as a producer cancelled before its first step does: the
    turn-lost frame, then the terminal record. A failure is logged, so the
    other turns are still sealed."""
    from cowork.handlers.turn_errors import (
        TURN_LOST_CODE,
        TURN_LOST_MESSAGE,
        response_failed_sse,
    )

    request_id = handle.lifecycle.identity.correlation_id
    context = log_context(request_id=request_id, conversation_id=handle.conversation_id)
    logger.warning(
        "A turn ended at shutdown without a terminal record; sealing its stream as interrupted.",
        extra={"event": "shutdown_turn_sealed", **context},
    )
    try:
        await handle.buffer.append("sse", {"sse": response_failed_sse(
            TURN_LOST_MESSAGE, TURN_LOST_CODE, request_id=request_id,
        )})
        await handle.buffer.close("interrupted")
    except Exception:
        logger.exception("Could not seal the stream of a turn ended at shutdown", extra=context)


def _observe_appends(*, buffer: StreamBuffer, observation: TurnObservation) -> None:
    """Hand ``observation`` every record ``buffer`` writes, its terminal
    record included.

    Set on this one buffer object, as an attribute over its class's
    ``append``, never as a wrapper object: code checks the buffer's concrete
    type (``isinstance(buffer, RedisStreamBuffer)`` above,
    addon_route.turn_response_ids) and calls its own methods (``refresh``).
    Every writer of a turn's records calls ``buffer.append`` on this object:
    the producers, the first take, the model-wait ticker, the preview
    checker, ``close()`` and the shutdown seal. A record the buffer refused
    (a closed file buffer, a failed write) returns the next seq rather than
    its own, which is not below ``latest_seq``, and is not handed on. A
    failure to hand one on is logged and never reaches the writer.
    """
    append = buffer.append

    async def observed_append(type_: str, data: dict) -> int:
        seq = await append(type_, data)
        if seq < buffer.latest_seq:
            try:
                observation.record(type_=type_, data=data)
            except Exception:
                logger.exception(
                    "Could not hand a turn's record to its observers.",
                    extra={"event": "turn_observer_failed", **log_context(conversation_id=observation.context.conversation_id)},
                )
        return seq

    buffer.append = observed_append  # type: ignore[method-assign]


#: The observation of the turn whose producer runs in this context, set for its task by RunRegistry.start.
_running_observation: ContextVar[TurnObservation | None] = ContextVar("running_observation", default=None)


def running_observation() -> TurnObservation | None:
    """The observation RunRegistry.start hands the records of the turn whose
    producer runs in this context, so the producer can act on what the turn's
    observers pinned at its start. None outside such a producer, and for a
    turn that runs without observers: one no factory follows, or one whose
    observers took too long to build."""
    return _running_observation.get()


@asynccontextmanager
async def observe_collected_turn(*, context: TurnContext) -> AsyncIterator[TurnObservation | None]:
    """Give a local, non-streaming agent turn its observers while the request collects its answer."""
    observation = await observe_turn(context=context)
    token = _running_observation.set(observation)
    reason = "error"
    try:
        yield observation
    except asyncio.CancelledError:
        reason = "cancelled"
        raise
    else:
        reason = "completed"
    finally:
        _running_observation.reset(token)
        if observation is not None:
            observation.record(type_=REASON_TO_TYPE[reason], data={"reason": reason})
            _end_observation(observation=observation, lifecycle=TurnLifecycle())


def _end_observation(*, observation: TurnObservation, lifecycle: TurnLifecycle) -> None:
    """Done callback of an observed turn's task: tell its observers how it
    ended. Never raises, as ``_turn_ended``."""
    try:
        observation.end(lifecycle=lifecycle)
    except Exception:
        logger.exception(
            "Could not tell a turn's observers how it ended.",
            extra={"event": "turn_observer_failed", **log_context(conversation_id=observation.context.conversation_id)},
        )


def _turn_ended(handle: RunHandle) -> None:
    """Hand a finished turn to the push hook, which decides on its own task
    whether the turn's owner gets a "task finished" push, and to the
    scheduler, which settles a run this turn answered. Never raises: a
    done callback that did would only reach the event loop's handler."""
    try:
        from cowork.scheduler import turn_ended as settle_answered_run
        from cowork.services.push.hooks import turn_ended

        turn_ended(handle)
        settle_answered_run(handle)
    except Exception:
        logger.exception(
            "Could not hand a finished turn to the push hook",
            extra=log_context(conversation_id=handle.conversation_id),
        )


class RunRegistry:
    """Process-wide map of in-flight turns. Single-threaded (asyncio loop)."""

    def __init__(self) -> None:
        self._by_cid: dict[str, RunHandle] = {}
        self._lock = asyncio.Lock()
        self._start_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        # Per conversation, the person's sends that passed the in-flight
        # check and haven't started their turn yet (pending_start).
        self._pending_starts: dict[str, int] = {}
        self._closed = False

    @contextmanager
    def pending_start(self, *, conversation_id: str | None) -> Iterator[None]:
        """Count a person's send into ``conversation_id`` as pending while
        the block runs.

        The responses route opens the block once the send passes its
        in-flight check and closes it once the send's turn has started or
        the request ended without one, so the count covers the send's reads
        and its routing gate. A Factory Stop's wrap-up turn, which the
        sidecar starts in the same chat (cowork.factory.anton_wrap_up), goes
        after a pending send: the sidecar checks the count before it starts,
        and start() refuses the wrap-up turn while the count is above zero.
        Otherwise the wrap-up could register first, and the person's turn
        would be refused with TurnInProgress.

        None, a send that starts a new conversation, counts nowhere. Runs on
        the server's event loop, as start() does.
        """
        if conversation_id is None:
            yield
            return
        self._pending_starts[conversation_id] = self._pending_starts.get(conversation_id, 0) + 1
        try:
            yield
        finally:
            remaining = self._pending_starts.get(conversation_id, 0) - 1
            if remaining > 0:
                self._pending_starts[conversation_id] = remaining
            else:
                self._pending_starts.pop(conversation_id, None)

    def pending_start_count(self, *, conversation_id: str) -> int:
        """How many of the person's sends into ``conversation_id`` are
        pending (pending_start)."""
        return self._pending_starts.get(conversation_id, 0)

    def close(self) -> None:
        """Refuse every later start() with ServerShuttingDown.

        cowork.server calls it before it ends the turns in flight for a
        shutdown, so none starts behind that. A start() already waiting on
        its buffer or the earlier turn when this runs is refused too, at its
        last check before it registers the turn. Calling it again does
        nothing.
        """
        self._closed = True

    @staticmethod
    def _shutdown_refusal(conversation_id: str) -> ServerShuttingDown:
        logger.info(
            "Refused a turn; the server is shutting down.",
            extra=log_context(conversation_id=conversation_id),
        )
        return ServerShuttingDown()

    async def start(
        self,
        *,
        conversation_id: str,
        turn_id: int,
        open_buffer: Callable[[], Awaitable[StreamBuffer]],
        produce: Callable[[StreamBuffer], Coroutine[Any, Any, None]],
        org_id: str | None = None,
        user_id: str | None = None,
        lifecycle: TurnLifecycle | None = None,
    ) -> RunHandle:
        """Open the turn's buffer, spawn ``produce(buffer)`` as a detached task
        and register it.

        Raises TurnInProgress when the conversation already has a turn
        answering. The check runs under the lock and before ``open_buffer``:
        a buffer is named by conversation and turn number, and two requests
        that read the history at the same moment compute the same turn number,
        so opening one for a refused request would write into the running
        turn's file or stream.

        Also raises TurnInProgress when the current turn has saved its
        question and this start names that turn's number or an earlier one,
        even if that turn has ended. Such a request read the history before
        that question was saved: its routing gate outlasted the whole earlier
        turn. Admitting it would truncate the earlier turn's buffer under a
        reader still behind, and boot recovery reads a buffer's turn number as
        its question's position in the history, which this question does not
        hold. A start after a turn that saved nothing keeps the number.

        Raises ServerShuttingDown once close() has run, whether close() ran
        before this start or while it waited on the earlier turn, its buffer
        or the turn index. The last check runs with no await between it and
        the turn's registration, so shutdown() sees every turn that starts.

        Raises TurnInProgress, with no turn number, for a Factory Stop's
        wrap-up turn (``lifecycle.wrap_up_attempt_id``) while a person's send
        into the conversation is pending (pending_start). That check runs
        with the last one, so a send that passed the in-flight check while
        the wrap-up turn started gets its turn, and the wrap-up goes after it.

        A start refused before it opens its buffer creates no buffer and no
        producer coroutine. One refused by that last check has opened an
        empty buffer, which the next start at that number opens clean again,
        and removes the run it published to the turn index. An accepted start
        opens its buffer clear of the records of an earlier turn at the same
        number (backend.new_buffer). Its producer runs with the turn's
        observation in its context (running_observation), or None when the
        turn runs unobserved.

        On the Redis backend this process's memory is not the whole picture,
        since another replica may run the conversation's turn. After the
        checks above, start() takes the conversation's turn claim
        (turn_claim.claim_turn) before it opens the buffer, and raises
        TurnInProgress when another live run holds it. The stale-number check
        reads the turn index there (_stale_turn), and the claim's acquire
        reads it again in the transaction that takes the claim, so a start
        that waited for another replica's turn to end is still refused when
        that turn saved its question. Raises TurnClaimUnavailable when Redis
        cannot answer either, and when a Redis call fails or times out after
        the claim was taken (the buffer's open, the turn index write). Only
        the claim's winner writes the turn index, and every start refused
        after taking the claim releases it. A claim this process's own last
        turn still holds after its task ended is released here at once
        (turn_claim.claim_turn's ``ended_here``).
        """
        loop = asyncio.get_running_loop()
        lock = self._start_locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._start_locks[conversation_id] = lock
        async with lock:
            if self._closed:
                raise self._shutdown_refusal(conversation_id)
            existing = self._by_cid.get(conversation_id)
            if existing is not None and existing.is_answering:
                logger.info(
                    "Refused a second turn for conversation %s; turn %d is still answering.",
                    conversation_id, existing.turn_id,
                )
                raise TurnInProgress(conversation_id=conversation_id, turn_id=existing.turn_id)
            from cowork.streaming.backend import get_backend
            published = get_backend() == "redis"
            stale = await _stale_turn(
                conversation_id=conversation_id, turn_id=turn_id, existing=existing, shared=published,
            )
            if stale is not None:
                raise _stale_refusal(
                    conversation_id=conversation_id, turn_id=turn_id, saved_turn_id=stale, shared=published,
                )
            if existing is not None and existing.is_running and not existing.buffer.is_closed:
                # A final client frame is being written. Its reader can send
                # the next question before the separate terminal record lands.
                # Wait rather than refuse, and keep the old terminal out of a
                # successor's buffer when a refused turn reused its number.
                await asyncio.shield(asyncio.gather(existing.task, return_exceptions=True))
            lifecycle = lifecycle if lifecycle is not None else TurnLifecycle()
            claim: TurnClaim | None = None
            if published:
                claim = turn_claim.new_claim(
                    run_id=lifecycle.identity.run_id, turn_id=turn_id,
                    correlation_id=lifecycle.identity.correlation_id,
                )
                claimed = await turn_claim.claim_turn(
                    claim=claim, conversation_id=conversation_id,
                    ended_here=existing.run_id if existing is not None and not existing.is_running else None,
                )
                if claimed.outcome is turn_claim.AcquireOutcome.STALE:
                    raise _stale_refusal(
                        conversation_id=conversation_id, turn_id=turn_id, saved_turn_id=claimed.saved_turn_id,
                        shared=True,
                    )
                if claimed.outcome is turn_claim.AcquireOutcome.HELD:
                    raise claim_held_refusal(conversation_id=conversation_id, holder=claimed.holder)
            observation: TurnObservation | None = None
            try:
                buffer = await open_buffer()
                if published:
                    await _publish_run(
                        conversation_id=conversation_id, turn_id=turn_id, lifecycle=lifecycle,
                        org_id=org_id, user_id=user_id,
                    )
                # Before the producer starts, so its observers miss no frame.
                # A start refused below drops them unfed (TurnObservation.drop):
                # that turn never ran.
                observation = await observe_turn(context=TurnContext(
                    conversation_id=conversation_id, turn_id=turn_id, run_id=lifecycle.identity.run_id,
                    interactive=lifecycle.interactive, harness=lifecycle.harness, user_id=user_id, org_id=org_id,
                    picks=lifecycle.picks, wrap_up_attempt_id=lifecycle.wrap_up_attempt_id, tray_input=lifecycle.tray_input,
                ))
                if lifecycle.before_start is not None:
                    try:
                        await lifecycle.before_start()
                    except BaseException:
                        if published:
                            await _forget_unstarted_run(conversation_id, lifecycle.identity.run_id)
                        raise
                # close() may have run during any await above. No await from this
                # check to the registration below, so a shutdown that closed the
                # registry either refuses this turn here or finds it in _by_cid.
                if self._closed:
                    if published:
                        await _forget_unstarted_run(conversation_id, lifecycle.identity.run_id)
                    raise self._shutdown_refusal(conversation_id)
                if lifecycle.wrap_up_attempt_id is not None and self._pending_starts.get(conversation_id):
                    # A person's send goes before a Factory Stop's wrap-up turn (pending_start).
                    if published:
                        await _forget_unstarted_run(conversation_id, lifecycle.identity.run_id)
                    raise TurnInProgress(conversation_id=conversation_id, turn_id=None)
            except BaseException as exc:
                if observation is not None:
                    observation.drop()
                if claim is None:
                    raise
                await turn_claim.release_quietly(conversation_id=conversation_id, run_id=claim.run_id)
                from redis.exceptions import RedisError

                if isinstance(exc, (RedisError, TimeoutError)):
                    raise TurnClaimUnavailable(conversation_id=conversation_id) from exc
                raise
            if observation is not None:
                _observe_appends(buffer=buffer, observation=observation)
            # The producer's task copies this context, so the producer reads the observation (running_observation).
            observed = _running_observation.set(observation)
            try:
                task = asyncio.create_task(
                    self._run_bounded(produce(buffer), buffer, conversation_id, turn_id, lifecycle, claim=claim),
                    name=f"turn[{conversation_id}/{turn_id}]",
                )
            finally:
                _running_observation.reset(observed)
            handle = RunHandle(
                conversation_id=conversation_id,
                turn_id=turn_id,
                buffer=buffer,
                task=task,
                created_at_monotonic=loop.time(),
                org_id=org_id,
                user_id=user_id,
                # The SAME object the producer coroutine closed over, so
                # discard() can tell it to drop the turn on the floor.
                lifecycle=lifecycle,
                claim=claim,
            )
            task.add_done_callback(handle.note_ended)
            self._by_cid[conversation_id] = handle
            task.add_done_callback(lambda _task: _turn_ended(handle))
            if observation is not None:
                task.add_done_callback(lambda _task: _end_observation(observation=observation, lifecycle=lifecycle))
            return handle

    async def _run_bounded(
        self, producer_coro, buffer: StreamBuffer, conversation_id: str, turn_id: int,
        lifecycle: TurnLifecycle, *, claim: TurnClaim | None = None,
    ) -> None:
        """Run a producer under the idle bound (see module comment).

        On reap the producer is marked interrupted before cancellation. Its
        CancelledError handler persists a failure and seals the buffer, so a
        stalled answer never looks like a deliberate user Stop. An external
        cancel/discard cancels this wrapper and ``await task`` forwards it into
        the producer, so
        ``RunHandle.cancel``/``discard`` still work; a producer that raises on
        its own propagates unchanged.

        A turn that took a claim renews it beside the cancel watch
        (turn_claim.keep_claim) and releases it here once its stream has a
        terminal record, or once the turn was discarded. A turn that ends with
        its stream open keeps its claim: shutdown() releases it after sealing
        the stream, this process's next start() in the conversation releases
        it, and otherwise it lapses with its TTL.
        """
        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(producer_coro)
        reaped = False

        async def _watchdog() -> None:
            nonlocal reaped
            # The watchdog is a safety net, never a source of failure: an
            # unexpected error here must not touch the turn, so it fails open
            # (turn runs unbounded) and is logged rather than propagated.
            try:
                last_seq = buffer.latest_seq
                last_progress = loop.time()
                while True:
                    await asyncio.sleep(_IDLE_POLL_SECONDS)
                    seq = buffer.latest_seq
                    now = loop.time()
                    if seq != last_seq:
                        last_seq, last_progress = seq, now
                    elif answers.broker.awaits_answer(conversation_id=conversation_id):
                        # A question waiting on the person writes nothing, and
                        # More time can hold it past the bound: the wait counts
                        # as progress until its deadline passes.
                        last_progress = now
                    elif now - last_progress >= _MAX_TURN_IDLE_SECONDS:
                        reaped = True
                        lifecycle.timed_out = True
                        logger.warning(
                            "Turn for conversation %s (turn %d) made no progress for %ss; "
                            "producer cancelled and its buffer sealed.",
                            conversation_id, turn_id, _MAX_TURN_IDLE_SECONDS,
                        )
                        task.cancel()
                        return
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Idle watchdog for conversation %s (turn %d) failed; "
                    "turn runs unbounded.", conversation_id, turn_id,
                )

        watchdog = asyncio.ensure_future(_watchdog())
        from cowork.streaming.backend import get_backend
        from cowork.streaming.cancellation import watch_cancel
        cancel_watch = (
            asyncio.create_task(watch_cancel(task, buffer, lifecycle))
            if get_backend() == "redis" and not lifecycle.identity.remote else None
        )
        claim_keeper = (
            asyncio.create_task(turn_claim.keep_claim(
                claim=claim, conversation_id=conversation_id, buffer=buffer, lifecycle=lifecycle,
            ))
            if claim is not None else None
        )
        try:
            await task
        except asyncio.CancelledError:
            # A reap surfaces as the producer's cancellation. Unlike an external
            # cancel (which must propagate for RunHandle.cancel to observe), a
            # reap is already terminal — its buffer is sealed — so swallow it.
            if not reaped:
                raise
        finally:
            # Reap the watchdog without propagating its outcome — it must never
            # overwrite the turn's own result (including a cancellation
            # RunHandle.cancel is waiting to observe).
            watchdog.cancel()
            watchers = [watchdog]
            for watcher in (cancel_watch, claim_keeper):
                if watcher is not None:
                    watcher.cancel()
                    watchers.append(watcher)
            if claim is None:
                await asyncio.gather(*watchers, return_exceptions=True)
            else:
                from cowork.db.units import run_to_completion

                async def settle_claim() -> None:
                    # The keeper ends before the release, so no renewal of
                    # its lands after it.
                    await asyncio.gather(*watchers, return_exceptions=True)
                    if lifecycle.discarded_elsewhere:
                        await _remove_stream_deleted_elsewhere(buffer, conversation_id=conversation_id)
                    if buffer.is_closed or lifecycle.discarded:
                        await _end_claim(conversation_id=conversation_id, claim=claim, lifecycle=lifecycle)

                # One step a cancel cannot split: a Stop or a shutdown that
                # reaches this task while the watchers unwind would skip the
                # release otherwise.
                await run_to_completion(settle_claim())

    def get(self, conversation_id: str) -> Optional[RunHandle]:
        """Current handle (incl. recently-finished, useful for replay)."""
        return self._by_cid.get(conversation_id)

    async def cancel(self, conversation_id: str) -> bool:
        handle = self._by_cid.get(conversation_id)
        if handle is None:
            return False
        return await handle.cancel()

    def in_flight(self) -> list[RunHandle]:
        return [h for h in self._by_cid.values() if h.is_running]

    def discard(self, conversation_id: str) -> None:
        """Drop a conversation's handle AND stop its producer (sync, best-effort).

        Called after a turn delete: the buffered turn is stale (turn_id ==
        message count, so truncation makes the next turn reuse it), and the
        handle must not be tailed or reused. The dict pop is atomic; the async
        lock is skipped because a delete never races a *start* for the same id.

        A delete CAN race a running turn, though — since ask_user a turn may
        sit blocked on a question until its deadline, which More time can push
        out without limit, looking idle, which is exactly when a user edits or
        deletes an earlier message. Popping alone left that producer running
        against truncated history: its answer endpoint 404s (it gates on a
        registered handle) with no retry that can ever succeed, and it blocks
        to the deadline before resuming. So
        flag the turn as discarded and cancel it.

        Order matters: ``discarded`` is set BEFORE the cancel is scheduled, so
        the producer's ``except CancelledError`` handler can never observe
        ``False`` and persist rows into a history that no longer has room for
        them.

        Callers reach this from a threadpool thread (the delete endpoint is a
        sync ``def``, so there is no running loop here) — hence
        ``call_soon_threadsafe`` on the task's own loop rather than a bare
        ``cancel()``, which is not thread-safe.

        The turn's questions go with it, on the same loop, where every
        answer broker call runs (AnswerBroker.discard): an open one closes
        unanswered, and the closed ones' tombstones go. That runs before the
        cancel reaches the producer, so the question's own close in anton's
        ``elicit()`` finds nothing left to tombstone.
        """
        handle = self._by_cid.pop(conversation_id, None)
        if handle is None:
            return
        handle.lifecycle.discarded = True
        loop = handle.task.get_loop()
        if handle.task.done() and loop.is_closed():
            # Nothing runs on that loop again, the broker's calls included.
            return
        try:
            loop.call_soon_threadsafe(partial(answers.broker.discard, conversation_id=conversation_id))
            if not handle.task.done():
                loop.call_soon_threadsafe(handle.task.cancel)
        except RuntimeError:
            # Loop already closed (shutdown, or a test loop that outlived its
            # task): nothing is going to run this producer again anyway.
            logger.warning(
                "Could not cancel the discarded producer for conversation %s",
                conversation_id, exc_info=True,
            )

    async def shutdown(self, timeout_seconds: float = TURN_SHUTDOWN_GRACE_SECONDS) -> int:
        """Cancel every running turn so its partial answer persists instead of
        vanishing under a SIGKILL. Marks ``shutting_down`` before cancelling,
        same ordering rule as ``discard``.

        Cancelling a remote turn's relay stops only this server's side of it;
        the sandbox controller would run the sandbox turn on with nobody
        reading its replies. So each remote turn still answering first gets
        the controller's cancel flag, written as ``/cancel`` writes it
        (cancellation.request_cancel). ``cancel_run`` is not the way in: it
        refuses a turn already marked ``shutting_down``. Whatever the
        controller replies meanwhile, the relay's cancel branch sees
        ``shutting_down`` and saves the turn as interrupted.

        A task cancelled before its first step never runs its body, so a
        producer cancelled that early saves no question and writes no
        terminal record. Two loop passes before the cancel start the producer
        of a turn that registered just before this call. A turn whose task
        still ended with its stream open has the interrupted frame and
        terminal record written here.

        Bounded by ``timeout_seconds``, the flags and the unwinding together.
        A turn already marked ``shutting_down`` is skipped, so a second call
        leaves the turns the first one ended alone. Returns how many turns
        this call cancelled.
        """
        handles = [h for h in self.in_flight() if not h.lifecycle.shutting_down]
        if not handles:
            return 0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        for handle in handles:
            handle.lifecycle.shutting_down = True
            handle.lifecycle.shutdown_frame_deadline = deadline + SHUTDOWN_FRAME_SECONDS_PAST_GRACE
        # One pass starts the _run_bounded task of a turn that registered in
        # this loop pass, the next starts the producer task it creates.
        for _ in range(2):
            await asyncio.sleep(0)
        # The identity the turn captured when it started, not a settings read:
        # an in-process turn has no controller to stop. A turn that is only
        # saving its finished answer has nothing left running there.
        remote = [h for h in handles if h.lifecycle.identity.remote and h.is_answering]
        if remote:
            await _stop_controller_turns(remote, timeout_seconds=timeout_seconds)
        for handle in handles:
            handle.task.cancel()
        done, pending = await asyncio.wait(
            [h.task for h in handles], timeout=max(0.0, deadline - loop.time())
        )
        if pending:
            from cowork.streaming.backend import get_backend
            unfinished = {"event": "shutdown_turns_unfinished", "count": len(pending)}
            if get_backend() == "redis":
                logger.warning(
                    "Turns still unwinding past the shutdown budget; each saves if it finishes "
                    "before the process exits, and boot recovery does not read Redis buffers, so "
                    "one that never finishes keeps its question pending, and its stream stays "
                    "open until a reader's idle cut ends it.",
                    extra=unfinished,
                )
            else:
                logger.warning(
                    "Turns still unwinding past the shutdown budget; each saves if it finishes "
                    "before the process exits, and one that never finishes is sealed by the "
                    "next boot's recovery.",
                    extra=unfinished,
                )
        for task in done:
            if task.cancelled():
                continue
            exc = task.exception()
            if exc is not None:
                logger.error(
                    "Turn raised while unwinding for shutdown", exc_info=exc,
                )
        for handle in handles:
            if handle.task.done() and not handle.lifecycle.discarded and not handle.buffer.is_closed:
                await _seal_interrupted(handle)
                # The turn's own release found its stream open and kept the
                # claim. Released only once the seal wrote the terminal.
                if handle.claim is not None and handle.buffer.is_closed:
                    await _end_claim(
                        conversation_id=handle.conversation_id, claim=handle.claim,
                        lifecycle=handle.lifecycle,
                    )
        return len(handles)

    def reset(self) -> None:
        """Forget every handle without touching the producer tasks.

        For tests: this object is a process global, so a handle registered by
        one test stays visible to the next. Deliberately does NOT cancel the
        tasks — the caller owns those, and cancelling here would make a
        cleanup helper a scheduling side effect. Admits starts again after
        close(), for the same reason. Forgets the pending sends too.
        """
        self._by_cid.clear()
        self._pending_starts.clear()
        self._closed = False

    async def gc_finished(self, max_age_seconds: float = 300.0) -> int:
        """Drop handles whose producer finished > max_age ago. The buffer
        file stays on disk — only the in-memory handle is freed."""
        loop = asyncio.get_running_loop()
        now = loop.time()
        async with self._lock:
            stale = [
                cid for cid, h in self._by_cid.items()
                if not h.is_running and now - h.created_at_monotonic > max_age_seconds
            ]
            for cid in stale:
                self._by_cid.pop(cid, None)
        return len(stale)


# Single global instance per server process.
registry: RunRegistry = RunRegistry()


def discard_conversation(conversation_id: str) -> None:
    """Drop a conversation's in-memory handle AND its on-disk buffers.

    After a turn delete the buffered turns are stale — `turn_id == message count`
    is reused once the history is truncated, so a stale buffer would be tailed,
    reused, or replayed on the next send. Streaming owns these files; callers just
    ask for the conversation to be discarded.

    Deliberately drops ALL of the conversation's buffers, not only the truncated
    turns: buffers are just reconnect cache (the DB transcript is the source of
    truth on reload), so a whole-conversation wipe is both safe and simplest.

    This used to justify itself with "a delete never races an in-flight stream
    for the same conversation". That held only while a turn was always
    streaming: a user does not delete a message while the agent is visibly
    typing. Since `ask_user` a turn can be alive but idle until its question's
    deadline, which is precisely when a delete looks safe to the user, so the race is
    now normal, and `registry.discard` handles it by cancelling the producer
    and marking it discarded (see its docstring) before these files go away.

    On the Redis backend the turn may run on another replica, which
    `registry.discard` cannot reach. While the claim still names that run,
    before the index entry is forgotten, this writes its cancel flag with the
    `discarded` cause (_stop_the_turn_another_replica_runs).
    """
    from cowork.streaming.backend import get_backend, remove_conversation_buffers
    from cowork.streaming.turn_index import forget_turn_sync

    cid = str(conversation_id)
    handle = registry.get(cid)
    registry.discard(cid)
    # One deadline for every Redis call below, so a Redis that does not
    # answer holds the deleting thread for one call budget, not one per call.
    # A caller that discards many conversations opens one around them all
    # (ProjectService.delete_project), and this one ends no later than it.
    with redis_deadline(budget_s=SYNC_CALL_BUDGET_S):
        # First, and whatever the buffer removal below does: an entry stamped
        # with a saved question refuses sends at or below its turn number
        # (TurnIndexEntry.makes_stale), and the truncation brings the next
        # send back to that number. Left behind, it would also have
        # /in-flight keep naming a turn whose buffer is gone. Logs its own
        # failure. Only the Redis backend reads the index, so the file
        # backend has nothing to forget and reaches no Redis here.
        if get_backend() == "redis":
            _stop_the_turn_another_replica_runs(conversation_id=cid, handle=handle)
            forget_turn_sync(cid)
        try:
            remove_conversation_buffers(cid)
        except Exception:
            logger.warning(
                "Could not remove a deleted conversation's turn buffers.",
                exc_info=True,
                extra={"event": "turn_buffers_remove_failed", **log_context(conversation_id=cid)},
            )
        if handle is not None and handle.claim is not None:
            # Its stream is gone, so another replica would read the claim of
            # a finished turn as one whose first record has not landed yet.
            _release_claim_sync(conversation_id=cid, claim=handle.claim)


def _stop_the_turn_another_replica_runs(*, conversation_id: str, handle: RunHandle | None) -> None:
    """Write the cancel flag, with the ``discarded`` cause, of the run that
    holds a deleted conversation's claim when this process does not run it.

    That run reads the cause when the cancel reaches it, from its cancel
    watch (cancellation.watch_cancel) or, for a remote turn, from the
    controller's cancel reply. It then stops as a local delete stops a turn:
    it saves nothing into the deleted history, writes no terminal record,
    deletes the stream records it wrote after the delete, and releases its
    claim, so the next send is admitted. Its sandbox turn stops
    on the same flag. A failure is logged: that run then answers on, and every
    replica refuses a send into the conversation until it ends.
    """
    from cowork.streaming.cancellation import request_cancel_sync

    try:
        holder = turn_claim.read_claim_sync(conversation_id=conversation_id)
        if holder is None or holder.correlation_id is None:
            return
        if handle is not None and handle.claim is not None and handle.claim.run_id == holder.run_id:
            return  # registry.discard stopped it
        request_cancel_sync(holder.correlation_id, reason=DISCARDED_CANCEL_REASON)
    except Exception:
        logger.warning(
            "Could not stop the turn another replica runs in a deleted conversation; "
            "sends into it are refused until that turn ends.",
            exc_info=True,
            extra={"event": "turn_discard_cancel_failed", **log_context(conversation_id=conversation_id)},
        )


def _release_claim_sync(*, conversation_id: str, claim: TurnClaim) -> None:
    """Release a discarded turn's claim. Logged on failure; the claim then
    lapses with its TTL, and the turn's own task releases it as it ends."""
    try:
        turn_claim.release_sync(conversation_id=conversation_id, run_id=claim.run_id)
    except Exception:
        logger.warning(
            "Could not release a deleted turn's claim; it lapses with its TTL.",
            exc_info=True,
            extra={
                "event": "turn_claim_release_failed", "run_id": claim.run_id,
                **log_context(conversation_id=conversation_id),
            },
        )
