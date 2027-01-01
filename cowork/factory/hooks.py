"""The desktop Unix-socket hook endpoint and its ordered adapter queue."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Literal
from weakref import WeakValueDictionary

from fastapi import FastAPI, HTTPException, Request
from pydantic import JsonValue, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from starlette.requests import ClientDisconnect

from cowork.capability_tokens import CapabilityRecord, live_hook_sessions
from cowork.factory.claude_permission_asks import ClaudePermissions, HookReply
from cowork.factory.codex_hook_inputs import CODEX_HOOK_INPUT, CodexHook, CodexHookInput, hook_key
from cowork.factory.codex_hook_inputs import SessionStart as CodexSessionStart
from cowork.factory.contract import HostedHarness
from cowork.factory.draft_prs import DRAFT_PR_HOOK_TOOL, DraftPrHookCheck, check_draft_hook
from cowork.factory.credentials import HOOKS_PATH, SEND_GATE_PATH, SocketCapabilityMiddleware
from cowork.factory.hook_inputs import HOOK_INPUT, ClaudeHook, PermissionRequest, UserPromptSubmit, source_event_id
from cowork.factory.mcp import router as mcp_router
from cowork.factory.mcp_hooks import WRONG_AGENT, refuse_wrong_agent
from cowork.factory.mcp_hooks import router as mcp_hooks_router
from cowork.factory.send_gate import SendGateAnswer, SendGateRequest, decide_send
from cowork.streaming.disconnect import DisconnectWatch

if TYPE_CHECKING:
    from cowork.factory.hook_timings import HookTimingWriter

logger = logging.getLogger(__name__)

MAX_HOOK_BYTES = 4 * 1024 * 1024
# Bound both tiny hooks and heavily populated tool results while a consumer is
# catching up. Report overload before accepting a hook or reserving its retry ID.
_MAX_QUEUED_HOOKS = 4096
_MAX_QUEUED_BYTES = 64 * 1024 * 1024
# CLI hooks in the user's profile can still be running after Cowork's hook returns.
# Only the same launch waits. When evidence stays unavailable the adapter retains the open mail turn.
_FEEDBACK_TIMEOUT = 10.0
_FEEDBACK_RECHECK = 0.2


@dataclass(frozen=True)
class ReceivedHook:
    capability: CapabilityRecord
    payload: ClaudeHook | CodexHook
    received_at: datetime
    #: ``perf_counter()`` at ``received_at``; None for a hook no socket received.
    received_clock: float | None = None
    #: Only the sidecar sets this after a mail feedback admission commits.
    feedback_admitted: bool = False
    feedback_origin: Literal["native", "human", "unknown"] | None = None

    draft_check: DraftPrHookCheck | None = None
    #: The ask rules this request's switch to auto mode adds (``claude_permission_asks.switch_asks``), or None when its
    #: card offers no switch.
    auto_mode_asks: tuple[str, ...] | None = None

    def check_draft(self) -> ReceivedHook:
        """Before the shared queue, with only this session's admission lock held."""
        scope = self.capability.scope
        if (self.draft_check is None and scope is not None and isinstance(self.payload, PermissionRequest)
                and self.payload.tool_name == DRAFT_PR_HOOK_TOOL):
            check = check_draft_hook(session_id=self.capability.session_id, scope=scope, fields=self.payload.tool_input)
            return replace(self, draft_check=check)
        return self

    def answered_at(self) -> datetime:
        """When the sidecar answers the hook if it answers now: its receipt
        plus the time it has waited and run since, on ``received_at``'s
        clock. Claude Code waits for every hook's answer before it absorbs or
        drains its queue. A hook no socket received answers at its receipt."""
        if self.received_clock is None:
            return self.received_at
        return self.received_at + timedelta(seconds=max(0.0, perf_counter() - self.received_clock))

    def relay_started_at(self) -> datetime | None:
        """When the hook's shim started (``HookInput.started_at``),
        and never after the hook's receipt, since both read one machine
        clock; None when the relay sent no start."""
        started = self.payload.started_at
        return None if started is None else min(started, self.received_at)


@dataclass(frozen=True)
class HookTiming:
    """One handled hook's time, which ``HookTimingWriter`` keeps in ``factory_hook_timings``."""

    received_at: datetime
    #: The hook's owner, its capability's ``SessionScope.user_id``: an id, never text.
    user_id: str
    #: The harness whose hook input the body was read as.
    harness: HostedHarness
    #: The hook's event name, such as ``PostToolUse``.
    kind: str
    #: From the hook's receipt to its stored commit, including its wait behind
    #: the session's earlier hooks and the store's lock, and before any wait for
    #: a person. A Codex SessionStart's time also holds the build of its memory.
    handling_ms: float


class HookStorageUnavailable(HTTPException):
    """The 503 for a hook whose store, or whose session's earlier prompt
    submit's store, failed. Either can follow a long wait, so the hook's time
    still counts."""

    def __init__(self) -> None:
        super().__init__(status_code=503, detail="Hook storage unavailable")


PermissionHandler = Callable[[ReceivedHook], Awaitable[dict[str, JsonValue]]]


async def _held_answer(wait: HookReply) -> dict[str, JsonValue]:
    """The JSON the hook prints for its held dialog: the answer, or nothing, which leaves the dialog to the terminal."""
    decided = await wait.wait()
    return {} if decided is None else decided.body()


async def _release_after_admission(operation: asyncio.Task[tuple[bool, HookReply | None]]) -> None:
    _, opened = await operation
    if opened is not None:
        await opened.disconnect()


@dataclass
class QueuedHook:
    hook: ReceivedHook
    size: int
    committed: asyncio.Future[tuple[bool, HookReply | None]] | None


class HookReceiver:
    """One receiver per socket and organization store, on its listener's loop."""

    def __init__(
        self, *, permission_handler: PermissionHandler | None = None,
        consumer: Callable[[ReceivedHook], bool | tuple[bool, HookReply | None]] | None = None,
        admit_feedback: Callable[[ReceivedHook], bool] | None = None,
        timing_writer: HookTimingWriter | None = None,
    ) -> None:
        self._admit_feedback = admit_feedback
        self._feedback: dict[tuple[str, int], tuple[asyncio.Event, asyncio.Task[None]]] = {}
        self._closing = False
        self.permission_handler = permission_handler
        self._consumer = consumer
        self._drain_task: asyncio.Task[None] | None = None
        self._queue: asyncio.Queue[QueuedHook] = asyncio.Queue(maxsize=_MAX_QUEUED_HOOKS)
        self._queued_bytes = 0
        self._seen: dict[str, set[bytes]] = {}
        self._next_prune = 0.0
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        #: Keeps each hook's time in the store, off the hook's response path: the
        #: receiver only queues the sample, and the writer's task writes it about a
        #: second later, so a held PermissionRequest's row can land before its
        #: answer. None keeps no times.
        self._timing_writer = timing_writer

    async def next_hook(self) -> ReceivedHook:
        """Take the oldest admitted, nonduplicate hook across all sessions."""
        item = await self._queue.get()
        self._queued_bytes -= item.size
        return item.hook

    def defer_feedback(self, hook: ReceivedHook, *, recovered: bool = False) -> None:
        """Observe an acknowledged, durable submit without occupying the socket's shared consumer."""
        key = (hook.capability.session_id, hook.capability.scope.launch_seq)
        previous = self._feedback.get(key)
        observed = asyncio.Event()

        async def settle() -> None:
            from cowork.factory.claude_hook_adapter import feedback_origin
            from cowork.factory.claude_mail_feedback import feedback_transcript

            assert self._consumer is not None
            if previous is not None:  # A restart may recover multiple receipts in order.
                await asyncio.shield(previous[1])
            age = max(0.0, (datetime.now(UTC) - hook.received_at).total_seconds()) if recovered else 0.0
            deadline = monotonic() + max(0.0, _FEEDBACK_TIMEOUT - age)
            can_read = feedback_transcript(hook.payload) is not None
            while True:
                if self._closing:
                    return  # Keep the durable receipt for the next listener.
                origin = await asyncio.to_thread(feedback_origin, hook) if can_read else "unknown"
                remaining = deadline - monotonic()
                if not can_read or origin != "unknown" or remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(observed.wait(), min(_FEEDBACK_RECHECK, remaining))
                    observed.clear()
                except TimeoutError:
                    pass
            await asyncio.to_thread(self._consumer, replace(hook, feedback_origin=origin))

        task = asyncio.create_task(settle())
        self._feedback[key] = observed, task

        def finished(done: asyncio.Task[None]) -> None:
            if done.cancelled():
                return  # The durable submit survives shutdown.
            if (error := done.exception()) is not None:
                logger.error("Could not settle an admitted hook (%s)", type(error).__name__)
                return  # Later hooks must not overtake an uncommitted submit.
            if self._feedback.get(key) == (observed, done):
                del self._feedback[key]

        task.add_done_callback(finished)

    async def stop_feedback(self) -> None:
        self._closing = True
        tasks = [task for _, task in self._feedback.values()]
        for observed, _ in self._feedback.values():
            observed.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def stop_timings(self) -> None:
        """Write the queued timings, for a bounded time, before the store closes."""
        if self._timing_writer is not None:
            await self._timing_writer.stop()

    def _record_timing(self, *, hook: ReceivedHook, started: float) -> None:
        """Queue ``hook``'s time, from ``started`` at its receipt to now, for the store."""
        scope = hook.capability.scope
        # The socket's middleware refuses a hook whose capability has no scope
        # (``credentials._authorize``), so every handled hook has an owner.
        if self._timing_writer is None or scope is None:
            return
        self._timing_writer.record(HookTiming(
            received_at=hook.received_at, user_id=scope.user_id,
            harness="codex_tab" if isinstance(hook.payload, CodexHookInput) else "claude_code",
            kind=hook.payload.hook_event_name, handling_ms=(perf_counter() - started) * 1000,
        ))

    async def _drain(self) -> None:
        # Each HTTP request waits for its own write. A bad write leaves the
        # next request and a retry free to commit.
        assert self._consumer is not None
        while not self._queue.empty():
            item = self._queue.get_nowait()
            assert item.committed is not None
            try:
                if self._admit_feedback is not None and isinstance(item.hook.payload, UserPromptSubmit):
                    from cowork.factory.claude_hook_adapter import feedback_candidate

                    if feedback_candidate(item.hook) is not None and await asyncio.to_thread(self._admit_feedback, item.hook):
                        self.defer_feedback(replace(item.hook, feedback_admitted=True))
                        if not item.committed.done():
                            item.committed.set_result((True, None))
                        continue
                accepted = await asyncio.to_thread(self._consumer, item.hook)
            except Exception:
                if item.committed.done():
                    logger.exception("Could not settle an admitted hook")
                else:
                    logger.exception("Could not store a hook", extra={
                        "event": "operation_failed", "operation": "store_hook",
                        "session_id": item.hook.capability.session_id,
                    })
                    item.committed.set_exception(HookStorageUnavailable())
            else:
                if not item.committed.done():
                    item.committed.set_result((accepted, None) if isinstance(accepted, bool) else accepted)
            finally:
                self._queued_bytes -= item.size

    async def _admit(self, hook: ReceivedHook, size: int, db_uri: str) -> tuple[bool, HookReply | None]:
        # The production consumer deduplicates with the write, including
        # after restart. A standalone queue has only its in-memory keys.
        session_id = hook.capability.session_id
        if self._closing:
            raise HTTPException(status_code=503, detail="Hook listener is stopping")
        scope = hook.capability.scope
        key = (session_id, scope.launch_seq if scope is not None else None)
        pending = self._feedback.get(key)
        if pending is not None and pending[1].done() and pending[1].exception() is not None:
            # A transient store failure left this launch's source receipt intact. Reload and retry it.
            from cowork.factory.claude_mail_feedback import pending_feedback

            del self._feedback[key]
            for retry in await asyncio.to_thread(pending_feedback, db_uri, launch_seq=key[1]):
                self.defer_feedback(retry, recovered=True)
            pending = self._feedback.get(key)
        if pending is not None:
            # This runs under the *session's* admission lock, before occupying the organization queue.
            # A following native hook can expose freshly flushed evidence and must commit after the submit.
            observed, settlement = pending
            observed.set()
            try:
                await asyncio.shield(settlement)
            except Exception as error:
                raise HookStorageUnavailable() from error
            if self._closing:
                raise HTTPException(status_code=503, detail="Hook listener is stopping")
        digest = None
        if self._consumer is None:
            now = monotonic()
            if now >= self._next_prune:
                live = live_hook_sessions(db_uri=db_uri)
                for expired in self._seen.keys() - live:
                    del self._seen[expired]
                self._next_prune = now + 60
            if isinstance(hook.payload, CodexHookInput):
                event_id = hook_key(payload=hook.payload, launch_seq=hook.capability.scope.launch_seq)
            else:
                event_id = source_event_id(hook.payload)
            if event_id is not None:
                digest = hashlib.sha256(event_id.encode()).digest()
                if digest in self._seen.get(session_id, ()):
                    return False, None

        elif isinstance(hook.payload, PermissionRequest) and hook.payload.tool_name == DRAFT_PR_HOOK_TOOL:
            hook = await asyncio.to_thread(hook.check_draft)

        if self._queue.full() or self._queued_bytes + size > _MAX_QUEUED_BYTES:
            raise HTTPException(status_code=503, detail="Hook queue is full")
        committed = asyncio.get_running_loop().create_future() if self._consumer is not None else None
        self._queue.put_nowait(QueuedHook(hook, size, committed))
        self._queued_bytes += size
        if committed is not None:
            if self._drain_task is None or self._drain_task.done():
                self._drain_task = asyncio.create_task(self._drain())
            # A disconnected waiter can cancel its future. The worker still commits the observation.
            return await committed
        if digest is not None:
            self._seen.setdefault(session_id, set()).add(digest)
        return True, None

    async def handle(self, request: Request, *, db_uri: str, account_home: Path | None = None) -> dict[str, JsonValue]:
        capability: CapabilityRecord = request.state.capability
        received_at = datetime.now(UTC)
        started = perf_counter()
        # Queue in arrival order for this Cowork session even if the first
        # request's body arrives in several chunks. No decision waits here.
        lock = self._locks.setdefault(capability.session_id, asyncio.Lock())
        async with lock:
            body = await _read_hook_body(request)
            try:
                adapter = CODEX_HOOK_INPUT if capability.scope and capability.scope.harness == "codex_tab" else HOOK_INPUT
                payload = adapter.validate_json(body)
            except ValidationError:
                # Pydantic's input/context can contain the prompt or tool input.
                raise HTTPException(status_code=422, detail="Invalid hook input") from None
            hook = ReceivedHook(capability=capability, payload=payload, received_at=received_at, received_clock=started)
            operation = asyncio.create_task(self._admit(hook, len(body), db_uri))
            del body
            try:
                admitted, wait = await asyncio.shield(operation)
            except asyncio.CancelledError:
                # Keep the per-session lock through both persistence and
                # release, even if shutdown cancels this request a second time.
                cleanup = asyncio.create_task(_release_after_admission(operation))
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        continue
                cleanup.result()
                raise
            except HookStorageUnavailable:
                # Its store, or its session's earlier prompt submit's store,
                # failed, perhaps after a long wait, and the hook is answered,
                # so its time counts as a stored hook's does.
                self._record_timing(hook=hook, started=started)
                raise

        handler = self.permission_handler
        if wait is None and isinstance(payload, CodexSessionStart) and account_home is not None:
            from cowork.factory.codex_hook_adapter import session_start_memory

            try:
                memory = await asyncio.to_thread(session_start_memory, hook=hook, account_home=account_home, limit=MAX_HOOK_BYTES)
            finally:
                # Codex waits for this answer, so the hook's time holds the memory's build.
                self._record_timing(hook=hook, started=started)
            return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": memory}} if memory else {}
        # The time stops here, before a held hook's wait for the person, which can take hours.
        self._record_timing(hook=hook, started=started)
        if wait is not None:
            response = _held_answer(wait)
        elif admitted and isinstance(payload, PermissionRequest) and handler is not None:
            response = handler(hook)
        else:
            return {}
        watch = DisconnectWatch(request.receive)
        try:
            return await watch.prepare(response)
        except ClientDisconnect:
            if wait is not None:
                await wait.disconnect()
            return {}
        except asyncio.CancelledError:
            if wait is not None:
                await wait.disconnect()
            raise
        finally:
            await watch.close()


async def _read_hook_body(request: Request) -> bytearray:
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal():
            raise HTTPException(status_code=400, detail="Invalid Content-Length")
        significant = length.lstrip("0")
        if len(significant) > len(str(MAX_HOOK_BYTES)) or (significant and int(significant) > MAX_HOOK_BYTES):
            raise HTTPException(status_code=413, detail="Hook exceeds 4 MiB")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_HOOK_BYTES:
            raise HTTPException(status_code=413, detail="Hook exceeds 4 MiB")
        body.extend(chunk)
    return body


def create_hook_app(
    *, db_uri: str, receiver: HookReceiver | None = None, account_home: Path | None = None, keep_timings: bool = False,
) -> FastAPI:
    """Mount only the private capability routes. Bind this app to the checked Unix socket.

    ``keep_timings`` gives the receiver this function makes a writer that keeps
    each hook's timing in ``db_uri``, whose factory lineage must have run."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    if receiver is None:
        from cowork.factory.claude_hook_adapter import store_hook_with_permissions
        from cowork.factory.claude_mail_feedback import admit_feedback
        from cowork.factory.codex_hook_adapter import store_hook as store_codex_hook
        from cowork.factory.hook_timings import HookTimingWriter

        permissions = ClaudePermissions(db_uri)

        def store(hook: ReceivedHook) -> tuple[bool, HookReply | None]:
            if isinstance(hook.payload, CodexHookInput):
                return store_codex_hook(hook=hook), None
            return store_hook_with_permissions(hook, permissions=permissions)

        receiver = HookReceiver(
            consumer=store, admit_feedback=admit_feedback,
            timing_writer=HookTimingWriter(db_uri=db_uri) if keep_timings else None,
        )
    hook_receiver = receiver
    app.state.hook_receiver = hook_receiver
    app.add_middleware(SocketCapabilityMiddleware, db_uri=db_uri)
    app.include_router(mcp_router)
    app.include_router(mcp_hooks_router)

    @app.post(HOOKS_PATH, response_model=None)
    async def receive_hook(request: Request) -> dict[str, JsonValue]:
        return await hook_receiver.handle(request, db_uri=db_uri, account_home=account_home)

    @app.post(SEND_GATE_PATH)
    async def receive_send(request: Request) -> SendGateAnswer:
        # The desktop's hook refuses the message on any answer but 200, so every failure here keeps it unsent.
        capability: CapabilityRecord = request.state.capability
        scope = capability.scope
        assert scope is not None
        if scope.harness != "claude_code":
            await refuse_wrong_agent(request, capability)
            raise HTTPException(status_code=403, detail=WRONG_AGENT)
        body = await _read_hook_body(request)
        try:
            send = SendGateRequest.model_validate_json(body)
        except ValidationError:
            # Pydantic's input can contain the names the agent wrote.
            raise HTTPException(status_code=422, detail="Invalid send") from None
        try:
            return await asyncio.to_thread(decide_send, scope=scope, session_id=capability.session_id, request=send)
        except SQLAlchemyError as error:
            logger.error("Could not decide a message to a Claude Code session (%s)", type(error).__name__)
            raise HookStorageUnavailable() from None

    return app
