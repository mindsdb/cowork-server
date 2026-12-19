"""Server-Sent Events wire format."""
import asyncio
import json
from collections.abc import AsyncGenerator, Container
from contextlib import aclosing
from typing import Any, NamedTuple


def sse_frame(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


class SseFrame(NamedTuple):
    """One parsed frame: its ``event:`` type and its ``data:`` JSON object."""

    event_type: str
    data: dict[str, Any]


def parse_sse_frame(*, frame: object, event_types: Container[str]) -> SseFrame | None:
    """The ``event:`` type and ``data:`` JSON object of a frame ``sse_frame``
    built, when its type is one of ``event_types``; None for any other frame.
    The event line comes first, so a frame of another type is never parsed."""
    if not isinstance(frame, str):
        return None
    head, _, body = frame.strip().partition("\n")
    if not head.startswith("event: "):
        return None
    event_type = head[len("event: "):].strip()
    if not event_type or event_type not in event_types:
        return None
    payload = "\n".join(line[len("data:"):].strip() for line in body.split("\n") if line.startswith("data:"))
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    return SseFrame(event_type=event_type, data=data)


# A card waiting on a human produces no events, so the stream can be quiet for
# the whole question timeout. Cloudflare (proxied, in the path for every cloud
# instance) drops quiet connections; its documented threshold covers
# time-to-first-byte rather than mid-stream idle, so the exact mid-stream bound
# is unpublished. 20 s is chosen to be below any plausible one — Cloudflare's
# own published timeouts start at 100 s and no proxy in common use idles out
# under 30 s — and sits inside the design's 15-30 s window. If a stream is ever
# observed dropping mid-question in the cloud, the thing to measure is the
# elapsed time between the last byte written and the disconnect, at the edge;
# do not tune this value from a local test, where no proxy is in the path.
SSE_KEEPALIVE_SECONDS = 20.0


def sse_from_buffer(
    buffer, from_seq: int = 0, *, watching: tuple[str, int] | None = None,
) -> AsyncGenerator[str, None]:
    """``_sse_from_buffer``. With ``watching`` (conversation id, turn id) the
    reader also counts as watching that turn while it streams, which holds
    back the turn's "task finished" push (cowork.streaming.watchers). Where
    push is off nothing reads that signal, so the stream skips recording it."""
    if watching is None or not _push_reads_watchers():
        return _sse_from_buffer(buffer, from_seq)
    return _watched_sse_from_buffer(buffer, from_seq, watching)


def _push_reads_watchers() -> bool:
    from cowork.services.push.dispatch import push_enabled

    return push_enabled()


async def _watched_sse_from_buffer(
    buffer, from_seq: int, watching: tuple[str, int],
) -> AsyncGenerator[str, None]:
    from cowork.streaming import watchers

    async with watchers.watch(*watching) as held:
        # aclosing: closing this generator closes the inner one at once, so
        # its own finally (which settles the prefetch) runs before the watch
        # is released.
        async with aclosing(_sse_from_buffer(buffer, from_seq, held)) as frames:
            async for frame in frames:
                yield frame


async def _sse_from_buffer(buffer, from_seq: int = 0, held=None) -> AsyncGenerator[str, None]:
    """Serialize a turn buffer to the SSE wire, replaying from ``from_seq``
    then live-tailing. Used by both the initial POST /responses stream
    (from_seq=0) and reconnects via GET /responses/tail. The terminal record
    ends the stream — the harness's own response.completed/failed frame was
    already written as a normal record. User Stop has no such frame, so its
    terminal is turned into ``response.cancelled`` here.

    Emits a comment heartbeat whenever the buffer has been quiet for
    ``SSE_KEEPALIVE_SECONDS``, so an intermediary cannot mistake a pending
    ask_user card for a dead connection.

    Prefetch semantics: unlike a plain ``async for``, this loop keeps one
    ``__anext__()`` in flight while the current record is being yielded, so it
    runs one record ahead of the wire. That is safe only because
    ``buffer.tail(from_seq)`` is replayable — if the consumer goes away and a
    prefetched record is discarded unrendered, the client reconnects via
    ``GET /responses/tail`` from its last rendered seq and the record is
    replayed. Do not introduce a non-replayable source under this loop.
    """
    records = buffer.tail(from_seq).__aiter__()
    pending = asyncio.ensure_future(records.__anext__())
    try:
        while True:
            try:
                rec = await asyncio.wait_for(
                    asyncio.shield(pending), timeout=SSE_KEEPALIVE_SECONDS
                )
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue
            except StopAsyncIteration:
                return
            # Checked BEFORE prefetching: the terminal record ends the stream,
            # so scheduling another __anext__() here would only be cancelled.
            if rec.is_terminal:
                if held is not None:
                    held.saw_end = True
                if rec.data.get("reason") == "cancelled":
                    yield sse_frame("response.cancelled", {"type": "response.cancelled"})
                return
            pending = asyncio.ensure_future(records.__anext__())
            sse = rec.data.get("sse")
            if sse:
                yield sse
    finally:
        # Let the cancellation actually land before closing. Task.cancel() is
        # asynchronous, so closing immediately after it hits the underlying async
        # generator while ag_running_async is still set, and aclose() raises
        # "RuntimeError: aclose(): asynchronous generator is already running" —
        # which then REPLACES the CancelledError on the real disconnect path
        # (StreamingResponse cancels this task), leaving the iterator open.
        pending.cancel()
        # Narrower than suppress(BaseException) and exactly as wide as needed:
        # asyncio.wait() returns (done, pending) *sets* and never re-raises the
        # awaited task's exception, so nothing the prefetch did can surface
        # here. The only reachable exception is a cancellation of the enclosing
        # task arriving during this await — swallowing that is deliberate, so
        # that aclose() below still runs.
        cancelled: asyncio.CancelledError | None = None
        try:
            await asyncio.wait([pending])
        except asyncio.CancelledError as exc:
            cancelled = exc
        aclose = getattr(records, "aclose", None)
        if aclose is not None:
            await aclose()
        # ...but do not LOSE it. Task.__step has already cleared must_cancel by
        # the time we catch it, so on the normal-exhaustion path the generator
        # would return cleanly, the consumer's `async for` would end normally,
        # and the cancellation would vanish. Re-raise now that the iterator is
        # closed.
        if cancelled is not None:
            raise cancelled
