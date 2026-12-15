"""Turn observers (cowork.streaming.turn_observers): what RunRegistry.start
hands a registered factory's observer for every in-process turn.

- Every SSE frame the turn's buffer writes of a type the observer names,
  parsed, except the model-wait ticker's and the preview checker's
  live-only frames and a record the buffer refused. A frame no observer
  names is never parsed.
- No factory is asked about a turn no person runs, and a factory slower
  than the bound leaves the turn unobserved.
- Exactly one on_end, with the ending read from the terminal record and the
  turn's flags: completed, cancelled (Stop), error, shutdown (the server's
  quit or restart), interrupted (watchdog, stall) and discarded (a delete,
  or a start the registry refused after the factories built the observers).
- A factory or observer that fails never touches the turn.
- A factory registered twice is asked once, and one unregistered is not
  asked at all.
- Both places that start a turn go through it: ResponsesHandler.handle and
  its direct answer, _handle_direct_response.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
from datetime import datetime, timezone
from functools import partial
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest

import cowork.handlers.responses as responses_mod
from cowork.handlers.response_routing import DELEGATED_AGENTIC, DIRECT_CONTEXT, RouteDecision
from cowork.handlers.responses import ResponsesHandler
from cowork.schemas.responses import ResponsesRequest
from cowork.server import create_app
from cowork.streaming import registry, sse_frame
from cowork.streaming import sse as sse_module
from cowork.streaming import turn_observers
from cowork.streaming.buffer import FileStreamBuffer, read_records
from cowork.streaming.liveness import model_wait_sse
from cowork.streaming.registry import RunRegistry, ServerShuttingDown, TurnLifecycle
from cowork.streaming.turn_observers import (
    ASK_USER_EXTENDED_EVENT,
    TurnContext,
    TurnOutcome,
    TurnPicks,
    extend_live_frame,
    observe_turn,
    register_turn_observer_factory,
    turn_ending,
    unregister_turn_observer_factory,
)

from _fakes import PausedHarness, opens
from _turn_hooks import isolated_hooks

# The submodule name is shadowed on the package by the `registry` instance.
_REGISTRY_MODULE = sys.modules["cowork.streaming.registry"]

CID = "conv-observed"


#: Every frame type these tests write, so a recorder sees each frame it is handed.
_ALL_TYPES = frozenset({
    "response.created", "response.in_progress", "response.artifact_check", "response.output_text.delta",
    "response.ask_user", "response.completed", "response.failed", ASK_USER_EXTENDED_EVENT,
})


class _Recorder:
    """An observer that keeps what it was handed."""

    def __init__(self, context: TurnContext, *, frame_types: frozenset[str] = _ALL_TYPES) -> None:
        self.context = context
        self.frame_types = frame_types
        self.frames: list[tuple[str, dict]] = []
        self.endings: list[str] = []

    def on_frame(self, *, event_type: str, data: dict) -> None:
        self.frames.append((event_type, data))

    def on_end(self, *, outcome: TurnOutcome) -> None:
        self.endings.append(outcome.ending)

    @property
    def event_types(self) -> list[str]:
        return [event_type for event_type, _data in self.frames]


@pytest.fixture(autouse=True)
def _isolated():
    with isolated_hooks():
        yield
    registry.reset()


@pytest.fixture(autouse=True)
def _observer_logger_on():
    """Keep this module's logger on, so caplog reads its records. An earlier test in the worker that runs the app's
    migrations leaves it disabled, because cowork/db/alembic/env.py calls fileConfig() with its default
    disable_existing_loggers=True. Same trap as tests/test_turn_errors.py's ``_records_from``."""
    logger = logging.getLogger(turn_observers.__name__)
    disabled = logger.disabled
    logger.disabled = False
    yield
    logger.disabled = disabled


def _recording(*, seen: list[_Recorder], frame_types: frozenset[str] = _ALL_TYPES):
    """A factory that gives every turn a recorder of ``frame_types`` and keeps it in ``seen``."""

    def factory(context: TurnContext) -> _Recorder:
        recorder = _Recorder(context, frame_types=frame_types)
        seen.append(recorder)
        return recorder

    return factory


@pytest.fixture()
def observed() -> list[_Recorder]:
    """Every turn started from here on gets a recorder."""
    seen: list[_Recorder] = []
    register_turn_observer_factory(factory=_recording(seen=seen))
    return seen


def _frame(*, event_type: str, **data) -> dict:
    return {"sse": sse_frame(event_type, {"type": event_type, **data})}


async def _start(*, runs: RunRegistry, tmp_path, produce, lifecycle: TurnLifecycle | None = None):
    buffer = FileStreamBuffer(tmp_path / "turn.jsonl")
    return await runs.start(
        conversation_id=CID, turn_id=4, open_buffer=opens(buffer), produce=produce,
        org_id="org-1", user_id="user-1", lifecycle=lifecycle or TurnLifecycle(),
    )


async def _ended(*, handle) -> None:
    await asyncio.wait_for(asyncio.gather(handle.task, return_exceptions=True), timeout=5)
    # The observation's done callback was added before this wait's own.
    await asyncio.sleep(0)


# ── frames and endings ────────────────────────────────────────────────


async def test_an_observer_gets_each_frame_and_one_completed_ending(tmp_path, observed):
    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created", harness="anton", run_id="r"))
        await buffer.append("sse", {"sse": model_wait_sse(message="Still working", waited_s=20.0)})
        await buffer.append("sse", _frame(event_type="response.artifact_check", check_id="c", artifact_slug="s", timeout_s=30))
        await buffer.append("sse", _frame(event_type="response.output_text.delta", delta="hi"))
        await buffer.close("completed")

    runs = RunRegistry()
    handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce, lifecycle=TurnLifecycle(harness="anton"))
    await _ended(handle=handle)

    (recorder,) = observed
    assert recorder.event_types == ["response.created", "response.output_text.delta"]
    assert recorder.frames[0][1]["harness"] == "anton"
    assert recorder.frames[1][1]["delta"] == "hi"
    assert recorder.endings == ["completed"]
    # The context names the harness the request picked, from the turn's lifecycle.
    assert recorder.context == TurnContext(
        conversation_id=CID, turn_id=4, run_id=handle.run_id, interactive=True, harness="anton",
        user_id="user-1", org_id="org-1",
    )
    # The buffer keeps its own type and writes every record, the skipped
    # frames and the terminal record included.
    assert type(handle.buffer) is FileStreamBuffer
    records = list(read_records(tmp_path / "turn.jsonl"))
    assert len(records) == 5 and records[-1].is_terminal


async def test_a_stop_ends_the_turn_as_cancelled(tmp_path, observed):
    started = asyncio.Event()

    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await buffer.close("cancelled")
            raise

    runs = RunRegistry()
    handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce)
    await asyncio.wait_for(started.wait(), timeout=5)
    assert await handle.cancel() is True
    await _ended(handle=handle)

    assert observed[0].endings == ["cancelled"]


async def test_a_failed_turn_ends_as_error(tmp_path, observed):
    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.failed", code="provider_auth", error="No key"))
        await buffer.close("error")

    runs = RunRegistry()
    handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce)
    await _ended(handle=handle)

    assert observed[0].event_types == ["response.failed"]
    assert observed[0].endings == ["error"]


async def test_a_watchdog_reap_ends_the_turn_as_interrupted(tmp_path, observed, monkeypatch):
    """The producer writes no terminal record here, so the ending comes from
    the turn's timed_out flag alone."""
    monkeypatch.setattr(_REGISTRY_MODULE, "_IDLE_POLL_SECONDS", 0.01)
    monkeypatch.setattr(_REGISTRY_MODULE, "_MAX_TURN_IDLE_SECONDS", 0.05)
    lifecycle = TurnLifecycle()

    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        await asyncio.sleep(3600)

    runs = RunRegistry()
    handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce, lifecycle=lifecycle)
    await _ended(handle=handle)

    assert lifecycle.timed_out is True
    assert observed[0].endings == ["interrupted"]


async def test_a_shutdown_ends_the_turn_as_shutdown_and_its_seal_reaches_no_observer(tmp_path, observed):
    """The shutdown seals a stream its turn left open after the task ended,
    and so after on_end: that frame goes nowhere."""
    started = asyncio.Event()

    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            return  # ends with its stream open

    runs = RunRegistry()
    handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce)
    await asyncio.wait_for(started.wait(), timeout=5)
    await runs.shutdown(timeout_seconds=2)
    await asyncio.sleep(0)

    assert handle.buffer.is_closed  # the shutdown's seal wrote its records
    (recorder,) = observed
    assert recorder.endings == ["shutdown"]
    assert recorder.event_types == ["response.created"]


async def test_a_deleted_turn_ends_as_discarded(tmp_path, observed):
    started = asyncio.Event()
    lifecycle = TurnLifecycle()

    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            if lifecycle.discarded:
                return  # writes nothing into the deleted history
            raise

    runs = RunRegistry()
    handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce, lifecycle=lifecycle)
    await asyncio.wait_for(started.wait(), timeout=5)
    # The delete endpoint is a sync def, so the discard comes from a thread.
    await asyncio.to_thread(runs.discard, CID)
    await _ended(handle=handle)

    (recorder,) = observed
    assert recorder.endings == ["discarded"]
    # A record written after the end goes nowhere.
    await handle.buffer.append("sse", _frame(event_type="response.output_text.delta", delta="late"))
    assert recorder.event_types == ["response.created"]


class _RefusingWriter:
    """A turn file whose write fails, as on a full disk."""

    def write(self, text: str) -> None:
        raise OSError("No space left on device")

    def flush(self) -> None:
        pass


async def test_a_record_the_buffer_refused_reaches_no_observer(tmp_path, observed):
    """A frame the stream never held, such as a question whose write failed,
    must not reach the observers: the chat never showed it."""
    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        writer, buffer._writer = buffer._writer, _RefusingWriter()
        await buffer.append("sse", _frame(event_type="response.ask_user", question_id="ask:lost", prompt="Which?"))
        buffer._writer = writer
        await buffer.append("sse", _frame(event_type="response.output_text.delta", delta="after"))
        await buffer.close("completed")

    handle = await _start(runs=RunRegistry(), tmp_path=tmp_path, produce=produce)
    await _ended(handle=handle)

    (recorder,) = observed
    assert recorder.event_types == ["response.created", "response.output_text.delta"]
    assert recorder.endings == ["completed"]


async def test_an_observer_gets_only_the_frame_types_it_names_and_no_other_frame_is_parsed(tmp_path, monkeypatch):
    seen: list[_Recorder] = []
    register_turn_observer_factory(factory=_recording(seen=seen, frame_types=frozenset({"response.created"})))
    register_turn_observer_factory(factory=_recording(seen=seen, frame_types=frozenset({"response.failed"})))
    parsed: list[str] = []

    def loads(payload: str):
        parsed.append(payload)
        return json.loads(payload)

    monkeypatch.setattr(sse_module, "json", SimpleNamespace(loads=loads, dumps=json.dumps))

    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        await buffer.append("sse", _frame(event_type="response.output_text.delta", delta="a"))
        await buffer.append("sse", _frame(event_type="response.output_text.delta", delta="b"))
        await buffer.append("sse", _frame(event_type="response.failed", code="provider_auth"))
        await buffer.close("error")

    handle = await _start(runs=RunRegistry(), tmp_path=tmp_path, produce=produce)
    await _ended(handle=handle)

    created, failed = seen
    assert (created.event_types, failed.event_types) == (["response.created"], ["response.failed"])
    assert created.endings == failed.endings == ["error"]
    # The text deltas, which no observer names, were never parsed.
    assert len(parsed) == 2


async def test_a_turn_no_person_runs_asks_no_factory_and_costs_no_thread_hop(monkeypatch):
    seen: list[_Recorder] = []
    register_turn_observer_factory(factory=_recording(seen=seen))
    hops: list[TurnContext] = []
    monkeypatch.setattr(turn_observers, "_build_observers", lambda *, context: hops.append(context) or [])

    context = TurnContext(conversation_id=CID, turn_id=1, run_id="r", interactive=False, harness="anton",
                          user_id=None, org_id=None)
    assert await observe_turn(context=context) is None
    assert hops == [] and seen == []


async def test_a_factory_slower_than_the_bound_leaves_the_turn_unobserved_and_its_observer_dropped(
    tmp_path, monkeypatch, caplog,
):
    """A factory waiting on a busy database doesn't hold the turn's first
    frame. What it builds after the bound ends at once as discarded."""
    monkeypatch.setattr(turn_observers, "OBSERVER_BUILD_TIMEOUT_SECONDS", 0.05)
    release = threading.Event()
    seen: list[_Recorder] = []
    record = _recording(seen=seen)

    def slow(context: TurnContext) -> _Recorder:
        release.wait(5)
        return record(context)

    register_turn_observer_factory(factory=slow)

    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        await buffer.close("completed")

    with caplog.at_level(logging.WARNING, logger="cowork.streaming.turn_observers"):
        handle = await _start(runs=RunRegistry(), tmp_path=tmp_path, produce=produce)
        await _ended(handle=handle)
    assert handle.buffer.is_closed and seen == []
    assert [record.event for record in caplog.records if record.name == "cowork.streaming.turn_observers"] == [
        "turn_observer_build_timed_out",
    ]

    release.set()
    for _ in range(100):
        if seen and seen[0].endings:
            break
        await asyncio.sleep(0.01)
    (recorder,) = seen
    assert (recorder.frames, recorder.endings) == ([], ["discarded"])


@pytest.mark.parametrize(
    ("terminal_reason", "flags", "ending"),
    [
        ("completed", {}, "completed"),
        ("cancelled", {"cancel_requested": True}, "cancelled"),
        ("error", {}, "error"),
        ("interrupted", {"stalled": True, "cancel_requested": True}, "interrupted"),
        ("restart", {}, "interrupted"),
        # The producer's own terminal record wins over a flag set while it saved.
        ("completed", {"timed_out": True}, "completed"),
        ("completed", {"shutting_down": True}, "completed"),
        ("cancelled", {"shutting_down": True, "cancel_requested": True}, "cancelled"),
        ("error", {"shutting_down": True}, "error"),
        # A delete wins over everything: the turn's rows are gone.
        ("completed", {"discarded": True}, "discarded"),
        (None, {"discarded": True, "cancel_requested": True}, "discarded"),
        (None, {"discarded": True, "shutting_down": True}, "discarded"),
        # A shutdown's cancel ends the producer with an Interrupted record or none.
        ("interrupted", {"shutting_down": True}, "shutdown"),
        ("restart", {"shutting_down": True}, "shutdown"),
        (None, {"shutting_down": True}, "shutdown"),
        # No terminal record: the flags say why the task ended.
        (None, {"timed_out": True}, "interrupted"),
        (None, {"stalled": True, "cancel_requested": True}, "interrupted"),
        (None, {"cancel_requested": True}, "cancelled"),
        (None, {}, "error"),
    ],
)
def test_the_ending_reads_the_terminal_record_then_the_flags(terminal_reason, flags, ending):
    assert turn_ending(terminal_reason=terminal_reason, lifecycle=TurnLifecycle(**flags)) == ending


def test_the_skipped_artifact_check_frame_is_the_preview_checker_s():
    from cowork.harnesses.anton_harness.preview_checker import ARTIFACT_CHECK_EVENT

    assert turn_observers._ARTIFACT_CHECK_EVENT == ARTIFACT_CHECK_EVENT


# ── factories ─────────────────────────────────────────────────────────


async def test_a_factory_runs_off_the_loop_before_the_producer_starts(tmp_path):
    order: list[str] = []
    threads: list[threading.Thread] = []

    def factory(context: TurnContext) -> None:
        threads.append(threading.current_thread())
        order.append("factory")
        return None

    register_turn_observer_factory(factory=factory)

    async def produce(buffer):
        order.append("producer")
        await buffer.close("completed")

    runs = RunRegistry()
    handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce)
    await _ended(handle=handle)

    assert order == ["factory", "producer"]
    assert len(threads) == 1 and threads[0] is not threading.current_thread()
    # A factory that follows nothing leaves the buffer as it was.
    assert "append" not in vars(handle.buffer)


async def test_with_no_factory_the_buffer_is_untouched(tmp_path):
    async def produce(buffer):
        await buffer.close("completed")

    runs = RunRegistry()
    handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce)
    await _ended(handle=handle)

    assert "append" not in vars(handle.buffer)


async def test_a_start_refused_after_the_factories_ran_ends_each_observer_as_discarded(tmp_path):
    """A shutdown that closed the registry while the factories ran refuses
    the start. Its observers get no frame and one discarded ending, so a
    factory that took something for the turn gets it back."""
    seen: list[_Recorder] = []
    runs = RunRegistry()
    record = _recording(seen=seen)

    def closing_meanwhile(context: TurnContext) -> _Recorder:
        runs.close()
        return record(context)

    register_turn_observer_factory(factory=closing_meanwhile)
    produced: list[str] = []

    async def produce(buffer):
        produced.append("producer")
        await buffer.close("completed")

    with pytest.raises(ServerShuttingDown):
        await _start(runs=runs, tmp_path=tmp_path, produce=produce)

    (recorder,) = seen
    assert recorder.endings == ["discarded"]
    assert recorder.frames == [] and produced == []


async def test_a_start_cancelled_while_the_factories_run_ends_each_observer_as_discarded(tmp_path):
    """The factories finish on their thread after the start is cancelled;
    what they built then ends at once, since its turn never runs."""
    entered, release = threading.Event(), threading.Event()
    seen: list[_Recorder] = []
    record = _recording(seen=seen)

    def slow(context: TurnContext) -> _Recorder:
        entered.set()
        release.wait(5)
        return record(context)

    register_turn_observer_factory(factory=slow)

    async def produce(buffer):
        await buffer.close("completed")

    runs = RunRegistry()
    starting = asyncio.create_task(_start(runs=runs, tmp_path=tmp_path, produce=produce))
    assert await asyncio.to_thread(entered.wait, 5)
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    assert seen == []
    release.set()
    for _ in range(100):
        if seen and seen[0].endings:
            break
        await asyncio.sleep(0.01)

    (recorder,) = seen
    assert recorder.endings == ["discarded"]
    assert registry.get(CID) is None and runs.get(CID) is None


async def test_a_factory_registered_twice_is_asked_once(tmp_path):
    seen: list[_Recorder] = []
    factory = _recording(seen=seen)
    register_turn_observer_factory(factory=factory)
    register_turn_observer_factory(factory=factory)

    async def produce(buffer):
        await buffer.close("completed")

    handle = await _start(runs=RunRegistry(), tmp_path=tmp_path, produce=produce)
    await _ended(handle=handle)

    (recorder,) = seen
    assert recorder.endings == ["completed"]


async def test_an_unregistered_factory_is_not_asked_and_costs_no_thread_hop(monkeypatch):
    seen: list[_Recorder] = []
    factory = _recording(seen=seen)
    register_turn_observer_factory(factory=factory)
    unregister_turn_observer_factory(factory=factory)
    unregister_turn_observer_factory(factory=factory)  # a second unregister changes nothing
    hops: list[TurnContext] = []
    monkeypatch.setattr(turn_observers, "_build_observers", lambda *, context: hops.append(context) or [])

    context = TurnContext(conversation_id=CID, turn_id=1, run_id="r", interactive=True, harness="anton",
                          user_id=None, org_id=None)
    assert await observe_turn(context=context) is None
    assert hops == [] and seen == []


async def test_a_factory_that_raises_does_not_break_the_turn(tmp_path, caplog):
    def broken(context: TurnContext):
        raise RuntimeError("factory down")

    register_turn_observer_factory(factory=broken)
    seen: list[_Recorder] = []
    register_turn_observer_factory(factory=_recording(seen=seen))

    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        await buffer.close("completed")

    runs = RunRegistry()
    with caplog.at_level(logging.ERROR, logger="cowork.streaming.turn_observers"):
        handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce)
        await _ended(handle=handle)

    assert handle.task.exception() is None
    assert handle.buffer.is_closed
    assert seen[0].event_types == ["response.created"] and seen[0].endings == ["completed"]
    failures = [
        record for record in caplog.records
        if record.name == "cowork.streaming.turn_observers"
        and getattr(record, "event", None) == "turn_observer_factory_failed"
    ]
    assert len(failures) == 1


async def test_an_observer_that_raises_does_not_break_the_turn_or_the_other_observer(tmp_path, caplog):
    class Broken:
        frame_types = _ALL_TYPES

        def on_frame(self, *, event_type, data):
            raise RuntimeError("frame")

        def on_end(self, *, outcome):
            raise RuntimeError("end")

    register_turn_observer_factory(factory=lambda context: Broken())
    seen: list[_Recorder] = []
    register_turn_observer_factory(factory=_recording(seen=seen))

    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        await buffer.append("sse", _frame(event_type="response.output_text.delta", delta="x"))
        await buffer.close("completed")

    runs = RunRegistry()
    with caplog.at_level(logging.ERROR, logger="cowork.streaming.turn_observers"):
        handle = await _start(runs=runs, tmp_path=tmp_path, produce=produce)
        await _ended(handle=handle)

    assert handle.task.exception() is None
    assert len(list(read_records(tmp_path / "turn.jsonl"))) == 3
    assert seen[0].event_types == ["response.created", "response.output_text.delta"]
    assert seen[0].endings == ["completed"]
    failures = [
        record for record in caplog.records
        if record.name == "cowork.streaming.turn_observers"
        and getattr(record, "event", None) == "turn_observer_failed"
    ]
    assert len(failures) == 3  # two frames and the end


# ── both start sites ──────────────────────────────────────────────────


async def test_a_streaming_send_is_observed(monkeypatch, observed):
    """ResponsesHandler.handle's registry.start."""
    harness = PausedHarness()
    harness.release.set()
    monkeypatch.setattr(responses_mod, "get_harness", lambda name: harness)

    async def decide(**kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses_mod, "decide_route", decide)
    conversation_id = str(uuid4())

    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/responses/",
            json={"input": "hello", "stream": True, "conversation": conversation_id, "model": "picked-model",
                  "reasoning_effort": "high"},
        )
    assert response.status_code == 200, response.text
    handle = registry.get(conversation_id)
    await _ended(handle=handle)

    (recorder,) = observed
    assert recorder.context.conversation_id == conversation_id
    assert recorder.context.run_id == handle.run_id
    assert recorder.context.interactive is True
    # The harness the request picked, the settings' default here.
    assert recorder.context.harness == "anton"
    # The picks the send saved as its chat's own.
    assert recorder.context.picks == TurnPicks(model="picked-model", effort="high")
    created = dict(recorder.frames)["response.created"]
    assert created["conversation_id"] == conversation_id
    assert created["run_id"] == handle.run_id
    assert "response.completed" in recorder.event_types
    assert recorder.endings == ["completed"]


async def test_the_sidecar_s_wrap_up_handler_marks_its_turn_and_sends_it_to_the_agent(monkeypatch, observed):
    """A Factory Stop's wrap-up starts in the sidecar's own process (cowork.factory.anton_wrap_up): its attempt
    reaches the turn's context, and the router never answers the text itself."""
    harness = PausedHarness()
    harness.release.set()
    monkeypatch.setattr(responses_mod, "get_harness", lambda name: harness)
    asked: list[dict] = []

    async def decide(**kwargs):
        asked.append(kwargs)
        return RouteDecision(route=DIRECT_CONTEXT, reason="test")

    monkeypatch.setattr(responses_mod, "decide_route", decide)
    history_reads: list[tuple] = []
    monkeypatch.setattr(ResponsesHandler, "_reads_always_on_rows", lambda *args, **kwargs: history_reads.append(args))
    conversation_id = str(uuid4())
    handler = ResponsesHandler(principal=None, interactive=True, wrap_up_attempt_id="attempt-1")
    stream = await handler.handle(ResponsesRequest(
        input="Write your resume card, then stop.", conversation=conversation_id, stream=True, harness="anton",
    ))
    await stream.aclose()
    handle = registry.get(conversation_id)
    assert handle is handler.last_run_handle
    await _ended(handle=handle)

    (recorder,) = observed
    assert (recorder.context.wrap_up_attempt_id, recorder.context.interactive) == ("attempt-1", True)
    assert handle.lifecycle.wrap_up_attempt_id == "attempt-1"
    # Nor does it read the history the router would answer from.
    assert (asked, history_reads) == ([], [])
    assert recorder.endings == ["completed"]


async def test_a_send_cannot_mark_its_turn_a_wrap_up(monkeypatch, observed):
    harness = PausedHarness()
    harness.release.set()
    monkeypatch.setattr(responses_mod, "get_harness", lambda name: harness)

    async def decide(**kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses_mod, "decide_route", decide)
    conversation_id = str(uuid4())

    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/responses/",
            json={"input": "hello", "stream": True, "conversation": conversation_id,
                  "wrap_up_attempt_id": "attempt-1"},
        )
    assert response.status_code == 200, response.text
    handle = registry.get(conversation_id)
    await _ended(handle=handle)

    (recorder,) = observed
    assert recorder.context.wrap_up_attempt_id is None
    assert handle.lifecycle.wrap_up_attempt_id is None


async def test_a_scheduled_run_starts_its_turn_as_no_person_s_and_reaches_no_factory(monkeypatch, observed):
    """A scheduled run's handler (interactive=False) starts its turn through
    the same registry: the turn's context says no person runs it, so no
    factory is asked, and a Factory agent's chat records nothing of it."""
    harness = PausedHarness()
    harness.release.set()
    monkeypatch.setattr(responses_mod, "get_harness", lambda name: harness)

    async def decide(**kwargs):
        return RouteDecision(route=DELEGATED_AGENTIC, reason="test")

    monkeypatch.setattr(responses_mod, "decide_route", decide)
    # The route imports ResponsesHandler from cowork.handlers.responses when it runs, so the handler is
    # replaced there.
    monkeypatch.setattr(responses_mod, "ResponsesHandler", partial(ResponsesHandler, interactive=False, schedule_id="schedule-1"))
    contexts: list[TurnContext] = []
    real_observe_turn = _REGISTRY_MODULE.observe_turn

    async def observing(*, context: TurnContext):
        contexts.append(context)
        return await real_observe_turn(context=context)

    monkeypatch.setattr(_REGISTRY_MODULE, "observe_turn", observing)
    conversation_id = str(uuid4())

    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/api/v1/responses/",
            json={"input": "hello", "stream": True, "conversation": conversation_id},
        )
    assert response.status_code == 200, response.text
    await _ended(handle=registry.get(conversation_id))

    assert [(context.conversation_id, context.interactive) for context in contexts] == [(conversation_id, False)]
    assert observed == []


async def test_a_streaming_direct_answer_is_observed(monkeypatch, observed, tmp_path):
    """_handle_direct_response's registry.start: a router answer with no Anton."""
    runs = RunRegistry()
    monkeypatch.setattr(responses_mod, "registry", runs)
    buffer = FileStreamBuffer(tmp_path / "direct.jsonl")
    monkeypatch.setattr(responses_mod, "new_buffer", lambda conversation_id, turn_id: opens(buffer)())
    handler = ResponsesHandler()
    # Another harness than the settings' default, so the context can only have it from the handler.
    handler.harness_name = "claude"
    handler.scope = SimpleNamespace(org_id="org-1", user_id="user-1")

    async def produce_direct(**kwargs):
        buffer = kwargs["buffer"]
        await buffer.append("sse", _frame(event_type="response.created", conversation_id=str(conversation_id)))
        await buffer.append("sse", _frame(event_type="response.output_text.delta", delta="Hi."))
        await buffer.close("completed")

    monkeypatch.setattr(handler, "_produce_direct", produce_direct)
    conversation_id = UUID("d27d3533-2e4e-4021-bb5a-6e238245974c")

    await handler._handle_direct_response(
        request=SimpleNamespace(stream=True),
        conversation_id=conversation_id,
        turn_id=3,
        original_content="Hello",
        question="Hello",
        route=RouteDecision(route=DIRECT_CONTEXT, reason="router_direct_response", model="m", text="Hi."),
        picks=TurnPicks(model="picked-model", effort="high"),
    )
    handle = handler.last_run_handle
    await _ended(handle=handle)

    (recorder,) = observed
    assert recorder.context.conversation_id == str(conversation_id)
    assert recorder.context.turn_id == 3
    assert recorder.context.run_id == handle.run_id
    assert (recorder.context.org_id, recorder.context.user_id) == ("org-1", "user-1")
    assert recorder.context.harness == "claude"
    assert recorder.context.picks == TurnPicks(model="picked-model", effort="high")
    assert recorder.event_types == ["response.created", "response.output_text.delta"]
    assert recorder.endings == ["completed"]


# ── the More time frame ───────────────────────────────────────────────


async def test_more_time_writes_a_live_frame_to_the_running_turn(tmp_path, observed):
    release = asyncio.Event()

    async def produce(buffer):
        await buffer.append("sse", _frame(event_type="response.created"))
        await release.wait()
        await buffer.close("completed")

    handle = await _start(runs=registry, tmp_path=tmp_path, produce=produce)
    expires_at = datetime(2026, 12, 8, 15, 30, tzinfo=timezone.utc)
    await extend_live_frame(conversation_id=CID, question_id="ask:1", seconds_left=540, expires_at=expires_at)
    release.set()
    await _ended(handle=handle)

    frames = [record.data["sse"] for record in read_records(tmp_path / "turn.jsonl") if record.type == "sse"]
    extended = [frame for frame in frames if frame.startswith(f"event: {ASK_USER_EXTENDED_EVENT}\n")]
    assert len(extended) == 1
    data = json.loads(extended[0].split("data: ", 1)[1])
    assert data["type"] == ASK_USER_EXTENDED_EVENT
    assert (data["question_id"], data["timeout_s"]) == ("ask:1", 540)
    assert datetime.fromisoformat(data["expires_at"].replace("Z", "+00:00")) == expires_at
    # The observers see it like any frame the buffer writes.
    assert ASK_USER_EXTENDED_EVENT in observed[0].event_types


async def test_more_time_writes_nothing_without_a_running_turn(tmp_path):
    async def produce(buffer):
        await buffer.close("completed")

    handle = await _start(runs=registry, tmp_path=tmp_path, produce=produce)
    await _ended(handle=handle)
    before = list(read_records(tmp_path / "turn.jsonl"))

    expires_at = datetime(2026, 12, 8, 15, 30, tzinfo=timezone.utc)
    await extend_live_frame(conversation_id=CID, question_id="ask:1", seconds_left=60, expires_at=expires_at)
    await extend_live_frame(conversation_id="no-such-conv", question_id="ask:1", seconds_left=60, expires_at=expires_at)

    assert list(read_records(tmp_path / "turn.jsonl")) == before
