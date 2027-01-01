"""Load test: Code mode tasks streaming at once through a real server.

Uvicorn serves the app on a real socket, as tests/test_disconnect_transport.py
does, since only a real server shows a client leaving. Writer threads append
events the way the coding engines do, and each stream's reader measures how
long an event took to reach it.

Each test pins the loop's default executor to eight threads, the size asyncio
gives a four-core machine (min(32, cpu + 4)), so a run sees the same thread
budget on a laptop and in CI. The Anton harness and the chat handler share
that executor, so a stream that holds one of its threads takes it from them.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import pathlib
import statistics
import threading
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest

import cowork.api.v1.endpoints.coding as coding_endpoints
from cowork.coding.contracts import CodingEvent, CodingSession, EventType, WorkspaceKind
from cowork.coding.service import CodingService
from cowork.coding.store import MAX_EVENTS, CodingStore
from tests.support.coding.http import serve_coding_app
from tests.support.coding.service_fakes import FakeEngine, service_with

#: The default executor's size on a four-core machine.
DEFAULT_EXECUTOR_THREADS = 8
#: The acceptance bounds the tests check.
P95_DELIVERY_SECONDS = 1.0
#: Well under the 15-second wait, so an event that waited behind one fails.
MAX_DELIVERY_SECONDS = 5.0
THREAD_FREED_SECONDS = 1.0
WRITE_DELAY_SECONDS = 0.1
MACHINE_STALLS_PER_RUN = 2
#: A finished task at the store's cap, each event the size of a typical agent message.
IDLE_HISTORY = MAX_EVENTS


def _session(*, session_id: str) -> CodingSession:
    return CodingSession(
        id=session_id,
        title=f"Task {session_id}",
        engine_id="codex",
        engine_adapter_version="1",
        model="gpt-codex",
        source_path="/source",
        workspace_path="/worktree",
        workspace_kind=WorkspaceKind.git_worktree,
        base_revision="abc",
    )


def _history_event() -> CodingEvent:
    return CodingEvent(type=EventType.agent_message, text="An earlier step of the task. " * 15)


def _stamped_event() -> CodingEvent:
    """An event whose text is the moment it was appended, on the clock every
    thread in this process shares."""
    return CodingEvent(type=EventType.agent_message, text=repr(time.perf_counter()))


@dataclass
class _Server:
    port: int
    service: CodingService

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{self.port}",
            timeout=httpx.Timeout(30.0),
            trust_env=False,
        )


@dataclass
class _Stream:
    """One open task stream and what its reader has seen."""

    session_id: str
    connected: asyncio.Event = field(default_factory=asyncio.Event)
    latencies: list[float] = field(default_factory=list)


@pytest.fixture
async def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Server]:
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=DEFAULT_EXECUTOR_THREADS, thread_name_prefix="test-default")
    loop.set_default_executor(executor)
    service = service_with(tmp_path, FakeEngine())
    monkeypatch.setattr(coding_endpoints, "_service", lambda: service)

    async with serve_coding_app() as port:
        yield _Server(port=port, service=service)


async def _read(*, client: httpx.AsyncClient, stream: _Stream, after: int, opened: contextlib.AsyncExitStack) -> None:
    response = await opened.enter_async_context(
        client.stream("GET", f"/api/v1/coding/sessions/{stream.session_id}/stream", params={"after": after})
    )
    assert response.status_code == 200
    async for line in response.aiter_lines():
        if line.startswith("retry:"):
            stream.connected.set()
        elif line.startswith("data: "):
            sent = float(json.loads(line.removeprefix("data: "))["text"])
            stream.latencies.append(time.perf_counter() - sent)


@contextlib.asynccontextmanager
async def _open_streams(*, server: _Server, streams: list[_Stream], after: Callable[[str], int]) -> AsyncIterator[None]:
    """Open every stream, wait until each answered, and close them all on exit."""
    async with server.client() as client, contextlib.AsyncExitStack() as opened:
        readers = [
            asyncio.create_task(_read(client=client, stream=stream, after=after(stream.session_id), opened=opened))
            for stream in streams
        ]
        try:
            async with asyncio.timeout(10):
                await asyncio.gather(*(stream.connected.wait() for stream in streams))
            yield
        finally:
            for reader in readers:
                reader.cancel()
            await asyncio.gather(*readers, return_exceptions=True)


def _emit(*, store: CodingStore, session_ids: list[str], count: int, interval: float) -> list[threading.Thread]:
    """Start one writer thread per session, each appending ``count`` stamped events."""

    def write(session_id: str) -> None:
        for _ in range(count):
            store.append_event(session_id, _stamped_event())
            time.sleep(interval)

    writers = [threading.Thread(target=write, args=(session_id,), daemon=True) for session_id in session_ids]
    for writer in writers:
        writer.start()
    return writers


async def _join(*, writers: list[threading.Thread]) -> None:
    await asyncio.to_thread(lambda: [writer.join() for writer in writers])


def _p95(values: list[float]) -> float:
    return statistics.quantiles(values, n=20)[-1]


async def _deliver(server: _Server, *, run: int) -> list[float]:
    """One run of ten printing tasks beside five idle ones: how long each of the
    active tasks' events took to reach its stream. A missing event, or an event
    on an idle task's stream, fails the test outright."""
    store = server.service.store
    active = [f"active-{run}-{index}" for index in range(10)]
    idle = [f"idle-{run}-{index}" for index in range(5)]
    for session_id in active + idle:
        store.save_session(_session(session_id=session_id))
    template, *forks = idle
    for _ in range(IDLE_HISTORY):
        store.append_event(template, _history_event())
    for session_id in forks:
        store.copy_event_history(template, store.load_session(session_id))
    streams = [_Stream(session_id=session_id) for session_id in active + idle]
    per_task = 40

    async with _open_streams(server=server, streams=streams, after=lambda sid: IDLE_HISTORY if sid in idle else 0):
        writers = _emit(store=store, session_ids=active, count=per_task, interval=0.025)
        await _join(writers=writers)
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(20):
                while sum(len(stream.latencies) for stream in streams[:10]) < per_task * len(active):
                    await asyncio.sleep(0.05)

    received = [latency for stream in streams[:10] for latency in stream.latencies]
    missing = per_task * len(active) - len(received)
    assert missing == 0, f"{missing} of {per_task * len(active)} events never reached their stream"
    assert all(not stream.latencies for stream in streams[10:]), "an idle task's stream received another task's event"
    return received


async def test_ten_streaming_tasks_get_their_events_within_a_second(server: _Server) -> None:
    """Ten tasks print steadily while five finished tasks, each with a long
    history, keep their windows open. Every event reaches its own stream within
    a second at the 95th percentile. An append to one task can delay other
    streams if it wakes every stream and each idle stream reads its whole
    history under the lock every append needs.

    A busy machine, such as a CI shard on four workers under coverage, can
    stall every stream at once for over a second while most events arrive in
    tens of milliseconds, so a run that misses a bound gets one more run, on
    new tasks. A regression that misses on every run still fails. One that
    misses only now and then can pass on the second run."""
    runs: list[str] = []
    for run in range(2):
        latencies = await _deliver(server, run=run)
        p95, slowest = _p95(latencies), max(latencies)
        runs.append(f"p95 delivery {p95:.3f}s, the slowest {slowest:.3f}s, median {statistics.median(latencies):.3f}s")
        if p95 < P95_DELIVERY_SECONDS and slowest < MAX_DELIVERY_SECONDS:
            return
    pytest.fail("events reached their streams late in both runs: " + "; ".join(runs))


async def test_an_idle_tasks_stream_neither_wakes_nor_reads_its_file(
    server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle task with history keeps its window open while nine others print
    more events than any shared cache holds. Its stream never asks the store
    for events and never opens its events file."""
    store = server.service.store
    idle_id = "idle-with-history"
    busy = [f"busy-{index}" for index in range(9)]
    store.save_session(_session(session_id=idle_id))
    for session_id in busy:
        store.save_session(_session(session_id=session_id))
    history = 50
    for _ in range(history):
        store.append_event(idle_id, _stamped_event())

    asks: Counter[str] = Counter()
    file_reads: Counter[str] = Counter()
    original_events_after = CodingStore.events_after
    original_read_text = pathlib.Path.read_text
    original_open = pathlib.Path.open

    def counted_events_after(self, session_id, *args, **kwargs):
        asks[session_id] += 1
        return original_events_after(self, session_id, *args, **kwargs)

    def is_idle_events_file(path: pathlib.Path) -> bool:
        return path.name == "events.jsonl" and path.parent.name == idle_id

    def counted_read_text(self, *args, **kwargs):
        if is_idle_events_file(self):
            file_reads[idle_id] += 1
        return original_read_text(self, *args, **kwargs)

    def counted_open(self, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if is_idle_events_file(self) and "r" in mode:
            file_reads[idle_id] += 1
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(CodingStore, "events_after", counted_events_after)
    monkeypatch.setattr(pathlib.Path, "read_text", counted_read_text)
    monkeypatch.setattr(pathlib.Path, "open", counted_open)

    streams = [_Stream(session_id=session_id) for session_id in [idle_id, *busy]]
    per_task = 60
    async with _open_streams(server=server, streams=streams, after=lambda sid: history if sid == idle_id else 0):
        await asyncio.sleep(0.5)
        asks.clear()
        file_reads.clear()
        writers = _emit(store=store, session_ids=busy, count=per_task, interval=0.005)
        await _join(writers=writers)
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(20):
                while sum(len(stream.latencies) for stream in streams[1:]) < per_task * len(busy):
                    await asyncio.sleep(0.05)

    assert asks[idle_id] == 0, f"the idle stream woke and asked for events {asks[idle_id]} times"
    assert file_reads[idle_id] == 0, f"the idle stream read its events file {file_reads[idle_id]} times"


async def test_closed_streams_free_their_threads_within_a_second(server: _Server) -> None:
    """Ten task windows close. Within a second the default executor runs a
    full set of other work again, so no closed stream still holds a thread."""
    session_ids = [f"closing-{index}" for index in range(10)]
    for session_id in session_ids:
        server.service.store.save_session(_session(session_id=session_id))
    streams = [_Stream(session_id=session_id) for session_id in session_ids]

    async with _open_streams(server=server, streams=streams, after=lambda _: 0):
        await asyncio.sleep(0.3)
    closed_at = time.perf_counter()

    async with asyncio.timeout(THREAD_FREED_SECONDS + 1):
        await asyncio.gather(*(asyncio.to_thread(time.sleep, 0.2) for _ in range(DEFAULT_EXECUTOR_THREADS)))
    took = time.perf_counter() - closed_at
    assert took < THREAD_FREED_SECONDS, f"the default executor ran other work only {took:.2f}s after the streams closed"


async def _append_while_listing(service: CodingService, writer_id: str) -> tuple[list[float], int]:
    """Times 60 appends while another thread lists every session over and over."""
    store = service.store
    listing = threading.Event()
    listing.set()
    lists_done = 0

    def keep_listing() -> None:
        nonlocal lists_done
        while listing.is_set():
            assert len(service.list_sessions(include_archived=True).items) == 500
            lists_done += 1

    lister = threading.Thread(target=keep_listing, daemon=True)
    durations: list[float] = []
    lister.start()
    try:
        await asyncio.sleep(0.2)
        for _ in range(60):
            started = time.perf_counter()
            await asyncio.to_thread(store.append_event, writer_id, _stamped_event())
            durations.append(time.perf_counter() - started)
            await asyncio.sleep(0.02)
    finally:
        listing.clear()
        await asyncio.to_thread(lister.join)
    return durations, lists_done


async def test_listing_500_sessions_does_not_delay_event_writes(tmp_path: Path) -> None:
    """The Sessions list reads 500 tasks over and over while one task appends
    events. Appends don't wait on the list.

    A busy machine, such as a suite on six workers, can stall an append or two
    on its own, so a run passes with up to 2 appends of 100 ms or more, and a
    run with more gets one more run. A list that holds the store's lock slows
    appends in both: on base, at least 5 of each run's 60 appends took 100 ms
    or more."""
    service = service_with(tmp_path, FakeEngine())
    for index in range(500):
        service.store.save_session(_session(session_id=f"listed-{index}"))

    runs: list[str] = []
    for _ in range(2):
        durations, lists_done = await _append_while_listing(service, "listed-0")
        assert lists_done > 1, "the list never ran beside the writes"
        slow = sum(duration >= WRITE_DELAY_SECONDS for duration in durations)
        runs.append(
            f"{slow} of {len(durations)} appends took 100 ms or more, the slowest "
            f"{max(durations) * 1000:.0f} ms, median {statistics.median(durations) * 1000:.0f} ms, "
            f"{lists_done} lists"
        )
        if slow <= MACHINE_STALLS_PER_RUN:
            return
    pytest.fail("appends waited on the list in both runs: " + "; ".join(runs))
