"""Code mode streams wait without holding asyncio's shared default executor."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import suppress
from pathlib import Path

import pytest

from cowork.api.v1.endpoints import coding as coding_endpoints
from cowork.coding.contracts import (
    CodingEvent,
    CodingSession,
    EventType,
    TerminalPage,
    TerminalStatus,
    WorkspaceKind,
)
from cowork.coding.control_errors import WaitStopped
from cowork.coding.control_models import RUNTIME_PROTOCOL_VERSION, ComputerCapabilities, RuntimeCommand
from cowork.coding.control_service import ControlPlaneService
from cowork.coding.project_models import CodeProject, RepositoryResource
from cowork.coding.service import CodingService
from cowork.coding.terminal import TerminalBuffer
from tests.support.coding.service_fakes import FakeEngine, service_with


class ConnectedRequest:
    async def is_disconnected(self) -> bool:
        return False


def stored_service(tmp_path: Path) -> tuple[CodingService, CodingSession]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = CodingSession(
        id="streamed-task",
        title="Streamed task",
        engine_id="fake",
        engine_adapter_version="1",
        model="fake-model",
        source_path=str(workspace),
        workspace_path=str(workspace),
        workspace_kind=WorkspaceKind.local_copy,
    )
    service = service_with(tmp_path, FakeEngine())
    service.store.save_session(session)
    return service, session


def test_terminal_wait_returns_soon_after_stop() -> None:
    buffer = TerminalBuffer("process-1")
    stop = threading.Event()
    returned: list[tuple[float, TerminalPage]] = []
    waiter = threading.Thread(target=lambda: returned.append((time.monotonic(), buffer.wait(0, 15.0, stop=stop))))
    waiter.start()
    time.sleep(0.1)
    stopped_at = time.monotonic()
    stop.set()
    waiter.join(timeout=2)

    assert returned, "the wait did not return after stop"
    returned_at, page = returned[0]
    assert returned_at - stopped_at < 0.5
    assert (page.status, page.items) == (TerminalStatus.running, [])


def capabilities() -> ComputerCapabilities:
    return ComputerCapabilities(
        platform="linux",
        architecture="test",
        runtime_version="test-runtime",
        protocol_versions=[RUNTIME_PROTOCOL_VERSION],
        agent_engines=["codex"],
        shells=["bash"],
    )


def test_wait_for_command_raises_wait_stopped_at_the_first_poll_after_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = ControlPlaneService(tmp_path, capabilities())
    remote, _ = control.register_runtime(control.issue_registration_token(), "Remote", capabilities())
    snapshot = control.create_task_run(
        task_id="waiting-task",
        title="Waiting task",
        prompt="Start",
        project=CodeProject(
            id="waiting-project",
            name="Waiting project",
            resources=[RepositoryResource(id="repo", name="Repo", source_url="https://example.test/repo.git")],
        ),
        requested_resource_ids=None,
        computer_id=remote.id,
        engine_id="codex",
    )
    command = control.queue_command(snapshot.run.id, "operation", {"operation": "terminal_page"}, "operation-1")
    stop = threading.Event()
    polling = threading.Event()
    polls: list[str] = []
    stopped: list[WaitStopped] = []
    get_command = control.store.get_command

    def poll(command_id: str) -> RuntimeCommand:
        polls.append(command_id)
        polling.set()
        return get_command(command_id)

    monkeypatch.setattr(control.store, "get_command", poll)

    def wait() -> None:
        try:
            control.wait_for_command(snapshot.run.id, command.id, 15.0, stop=stop)
        except WaitStopped as err:
            stopped.append(err)

    waiter = threading.Thread(target=wait)
    waiter.start()
    assert polling.wait(timeout=10)
    stop.set()
    polls_at_stop = len(polls)
    waiter.join(timeout=10)

    assert stopped, "wait_for_command did not raise WaitStopped"
    # Counted, not timed: a slow runner delays a poll but adds none.
    assert len(polls) - polls_at_stop <= 1


async def test_an_idle_event_stream_holds_no_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service, session = stored_service(tmp_path)
    service.store.append_event(session.id, CodingEvent(type=EventType.agent_message, text="first"))
    in_flight = 0
    real_to_thread = asyncio.to_thread

    async def counted_to_thread(function, /, *args, **kwargs):
        nonlocal in_flight
        in_flight += 1
        try:
            return await real_to_thread(function, *args, **kwargs)
        finally:
            in_flight -= 1

    monkeypatch.setattr(coding_endpoints.asyncio, "to_thread", counted_to_thread)
    monkeypatch.setattr(coding_endpoints, "_service", lambda: service)
    response = await coding_endpoints.stream_events(ConnectedRequest(), session.id, 0)
    frames = response.body_iterator
    assert await anext(frames) == "retry: 1000\n\n"
    assert "event: coding-event" in await anext(frames)
    waiting = asyncio.ensure_future(anext(frames))
    await asyncio.sleep(0.2)

    assert not waiting.done()
    assert in_flight == 0, "the idle stream holds a thread while it waits"

    await asyncio.to_thread(
        service.store.append_event, session.id, CodingEvent(type=EventType.agent_message, text="second"),
    )
    frame = await asyncio.wait_for(waiting, timeout=2)
    assert frame.startswith("id: 2\nevent: coding-event\n")
    await frames.aclose()


async def test_the_event_stream_ends_without_an_error_when_its_task_is_deleted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, session = stored_service(tmp_path)
    service.store.append_event(session.id, CodingEvent(type=EventType.agent_message, text="first"))
    monkeypatch.setattr(coding_endpoints, "_service", lambda: service)
    response = await coding_endpoints.stream_events(ConnectedRequest(), session.id, 0)
    frames = response.body_iterator
    assert await anext(frames) == "retry: 1000\n\n"
    assert "event: coding-event" in await anext(frames)
    waiting = asyncio.ensure_future(anext(frames))
    await asyncio.sleep(0.2)
    assert not waiting.done()

    await asyncio.to_thread(service.store.delete_session, session.id)

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(waiting, timeout=2)


async def test_a_closed_terminal_stream_frees_its_wait_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = TerminalBuffer("process-1")
    started = threading.Event()
    returned = threading.Event()
    thread_names: list[str] = []

    class Service:
        def get_session(self, session_id: str) -> object:
            return object()

        def wait_for_terminal(
            self, session_id: str, after: int, timeout: float, *, stop: threading.Event,
        ) -> TerminalPage:
            thread_names.append(threading.current_thread().name)
            started.set()
            try:
                return buffer.wait(after, timeout, stop=stop)
            finally:
                returned.set()

    monkeypatch.setattr(coding_endpoints, "_service", lambda: Service())
    response = await coding_endpoints.stream_terminal(ConnectedRequest(), "task-1", 0)
    frames = response.body_iterator
    assert await anext(frames) == "retry: 1000\n\n"
    waiting = asyncio.ensure_future(anext(frames))
    assert await asyncio.to_thread(started.wait, 2)

    closed_at = time.monotonic()
    waiting.cancel()
    with suppress(asyncio.CancelledError):
        await waiting

    assert await asyncio.to_thread(returned.wait, 2)
    assert time.monotonic() - closed_at < 0.5
    assert thread_names[0].startswith("coding-terminal-wait")


async def test_a_terminal_stream_that_stops_a_remote_wait_ends_quietly(monkeypatch: pytest.MonkeyPatch) -> None:
    class Service:
        def get_session(self, session_id: str) -> object:
            return object()

        def wait_for_terminal(
            self, session_id: str, after: int, timeout: float, *, stop: threading.Event,
        ) -> TerminalPage:
            raise WaitStopped("The wait for the runtime reply was stopped")

    monkeypatch.setattr(coding_endpoints, "_service", lambda: Service())
    response = await coding_endpoints.stream_terminal(ConnectedRequest(), "task-1", 0)

    assert [frame async for frame in response.body_iterator] == ["retry: 1000\n\n"]
