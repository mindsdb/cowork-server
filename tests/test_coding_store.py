from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import pytest

from cowork.coding import store as store_module
from cowork.coding.contracts import (
    CodingEvent,
    CodingSession,
    EventType,
    SessionStatus,
    WorkspaceKind,
)
from cowork.coding.store import CodingStore

from tests.support.waits import HANG_SECONDS


def session(session_id: str = "session-1") -> CodingSession:
    return CodingSession(
        id=session_id,
        title="Task",
        engine_id="codex",
        engine_adapter_version="1",
        model="gpt-codex",
        source_path="/source",
        workspace_path="/worktree",
        workspace_kind=WorkspaceKind.git_worktree,
        base_revision="abc",
    )


def test_session_and_event_round_trip_is_monotonic(tmp_path: Path) -> None:
    store = CodingStore(tmp_path)
    item = session()
    store.save_session(item)
    first = store.append_event(item.id, CodingEvent(type=EventType.session, title="Ready"))
    second = store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="Done"))

    assert (first.seq, second.seq) == (1, 2)
    assert store.load_session(item.id).event_count == 2
    assert [event.seq for event in store.events_after(item.id, 1)] == [2]


def test_event_sequence_recovers_when_a_crash_leaves_metadata_behind(tmp_path: Path) -> None:
    store = CodingStore(tmp_path)
    item = session()
    store.save_session(item)
    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="first"))
    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="second"))

    metadata = tmp_path / "sessions" / item.id / "session.json"
    raw = json.loads(metadata.read_text(encoding="utf-8"))
    raw["event_count"] = 1
    metadata.write_text(json.dumps(raw), encoding="utf-8")

    restarted = CodingStore(tmp_path)
    third = restarted.append_event(item.id, CodingEvent(type=EventType.agent_message, text="third"))

    assert third.seq == 3
    assert [event.seq for event in restarted.events_after(item.id)] == [1, 2, 3]
    assert restarted.load_session(item.id).event_count == 3


def test_redelivery_reapplies_an_update_a_crash_left_unsaved(tmp_path: Path) -> None:
    store = CodingStore(tmp_path)
    item = session()
    item.status = SessionStatus.running
    item.active_turn_id = "turn-1"
    store.save_session(item)
    metadata = tmp_path / "sessions" / item.id / "session.json"
    before_update = metadata.read_bytes()

    def complete_turn(current: CodingSession) -> None:
        current.status = SessionStatus.completed
        current.active_turn_id = None

    def completed_event() -> CodingEvent:
        return CodingEvent(type=EventType.session, title="Completed", source_event_id="runtime-event-1")

    stored = store.append_event(item.id, completed_event(), complete_turn)
    metadata.write_bytes(before_update)

    redelivered = CodingStore(tmp_path).append_event(item.id, completed_event(), complete_turn)

    restored = store.load_session(item.id)
    assert restored.status == SessionStatus.completed
    assert restored.active_turn_id is None
    assert restored.event_count == stored.seq
    assert redelivered.seq == stored.seq
    assert [event.seq for event in store.events_after(item.id)] == [1]


def test_compaction_keeps_recent_events_and_sequence_cursor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "MAX_EVENTS", 4)
    store = CodingStore(tmp_path)
    compact = store._compact_events
    compactions = 0

    def count_compaction(item: CodingSession) -> None:
        nonlocal compactions
        compactions += 1
        compact(item)

    monkeypatch.setattr(store, "_compact_events", count_compaction)
    item = session()
    store.save_session(item)
    for index in range(6):
        store.append_event(item.id, CodingEvent(type=EventType.agent_message, text=str(index)))

    retained = store.events_after(item.id)
    assert [event.seq for event in retained] == [4, 5, 6]
    assert store.load_session(item.id).event_count == 6
    assert compactions == 1


def test_invalid_session_id_cannot_escape_store_root(tmp_path: Path) -> None:
    store = CodingStore(tmp_path)
    with pytest.raises(ValueError, match="invalid coding session id"):
        store.load_session("../outside")


def test_delete_session_removes_only_its_local_record(tmp_path: Path) -> None:
    store = CodingStore(tmp_path)
    first = session("first")
    second = session("second")
    store.save_session(first)
    store.save_session(second)

    store.delete_session("first")

    assert [item.id for item in store.list_sessions()] == ["second"]
    with pytest.raises(FileNotFoundError):
        store.load_session("first")


def test_active_stream_cursor_uses_bounded_recent_event_cache(tmp_path: Path, monkeypatch) -> None:
    store = CodingStore(tmp_path)
    item = session()
    store.save_session(item)
    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="first"))
    store.append_event(item.id, CodingEvent(type=EventType.agent_message, text="second"))
    monkeypatch.setattr(Path, "read_text", lambda *_args, **_kwargs: pytest.fail("disk rescan"))

    events = store.events_after(item.id, 1)

    assert [event.text for event in events] == ["second"]


def count_opens(monkeypatch: pytest.MonkeyPatch, target: Path) -> list[Path]:
    """Record each open of ``target``; ``Path.read_text`` opens through ``Path.open``."""
    opened: list[Path] = []
    real_open = Path.open

    def counting_open(self: Path, *args, **kwargs):
        if self == target:
            opened.append(self)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counting_open)
    return opened


def message(text: str) -> CodingEvent:
    return CodingEvent(type=EventType.agent_message, text=text)


def test_each_session_keeps_its_own_bounded_recent_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    limit = store_module.MAX_RECENT_EVENTS_PER_SESSION
    store = CodingStore(tmp_path)
    item = session()
    store.save_session(item)
    for index in range(limit + 2):
        store.append_event(item.id, message(str(index)))
    opened = count_opens(monkeypatch, tmp_path / "sessions" / item.id / "events.jsonl")

    cached = store.events_after(item.id, 2)
    assert [event.seq for event in cached] == list(range(3, limit + 3))
    assert opened == []

    # A reader behind the cached tail reads the file.
    assert [event.seq for event in store.events_after(item.id, 1)] == list(range(2, limit + 3))
    assert len(opened) == 1


def test_an_idle_cursor_opens_no_file_while_another_task_emits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = CodingStore(tmp_path)
    store.save_session(session("busy"))
    store.save_session(session("idle"))
    store.append_event("idle", message("first"))
    store.append_event("idle", message("second"))
    opened = count_opens(monkeypatch, tmp_path / "sessions" / "idle" / "events.jsonl")

    # More events than one shared cache of recent events across tasks held,
    # with the idle task's stream reading at its cursor between them.
    for index in range(600):
        store.append_event("busy", message(str(index)))
        if index % 50 == 49:
            assert store.events_after("idle", 2) == []

    assert opened == []


def test_a_cursor_at_the_last_sequence_read_from_the_file_opens_it_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = session()
    CodingStore(tmp_path).save_session(item)
    writer = CodingStore(tmp_path)
    writer.append_event(item.id, message("first"))
    writer.append_event(item.id, message("second"))
    restarted = CodingStore(tmp_path)
    opened = count_opens(monkeypatch, tmp_path / "sessions" / item.id / "events.jsonl")

    assert [event.seq for event in restarted.events_after(item.id)] == [1, 2]
    assert restarted.events_after(item.id, 2) == []
    assert restarted.events_after(item.id, 2) == []

    assert len(opened) == 1


def test_an_append_wakes_only_its_own_sessions_watchers(tmp_path: Path) -> None:
    store = CodingStore(tmp_path)
    store.save_session(session("first"))
    store.save_session(session("second"))
    woken: list[str] = []
    stop_first = store.watch(session_id="first", callback=lambda: woken.append("first"))
    store.watch(session_id="second", callback=lambda: woken.append("second"))

    store.append_event("first", message("hello"))
    assert woken == ["first"]

    # Metadata writes wake nothing: streams send only events.
    store.save_session(store.load_session("first"))
    store.update_session("first", lambda current: setattr(current, "title", "Renamed"))
    assert woken == ["first"]

    stop_first()
    store.append_event("first", message("again"))
    assert woken == ["first"]


def test_a_failing_watcher_neither_fails_the_append_nor_skips_the_others(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = CodingStore(tmp_path)
    item = session()
    store.save_session(item)
    called: list[str] = []

    def failing(name: str):
        def watcher() -> None:
            called.append(name)
            raise RuntimeError("watcher broke")

        return watcher

    for name in ("one", "two", "three"):
        store.watch(session_id=item.id, callback=failing(name))

    with caplog.at_level(logging.ERROR, logger="cowork.coding.store"):
        stored = store.append_event(item.id, message("hello"))

    assert stored.seq == 1
    assert [event.seq for event in store.events_after(item.id)] == [1]
    assert store.load_session(item.id).event_count == 1
    assert sorted(called) == ["one", "three", "two"]
    failures = [
        record for record in caplog.records
        if record.name == "cowork.coding.store" and record.levelno == logging.ERROR
    ]
    assert [record.getMessage() for record in failures] == ["Coding event watcher failed"] * 3
    assert {record.event for record in failures} == {"coding_event_watcher_failed"}


def test_deleting_a_session_wakes_only_its_watchers(tmp_path: Path) -> None:
    store = CodingStore(tmp_path)
    store.save_session(session("first"))
    store.save_session(session("second"))
    woken: list[str] = []
    store.watch(session_id="first", callback=lambda: woken.append("first"))
    store.watch(session_id="second", callback=lambda: woken.append("second"))

    store.delete_session("first")

    assert woken == ["first"]


def test_listing_sessions_takes_no_session_lock(tmp_path: Path) -> None:
    store = CodingStore(tmp_path)
    store.save_session(session("first"))
    store.save_session(session("second"))
    holding = threading.Event()
    release = threading.Event()

    def hold_lock(_current: CodingSession) -> None:
        holding.set()
        release.wait(timeout=5)

    holder = threading.Thread(target=store.update_session, args=("first", hold_lock))
    holder.start()
    try:
        assert holding.wait(timeout=HANG_SECONDS)
        listed: list[list[CodingSession]] = []
        lister = threading.Thread(target=lambda: listed.append(store.list_sessions()))
        lister.start()
        lister.join(timeout=2)
        assert not lister.is_alive(), "list_sessions waited for the first session's lock"
        assert {item.id for item in listed[0]} == {"first", "second"}
    finally:
        release.set()
        holder.join(timeout=5)


def test_an_append_does_not_wait_for_a_running_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = CodingStore(tmp_path)
    store.save_session(session("first"))
    store.save_session(session("second"))
    reading = threading.Event()
    release = threading.Event()
    real_read_text = Path.read_text

    def slow_listing_read(self: Path, *args, **kwargs):
        if threading.current_thread().name == "lister" and self.name == "session.json":
            reading.set()
            release.wait(timeout=5)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", slow_listing_read)
    lister = threading.Thread(target=store.list_sessions, name="lister")
    lister.start()
    try:
        assert reading.wait(timeout=HANG_SECONDS)
        appended: list[CodingEvent] = []
        appender = threading.Thread(target=lambda: appended.append(store.append_event("first", message("hello"))))
        appender.start()
        appender.join(timeout=2)
        assert not appender.is_alive(), "append_event waited for the running list"
        assert appended[0].seq == 1
    finally:
        release.set()
        lister.join(timeout=5)


def refuse_twice(monkeypatch: pytest.MonkeyPatch, owner: object, name: str, target: str) -> list[str]:
    """Make ``owner.name`` refuse its first two calls on ``target`` as Windows does."""
    calls: list[str] = []
    real = getattr(owner, name)

    def refusing(*args, **kwargs):
        if any(str(arg).endswith(target) for arg in args[:2]):
            calls.append(name)
            if len(calls) <= 2:
                raise PermissionError(13, "The process cannot access the file")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, refusing)
    return calls


def test_windows_retries_a_replace_a_lock_free_list_briefly_refuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = CodingStore(tmp_path)
    item = session()
    store.save_session(item)
    monkeypatch.setattr(store_module, "_WINDOWS", True)
    calls = refuse_twice(monkeypatch, store_module.os, "replace", "session.json")

    store.update_session(item.id, lambda current: setattr(current, "title", "Renamed"))

    assert len(calls) == 3
    assert store.load_session(item.id).title == "Renamed"


def test_windows_retries_a_listed_read_a_replace_briefly_refuses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = CodingStore(tmp_path)
    store.save_session(session())
    monkeypatch.setattr(store_module, "_WINDOWS", True)
    calls = refuse_twice(monkeypatch, Path, "read_text", "session.json")

    assert [item.id for item in store.list_sessions()] == ["session-1"]
    assert len(calls) == 3


def test_other_platforms_raise_a_refused_replace_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = CodingStore(tmp_path)
    item = session()
    store.save_session(item)
    monkeypatch.setattr(store_module, "_WINDOWS", False)
    calls = refuse_twice(monkeypatch, store_module.os, "replace", "session.json")

    with pytest.raises(PermissionError):
        store.save_session(item)

    assert len(calls) == 1
