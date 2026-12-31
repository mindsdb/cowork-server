from __future__ import annotations

import errno
import functools
import json
import logging
import os
import shutil
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from cowork.coding.contracts import CodingEvent, CodingSession, EventType, utc_now
from cowork.coding.control_errors import StateConflict
from cowork.common.private_project import (
    make_folder_following_no_link,
    open_the_users_file_to_append,
    read_the_users_entry,
    shown_from_home,
    the_users_folder,
    write_in_the_users_folder,
)
from cowork.common.settings.app_settings import get_app_settings

logger = logging.getLogger(__name__)

MAX_EVENTS = 6_000
MAX_EVENT_FILE_BYTES = 32 * 1024 * 1024
# Events kept in memory per session; a reader further behind reads the file.
MAX_RECENT_EVENTS_PER_SESSION = 128
# Windows refuses to replace a file another thread has open, and to open one
# mid-replace. list_sessions reads session.json files without a lock, so both
# sides retry such a refusal for up to about 0.1 s there.
_WINDOWS = os.name == "nt"
_SHARING_RETRIES = 20
_SHARING_RETRY_SECONDS = 0.005


def _retry_windows_sharing[Result](operation: Callable[[], Result]) -> Result:
    attempts = 1
    while True:
        try:
            return operation()
        except PermissionError:
            if not _WINDOWS or attempts >= _SHARING_RETRIES:
                raise
            attempts += 1
            time.sleep(_SHARING_RETRY_SECONDS)


def _recent_events() -> deque[CodingEvent]:
    return deque(maxlen=MAX_RECENT_EVENTS_PER_SESSION)


@dataclass(eq=False)
class _SessionState:
    """One session's in-memory state, guarded by its own lock.

    ``watchers`` has a lock of its own so that a stream can register from the
    event loop without waiting behind an event write.
    """

    lock: threading.RLock = field(default_factory=threading.RLock)
    recent: deque[CodingEvent] = field(default_factory=_recent_events)
    last_sequence: int | None = None
    retained_count: int | None = None
    source_event_ids: set[str] | None = None
    watchers: set[Callable[[], None]] = field(default_factory=set)
    watchers_lock: threading.Lock = field(default_factory=threading.Lock)
    # Set by delete_session. A caller that was waiting for this lock takes
    # the session's new state instead, so one session never has two locks.
    retired: bool = False
    factory_cursor: int = 0
    factory_legacy: bool = False

    def forget_events(self) -> None:
        self.recent.clear()
        self.last_sequence = None
        self.retained_count = None
        self.source_event_ids = None

    def watcher_snapshot(self) -> tuple[Callable[[], None], ...]:
        with self.watchers_lock:
            return tuple(self.watchers)


def _read_store_file(path: Path) -> str:
    """The text of the store file at ``path``.

    On the desktop (protect_desktop_project_dirs) the store sits in the
    Cowork home, which an older build left open to other accounts where the
    umask allowed it. A session.json another account put there would be
    listed and loaded as the user's task, and its source path, instructions
    and environment would drive the engine as the user. So a file there is
    read only when it is the user's own (read_the_users_entry). Anything
    else, such as another account's file or a link, raises
    FileNotFoundError, as a missing file does, with a warning that names it.
    The task's folder must be a real folder the user owns too
    (the_users_folder): a link there, or another account's folder, raises
    PrivateFolderRefused naming it. Elsewhere the file is read as it is.
    """
    if not get_app_settings().protect_desktop_project_dirs:
        return path.read_text(encoding="utf-8")
    with the_users_folder(path.parent) as folder:
        content = read_the_users_entry(folder, path.name)
    if content is None:
        _warn_store_file_left_unread(shown_from_home(path))
        raise FileNotFoundError(errno.ENOENT, "not the user's own file", str(path))
    return content.decode("utf-8")


@functools.cache
def _warn_store_file_left_unread(shown: str) -> None:
    """Warn, once per file, that a Code store file isn't the user's own, so it is left unread."""
    logger.warning(
        "Left %s unread: another account owns it, or it is a link. Remove it, or ask an administrator to",
        shown,
        extra={"event": "coding_store_file_left_unread", "reason": "not_the_users"},
    )


class CodingStore:
    """Versioned, bounded, crash-safe local persistence for coding sessions.

    Each session has its own lock, so a write to one session never waits for
    another. No store call made under one session's lock takes another's.

    Each session's files keep fixed names, so none is written through: a
    rewrite goes to a new file renamed over the name
    (write_in_the_users_folder), and an event is appended only to the user's
    own events.jsonl (open_the_users_file_to_append). On the desktop a file
    is read only when it is the user's own (_read_store_file), and a task's
    folder is used only when it is a real folder the user owns
    (the_users_folder): list_sessions skips any other, and every other use
    raises PrivateFolderRefused naming it. A task's folder is made without
    following a link at its name (make_folder_following_no_link), so a link
    there, even one to nothing, gets that refusal too.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.sessions_root = root / "sessions"
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        # Guards only the lookup, creation and removal of session states.
        self._states_lock = threading.Lock()
        self._states: dict[str, _SessionState] = {}
        # The Factory consumer queues the new event here. It never waits for the database.
        self.on_event_written: Callable[[CodingSession, CodingEvent], None] | None = None

    def _dir(self, session_id: str) -> Path:
        if not session_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in session_id):
            raise ValueError("invalid coding session id")
        # The id check above already keeps the folder a direct child. CodeQL
        # counts only a normalized prefix check as a path guard, and Snyk only
        # a returned ``basename``, so the folder is checked one way and named
        # the other.
        root = os.path.abspath(self.sessions_root)
        folder = os.path.abspath(os.path.join(root, session_id))
        if not folder.startswith(root + os.sep):
            raise ValueError("invalid coding session id")
        return self.sessions_root / os.path.basename(folder)

    def _meta_path(self, session_id: str) -> Path:
        return self._dir(session_id) / "session.json"

    def _events_path(self, session_id: str) -> Path:
        return self._dir(session_id) / "events.jsonl"

    def _state(self, session_id: str) -> _SessionState:
        self._dir(session_id)
        with self._states_lock:
            state = self._states.get(session_id)
            if state is None:
                state = self._states[session_id] = _SessionState()
            return state

    @contextmanager
    def _locked(self, session_id: str) -> Iterator[_SessionState]:
        """Hold the session's lock for the block and yield its current state."""
        while True:
            state = self._state(session_id)
            with state.lock:
                if not state.retired:
                    yield state
                    return

    def save_session(self, session: CodingSession, *, touch_updated_at: bool = True) -> None:
        with self._locked(session.id):
            make_folder_following_no_link(self._dir(session.id))
            if touch_updated_at:
                session.updated_at = utc_now()
            data = session.model_dump_json(indent=2)
            _retry_windows_sharing(
                partial(write_in_the_users_folder, self._meta_path(session.id), (data + "\n").encode("utf-8"))
            )

    def update_session(
        self,
        session_id: str,
        update: Callable[[CodingSession], None],
        *,
        touch_updated_at: bool = True,
    ) -> CodingSession:
        """Apply a state transition to the latest persisted session atomically.

        ``update`` runs under this session's lock, so it must not call the
        store for another session.
        """
        with self._locked(session_id):
            session = self.load_session(session_id)
            update(session)
            self.save_session(session, touch_updated_at=touch_updated_at)
            return session

    def load_session(self, session_id: str) -> CodingSession:
        with self._locked(session_id):
            raw = json.loads(_read_store_file(self._meta_path(session_id)))
            return self._migrate(raw)

    def load_session_file(self, session_id: str) -> bytes:
        """The task's ``session.json`` as stored, for a reader that needs one field of a file ``load_session``
        refuses, such as one a newer build wrote."""
        with self._locked(session_id):
            return self._meta_path(session_id).read_bytes()

    def session_folder(self, session_id: str) -> Path:
        """The task's folder; raises ValueError for an id no task can have."""
        return self._dir(session_id)

    def list_sessions(self, *, strict: bool = False) -> list[CodingSession]:
        # No lock: save_session replaces session.json whole, so each read sees
        # a complete file, and one a delete removes mid-list is skipped.
        sessions: list[CodingSession] = []
        # Path.glob suppresses directory read failures. A destructive check must
        # distinguish an unreadable catalogue from an empty one.
        paths = (
            (entry / "session.json" for entry in self.sessions_root.iterdir())
            if strict else self.sessions_root.glob("*/session.json")
        )
        for path in paths:
            try:
                text = _retry_windows_sharing(partial(_read_store_file, path))
                sessions.append(self._migrate(json.loads(text)))
            except (FileNotFoundError, NotADirectoryError):
                continue
            except (OSError, ValueError, TypeError, AttributeError):
                if strict:
                    raise
        return sorted(sessions, key=lambda item: item.updated_at, reverse=True)

    def delete_session(self, session_id: str, *, missing_ok: bool = False) -> None:
        with self._locked(session_id) as state:
            target = self._dir(session_id)
            if target.is_dir():
                shutil.rmtree(target)
            elif not missing_ok:
                raise FileNotFoundError(session_id)
            state.retired = True
            with self._states_lock:
                if self._states.get(session_id) is state:
                    del self._states[session_id]
        self._notify(state.watcher_snapshot())

    def copy_event_history(
        self, source_id: str, target: CodingSession, *, waiting_parent: CodingSession | None = None,
    ) -> None:
        """Copy a task's visible history into a newly persisted fork.

        The copy runs under the source's lock and the save under the
        target's, one after the other.
        """
        with self._locked(source_id):
            parent = self.load_session(source_id)
            if waiting_parent is not None:
                # Token-usage reports can keep arriving while the agent waits.
                # They change neither the workspace nor the conversation that Codex forks.
                added_count = parent.event_count - waiting_parent.event_count
                newer = self.events_after(source_id, waiting_parent.event_count) if added_count else []
                if (
                    parent.pending_approval != waiting_parent.pending_approval
                    or len(newer) != added_count
                    or any(event.type != EventType.usage for event in newer)
                ):
                    raise StateConflict("The approval or task history changed during the fork. Try the fork again.")
            source = self._events_path(source_id)
            destination = self._events_path(target.id)
            make_folder_following_no_link(destination.parent)
            if source.exists():
                try:
                    history = _read_store_file(source)
                except FileNotFoundError:
                    history = None
                if history is not None:
                    write_in_the_users_folder(destination, history.encode("utf-8"))
            target.event_count = parent.event_count
        with self._locked(target.id) as state:
            self.save_session(target)
            state.forget_events()

    def append_event(
        self,
        session_id: str,
        event: CodingEvent,
        update: Callable[[CodingSession], None] | None = None,
    ) -> CodingEvent:
        """Append against current metadata so concurrent callbacks cannot regress it.

        An event carrying a ``source_event_id`` already stored for the session is
        a redelivery: ``update`` is still applied, so metadata a crash left
        behind catches up, but the stored event is returned instead of a copy.

        ``update`` runs under this session's lock, so it must not call the
        store for another session. The session's watchers run after a new
        event is written, outside the lock.
        """
        written = False
        try:
            with self._locked(session_id) as state:
                session = self.load_session(session_id)
                last_sequence = state.last_sequence
                retained_count = state.retained_count
                source_ids = state.source_event_ids
                if last_sequence is None or retained_count is None or source_ids is None:
                    stored = self.events_after(session_id)
                    if last_sequence is None:
                        last_sequence = stored[-1].seq if stored else 0
                    if retained_count is None:
                        retained_count = len(stored)
                    if source_ids is None:
                        source_ids = {item.source_event_id for item in stored if item.source_event_id}
                        state.source_event_ids = source_ids
                if update is not None:
                    update(session)
                if event.source_event_id and event.source_event_id in source_ids:
                    session.event_count = max(session.event_count, last_sequence)
                    self.save_session(session)
                    return next(item for item in self.events_after(session_id) if item.source_event_id == event.source_event_id)
                event.seq = max(session.event_count, last_sequence) + 1
                if session.factory_owned and event.seq == 1:
                    event = event.model_copy(update={"data": {
                        **event.data, "factory_initial_mode": session.permission_mode.value, "factory_initial_model": session.model,
                    }})
                session.event_count = event.seq
                make_folder_following_no_link(self._dir(session.id))
                path = self._events_path(session.id)
                with open_the_users_file_to_append(path, newline="\n") as handle:
                    handle.write(event.model_dump_json() + "\n")
                    handle.flush()
                written = True
                state.last_sequence = event.seq
                state.retained_count = retained_count + 1
                if event.source_event_id:
                    source_ids.add(event.source_event_id)
                state.recent.append(event)
                if state.retained_count > MAX_EVENTS or path.stat().st_size > MAX_EVENT_FILE_BYTES:
                    self._compact_events(session)
                self.save_session(session)
                observer = self.on_event_written
                if observer is not None:
                    observer(session, event)
                return event
        finally:
            if written:
                self._notify(state.watcher_snapshot())

    def events_after(self, session_id: str, after: int = 0) -> list[CodingEvent]:
        with self._locked(session_id) as state:
            if state.last_sequence is not None and after >= state.last_sequence:
                return []
            if state.recent and after >= state.recent[0].seq - 1:
                return [event for event in state.recent if event.seq > after]
            path = self._events_path(session_id)
            if not path.exists():
                state.last_sequence = 0
                return []
            try:
                text = _read_store_file(path)
            except FileNotFoundError:
                return []
            events: list[CodingEvent] = []
            last_sequence = 0
            for line in text.splitlines():
                try:
                    event = CodingEvent.model_validate_json(line)
                except ValueError:
                    continue
                last_sequence = event.seq
                if event.seq > after:
                    events.append(event)
            state.last_sequence = last_sequence
            return events

    def retain_factory_history(self, session_id: str) -> None:
        """A pre-migration Factory task has no factory_owned field in its metadata."""
        with self._locked(session_id) as state:
            state.factory_legacy = True

    def factory_replay_ranges(self, session_id: str, after: int) -> Iterator[tuple[int, list[CodingEvent]]]:
        from cowork.factory.engine_capture import compact_ranges, pending_segments

        # Snapshot the live tail first. Compaction publishes a segment before
        # trimming that tail, so concurrent trims cannot open a hole in the read.
        tail = self.events_after(session_id, after)
        if tail and tail[0].seq > after + 1:
            directory = self._dir(session_id) / "factory-pending"
            for first, last, path in pending_segments(directory):
                if last <= after or first >= tail[0].seq:
                    continue
                with path.open(encoding="utf-8") as saved:
                    events = [CodingEvent.model_validate_json(line) for line in saved]
                yield first, [event for event in events if after < event.seq < tail[0].seq]
        yield from compact_ranges(tail)

    def acknowledge_factory_history(self, session_id: str, through: int) -> None:
        from cowork.factory.engine_capture import pending_segments

        with self._locked(session_id) as state:
            state.factory_cursor = max(state.factory_cursor, through)
        directory = self._dir(session_id) / "factory-pending"
        for _, last, path in pending_segments(directory):
            if last <= through:
                path.unlink(missing_ok=True)

    def last_event_sequence(self, *, session_id: str) -> int:
        with self._locked(session_id) as state:
            if state.last_sequence is None:
                self.events_after(session_id)
            return state.last_sequence or 0

    def watch(self, *, session_id: str, callback: Callable[[], None]) -> Callable[[], None]:
        """Call ``callback`` after each new event of the session and when it is deleted.

        The callback runs on the writing thread, outside the session's lock,
        and must return quickly. Returns a function that stops the calls.
        """
        state = self._state(session_id)
        with state.watchers_lock:
            state.watchers.add(callback)

        def unwatch() -> None:
            with state.watchers_lock:
                state.watchers.discard(callback)

        return unwatch

    @staticmethod
    def _notify(watchers: tuple[Callable[[], None], ...]) -> None:
        for watcher in watchers:
            try:
                watcher()
            except Exception:
                logger.exception(
                    "Coding event watcher failed",
                    extra={"event": "coding_event_watcher_failed", "operation": "notify_watchers"},
                )

    def _compact_events(self, session: CodingSession) -> None:
        with self._locked(session.id) as state:
            path = self._events_path(session.id)
            history = self.events_after(session.id, 0)
            events = history[-MAX_EVENTS // 2 :]
            if (session.factory_owned or state.factory_legacy) and len(events) < len(history):
                from cowork.factory.engine_capture import retain_before_trim

                removed = (raw for raw in history[:len(history) - len(events)] if raw.seq > state.factory_cursor)
                retain_before_trim(self._dir(session.id) / "factory-pending", removed)
            # Preserve monotonic sequence ids across compaction; clients can keep
            # their cursor and simply receive the retained tail.
            write_in_the_users_folder(
                path, "".join(event.model_dump_json() + "\n" for event in events).encode("utf-8")
            )
            state.retained_count = len(events)
            state.source_event_ids = {item.source_event_id for item in events if item.source_event_id}
            if events:
                first_retained = events[0].seq
                while state.recent and state.recent[0].seq < first_retained:
                    state.recent.popleft()

    @staticmethod
    def _migrate(raw: dict) -> CodingSession:
        version = raw.get("schema_version", 1)
        if version != 1:
            raise ValueError(f"unsupported coding session schema {version}")
        return CodingSession.model_validate(raw)
