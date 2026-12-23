"""Drain local Code observations in order, with a restartable cursor for each Factory agent."""

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple
from weakref import WeakValueDictionary

from pydantic import ValidationError
from sqlalchemy.engine import make_url
from sqlmodel import Session, col, select

from cowork.coding.contracts import CodingEvent, CodingSession
from cowork.coding.store import CodingStore
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import tenant_scope_required
from cowork.factory import branch_worktrees, events
from cowork.factory.ask_broker import AskHold, get_ask_broker, withdraw_for_session_event
from cowork.factory.dialect import bound_db_uri
from cowork.factory.engine_capture import EngineAskData, ask_data, is_ask_opening, is_confirmed_steer
from cowork.factory.engine_event_map import ConfirmedSteer, project_engine_event
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.kept_asks import keep_engine_closes_in_transaction
from cowork.factory.models import EngineAdapterCursor, EngineAdapterWindow, FactoryEventRow, FactorySessionRecordRow
from cowork.factory.prompt_origins import apply_engine_input
from cowork.factory.notifier import notifier_for
from cowork.factory.records import _joined_work_item, add_redirect
from cowork.factory.session_launches import last_launch_state_in_transaction, session_boundary
from cowork.factory.work_item_contracts import WRITERS
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

logger = logging.getLogger(__name__)
_MAX_PENDING_SESSIONS = 128
# Openings this process wrote and the adapter has not committed yet. One card
# is visible per task at a time, so this bounds a backlog of many tasks.
_MAX_LIVE_OPENINGS = 256
_BATCH = 64
_adapters: WeakValueDictionary[str, "EngineEventAdapter"] = WeakValueDictionary()
_registry_lock = threading.Lock()


def _launches():
    return select(FactoryEventRow.session_id).where(
        FactoryEventRow.source == "launcher", FactoryEventRow.kind == "session.launching",
        FactoryEventRow.harness == "codex_engine", col(FactoryEventRow.session_id).is_not(None),
    ).distinct()


def serves_desktop_store(*, db_uri: str) -> bool:
    """Whether this process may run the desktop's Code service for ``db_uri``: the store is the app's own database,
    and the deployment neither runs org tenancy nor trusts identity headers
    (``cowork.db.scoped.tenant_scope_required``)."""
    # An engine's own URL escapes what a path may hold, such as a Windows drive's colon or an accented letter.
    return not tenant_scope_required() and make_url(db_uri) == make_url(get_app_settings().database.uri)


def desktop_code_store(*, db: Session) -> CodingStore | None:
    """The desktop's Code store, for a read inside a Factory transaction on ``db``: Code's service may not have
    started yet, as at a close before the first Code request after a restart, and starting it, or waiting on its start,
    needs the Factory writer. None for a store this process doesn't serve, and before Code saved its first task."""
    if not serves_desktop_store(db_uri=bound_db_uri(db)):
        return None
    from cowork.common.paths import desktop_coding_root

    root = desktop_coding_root()
    return CodingStore(root) if (root / "sessions").is_dir() else None


def recover_on_start(*, db_uri: str) -> None:
    """Start Code's startup recovery even if no window has opened a Code view yet."""
    if not serves_desktop_store(db_uri=db_uri):
        return
    with read_transaction(db_uri=db_uri) as db:
        needed = db.exec(_launches().limit(1)).first() is not None
    if needed:
        from cowork.coding.service import get_coding_service

        get_coding_service()


def recover_asks_on_start(*, db_uri: str) -> None:
    """Start Code's recovery, which starts the engine adapter, and then settle the previous process's asks.

    In that order, the broker replays each engine session's records before
    it closes what they leave open as "Cowork restarted".
    """
    recover_on_start(db_uri=db_uri)
    get_ask_broker(db_uri=db_uri).recover()


def drain_engine_events(*, db_uri: str, session_id: str) -> None:
    """Project this engine's durable native start before an MCP call reads its turn."""
    with _registry_lock:
        adapter = _adapters.get(db_uri)
    if adapter is not None:
        adapter.drain(session_id=session_id)


def owns_engine_launch(*, db: Session, launch: FactoryEventRow) -> bool:
    if launch.kind != "session.launching" or launch.source != "launcher" or launch.harness != "codex_engine":
        return False
    if launch.work_item_id is not None:
        item = _joined_work_item(session=db, session_id=launch.session_id, work_item_id=launch.work_item_id)
        return item is not None and (item.owner_user_id, item.project_id) == (launch.user_id, launch.project_id)
    record = db.get(FactorySessionRecordRow, launch.session_id)
    return record is not None and (record.agent, record.flow_agent, record.user_id, record.project_id) == (
        "codex_engine", "coordinator", launch.user_id, launch.project_id,
    )


def _windows(*, db: Session, session_id: str):
    return db.exec(select(EngineAdapterWindow).where(EngineAdapterWindow.session_id == session_id)
                   .order_by(col(EngineAdapterWindow.launch_seq))).all()


def _high_water(*, db: Session, session_id: str, adapter: "EngineEventAdapter | None") -> int:
    if adapter is not None:
        return adapter.store.last_event_sequence(session_id=session_id)
    store = desktop_code_store(db=db)
    if store is not None:
        return store.last_event_sequence(session_id=session_id)
    cursor = db.get(EngineAdapterCursor, session_id)
    return cursor.last_seq if cursor else 0


def record_engine_boundary(*, db: Session, row: FactoryEventRow) -> None:
    """Sample the Code sequence while the authoritative launch/end is committing.

    Copies already buffered at close still belong to this launch. Copies appearing
    after close, or in the gap before another launch, do not.
    """
    session_id = row.session_id
    if session_id is None:
        return
    launching = row.kind == "session.launching" and row.source == "launcher"
    ending = row.kind == "session.ended" and (
        row.source in {"launcher", "hook"} or (row.harness, row.source) in {("codex_engine", "engine"), ("anton", "anton_stream")}
    )
    if not launching and not ending:
        return
    windows = _windows(db=db, session_id=session_id)
    with _registry_lock:
        adapter = _adapters.get(bound_db_uri(db))
    previous = windows[-1] if windows else None
    if previous is None and row.harness == "codex_engine":
        # An open launch can predate the migration. A close or a replacement
        # must still delimit its pending observations, even before first replay.
        prior = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == session_id, FactoryEventRow.seq < row.seq, session_boundary(FactoryEventRow),
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        if prior is not None and owns_engine_launch(db=db, launch=prior):
            previous = EngineAdapterWindow(launch_seq=prior.seq, session_id=session_id, after_seq=0)
    if previous is not None and previous.through_seq is None:
        origin = db.get(FactoryEventRow, previous.launch_seq)
        if origin is None or (row.user_id, row.project_id) != (origin.user_id, origin.project_id):
            return
        previous.through_seq = max(previous.after_seq, _high_water(db=db, session_id=session_id, adapter=adapter))
        db.add(previous)
    owned = launching and owns_engine_launch(db=db, launch=row)
    if owned:
        # The first task is minted during create and may already have emitted.
        after_seq = _high_water(db=db, session_id=session_id, adapter=adapter) if previous else 0
        db.add(EngineAdapterWindow(launch_seq=row.seq, session_id=session_id, after_seq=after_seq))
    if adapter is not None and (previous is not None or owned):
        adapter.wake(session_id=session_id)


@dataclass(frozen=True)
class EngineAskInput:
    """The ask owner consumes these in order and writes the corresponding ask events.

    ``session`` is the cursor's write transaction: the owner writes in it and
    opens none of its own. ``cursor`` is the cursor before this record is
    mapped, so a deny after "Stopping task" sees ``cancel_requested``.
    ``task`` is Code's task as the engine wrote this record when this process
    saw the write, which keeps a question's text after the task clears it.
    ``live`` is true when this process wrote the opening, so the engine's
    waiter can take an answer from the Inbox.
    """

    session: Session
    launch: FactoryEventRow
    event: CodingEvent
    #: ``event``'s ask fields, parsed once by ``ask_data``.
    data: EngineAskData
    cursor: EngineAdapterCursor
    task: CodingSession
    live: bool = False


class EngineAskWrites(NamedTuple):
    """The asks one record opened or closed, applied after the cursor's transaction commits."""

    opened: str | None = None
    hold: AskHold | None = None
    closed: tuple[str, ...] = ()


class EngineEventAdapter:
    def __init__(self, *, db_uri: str, store: CodingStore,
                 observe_ask: Callable[[EngineAskInput], EngineAskWrites | None] | None = None):
        self.db_uri = db_uri
        self.store = store
        self.observe_ask = observe_ask
        self._condition = threading.Condition()
        self._pending: dict[str, None] = {}
        self._live_openings: OrderedDict[tuple[str, int], CodingSession] = OrderedDict()
        self._legacy_sessions: set[str] = set()
        self._scan = True
        self._stopping = False
        self._thread = threading.Thread(target=self._run, name="factory-engine-events", daemon=True)

    def start(self) -> None:
        with _registry_lock:
            _adapters[self.db_uri] = self
        self.store.on_event_written = self.signal
        self._thread.start()

    def close(self) -> None:
        if self.store.on_event_written == self.signal:
            self.store.on_event_written = None
        with self._condition:
            self._stopping = True
            self._condition.notify()
        self._thread.join(timeout=3)
        with _registry_lock:
            if _adapters.get(self.db_uri) is self:
                _adapters.pop(self.db_uri, None)

    def signal(self, task: CodingSession, raw: CodingEvent) -> None:
        # Code has already persisted the event. A single wakeup covers any
        # number of writes, including those that rotate the visible Code log.
        with self._condition:
            if not task.factory_owned and task.id not in self._legacy_sessions:
                return
            if is_ask_opening(raw):
                # Code passes the task as this write left it, with its pending question.
                self._live_openings[(task.id, raw.seq)] = task
                while len(self._live_openings) > _MAX_LIVE_OPENINGS:
                    self._live_openings.popitem(last=False)
            if len(self._pending) < _MAX_PENDING_SESSIONS:
                self._pending[task.id] = None
            else:
                self._scan = True
            self._condition.notify()

    def wake(self, *, session_id: str) -> None:
        self.store.retain_factory_history(session_id)
        with self._condition:
            self._legacy_sessions.add(session_id)
            if len(self._pending) < _MAX_PENDING_SESSIONS:
                self._pending[session_id] = None
            else:
                self._scan = True
            self._condition.notify()

    def owns(self, *, session_id: str) -> bool:
        with read_transaction(db_uri=self.db_uri) as db:
            current = last_launch_state_in_transaction(session=db, session_id=session_id)
            return bool(current and current[1] and owns_engine_launch(db=db, launch=current[0]))

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending or self._scan or self._stopping)
                pending, rescan = self._pending, self._scan
                self._pending, self._scan = {}, False
                if not pending and not rescan and self._stopping:
                    return
            if rescan:
                try:
                    with read_transaction(db_uri=self.db_uri) as db:
                        launches = db.exec(_launches()).all()
                    for session_id in launches:
                        self.store.retain_factory_history(session_id)
                    pending.update(dict.fromkeys(launches))
                    with self._condition:
                        self._legacy_sessions.update(launches)
                except Exception:
                    logger.exception("Could not discover Factory engine sessions for replay")
                    self._retry()
            for session_id in pending:
                try:
                    self.drain(session_id=session_id)
                except Exception:
                    logger.exception("Could not replay Factory engine session %s", session_id)
                    self._retry()

    def _retry(self) -> None:
        with self._condition:
            if not self._stopping:
                self._scan = True
                self._condition.wait_for(lambda: self._stopping, timeout=0.25)

    def drain(self, *, session_id: str) -> None:
        # The launch can still be inside create_session. Its writer releases
        # this lock after it commits the join and launch, before our first read.
        with writer_lock(db_uri=self.db_uri):
            with read_transaction(db_uri=self.db_uri) as db:
                windows = _windows(db=db, session_id=session_id)
                current = last_launch_state_in_transaction(session=db, session_id=session_id)
                if not windows and current and current[1] and owns_engine_launch(db=db, launch=current[0]):
                    # A launch that predates the cursor migration.
                    windows = [EngineAdapterWindow(session_id=session_id, launch_seq=current[0].seq, after_seq=0)]
                if not windows:
                    return
                saved = db.get(EngineAdapterCursor, session_id)
                after = saved.last_seq if saved else 0
                if all(window.through_seq is not None and window.through_seq <= after for window in windows):
                    self.store.acknowledge_factory_history(session_id, self.store.last_event_sequence(session_id=session_id))
                    return
            try:
                task = self.store.load_session(session_id)
            except (FileNotFoundError, ValueError):
                return
            if task.engine_id != "codex":
                return
            # A previous process may have committed just before cleaning up its
            # retained segments. Only a successful cursor transaction releases them.
            self.store.acknowledge_factory_history(session_id, after)
            committed = after
            for first, observations in self.store.factory_replay_ranges(session_id, after):
                if not observations:
                    continue
                for window in windows:
                    lower = max(committed, window.after_seq)
                    upper = observations[-1].seq
                    if window.through_seq is not None:
                        upper = min(upper, window.through_seq)
                    if upper <= lower or upper < first:
                        continue
                    batch = [raw for raw in observations if lower < raw.seq <= upper]
                    # Closing can cut through coalesced text. Acknowledge that
                    # part of the range even if it has no publishable observation.
                    for offset in range(0, max(1, len(batch)), _BATCH):
                        chunk = batch[offset:offset + _BATCH]
                        through = upper if offset + _BATCH >= len(batch) else chunk[-1].seq
                        position = self._commit(task=task, window=window, batch=chunk, first=first, through=through)
                        if position is not None:
                            committed = position
            if committed > after:
                self.store.acknowledge_factory_history(session_id, committed)

    def _live_task(self, *, session_id: str, seq: int) -> CodingSession | None:
        with self._condition:
            return self._live_openings.get((session_id, seq))

    def _forget_live_openings(self, *, session_id: str, through: int) -> None:
        with self._condition:
            for key in [key for key in self._live_openings if key[0] == session_id and key[1] <= through]:
                del self._live_openings[key]

    def _commit(self, *, task: CodingSession, window: EngineAdapterWindow, batch: list[CodingEvent], first: int, through: int) -> int | None:
        published = False
        released: list[str] = []
        holds: list[tuple[str, AskHold]] = []
        with write_transaction(db_uri=self.db_uri) as db:
            owner = db.get(FactoryEventRow, window.launch_seq)
            if (owner is None or (task.project_id is not None and owner.project_id != task.project_id)
                    or (window.through_seq is None and not owns_engine_launch(db=db, launch=owner))):
                return
            cursor = db.get(EngineAdapterCursor, task.id) or EngineAdapterCursor(session_id=task.id, last_at=owner.at)
            cursor.last_seq = max(cursor.last_seq, window.after_seq)
            for raw in batch:
                if raw.seq <= cursor.last_seq:
                    continue
                data = ask_data(raw) if self.observe_ask is not None else None
                if self.observe_ask is not None and data is not None:
                    live = self._live_task(session_id=task.id, seq=raw.seq)
                    writes = self.observe_ask(EngineAskInput(
                        session=db, launch=owner, event=raw, data=data, cursor=cursor, task=live or task,
                        live=live is not None,
                    ))
                    if writes is not None:
                        published |= writes.opened is not None or bool(writes.closed)
                        if writes.opened is not None and writes.hold is not None:
                            holds.append((writes.opened, writes.hold))
                        released.extend(writes.closed)
                # The user's Stop was still stopping the turn, whose end clears the mark.
                stopping = cursor.cancel_requested
                try:
                    if is_confirmed_steer(raw):
                        receipt = ConfirmedSteer.model_validate(raw.data)
                        if owner.at <= receipt.sent_at <= raw.timestamp:
                            add_redirect(session=db, session_id=task.id, source="engine", at=receipt.sent_at,
                                         engine_turn_id=receipt.turn_id)
                    mapped = list(project_engine_event(task=task, launch=owner, cursor=cursor, raw=raw,
                                  gap=first > cursor.last_seq + 1))
                except ValidationError:
                    mapped = [events.AdapterDegraded(
                        session_id=task.id, user_id=owner.user_id, project_id=owner.project_id, work_item_id=owner.work_item_id,
                        harness="codex_engine", source="engine", source_event_id=f"{task.id}:{raw.seq}", at=raw.timestamp,
                        data=events.AdapterDegradedData(reason="invalid_engine_event", gap=(raw.timestamp, raw.timestamp)),
                    )]
                for event in mapped:
                    if event.kind == "turn.started" and event.data.engine_turn_id:
                        event = apply_engine_input(db=db, launch=owner, event=event)
                    if event.kind == "subagent.started":
                        # A successful spawn call and a later lifecycle item can
                        # both report the same child, under different Code sequences.
                        previous = db.exec(select(FactoryEventRow.seq).where(
                            FactoryEventRow.session_id == task.id, FactoryEventRow.source == "engine",
                            FactoryEventRow.kind == "subagent.started",
                            FactoryEventRow.data["agent_id"].as_string() == event.data.agent_id,
                        ).limit(1)).first()
                        if previous is not None:
                            continue
                    if append_in_transaction(session=db, event=event).stored:
                        published = True
                        if (event.kind == "turn.started" and owner.work_item_id
                                and owner.data.get("flow_agent") in WRITERS
                                and branch_worktrees.has_branch_authority(session=db, session_id=task.id)):
                            # Preparation and launch binding can still fail before a turn
                            # exists. Confirm its checkout with the first real engine turn.
                            # A hold released before this event is projected has nothing to
                            # confirm, and raising here would stop the session's projection.
                            branch_worktrees.confirm(session=db, session_id=task.id, owner=owner.user_id,
                                                     project_id=owner.project_id, work_item_id=owner.work_item_id)
                        if event.kind in {"turn.ended", "failed"}:
                            released.extend(withdraw_for_session_event(session=db, event=event))
                        if event.kind == "turn.ended" and not stopping:
                            keep_engine_closes_in_transaction(session=db, launch=owner, ended=event)
                if "factory_tray_instruction" in raw.data:
                    from cowork.factory.tray_native import read_engine_receipt

                    read_engine_receipt(db=db, launch=owner, raw=raw)
                    published = True
                cursor.last_seq = raw.seq
                cursor.last_at = raw.timestamp
            cursor.last_seq = max(cursor.last_seq, through)
            db.add(cursor)
            position = cursor.last_seq
        self._forget_live_openings(session_id=task.id, through=position)
        broker = get_ask_broker(db_uri=self.db_uri)
        # The drain still holds the writer lock, so no answer reaches an ask
        # between its committed opening and its hold. An ask the same batch
        # closed releases its hold again at once.
        for ask_id, hold in holds:
            broker.attach_hold(ask_id=ask_id, hold=hold)
        if published:
            notifier_for(db_uri=self.db_uri).publish()
        if released:
            broker.release_closed(ask_ids=released)
        return position
