"""Record the turns of the Anton agents Factory started, from their chats' streams.

An Anton agent is a conversation: its Factory session id is the conversation
id. ``RunRegistry.start`` asks ``AntonEvents.observe`` about every interactive
turn, on a worker thread. It follows a turn only when the Factory store holds
an active launcher launch of harness ``anton`` for the conversation, with the
agent's session record. A Composer chat, a scheduled run and a channel turn
get no observer, so they get no event, ask or row. The observer then records
the turn only when its ``response.created`` names Anton, or names Cowork's
direct answer to a request that picked Anton (``TurnContext.harness``), and
drops a turn another harness ran in the chat. A turn that fails or stops
before its ``response.created`` is recorded as the agent's when its request
picked Anton, and dropped otherwise. Each turn of the agent's starts with a
model or effort change when its picks (``TurnContext.picks``) differ from the
agent's own, so a send on another harness changes none of the agent's picks.
A turn the sidecar started for a Stop's wrap-up (``cowork.factory.anton_wrap_up``)
carries that attempt in its ``TurnContext``, and opens with ``opened_by``
"wrap_up" while the attempt is still the row's wrap-up; every other turn is
the start line's or the person's.

The observer reads each frame the turn's buffer writes on the event loop and
hands what Factory keeps to one FIFO writer thread, which writes it in the
order the frames came. The writer checks in each write that the launch is
still the one the turn started under, so a turn the user ended or whose chat
was deleted writes nothing more.

The turn's Factory tools act under the launch its observer pinned: the
harness takes that launch for the turn whose producer runs (``turn_launch``)
and reads none of its own. So a turn's records and its tools name the same
launch, and a turn whose read found no launch, or failed, gets neither.

The answer route's note of where the person answered waits here, in memory,
until the turn's ``response.ask_user_answered`` frame arrives. Notes are kept
only for conversations a live observer follows.
"""

import logging
import threading
from collections import Counter, deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.common.logger import log_context
from cowork.factory import events, session_wrap_up
from cowork.factory.dialect import SQLITE_BUSY_CODES, sqlite_code
from cowork.factory.input_contracts import TrayInput
from cowork.factory.anton_asks import OpenedQuestion, ask_user_tool_used, close_anton_ask, open_anton_ask, withdraw_asks
from cowork.factory.anton_capture import (
    ASK_USER_TOOL, CAPTURED_FRAME_TYPES, GENERIC_TOOL_ROLE, TOOL_END_ROLES, AntonAskAnswered, AntonAskUser,
    AntonCapture, AntonCompacted, AntonCreated, AntonEnded, AntonThought, AntonToolOutcome, AskUserInput,
    ask_user_input, capture_frame, ends_without_tool_done,
)
from cowork.factory.anton_event_map import (
    AntonScope, chat_deleted, compacted, effort_changed, interrupted_by_restart, model_changed, session_started,
    tool_used, turn_end_plan, turn_ended, turn_started,
)
from cowork.factory.ask_broker import get_ask_broker, withdraw_for_session_event
from cowork.factory.event_stream import append_event, append_in_transaction
from cowork.factory.events import SessionLaunchingData, TurnStartedData
from cowork.factory.launch_memory import memory_project_path
from cowork.factory.models import FactoryEventRow, FactorySessionRecordRow, FactorySessionRow, FactoryWorktree
from cowork.factory.notifier import notifier_for
from cowork.factory.plan_estimates import ANTON_PLAN_APPROVAL, plan_estimate_text
from cowork.factory.reply_waits import ReplyQuestion
from cowork.factory.session_launches import last_launch_state_in_transaction, launch_scope
from cowork.factory.session_state import SessionProjection
from cowork.factory.stop_commands import NoSuchAgent, StaleObservation, StopObservation, observe_stop
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.handlers.response_routing import DIRECT_HARNESS
from cowork.factory.tray_turns import launch_of
from cowork.streaming.registry import running_observation
from cowork.streaming.turn_observers import (
    AnswerNote, TurnContext, TurnEnding, TurnOutcome, TurnPicks, register_answer_hook,
    register_conversation_deleted_hook, register_turn_observer_factory, unregister_answer_hook,
    unregister_conversation_deleted_hook, unregister_turn_observer_factory,
)

if TYPE_CHECKING:
    from anton.core.llm.provider import ProviderUsageRecord

logger = logging.getLogger(__name__)

#: The row states a turn the previous process ran can have left behind.
_RUNNING_STATES = ("starting", "working", "needs_you", "stopping")
#: The phases of a Stop's wrap-up before the sidecar started its turn (``anton_wrap_up``).
_WRAP_UP_UNSTARTED = frozenset({"ready", "claimed", "authorized"})
#: The thought roles that end a scratchpad, memorize or recall call, by the tool each names.
_FAMILY_TOOLS = {role: role.split(".")[1] for role in TOOL_END_ROLES}


@dataclass(frozen=True)
class AntonLaunch:
    """The Factory launch an Anton turn runs under."""

    scope: AntonScope
    launch_seq: int
    model: str | None
    #: The scope the agent's Factory tools act under (``cowork.factory.anton_bridge``).
    tool_scope: SessionScope
    skill_bundle_digest: str | None = None
    usage_after: datetime | None = None


def read_anton_launch(*, db: Session, db_uri: str, session_id: str) -> AntonLaunch | None:
    """The conversation's active launcher launch of an Anton agent with its session record, read in the caller's
    transaction on the store at ``db_uri``; None for any other conversation."""
    current = last_launch_state_in_transaction(session=db, session_id=session_id)
    if current is None or not current[1] or current[0].harness != "anton":
        return None
    launch = current[0]
    record = db.get(FactorySessionRecordRow, session_id)
    owner = ("anton", launch.user_id, launch.project_id)
    if record is None or (record.agent, record.user_id, record.project_id) != owner:
        return None
    return AntonLaunch(
        scope=AntonScope(user_id=launch.user_id, project_id=launch.project_id, work_item_id=launch.work_item_id,
                         session_id=session_id),
        launch_seq=launch.seq, model=SessionLaunchingData.model_validate(launch.data).model,
        tool_scope=launch_scope(db_uri=db_uri, launch=launch), skill_bundle_digest=launch.skill_bundle_digest,
        usage_after=record.anton_usage_after,
    )


#: The launch each followed turn's observer pinned, by the turn's run id, from the observer's start to the turn's
#: end. The turn's harness takes the turn's Factory tools from it (``turn_launch``).
_turn_observers: dict[str, "AntonTurnObserver"] = {}


def _launch_cwd(*, session: Session, scope: AntonScope) -> str:
    """The first prepared folder in the launch's order, including a writer's shared branch checkout."""
    from cowork.factory.branch_worktrees import branch_leases

    leases = branch_leases(session=session, session_id=scope.session_id)
    if leases and leases[0].folder.owner_user_id == scope.user_id:
        return leases[0].folder.path
    path = session.exec(select(FactoryWorktree.path).where(
        FactoryWorktree.owner_user_id == scope.user_id, FactoryWorktree.session_id == scope.session_id,
    ).order_by(col(FactoryWorktree.position)).limit(1)).first()
    if path is not None:
        return path
    # An existing agent from before prepared Anton launches worked in the Project.
    project = memory_project_path(session=session, project_id=scope.project_id)
    return str(project) if project else ""


class _Write:
    """One write transaction's appends, and what they changed."""

    def __init__(self, *, db: Session) -> None:
        self.db = db
        self.changed = False
        self.earlier_deadline = False
        self.closed: list[str] = []

    def append(self, *, event: events.FactoryEvent) -> FactoryEventRow | None:
        """Store ``event``; its row, or None when the stream already holds it."""
        result = append_in_transaction(session=self.db, event=event)
        if not result.stored:
            return None
        self.changed = True
        if event.kind in {"session.ended", "interrupted"}:
            self.closed.extend(withdraw_for_session_event(session=self.db, event=event))
        return result.row

    def close(self, *, ask_ids: list[str]) -> None:
        if ask_ids:
            self.changed = True
            self.closed.extend(ask_ids)


@dataclass(frozen=True)
class _AskUserCall:
    """An ``ask_user`` call whose input ended, waiting for the question it asked."""

    tool_use_id: str
    #: The call's question and option values; None when its input could not be read.
    asked: AskUserInput | None


@dataclass
class _HeldCall:
    """A tool call whose input ended, waiting for the frame that says how it
    went: its scratchpad result, or its ``tool_done``."""

    name: str
    #: Whether the call failed when the turn ends before that frame came.
    #: Anton's turn loop (``ChatSession._stream_and_handle_tools``) sends a
    #: call's result or its ``tool_done`` when the call finishes or the loop
    #: refuses it. A call still held when the turn ends never finished: a
    #: cancel or a failure of the turn cut it, a limit's hand-back left it
    #: undispatched, or Anton raised while it prepared or ran the call's
    #: scratchpad cell. Only the calls the loop's interactive branch runs
    #: send no frame even when they finish (``ends_without_tool_done``), so
    #: they count as working.
    fails_unsettled: bool


class _AntonTurn:
    """What the writer knows of one turn. Only the writer thread reads or changes it."""

    def __init__(self, *, launch: AntonLaunch, run_id: str, picks: TurnPicks | None,
                 wrap_up_attempt_id: str | None = None, tray_input: TrayInput | None = None) -> None:
        self.tray_input = tray_input
        self.reads_tray = False
        self.tray_reply: str | None = None
        #: The question the turn's reply ended on.
        self.question: ReplyQuestion | None = None
        self.launch = launch
        self.run_id = run_id
        #: The model and effort the turn runs on (``TurnContext.picks``).
        self.picks = picks
        #: The Stop wrap-up the sidecar started this turn for (``TurnContext.wrap_up_attempt_id``).
        self.wrap_up_attempt_id = wrap_up_attempt_id
        self.turn_index: int | None = None
        self.turn_seq: int | None = None
        self.effort: str | None = None
        #: The name of each tool call whose input has started and not ended, by its tool_use_id.
        self.tools: dict[str, str] = {}
        #: The tool calls whose input ended and whose outcome has not arrived, by tool_use_id.
        self.held: dict[str, _HeldCall] = {}
        #: The ``ask_user`` calls whose input ended, oldest first, each waiting for its question.
        self.ask_user_calls: list[_AskUserCall] = []
        #: The ``ask_user`` call each of the model's questions answers, by question id.
        self.paired: dict[str, str] = {}
        self.questions: dict[str, OpenedQuestion] = {}
        #: Every ask this turn opened, which its end withdraws when still open.
        self.opened: list[str] = []
        self.asked: Counter[str] = Counter()
        self.compactions = 0
        self.failure_code: str | None = None

    @property
    def scope(self) -> AntonScope:
        return self.launch.scope

    def start(self, *, write: _Write, at: datetime) -> None:
        """The turn's ``turn.started``, after the launch's ``session.started`` when the launch has none yet,
        and after the change of the agent's model or effort when the turn runs on other picks."""
        db, scope = write.db, self.scope
        since_launch = select(FactoryEventRow).where(
            FactoryEventRow.session_id == scope.session_id, FactoryEventRow.source == "anton_stream",
            FactoryEventRow.seq > self.launch.launch_seq,
        )
        if db.exec(since_launch.where(FactoryEventRow.kind == "session.started").limit(1)).first() is None:
            write.append(event=session_started(scope=scope, run_id=self.run_id, at=at, cwd=_launch_cwd(session=db, scope=scope),
                                               model=self.launch.model))
        last = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == scope.session_id, FactoryEventRow.source == "anton_stream",
            FactoryEventRow.kind == "turn.started",
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        # A records delete removes the launch's turns, and the agent's row still
        # says its chat had one, so the person's next turn is not the start line.
        # A turn that runs on through Delete all writes its index back to the
        # row at its end, and the row drops a turn numbered below its index,
        # so the next turn counts on from the row's index too.
        stored = db.get(FactorySessionRow, scope.session_id)
        projection = SessionProjection.model_validate(stored.projection) if stored is not None else None
        if projection is not None and self.picks is not None:
            self.change_picks(write=write, recorded=projection.pick, at=at)
        had_turn = projection is not None and projection.conversation_had_turn
        first_since_launch = (last is None or last.seq < self.launch.launch_seq) and not had_turn
        last_index = TurnStartedData.model_validate(last.data).turn_index if last is not None else 0
        row_index = projection.turn_index if projection is not None and projection.turn_index is not None else 0
        index = max(last_index, row_index) + 1
        opened_by: events.TurnOpener = "start_line" if first_since_launch else "user"
        # Only the sidecar's own start carries a wrap-up attempt, and the turn is the wrap-up's only while that
        # attempt is still the row's wrap-up: one a Stop now replaced opens a turn of the person's.
        if projection is not None and session_wrap_up.is_current(row=projection, attempt_id=self.wrap_up_attempt_id):
            opened_by = "wrap_up"
        row = write.append(event=turn_started(scope=scope, run_id=self.run_id, at=at, turn_index=index,
                                              opened_by=opened_by))
        if row is not None:
            self.turn_index, self.turn_seq = index, row.seq
            # A valid pick change has already passed event validation and is projected in this transaction.
            if stored is not None:
                self.effort = SessionProjection.model_validate(stored.projection).pick.effort
            if self.tray_input is not None:
                from cowork.factory.tray_native import read_anton_input
                self.reads_tray = read_anton_input(db=db, key=self.tray_input, started=row, turn_id=self.run_id)

    def change_picks(self, *, write: _Write, recorded: events.HarnessPick, at: datetime) -> None:
        """The agent's model and effort changes, when the turn's send picked others than the row recorded.
        A pick Factory has no shape for, such as an effort the request never checks, is logged and
        skipped on its own, so the other pick's change and the turn are still recorded."""
        for change in (model_changed, effort_changed):
            try:
                event = change(scope=self.scope, run_id=self.run_id, recorded=recorded, picks=self.picks, at=at)
            except ValidationError:
                logger.warning("An Anton agent's pick change has no Factory shape", extra={
                    "event": "operation_failed", "operation": "record_anton_picks",
                    **log_context(conversation_id=self.scope.session_id),
                })
                continue
            if event is not None:
                write.append(event=event)

    def thought(self, *, frame: AntonThought) -> None:
        """Follow a tool call to the end of its input. Every call is then held
        until a frame says how it went, since Anton can still refuse a call
        whose input ended. An ``ask_user`` call waits for its question to close."""
        if frame.role in TOOL_END_ROLES:
            name = self.tools.pop(frame.tool_use_id, _FAMILY_TOOLS[frame.role])
        elif frame.role == GENERIC_TOOL_ROLE and frame.tool_use_id in self.tools:
            name = self.tools.pop(frame.tool_use_id)
            if name == ASK_USER_TOOL:
                self.ask_user_calls.append(_AskUserCall(tool_use_id=frame.tool_use_id,
                                                        asked=ask_user_input(content=frame.content)))
                return
        else:
            # A start: a scratchpad, memorize or recall role, or a generic tool's first frame.
            self.tools[frame.tool_use_id] = frame.label
            return
        self.held[frame.tool_use_id] = _HeldCall(
            name=name, fails_unsettled=not ends_without_tool_done(name=name, content=frame.content),
        )

    def outcome(self, *, write: _Write, frame: AntonToolOutcome, at: datetime) -> None:
        """Count a held call with the outcome its result or its ``tool_done`` gives, whichever comes first."""
        held = self.held.pop(frame.tool_use_id, None)
        if held is not None:
            write.append(event=tool_used(scope=self.scope, run_id=self.run_id, at=at, turn_index=self.turn_index,
                                         tool_name=held.name, tool_use_id=frame.tool_use_id, success=frame.success))

    def pair(self, *, frame: AntonAskUser) -> None:
        """Pair the model's question with the oldest ``ask_user`` call whose input asked it.

        Anton publishes no question for a call it refuses (one option, a
        duplicate value) and none for a call it drops, and ``generate_artifact``
        asks its own questions under ``ask:`` ids with no ``ask_user`` call.
        So a question pairs only with a call that asked the same question with
        the same option values, or with none, and a call no question answers
        is written as failed at the turn's end.
        """
        asked = frame.asked()
        for call in self.ask_user_calls:
            if call.asked == asked:
                self.ask_user_calls.remove(call)
                self.paired[frame.question_id] = call.tool_use_id
                return

    def ask(self, *, write: _Write, frame: AntonAskUser, at: datetime) -> None:
        estimate_text = None
        if frame.question_id.startswith("ask:"):
            self.pair(frame=frame)
            tool_scope = self.launch.tool_scope
            if tool_scope.flow_agent in ("build", "debug") and any(
                option.value == ANTON_PLAN_APPROVAL for option in frame.options
            ):
                estimate_text = plan_estimate_text(session=write.db, session_id=self.scope.session_id, scope=tool_scope)
        occurrence = self.asked[frame.question_id]
        self.asked[frame.question_id] += 1
        ask_id = open_anton_ask(
            db=write.db, scope=self.scope, run_id=self.run_id, launch_seq=self.launch.launch_seq,
            turn_seq=self._opening_turn_seq(db=write.db), frame=frame, at=at, occurrence=occurrence,
            estimate_text=estimate_text,
        )
        if ask_id is not None:
            write.changed = True
            self.questions[frame.question_id] = OpenedQuestion(ask_id=ask_id)
            self.opened.append(ask_id)

    def _opening_turn_seq(self, *, db: Session) -> int | None:
        """The ``turn.started`` an ask of this turn must open under, or None to skip that check.

        A records delete can remove the turn's start while the turn goes on:
        Delete all takes a running agent's records too. The turn's questions
        still open then. A later turn's start, when one exists, still refuses
        this turn's ask as stale.
        """
        kept_or_later = db.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == self.scope.session_id, FactoryEventRow.source == "anton_stream",
            FactoryEventRow.kind == "turn.started", col(FactoryEventRow.seq) >= self.turn_seq,
        ).limit(1)).first()
        return self.turn_seq if kept_or_later is not None else None

    def answered(self, *, write: _Write, frame: AntonAskAnswered, note: AnswerNote | None, at: datetime) -> None:
        opened = self.questions.pop(frame.question_id, None)
        if opened is not None:
            closed = close_anton_ask(db=write.db, scope=self.scope, ask_id=opened.ask_id, frame=frame, note=note, at=at)
            write.close(ask_ids=[closed] if closed else [])
        tool_use_id = self.paired.pop(frame.question_id, None)
        if tool_use_id is not None:
            write.append(event=ask_user_tool_used(scope=self.scope, run_id=self.run_id, at=at,
                                                  turn_index=self.turn_index, tool_use_id=tool_use_id, frame=frame))

    def end(self, *, write: _Write, ending: TurnEnding, at: datetime) -> None:
        """Close what the turn left open, then write how it ended."""
        if self.turn_index is None:
            return
        plan = turn_end_plan(ending=ending)
        for tool_use_id, held in self.held.items():
            # A call whose outcome never arrived.
            write.append(event=tool_used(scope=self.scope, run_id=self.run_id, at=at, turn_index=self.turn_index,
                                         tool_name=held.name, tool_use_id=tool_use_id,
                                         success=not held.fails_unsettled))
        for tool_use_id in [*(call.tool_use_id for call in self.ask_user_calls), *self.paired.values()]:
            # An ask_user call whose question never closed.
            write.append(event=tool_used(scope=self.scope, run_id=self.run_id, at=at, turn_index=self.turn_index,
                                         tool_name=ASK_USER_TOOL, tool_use_id=tool_use_id, success=False))
        self.held.clear()
        self.ask_user_calls.clear()
        self.paired.clear()
        self.questions.clear()
        write.close(ask_ids=withdraw_asks(db=write.db, scope=self.scope, ask_ids=self.opened, reason=plan.withdrawal,
                                          at=at))
        self.opened.clear()
        for event in turn_ended(scope=self.scope, run_id=self.run_id, at=at, turn_index=self.turn_index, plan=plan,
                                code=self.failure_code, reply=self.tray_reply, question=self.question):
            write.append(event=event)

    def end_unstarted(self, *, write: _Write, ending: TurnEnding, code: str | None, at: datetime) -> None:
        """Start and end a turn that failed or stopped before its
        ``response.created``, with the code of its ``response.failed``, so the
        row leaves Starting and a Stop is confirmed."""
        self.failure_code = code
        self.start(write=write, at=at)
        self.end(write=write, ending=ending, at=at)

    def apply(self, *, write: _Write, capture: AntonCapture, note: AnswerNote | None, at: datetime) -> None:
        if isinstance(capture, AntonCreated):
            if self.turn_index is None:
                self.start(write=write, at=at)
            return
        if self.turn_index is None:
            # The turn's start was never written, so nothing of it is.
            return
        if isinstance(capture, AntonThought):
            self.thought(frame=capture)
        elif isinstance(capture, AntonToolOutcome):
            self.outcome(write=write, frame=capture, at=at)
        elif isinstance(capture, AntonAskUser):
            self.ask(write=write, frame=capture, at=at)
        elif isinstance(capture, AntonAskAnswered):
            self.answered(write=write, frame=capture, note=note, at=at)
        elif isinstance(capture, AntonCompacted):
            self.compactions += 1
            write.append(event=compacted(scope=self.scope, run_id=self.run_id, at=at, count=self.compactions))
        elif isinstance(capture, AntonEnded):
            if capture.failed:
                self.failure_code = capture.code
                return
            self.question = capture.question
            if self.reads_tray:
                self.tray_reply = capture.reply


class AntonEventWriter:
    """One thread that runs the adapter's writes in the order they were queued."""

    def __init__(self) -> None:
        #: Guards the fields below. Held only to queue or take one write, never while a write runs.
        self._ready = threading.Condition()
        #: The writes queued and not yet started, oldest first.
        self._queued: deque[Callable[[], None]] = deque()
        #: Set by ``close``: the thread runs what is queued, then stops.
        self._closing = False
        #: Set once no write queued from now on can run: the thread stopped, or ``close`` gave up on it.
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="factory-anton-events", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, *, work: Callable[[], None]) -> None:
        """Queue ``work``. Never raises, and waits only for the queue's lock, so
        the event loop can call it. Work queued after the writer stopped is
        dropped, and logged."""
        with self._ready:
            if not self._stopped:
                self._queued.append(work)
                self._ready.notify()
                return
        _log_dropped(count=1)

    def flush(self, *, timeout: float = 5.0) -> bool:
        """Wait until everything queued so far is written. False when the wait timed out."""
        done = threading.Event()
        self.submit(work=done.set)
        return done.wait(timeout)

    def close(self, *, timeout: float) -> None:
        """Write what is queued, for up to ``timeout`` seconds, then stop.

        A thread that has not finished by then, as on a quit under load, runs
        no further write: what it has not started is dropped, and logged with
        its count. A write already running still finishes on the thread, and
        a quit can cut it short too.
        """
        with self._ready:
            self._closing = True
            self._ready.notify()
        self._thread.join(timeout)
        if not self._thread.is_alive():
            return
        with self._ready:
            self._stopped = True
            dropped = len(self._queued)
            self._queued.clear()
            self._ready.notify_all()
        _log_dropped(count=dropped)

    def retry_accounting(self, work: Callable[[], None]) -> None:
        """Keep the head of the FIFO until its accounting transaction commits or shutdown expires."""
        while True:
            try:
                work()
                return
            except OperationalError as exc:
                if sqlite_code(exc) not in SQLITE_BUSY_CODES:
                    raise
                with self._ready:
                    if self._ready.wait_for(lambda: self._stopped, timeout=0.1):
                        raise

    def _run(self) -> None:
        while True:
            with self._ready:
                while not self._queued and not self._closing:
                    self._ready.wait()
                if not self._queued:
                    self._stopped = True
                    return
                work = self._queued.popleft()
            try:
                work()
            except Exception:
                logger.exception("Could not record an Anton agent's event", extra={
                    "event": "operation_failed", "operation": "record_anton_event",
                })


def _log_dropped(*, count: int) -> None:
    """Log the writes the writer will never run, ``count`` of them."""
    logger.warning("Anton agent events were dropped unwritten", extra={
        "event": "operation_failed", "operation": "drain_anton_events", "count": count,
    })


class _AnswerNotes:
    """Where the person answered each question of a followed conversation, until its frame arrives."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._followed: Counter[str] = Counter()
        self._notes: dict[tuple[str, str], AnswerNote] = {}

    def follow(self, *, conversation_id: str) -> None:
        with self._lock:
            self._followed[conversation_id] += 1

    def forget(self, *, conversation_id: str) -> None:
        with self._lock:
            self._followed[conversation_id] -= 1
            if self._followed[conversation_id] > 0:
                return
            del self._followed[conversation_id]
            for key in [key for key in self._notes if key[0] == conversation_id]:
                del self._notes[key]

    def keep(self, *, note: AnswerNote) -> None:
        with self._lock:
            if note.conversation_id in self._followed:
                self._notes[(note.conversation_id, note.question_id)] = note

    def pop(self, *, conversation_id: str, question_id: str) -> AnswerNote | None:
        with self._lock:
            return self._notes.pop((conversation_id, question_id), None)


class AntonTurnObserver:
    """Queue one agent's frames on the event loop. The harness waits for admission on a worker thread."""

    frame_types = CAPTURED_FRAME_TYPES

    def __init__(self, *, adapter: "AntonEvents", context: TurnContext, launch: AntonLaunch) -> None:
        self._adapter = adapter
        self._conversation_id = context.conversation_id
        self._turn = _AntonTurn(launch=launch, run_id=context.run_id, picks=context.picks,
                                wrap_up_attempt_id=context.wrap_up_attempt_id, tray_input=context.tray_input)
        #: Whether the request picked Anton, which says whose a turn is that ends before its
        #: ``response.created``, and whose Cowork's direct answer is.
        self._picked_anton = context.harness == "anton"
        #: None until the turn's ``response.created`` names its harness, then whether it is one of the agent's own.
        self._anton: bool | None = None
        #: The code of a ``response.failed`` that came before any ``response.created``.
        self._unstarted_failure: str | None = None
        self._followed = True
        self._opener_finished = threading.Event()
        self._opener_committed = False
        _turn_observers[context.run_id] = self

    @property
    def launch(self) -> AntonLaunch:
        return self._turn.launch

    def wait_for_opener(self) -> bool:
        """Called off-loop before the harness can dispatch its first paid request."""
        return self._opener_finished.wait(timeout=15.0) and self._opener_committed

    def _open(self, work: Callable[..., None]) -> None:
        def commit() -> None:
            try:
                self._adapter._commit(launch=self.launch, apply=work, opening=True)
            except OperationalError:
                # start() assigns these inside the transaction. Rollback must also reset its in-memory result.
                self._turn.turn_index = self._turn.turn_seq = None
                self._turn.effort = None
                self._turn.reads_tray = False
                raise

        try:
            self._adapter.writer.retry_accounting(commit)
            self._opener_committed = self._turn.turn_seq is not None
        finally:
            self._opener_finished.set()

    def usage_context(self):
        from anton.core.llm.provider import observe_usage

        if self.launch.usage_after is not None:
            return observe_usage(self.record_usage, disable_model_failover=True, on_gateway_attempt=self.gateway_request)
        return observe_usage(self.record_usage, disable_model_failover=True, on_gateway_request=self.gateway_request)

    def gateway_request(self, session_id: str, trace_id: str | None = None) -> None:
        """Mark an actual tagged gateway request, even if its response never reaches the usage sink."""
        if session_id != self._conversation_id:
            return
        from cowork.factory.mindshub_reads import mark_anton_mindshub_source

        def mark(*, write: _Write) -> None:
            mark_anton_mindshub_source(session=write.db, session_id=session_id, trace_id=trace_id)
            write.changed = True

        self._adapter.submit_usage(turn=self._turn, work=mark)

    def record_usage(self, record: "ProviderUsageRecord") -> None:
        """Called on the provider's task or scratchpad thread. Attribution remains on the FIFO writer."""
        def store(*, write: _Write) -> None:
            from cowork.factory.anton_usage import measurement
            from cowork.factory.measurement_writer import record_request_in_transaction

            turn = self._turn
            request = measurement(record=record, session_id=self._conversation_id,
                                  turn_index=turn.turn_index, effort=turn.effort)
            result = record_request_in_transaction(session=write.db, request=request, now=datetime.now(UTC))
            write.changed = bool(result.stored)
            write.earlier_deadline = result.earlier_deadline

        self._adapter.submit_usage(turn=self._turn, work=store)

    def on_frame(self, *, event_type: str, data: dict[str, Any]) -> None:
        if self._anton is False:
            return
        capture = capture_frame(event_type=event_type, data=data, tray_input=self._turn.tray_input is not None)
        if capture is None:
            return
        if self._anton is None:
            if isinstance(capture, AntonEnded) and capture.failed:
                self._unstarted_failure = capture.code
            if not isinstance(capture, AntonCreated):
                return
            # Cowork's direct answer (DIRECT_HARNESS) replies in the chat through the same turn
            # registry without starting a harness, whichever harness the request picked. It is
            # the agent's turn only when the request picked Anton. Any other label is another
            # harness the person picked for the chat.
            self._anton = capture.harness == "anton" or (capture.harness == DIRECT_HARNESS and self._picked_anton)
            if not self._anton:
                self._stop_following()
                return
        note = None
        if isinstance(capture, AntonAskAnswered):
            note = self._adapter.notes.pop(conversation_id=self._conversation_id, question_id=capture.question_id)
        work = partial(self._turn.apply, capture=capture, note=note, at=datetime.now(UTC))
        if isinstance(capture, AntonCreated):
            self._adapter.writer.submit(work=partial(self._open, work))
        else:
            self._adapter.submit(turn=self._turn, work=work)

    def on_end(self, *, outcome: TurnOutcome) -> None:
        _turn_observers.pop(self._turn.run_id, None)
        self._stop_following()
        if self._anton:
            self._adapter.submit(turn=self._turn, work=partial(
                self._turn.end, ending=outcome.ending, at=datetime.now(UTC),
            ))
        elif self._anton is None and self._picked_anton and outcome.ending in {"error", "cancelled"}:
            # An Anton turn failed or stopped before its response.created, as
            # when saving the question failed. The factory already found the
            # agent's launch, so the turn is the agent's own. A turn another
            # harness would have run in the chat writes nothing, as it would
            # once its response.created named that harness.
            self._adapter.submit(turn=self._turn, work=partial(
                self._turn.end_unstarted, ending=outcome.ending, code=self._unstarted_failure, at=datetime.now(UTC),
            ))

    def _stop_following(self) -> None:
        if self._followed:
            self._followed = False
            self._adapter.notes.forget(conversation_id=self._conversation_id)


class AntonEvents:
    """The Anton adapter of one Factory store: its turn observers, its hooks and its writer."""

    def __init__(self, *, db_uri: str) -> None:
        self.db_uri = db_uri
        self.notes = _AnswerNotes()
        self.writer = AntonEventWriter()
        # A hook call already under way when the adapter closes finds it closed and does nothing.
        self._open = True

    def start(self) -> None:
        self.writer.start()

    def close(self, *, timeout: float) -> None:
        """Take the hooks back, then write what is queued, for up to ``timeout``
        seconds. What is still queued then is dropped and logged (``AntonEventWriter.close``)."""
        self._open = False
        self.unregister()
        self.writer.close(timeout=timeout)

    def register(self) -> None:
        """Hand the observer factory and the hooks to the turn registry and the routes,
        which call each of them with one positional argument. Registering twice registers once."""
        register_turn_observer_factory(factory=self.observe)
        register_answer_hook(hook=self.keep_note)
        register_conversation_deleted_hook(hook=self.chat_deleted)

    def unregister(self) -> None:
        """Take the observer factory and the hooks back, so a turn start no longer asks this adapter."""
        unregister_turn_observer_factory(factory=self.observe)
        unregister_answer_hook(hook=self.keep_note)
        unregister_conversation_deleted_hook(hook=self.chat_deleted)

    def keep_note(self, note: AnswerNote) -> None:
        if self._open:
            self.notes.keep(note=note)

    def observe(self, context: TurnContext) -> AntonTurnObserver | None:
        """The turn's observer, or None for a turn that is no Factory Anton agent's. Runs on a worker thread."""
        if not self._open or not context.interactive:
            return None
        try:
            with read_transaction(db_uri=self.db_uri) as db:
                launch = read_anton_launch(db=db, db_uri=self.db_uri, session_id=context.conversation_id)
        except Exception:
            logger.warning("Could not read the chat's Factory launch, so an Anton agent's turn may go unrecorded "
                           "and gets no Factory tool", exc_info=True, extra={
                               "event": "operation_failed", "operation": "read_anton_launch",
                               **log_context(conversation_id=context.conversation_id),
                           })
            return None
        if launch is None:
            return None
        self.notes.follow(conversation_id=context.conversation_id)
        return AntonTurnObserver(adapter=self, context=context, launch=launch)

    def submit(self, *, turn: _AntonTurn, work: Callable[..., None]) -> None:
        self.writer.submit(work=partial(self._commit, launch=turn.launch, apply=work))

    def submit_usage(self, *, turn: _AntonTurn, work: Callable[..., None]) -> None:
        """A paid call belongs to the durable turn that launched it, even after End or a relaunch.
        Delete records removes that opener and its late receipts must never rebuild the deleted facts."""
        def apply(*, write: _Write) -> None:
            if turn.turn_seq is None:
                return
            db, scope = write.db, turn.scope
            opened = db.get(FactoryEventRow, turn.turn_seq)
            if (opened is None or opened.kind != "turn.started" or opened.session_id != scope.session_id
                    or opened.source_event_id != f"{turn.run_id}:turn"):
                return
            original = launch_of(session=db, session_id=scope.session_id, seq=opened.seq)
            if original is None or original.seq != turn.launch.launch_seq:
                return
            owner = db.get(FactorySessionRecordRow, scope.session_id)
            if owner is None or (owner.agent, owner.user_id, owner.project_id) != ("anton", scope.user_id, scope.project_id):
                return
            work(write=write)

        commit = partial(self._commit, launch=None, apply=apply)
        self.writer.submit(work=partial(self.writer.retry_accounting, commit))

    def chat_deleted(self, conversation_id: str) -> None:
        """End the agent whose chat was deleted, which withdraws its open asks."""
        if not self._open:
            return
        at = datetime.now(UTC)

        def apply(*, write: _Write) -> None:
            launch = read_anton_launch(db=write.db, db_uri=self.db_uri, session_id=conversation_id)
            if launch is not None:
                write.append(event=chat_deleted(scope=launch.scope, at=at))

        self.writer.submit(work=partial(self._commit_for_agent, session_id=conversation_id, apply=apply))

    def _commit_for_agent(self, *, session_id: str, apply: Callable[..., None]) -> None:
        """Run ``apply`` in one write transaction when the conversation is an
        Anton agent's. Most are not, so a read finds that first and takes no
        write lock; ``apply`` reads the launch again inside the write."""
        with read_transaction(db_uri=self.db_uri) as db:
            if read_anton_launch(db=db, db_uri=self.db_uri, session_id=session_id) is None:
                return
        self._commit(launch=None, apply=apply)
        from cowork.factory.anton_launch import release_ended_anton

        release_ended_anton(db_uri=self.db_uri, session_id=session_id)

    def _commit(self, *, launch: AntonLaunch | None, apply: Callable[..., None], opening: bool = False) -> None:
        """Run ``apply`` in one write transaction. With ``launch``, only while it is the session's active launch."""
        with write_transaction(db_uri=self.db_uri) as db:
            if launch is not None:
                current = read_anton_launch(db=db, db_uri=self.db_uri, session_id=launch.scope.session_id)
                if (current is None or current.launch_seq != launch.launch_seq
                        or (opening and current.usage_after != launch.usage_after)):
                    return
            write = _Write(db=db)
            apply(write=write)
        if write.changed:
            notifier_for(db_uri=self.db_uri).publish()
        elif write.earlier_deadline:
            notifier_for(db_uri=self.db_uri).publish_deadline()
        if write.closed:
            get_ask_broker(db_uri=self.db_uri).release_closed(ask_ids=write.closed)


def sweep_interrupted_anton_agents(*, db_uri: str) -> None:
    """Mark Interrupted each Anton agent whose turn the previous process left running.

    Runs at startup after ``AskBroker.recover``, which has closed their asks
    as "Cowork restarted", so the row is never left Needs you.

    A Stopping agent whose wrap-up turn the previous process hadn't started
    yet runs no turn, so it keeps its Stop. A grant the previous process held
    goes back to ``ready`` with an ``unconfirmed`` receipt
    (``session_wrap_up.feedback``), and the next stop-ready poll starts the
    wrap-up (``anton_wrap_up``).
    """
    from uuid import UUID

    from cowork.coding.workspace import WorkspaceError
    from cowork.factory.anton_launch import confirm_anton_first_turn, fail_anton_start, release_ended_anton
    from cowork.factory.session_launches import LaunchSequenceError
    from cowork.factory.worktrees import WorktreeRefused
    from cowork.factory.models import AskRow, FactoryLaunchCancellation, FactoryWorktree, FactoryWorktreePorts
    from cowork.models.message import Message

    state = col(FactorySessionRow.projection)["state"].as_string()
    harness = col(FactorySessionRow.projection)["harness"].as_string()
    with read_transaction(db_uri=db_uri) as db:
        rows = db.exec(select(FactorySessionRow).where(harness == "anton", state.in_(_RUNNING_STATES))).all()
        unstarted = db.exec(select(AskRow.launch_session_id, AskRow.ask_id).join(
            FactorySessionRow, FactorySessionRow.session_id == AskRow.launch_session_id,
        ).where(harness == "anton", col(AskRow.go_used_at).is_(None))).all()
    # The sidecar stopped after binding the go and before the first turn. A
    # fresh click can retry it; restarting the sidecar never sends a prompt.
    unstarted_ids = set()
    for session_id, ask_id in unstarted:
        with read_transaction(db_uri=db_uri) as db:
            saved = db.exec(select(Message.id).where(
                Message.conversation_id == UUID(session_id), Message.role == "user",
            ).limit(1)).first()
        if saved is not None:
            confirm_anton_first_turn(db_uri=db_uri, session_id=session_id, ask_id=ask_id)
        else:
            fail_anton_start(db_uri=db_uri, session_id=session_id, ask_id=ask_id)
            unstarted_ids.add(session_id)
    # Failed first turns retain a cancellation receipt across restarts, including when a drive is offline.
    ended = (state == "done") | col(FactorySessionRow.session_id).in_(select(FactoryLaunchCancellation.session_id))
    with read_transaction(db_uri=db_uri) as db:
        unreleased = db.exec(select(FactorySessionRow.session_id).join(
            FactoryWorktreePorts, FactorySessionRow.session_id == FactoryWorktreePorts.session_id,
        ).where(harness == "anton", ended)).all()
        detached = db.exec(select(FactorySessionRow.session_id).join(
            FactoryWorktree, FactorySessionRow.session_id == FactoryWorktree.session_id,
        ).where(harness == "anton", ended, FactoryWorktree.kind != "project_folder",
                col(FactoryWorktree.removed_at).is_(None))).all()
    for session_id in set(unreleased) | set(detached):
        try:
            release_ended_anton(db_uri=db_uri, session_id=session_id)
        except (OSError, WorkspaceError, WorktreeRefused, LaunchSequenceError):
            # Leave the checkout and its reservation recorded for a later sweep.
            logger.warning("Could not release the ended Anton checkout %s", session_id, exc_info=True)
    at = datetime.now(UTC)
    for row in rows:
        if row.session_id in unstarted_ids:
            continue
        projection = SessionProjection.model_validate(row.projection)
        attempt = projection.stop_attempt
        if (attempt is not None and attempt.how == "wrap_up" and not attempt.turn_open
                and attempt.phase in _WRAP_UP_UNSTARTED):
            if attempt.phase != "ready":
                # A refused receipt means the attempt moved on since the read, as when a Stop now replaced it.
                with suppress(NoSuchAgent, StaleObservation):
                    observe_stop(db_uri=db_uri, owner=row.user_id, observation=StopObservation(
                        session_id=row.session_id, attempt_id=attempt.id, outcome="unconfirmed", at=at,
                    ))
            continue
        scope = AntonScope(user_id=row.user_id, project_id=row.project_id, work_item_id=projection.work_item_id,
                           session_id=row.session_id)
        append_event(db_uri=db_uri, event=interrupted_by_restart(scope=scope, at=at))


def turn_launch() -> AntonLaunch | None:
    """The launch an observer pinned for the records of the turn whose producer runs in this context
    (``AntonEvents.observe``), so the turn's Factory tools act under that same launch. None for a turn no observer
    follows: a Composer chat's, a scheduled run's, one whose launch read failed, and one the registry started without
    its observers (``registry.running_observation``)."""
    observer = turn_observer()
    return observer.launch if observer is not None else None


def turn_observer() -> AntonTurnObserver | None:
    """The observer the registry pinned for the running producer, if it still follows its launch."""
    observation = running_observation()
    return None if observation is None else _turn_observers.get(observation.context.run_id)


_registered: AntonEvents | None = None


def registered_anton_store() -> str | None:
    """The active Factory store, or None in an ordinary Cowork deployment."""
    return _registered.db_uri if _registered is not None else None


def register_anton_hooks(*, db_uri: str, drain_seconds: float) -> AntonEvents:
    """Start following Anton agents' turns in this process. Called at server
    start. An adapter a previous start left registered first writes what it
    has queued, for up to ``drain_seconds``, as a shutdown does."""
    global _registered
    if _registered is not None:
        _registered.close(timeout=drain_seconds)
    adapter = AntonEvents(db_uri=db_uri)
    adapter.start()
    adapter.register()
    _registered = adapter
    return adapter


def close_anton_hooks(*, timeout_seconds: float) -> None:
    """Stop following new turns, then write the queued events of the turns the
    shutdown ended, for up to ``timeout_seconds``. What is still queued then is
    dropped and logged with its count (``AntonEventWriter.close``)."""
    global _registered
    if _registered is not None:
        _registered.close(timeout=timeout_seconds)
        _registered = None
