"""Project turn boundaries, human waits, and request intervals inside the event's transaction."""

from collections.abc import Callable
from datetime import datetime, timedelta

import sqlalchemy as sa
from sqlmodel import Session, col, select

from cowork.factory import measurement_intervals as intervals
from cowork.factory import measurement_rollups as rollups
from cowork.factory.ask_records import NONBLOCKING_ASK_KINDS, opened_ahead
from cowork.factory.events import FactoryEvent, ToolUsed, TurnEnded, TurnEndedData, TurnStarted, ran_late
from cowork.factory.measurement_boundaries import boundary_event, latest_observation, observations, recorded_boundary
from cowork.factory.measurement_contracts import TurnRecord
from cowork.factory.models import (
    AskRow, FactoryConversationRecordRow, FactoryEventRow, MeasurementAskWindow, MeasurementClock,
    PendingMeasurement,
)

CloseTurn = Callable[[Session, TurnRecord], None]
Background = Callable[[Session, str, float], None]

SETTLE_DELAY = timedelta(seconds=30)
_TURN_SOURCES = {"hook": "hook", "engine": "engine", "anton_stream": "anton", "agent_view": "agent_view"}
# A delivered answer ends the agent's wait before the ask itself closes, unless its Terminal still asks.
_ASK_EVENTS = {"ask.opened", "ask.sent", "ask.returned", "ask.answered", "ask.expired", "ask.withdrawn"}

def _record_ask(
    session: Session, session_id: str, kind: str, ask_id: str, ask_kind: str | None, source: str | None, at: datetime,
) -> bool:
    if kind == "ask.opened" and (ask_kind in NONBLOCKING_ASK_KINDS or opened_ahead(kind=ask_kind, source=source)):
        return False
    window = session.get(MeasurementAskWindow, (session_id, ask_id))
    if window is None:
        window = MeasurementAskWindow(session_id=session_id, ask_id=ask_id)
        session.add(window)
    if kind == "ask.opened":
        window.began_at = min(at, window.began_at or at)
    elif kind == "ask.returned":
        # The sub-issues' card opens ahead of Build's calls, so its window begins when a part first waits on it.
        window.began_at = window.began_at or at
        window.resolved_at = None
    else:
        window.resolved_at = min(at, window.resolved_at or at)
    return True


def _initial_asks(session: Session, session_id: str, at: datetime) -> list[str]:
    # An ask may have opened on a build which did not yet project measurement windows.
    for ask_id, kind, source, opened in session.exec(
        select(AskRow.ask_id, AskRow.kind, AskRow.source, AskRow.opened_at).where(
            AskRow.session_id == session_id, AskRow.state == "open", AskRow.opened_at <= at,
            # A question on the agent's Library page waits on the user, never the agent.
            col(AskRow.kind).not_in(NONBLOCKING_ASK_KINDS), col(AskRow.page_id).is_(None),
        )
    ):
        if opened_ahead(kind=kind, source=source):
            continue
        if session.get(MeasurementAskWindow, (session_id, ask_id)) is None:
            session.add(MeasurementAskWindow(session_id=session_id, ask_id=ask_id, began_at=opened))
    return list(session.exec(select(MeasurementAskWindow.ask_id).where(
        MeasurementAskWindow.session_id == session_id, col(MeasurementAskWindow.began_at) <= at,
        sa.or_(col(MeasurementAskWindow.resolved_at).is_(None), col(MeasurementAskWindow.resolved_at) > at),
    )).all())


def _open(session: Session, event: TurnStarted, at: datetime, add_background: Background | None) -> MeasurementClock | None:
    source = _TURN_SOURCES.get(event.source)
    if event.source == "sidecar" and event.harness == "claude_code" and event.data.opened_by == "mail":
        # The sidecar releases the Claude Code mail-wait hook. A later agent-view boundary may supersede it.
        source = "hook"
    if source is None:
        return None
    previous = session.exec(select(MeasurementClock).where(
        MeasurementClock.session_id == event.session_id, col(MeasurementClock.ended_at) <= at,
    ).order_by(col(MeasurementClock.ended_at).desc()).limit(1)).first()
    if previous is not None and previous.background_after_end:
        assert previous.ended_at is not None
        if add_background is not None:
            add_background(session, event.session_id, (at - previous.ended_at).total_seconds())
        previous.background_after_end = False
    table = FactoryConversationRecordRow
    conversations = select(table.index).where(table.session_id == event.session_id, col(table.codex_usage_only).is_(False))
    if event.harness == "codex_tab":
        # A prompt hook can arrive before the OTLP start and finish admission after it. Prefer its native
        # conversation, including the earliest later start when none had begun at the hook's timestamp.
        if event.harness_session_id is not None:
            native = col(table.harness_session_id).is_not_distinct_from(event.harness_session_id)
            conversations = conversations.order_by(native.desc())
        later_start = sa.case((table.started_at > at, table.started_at))
        conversations = conversations.order_by(later_start.asc().nulls_first(), col(table.ended_at).is_(None).desc(),
                                               col(table.ended_at).desc())
    else:
        conversations = conversations.where(table.started_at <= at)
    conversation = session.exec(conversations.order_by(col(table.index).desc()).limit(1)).first()
    clock = MeasurementClock(
        session_id=event.session_id, turn_index=event.data.turn_index, conversation_index=conversation or 1,
        harness_session_id=event.harness_session_id, opened_by=event.data.opened_by,
        source=source, began_at=at, observed_at=at,
        open_asks=[] if source == "anton" else _initial_asks(session, event.session_id, at),
    )
    session.add(clock)
    return clock


def _schedule(session: Session, session_id: str, at: datetime, turn_index: int | None = None) -> None:
    pending = sa.update(PendingMeasurement).where(
        PendingMeasurement.session_id == session_id, col(PendingMeasurement.retry_at).is_(None),
        col(PendingMeasurement.due_at).is_(None),
    )
    if turn_index is not None:
        pending = pending.where(PendingMeasurement.turn_index == turn_index)
    session.execute(pending.values(due_at=at + SETTLE_DELAY))


def open_compaction_clock(session: Session, *, session_id: str, conversation: str, conversation_index: int,
                          turn_index: int, at: datetime) -> None:
    """Start a measured standalone manual command from PreCompact, with its own recorded native turn id."""
    session.add(MeasurementClock(
        session_id=session_id, harness_session_id=conversation, turn_index=turn_index, conversation_index=conversation_index,
        opened_by="compaction", source="hook", began_at=at, observed_at=at,
        open_asks=_initial_asks(session, session_id, at), compactions={"manual": 1},
    ))


def _seconds(total: float) -> float:
    """A clock's seconds to the microsecond its timestamps hold. Each span adds
    its seconds as a float, so a sum can come out as 119.99999999999999 for
    two minutes."""
    return round(max(0, total), 6)


def _close(session: Session, clock: MeasurementClock, event: FactoryEvent, at: datetime, close_turn: CloseTurn) -> None:
    if event.harness == "codex_tab" and event.kind in {"turn.started", "session.ended", "session.launching"}:
        # A new command or process boundary can establish that the previous attempt was the final failure.
        # Retries with the same native turn id keep their clock, even after a long pause.
        failure = _final_codex_failure(session, clock, through=at)
        if failure is not None:
            event = failure
            at = failure.at
    ended = max(at, clock.began_at)
    if event.harness == "claude_code":
        from cowork.factory.otlp_store import reconcile_closing_turn

        reconcile_closing_turn(session, clock, ended)
    consistent = intervals.finish_intervals(
        session, clock, ended, idle_expires_at=ended + SETTLE_DELAY if event.harness == "claude_code" else None,
    )
    clock.ended_at = ended
    if event.kind == "turn.ended":
        tasks = event.data.background_tasks
        clock.background_after_end = tasks is not None and tasks.count > 0
    if event.source == "agent_view":
        clock.source = "agent_view"
    # Late adapter gaps are evaluated by every reader through the turn-record view.
    turn = TurnRecord.model_validate({
        "session_id": clock.session_id, "turn_index": clock.turn_index, "harness_session_id": clock.harness_session_id,
        "conversation_index": clock.conversation_index, "opened_by": clock.opened_by, "source": clock.source,
        "began_at": clock.began_at, "ended_at": ended, "working_seconds": _seconds(clock.working),
        "waiting_on_person_seconds": _seconds(clock.waiting), "idle_gap_seconds": _seconds(clock.idle),
        # A session's end, a new launch or the next turn's start ends a turn whose own end never came.
        "complete": consistent and event.kind not in {"session.ended", "session.launching", "turn.started"},
        "interrupted": event.kind in {"stopped", "interrupted"} or (event.kind == "turn.ended" and event.data.reason == "interrupt"),
        "compactions": clock.compactions,
    })
    close_turn(session, turn)
    _schedule(session, clock.session_id, ended, clock.turn_index)


def _final_codex_failure(session: Session, clock: MeasurementClock, *, through: datetime) -> TurnEnded | None:
    if clock.opened_by == "compaction":
        native = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == clock.session_id, FactoryEventRow.harness_session_id == clock.harness_session_id,
            FactoryEventRow.source == "hook", FactoryEventRow.kind == "compacted", FactoryEventRow.at == clock.began_at,
        ).order_by(FactoryEventRow.seq).limit(1)).first()
    else:
        opener = recorded_boundary(session, clock.session_id, clock.turn_index, "turn.started", source="hook")
        native = session.get(FactoryEventRow, opener) if opener is not None else None
    if native is None or not native.prompt_id or not clock.harness_session_id:
        return None
    event = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == clock.session_id, FactoryEventRow.seq > native.seq,
        FactoryEventRow.kind == "model_request.observed", FactoryEventRow.source == "hook",
        FactoryEventRow.harness_session_id == clock.harness_session_id, FactoryEventRow.prompt_id == native.prompt_id,
        col(FactoryEventRow.data)["thread_id"].as_string() == clock.harness_session_id, FactoryEventRow.at <= through,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    kind = "foreground_compaction" if clock.opened_by == "compaction" else "sampling"
    if event is None or event.data["phase"] != "failed" or event.data["kind"] != kind:
        return None
    return TurnEnded(user_id=event.user_id, project_id=event.project_id, work_item_id=event.work_item_id,
                     session_id=clock.session_id, harness="codex_tab", harness_session_id=clock.harness_session_id,
                     source="hook", prompt_id=native.prompt_id, at=event.at,
                     data=TurnEndedData(turn_index=clock.turn_index, reason="failed"))


def _recover_time(session: Session, clock: MeasurementClock, ended: datetime) -> None:
    for at, kind, ask_id, ask_kind, trigger in observations(session, clock.session_id, clock.turn_index, clock.began_at, ended):
        intervals.advance(session, clock, at)
        if kind in _ASK_EVENTS:
            # The replay reads no event's source, so the ask's own row says whether Cowork opened it.
            ask = session.get(AskRow, ask_id) if kind == "ask.opened" else None
            _record_ask(session, clock.session_id, kind, ask_id, ask_kind, ask.source if ask is not None else None, at)
        elif kind == "compacted":
            _compact(clock, trigger)
    intervals.advance(session, clock, ended)
    intervals.correct_wait(session, clock, clock.began_at)


def observe_claude_activity(session: Session, clock: MeasurementClock, times: tuple[datetime, ...], now: datetime) -> None:
    """Use observed activity to split gaps up to the turn's settlement deadline."""
    if clock.ended_at is None:
        for at in times:
            intervals.advance(session, clock, at)
    elif now < clock.ended_at + SETTLE_DELAY and clock.idle > 0:
        previous = clock.working
        for at in times:
            intervals.observe_past(session, clock, at)
        if clock.working > previous:
            rollups.credit_closed_work(session, clock, clock.working - previous)


def observe_claude_tool(session: Session, session_id: str, turn_index: int, at: datetime, now: datetime) -> None:
    """The journal advances open clocks. Correct a closed clock using the export's original receipt time."""
    clock = session.get(MeasurementClock, (session_id, turn_index))
    if clock is not None and clock.ended_at is not None:
        observe_claude_activity(session, clock, (at,), now)


def _close_unended(session: Session, event: TurnStarted, at: datetime, close_turn: CloseTurn) -> None:
    """Close, as incomplete, each earlier turn whose end never came, at the new turn's start.

    A Codex tab runs one turn at a time, and the user's next prompt opens the
    next one. A Stop that fired while no sidecar listened is lost for good,
    so the earlier turn ended unseen before this prompt."""
    clocks = session.exec(select(MeasurementClock).where(
        MeasurementClock.session_id == event.session_id, col(MeasurementClock.ended_at).is_(None),
        MeasurementClock.turn_index < event.data.turn_index, MeasurementClock.began_at <= at,
    ).order_by(MeasurementClock.began_at)).all()
    for clock in clocks:
        _close(session, clock, event, at, close_turn)


def _turn_boundary(session: Session, event: FactoryEvent, at: datetime, close_turn: CloseTurn,
                   add_background: Background | None) -> int | None:
    key = (event.session_id, event.data.turn_index)
    clock = session.get(MeasurementClock, key)
    if clock is not None:
        if event.kind in {"turn.ended", "stopped"} and clock.ended_at is None and at >= clock.began_at:
            _close(session, clock, event, at, close_turn)
        return clock.turn_index
    if event.kind == "turn.started":
        if event.harness == "codex_tab":
            _close_unended(session, event, at, close_turn)
        clock = _open(session, event, at, add_background)
        if clock is None:
            return None
        stop = boundary_event(session, *key, "turn.ended")
        if stop is not None and stop.at >= at:
            _recover_time(session, clock, stop.at)
            _close(session, clock, stop, stop.at, close_turn)
        else:
            through = latest_observation(session, *key, at)
            if through > at:
                _recover_time(session, clock, through)
        return clock.turn_index
    # A Stop can arrive without a clock, including the first Stop after an upgrade.
    # Its journal entry supplies the deadline for later submissions even if the opener is lost.
    _schedule(session, event.session_id, at, event.data.turn_index)
    opener = boundary_event(session, *key, "turn.started")
    if opener is not None and opener.at <= at:
        clock = _open(session, opener, opener.at, add_background)
        if clock is not None:
            _recover_time(session, clock, at)
            _close(session, clock, event, at, close_turn)
            return clock.turn_index
    return None


def _close_together(
    *, session: Session, event: FactoryEvent, at: datetime, close_turn: CloseTurn, turn_indexes: frozenset[int],
) -> None:
    """Close the open clocks of the other turns a Claude Code turn end ended."""
    for turn_index in sorted(turn_indexes):
        clock = session.get(MeasurementClock, (event.session_id, turn_index))
        if clock is not None and clock.ended_at is None and at >= clock.began_at:
            _close(session, clock, event, at, close_turn)


def _end_session_clocks(session: Session, event: FactoryEvent, at: datetime, close_turn: CloseTurn) -> None:
    clocks = session.exec(select(MeasurementClock).where(
        MeasurementClock.session_id == event.session_id, col(MeasurementClock.ended_at).is_(None),
        MeasurementClock.began_at <= at,
    ).order_by(MeasurementClock.began_at)).all()
    for index, clock in enumerate(clocks):
        boundary = clocks[index + 1].began_at if index + 1 < len(clocks) else at
        _close(session, clock, event, boundary, close_turn)
    _schedule(session, event.session_id, at)


def _compact(clock: MeasurementClock, trigger: str) -> None:
    key = trigger if trigger in {"auto", "manual"} else "unknown"
    clock.compactions = {**clock.compactions, key: clock.compactions.get(key, 0) + 1}


def _historical_tool_turn(session: Session, event: ToolUsed) -> int | None:
    # A late report must not advance the active clock. Attribute it only when
    # its original conversation and optional prompt identify one recorded turn.
    candidates = select(MeasurementClock.turn_index).where(
        MeasurementClock.session_id == event.session_id, MeasurementClock.harness_session_id == event.harness_session_id,
    )
    if event.prompt_id is not None:
        openers = select(col(FactoryEventRow.turn_index)).where(
            FactoryEventRow.session_id == event.session_id, FactoryEventRow.harness_session_id == event.harness_session_id,
            col(FactoryEventRow.kind).in_(("turn.started", "mail.wake_observed")), FactoryEventRow.prompt_id == event.prompt_id,
        )
        candidates = candidates.where(col(MeasurementClock.turn_index).in_(openers))
    matches = session.exec(candidates.limit(2)).all()
    return matches[0] if len(matches) == 1 else None


def observe_event(*, session: Session, event: FactoryEvent, at: datetime, close_turn: CloseTurn,
                  add_background: Background | None = None, ended_together: frozenset[int] = frozenset()) -> int | None:
    """Project a session event in event time and identify its turn for other projections.

    ``ended_together`` names the turns a Claude Code turn end or StopFailure
    ended: a Stop ends the turns that share its prompt id and that a tool
    step folded into its own, and a StopFailure names no turn."""
    if event.session_id is None or event.kind == "usage.request":
        return None
    if event.kind == "tool.used" and event.source == "otel" and event.data.turn_index is not None:
        clock = session.get(MeasurementClock, (event.session_id, event.data.turn_index))
        if clock is not None and clock.ended_at is None:
            intervals.advance(session, clock, at)
        return event.data.turn_index
    if event.kind == "tool.used" and event.source == "hook" and ran_late(event.data):
        return _historical_tool_turn(session, event)
    if event.kind in {"turn.started", "turn.ended"} or (event.kind == "stopped" and event.data.turn_index is not None):
        index = _turn_boundary(session, event, at, close_turn, add_background)
        if event.kind == "turn.ended":
            others = ended_together - {event.data.turn_index}
            _close_together(session=session, event=event, at=at, close_turn=close_turn, turn_indexes=others)
        return index
    if event.kind == "session.ended" or (event.kind == "session.launching" and event.source == "launcher"):
        _end_session_clocks(session, event, at, close_turn)
        return None
    if event.kind == "adapter.degraded" and event.source in {"agent_view", "otel"}:
        # A change in watch coverage does not establish that the agent performed work.
        # The turn view intersects the hook policy with the recorded fallback windows.
        return None
    if event.kind == "adapter.degraded" and event.data.gap is not None:
        start, end = event.data.gap
        intervals.record_gap(session=session, session_id=event.session_id, start=start, end=end)
    ask_changed = event.kind in _ASK_EVENTS and _record_ask(
        session, event.session_id, event.kind, event.data.ask_id, event.data.kind if event.kind == "ask.opened" else None,
        event.source, at,
    )
    if ask_changed:
        # A delayed permission opening may predate the current turn; its wait still overlaps it.
        clocks = session.exec(select(MeasurementClock).where(
            MeasurementClock.session_id == event.session_id, col(MeasurementClock.ended_at).is_(None),
        )).all()
        for clock in clocks:
            intervals.advance(session, clock, at)
            intervals.correct_wait(session, clock, at)
        return None

    clock = session.exec(select(MeasurementClock).where(
        MeasurementClock.session_id == event.session_id, MeasurementClock.began_at <= at,
        sa.or_(col(MeasurementClock.ended_at).is_(None), col(MeasurementClock.ended_at) >= at),
    ).order_by(col(MeasurementClock.began_at).desc()).limit(1)).first()
    if clock is None or clock.ended_at is not None:
        return clock.turn_index if clock is not None and event.kind == "tool.used" else None
    if (event.kind == "compacted" and event.harness == "codex_tab" and event.source == "hook"
            and event.data.trigger == "manual" and event.prompt_id and clock.opened_by == "compaction"
            and event.harness_session_id == clock.harness_session_id):
        failure = _final_codex_failure(session, clock, through=at)
        if failure and failure.prompt_id != event.prompt_id:
            _close(session, clock, failure, failure.at, close_turn)
            return None
    intervals.advance(session, clock, at)
    if event.kind == "compacted":
        _compact(clock, event.data.trigger)
    elif event.kind == "failed" and ended_together:
        _close_together(session=session, event=event, at=at, close_turn=close_turn, turn_indexes=ended_together)
    elif event.kind in {"interrupted", "failed"}:
        _close(session, clock, event, at, close_turn)
    return clock.turn_index
