"""Reserve desktop interrupts in the same transaction that records the user's request."""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from sqlmodel import Session, and_, col, or_, select

from cowork.factory import session_wrap_up, work_item_cleanup_stops, work_item_close_ends, wrap_up_interrupt
from cowork.factory.contract import STOP_SESSION_ID_MAX_CHARS, TRAY_RECENT_PROMPTS, StopHow, StopStep
from cowork.factory.deleted_projects import deleted_project_coordinators
from cowork.factory.dialect import on_postgresql
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import (
    STREAM_SOURCES,
    StopObservationOutcome,
    StopReceiptReason,
    Stopped,
    StoppedData,
    StopRequested,
    StopRequestedData,
    StopUpdated,
    StopUpdatedData,
)
from cowork.factory.lifecycle_contracts import StopCapability
from cowork.factory.lifecycle_receipt import read_receipt
from cowork.factory.models import (
    STOPPED_COORDINATOR,
    STOPPED_COORDINATOR_POSTGRESQL,
    AskRow,
    FactorySessionRow,
    FactoryWorkItemRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import LaunchSequenceError, last_launch_state_in_transaction, launch_for_sequence
from cowork.factory.session_state import SessionProjection
from cowork.factory.session_stops import stop_in_doubt
from cowork.factory.tray_contracts import TrayPrompt
from cowork.factory.tray_turns import NO_TYPING_READS, TypingReads, typing_reads
from cowork.factory.write_path import read_transaction, write_transaction

SessionId = Annotated[str, Field(min_length=1, max_length=STOP_SESSION_ID_MAX_CHARS)]
AttemptId = Annotated[str, Field(min_length=1, max_length=128)]
StopHarness = Literal["claude_code", "codex_tab", "codex_engine", "anton"]
#: Who asked for a Stop, as its ``stop.requested`` event's source says: the window for the user's Stop, the sidecar
#: for a Stop it asks for itself, such as stopping an idle agent whose branch folders another agent takes.
StopRequester = Literal["window", "sidecar"]


class StopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session_id: SessionId
    #: ``now`` is Stop. ``wrap_up`` is Pause: the agent writes its note, then stops. A Pause takes neither ``force`` nor
    #: ``interrupt_pending``.
    how: StopHow = "now"
    force: bool = False
    interrupt_pending: bool = False
    #: Present only when the lifecycle dialog explicitly selected this launch to stop.
    close_work_item_id: str | None = Field(default=None, min_length=1, max_length=128)
    close_operation_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def _wrap_up_alone(self) -> Self:
        if self.close_operation_id and not self.close_work_item_id:
            raise ValueError("a close operation requires its work item")
        if self.how == "wrap_up" and (self.force or self.interrupt_pending):
            raise ValueError("a wrap-up takes neither force nor interrupt_pending")
        return self


class StopAllRequest(BaseModel):
    """Pause all's body. An empty body is the call of its dialog's Stop, which stops everyone now."""
    model_config = ConfigDict(extra="forbid", strict=True)
    how: StopHow = "now"


class StopObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: SessionId
    attempt_id: AttemptId
    outcome: StopObservationOutcome
    at: AwareDatetime
    watching: bool = False
    #: Why desktop main typed none of a wrap-up. Only an ``unconfirmed`` receipt for a wrap-up takes it.
    reason: StopReceiptReason | None = None
    #: The step the receipt's command named (``StopCommand.step``). None on a wrap-up's receipt means ``note``.
    step: StopStep | None = None

    @model_validator(mode="after")
    def _reason_only_unconfirmed(self) -> Self:
        if self.reason is not None and self.outcome != "unconfirmed":
            raise ValueError("only an unconfirmed receipt takes a reason")
        return self


class StopCommand(BaseModel):
    session_id: SessionId
    attempt_id: AttemptId
    harness: StopHarness
    #: ``wrap_up`` is a Pause's, whose ``step`` says what to send.
    how: StopHow = "now"
    #: Only with ``wrap_up``. ``interrupt``: send the key a Stop sends. ``note``: type WRAP_UP_TEXT once. Desktop main
    #: never gets a ``note`` for ``codex_engine`` or ``anton``: the sidecar gives those agents the text itself.
    step: StopStep | None = None
    force: bool
    turn_index: int | None
    harness_session_id: str | None
    engine_turn_id: str | None
    #: A Claude Code wrap-up's prompt context, as a tray send carries it (``TraySendAnswer``): whether the user answered
    #: a dialog in the tab since the latest prompt, so a lone digit there answered it, and the writer's recent prompts,
    #: so a prompt the user typed and sent isn't read as a draft. Desktop main reads them only when it types.
    asked_since_prompt: bool = False
    recent_prompts: list[TrayPrompt] = Field(default_factory=list, max_length=TRAY_RECENT_PROMPTS)


class StopWatch(StopCommand):
    """Reconnect to an issued key. A watch never authorizes another write. Only Stop now's key gets one, so its
    ``how`` is ``now``: a wrap-up ends with the turn its text opened."""
    sent_at: AwareDatetime
    force_offered: bool


class StoppedCoordinator(BaseModel):
    """A Claude Code coordinator that stopped while its process runs. Desktop main ends the process and reports
    ``process_settled`` for ``attempt_id``. cowork's src/main/factory/agent-stop.ts reads these fields; change both
    sides together."""

    session_id: SessionId
    attempt_id: AttemptId
    launch_seq: int


class StopBatch(BaseModel):
    commands: list[StopCommand]
    pending: bool
    watches: list[StopWatch] = Field(default_factory=list)
    cleanup_holders: list[work_item_cleanup_stops.CleanupHolder] = Field(
        default_factory=list, exclude_if=lambda holders: not holders,
    )
    #: Closed work items' agents whose end is due: desktop main ends each one through End agent's path
    #: (``work_item_close_ends``).
    ending_agents: list[work_item_close_ends.ClosingAgent] = Field(
        default_factory=list, exclude_if=lambda agents: not agents,
    )
    stopped_coordinators: list[StoppedCoordinator] = Field(
        default_factory=list, exclude_if=lambda coordinators: not coordinators,
    )
    #: The session ids of deleted projects' coordinators that haven't ended: desktop main ends each one through End
    #: agent's path (``deleted_projects``). Not entries of ``ending_agents``, whose every entry names a work item.
    ending_coordinators: list[str] = Field(default_factory=list, exclude_if=lambda session_ids: not session_ids)


class NoSuchAgent(Exception):
    pass


class StaleObservation(Exception):
    pass


class InvalidObservation(Exception):
    """A receipt with a ``reason`` for an attempt that isn't typing a wrap-up's text."""


_PHASE = col(FactorySessionRow.projection)["stop_attempt"]["phase"].as_string()
_HOW = col(FactorySessionRow.projection)["stop_attempt"]["how"].as_string()
_STATE = col(FactorySessionRow.projection)["state"].as_string()
_ENDING_PROCESS = col(FactorySessionRow.projection)["ending_process"]["attempt_id"].as_string().is_not(None)
_ELIGIBLE = ("working", "needs_you", "limit_reached", "waiting_outside", "idle")
_UNAUTHORIZED = ("claimed", "force_claimed")
_WATCHABLE = ("dispatched", "force_offered", "forced")
# A wrap-up waiting for its turn's end, or for work outside its turn, keeps desktop main's ready poll going.
_PENDING = ("pending_ask", "pending_tool", "pending_limit", "ready", *_UNAUTHORIZED, "awaiting_turn_end", "pending_outside")
# So does a Pause whose key or text went: its turn's end makes the note ready, or this poll finds it past its limit
# (``session_wrap_up.past_limit``). A Stop's key in these phases has its own watch.
_WRAP_UP_UNDER_WAY = ("authorized", "dispatched", "wrap_up_running")
# Only a reservation that has never authorized a write can expire safely. A coordinator's process that desktop main
# hasn't settled in this time, such as one with a dialog open in its terminal, keeps running and its row reads Stopped.
_CLAIM_TIMEOUT = timedelta(minutes=1)


def lifecycle_stop_capability(row: SessionProjection) -> StopCapability | None:
    """The default Stop this launch can currently accept from a Close dialog."""
    if row.launch_seq is None or row.awaiting_engine_cancel or row.state not in _ELIGIBLE:
        return None
    if row.stop_attempt and not stop_in_doubt(row=row):
        return None
    return "graceful"


def _expired(row: SessionProjection, at: datetime) -> bool:
    attempt = row.stop_attempt
    return (attempt is not None and attempt.phase in _UNAUTHORIZED
            and at - (attempt.phase_at or attempt.requested_at) >= _CLAIM_TIMEOUT)


def _end_expired(row: SessionProjection, at: datetime) -> bool:
    return row.ending_process is not None and at - row.ending_process.since >= _CLAIM_TIMEOUT


def _stopped_coordinators(session: Session, owner: str, *, ended_for_good: list[str]) -> list[StoppedCoordinator]:
    """The owner's coordinators whose process desktop main ends for a Resume. Those in ``ended_for_good`` go through
    End agent's path instead."""
    records = session.exec(select(FactorySessionRow).where(FactorySessionRow.user_id == owner, _ENDING_PROCESS)
                           .order_by(FactorySessionRow.session_id))
    rows = [SessionProjection.model_validate(record.projection) for record in records]
    return [StoppedCoordinator(session_id=row.session_id, attempt_id=row.ending_process.attempt_id,
                               launch_seq=row.launch_seq) for row in rows if row.session_id not in ended_for_good]


def _expired_ends(session: Session, at: datetime) -> list[tuple[FactorySessionRow, SessionProjection]]:
    # The candidate clause repeats the partial index's own text, so each database's planner can use the index.
    candidate = STOPPED_COORDINATOR_POSTGRESQL if on_postgresql(session) else STOPPED_COORDINATOR
    records = session.exec(select(FactorySessionRow).where(candidate, _ENDING_PROCESS))
    rows = [(record, SessionProjection.model_validate(record.projection)) for record in records]
    return [(record, row) for record, row in rows if _end_expired(row, at)]


def settle_expired_ends(*, db_uri: str, now: datetime) -> None:
    """Let every owner's stopped coordinator read Stopped once desktop main hasn't settled its process within the limit.
    The sidecar's own loop calls this (``coordinator_lifecycle.watch_coordinators``), so the limit needs no ready
    poll, and a poll that comes late still hands the process over."""
    with read_transaction(db_uri=db_uri) as reader:
        if not _expired_ends(reader, now):
            return
    with write_transaction(db_uri=db_uri) as session:
        for record, row in _expired_ends(session, now):
            _append(session, record, StopUpdatedData(attempt_id=row.ending_process.attempt_id, outcome="process_settled"),
                    deferred=True, at=now)
    notifier_for(db_uri=db_uri).publish()


def _claimable(row: SessionProjection, at: datetime) -> bool:
    """Whether the row's attempt is ready for a claim at ``at``, past a wrap-up's wait after a receipt that typed
    nothing (``session_wrap_up.claimable``)."""
    attempt = row.stop_attempt
    return (attempt is not None and attempt.phase == "ready"
            and (attempt.how != "wrap_up" or session_wrap_up.claimable(attempt=attempt, at=at)))


def _batch(session: Session, owner: str, commands: list[StopCommand], *, ready_only: bool) -> StopBatch:
    query = select(FactorySessionRow.session_id).where(FactorySessionRow.user_id == owner, or_(
        _PHASE.in_(_PENDING), and_(_HOW == "wrap_up", _PHASE.in_(_WRAP_UP_UNDER_WAY)),
    ))
    pending = session.exec(query.limit(1)).first() is not None
    if not pending:
        # A Replace clicked during launch waits for the first prompt, then uses this same ready poll.
        pending = session.exec(select(AskRow.ask_id).where(
            AskRow.user_id == owner, AskRow.kind == "coordinator_replace", AskRow.state == "open",
            AskRow.decision == "replace_on_start",
        ).limit(1)).first() is not None
    watches = []
    if ready_only:
        issued = select(FactorySessionRow).where(
            FactorySessionRow.user_id == owner, _PHASE.in_(_WATCHABLE),
            col(FactorySessionRow.projection)["harness"].as_string() == "claude_code",
        )
        for record in session.exec(issued):
            row = SessionProjection.model_validate(record.projection)
            attempt = row.stop_attempt
            if attempt and attempt.sent_at and attempt.how == "now":
                watches.append(StopWatch(
                    session_id=row.session_id, attempt_id=attempt.id, harness=row.harness, how=attempt.how,
                    force=attempt.phase == "forced", turn_index=attempt.turn_index,
                    harness_session_id=attempt.harness_session_id, engine_turn_id=None,
                    sent_at=(attempt.phase_at or attempt.sent_at) if attempt.phase == "forced" else attempt.sent_at,
                    force_offered=attempt.phase == "force_offered",
                ))
    holders, retiring = work_item_cleanup_stops.stopped_holders(session, owner)
    ending, ends_later = work_item_close_ends.ending_agents(session=session, owner=owner, at=datetime.now(UTC))
    coordinators = [row.session_id for row in deleted_project_coordinators(session=session, owner=owner)
                    if row.projection["state"] != "done"]
    stopped = _stopped_coordinators(session, owner, ended_for_good=coordinators)
    return StopBatch(commands=commands, pending=pending or retiring or ends_later or bool(ending or coordinators or stopped),
                     watches=watches, cleanup_holders=holders, ending_agents=ending, ending_coordinators=coordinators,
                     stopped_coordinators=stopped)


def _append(session: Session, record: FactorySessionRow, data: StopRequestedData | StopUpdatedData | StoppedData,
            *, deferred: bool = False, requested_by: StopRequester = "window",
            at: datetime | None = None) -> SessionProjection:
    """Append a Stop's event. A ``stop.requested`` names ``requested_by``; a later event names the sidecar when it
    carries out a Stop it held (``deferred``), else the window."""
    row = SessionProjection.model_validate(record.projection)
    scope = dict(
        session_id=record.session_id, user_id=record.user_id, project_id=record.project_id,
        work_item_id=row.work_item_id, harness=row.harness, harness_session_id=row.harness_session_id, at=at,
    )
    carried_out_by: Literal["window", "sidecar"] = "sidecar" if deferred else "window"
    if isinstance(data, StopRequestedData):
        event = StopRequested(data=data, source=requested_by, **scope)
    elif isinstance(data, StoppedData):
        event = Stopped(data=data, source=carried_out_by, **scope)
    else:
        event = StopUpdated(data=data, source=carried_out_by, **scope)
    append_in_transaction(session=session, event=event)
    return SessionProjection.model_validate(record.projection)


def claim_stop(session: Session, record: FactorySessionRow, *, request: StopRequest | None, ready_only: bool,
               at: datetime, how: StopHow = "now", closed_item: FactoryWorkItemRow | None = None,
               defer_command: bool = False, requested_by: StopRequester = "window",
               interrupt_turn: bool = False) -> tuple[StopCommand | None, bool]:
    """Record a Stop or a Pause, or claim one that is ready, in the caller's transaction. ``interrupt_turn``: a Pause
    stops the agent's running turn before it asks for the note, as the person's own does. A work item's close and a
    coordinator's Replace leave it out, so the turn ends on its own."""
    row = SessionProjection.model_validate(record.projection)
    attempt = row.stop_attempt
    force = request is not None and request.force
    how = request.how if request is not None else how
    changed = False
    if row.awaiting_engine_cancel:
        # The engine accepted cancellation of this turn. Its event may arrive
        # after another click or a bulk stop, neither may cancel it again.
        return None, False
    if attempt and _expired(row, at):
        _append(session, record, StopUpdatedData(attempt_id=attempt.id, outcome="unconfirmed"),
                deferred=attempt.deferred, at=at)
        return None, True
    if force:
        if row.harness != "claude_code" or attempt is None or attempt.phase != "force_offered":
            return None, False
    elif not ready_only:
        if closed_item and attempt and attempt.how == how:
            work_item_cleanup_stops.bind_attempt(closed_item, record, attempt.id)
        if row.state not in _ELIGIBLE and not (row.state == "stopping" and request and how == "now"):
            return None, False
        # Stop now replaces a Stop's wrap-up, and either replaces a Stop now that the user's own prompt may have taken
        # back. A second Stop, or a Stop over any other Stop now, changes nothing.
        replaces = attempt is not None and ((attempt.how == "wrap_up" and how == "now") or stop_in_doubt(row=row))
        if attempt is not None and not replaces and not (
            how == "now" and request and request.interrupt_pending and attempt.phase in {"pending_ask", "pending_tool"}
        ):
            return None, False
        # A Pause's key that is on its way becomes this Stop's, so the agent gets one key.
        takes_over = how == "now" and wrap_up_interrupt.key_went(row=row, at=at)
        attempt_id = attempt.id if attempt and (takes_over or not replaces) else str(uuid4())
        row = _append(session, record, StopRequestedData(
            attempt_id=attempt_id, how=how, interrupt_turn=interrupt_turn and how == "wrap_up",
            interrupt_pending=bool(request and request.interrupt_pending),
        ), requested_by=requested_by, at=at)
        attempt = row.stop_attempt
        if closed_item and attempt and attempt.id == attempt_id:
            work_item_cleanup_stops.bind_attempt(closed_item, record, attempt_id)
        changed = True
    if defer_command or attempt is None or (not force and attempt.phase != "ready"):
        return None, changed
    if not force and not _claimable(row, at):
        # A receipt that typed none of the wrap-up sent it back to ready a moment ago.
        return None, changed
    # A records delete leaves idle a row whose agent may still run the turn it was in
    # (``SessionProjection.deleted_turn_index``), so that agent gets its key, as a Working one does.
    # A replacement must get a fresh note even if the old coordinator was idle.
    writing_replacement = (row.flow_agent == "coordinator" and attempt.how == "wrap_up" and
                           session.exec(select(AskRow.ask_id).where(
                               AskRow.user_id == record.user_id, AskRow.project_id == record.project_id,
                               AskRow.session_id == record.session_id, AskRow.kind == "coordinator_replace",
                               AskRow.state == "open", col(AskRow.sent_at).is_not(None),
                           ).limit(1)).first() is not None)
    if row.state in {"idle", "waiting_outside"} and row.deleted_turn_index is None and not writing_replacement:
        # An idle agent stops with nothing typed, and keeps the note it wrote last.
        _append(session, record, StoppedData(attempt_id=attempt.id, how=attempt.how), deferred=attempt.deferred, at=at)
        return None, True
    _append(session, record, StopUpdatedData(attempt_id=attempt.id, outcome="force_claimed" if force else "claimed"),
            deferred=attempt.deferred, at=at)
    context = NO_TYPING_READS
    step = attempt.step if attempt.how == "wrap_up" else None
    if step == "note" and row.harness == "claude_code":
        context = _prompt_context(session=session, session_id=record.session_id)
    return StopCommand(session_id=row.session_id, attempt_id=attempt.id, harness=row.harness, how=attempt.how, step=step,
                       force=force, turn_index=attempt.turn_index, harness_session_id=attempt.harness_session_id,
                       # An Anton turn's id is its run_id, which its cancel names.
                       engine_turn_id=row.engine_turn_id if row.harness in STREAM_SOURCES else None,
                       asked_since_prompt=context.asked_since_prompt, recent_prompts=context.recent_prompts), True


def _prompt_context(*, session: Session, session_id: str) -> TypingReads:
    """What desktop main reads of the session's tab before it types the wrap-up, read as a tray send reads it from
    the session's newest launch."""
    state = last_launch_state_in_transaction(session=session, session_id=session_id)
    if state is None:
        return NO_TYPING_READS
    return typing_reads(session=session, launch=state[0])


def request_stops(*, db_uri: str, owner: str, request: StopRequest | None = None, ready_only: bool = False,
                  how: StopHow = "now", expected_seq: int | None = None,
                  agent_warmup: asyncio.Task | None = None) -> StopBatch:
    """A bulk click enumerates every agent of this owner, including coordinators without work items.

    A repeated click cannot claim a key twice. Ready polling only takes a write lock when there is work.
    ``agent_warmup`` is the server's agent runtime start, which an Anton agent's wrap-up turn waits on as every turn
    does (``anton_wrap_up``).
    """
    agents = select(FactorySessionRow).where(FactorySessionRow.user_id == owner)
    if ready_only:
        agents = agents.where(or_(_PHASE.in_(("ready", *_UNAUTHORIZED)),
                                  and_(_HOW == "wrap_up", _PHASE.in_(_WRAP_UP_UNDER_WAY))))
        with read_transaction(db_uri=db_uri) as reader:
            at = datetime.now(UTC)
            candidates = (SessionProjection.model_validate(record.projection) for record in reader.exec(agents))
            if not any(_claimable(row, at) or _expired(row, at) or session_wrap_up.past_limit(row=row, at=at)
                       for row in candidates):
                return _batch(reader, owner, [], ready_only=True)
    elif request:
        agents = agents.where(FactorySessionRow.session_id == request.session_id)
    else:
        agents = agents.where(_STATE.in_(_ELIGIBLE))
    commands = []
    changed = False
    with write_transaction(db_uri=db_uri) as session:
        rows = session.exec(agents.order_by(FactorySessionRow.session_id)).all()
        if request and not rows:
            raise NoSuchAgent
        if request and expected_seq is not None:
            # A lifecycle confirmation authorizes only the selected launch. Check after the owner
            # lookup and inside the same transaction that reserves its interrupt.
            launch_for_sequence(session=session, session_id=request.session_id, expected_seq=expected_seq)
        at = datetime.now(UTC)
        for record in rows:
            row = SessionProjection.model_validate(record.projection)
            if ready_only and session_wrap_up.past_limit(row=row, at=at):
                _append(session, record, StopUpdatedData(attempt_id=row.stop_attempt.id, outcome="overdue"),
                        deferred=True, at=at)
                changed = True
            closed_item = None
            if request and request.close_work_item_id:
                closed_item = work_item_cleanup_stops.selected_stop(
                    session, record, item_id=request.close_work_item_id, seq=expected_seq, operation_id=request.close_operation_id,
                )
                projection = SessionProjection.model_validate(record.projection)
                receipt = read_receipt(stored=closed_item.lifecycle_receipt)
                previous = receipt.requested_stops.get(record.session_id)
                if previous is not None:
                    if previous.how != request.how or previous.launch_seq != expected_seq:
                        raise LaunchSequenceError(status_code=409, detail="selected Stop changed")
                    continue
                capability = lifecycle_stop_capability(projection)
                original = receipt.stop_capabilities.get(record.session_id, capability)
                if capability is None or original != capability or request.force or request.interrupt_pending:
                    raise LaunchSequenceError(status_code=409, detail="this launch cannot accept the selected Stop")
            command, updated = claim_stop(session, record, request=request, ready_only=ready_only, at=at, how=how,
                                          closed_item=closed_item, interrupt_turn=closed_item is None)
            changed |= updated
            if command:
                commands.append(command)
        batch = _batch(session, owner, commands, ready_only=ready_only)
    if changed:
        notifier_for(db_uri=db_uri).publish()
    # An engine agent and an Anton agent have no terminal, so the sidecar gives each its wrap-up text once the claim
    # has committed.
    from cowork.factory.anton_wrap_up import deliver_anton_wrap_ups
    from cowork.factory.engine_wrap_up import deliver_engine_wrap_ups

    batch = deliver_engine_wrap_ups(db_uri=db_uri, owner=owner, batch=batch)
    return deliver_anton_wrap_ups(db_uri=db_uri, owner=owner, batch=batch, agent_warmup=agent_warmup)


def observe_sidecar_delivery(*, db_uri: str, owner: str, command: StopCommand,
                             outcome: StopObservationOutcome) -> bool:
    """Record one receipt for a wrap-up the sidecar delivers itself, as desktop main reports its own. False when the
    attempt moved on, as when a Stop now replaced it or the agent ended."""
    try:
        observe_stop(db_uri=db_uri, owner=owner, observation=StopObservation(
            session_id=command.session_id, attempt_id=command.attempt_id, outcome=outcome, at=datetime.now(UTC),
        ))
    except (NoSuchAgent, StaleObservation):
        return False
    return True


def _settle_process(*, db_uri: str, owner: str, observation: StopObservation) -> None:
    """Record that desktop main is done with a stopped coordinator's process, so its row reads Stopped."""
    with write_transaction(db_uri=db_uri) as session:
        record = session.get(FactorySessionRow, observation.session_id)
        if record is None or record.user_id != owner:
            raise NoSuchAgent
        ending = SessionProjection.model_validate(record.projection).ending_process
        if ending is None or ending.attempt_id != observation.attempt_id:
            raise StaleObservation
        _append(session, record, StopUpdatedData(attempt_id=ending.attempt_id, outcome="process_settled"),
                at=max(observation.at, ending.since))
    notifier_for(db_uri=db_uri).publish()


def observe_stop(*, db_uri: str, owner: str, observation: StopObservation) -> None:
    if observation.outcome == "process_settled":
        return _settle_process(db_uri=db_uri, owner=owner, observation=observation)
    with write_transaction(db_uri=db_uri) as session:
        record = session.get(FactorySessionRow, observation.session_id)
        if record is None or record.user_id != owner:
            raise NoSuchAgent
        row = SessionProjection.model_validate(record.projection)
        attempt = row.stop_by_id(observation.attempt_id)
        if attempt is None:
            raise StaleObservation
        if attempt.how == "wrap_up" and (observation.step or "note") != attempt.step:
            # The turn ended, or a new one started, before this receipt came.
            raise StaleObservation
        if observation.reason is not None and (attempt.how != "wrap_up" or attempt.step != "note"):
            raise InvalidObservation
        if attempt.how == "wrap_up" and (observation.outcome == "stopped" or observation.outcome.startswith("force")):
            # A wrap-up ends with the turn its text opened (``session_wrap_up``), never on a key's receipt.
            raise StaleObservation
        if attempt != row.stop_attempt and observation.outcome not in {"dispatched", "forced", "awaiting_confirmation", "unconfirmed"}:
            raise StaleObservation
        earliest = attempt.sent_at or attempt.requested_at
        if observation.outcome == "stopped" and attempt.phase == "forced" and attempt.phase_at:
            earliest = attempt.phase_at
        # JavaScript serializes milliseconds. A same-millisecond reply can
        # round below the microsecond timestamp assigned by the event writer.
        if observation.at < earliest.replace(microsecond=(earliest.microsecond // 1000) * 1000):
            raise StaleObservation
        observed_at = max(observation.at, earliest)
        force_pending = attempt.phase in {"force_claimed", "force_authorized"}
        if observation.watching and force_pending and observation.outcome != "stopped":
            # Another controller's Esc watcher cannot revoke an outstanding Force authorization.
            raise StaleObservation
        if observation.watching and force_pending:
            # This read proves the turn ended. Which key caused it depends on
            # whether Force's actual write preceded the read.
            data = StopUpdatedData(attempt_id=attempt.id, outcome="idle_observed")
        elif observation.outcome == "stopped":
            if row.harness != "claude_code" or attempt.phase not in {*_WATCHABLE, "force_claimed", "force_authorized"}:
                raise StaleObservation
            data = StoppedData(attempt_id=attempt.id, how="force" if attempt.phase == "forced" else "now",
                               turn_index=attempt.turn_index)
        else:
            # Delivery receipts may be retried after their HTTP response was
            # lost. A receipt is read-only once accepted; an authorization is
            # always single use.
            if observation.outcome == "dispatched" and observed_at in {attempt.sent_at, attempt.key_at}:
                return
            if observation.outcome == "forced" and attempt.phase == "forced" and attempt.phase_at == observed_at:
                return
            if observation.outcome == "typed_not_sent" and attempt.phase == "typed_not_sent" and attempt.sent_at == observed_at:
                return
            data = StopUpdatedData(attempt_id=attempt.id, outcome=observation.outcome, reason=observation.reason)
        updated = _append(session, record, data, deferred=attempt.deferred, at=observed_at)
        if updated == row:
            if (observation.watching and force_pending and observation.outcome == "stopped" and attempt.confirmation_seq
                    or observation.outcome in {"no_row", "dialog"} and attempt.phase in _WATCHABLE):
                session.rollback()
                return
            # Roll back the journal entry too. A stale acknowledgement never authorizes a key.
            raise StaleObservation
    notifier_for(db_uri=db_uri).publish()
