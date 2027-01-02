"""A queued Start: the person's Start of a next agent whose folder another agent still works in.

The click stays on the open next-agent ask (``AskRow.queued_start``) and records no go. Desktop main reads the ready
list, starts the agent once the folder is free, and sends the stored click back marked with its ``queued_at``, which
``require_queue`` checks in the write that records the go. So a Cancel before that write starts nothing, a second
pass finds the ask answered, and a window reload changes nothing. Closing the ask in any way ends its queue
(``ask_broker.finish_in_transaction``).

Mirrored in cowork's src/shared/factory-queued-start.ts.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Literal, NamedTuple

from pydantic import (
    AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, NonNegativeInt, ValidationError, field_serializer, model_validator,
)
from sqlmodel import Session, col, select

from cowork.factory import branch_worktrees, handoff_answers
from cowork.factory.agent_rest import turn_due
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import open_waits
from cowork.factory.ask_records import (
    LAUNCH_CHECKS_MAX, Handoff, LaunchCheck, NextStagePick, Proposal, QueuedStartClick, QueuedStartHold,
    QueuedStartHolder, QueuedStartView, QueuedStartWait,
)
from cowork.factory.auto_mode import AUTO_DECLINED
from cowork.factory.contract import QUEUED_START_MAX_BYTES
from cowork.factory.go_records import engine_go_holds
from cowork.factory.handoff_answers import HandoffStart
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_state import CUT_STATES, SessionProjection
from cowork.factory.sign_off_line import line_hold
from cowork.factory.work_item_contracts import WRITERS, FlowAgent, WorkItem, WorkItemMode, WorkKind
from cowork.factory.work_item_lock import work_item_lock
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.worktrees import WorktreeRefused
from cowork.factory.write_path import read_transaction, write_transaction

#: The waits that only the person ends, so the ask is theirs again. A hold does the same whatever the wait.
_NEEDS_PERSON: frozenset[QueuedStartWait] = frozenset({"background", "cut", "end_agent", "other_agent"})


class QueuedStartAccepted(BaseModel):
    """What the click accepted, which desktop main launches with. ``codex_checkouts`` and ``check_context`` are
    desktop main's own launch options, kept as the window sent them: it validates them again before it uses them
    (``isLaunchOptions`` in cowork's src/main/factory/launch-wiring.ts)."""

    model_config = ConfigDict(extra="forbid")

    acknowledged_warnings: list[LaunchCheck] = Field(default_factory=list, max_length=LAUNCH_CHECKS_MAX)
    skill_warning_revision: str | None = Field(default=None, min_length=1, max_length=128)
    codex_checkouts: list[dict[str, JsonValue]] = Field(default_factory=list, max_length=64)
    check_context: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def _warnings_only(self) -> "QueuedStartAccepted":
        if any(check.level != "warning" for check in self.acknowledged_warnings):
            raise ValueError("only warnings are accepted")
        return self


class QueuedClick(BaseModel):
    """The click as a Start sends it, and what its card showed."""

    model_config = ConfigDict(extra="forbid")

    answer: HandoffStart
    #: The agent that held the folder on the card.
    holder_session_id: str = Field(min_length=1, max_length=200)
    accepted: QueuedStartAccepted
    #: The branch name the card's branch line held; None for the proposed one.
    branch_name: str | None = Field(default=None, max_length=1024)
    ui_locale: str | None = Field(default=None, max_length=64)

    @field_serializer("answer")
    def _as_sent(self, answer: HandoffStart) -> dict[str, JsonValue]:
        # Desktop main sends the click back as the window sent it, so a field it left out stays out.
        return answer.model_dump(mode="json", exclude_unset=True)


class QueueStartRequest(QueuedClick):
    @model_validator(mode="after")
    def _the_persons_click(self) -> "QueueStartRequest":
        if self.answer.by_auto or self.answer.by_send_back or self.answer.queued_at is not None:
            raise ValueError("only the person's own Start queues")
        if len(self.model_dump_json().encode()) > QUEUED_START_MAX_BYTES:
            raise ValueError("queued start too large")
        return self


class QueuedStart(QueuedClick):
    """``AskRow.queued_start``."""

    queued_at: AwareDatetime
    #: The work item's Mode at the click, which decides the permissions the go records.
    mode: WorkItemMode
    hold: QueuedStartHold | None = None


class HoldRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queued_at: AwareDatetime
    hold: QueuedStartHold


class ReadyQueuedStart(QueuedClick):
    """A queued Start whose folder is free, with everything desktop main's launch names."""

    ask_id: str
    queued_at: AwareDatetime
    project_id: str
    work_item_id: str
    work_kind: WorkKind | None
    flow_agent: FlowAgent
    part_label: str | None
    #: The idle agent the start takes the folder from, read with this list; None when none holds it.
    expected_holder: str | None


class QueuedStarts(BaseModel):
    ready: list[ReadyQueuedStart]
    #: How many queued Starts still wait by themselves.
    waiting: NonNegativeInt


class _Wait(NamedTuple):
    on: QueuedStartWait
    holder: QueuedStartHolder | None = None
    task: str | None = None


def queue_of(row: AskRow) -> QueuedStart | None:
    return None if row.queued_start is None else QueuedStart.model_validate(row.queued_start)


def _refused(reason: str) -> AskError:
    return AskError(status_code=409, body={"reason": reason})


def _folder_holder(*, session: Session, db_uri: str | None, row: AskRow, item: WorkItem) -> branch_worktrees.Holder:
    try:
        return branch_worktrees.opening_holder(session=session, db_uri=db_uri, item=item, ask=row)
    except WorktreeRefused:
        # The start itself is refused with the reason, and desktop main holds the queue on it.
        return branch_worktrees.Holder()


def _wait(*, session: Session, db_uri: str | None, row: AskRow, item: WorkItem, queue: QueuedStart) -> _Wait:
    """What ``queue`` waits on now, from the agent that holds the folder. Without ``db_uri`` an engine's running
    operation can't be seen, as in ``branch_worktrees.agents_as_holder``."""
    held = _folder_holder(session=session, db_uri=db_uri, row=row, item=item)
    if held.held_by is None and held.holder_session_id is None and not held.holder_busy:
        return _Wait("ready")
    stored = session.get(FactorySessionRow, held.holder_session_id) if held.holder_session_id is not None else None
    agent = None if stored is None else SessionProjection.model_validate(stored.projection)
    holder = None if agent is None else QueuedStartHolder(
        session_id=agent.session_id, flow_agent=agent.flow_agent, name=agent.name)
    if held.holder_session_id != queue.holder_session_id:
        return _Wait("other_agent", holder)
    if held.holder_reason is not None:
        return _Wait("end_agent", holder)
    if agent is None:
        return _Wait("turn")
    if (agent.state in CUT_STATES or agent.awaits_continue
            or agent.cut_at is not None and agent.cut_at > queue.queued_at):
        return _Wait("cut", holder)
    if (agent.state not in {"idle", "waiting_outside"} or (agent.state == "idle" and held.holder_busy)
            or open_waits(session=session, session_id=agent.session_id)
            or turn_due(session=session, owner=row.user_id, agent=agent)):
        return _Wait("turn", holder)
    match line_hold(db=session, owner=row.user_id, session_id=agent.session_id):
        case "working":
            return _Wait("turn", holder)
        case "needs_you":
            # The line of an answer never reached the agent, and only the person's Continue sends it.
            return _Wait("cut", holder)
    if (agent.state == "waiting_outside" or agent.background_tasks or agent.recurring_crons
            or agent.pending_wakeups):
        return _Wait("background", holder, agent.background_task if agent.background_tasks else None)
    return _Wait("ready", holder)


def queued_start_view(*, session: Session, row: AskRow, db_uri: str | None = None) -> QueuedStartView | None:
    """What the open ask ``row``'s own row shows of its queue, or None for an ask with none."""
    queue = queue_of(row)
    if queue is None or row.work_item_id is None:
        return None
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)
    except WorkItemNotFound:
        return None
    wait = _wait(session=session, db_uri=db_uri, row=row, item=item, queue=queue)
    click = QueuedStartClick(
        pick=NextStagePick(**queue.answer.pick.model_dump(include=set(NextStagePick.model_fields))),
        start_line=queue.answer.start_line, warnings=queue.accepted.acknowledged_warnings,
    )
    return QueuedStartView(
        queued_at=queue.queued_at, click=click, waits_on=wait.on, holder=wait.holder, task=wait.task, hold=queue.hold,
        needs_you=queue.hold is not None or wait.on in _NEEDS_PERSON,
    )


def _queued_rows(*, session: Session, owner: str) -> list[AskRow]:
    return list(session.exec(select(AskRow).where(
        AskRow.user_id == owner, AskRow.state == "open", col(AskRow.queued_start).is_not(None),
    ).order_by(col(AskRow.opened_at), col(AskRow.ask_id))))


def waiting_by_themselves(*, session: Session, owner: str) -> set[str]:
    """The ids of ``owner``'s asks that wait in a queue and ask nothing of the person."""
    return {row.ask_id for row in _queued_rows(session=session, owner=owner)
            if (view := queued_start_view(session=session, row=row)) is not None and not view.needs_you}


def read_queued_starts(*, db_uri: str, owner: str) -> QueuedStarts:
    """The queued Starts desktop main can start now, each with the agent its start takes the folder from, read in one
    transaction. It writes nothing."""
    ready: list[ReadyQueuedStart] = []
    waiting = 0
    with read_transaction(db_uri=db_uri) as session:
        for row in _queued_rows(session=session, owner=owner):
            queue = queue_of(row)
            assert queue is not None and row.work_item_id is not None and row.proposal is not None
            if queue.hold is not None:
                continue
            try:
                item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=row.work_item_id)
            except WorkItemNotFound:
                continue
            wait = _wait(session=session, db_uri=db_uri, row=row, item=item, queue=queue)
            if wait.on in _NEEDS_PERSON:
                continue
            if wait.on != "ready" or item.pending_close is not None:
                waiting += 1
                continue
            proposal = Proposal.model_validate(row.proposal)
            ready.append(ReadyQueuedStart(
                **{name: getattr(queue, name) for name in QueuedClick.model_fields},
                ask_id=row.ask_id, queued_at=queue.queued_at, project_id=row.project_id, work_item_id=row.work_item_id,
                work_kind=item.work_kind, flow_agent=proposal.flow_agent, part_label=proposal.part_label,
                expected_holder=None if wait.holder is None else wait.holder.session_id,
            ))
    return QueuedStarts(ready=ready, waiting=waiting)


def require_queue(*, session: Session, db_uri: str | None, row: AskRow, item: WorkItem, answer: HandoffStart) -> None:
    """Check a Start against the ask's queue, in the write that records its go.

    The person's own Start passes, and its go ends the queue. A Start Auto or a Send back sends passes only on an ask
    with no queue. A Start that names ``queued_at`` is desktop main's: it must be the stored click, on the queue as
    it stands and in the work item's Mode at the click (``queue_changed``), and the folder must be free
    (``queue_waits``)."""
    queue = queue_of(row)
    if answer.queued_at is None:
        if queue is not None and (answer.by_auto or answer.by_send_back):
            raise _refused(AUTO_DECLINED if answer.by_auto else "go_changed")
        return
    if (queue is None or queue.queued_at != answer.queued_at or queue.hold is not None or queue.mode != item.mode
            or answer.model_dump(exclude={"queued_at"}) != queue.answer.model_dump(exclude={"queued_at"})):
        raise _refused("queue_changed")
    if _wait(session=session, db_uri=db_uri, row=row, item=item, queue=queue).on != "ready":
        raise _refused("queue_waits")


def _own_row(*, session: Session, owner: str, ask_id: str) -> AskRow:
    row = session.get(AskRow, ask_id)
    if row is None or row.user_id != owner:
        raise AskError(status_code=404, body={"detail": "ask_not_found"})
    return row


@contextmanager
def _locked_item(*, db_uri: str, owner: str, ask_id: str) -> Iterator[None]:
    with read_transaction(db_uri=db_uri) as session:
        work_item_id = _own_row(session=session, owner=owner, ask_id=ask_id).work_item_id
    if work_item_id is None:
        raise _refused("not_queueable")
    with work_item_lock(work_item_id):
        yield


def queue_start(*, db_uri: str, owner: str, ask_id: str, request: QueueStartRequest) -> datetime:
    """Keep the person's Start on the open ask, and answer when it was queued. The same checks as the Start itself
    run first, so a click that could never start is refused here. It replaces a queue that waits on the person, and a
    queue that waits by itself refuses it (``already_queued``)."""
    try:
        with _locked_item(db_uri=db_uri, owner=owner, ask_id=ask_id), write_transaction(db_uri=db_uri) as session:
            row = _own_row(session=session, owner=owner, ask_id=ask_id)
            handoff = None if row.handoff is None else Handoff.model_validate(row.handoff)
            if (handoff is None or handoff.kind != "next" or row.proposal is None
                    or not handoff_answers.answerable_handoff(row=row, handoff=handoff)):
                raise _refused("not_queueable")
            item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=row.work_item_id)
            handoff_answers.check_subject(session=session, row=row, handoff=handoff, item=item)
            standing = queued_start_view(session=session, row=row, db_uri=db_uri)
            if standing is not None and not standing.needs_you:
                raise _refused("already_queued")
            answer = request.answer
            proposal = handoff_answers.start_proposal(session=session, row=row, item=item, answer=answer)
            handoff_answers.routed_proposal(session=session, row=row, item=item, proposal=proposal, answer=answer)
            if not engine_go_holds(session=session, project_id=row.project_id,
                                   pick=answer.pick.go_pick(flow_agent=proposal.flow_agent, mode=item.mode)):
                raise _refused("go_changed")
            # An agent that writes no code takes no folder from another, and no later moment frees a Codex tab that
            # only End agent frees.
            if (proposal.flow_agent not in WRITERS
                    or _folder_holder(session=session, db_uri=db_uri, row=row, item=item).holder_reason is not None):
                raise _refused("not_queueable")
            queue = QueuedStart(**{name: getattr(request, name) for name in QueuedClick.model_fields},
                                queued_at=datetime.now(UTC), mode=item.mode)
            row.queued_start = queue.model_dump(mode="json")
            row.launch_failure_reason = row.launch_failure_folder = None
            session.add(row)
    except WorkItemNotFound:
        raise AskError(status_code=404, body={"detail": "work_item_not_found"}) from None
    except ValidationError:
        raise AskError(status_code=422, body={"detail": "Invalid answer for this ask"}) from None
    notifier_for(db_uri=db_uri).publish_state_change()
    return queue.queued_at


def cancel_queued_start(*, db_uri: str, owner: str, ask_id: str, queued_at: datetime) -> Literal["canceled", "start_began"]:
    """End the queue ``queued_at`` names. It takes no work item lock, which a start making its branch holds during
    Git, so a Cancel lands at once and that start's record finds the queue gone."""
    with write_transaction(db_uri=db_uri) as session:
        row = _own_row(session=session, owner=owner, ask_id=ask_id)
        if row.state != "open":
            return "start_began" if row.go_recorded_at is not None else "canceled"
        queue = queue_of(row)
        if queue is None:
            return "canceled"
        if queue.queued_at != queued_at:
            raise _refused("queue_changed")
        row.queued_start = None
        session.add(row)
    notifier_for(db_uri=db_uri).publish_state_change()
    return "canceled"


def hold_queued_start(*, db_uri: str, owner: str, ask_id: str, request: HoldRequest) -> None:
    """Keep the queue from starting again until the person clicks, with why desktop main started no agent."""
    with write_transaction(db_uri=db_uri) as session:
        row = _own_row(session=session, owner=owner, ask_id=ask_id)
        queue = queue_of(row) if row.state == "open" else None
        if queue is None or queue.queued_at != request.queued_at:
            raise _refused("queue_changed")
        row.queued_start = queue.model_copy(update={"hold": request.hold}).model_dump(mode="json")
        session.add(row)
    notifier_for(db_uri=db_uri).publish_state_change()
