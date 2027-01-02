"""Settle a Factory hand-off and any resulting proposal in one window decision, and open the next agent's ask from
the work item's page."""

import logging
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import Annotated, Literal, NamedTuple, get_args

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, TypeAdapter, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError
from sqlmodel import Session, col, select

from cowork.factory import handoffs, worktrees
from cowork.factory.ask_answers import AskError
from cowork.factory.auto_mode import (
    AUTO_DECLINED, log_auto_answer_in_transaction, require_auto_answer, require_auto_start,
)
from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction, withdraw_in_transaction
from cowork.factory.ask_records import CODEX_HARNESSES, Ask, AutoAnswer, Handoff, Proposal, ask_from_row, proposal_of
from cowork.factory.contract import (
    ASK_ID_MAX_CHARS, FINDINGS_WRITE_REFUSAL_DETAIL, FINDINGS_WRITE_REFUSAL_STATUS, AskNoteText, NextAgentRefusalCode,
)
from cowork.factory.events import MemoryLevel
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.go_records import (
    CODEX_START_LINE_SHELL, AutoGoNeedsClick, CodexStartLineShell, GoPermissionChanged, GoPickInvalid,
    claude_command_line, codex_shell_line, engine_go_holds, record_go_in_transaction,
)
from cowork.factory.library import LibraryError, append_to_work_item_note, publish_auto_log, publish_pending_page
from cowork.factory.library_update import update_page_of
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactoryHostedTab, FactoryLaunchCancellation, FactorySessionRecordRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import (
    active_launch_in_transaction, ended_by_user_in_transaction, last_launch_state_in_transaction, started_no_agent,
)
from cowork.factory.sign_off_line import LINE_HARNESSES
from cowork.factory.start_box import (
    FactoryProposalAnswer, FactoryProposalNotNow, FactoryProposalStart, answer_first_proposal,
)
from cowork.factory.work_item_contracts import FlowAgent, WorkItem, makes_branch
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction, proposal_matches_checkouts, report_agent_step
from cowork.factory.work_item_lock import work_item_lock
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: ``stop_here`` answers a sign-off of an agent in ``handoffs.STOP_HERE_AGENTS``: it signs the agent off, opens no next
#: agent, and leaves the work item's close offered at once (``handoffs.close_after_sign_off``).
HandoffDecision = Literal["start", "not_now", "sign_off", "send_back", "rerun", "stop_here"]


class SkillStopAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["continue_step"]
    opened_seq: int = Field(gt=0)


class FactoryPlanAnswer(BaseModel):
    """Approve the plan, and any parts, displayed on this Factory Plan ask's opening, or, on a Codex tab writer's
    plan, Keep planning with the person's note (``send_back``)."""

    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["approve_review_edits", "send_back"]
    opened_seq: int = Field(gt=0)
    #: Keep planning's note, required with ``send_back`` and refused otherwise.
    note: AskNoteText | None = None
    #: The window sends Auto's approval, not a click's (``cowork.factory.auto_mode``).
    by_auto: StrictBool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _note_with_keep_planning(self) -> "FactoryPlanAnswer":
        if (self.note is not None) != (self.decision == "send_back"):
            raise ValueError("a note comes with Keep planning, and only with it")
        if self.by_auto and self.decision != "approve_review_edits":
            raise ValueError("Auto never keeps a plan in planning")
        return self


HANDOFF_DECISIONS = (*get_args(HandoffDecision), "approve_review_edits", "continue_step")
#: The answers to a proposal no hand-off opened: the Start box's Start, and a coordinator's proposal's Start or Not now.
_PROPOSAL_ANSWER: TypeAdapter[FactoryProposalStart | FactoryProposalNotNow] = TypeAdapter(FactoryProposalAnswer)


class HandoffAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: HandoffDecision
    opened_seq: Annotated[int, Field(gt=0)]
    note: AskNoteText | None = None
    #: A next-agent ask's answer only: the memory pressure its card showed at the click, as a Start's
    #: ``HandoffStart.memory_level`` is.
    memory_level: MemoryLevel | None = None
    #: The window sends Auto's sign-off, not a click's (``cowork.factory.auto_mode``).
    by_auto: StrictBool = Field(default=False, exclude_if=lambda value: not value)


class CoordinatorProposalLink(BaseModel):
    """The coordinator's proposal whose card's Start answers this hand-off, at the opening that card shows."""

    model_config = ConfigDict(extra="forbid", strict=True)

    ask_id: str = Field(min_length=1, max_length=ASK_ID_MAX_CHARS)
    opened_seq: int = Field(gt=0)


class HandoffStart(BaseModel):
    """Start a later agent from its hand-off proposal, optionally editing its start line. A coordinator
    proposal's card names that proposal, and its start line is the one the card shows."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["start"]
    opened_seq: Annotated[int, Field(strict=True, gt=0)]
    pick: FactoryStartPick
    memory_level: MemoryLevel | None = None
    start_line: str | None = Field(default=None, max_length=200_000)
    coordinator_proposal: CoordinatorProposalLink | None = None
    #: The window sends Auto's start, not a click's: the pick is the one the ask opened on, with its own start
    #: line (``cowork.factory.auto_mode``).
    by_auto: StrictBool = Field(default=False, exclude_if=lambda value: not value)
    #: The window sends the start the person's Send back asked for, with no click on the ask's own card: the pick is
    #: the one the ask opened on, with its own start line (``Handoff.sent_back``).
    by_send_back: StrictBool = Field(default=False, exclude_if=lambda value: not value)
    #: Desktop main sends the click that ``queued_starts.QueuedStart`` keeps, now that its folder is free.
    queued_at: AwareDatetime | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("start_line")
    @classmethod
    def _usable_start_line(cls, value: str | None) -> str | None:
        if value is not None:
            if not value.strip() or "\x00" in value:
                raise ValueError("The start line must contain text")
            value.encode("utf-8")
        return value

    @model_validator(mode="after")
    def _launchable_start_line(self) -> "HandoffStart":
        if self.by_auto and self.by_send_back:
            raise ValueError("A start comes from Auto or from a Send back, not both")
        if self.queued_at is not None and (self.by_auto or self.by_send_back):
            raise ValueError("Only the person's own start queues")
        if self.start_line is not None and self.pick.harness == "claude_code":
            if claude_command_line(start_line=self.start_line):
                raise ValueError("The start line is a Claude command")
        # The card's line is the one line of a Codex tab the user can edit. Refused here, before the branch and
        # the go, a line that opens with ``!`` answers its own 422 detail, which the error's type carries.
        if self.start_line is not None and self.pick.harness == "codex_tab" and codex_shell_line(start_line=self.start_line):
            raise PydanticCustomError(CODEX_START_LINE_SHELL, "Codex would run the start line as a shell command")
        return self


def _invalid_answer() -> AskError:
    return AskError(status_code=422, body={"detail": "Invalid answer for this ask"})


def _codex_start_line_shell() -> AskError:
    return AskError(status_code=422, body={"detail": CODEX_START_LINE_SHELL})


def _redo_predecessor(*, session: Session, item: WorkItem, role: FlowAgent) -> str:
    records = select(FactorySessionRecordRow.session_id).where(
        FactorySessionRecordRow.user_id == item.owner_user_id,
        FactorySessionRecordRow.project_id == item.project_id,
        FactorySessionRecordRow.work_item_id == item.id,
        FactorySessionRecordRow.flow_agent == role,
        col(FactorySessionRecordRow.session_id).not_in(select(FactoryLaunchCancellation.session_id)),
    ).order_by(col(FactorySessionRecordRow.started_at).desc()).limit(1)
    record = session.exec(records).first()
    if record is None:
        raise AskError(status_code=409, body={"reason": "redo_session_unavailable"})
    return record


def check_subject(*, session: Session, row: AskRow, handoff: Handoff, item: WorkItem) -> None:
    if row.state != "open" or row.sent_at is not None:
        raise AskError(status_code=409, body={"reason": "ask_closed"})
    # Only Start work runs on a work item with no kind: it picks the kind, and runs again or goes back with none.
    if item.state != "in_progress" or (item.work_kind is None and handoff.flow_agent != "start_work"):
        raise AskError(status_code=409, body={"reason": "not_open"})
    if (not row.session_id or handoff.flow_agent != item.flow_step
            or row.session_id != handoffs.current_flow_session(session=session, item=item)):
        raise AskError(status_code=409, body={"reason": "go_changed"})


def start_proposal(*, session: Session, row: AskRow, item: WorkItem, answer: HandoffStart, branch_recorded: bool = False) -> Proposal:
    if answer.opened_seq != row.opened_seq:
        raise AskError(status_code=409, body={"reason": "ask_reopened"})
    proposal = Proposal.model_validate(row.proposal)
    if item.flow_step == "start_work" and proposal.flow_agent != "start_work":
        signed = handoffs.approved_start_draft(session=session, item=item, subject_session_id=row.session_id)
        if signed is None:
            raise AskError(status_code=409, body={"reason": "sign_off_required"})
        if handoffs.linear_ticket_pending(session=session, item=item, signed=signed):
            raise AskError(status_code=409, body={"reason": "linear_ticket_due"})
    if answer.start_line is None:
        # A retry can keep the last prompt while selecting a different launcher.
        try:
            HandoffStart.model_validate({**answer.model_dump(), "start_line": proposal.start_line})
        except (ValidationError, UnicodeEncodeError):
            raise _invalid_answer() from None
    if not branch_recorded and not proposal_matches_checkouts(proposal, item):
        raise AskError(status_code=409, body={"reason": "go_changed"})
    if not worktrees.worktree_role_supported(flow_agent=proposal.flow_agent):
        raise AskError(status_code=409, body={"reason": "code_worktree_unavailable"})
    return proposal


def routed_proposal(*, session: Session, row: AskRow, item: WorkItem, proposal: Proposal, answer: HandoffStart) -> AskRow | None:
    """The coordinator proposal whose card's Start answers this hand-off, or None for the hand-off's own card. The
    proposal must offer this hand-off's agent on its work item, with the start line its card shows, on Claude Code."""
    link = answer.coordinator_proposal
    if link is None:
        return None
    routed = session.get(AskRow, link.ask_id)
    offered = proposal_of(row=routed) if routed is not None else None
    if (routed is None or offered is None or routed.ask_id == row.ask_id
            or (routed.user_id, routed.project_id, routed.work_item_id) != (row.user_id, row.project_id, item.id)
            or routed.kind != "next_agent" or routed.source != "sidecar" or routed.handoff is not None
            or routed.secret or "inbox" not in routed.answerable_in
            or offered.proposed_by_session_id is None or offered.work_item_id != item.id
            or offered.flow_agent != proposal.flow_agent
            or (offered.harness, answer.pick.harness) != ("claude_code", "claude_code")
            or answer.start_line != offered.start_line):
        raise AskError(status_code=422, body={"detail": "invalid_start_proposal"})
    if routed.state != "open" or routed.sent_at is not None:
        raise AskError(status_code=409, body={"reason": "ask_closed"})
    if routed.opened_seq != link.opened_seq:
        raise AskError(status_code=409, body={"reason": "ask_reopened"})
    return routed


def branch_start(
    *, session: Session, db_uri: str, row: AskRow, item: WorkItem, flow_agent: FlowAgent, answer: HandoffStart,
    recorded: bool = False, complete: bool = False,
) -> None:
    """Validate before Git and again when recording the branch and the exact click."""
    from cowork.factory.queued_starts import require_queue

    handoff = Handoff.model_validate(row.handoff)
    if (handoff.kind != "next" or row.kind != "next_agent" or row.work_item_id != item.id
            or row.user_id != item.owner_user_id or row.project_id != item.project_id or row.secret
            or "inbox" not in row.answerable_in or row.source not in ("window", "sidecar") or row.proposal is None):
        raise AskError(status_code=409, body={"reason": "go_changed"})
    check_subject(session=session, row=row, handoff=handoff, item=item)
    proposal = start_proposal(session=session, row=row, item=item, answer=answer, branch_recorded=recorded)
    if proposal.flow_agent != flow_agent or proposal.work_item_id != item.id:
        raise AskError(status_code=409, body={"reason": "go_changed"})
    require_queue(session=session, db_uri=db_uri, row=row, item=item, answer=answer)
    routed = routed_proposal(session=session, row=row, item=item, proposal=proposal, answer=answer)
    # Before Git makes the branch, so a start Auto declines makes none. The record checks it again.
    if not recorded:
        _require_auto_start(session=session, row=row, proposal=proposal, answer=answer, routed=routed)
    # Before Git makes the branch: the go itself checks the Project's mode again when it records.
    if not recorded and not engine_go_holds(
        session=session, project_id=row.project_id, pick=answer.pick.go_pick(flow_agent=flow_agent, mode=item.mode),
    ):
        raise AskError(status_code=409, body={"reason": "go_changed"})
    if recorded:
        if not item.branch or not item.repositories or (complete and any(not repo.branch_created_at for repo in item.repositories)):
            raise AskError(status_code=409, body={"reason": "branch_required"})
        proposal.repositories, proposal.branch = item.repositories, item.branch
        row.proposal = proposal.model_dump(mode="json")
        if complete:
            _record_start(session=session, row=row, item=item, proposal=proposal, answer=answer, routed=routed)


def _require_auto_start(
    *, session: Session, row: AskRow, proposal: Proposal, answer: HandoffStart, routed: AskRow | None,
) -> None:
    """Refuse a Start marked ``by_auto`` unless Auto starts the ask as it opened: its own pick and line, and never
    a coordinator proposal's card. A click's Start passes. Raises ``AskError`` 409 ``auto_declined``."""
    if not answer.by_auto:
        return
    if routed is not None or answer.start_line not in (None, proposal.start_line):
        raise AskError(status_code=409, body={"reason": AUTO_DECLINED})
    require_auto_start(session=session, row=row, pick=answer.pick)


def _require_send_back_start(*, row: AskRow, proposal: Proposal, answer: HandoffStart, routed: AskRow | None) -> None:
    """Refuse a Start marked ``by_send_back`` unless the person's Send back is still the go of ``row``
    (``Handoff.sent_back`` ``starts``), and the Start is the ask as it opened: its own pick and line, and never a
    coordinator proposal's card. The pick may add the Codex engine's Project mode, as a click's Start on that card
    does, and an older window's ask-first. A click's Start passes. Raises ``AskError`` 409 ``go_changed``."""
    if not answer.by_send_back:
        return
    handoff = Handoff.model_validate(row.handoff)
    pick = answer.pick
    if (handoff.sent_back != "starts" or routed is not None or answer.start_line not in (None, proposal.start_line)
            or (pick.harness, pick.launch_mode, pick.model, pick.effort, pick.ultracode)
            != (proposal.harness, proposal.launch_mode, proposal.model, proposal.effort, proposal.ultracode)):
        raise AskError(status_code=409, body={"reason": "go_changed"})


def _record_start(
    *, session: Session, row: AskRow, item: WorkItem, proposal: Proposal, answer: HandoffStart, routed: AskRow | None,
) -> Ask:
    """Record the hand-off's go. A coordinator proposal's Start also answers that proposal, and the go names it,
    so its coordinator hears what started and a reopened hand-off reopens its card. The hand-off's own line names
    the agent's skills for the harness the go picked; a coordinator proposal's line is that card's as it stands."""
    pick = answer.pick.go_pick(flow_agent=proposal.flow_agent, mode=item.mode)
    start_line = answer.start_line or proposal.start_line
    if routed is None:
        start_line = handoffs.start_line_for_harness(
            start_line=start_line, item=item, next_agent=proposal.flow_agent, update_page_id=row.update_page_id,
            proposed=proposal.harness, picked=pick.harness,
        )
    _require_auto_start(session=session, row=row, proposal=proposal, answer=answer, routed=routed)
    # The person's Send back is their go, so its start records as their click, as the card's Start would. On the
    # branch route this runs after Git, and a refusal removes the branch the call made.
    _require_send_back_start(row=row, proposal=proposal, answer=answer, routed=routed)
    auto = AutoAnswer(decision="start") if answer.by_auto else None
    try:
        ask = record_go_in_transaction(db=session, ask_id=row.ask_id, pick=pick, start_line=start_line,
                                       memory_level=answer.memory_level, go_by="auto" if auto else "click")
    except GoPermissionChanged:
        raise AskError(status_code=409, body={"reason": "go_changed"}) from None
    except AutoGoNeedsClick:
        # Auto's own answer gets the reason Auto's gate names, as when the gate refuses it.
        raise AskError(status_code=409, body={"reason": AUTO_DECLINED if auto is not None else "go_changed"}) from None
    if row.handoff and row.session_id:
        handoff = Handoff.model_validate(row.handoff)
        if handoff.kind == "next" and handoff.redo_of is None and not row.summary:
            handoffs.record_document_handoff(session=session, item=item, stage=handoff.flow_agent,
                                             session_id=row.session_id, summary="Handed off to the next stage.")
    if auto is not None:
        log_auto_answer_in_transaction(session=session, row=row, answer=auto)
    if routed is not None:
        # The proposal keeps the level its card showed too. The usage summary counts it on its own when a failed
        # launch reopens the hand-off and leaves this proposal answered, since its coordinator proposed the agent
        # again (ask_broker.reopen_launch_ask).
        routed.memory_level = answer.memory_level
        settle_in_transaction(session=session, row=routed, decision="start", source="window", answered_in="inbox")
        row.go_proposal_ask_id = routed.ask_id
        session.add(row)
    return ask


def _settle(*, session: Session, row: AskRow, decision: str, auto: AutoAnswer | None) -> None:
    """Settle the hand-off ask with the window's decision: the user's click, or with ``auto`` the answer Auto
    gives it, which is checked against the allow-list first and written into the work item's decision log."""
    if auto is None:
        settle_in_transaction(session=session, row=row, decision=decision, source="window", answered_in="inbox")
        return
    require_auto_answer(session=session, row=row, answer=auto)
    settle_in_transaction(session=session, row=row, decision=decision, source="sidecar", answered_in="auto")
    log_auto_answer_in_transaction(session=session, row=row, answer=auto)


class _Decided(NamedTuple):
    """A window decision: the hand-off ask it settled, the next ask it opened, if any, and the work item's
    description when the decision added Start work's signed draft to it."""

    settled: Ask
    opened: Ask | None
    #: The description's page, which the caller publishes once its write commits.
    note_page_id: str | None = None
    #: True when the decision settled nothing and opened the sign-off again instead, with what its answers lead to
    #: now (``handoffs.reopen_sign_off``). The caller refuses the click once that write commits.
    reopened: bool = False


def _add_signed_draft(*, session: Session, row: AskRow, item: WorkItem) -> str:
    """Add the draft the person just signed off to the work item's description, in the answer's write, and answer
    the description's page. The draft is the sign-off's summary as the person read it, whole and under no
    heading. Its version's actor is Start work's session, which wrote it, and its ``report.written`` carries the
    source ``window``, as the answer that causes it does. A description that can't take the draft refuses the
    Sign off with 409 and the ``LibraryError`` code as its reason, which ``contract.START_DRAFT_SIGN_OFF_REFUSALS``
    lists, and the sign-off stays open.

    The description holds one ticket: when it still holds the draft the person signed off before this one, once and
    as Cowork added it, this draft takes that draft's place in the same one version, which History can undo. A
    description that holds the earlier draft edited, twice or not at all takes this draft at its end."""
    assert row.session_id is not None and row.harness is not None
    earlier = handoffs.signed_draft_in_transaction(session=session, item=item, excluding=row.ask_id)
    try:
        return append_to_work_item_note(
            session=session, owner_user_id=item.owner_user_id, project_id=item.project_id, work_item_id=item.id,
            page_id=item.notes_page_id, markdown=row.summary, session_id=row.session_id, harness=row.harness,
            source="window", replacing=earlier.draft if earlier is not None else None,
        ).page_id
    except LibraryError as error:
        raise AskError(status_code=409, body={"reason": error.code}) from None


def _starts_again(*, session: Session, launch: FactoryEventRow) -> bool:
    """Whether no agent ran in ``launch``, a hosted agent's, so the user's Start again or Resume of the tab still starts
    its agent. A run again would start a second agent beside it, as ``handoffs.agent_ended`` says. End agent rules
    Start again out."""
    return (started_no_agent(session=session, launch=launch, tab=session.get(FactoryHostedTab, launch.session_id))
            and not ended_by_user_in_transaction(session=session, launch=launch))


def _ended_before_sign_off(*, session: Session, session_id: str) -> bool:
    """Whether the Plan behind a draft ended while the draft waited for its answer. ``handoffs.agent_ended`` opens no
    ended card beside a waiting draft, and no later end comes to open one."""
    newest = last_launch_state_in_transaction(session=session, session_id=session_id)
    if newest is None:
        return False
    launch, running = newest
    return not running and not _starts_again(session=session, launch=launch)


def after_linear_ticket_created(*, session: Session, item: WorkItem, session_id: str) -> None:
    """Offer the successor using the signed draft and picks, in the write that attaches its Linear receipt. A Plan that
    ended while Linear created the ticket has its ended card open by now. That card offers only a run again, since
    the ticket was still due, so the successor's ask takes its place."""
    signed = handoffs.approved_start_draft(session=session, item=item, subject_session_id=session_id)
    if (item.state != "in_progress" or item.flow_step != "start_work" or signed is None
            or not signed.handoff.get("linear_ticket_due")
            or not any(source.provider == "linear" for source in item.sources)
            or handoffs.current_flow_session(session=session, item=item) != session_id):
        return
    held = handoffs.outstanding_handoff(session=session, item=item, subject_session_id=session_id)
    if held is not None:
        if held.state != "open" or held.proposal is not None or Handoff.model_validate(held.handoff).kind != "ended":
            return
        withdraw_in_transaction(session=session, row=held, reason="Linear ticket created")
    handoffs.open_next_in_transaction(
        session=session, item=item, subject_session_id=session_id,
        next_agent=handoffs.following_agent(work_kind=item.work_kind, flow_agent="start_work"),
        summary=signed.summary, suggested=Handoff.model_validate(signed.handoff).suggested,
    )


def _repeats_stop_here(*, row: AskRow, body: object) -> bool:
    """Whether ``body`` is the Stop here that already settled the sign-off ``row``, sent again with the same
    ``opened_seq``, as a Retry after a lost response sends it."""
    if row.state != "answered" or row.decision != "stop_here":
        return False
    try:
        repeat = HandoffAnswer.model_validate(body)
    except ValidationError:
        return False
    return (repeat.decision == "stop_here" and repeat.opened_seq == row.opened_seq and repeat.note is None
            and repeat.memory_level is None and not repeat.by_auto)


def _decide(
    *, session: Session, row: AskRow, handoff: Handoff, item: WorkItem, body: object, db_uri: str | None = None,
) -> _Decided:
    """Settle the hand-off ask with the window's ``body``. ``db_uri`` names the store to a Start, whose queue reads
    an engine's running operation with it."""
    if _repeats_stop_here(row=row, body=body):
        # The answer is on record, so the repeat changes nothing and answers as the first did, and the window goes on
        # to the close. Any other answer to the settled sign-off is refused below as ``ask_closed``.
        return _Decided(settled=ask_from_row(row=row), opened=None)
    check_subject(session=session, row=row, handoff=handoff, item=item)

    if handoff.kind == "plan":
        # A split Build plan, or either Codex harness's unsplit writer plan.
        if row.source != "sidecar" or not (
            handoff.flow_agent == "build" and row.parts
            or row.harness in CODEX_HARNESSES and handoff.flow_agent in handoffs.PLAN_STEPS
        ):
            raise _invalid_answer()
        approval = FactoryPlanAnswer.model_validate(body)
        if approval.decision == "send_back" and row.harness != "codex_tab":
            # Keep planning reaches only a Codex tab's plan on this route. A Claude Code agent's own plan takes it
            # through the broker (``ask_routes.answer_ask``).
            raise _invalid_answer()
        if row.opened_seq != approval.opened_seq:
            raise AskError(status_code=409, body={"reason": "ask_reopened"})
        if row.harness == "codex_tab":
            assert row.session_id is not None
            launch = active_launch_in_transaction(session=session, session_id=row.session_id)
            current = handoffs.latest_writer_plan(session=session, item=item, session_id=row.session_id)
            if (launch is None or launch.harness != "codex_tab" or launch.seq >= row.opened_seq
                    or current is None or current.opened_seq != row.opened_seq):
                raise AskError(status_code=409, body={"reason": "go_changed"})
            tab = session.get(FactoryHostedTab, row.session_id)
            if tab is not None and tab.launch_seq == launch.seq:
                # A plan from another conversation is withdrawn when the tab moves
                # (handoffs.withdraw_hosted_plan_on_conversation_change); this refuses one that is still open.
                if row.conversation_id and row.conversation_id != tab.harness_session_id:
                    raise AskError(status_code=409, body={"reason": "go_changed"})
                if approval.decision == "approve_review_edits":
                    tab.approved_plan_seq = row.opened_seq
            # The tab never shows this ask, so the answer carries a line the window types into it
            # (cowork.factory.plan_line). Keep planning's note stays beside the decision, where the agent reads it.
            line = handoff.model_copy(update={"continue_line": True, "note": approval.note})
            row.handoff = line.model_dump(mode="json")
        _settle(session=session, row=row, decision=approval.decision,
                auto=AutoAnswer(decision="approve_review_edits") if approval.by_auto else None)
        return _Decided(settled=ask_from_row(row=row), opened=None)

    if handoff.kind == "next" and isinstance(body, dict) and body.get("decision") == "start":
        answer = HandoffStart.model_validate(body)
        proposal = start_proposal(session=session, row=row, item=item, answer=answer)
        if makes_branch(flow_agent=proposal.flow_agent, work_kind=item.work_kind):
            raise AskError(status_code=409, body={"reason": "branch_required"})
        from cowork.factory.queued_starts import require_queue

        require_queue(session=session, db_uri=db_uri, row=row, item=item, answer=answer)
        routed = routed_proposal(session=session, row=row, item=item, proposal=proposal, answer=answer)
        started = _record_start(session=session, row=row, item=item, proposal=proposal, answer=answer, routed=routed)
        return _Decided(settled=started, opened=None)

    choice = HandoffAnswer.model_validate(body)
    if choice.opened_seq != row.opened_seq:
        raise AskError(status_code=409, body={"reason": "ask_reopened"})
    if (choice.note is not None) != (choice.decision == "send_back"):
        raise _invalid_answer()
    if choice.memory_level is not None and row.kind != "next_agent":
        raise _invalid_answer()
    auto = None
    if choice.by_auto:
        # Auto gives Your sign-off and nothing else on this route.
        if choice.decision != "sign_off":
            raise AskError(status_code=409, body={"reason": AUTO_DECLINED})
        auto = AutoAnswer(decision="sign_off")
        # Before the sign-off's ``then`` is read again, so an answer Auto doesn't give writes nothing, not even the
        # sign-off's reopen. ``_settle`` reads it again in the same write.
        require_auto_answer(session=session, row=row, answer=auto)
    next_agent: FlowAgent | None = None
    redo_of = None
    update_page_id = None
    suggested = None
    sent_back = False
    match handoff.kind, choice.decision:
        case "next", "not_now":
            pass
        case "sign_off", ("sign_off" | "stop_here"):
            if choice.decision == "stop_here" and (
                handoff.flow_agent not in handoffs.STOP_HERE_AGENTS or item.work_kind is None
                or handoffs.following_agent(work_kind=item.work_kind, flow_agent=handoff.flow_agent) is None
            ):
                raise _invalid_answer()
            if handoff.flow_agent == "start_work" and not row.summary:
                raise AskError(status_code=409, body={"reason": "draft_required"})
            if item.work_kind is None:
                # No agent follows Plan until its kind arrives (``handoffs.following_agent``).
                raise _invalid_answer()
            assert row.session_id is not None
            subject = last_launch_state_in_transaction(session=session, session_id=row.session_id)
            if subject is None:
                # A records delete removed the agent's launch, which ``handoffs._open`` refuses as well.
                raise AskError(status_code=409, body={"reason": "wrong_agent"})
            then = handoffs.sign_off_then(session=session, item=item, flow_agent=handoff.flow_agent,
                                          launch=subject[0], suggested=handoff.suggested)
            if handoff.then is not None and handoffs.sign_off_buttons(then) != handoffs.sign_off_buttons(handoff.then):
                # The work item changed after the buttons were named, as by a change of its kind or of its Project's
                # Linear team, so the click would do what no button said. The sign-off opens again with the new
                # ``then``, and the click is refused once that write commits. A changed pick alone names no other
                # button, so the click goes on (``sign_off_buttons``).
                handoffs.reopen_sign_off(session=session, row=row, then=then)
                return _Decided(settled=ask_from_row(row=row), opened=None, reopened=True)
            if choice.decision == "sign_off" and then is not None:
                next_agent = then.next_agent
                if then.goes_on == "linear_ticket":
                    handoff = handoff.model_copy(update={"linear_ticket_due": True})
                    row.handoff = handoff.model_dump(mode="json")
                    item = report_agent_step(session=session, item=item, agent_step="create_ticket")
            # The picks the agent suggested with this sign-off are for the agent after it, never for a run again.
            suggested = handoff.suggested
        case "sign_off", "send_back":
            next_agent = handoffs.send_back_target(item=item, flow_agent=handoff.flow_agent)
            if next_agent is None:
                raise _invalid_answer()
            # Plan's Send back runs its own draft again, and a writer's the newest attempt of the kind's first writer.
            redo_of = (row.session_id if handoff.flow_agent == "start_work"
                       else _redo_predecessor(session=session, item=item, role=next_agent))
            sent_back = True
        case "ended", "rerun":
            next_agent = handoff.flow_agent
            redo_of = row.session_id
            # A run again of an agent started to update a Library page may update that page too.
            assert row.session_id is not None
            update_page_id = update_page_of(
                session=session, owner_user_id=item.owner_user_id, project_id=item.project_id,
                session_id=row.session_id,
            )
        case "ended", "start":
            next_agent = handoffs.following_agent(work_kind=item.work_kind, flow_agent=handoff.flow_agent)
            if next_agent is None:
                raise _invalid_answer()
        case _:
            raise _invalid_answer()

    if choice.note is not None:
        # Only Send back carries a note. The answered sign-off keeps it beside the decision. A new value, since
        # SQLAlchemy does not see a change made inside a JSON column's value.
        row.handoff = handoff.model_copy(update={"note": choice.note}).model_dump(mode="json")
    if (handoff.kind == "sign_off" and choice.decision == "sign_off" and next_agent is None
            and row.harness in LINE_HARNESSES):
        # The agent's own work goes on after this sign-off, such as PR review's Post or Review's closing note, and
        # Cowork has a sender of its line (cowork.factory.sign_off_line).
        row.handoff = handoff.model_copy(update={"continue_line": True}).model_dump(mode="json")
    if row.kind == "next_agent":
        # A Not now, or an ended card's Rerun or Start, records the level its card showed, as a Start's go does.
        row.memory_level = choice.memory_level
    _settle(session=session, row=row, decision=choice.decision, auto=auto)
    note_page_id = None
    if handoff.kind == "sign_off" and handoff.flow_agent == "start_work" and choice.decision in ("sign_off", "stop_here"):
        # A sign-off takes one answer, so a draft enters the description once. Stop here adds it as Sign off does, so
        # the closed work item's page keeps Plan's plan. A Send back adds nothing.
        note_page_id = _add_signed_draft(session=session, row=row, item=item)
        from cowork.factory.library import save_findings_plan

        save_findings_plan(session=session, item=item, signed_plan=row.summary, session_id=row.session_id,
                           at=datetime.now(UTC), sign_off_id=f"plan:{row.ask_id}")
    if handoff.kind == "sign_off" and choice.decision == "stop_here":
        handoffs.record_document_handoff(session=session, item=item, stage=handoff.flow_agent,
                                         session_id=row.session_id, summary="Signed off and stopped here.")
    opened = None
    if handoff.linear_ticket_due and _ended_before_sign_off(session=session, session_id=row.session_id):
        # Nothing runs that could create the ticket, so the card offers the Plan's run again, which goes on with
        # this signed draft (handoffs.carried_start_draft).
        opened = handoffs.open_ended_card(session=session, item=item, subject_session_id=row.session_id)
    elif handoff.kind == "ended" and choice.decision == "start":
        opened = handoffs.open_manual_gate_in_transaction(
            session=session, item=item, subject_session_id=row.session_id, request=handoffs.GateRequest(),
        )
    elif next_agent is not None:
        # The ended card's Rerun and a Send back are the user's own calls, as the card's Start is, so the go on
        # the ask they open records "user". A Send back's ask starts its agent at once (``Handoff.sent_back``).
        opened = handoffs.open_next_in_transaction(
            session=session, item=item, subject_session_id=row.session_id, next_agent=next_agent,
            summary="" if choice.decision == "rerun" else row.summary, redo_of=redo_of, note=choice.note,
            update_page_id=update_page_id, source="window" if handoff.kind == "ended" or sent_back else "sidecar",
            suggested=suggested, sent_back=sent_back,
        )
    return _Decided(settled=ask_from_row(row=row), opened=opened, note_page_id=note_page_id)


def answerable_handoff(*, row: AskRow, handoff: Handoff) -> bool:
    """Whether the window may answer the hand-off ask ``row`` with ``handoff`` for its user: an ask of the kind its
    hand-off opens, on a work item, not secret, answerable in the Inbox, and opened by the sidecar or the window."""
    expected_kind = {"sign_off": "sign_off", "plan": "plan_review"}.get(handoff.kind, "next_agent")
    return (row.kind == expected_kind and bool(row.work_item_id) and not row.secret
            and "inbox" in row.answerable_in and row.source in ("sidecar", "window"))


def _continue_skill_step(*, db_uri: str, session: Session, owner: str, row: AskRow, body: object) -> Ask:
    """Take the person's Continue on the stop ``row``. An agent that is stopping, stopped or failed keeps its launch,
    so its stop takes the answer as its Sign-off would, and the agent reads it once it runs again."""
    choice = SkillStopAnswer.model_validate(body)
    if choice.opened_seq != row.opened_seq:
        raise AskError(status_code=409, body={"reason": "ask_reopened"})
    if row.source != "sidecar" or row.answerable_in != ["inbox"] or not row.work_item_id or not row.session_id:
        raise _invalid_answer()
    if row.state == "answered" and row.decision == "continue_step" and row.answered_in == "inbox":
        return ask_from_row(row=row)
    if row.state != "open":
        raise AskError(status_code=409, body={"reason": "ask_closed"})
    item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=row.work_item_id)
    if (row.project_id != item.project_id or item.state != "in_progress" or item.agent_step != row.skill_step_id
            or handoffs.current_flow_session(session=session, item=item) != row.session_id
            or active_launch_in_transaction(session=session, session_id=row.session_id) is None):
        raise AskError(status_code=409, body={"reason": "go_changed"})
    get_ask_broker(db_uri=db_uri).require_oldest(session=session, row=row)
    _settle(session=session, row=row, decision="continue_step", auto=None)
    return ask_from_row(row=row)


def answer_gate(*, db_uri: str, owner: str, ask_id: str, body: object) -> Ask:
    with read_transaction(db_uri=db_uri) as reader:
        subject = reader.get(AskRow, ask_id)
        work_item_id = subject.work_item_id if subject and subject.user_id == owner else None
    note_page_id = None
    reopened = False
    try:
        with (work_item_lock(work_item_id) if work_item_id else nullcontext()), write_transaction(db_uri=db_uri) as session:
            row = session.get(AskRow, ask_id)
            if row is None or row.user_id != owner:
                raise AskError(status_code=404, body={"detail": "ask_not_found"})
            if row.kind == "skill_stop":
                ask = _continue_skill_step(db_uri=db_uri, session=session, owner=owner, row=row, body=body)
            elif row.handoff is None:
                ask = answer_first_proposal(
                    session=session, db_uri=db_uri, row=row, answer=_PROPOSAL_ANSWER.validate_python(body),
                )
            else:
                handoff = Handoff.model_validate(row.handoff)
                if not answerable_handoff(row=row, handoff=handoff):
                    raise _invalid_answer()
                item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=row.work_item_id)
                if row.project_id != item.project_id:
                    raise WorkItemNotFound(item.id)
                try:
                    decided = _decide(session=session, row=row, handoff=handoff, item=item, body=body, db_uri=db_uri)
                except LibraryError as error:
                    # Description refusals are translated by _add_signed_draft. The signed
                    # plan and the hand-off log share a different file. Roll back both writes.
                    raise AskError(status_code=FINDINGS_WRITE_REFUSAL_STATUS, body={
                        "detail": FINDINGS_WRITE_REFUSAL_DETAIL, "reason": error.code,
                    }) from None
                ask, note_page_id, reopened = decided.settled, decided.note_page_id, decided.reopened
    except CodexStartLineShell:
        raise _codex_start_line_shell() from None
    except ValidationError as error:
        if any(entry["type"] == CODEX_START_LINE_SHELL for entry in error.errors()):
            raise _codex_start_line_shell() from None
        raise _invalid_answer() from None
    except (GoPickInvalid, UnicodeEncodeError):
        raise _invalid_answer() from None
    except WorkItemNotFound:
        raise AskError(status_code=404, body={"detail": "work_item_not_found"}) from None
    except handoffs.HandoffError as error:
        if str(error) == "invalid_argument":
            raise _invalid_answer() from None
        raise AskError(status_code=409, body={"reason": str(error)}) from None
    if ask.answered_in == "auto" and ask.work_item_id is not None:
        publish_auto_log(db_uri=db_uri, owner_user_id=owner, work_item_id=ask.work_item_id)
    notifier_for(db_uri=db_uri).publish()
    if reopened:
        # The sign-off opened again with what its answers lead to now, in the write that just committed, so the
        # window draws its new buttons and the person clicks again.
        raise AskError(status_code=409, body={"reason": "ask_reopened"})
    if note_page_id is not None:
        publish_pending_page(db_uri=db_uri, page_id=note_page_id)
    return ask


class DeniedDraftPrRequest(BaseModel):
    """The opening of the denied draft the person saw, with their note only for another writer attempt."""

    model_config = ConfigDict(extra="forbid", strict=True)

    ask_id: str = Field(min_length=1, max_length=ASK_ID_MAX_CHARS)
    opened_seq: int = Field(gt=0)
    note: AskNoteText | None = None


class NextAgentRequest(BaseModel):
    """The work item page's Start for one agent of its kind, such as Start Review."""

    model_config = ConfigDict(extra="forbid")

    flow_agent: FlowAgent
    denied_draft_pr: DeniedDraftPrRequest | None = None

    @model_validator(mode="after")
    def _after_denial(self) -> "NextAgentRequest":
        if self.denied_draft_pr is not None:
            if self.flow_agent not in ("review", "build", "debug"):
                raise ValueError("Only Review, Build or Debug can follow a denied draft PR")
            if (self.denied_draft_pr.note is not None) != (self.flow_agent != "review"):
                raise ValueError("Send back requires a note and Review takes none")
        return self


class NextAgentAnswer(BaseModel):
    """The next-agent ask the page's Start opened (201), or the one already open for that agent (200)."""

    ask_id: str


class NextAgentRefusal(BaseModel):
    """A refused Start from the work item's page, in the design's ``{"error": code}`` body. Only ``ask_open``
    carries ``ask_id``: the open hand-off ask that holds the hand-off, which the page opens instead."""

    error: NextAgentRefusalCode
    ask_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


class NextAgentRefused(Exception):
    """The page's Start refused, having written nothing: 422 for ``invalid_agent``, 409 for every other code."""

    def __init__(self, error: NextAgentRefusalCode, *, ask_id: str | None = None) -> None:
        super().__init__(error)
        self.status_code = 422 if error == "invalid_agent" else 409
        self.body = NextAgentRefusal(error=error, ask_id=ask_id)


_NEXT_AGENT_REFUSAL: TypeAdapter[NextAgentRefusalCode] = TypeAdapter(NextAgentRefusalCode)


def _next_agent_refusal(*, error: handoffs.HandoffError) -> NextAgentRefusalCode:
    """The route's own code for a refusal that the gate's or the ended card's opening raised. Those openings also
    refuse with codes the page doesn't know, such as ``invalid_argument``. The checks before them leave no known way
    to one of these, so it is logged, and the page reads that the agent can't start next."""
    try:
        return _NEXT_AGENT_REFUSAL.validate_python(str(error))
    except ValidationError:
        logger.warning("The work item page's Start was refused with a code its route doesn't list: %s", error)
        return "wrong_agent"


class NextAgentOpened(NamedTuple):
    ask_id: str
    #: False when that agent's ask was already open, so the Start wrote nothing.
    created: bool


def _settle_ended_card(
    *, session: Session, held: AskRow, handoff: Handoff, item: WorkItem, again: bool,
) -> NextAgentOpened:
    """Settle the open ended card ``held`` through its own Rerun, for the current agent ``again``, or its own Start,
    as a click on the card does, and answer the next ask that opened. A card the window can't answer, or whose own
    answer refuses it now, as while an answer from its tab is on its way, still holds the hand-off, so the page
    opens it instead (``ask_open``)."""
    if not answerable_handoff(row=held, handoff=handoff):
        raise NextAgentRefused("ask_open", ask_id=held.ask_id)
    try:
        decided = _decide(session=session, row=held, handoff=handoff, item=item,
                          body=HandoffAnswer(decision="rerun" if again else "start", opened_seq=held.opened_seq))
    except AskError:
        raise NextAgentRefused("ask_open", ask_id=held.ask_id) from None
    assert decided.opened is not None
    return NextAgentOpened(ask_id=decided.opened.ask_id, created=True)


def _role_start_pending(*, session: Session, item: WorkItem) -> bool:
    """Whether a Start on the work item's current agent bound its launch and its go isn't used yet, so
    ``handoffs.current_flow_session`` names no session for that agent until it is. An Anton go is such a go: it
    advances the work item when it binds the chat, and it counts as used only once the agent saves its first
    question (``anton_launch.launch_anton``)."""
    if item.state != "in_progress" or not item.flow_step:
        return False
    return session.exec(select(AskRow.ask_id).where(
        AskRow.user_id == item.owner_user_id, AskRow.project_id == item.project_id, AskRow.work_item_id == item.id,
        AskRow.kind == "next_agent", AskRow.state == "answered", AskRow.decision == "start",
        col(AskRow.go_used_at).is_(None), col(AskRow.launch_session_id).is_not(None),
        col(AskRow.launch_session_id).not_in(select(FactoryLaunchCancellation.session_id)),
        col(AskRow.go_pick)["flow_agent"].as_string() == item.flow_step,
    ).limit(1)).first() is not None


def _next_agent_in_transaction(*, session: Session, item: WorkItem, request: NextAgentRequest) -> NextAgentOpened:
    flow_agent = request.flow_agent
    subject = handoffs.current_flow_session(session=session, item=item)
    if subject is None:
        raise NextAgentRefused("go_pending" if _role_start_pending(session=session, item=item) else "not_open")
    # A work item with no kind yet runs Start work alone, which may run again, and has no agent after it until Start
    # work's sign-off picks the kind (``handoffs.following_agent`` refuses a kindless item).
    flow = handoffs.flow_agents(item.work_kind)
    if flow_agent not in flow:
        raise NextAgentRefused("invalid_agent")
    again = flow_agent == item.flow_step
    following = (handoffs.following_agent(work_kind=item.work_kind, flow_agent=item.flow_step)
                 if item.work_kind is not None and item.flow_step in flow else None)
    if not again and flow_agent != following:
        raise NextAgentRefused("wrong_agent")
    denial = request.denied_draft_pr
    if denial is not None:
        # A click on this denial must never settle another card or silently join a redo with a different note.
        signed = handoffs.latest_sign_off(session=session, item=item, subject_session_id=subject)
        draft = handoffs.denied_draft_pr(session=session, item=item, stage=handoffs.StageSignOff(subject, signed))
        if draft is None or (draft.ask_id, draft.opened_seq) != (denial.ask_id, denial.opened_seq):
            raise NextAgentRefused("draft_pr_due")
        assert signed is not None
        opened = handoffs.open_next_in_transaction(
            session=session, item=item, subject_session_id=subject, next_agent=flow_agent, source="window",
            summary="", redo_of=subject if again else None, note=denial.note, sent_back=again,
            suggested=None if again else Handoff.model_validate(signed.handoff).suggested,
        )
        return NextAgentOpened(ask_id=opened.ask_id, created=True)
    held = handoffs.outstanding_handoff(session=session, item=item, subject_session_id=subject)
    handoff = None
    if held is not None:
        if held.state != "open":
            raise NextAgentRefused("go_pending")
        handoff = Handoff.model_validate(held.handoff)
        proposal = proposal_of(row=held)
        if handoff.kind == "next" and proposal is not None and proposal.flow_agent == flow_agent:
            return NextAgentOpened(ask_id=held.ask_id, created=False)
        if handoff.kind != "ended":
            raise NextAgentRefused("ask_open", ask_id=held.ask_id)
    # Every ask below opens from the current agent's launch, and a run again counts its attempt from it. A records
    # delete removes it, so neither the run again nor the agent after it can open.
    launch = last_launch_state_in_transaction(session=session, session_id=subject)
    if launch is None:
        raise NextAgentRefused("redo_session_unavailable")
    if held is not None and handoff is not None:
        return _settle_ended_card(session=session, held=held, handoff=handoff, item=item, again=again)
    if not again:
        if item.flow_step == "start_work" and handoffs.linear_ticket_pending(
            session=session, item=item,
            signed=handoffs.approved_start_draft(session=session, item=item, subject_session_id=subject),
        ):
            raise NextAgentRefused("linear_ticket_due")
        if handoffs.hand_off_due_after_sign_off(session=session, item=item, subject_session_id=subject):
            # The current agent's Sign off left its draft PR due (``handoffs.sign_off_successor``), and the agent
            # hands off itself once the PR is open. An ask opened here could start the agent after it before the
            # PR and the agent's report exist, and a go on it would then refuse that hand-off with gate_open.
            raise NextAgentRefused("draft_pr_due")
        # The gate's own opening: Start work's following agent still needs the signed draft, and a running
        # agent's step_done joins the empty ask it opens.
        opened = handoffs.open_manual_gate_in_transaction(
            session=session, item=item, subject_session_id=subject, request=handoffs.GateRequest(),
        )
        return NextAgentOpened(ask_id=opened.ask_id, created=True)
    if launch[1]:
        raise NextAgentRefused("agent_running")
    if _starts_again(session=session, launch=launch[0]):
        raise NextAgentRefused("agent_running")
    # The current agent ended without its card: its run again is a redo, as the card's Rerun is, and an agent
    # started to update a Library page may update that page again.
    opened = handoffs.open_next_in_transaction(
        session=session, item=item, subject_session_id=subject, next_agent=flow_agent, summary="", redo_of=subject,
        update_page_id=update_page_of(session=session, owner_user_id=item.owner_user_id, project_id=item.project_id,
                                      session_id=subject),
        source="window",
    )
    return NextAgentOpened(ask_id=opened.ask_id, created=True)


def open_next_agent(*, db_uri: str, owner: str, work_item_id: str, request: NextAgentRequest) -> NextAgentOpened:
    """The work item page's Start for ``request.flow_agent``: the current agent again, or the agent after it.

    It opens the hand-off ask ``step_done`` would write, with the window as its source and the current agent as
    its subject, or answers the one already open for that agent. An open ended card settles through its own Rerun
    or Start in the same write, so the page's Start never opens a second hand-off ask beside a held one. Raises
    ``WorkItemNotFound`` for a work item that isn't ``owner``'s, and ``NextAgentRefused`` for every other refusal,
    having written nothing."""
    try:
        with work_item_lock(work_item_id), write_transaction(db_uri=db_uri) as session:
            item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=work_item_id)
            opened = _next_agent_in_transaction(session=session, item=item, request=request)
    except handoffs.HandoffError as error:
        # The gate's and the card's openings refuse with their own codes: ``sign_off_required``, ``skill_stop_due``
        # while a stop the current agent's skill declares waits for the person, ``not_open`` after their Stop here,
        # or ``wrong_agent`` when the subject's launch no longer names the work item's agent.
        raise NextAgentRefused(_next_agent_refusal(error=error)) from None
    if opened.created:
        notifier_for(db_uri=db_uri).publish()
    return opened
