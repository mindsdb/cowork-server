"""Settle a Factory hand-off and any resulting proposal in one window decision."""

from contextlib import nullcontext
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError
from sqlmodel import Session, col, select

from cowork.factory import handoffs, worktrees
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.ask_records import CODEX_HARNESSES, Ask, Handoff, Proposal, ask_from_row, proposal_of
from cowork.factory.contract import ASK_ID_MAX_CHARS
from cowork.factory.events import MemoryLevel
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.go_records import (
    CODEX_START_LINE_SHELL, CodexStartLineShell, GoPermissionChanged, GoPickInvalid, claude_command_line,
    codex_shell_line, engine_go_holds, record_go_in_transaction,
)
from cowork.factory.library_update import update_page_of
from cowork.factory.models import AskRow, FactoryHostedTab, FactoryLaunchCancellation, FactorySessionRecordRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.sign_off_line import LINE_HARNESSES
from cowork.factory.start_box import (
    FactoryProposalAnswer, FactoryProposalNotNow, FactoryProposalStart, answer_first_proposal,
)
from cowork.factory.work_item_contracts import WRITERS, FlowAgent, WorkItem, makes_branch
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction, proposal_matches_checkouts
from cowork.factory.work_item_lock import work_item_lock
from cowork.factory.write_path import read_transaction, write_transaction


HandoffDecision = Literal["start", "not_now", "sign_off", "send_back", "rerun"]


class FactoryPlanAnswer(BaseModel):
    """Approve the plan, and any parts, displayed on this Factory Plan ask's opening."""

    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["approve_review_edits"]
    opened_seq: int = Field(gt=0)


HANDOFF_DECISIONS = (*get_args(HandoffDecision), "approve_review_edits")
#: The answers to a proposal no hand-off opened: the Start box's Start, and a coordinator's proposal's Start or Not now.
_PROPOSAL_ANSWER: TypeAdapter[FactoryProposalStart | FactoryProposalNotNow] = TypeAdapter(FactoryProposalAnswer)


class HandoffAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: HandoffDecision
    opened_seq: Annotated[int, Field(gt=0)]
    note: str | None = Field(default=None, max_length=4_000)

    @field_validator("note")
    @classmethod
    def _nonempty_note(cls, value: str | None) -> str | None:
        if value is not None:
            if not value.strip() or "\x00" in value:
                raise ValueError("A redo needs a note")
            value.encode("utf-8")
        return value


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


def _check_subject(*, session: Session, row: AskRow, handoff: Handoff, item: WorkItem) -> None:
    if row.state != "open" or row.sent_at is not None:
        raise AskError(status_code=409, body={"reason": "ask_closed"})
    # Only Start work runs on a work item with no kind: it picks the kind, and runs again or goes back with none.
    if item.state != "in_progress" or (item.work_kind is None and handoff.flow_agent != "start_work"):
        raise AskError(status_code=409, body={"reason": "not_open"})
    if (not row.session_id or handoff.flow_agent != item.flow_step
            or row.session_id != handoffs.current_flow_session(session=session, item=item)):
        raise AskError(status_code=409, body={"reason": "go_changed"})


def _start_proposal(*, session: Session, row: AskRow, item: WorkItem, answer: HandoffStart, branch_recorded: bool = False) -> Proposal:
    if answer.opened_seq != row.opened_seq:
        raise AskError(status_code=409, body={"reason": "ask_reopened"})
    proposal = Proposal.model_validate(row.proposal)
    if item.flow_step == "start_work" and proposal.flow_agent != "start_work" and not handoffs.approved_start_draft(
        session=session, item=item, subject_session_id=row.session_id,
    ):
        raise AskError(status_code=409, body={"reason": "sign_off_required"})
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


def _routed_proposal(*, session: Session, row: AskRow, item: WorkItem, proposal: Proposal, answer: HandoffStart) -> AskRow | None:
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
    *, session: Session, row: AskRow, item: WorkItem, flow_agent: FlowAgent, answer: HandoffStart,
    recorded: bool = False, complete: bool = False,
) -> None:
    """Validate before Git and again when recording the branch and the exact click."""
    handoff = Handoff.model_validate(row.handoff)
    if (handoff.kind != "next" or row.kind != "next_agent" or row.work_item_id != item.id
            or row.user_id != item.owner_user_id or row.project_id != item.project_id or row.secret
            or "inbox" not in row.answerable_in or row.source not in ("window", "sidecar") or row.proposal is None):
        raise AskError(status_code=409, body={"reason": "go_changed"})
    _check_subject(session=session, row=row, handoff=handoff, item=item)
    proposal = _start_proposal(session=session, row=row, item=item, answer=answer, branch_recorded=recorded)
    if proposal.flow_agent != flow_agent or proposal.work_item_id != item.id:
        raise AskError(status_code=409, body={"reason": "go_changed"})
    routed = _routed_proposal(session=session, row=row, item=item, proposal=proposal, answer=answer)
    # Before Git makes the branch: the go itself checks the Project's mode again when it records.
    if not recorded and not engine_go_holds(
        session=session, project_id=row.project_id, pick=answer.pick.go_pick(flow_agent=flow_agent),
    ):
        raise AskError(status_code=409, body={"reason": "go_changed"})
    if recorded:
        if not item.branch or not item.repositories or (complete and any(not repo.branch_created_at for repo in item.repositories)):
            raise AskError(status_code=409, body={"reason": "branch_required"})
        proposal.repositories, proposal.branch = item.repositories, item.branch
        row.proposal = proposal.model_dump(mode="json")
        if complete:
            _record_start(session=session, row=row, item=item, proposal=proposal, answer=answer, routed=routed)


def _record_start(
    *, session: Session, row: AskRow, item: WorkItem, proposal: Proposal, answer: HandoffStart, routed: AskRow | None,
) -> Ask:
    """Record the hand-off's go. A coordinator proposal's Start also answers that proposal, and the go names it,
    so its coordinator hears what started and a reopened hand-off reopens its card. The hand-off's own line names
    the agent's skills for the harness the go picked; a coordinator proposal's line is that card's as it stands."""
    pick = answer.pick.go_pick(flow_agent=proposal.flow_agent)
    start_line = answer.start_line or proposal.start_line
    if routed is None:
        start_line = handoffs.start_line_for_harness(
            start_line=start_line, item=item, next_agent=proposal.flow_agent, update_page_id=row.update_page_id,
            proposed=proposal.harness, picked=pick.harness,
        )
    try:
        ask = record_go_in_transaction(db=session, ask_id=row.ask_id, pick=pick, start_line=start_line,
                                       memory_level=answer.memory_level, go_by="click")
    except GoPermissionChanged:
        raise AskError(status_code=409, body={"reason": "go_changed"}) from None
    if routed is not None:
        settle_in_transaction(session=session, row=routed, decision="start", source="window", answered_in="inbox")
        row.go_proposal_ask_id = routed.ask_id
        session.add(row)
    return ask


def _decide(*, session: Session, row: AskRow, handoff: Handoff, item: WorkItem, body: object) -> Ask:
    _check_subject(session=session, row=row, handoff=handoff, item=item)

    if handoff.kind == "plan":
        # A split Build plan, or either Codex harness's unsplit writer plan.
        if row.source != "sidecar" or not (
            handoff.flow_agent == "build" and row.parts
            or row.harness in CODEX_HARNESSES and handoff.flow_agent in handoffs.PLAN_STEPS
        ):
            raise _invalid_answer()
        approval = FactoryPlanAnswer.model_validate(body)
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
                tab.approved_plan_seq = row.opened_seq
        settle_in_transaction(session=session, row=row, decision=approval.decision, source="window", answered_in="inbox")
        return ask_from_row(row=row)

    if handoff.kind == "next" and isinstance(body, dict) and body.get("decision") == "start":
        answer = HandoffStart.model_validate(body)
        proposal = _start_proposal(session=session, row=row, item=item, answer=answer)
        if makes_branch(flow_agent=proposal.flow_agent, work_kind=item.work_kind):
            raise AskError(status_code=409, body={"reason": "branch_required"})
        routed = _routed_proposal(session=session, row=row, item=item, proposal=proposal, answer=answer)
        return _record_start(session=session, row=row, item=item, proposal=proposal, answer=answer, routed=routed)

    choice = HandoffAnswer.model_validate(body)
    if choice.opened_seq != row.opened_seq:
        raise AskError(status_code=409, body={"reason": "ask_reopened"})
    if (choice.note is not None) != (choice.decision == "send_back"):
        raise _invalid_answer()
    next_agent: FlowAgent | None = None
    redo_of = None
    update_page_id = None
    match handoff.kind, choice.decision:
        case "next", "not_now":
            pass
        case "sign_off", "sign_off":
            if handoff.flow_agent == "start_work" and not row.summary:
                raise AskError(status_code=409, body={"reason": "draft_required"})
            next_agent = handoffs.sign_off_successor(item=item, flow_agent=handoff.flow_agent, harness=row.harness)
        case "sign_off", "send_back" if handoff.flow_agent == "start_work":
            next_agent = "start_work"
            redo_of = row.session_id
        case "sign_off", "send_back" if handoff.flow_agent in WRITERS:
            next_agent = handoffs.first_writer(item.work_kind)
            redo_of = _redo_predecessor(session=session, item=item, role=next_agent)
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
        # The agent's own work goes on after this sign-off, such as Review's Ask for reviews or PR review's Post, and
        # Cowork has a sender of its line (cowork.factory.sign_off_line).
        row.handoff = handoff.model_copy(update={"continue_line": True}).model_dump(mode="json")
    settle_in_transaction(session=session, row=row, decision=choice.decision, source="window", answered_in="inbox")
    if handoff.kind == "ended" and choice.decision == "start":
        handoffs.open_manual_gate_in_transaction(
            session=session, item=item, subject_session_id=row.session_id, request=handoffs.GateRequest(),
        )
    elif next_agent is not None:
        handoffs.open_next_in_transaction(session=session, item=item, subject_session_id=row.session_id,
                                          next_agent=next_agent, summary="" if choice.decision == "rerun" else row.summary,
                                          redo_of=redo_of, note=choice.note, update_page_id=update_page_id)
    return ask_from_row(row=row)


def answer_gate(*, db_uri: str, owner: str, ask_id: str, body: object) -> Ask:
    with read_transaction(db_uri=db_uri) as reader:
        subject = reader.get(AskRow, ask_id)
        work_item_id = subject.work_item_id if subject and subject.user_id == owner and subject.handoff else None
    try:
        with (work_item_lock(work_item_id) if work_item_id else nullcontext()), write_transaction(db_uri=db_uri) as session:
            row = session.get(AskRow, ask_id)
            if row is None or row.user_id != owner:
                raise AskError(status_code=404, body={"detail": "ask_not_found"})
            if row.handoff is None:
                ask = answer_first_proposal(session=session, row=row, answer=_PROPOSAL_ANSWER.validate_python(body))
            else:
                handoff = Handoff.model_validate(row.handoff)
                expected_kind = {"sign_off": "sign_off", "plan": "plan_review"}.get(handoff.kind, "next_agent")
                if (row.kind != expected_kind or not row.work_item_id or row.secret
                        or "inbox" not in row.answerable_in or row.source not in ("sidecar", "window")):
                    raise _invalid_answer()
                item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=row.work_item_id)
                if row.project_id != item.project_id:
                    raise WorkItemNotFound(item.id)
                ask = _decide(session=session, row=row, handoff=handoff, item=item, body=body)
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
    notifier_for(db_uri=db_uri).publish()
    return ask
