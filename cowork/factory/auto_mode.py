"""Auto: the asks Cowork answers for the user on a work item whose mode is Auto, and the answer it gives each.

``auto_answer`` is the whole allow-list. It answers four kinds of ask and every other ask waits on the user:

- a next-agent ask that an agent's hand-off or the sign-off before it opened: Start, on the picks the ask
  opened on, when they start Claude · MindsHub, Codex · MindsHub or Anton and the person's own picks for that
  agent run on MindsHub too, so a suggestion never moves an Auto start onto other billing. Any Anton agent, a
  writer or not, starts only while Anton's write approval holds every write for the person
  (``AntonWriteApproval.holds_every_write``): every Anton agent can run a cell that writes. A Codex · MindsHub
  writer starts whatever its Code Project's mode, since it builds in Ask for approval, or read only on a Read
  only Project. An agent that makes the branch waits while the work item has no repository and its Project has
  several, since the person picks where the branch goes. An ask opened again after a start that failed or that the
  person ended waits. An ask the person's own change of the work item's repositories or kind of work opened again is
  still Auto's;
- Build's, Debug's and Review's own Claude Code plan (``plan_picks.plan_writer_launch``), a split Build plan and
  a Codex · MindsHub writer's plan that builds in Ask for approval, which the person's pick in the agent's Chat
  decides, or with no pick any Project that isn't Read only: the approval, as written, on the effort and Ultracode
  the agent runs at. Auto never applies the plan's suggestion, so it never restarts an agent. A plan that its agent
  shows before a person answered a stop its skill puts ahead of the plan waits on the user too. While a click's
  approval holds the agent for a start again that has not happened yet, a plan it opens waits on the user;
- Build's, Debug's and Review's Your sign-off: Sign off. Review's waits on the user unless it reports that no high
  finding of its vulnerability pass is open (``open_high_findings``);
- an ``ask_user`` question that names a suggested option: that option. An Anton agent asks with Anton's own
  ``ask_user`` instead, and only its chat's answer route answers that question or an Anton approval card
  (``ask_broker.answers_in_chat``), so each waits on the user.

Each holds only while the work item is in Auto, for an ask that opened after the item's mode last changed (an
``ask_user`` restart retry counts as opened when the call first asked), and only when the agent that asks runs on
MindsHub (``runs_on_mindshub``: Claude · MindsHub, Codex · MindsHub, or Anton while the person's settings run each
of its roles on MindsHub), and for a start the agent it starts too. A setting Auto can't read answers nothing.
On the user's own Claude or ChatGPT sign-in, or Anton on their own provider key, every ask waits for the click.
A plan, a sign-off and a question are answered only for the work item's current agent
(``handoffs.current_flow_session``): an ask an earlier agent of the work item left open waits on the user.

The sidecar never sends these answers itself. The snapshot serves each open ask's answer (``OpenAsk.auto``),
the window sends it through the route a click on the card uses, marked ``by_auto``, and that route calls
``require_auto_answer``, which reads the allow-list again inside the answer's own write and refuses any other
answer. So the window's proof still gates every answer, a first Build start still makes its branch through the
window's route, and no agent's token can answer an ask.
"""

import logging
from datetime import UTC, datetime
from typing import Literal, Protocol, get_args

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, col, select

from cowork.coding.contracts import PermissionMode
from cowork.common.encryption import KeyFileError, UnopenableSettingError
from cowork.factory import handoffs, skill_stops
from cowork.factory.ask_answers import AskError, PlanAnswer, QuestionAnswer, WindowAnswer, hook_plan
from cowork.factory.ask_records import (
    AskQuestion, AutoAnswer, AutoStartHold, Handoff, HookMatch, Proposal, proposal_of,
)
from cowork.factory.contract import LaunchFailedReason, StartHarness
from cowork.factory.events import Effort, HarnessPick, SessionLaunchingData
from cowork.factory.engine_plan_go import plan_builds_in
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.library import LibraryError, append_auto_decision, auto_log_value
from cowork.factory.mcp_questions import retried_ask_id
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.permission_contracts import AntonWriteApproval, engine_mode
from cowork.factory.permission_setting import claude_mindshub_skips_asks, project_permission_mode
from cowork.factory.kind_of_work import EngineStartEfforts
from cowork.factory.kind_pick_contract import StartPrefill
from cowork.factory.plan_picks import plan_go_held, plan_picks, plan_writer_launch
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.suggested_picks import AntonPayerRead, read_anton_on_mindshub, runs_on_mindshub
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, FlowAgent, WorkItem, makes_branch
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, repositories_to_pick_from
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.harnesses.anton_harness.settings import anton_write_approval

logger = logging.getLogger(__name__)

#: The agents whose Sign-off Auto gives, the writers whose own plan it approves too
#: (``plan_picks.plan_writer_launch``). Plan's draft, PR review's and Answer's wait on the user.
AUTO_SIGN_OFF_AGENTS: frozenset[FlowAgent] = frozenset({"build", "debug", "review"})

#: The 409 ``reason`` of an answer marked ``by_auto`` that isn't the one Auto gives the ask now.
AUTO_DECLINED = "auto_declined"

#: Why a start Auto recorded did not happen, other than a launch that failed (``contract.LaunchFailedReason``):
#: the reason its next-agent ask opened again (``ask_broker.reopen_launch_ask``), or the go check's refusal that
#: closed the ask once its work item closed (``launches.drop_closed_auto_go``). ``end_agent`` is
#: ``events.END_AGENT_REASON``, and the three ``anton_`` reasons are ``anton_launch.AntonReopenReason``.
NotStartedReason = Literal[
    "mode_changed", "permission_changed", "work_item_mode_changed", "own_login_changed", "repositories_changed",
    "work_kind_changed",
    "end_agent", "go_work_item_closed", "anton_too_old", "anton_git_source_unwritable", "anton_port_name_not_supported",
]
NOT_STARTED_REASONS: tuple[NotStartedReason, ...] = get_args(NotStartedReason)

#: Why a next-agent ask opened again: Auto recorded its go, and the work item went back to Manual before the go
#: launched (``launches.reopen_changed_permission``). The card names no reason for it, and Auto leaves an ask that
#: opened again to the user.
GO_MODE_CHANGED: NotStartedReason = "mode_changed"
#: Why the ask of a go Auto recorded closed with no start: its work item closed before the go launched.
GO_WORK_ITEM_CLOSED: NotStartedReason = "go_work_item_closed"
#: Why a next-agent ask opened again: Auto recorded its go, and before the go launched, the go's harness came to run
#: on the person's own sign-in or provider key, such as Anton after the person saved their own key
#: (``launches.reopen_changed_permission``).
GO_OWN_LOGIN_CHANGED: NotStartedReason = "own_login_changed"
#: Why a next-agent ask opened again: a Claude Code or Codex go no longer fits its work item's Mode at the go check,
#: as after the person switched between Manual and Auto since the click (``launches._work_item_mode_changed``). Auto
#: leaves the ask to the user, as it does a go whose permission changed.
GO_WORK_ITEM_MODE_CHANGED: NotStartedReason = "work_item_mode_changed"

#: The words the decision log gives each reason a start Auto recorded did not happen.
NOT_STARTED_BECAUSE: dict[NotStartedReason, str] = {
    GO_MODE_CHANGED: "the work item went back to Manual",
    "permission_changed": "its permission settings changed",
    GO_WORK_ITEM_MODE_CHANGED: "the work item's Mode changed",
    GO_OWN_LOGIN_CHANGED: "its harness now runs on your own sign-in or key",
    "repositories_changed": "the work item's repositories changed",
    "work_kind_changed": "the work item's kind of work changed",
    "end_agent": "it was ended while it started",
    GO_WORK_ITEM_CLOSED: "the work item closed",
    "anton_too_old": "the Anton in Cowork's service can't run Factory agents",
    "anton_git_source_unwritable": "Anton can't stage changes in a repository outside this Project",
    "anton_port_name_not_supported": "Anton can't pass a configured port to its cells",
}
_LAUNCH_FAILED_BECAUSE = "its launch failed"

#: Why a next-agent ask opened again when the person edited its work item while the ask waited: its repositories
#: or its kind of work changed (``ask_broker.reopen_launch_ask``). Auto still starts such an ask's agent, on the
#: picks it opened on again. Every other reason, a start that failed or that the person ended among them, leaves
#: the ask to the person. The go check's refusal of a go whose checkouts changed gives ``repositories_changed`` too
#: (``launches.refresh_changed_checkout``), and its ask opens again on the work item's checkouts as they stand.
_EDITED_WHILE_WAITING: frozenset[NotStartedReason] = frozenset({"repositories_changed", "work_kind_changed"})

#: The harnesses Auto starts an agent on, each with the name the window's harness menu and the decision log give
#: it. A Codex tab runs on the person's own sign-in, so its start waits on the user.
_HARNESS_LABELS: dict[StartHarness, str] = {
    "claude_code": "Claude · MindsHub", "codex_engine": "Codex · MindsHub", "anton": "Anton",
}


class SkipsAsksRead(Protocol):
    """A read of whether a Code Project's hosted Claude settings skip asks, as ``claude_mindshub_skips_asks``
    answers it: None when they can't be read."""

    def __call__(self, *, project_id: str) -> bool | None: ...


class WriteApprovalRead(Protocol):
    """A read of how Anton's write approval holds an Anton agent's writes for the person, as
    ``anton_write_approval`` answers it: None when it can't be read."""

    def __call__(self) -> AntonWriteApproval | None: ...


def _mode_set_at(*, session: Session, item: WorkItem) -> int:
    """The seq of the work item's newest change of mode, or 0 for an item still in the mode it started in."""
    changed = session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.work_item_id == item.id, FactoryEventRow.user_id == item.owner_user_id,
        FactoryEventRow.kind == "work_item.changed",
        col(FactoryEventRow.data)[("mode", "new")].as_string().is_not(None),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    return changed or 0


def _asker_launch(*, session: Session, row: AskRow) -> SessionLaunchingData | None:
    """The data of the newest launch of the agent that asks ``row``, or None for an agent with no launch on record
    or one whose launch data doesn't read whole."""
    assert row.session_id is not None
    newest = last_launch_state_in_transaction(session=session, session_id=row.session_id)
    if newest is None:
        return None
    try:
        return SessionLaunchingData.model_validate(newest[0].data)
    except ValidationError:
        return None


def _asker_on_mindshub(*, session: Session, row: AskRow, anton_payer: AntonPayerRead) -> bool:
    """Whether the agent that asks ``row`` runs on MindsHub: by its launch's Claude path on Claude Code, and by the
    person's settings as they stand on Anton, whose every turn reads them afresh (``anton_payer``)."""
    if row.harness != "claude_code":
        return runs_on_mindshub(session=session, harness=row.harness, launch_mode=None, anton_payer=anton_payer)
    launch = _asker_launch(session=session, row=row)
    return launch is not None and runs_on_mindshub(
        session=session, harness="claude_code", launch_mode=launch.launch_mode,
    )


def _asker_is_current(*, session: Session, row: AskRow, item: WorkItem) -> bool:
    """Whether the agent that asks ``row`` is the work item's current agent: the newest start of the item's
    step, or of the asker's own part of that step when the item runs in parts, so each part's agent counts."""
    assert row.session_id is not None
    return handoffs.current_flow_session(session=session, item=item, same_part_as=row.session_id) == row.session_id


def _asker_stage(*, session: Session, row: AskRow, item: WorkItem) -> FlowAgent:
    """The agent that asks ``row``, by its own newest launch. The work item's step names it only for an agent with
    no launch on record, since the item may have moved on to another agent by now."""
    launch = _asker_launch(session=session, row=row)
    if launch is not None:
        return launch.flow_agent
    assert item.flow_step is not None
    return item.flow_step


def _engine_offers_effort(*, session: Session, model: str | None, effort: str | None) -> bool:
    """Leave the card open when Auto cannot check an inherited engine pick. Isolate the read from the snapshot."""
    if effort is None:
        return True
    try:
        with session.begin_nested():
            return EngineStartEfforts(session).offers(model, effort)
    except (ValidationError, SQLAlchemyError, UnopenableSettingError, KeyFileError) as error:
        logger.warning("Auto could not check the Codex engine's effort levels", extra={"error_type": type(error).__name__})
        return False


def _waits_for_a_repository(*, session: Session, item: WorkItem, proposal: Proposal) -> bool:
    """Whether the proposed agent makes the work item's branch and the person has yet to pick a repository for it,
    which its Start refuses (``work_item_branch.NoRepository``)."""
    if proposal.repositories or not makes_branch(flow_agent=proposal.flow_agent, work_kind=item.work_kind):
        return False
    try:
        return bool(repositories_to_pick_from(session=session, project_id=item.project_id))
    except WorkItemProjectNotFound:
        # No agent starts in a Project that is gone.
        return True


def _start_pick(
    *, session: Session, row: AskRow, item: WorkItem, handoff: Handoff | None, claude_skips_asks: SkipsAsksRead,
    write_approval: WriteApprovalRead, anton_payer: AntonPayerRead, asker_on_mindshub: bool,
) -> FactoryStartPick | AutoStartHold | None:
    """The pick Auto starts on, a display reason for a personal kind row, or None for other holds.
    ``claude_skips_asks`` reads the hosted Claude settings of the ask's Project, and ``write_approval``
    reads Anton's write approval. ``anton_payer`` checks where Anton runs."""
    proposal = proposal_of(row=row)
    # An agent's own hand-off, or the sign-off before it, opened the ask. The window opens the ask of the
    # work item page's Start and of an agent that ended without a hand-off, and a send back opens a run again.
    if (handoff is None or handoff.kind != "next" or handoff.redo_of is not None or row.source != "sidecar"
            or proposal is None or proposal.proposed_by_session_id is not None or proposal.unavailable_suggested_model):
        return None
    assert row.session_id is not None
    if (item.flow_step == "start_work" and proposal.flow_agent != "start_work"
            and handoffs.approved_start_draft(session=session, item=item, subject_session_id=row.session_id) is None):
        return None
    if _waits_for_a_repository(session=session, item=item, proposal=proposal):
        return None
    # The card can show a carried launch and an agent can suggest a third pick. Neither can waive the click
    # required by the kind row that was effective when the hand-off opened.
    if row.start_opening is None:
        return None
    try:
        opening = StartPrefill.model_validate(row.start_opening)
        stored = row.start_opening["prefill"]
        kind = HarnessPick.model_validate(stored["kind_pick"]) if "kind_pick" in stored else None
    except ValidationError:
        return None
    # An unreadable payer blocks the start, but it cannot tell the card which provider Anton uses.
    own = kind or opening.prefill
    own_on_mindshub = (anton_payer(session=session) if own.harness == "anton" else
                       runs_on_mindshub(session=session, harness=own.harness, launch_mode=own.launch_mode))
    if own_on_mindshub is None:
        return None
    if not own_on_mindshub:
        if (
            (kind is not None or opening.prefill_source == "kind_of_work_table")
            and item.work_kind is not None and proposal.work_kind == item.work_kind
        ):
            return "kind_anton_outside_mindshub" if own.harness == "anton" else "kind_own_login"
        return None
    if kind is not None and not runs_on_mindshub(
        session=session, harness=opening.prefill.harness, launch_mode=opening.prefill.launch_mode, anton_payer=anton_payer,
    ):
        return None
    # A retry can still point to a personal kind row. Only the person's edit can make a reopened ask eligible.
    reason = row.launch_failure_reason
    if (
        (reason is not None and reason not in _EDITED_WHILE_WAITING) or not asker_on_mindshub
        or proposal.harness not in _HARNESS_LABELS
        or not runs_on_mindshub(session=session, harness=proposal.harness, launch_mode=proposal.launch_mode,
                                anton_payer=anton_payer)
    ):
        return None
    # The pick is the one the card's Start sends for the ask as it opened. Only a Codex engine pick names the Code
    # Project's mode its card showed, and its go holds until the Project turns to or from Read only. An Anton card shows none and sends none.
    shown_mode = None
    if proposal.harness == "claude_code":
        # A hosted Claude setting that skips asks, or one Cowork can't read, would leave Auto's agent unwatched.
        if claude_skips_asks(project_id=row.project_id) is not False:
            return None
    elif proposal.harness == "anton":
        # An Anton agent asks before each write only while Anton's write approval holds every write, those in
        # code its check can't read included. Every Anton agent, one that writes no code included, can run a
        # cell that changes connected data or a file.
        approval = write_approval()
        if approval is None or not approval.holds_every_write:
            return None
    elif proposal.harness == "codex_engine":
        if (opening.prefill_source == "previous_launch"
                and not _engine_offers_effort(session=session, model=proposal.model, effort=proposal.effort)):
            return None
        try:
            project_mode = project_permission_mode(session=session, project_id=row.project_id)
        except (ValidationError, OSError):
            return None
        if project_mode is None:
            return None
        # A writer builds in Ask for approval on every Project but a Read only one (``engine_build_mode``), so no
        # Project mode holds Auto's start.
        shown_mode = engine_mode(flow_agent=proposal.flow_agent, project_mode=project_mode)
    try:
        return FactoryStartPick(
            harness=proposal.harness, launch_mode=proposal.launch_mode, model=proposal.model, effort=proposal.effort,
            ultracode=proposal.ultracode, engine_permission_mode=shown_mode,
        )
    except ValidationError:
        # A stored proposal no Start takes waits on the user, who picks again on its card.
        return None


def _sign_off(*, row: AskRow, handoff: Handoff | None) -> AutoAnswer | None:
    # The agent's own report opened the sign-off. One the user opened from the work item's page waits on them.
    if (handoff is None or handoff.kind != "sign_off" or handoff.flow_agent not in AUTO_SIGN_OFF_AGENTS
            or row.source != "sidecar"):
        return None
    # A security hole Review left open is the person's to accept, and so is a Review that reported no count.
    if handoff.flow_agent == "review" and handoff.open_high_findings != 0:
        return None
    return AutoAnswer(decision="sign_off")


def _held_plans(*, session: Session, row: AskRow) -> list[AskRow]:
    """The other plans of ``row``'s agent whose approval holds or held the agent for a start again."""
    others = session.exec(select(AskRow).where(
        AskRow.session_id == row.session_id, AskRow.user_id == row.user_id, AskRow.kind == "plan_review",
        AskRow.ask_id != row.ask_id, AskRow.decision == "plan_accepted",
    )).all()
    return [plan for plan in others if plan_go_held(row=plan)]


def _stop_owed_before_plan(*, session: Session, row: AskRow, item: WorkItem) -> bool:
    """Whether the skill of the agent that shows the plan ``row`` puts a stop ahead of the plan that no person has
    answered. A plan reported through ``step_done`` is refused then (``handoffs._submit``), and a Claude Code writer's
    ExitPlanMode is not."""
    assert row.session_id is not None and item.flow_step is not None
    return skill_stops.owed(
        db=session, item=item, session_id=row.session_id, before=handoffs.PLAN_STEPS.get(item.flow_step),
        steps=skill_stops.stage_steps(db=session, item=item, session_id=row.session_id),
    ) is not None


def _plan(*, session: Session, row: AskRow, item: WorkItem, handoff: Handoff | None) -> AutoAnswer | None:
    if _stop_owed_before_plan(session=session, row=row, item=item):
        return None
    if hook_plan(row=row):
        # The plan of Build, Debug or Review itself, not its subagent's dialog and not another agent's plan mode.
        launch = plan_writer_launch(session=session, row=row)
        if launch is None or row.hook_match is None or HookMatch.model_validate(row.hook_match).agent:
            return None
        # A plan opened since this launch holds the agent for a start again that has not happened: a start
        # again records a newer launch. The agent was stopped to wait, so a plan it opens meanwhile is the
        # user's, or an approval here would send it on to its build step in the process the restart was to replace.
        if any(plan.opened_seq > launch.seq for plan in _held_plans(session=session, row=row)):
            return None
        # Auto approves the plan as shown, on the effort and Ultracode the process runs at, whatever it suggests.
        return AutoAnswer(decision="plan_accepted")
    if handoff is None or handoff.kind != "plan" or row.source != "sidecar":
        return None
    if row.harness == "codex_engine":
        # The plan's go sets the mode the engine's task builds in, and Auto approves only a plan that builds in Ask
        # for approval. With no pick on a Read only Project the writer can't build, and one the person gave Full
        # access or Approve for me in its Chat could write without asking, so either plan waits on the person.
        try:
            builds_in = plan_builds_in(session=session, ask=row, flow_agent=handoff.flow_agent)
        except (ValueError, OSError):
            return None
        if builds_in != PermissionMode.supervised:
            return None
    return AutoAnswer(decision="approve_review_edits")


def _question(*, row: AskRow) -> AutoAnswer | None:
    # Only an agent's ask_user call carries a suggested option. Claude Code's own question, an MCP server's
    # form and an Anton card come from other sources.
    if row.source != "mcp" or len(row.questions) != 1:
        return None
    question = AskQuestion.model_validate(row.questions[0])
    if question.suggested is None or question.suggested not in {option.label for option in question.options}:
        return None
    return AutoAnswer(decision="answer", option=question.suggested)


def _first_opened_seq(*, session: Session, row: AskRow) -> int:
    """When ``row``'s asker first asked it: for an ``ask_user`` restart retry, which opens under a new seq in place
    of its call's own ask (``mcp_questions.retried_ask_id``), that ask's ``opened_seq``, else ``row``'s own."""
    original_id = retried_ask_id(ask_id=row.ask_id) if row.source == "mcp" else None
    original = session.get(AskRow, original_id) if original_id is not None else None
    return original.opened_seq if original is not None else row.opened_seq


def _auto_item(*, session: Session, row: AskRow, anton_payer: AntonPayerRead) -> tuple[WorkItem, bool] | None:
    """The work item and whether the asker runs on MindsHub. For a personal asker only a next-agent
    card can still explain the kind row holding Start. It can never offer an answer."""
    if (row.state != "open" or row.sent_at is not None or row.work_item_id is None or row.session_id is None
            or row.secret or row.page_id is not None or "inbox" not in row.answerable_in):
        return None
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)
    except WorkItemNotFound:
        return None
    if item.mode != "auto" or item.state != "in_progress" or item.project_id != row.project_id:
        return None
    # An ask that was open when the user switched to Auto keeps waiting on them, through a restart's retry of it.
    if _first_opened_seq(session=session, row=row) <= _mode_set_at(session=session, item=item):
        return None
    asker_on_mindshub = _asker_on_mindshub(session=session, row=row, anton_payer=anton_payer)
    if not asker_on_mindshub and row.kind != "next_agent":
        return None
    return item, asker_on_mindshub


def auto_offer(
    *, session: Session, row: AskRow, claude_skips_asks: SkipsAsksRead = claude_mindshub_skips_asks,
    write_approval: WriteApprovalRead = anton_write_approval, anton_payer: AntonPayerRead = read_anton_on_mindshub,
) -> AutoAnswer | AutoStartHold | None:
    """The answer Auto gives ``row``, the kind row holding a start, or None.
    Each read comes two ways: the setting itself for an answer's write, and a snapshot's one read of it,
    which the card shows too. ``claude_skips_asks`` reads a Project's hosted Claude settings, for the card's own mark
    of them, and ``write_approval`` reads Anton's write approval, for the card's ``anton_write_approval``.
    ``anton_payer`` reads whether the person's Anton runs on MindsHub. A read that fails answers None, and the ask
    then waits on the user."""
    context = _auto_item(session=session, row=row, anton_payer=anton_payer)
    if context is None:
        return None
    item, asker_on_mindshub = context
    handoff = None if row.handoff is None else Handoff.model_validate(row.handoff)
    if row.kind == "next_agent":
        pick = _start_pick(session=session, row=row, item=item, handoff=handoff, claude_skips_asks=claude_skips_asks,
                           write_approval=write_approval, anton_payer=anton_payer, asker_on_mindshub=asker_on_mindshub)
        return AutoAnswer(decision="start") if isinstance(pick, FactoryStartPick) else pick
    # An ask an earlier agent of the work item left open is not the current agent's, so it waits on the user.
    if not _asker_is_current(session=session, row=row, item=item):
        return None
    if row.kind == "sign_off":
        return _sign_off(row=row, handoff=handoff)
    if row.kind == "plan_review":
        return _plan(session=session, row=row, item=item, handoff=handoff)
    if row.kind == "question":
        return _question(row=row)
    return None


def auto_answer(*, session: Session, row: AskRow) -> AutoAnswer | None:
    """The answer Auto may send through the window for this ask."""
    offer = auto_offer(session=session, row=row)
    return offer if isinstance(offer, AutoAnswer) else None


class _Build(BaseModel):
    """The effort and Ultracode a plan Auto approved goes on to build at, as its decision log line names them:
    the effort None when no record names one, and Ultracode None on any harness but Claude Code, the only one that
    takes it."""

    model_config = ConfigDict(frozen=True)

    effort: Effort | None = None
    ultracode: bool | None = None


def _approved_build(*, session: Session, row: AskRow) -> _Build:
    """What a plan Auto approved builds at: what the agent runs at, since Auto never restarts it. For a Claude Code
    writer's own plan that is its process's running effort and Ultracode (``plan_picks``), and for any other plan,
    or one whose rows can't be read, its newest launch's picks."""
    picks = plan_picks(session=session, row=row, suggest=False) if hook_plan(row=row) else None
    if picks is not None:
        return _Build(effort=picks.running_effort, ultracode=picks.running_ultracode)
    launch = _asker_launch(session=session, row=row)
    if launch is None:
        return _Build()
    return _Build(effort=launch.effort, ultracode=launch.ultracode if row.harness == "claude_code" else None)


def _approved_line(*, asker: str, build: _Build) -> str:
    """The decision log's line for a plan Auto approved, naming the effort and Ultracode of the build it goes on to
    as far as they are known."""
    effort = f" at {build.effort} effort" if build.effort is not None else ""
    ultracode = "" if build.ultracode is None else f" with Ultracode {'on' if build.ultracode else 'off'}"
    if not effort and not ultracode:
        return f"Approved {asker}'s plan as written."
    return f"Approved {asker}'s plan, for a build{effort}{ultracode}."


def _decision_line(*, row: AskRow, asker: str, answer: AutoAnswer, build: _Build | None, markdown: bool) -> str:
    """One line of a work item's Auto decision log for ``answer`` to ``row``, which the agent named ``asker``
    asks. ``build`` is what an approved plan builds at (``_approved_build``), and None for every other answer.
    With ``markdown`` it is the line on the log's page, and without, the same line as the text of the page
    version's summary. Each thing an agent or the user wrote goes in through ``auto_log_value``."""
    def written(text: str) -> str:
        return auto_log_value(text=text, markdown=markdown)

    if answer.decision == "start":
        proposal = proposal_of(row=row)
        assert proposal is not None
        picks = [_HARNESS_LABELS[proposal.harness], written(proposal.model) if proposal.model else None,
                 f"{proposal.effort} effort" if proposal.effort else None,
                 "Ultracode" if proposal.ultracode else None]
        suggested = f", as {FLOW_AGENT_LABELS[proposal.suggested_by]} suggested" if proposal.suggested_by else ""
        return f"Started {FLOW_AGENT_LABELS[proposal.flow_agent]} on {', '.join(filter(None, picks))}{suggested}."
    if answer.decision == "sign_off":
        return f"Signed off {asker}'s work."
    if answer.decision == "answer":
        assert answer.option is not None
        return (f"Answered {asker}'s question \"{written(row.summary)}\" with its suggested option, "
                f"\"{written(answer.option)}\".")
    assert build is not None
    return _approved_line(asker=asker, build=build)


def claimed_answer(*, body: PlanAnswer | QuestionAnswer | WindowAnswer) -> AutoAnswer | None:
    """The answer a plan's or a question's body marked ``by_auto`` claims to be, or None for a body Auto never
    sends: an approval with a note or with rows, a typed answer, or more than one option. ``PlanAnswer`` refuses
    an approval marked ``by_auto`` that carries rows before this reads it."""
    if isinstance(body, PlanAnswer):
        return AutoAnswer(decision="plan_accepted") if body.note is None and body.restart is None else None
    if not isinstance(body, QuestionAnswer) or len(body.answers) != 1:
        return None
    item, = body.answers
    if item.index != 0 or item.text is not None or len(item.values) != 1:
        return None
    return AutoAnswer(decision="answer", option=item.values[0])


def require_auto_answer(*, session: Session, row: AskRow, answer: AutoAnswer | None) -> None:
    """Refuse an answer the window sent marked ``by_auto`` unless ``answer`` is the one Auto gives ``row`` now,
    read in the caller's write. Raises ``AskError`` 409 ``auto_declined``, having written nothing, also when a
    setting Auto reads can't be read."""
    if answer is None or auto_answer(session=session, row=row) != answer:
        raise AskError(status_code=409, body={"reason": AUTO_DECLINED})


def require_auto_start(*, session: Session, row: AskRow, pick: FactoryStartPick) -> None:
    """Refuse a Start the window sent marked ``by_auto`` unless Auto starts ``row``'s agent now, on ``pick``.
    Raises ``AskError`` 409 ``auto_declined``, having written nothing."""
    context = _auto_item(session=session, row=row, anton_payer=read_anton_on_mindshub)
    handoff = None if row.handoff is None else Handoff.model_validate(row.handoff)
    if context is None or row.kind != "next_agent":
        raise AskError(status_code=409, body={"reason": AUTO_DECLINED})
    item, asker_on_mindshub = context
    if _start_pick(
        session=session, row=row, item=item, handoff=handoff, claude_skips_asks=claude_mindshub_skips_asks,
        write_approval=anton_write_approval, anton_payer=read_anton_on_mindshub, asker_on_mindshub=asker_on_mindshub,
    ) != pick:
        raise AskError(status_code=409, body={"reason": AUTO_DECLINED})


def _row_item(*, session: Session, row: AskRow) -> WorkItem:
    """The work item ``row`` asks on, read in the caller's transaction. Raises ``WorkItemNotFound``."""
    assert row.work_item_id is not None
    return get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)


def _append_log_line(*, session: Session, item: WorkItem, stage: FlowAgent, line: str, summary: str) -> str:
    """Record Auto's decision on an ask of ``stage`` in that stage's section of the work item's Findings."""
    return append_auto_decision(session=session, item=item, stage=stage, line=line, summary=summary, at=datetime.now(UTC))


def log_auto_answer_in_transaction(*, session: Session, row: AskRow, answer: AutoAnswer) -> str:
    """Write ``answer``, which Auto gave ``row``, into the work item's Auto decision log in the caller's write.
    Answers the log's page id, which the caller publishes once its write commits
    (``cowork.factory.library.publish_auto_log``). Raises ``AskError`` 409 ``auto_declined`` when the log takes
    no line, which fails the caller's write."""
    item = _row_item(session=session, row=row)
    stage = _asker_stage(session=session, row=row, item=item)
    asker = handoffs.stage_names(item)[stage]
    build = _approved_build(session=session, row=row) if row.kind == "plan_review" else None
    try:
        return _append_log_line(
            session=session, item=item, stage=stage,
            line=_decision_line(row=row, asker=asker, answer=answer, build=build, markdown=True),
            summary=_decision_line(row=row, asker=asker, answer=answer, build=build, markdown=False),
        )
    except LibraryError:
        # The log's file holds something a save can't replace. The log is the record of Auto's answers, so
        # with no line the answer isn't Auto's to give, and the ask waits on the user.
        raise AskError(status_code=409, body={"reason": AUTO_DECLINED}) from None


def log_auto_undelivered_in_transaction(*, session: Session, row: AskRow) -> str | None:
    """Add to the work item's Auto decision log that the answer Auto last sent ``row``'s agent did not reach it,
    in the caller's write. Answers the log's page id for the caller to publish, or None when the log takes no
    line: the line before it stands, and the ask's own record says how it closed."""
    try:
        item = _row_item(session=session, row=row)
        stage = _asker_stage(session=session, row=row, item=item)
        line = f"{handoffs.stage_names(item)[stage]} did not receive that answer."
        return _append_log_line(session=session, item=item, stage=stage, line=line, summary=line)
    except (LibraryError, WorkItemNotFound):
        return None


def _not_started_because(*, reason: str | None) -> str | None:
    """The decision log's words for ``reason``, or None for a reason it has no words for."""
    if reason in NOT_STARTED_REASONS:
        return NOT_STARTED_BECAUSE[reason]
    if reason in get_args(LaunchFailedReason):
        return _LAUNCH_FAILED_BECAUSE
    return None


def log_auto_not_started_in_transaction(*, session: Session, row: AskRow, reason: str | None) -> str | None:
    """Add to the work item's Auto decision log that the agent of ``row``'s go, which Auto recorded, did not
    start, and why, in the caller's write that opens the ask again, closes it, or records the go's failed launch.
    ``reason`` is a ``NotStartedReason`` or the launch's ``LaunchFailedReason``. A line for any other reason
    says only that the agent did not start.

    The log is append-only, so its "Started" line stays and this line follows it. A go a click recorded wrote no
    line, so it gets none here. Answers the log's page id for the caller to publish once its write commits, or
    None when there is no line to add or the log takes none: the ask's own record still says how the start
    ended. The line holds no value an agent wrote, so nothing in it goes through ``auto_log_value``."""
    proposal = proposal_of(row=row)
    if row.go_by != "auto" or proposal is None or row.work_item_id is None:
        return None
    because = _not_started_because(reason=reason)
    # The agent the "Started" line named (``_decision_line``).
    agent = FLOW_AGENT_LABELS[proposal.flow_agent]
    line = f"{agent} did not start, because {because}." if because is not None else f"{agent} did not start."
    try:
        item = _row_item(session=session, row=row)
        # No agent asks a start that the sidecar offers, so the line goes to the agent that did not start.
        stage = proposal.flow_agent if row.session_id is None else _asker_stage(session=session, row=row, item=item)
        return _append_log_line(session=session, item=item, stage=stage, line=line, summary=line)
    except (LibraryError, WorkItemNotFound):
        return None
