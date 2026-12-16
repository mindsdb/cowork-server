"""Auto: the asks Cowork answers for the user on a work item whose mode is Auto, and the answer it gives each.

``auto_answer`` is the whole allow-list. It answers four kinds of ask and every other ask waits on the user:

- a next-agent ask that an agent's hand-off or the sign-off before it opened: Start, on the picks the ask
  opened on, when they start Claude · MindsHub, Codex · MindsHub or Anton and the person's own picks for that
  agent run on MindsHub too, so a suggestion never moves an Auto start onto other billing. An Anton writer
  (Build, Debug or Review) starts only while Anton's write approval holds every write for the person
  (``AntonWriteApproval.holds_every_write``), as a Codex · MindsHub writer starts only while its writes ask.
  An ask opened again after a start that failed or that the person ended waits;
- Build's, Debug's and Review's own Claude Code plan, a split Build plan and a Codex · MindsHub writer's plan:
  the approval, as written, with the effort and Ultracode the plan suggested. Auto restarts an agent for its
  plan's suggestion once, and approves each later plan of that agent for the process as it runs. While an
  approval holds the agent for a start again that has not happened yet, a plan it opens waits on the user;
- Build's, Debug's and Review's Your sign-off: Sign off;
- an ``ask_user`` question that names a suggested option: that option. An Anton agent asks with Anton's own
  ``ask_user`` instead, and only its chat's answer route answers that question or an Anton approval card
  (``ask_broker.answers_in_chat``), so each waits on the user.

Each holds only while the work item is in Auto, for an ask that opened after the item's mode last changed, and
only when the agent that asks runs on MindsHub (``runs_on_mindshub``: Claude · MindsHub, Codex · MindsHub, or
Anton while the person's settings run each of its roles on MindsHub), and for a start the agent it starts too.
On the user's own Claude or ChatGPT sign-in, or Anton on their own provider key, every ask waits for the click.
A plan, a sign-off and a question are answered only for the work item's current agent
(``handoffs.current_flow_session``): an ask an earlier agent of the work item left open waits on the user.

The sidecar never sends these answers itself. The snapshot serves each open ask's answer (``OpenAsk.auto``),
the window sends it through the route a click on the card uses, marked ``by_auto``, and that route calls
``require_auto_answer``, which reads the allow-list again inside the answer's own write and refuses any other
answer. So the window's proof still gates every answer, a first Build start still makes its branch through the
window's route, and no agent's token can answer an ask.
"""

from datetime import UTC, datetime
from typing import Literal, Protocol, get_args

from pydantic import ValidationError
from sqlmodel import Session, col, select

from cowork.coding.contracts import PermissionMode
from cowork.factory import handoffs
from cowork.factory.ask_answers import AskError, PlanAnswer, QuestionAnswer, WindowAnswer, hook_plan
from cowork.factory.ask_records import AskQuestion, AutoAnswer, AutoStartHold, Handoff, HookMatch, proposal_of
from cowork.factory.contract import LaunchFailedReason, StartHarness
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.go_records import GoPick, engine_task_mode
from cowork.factory.library import LibraryError, append_auto_decision, auto_log_value
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.permission_contracts import AntonWriteApproval, engine_permission
from cowork.factory.permission_setting import claude_mindshub_skips_asks, project_permission_mode
from cowork.factory.kind_pick_contract import StartPrefill
from cowork.factory.plan_picks import (
    SuggestPicksRead, plan_go_held, plan_picks, suggested_restart, suggests_picks,
)
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.suggested_picks import runs_on_mindshub
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, WRITERS, FlowAgent, WorkItem
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.harnesses.anton_harness.settings import anton_write_approval

#: The agents whose Your sign-off Auto gives and whose own plan it approves. Start work's draft, PR review's and
#: Answer's wait on the user.
AUTO_SIGN_OFF_AGENTS: frozenset[FlowAgent] = frozenset({"build", "debug", "review"})

#: The 409 ``reason`` of an answer marked ``by_auto`` that isn't the one Auto gives the ask now.
AUTO_DECLINED = "auto_declined"

#: Why a start Auto recorded did not happen, other than a launch that failed (``contract.LaunchFailedReason``):
#: the reason its next-agent ask opened again (``ask_broker.reopen_launch_ask``), or the go check's refusal that
#: closed the ask once its work item closed (``launches.drop_closed_auto_go``). ``end_agent`` is
#: ``events.END_AGENT_REASON``, and the three ``anton_`` reasons are ``anton_launch.AntonReopenReason``.
NotStartedReason = Literal[
    "mode_changed", "permission_changed", "own_login_changed", "repositories_changed", "work_kind_changed",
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

#: The words the decision log gives each reason a start Auto recorded did not happen.
NOT_STARTED_BECAUSE: dict[NotStartedReason, str] = {
    GO_MODE_CHANGED: "the work item went back to Manual",
    "permission_changed": "its permission settings changed",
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


def _asker_launch(*, session: Session, row: AskRow) -> FactoryEventRow | None:
    """The newest launch of the agent that asks ``row``."""
    assert row.session_id is not None
    newest = last_launch_state_in_transaction(session=session, session_id=row.session_id)
    return None if newest is None else newest[0]


def _asker_on_mindshub(*, session: Session, row: AskRow) -> bool:
    """Whether the agent that asks ``row`` runs on MindsHub: by its launch's Claude path on Claude Code, and by the
    person's settings as they stand on Anton, whose every turn reads them afresh."""
    if row.harness != "claude_code":
        return runs_on_mindshub(session=session, harness=row.harness, launch_mode=None)
    launch = _asker_launch(session=session, row=row)
    return launch is not None and runs_on_mindshub(
        session=session, harness="claude_code", launch_mode=launch.data.get("launch_mode"),
    )


def _asker_is_current(*, session: Session, row: AskRow, item: WorkItem) -> bool:
    """Whether the agent that asks ``row`` is the work item's current agent: the newest start of the item's
    step, or of the asker's own part of that step when the item runs in parts, so each part's agent counts."""
    assert row.session_id is not None
    return handoffs.current_flow_session(session=session, item=item, same_part_as=row.session_id) == row.session_id


def _asker_label(*, session: Session, row: AskRow, item: WorkItem) -> str:
    """The name of the agent that asks ``row``, by its own newest launch. The work item's step names it only
    for an agent with no launch on record, since the item may have moved on to another agent by now."""
    launch = _asker_launch(session=session, row=row)
    flow_agent = launch.data.get("flow_agent") if launch is not None else None
    if flow_agent not in FLOW_AGENT_LABELS:
        assert item.flow_step is not None
        flow_agent = item.flow_step
    return FLOW_AGENT_LABELS[flow_agent]


def _start_pick(
    *, session: Session, row: AskRow, item: WorkItem, handoff: Handoff | None, claude_skips_asks: SkipsAsksRead,
    write_approval: WriteApprovalRead,
) -> FactoryStartPick | AutoStartHold | None:
    """The pick Auto starts on, a display reason for a personal kind row, or None for other holds.
    ``claude_skips_asks`` reads the hosted Claude settings of the ask's Project, and ``write_approval``
    reads Anton's write approval."""
    proposal = proposal_of(row=row)
    # An agent's own hand-off, or the sign-off before it, opened the ask. The window opens the ask of the
    # work item page's Start and of an agent that ended without a hand-off, and a send back opens a run again.
    if (handoff is None or handoff.kind != "next" or handoff.redo_of is not None or row.source != "sidecar"
            or proposal is None or proposal.proposed_by_session_id is not None):
        return None
    # A reopened start always waits for a click. A change away from MindsHub can still explain its kind row.
    if row.launch_failure_reason not in (None, GO_OWN_LOGIN_CHANGED):
        return None
    assert row.session_id is not None
    if (item.flow_step == "start_work" and proposal.flow_agent != "start_work"
            and handoffs.approved_start_draft(session=session, item=item, subject_session_id=row.session_id) is None):
        return None
    # The picks the ask would open on with no suggestion are the person's own. An agent's suggestion may change
    # the model, the effort and the harness, and never whether the next agent runs on MindsHub.
    try:
        opening = StartPrefill.model_validate(row.start_opening)
    except ValidationError:
        return None
    own = opening.prefill
    if not runs_on_mindshub(session=session, harness=own.harness, launch_mode=own.launch_mode):
        if (
            opening.prefill_source == "kind_of_work_table" and item.work_kind is not None
            and proposal.work_kind == item.work_kind
        ):
            return "kind_anton_outside_mindshub" if own.harness == "anton" else "kind_own_login"
        return None
    if (
        row.launch_failure_reason is not None or not _asker_on_mindshub(session=session, row=row)
        or proposal.harness not in _HARNESS_LABELS
        or not runs_on_mindshub(session=session, harness=proposal.harness, launch_mode=proposal.launch_mode)
    ):
        return None
    # The pick is the one the card's Start sends for the ask as it opened. Only a Codex engine pick names the
    # permission mode its card showed. An Anton card shows none and sends none.
    shown_mode = None
    if proposal.harness == "claude_code":
        # A hosted Claude setting that skips asks, or one Cowork can't read, would leave Auto's agent unwatched.
        if claude_skips_asks(project_id=row.project_id) is not False:
            return None
    elif proposal.harness == "anton" and proposal.flow_agent in WRITERS:
        # An Anton writer asks before each write only while Anton's write approval holds every write, those in
        # code its check can't read included. An agent that writes no code needs none.
        approval = write_approval()
        if approval is None or not approval.holds_every_write:
            return None
    elif proposal.harness == "codex_engine":
        try:
            project_mode = project_permission_mode(session=session, project_id=row.project_id)
        except (ValidationError, OSError):
            return None
        if project_mode is None:
            return None
        permission = engine_permission(flow_agent=proposal.flow_agent, project_mode=project_mode)
        if permission.skips_asks:
            return None
        shown_mode = permission.engine_mode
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
    return AutoAnswer(decision="sign_off")


def _held_plans(*, session: Session, row: AskRow) -> list[AskRow]:
    """The other plans of ``row``'s agent whose approval holds or held the agent for a start again."""
    others = session.exec(select(AskRow).where(
        AskRow.session_id == row.session_id, AskRow.user_id == row.user_id, AskRow.kind == "plan_review",
        AskRow.ask_id != row.ask_id, AskRow.decision == "plan_accepted",
    )).all()
    return [plan for plan in others if plan_go_held(row=plan)]


def _plan(
    *, session: Session, row: AskRow, handoff: Handoff | None, suggest_picks: SuggestPicksRead,
) -> AutoAnswer | None:
    if hook_plan(row=row):
        # The plan of Build, Debug or Review itself, not its subagent's dialog and not another agent's plan mode.
        launch = _asker_launch(session=session, row=row)
        if (launch is None or launch.data.get("flow_agent") not in AUTO_SIGN_OFF_AGENTS
                or HookMatch.model_validate(row.hook_match or {}).agent):
            return None
        held = _held_plans(session=session, row=row)
        # A plan opened since this launch holds the agent for a start again that has not happened: a start
        # again records a newer launch. The agent was told to wait, so a plan it opens meanwhile is the
        # user's, or an approval here would send it on to Code in the process the restart was to replace.
        if any(plan.opened_seq > launch.seq for plan in held):
            return None
        suggest = suggest_picks(session=session)
        # The setting decides whether the plan's suggestion restarts the agent, so a plan whose setting can't be
        # read waits on the user.
        if suggest is None:
            return None
        picks = plan_picks(session=session, row=row, suggest=suggest)
        restart = suggested_restart(picks=picks) if picks is not None else None
        # One restart per agent: a plan that names another effort each time would otherwise restart it without end.
        if restart is not None and held:
            restart = None
        return AutoAnswer(decision="plan_accepted", restart=restart)
    if handoff is None or handoff.kind != "plan" or row.source != "sidecar":
        return None
    if row.harness == "codex_engine":
        # The engine's task runs in the mode its go picked once the plan is approved, and only Ask for
        # approval still sends each of its writes to the Inbox.
        go = session.exec(select(AskRow).where(AskRow.launch_session_id == row.session_id)).first()
        if go is None or go.go_pick is None:
            return None
        if engine_task_mode(pick=GoPick.model_validate(go.go_pick)) != PermissionMode.supervised:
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


def _auto_item(*, session: Session, row: AskRow) -> WorkItem | None:
    """The work item of an open ask created while the item was in Auto, or None."""
    if (row.state != "open" or row.sent_at is not None or row.work_item_id is None or row.session_id is None
            or row.secret or row.page_id is not None or "inbox" not in row.answerable_in):
        return None
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)
    except WorkItemNotFound:
        return None
    if item.mode != "auto" or item.state != "in_progress" or item.project_id != row.project_id:
        return None
    # An ask that was open when the user switched to Auto keeps waiting on them.
    if row.opened_seq <= _mode_set_at(session=session, item=item):
        return None
    return item


def auto_offer(
    *, session: Session, row: AskRow, claude_skips_asks: SkipsAsksRead = claude_mindshub_skips_asks,
    suggest_picks: SuggestPicksRead = suggests_picks, write_approval: WriteApprovalRead = anton_write_approval,
) -> AutoAnswer | AutoStartHold | None:
    """The answer Auto gives the ask, or the display reason for a start held by its kind row.
    ``claude_skips_asks`` reads a Project's hosted Claude settings: the file itself for an answer's
    write, and a snapshot's one read of it, which the card's own mark of those settings shows too.
    ``write_approval`` reads Anton's write approval the same two ways, for the card's ``anton_write_approval``.
    ``suggest_picks`` reads the person's "Suggest each agent's picks": the setting itself for an answer's write,
    where a read that fails raises, and a snapshot's one read of it, which answers None when it fails."""
    item = _auto_item(session=session, row=row)
    if item is None:
        return None
    handoff = None if row.handoff is None else Handoff.model_validate(row.handoff)
    if row.kind == "next_agent":
        pick = _start_pick(session=session, row=row, item=item, handoff=handoff, claude_skips_asks=claude_skips_asks,
                           write_approval=write_approval)
        return AutoAnswer(decision="start") if isinstance(pick, FactoryStartPick) else pick
    # An ask an earlier agent of the work item left open is not the current agent's, so it waits on the user.
    if not _asker_on_mindshub(session=session, row=row) or not _asker_is_current(session=session, row=row, item=item):
        return None
    if row.kind == "sign_off":
        return _sign_off(row=row, handoff=handoff)
    if row.kind == "plan_review":
        return _plan(session=session, row=row, handoff=handoff, suggest_picks=suggest_picks)
    if row.kind == "question":
        return _question(row=row)
    return None


def auto_answer(*, session: Session, row: AskRow) -> AutoAnswer | None:
    """The answer Auto may send through the window for this ask."""
    offer = auto_offer(session=session, row=row)
    return offer if isinstance(offer, AutoAnswer) else None


def _decision_line(*, row: AskRow, asker: str, answer: AutoAnswer, markdown: bool) -> str:
    """One line of a work item's Auto decision log for ``answer`` to ``row``, which the agent named ``asker``
    asks. With ``markdown`` it is the line on the log's page, and without, the same line as the text of the
    page version's summary. Each thing an agent or the user wrote goes in through ``auto_log_value``."""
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
    if answer.restart is not None:
        ultracode = "on" if answer.restart.ultracode else "off"
        return f"Approved {asker}'s plan, for a build at {answer.restart.effort} effort with Ultracode {ultracode}."
    return f"Approved {asker}'s plan as written."


def claimed_answer(*, body: PlanAnswer | QuestionAnswer | WindowAnswer) -> AutoAnswer | None:
    """The answer a plan's or a question's body marked ``by_auto`` claims to be, or None for a body Auto never
    sends: an approval with a note, a typed answer, or more than one option."""
    if isinstance(body, PlanAnswer):
        return AutoAnswer(decision="plan_accepted", restart=body.restart) if body.note is None else None
    if not isinstance(body, QuestionAnswer) or len(body.answers) != 1:
        return None
    item, = body.answers
    if item.index != 0 or item.text is not None or len(item.values) != 1:
        return None
    return AutoAnswer(decision="answer", option=item.values[0])


def require_auto_answer(*, session: Session, row: AskRow, answer: AutoAnswer | None) -> None:
    """Refuse an answer the window sent marked ``by_auto`` unless ``answer`` is the one Auto gives ``row`` now,
    read in the caller's write. Raises ``AskError`` 409 ``auto_declined``, having written nothing."""
    if answer is None or auto_answer(session=session, row=row) != answer:
        raise AskError(status_code=409, body={"reason": AUTO_DECLINED})


def require_auto_start(*, session: Session, row: AskRow, pick: FactoryStartPick) -> None:
    """Refuse a Start the window sent marked ``by_auto`` unless Auto starts ``row``'s agent now, on ``pick``.
    Raises ``AskError`` 409 ``auto_declined``, having written nothing."""
    item = _auto_item(session=session, row=row)
    handoff = None if row.handoff is None else Handoff.model_validate(row.handoff)
    if item is None or row.kind != "next_agent" or _start_pick(
        session=session, row=row, item=item, handoff=handoff, claude_skips_asks=claude_mindshub_skips_asks,
        write_approval=anton_write_approval,
    ) != pick:
        raise AskError(status_code=409, body={"reason": AUTO_DECLINED})


def log_auto_answer_in_transaction(*, session: Session, row: AskRow, answer: AutoAnswer) -> str:
    """Write ``answer``, which Auto gave ``row``, into the work item's Auto decision log in the caller's write.
    Answers the log's page id, which the caller publishes once its write commits
    (``cowork.factory.library.publish_auto_log``). Raises ``AskError`` 409 ``auto_declined`` when the log takes
    no line, which fails the caller's write."""
    assert row.work_item_id is not None
    item = get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)
    asker = _asker_label(session=session, row=row, item=item)
    try:
        return append_auto_decision(
            session=session, owner_user_id=item.owner_user_id, project_id=item.project_id, work_item_id=item.id,
            title=f"Auto decision log: {item.title}",
            line=_decision_line(row=row, asker=asker, answer=answer, markdown=True),
            summary=_decision_line(row=row, asker=asker, answer=answer, markdown=False), at=datetime.now(UTC),
        )
    except LibraryError:
        # The log's file holds something a save can't replace. The log is the record of Auto's answers, so
        # with no line the answer isn't Auto's to give, and the ask waits on the user.
        raise AskError(status_code=409, body={"reason": AUTO_DECLINED}) from None


def log_auto_undelivered_in_transaction(*, session: Session, row: AskRow) -> str | None:
    """Add to the work item's Auto decision log that the answer Auto last sent ``row``'s agent did not reach it,
    in the caller's write. Answers the log's page id for the caller to publish, or None when the log takes no
    line: the line before it stands, and the ask's own record says how it closed."""
    assert row.work_item_id is not None
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)
        line = f"{_asker_label(session=session, row=row, item=item)} did not receive that answer."
        return append_auto_decision(
            session=session, owner_user_id=item.owner_user_id, project_id=item.project_id, work_item_id=item.id,
            title=f"Auto decision log: {item.title}", line=line, summary=line, at=datetime.now(UTC),
        )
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
        item = get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)
        return append_auto_decision(
            session=session, owner_user_id=item.owner_user_id, project_id=item.project_id, work_item_id=item.id,
            title=f"Auto decision log: {item.title}", line=line, summary=line, at=datetime.now(UTC),
        )
    except (LibraryError, WorkItemNotFound):
        return None
