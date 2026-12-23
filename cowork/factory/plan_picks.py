"""The effort and Ultracode a Claude Code writer's own plan ask shows for the build.

A writer is an agent whose plan goes on to a build step: Build, Debug or Review (``handoffs.WRITER_PLANS``). Any
other agent in plan mode, as the Plan agent under a person's own plan default, shows no rows and takes no restart
(``plan_writer_launch``).

A writer in plan mode gets a permission dialog for every Cowork tool that isn't read only, so it can't report
a suggestion with ``step_done`` before its plan. Its plan's own last line carries the suggestion instead, in
one fixed form its skill gives it::

    Suggested for the build: effort high, Ultracode off.

The ask's stored ``plan`` is the text the person reads, so the suggestion is read from it each time the ask is
served and nothing else stores it. A plan with no such last line suggests nothing, and the card's rows then
open on what the agent's process runs at.

Approve plan may send the rows back (``PlanRestart``). Rows that differ from what the process runs at can't
reach it while it runs: Claude Code takes its effort and Ultracode when it starts. So the approval marks the ask
held and keeps the rows on it (``hold_plan_go_in_transaction``), and the hook allows the plan as for any approval.
The call's PostToolUse then answers a stop (``claude_hook_decisions.restart_stop``): Claude Code shows the restart
under "PostToolUse:ExitPlanMode hook stopped Claude" and does no work. That report also finishes the ask as
answered (``claude_permission_asks``), and the same write saves the rows as the agent's picks for its next start
(``cowork.factory.session_picks``). The window then ends the idle process and starts it again on the same
conversation with them, and types the go's line, which names the writer's own build step, or a stop its skill
declares before that step while no person has answered it (``engine_plan_go.build_line``). An approval that never
reaches the agent is discarded with its rows, and the agent's picks stay as they were. Rows equal to what the
process runs at restart nothing, so the approval is a plain one.

The held approval's go belongs to the plan ask and not to a launch (``held_approvals_in_transaction``). Every
start of the agent on the plan's conversation carries it (``held_plan_go``) until a prompt starts a turn in a
launch recorded after the ask opened, so a start again that failed, or whose process ended before the go's
line was typed, leaves the go for the next start. Only a click's approval sends rows: Auto approves a plan as
shown (``cowork.factory.auto_mode``), so it never holds an agent.
"""

import logging
import re

from collections.abc import Collection

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import aliased
from sqlmodel import Session, col, select

from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import HookMatch, PlanPicks, PlanRestart
from cowork.factory.contract import ClaudeStartEffort, GoMode, HeldPlanGo
from cowork.factory.engine_plan_go import build_line, owed_before_build
from cowork.factory.event_stream import UnknownSession
from cowork.factory.events import SessionLaunchingData
from cowork.factory.handoffs import WRITER_PLANS
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab
from cowork.factory.resume_effort import running_level
from cowork.factory.schemas import SessionPicksWrite
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_picks import EffortRequired, PicksLocked, picks_take_a_save, save_picks_in_transaction
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.work_settings import work_settings_in_transaction
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)

#: The 409 ``reason`` of an approval whose rows can't be saved for the agent's next start, as when the agent
#: ended or its process hasn't registered, or whose agent has no build step to restart for (``plan_writer_launch``).
#: The plan stays open, and an approval that sends no rows still works.
PLAN_RESTART_UNAVAILABLE = "plan_restart_unavailable"

_EFFORT = TypeAdapter(ClaudeStartEffort)
_SUGGESTION = re.compile(
    r"suggested for the build:\s*effort\s+(?P<effort>[a-z]+)\s*,\s*ultracode\s+(?P<ultracode>on|off)\s*\.?",
    re.IGNORECASE,
)
#: Markdown a model may wrap the line or its values in: emphasis, code marks, a quote or a list marker.
_MARKS = re.compile(r"[*_`]")
_LEAD = re.compile(r"^\s*(?:[>\-+]\s+)*")


def suggested_in_plan(*, plan: str | None) -> PlanRestart | None:
    """The suggestion ``plan``'s last line makes, or None when that line isn't the suggestion in full."""
    lines = [line for line in (plan or "").splitlines() if line.strip()]
    if not lines:
        return None
    last = _MARKS.sub("", _LEAD.sub("", lines[-1])).strip()
    found = _SUGGESTION.fullmatch(last)
    if found is None:
        return None
    try:
        effort = _EFFORT.validate_python(found["effort"].lower())
    except ValidationError:
        return None
    return PlanRestart(effort=effort, ultracode=found["ultracode"].lower() == "on")


def suggests_picks(*, session: Session) -> bool | None:
    """The person's setting, or None when it can't be read. The plan's card then shows no suggestion. It logs
    the failure. The read has a savepoint of its own, since PostgreSQL refuses every later statement of a
    transaction in which one failed."""
    try:
        with session.begin_nested():
            return work_settings_in_transaction(session=session).suggest_picks
    except (ValidationError, SQLAlchemyError) as error:
        logger.warning(
            "The person's Factory work settings can't be read, so the open plans show no suggestion",
            extra={"error_type": type(error).__name__},
        )
        return None


def plan_writer_launch(*, session: Session, row: AskRow) -> FactoryEventRow | None:
    """The newest launch of ``row``'s agent when that agent is a writer, whose plan goes on to a build step
    (``handoffs.WRITER_PLANS``), or None. The Plan agent, PR review, Answer and a coordinator can enter plan mode too,
    as under a person's own plan default, and their plan has no build to restart for. A launch whose data doesn't
    read whole names no writer."""
    if row.session_id is None:
        return None
    newest = last_launch_state_in_transaction(session=session, session_id=row.session_id)
    if newest is None:
        return None
    launch, _ = newest
    try:
        flow_agent = SessionLaunchingData.model_validate(launch.data).flow_agent
    except ValidationError:
        return None
    return launch if flow_agent in WRITER_PLANS else None


def plan_picks(*, session: Session, row: AskRow, suggest: bool) -> PlanPicks | None:
    """The rows of ``row``, a Claude Code writer's own open plan ask, or None for another agent's plan
    (``plan_writer_launch``) and when the writer's picks take no save now, since an approval that changed a row
    would then be refused (``hold_plan_go_in_transaction``). ``suggest`` is the person's "Suggest each agent's
    picks": with it off, the rows show no suggestion."""
    launch = plan_writer_launch(session=session, row=row)
    if launch is None or row.session_id is None or not picks_take_a_save(
        db=session, owner=row.user_id, session_id=row.session_id,
    ):
        return None
    tab = session.get(FactoryHostedTab, row.session_id)
    assert tab is not None
    try:
        running = _EFFORT.validate_python(running_level(
            db=session, tab=tab, launch_seq=tab.launch_seq if tab.launch_seq is not None else launch.seq,
        ))
    except ValidationError:
        running = None
    suggested = suggested_in_plan(plan=row.plan) if suggest else None
    return PlanPicks(
        running_effort=running, running_ultracode=SessionLaunchingData.model_validate(launch.data).ultracode,
        suggested_effort=suggested.effort if suggested else None,
        suggested_ultracode=suggested.ultracode if suggested else None,
    )


def hold_plan_go_in_transaction(*, session: Session, row: AskRow, restart: PlanRestart, note: str | None) -> None:
    """Mark ``row``, the agent's own open plan ask, as held, in the write that reserves the approval. The mark
    keeps ``restart``, the rows the approval asked for, and the approval's ``note``, which the start again
    carries. The agent's picks stay as they are until the ask finishes as answered
    (``save_held_picks_in_transaction``), so an approval that never reaches the agent changes none. Rows equal to
    the effort and Ultracode the process runs at (``plan_picks``) restart nothing: the ask stays unmarked, so its
    PostToolUse gets no stop and the approval goes on as a plain one. The hook's allow is the same either way
    (``claude_hook_decisions.plan_decision``). Raises ``AskError`` 409 ``plan_restart_unavailable``, having
    written nothing, when the agent is no writer (``plan_writer_launch``) or its picks take no save now."""
    assert row.session_id is not None and row.hook_match is not None
    # ``plan_picks`` answers None for an agent that is no writer and for picks that take no save now.
    running = plan_picks(session=session, row=row, suggest=False)
    if running is None:
        raise AskError(status_code=409, body={"reason": PLAN_RESTART_UNAVAILABLE})
    if (running.running_effort, running.running_ultracode) == (restart.effort, restart.ultracode):
        return
    # A new value, since SQLAlchemy does not see a change made inside a JSON column's value.
    row.hook_match = HookMatch.model_validate(row.hook_match).model_copy(
        update={"held": True, "held_note": note, "held_restart": restart},
    ).model_dump(mode="json")
    session.add(row)


def save_held_picks_in_transaction(*, session: Session, row: AskRow) -> None:
    """Save the rows of ``row``'s held approval as the picks its agent's next start passes, in the write that
    finishes the ask as answered: the agent has the approval now, so the window starts it again with them.

    The answer checked that the picks take a save (``hold_plan_go_in_transaction``). An agent whose picks take
    none by now, as after it ended in between, keeps its picks, and its start again goes on to its build step
    (``engine_plan_go.build_line``) with them."""
    mark = HookMatch.model_validate(row.hook_match)
    if row.session_id is None or not mark.held or mark.held_restart is None:
        return
    try:
        save_picks_in_transaction(db=session, owner=row.user_id, session_id=row.session_id, write=SessionPicksWrite(
            model=None, effort=mark.held_restart.effort, ultracode=mark.held_restart.ultracode,
        ))
    except (UnknownSession, PicksLocked, EffortRequired) as refused:
        logger.warning("Could not save a held plan approval's picks", extra={
            "event": "operation_failed", "operation": "save_held_picks", "session_id": row.session_id,
            "refusal": type(refused).__name__,
        })


def plan_go_held(*, row: AskRow) -> bool:
    """Whether ``row``'s approval changed its Effort or Ultracode row, so its call's PostToolUse stops the agent
    and the window starts its process again (``hold_plan_go_in_transaction``)."""
    return row.kind == "plan_review" and row.hook_match is not None and HookMatch.model_validate(row.hook_match).held


def approval_restarts(*, db_uri: str, ask_id: str) -> bool:
    """Whether the approval the answer route just sent to ``ask_id`` restarts its agent (``plan_go_held``): rows
    equal to what the process runs at restart nothing (``hold_plan_go_in_transaction``)."""
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
    return row is not None and plan_go_held(row=row)


def held_approvals_in_transaction(*, session: Session, session_ids: Collection[str]) -> dict[str, AskRow]:
    """The held approval each agent's next start carries out, by session id, read in one query in the caller's
    transaction.

    An agent has one while the newest plan ask it opened itself closed as answered with a held approval, and no
    turn of the agent has started in a launch recorded after that ask opened. The first prompt in such a launch
    takes the go away, whether it is the go's typed line or the user's own: the agent has gone on. A message
    from another Claude Code session takes no go away, though it opens a turn. A launch that failed, or whose
    process ended before any prompt, leaves the go for the next start. An agent has none while that ask is still
    open, when the hold was discarded or the terminal's answer won, and once the agent opened another plan.

    The relaunch's go (``held_plan_go``) and the snapshot's ``plan_restart`` (``launch_restart``) both read
    this, so a row names a restart only when a relaunch of the agent has a go to answer."""
    if not session_ids:
        return {}
    ranked = select(AskRow.ask_id, func.row_number().over(
        partition_by=AskRow.session_id, order_by=col(AskRow.opened_seq).desc(),
    ).label("newest")).where(
        col(AskRow.session_id).in_(session_ids), AskRow.kind == "plan_review",
        col(AskRow.hook_match).is_not(None),
    ).subquery()
    # A hook of an older launch is refused once a newer launch is recorded (``claude_hook_adapter``), so a turn
    # that started after a later launch's record is a turn of that launch or of one after it.
    launch, turn = aliased(FactoryEventRow), aliased(FactoryEventRow)
    went_on = select(turn.seq).where(
        launch.session_id == AskRow.session_id, launch.kind == "session.launching", launch.seq > AskRow.opened_seq,
        turn.session_id == AskRow.session_id, turn.kind == "turn.started", turn.seq > launch.seq,
        col(turn.data)["opened_by"].as_string().is_distinct_from("peer_message"),
    ).exists()
    newest = session.exec(
        select(AskRow, went_on).join(ranked, ranked.c.ask_id == AskRow.ask_id).where(ranked.c.newest == 1),
    ).all()
    return {
        row.session_id: row for row, has_gone_on in newest
        if row.session_id is not None and not has_gone_on
        and row.state == "answered" and row.decision == "plan_accepted" and plan_go_held(row=row)
    }


def launch_restart(*, session: Session, held: AskRow | None, launch_seq: int | None) -> PlanRestart | None:
    """The rows of ``held``, an agent's held approval, when it holds the process of the launch ``launch_seq``
    names, read in the caller's transaction, or None: the agent opened that plan since the launch, so its process
    is the one the approval's PostToolUse stopped, and the window ends it and starts the agent again with them. A
    held approval that a later launch has yet to carry out holds no process, so the window ends none for it, and
    the agent's next start carries it. Neither does one of an agent whose launch closed, as after End agent or its
    process's own exit: no process is left to end, and the agent's next start carries the go. A quit leaves the
    launch open."""
    if held is None or held.session_id is None or launch_seq is None or held.opened_seq <= launch_seq:
        return None
    newest = last_launch_state_in_transaction(session=session, session_id=held.session_id)
    if newest is None or newest[0].seq != launch_seq or not newest[1]:
        return None
    return HookMatch.model_validate(held.hook_match).held_restart


def held_plan_go(
    *, session: Session, session_id: str, conversation: str | None, flow_agent: FlowAgent, go_mode: GoMode,
) -> HeldPlanGo | None:
    """The held approval a start of the agent carries out, with the note the user wrote on it, or None
    (``held_approvals_in_transaction``). Every start carries it until a turn starts in a launch after the
    plan's, so a start types no second go once one was typed.

    ``conversation`` is the digest of the conversation the start resumes, as an ask's mark keeps it
    (``claude_permission_asks.id_digest``). The go's line goes only into the conversation that holds the plan,
    so a start that resumes another one carries none. ``flow_agent`` is the agent's own, whose build step the
    line names, or a stop its skill still owes before that step (``engine_plan_go.owed_before_build``).
    ``go_mode`` is the mode Approve plan sets for this agent (``cowork.factory.claude_permission_asks.go_mode``)."""
    held = _held_writer_approval(
        session=session, session_id=session_id, conversation=conversation, flow_agent=flow_agent,
    )
    if held is None:
        return None
    return HeldPlanGo(
        permission_mode=go_mode,
        line=build_line(flow_agent, owed=owed_before_build(db=session, plan=held, flow_agent=flow_agent)),
        note=HookMatch.model_validate(held.hook_match).held_note,
    )


def _held_writer_approval(
    *, session: Session, session_id: str, conversation: str | None, flow_agent: FlowAgent,
) -> AskRow | None:
    """The held approval of a writer's plan that a start resuming ``conversation`` carries out, or None."""
    held = held_approvals_in_transaction(session=session, session_ids=[session_id]).get(session_id)
    if held is None or HookMatch.model_validate(held.hook_match).conversation != conversation:
        return None
    # An approval held before only a writer's plan took one names no build step to go on to.
    return held if flow_agent in WRITER_PLANS else None
