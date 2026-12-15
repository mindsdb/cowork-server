"""The effort and Ultracode a Claude Code writer's own plan ask shows for the build.

A writer in plan mode gets a permission dialog for every Cowork tool that isn't read only, so it can't report
a suggestion with ``step_done`` before its plan. Its plan's own last line carries the suggestion instead, in
one fixed form its skill gives it::

    Suggested for the build: effort high, Ultracode off.

The ask's stored ``plan`` is the text the person reads, so the suggestion is read from it each time the ask is
served and nothing else stores it. A plan with no such last line suggests nothing, and the card's rows then
open on what the agent's process runs at.

Approve plan may send the rows back (``PlanRestart``). Rows that differ from what the process runs at can't
reach it while it runs: Claude Code takes its effort and Ultracode when it starts. So the approval holds the
agent in plan mode (``claude_hook_decisions.HOLD_PLAN``), saves the rows as the agent's picks for its next start
(``cowork.factory.session_picks``), and the window ends the process and starts it again on the same
conversation with them.
"""

import re

from typing import Literal

from pydantic import TypeAdapter, ValidationError
from sqlmodel import Session, col, select

from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import HookMatch, PlanPicks, PlanRestart
from cowork.factory.contract import PLAN_GO_LINE, ClaudeStartEffort, HeldPlanGo
from cowork.factory.event_stream import UnknownSession
from cowork.factory.events import SessionLaunchingData
from cowork.factory.models import AskRow, FactoryHostedTab
from cowork.factory.resume_effort import running_level
from cowork.factory.schemas import SessionPicksWrite
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_picks import EffortRequired, PicksLocked, picks_take_a_save, save_picks_in_transaction
from cowork.factory.work_settings import work_settings_in_transaction

#: The 409 ``reason`` of an approval whose rows can't be saved for the agent's next start, as when the agent
#: ended or its process hasn't registered. The plan stays open, and an approval that sends no rows still works.
PLAN_RESTART_UNAVAILABLE = "plan_restart_unavailable"

_EFFORT = TypeAdapter(ClaudeStartEffort)
_SUGGESTION = re.compile(
    r"suggested for the build:\s*effort\s+(?P<effort>[a-z]+)\s*,\s*ultracode\s+(?P<ultracode>on|off)\s*\.?",
    re.IGNORECASE,
)
#: Markdown a model may wrap the line or its values in: emphasis, code marks, a quote or a list marker.
_MARKS = re.compile(r"[*_`]")
_LEAD = re.compile(r"^\s*(?:[>\-+]\s+)*")


def suggested_restart(*, picks: PlanPicks) -> PlanRestart | None:
    """The rows an approval as suggested sends: the plan's suggestion, or None when the plan suggests nothing
    or suggests what the process already runs at."""
    if picks.suggested_effort is None or picks.suggested_ultracode is None:
        return None
    if (picks.suggested_effort, picks.suggested_ultracode) == (picks.running_effort, picks.running_ultracode):
        return None
    return PlanRestart(effort=picks.suggested_effort, ultracode=picks.suggested_ultracode)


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


def plan_picks(*, session: Session, row: AskRow) -> PlanPicks | None:
    """The rows of ``row``, a Claude Code agent's own open plan ask, or None when its agent's picks take no save
    now, since an approval that changed a row would then be refused (``hold_plan_go_in_transaction``)."""
    if row.session_id is None or not picks_take_a_save(db=session, owner=row.user_id, session_id=row.session_id):
        return None
    tab = session.get(FactoryHostedTab, row.session_id)
    newest = last_launch_state_in_transaction(session=session, session_id=row.session_id)
    assert tab is not None and newest is not None
    launch, _ = newest
    try:
        running = _EFFORT.validate_python(running_level(
            db=session, tab=tab, launch_seq=tab.launch_seq if tab.launch_seq is not None else launch.seq,
        ))
    except ValidationError:
        running = None
    suggested = suggested_in_plan(plan=row.plan) if work_settings_in_transaction(session=session).suggest_picks else None
    return PlanPicks(
        running_effort=running, running_ultracode=SessionLaunchingData.model_validate(launch.data).ultracode,
        suggested_effort=suggested.effort if suggested else None,
        suggested_ultracode=suggested.ultracode if suggested else None,
    )


def hold_plan_go_in_transaction(*, session: Session, row: AskRow, restart: PlanRestart) -> None:
    """Save ``restart`` as the picks the agent's next start passes and mark ``row``, its own open plan ask, as
    held, in the write that reserves the approval. Raises ``AskError`` 409 ``plan_restart_unavailable``, having
    written nothing, when the agent's picks take no save now."""
    assert row.session_id is not None and row.hook_match is not None
    try:
        save_picks_in_transaction(db=session, owner=row.user_id, session_id=row.session_id, write=SessionPicksWrite(
            model=None, effort=restart.effort, ultracode=restart.ultracode,
        ))
    except (UnknownSession, PicksLocked, EffortRequired):
        raise AskError(status_code=409, body={"reason": PLAN_RESTART_UNAVAILABLE}) from None
    # A new value, since SQLAlchemy does not see a change made inside a JSON column's value.
    row.hook_match = HookMatch.model_validate(row.hook_match).model_copy(update={"held": True}).model_dump(mode="json")
    session.add(row)


def plan_go_held(*, row: AskRow) -> bool:
    """Whether the hook answered ``row``'s approval with the deny that holds its agent in plan mode."""
    return row.kind == "plan_review" and bool((row.hook_match or {}).get("held"))


def held_plan_go(
    *, session: Session, session_id: str, since_seq: int, go_mode: Literal["default", "acceptEdits"],
) -> HeldPlanGo | None:
    """The held approval the agent's start again carries out: its newest plan ask opened after ``since_seq``,
    the launch the start replaces, when that ask is answered with a held approval. None otherwise, so a later
    start of the same agent types no second go. ``go_mode`` is the mode Approve plan sets for this agent
    (``cowork.factory.claude_permission_asks.go_mode``)."""
    newest = session.exec(select(AskRow).where(
        AskRow.session_id == session_id, AskRow.kind == "plan_review", AskRow.opened_seq > since_seq,
        col(AskRow.hook_match).is_not(None),
    ).order_by(col(AskRow.opened_seq).desc()).limit(1)).first()
    if newest is None or newest.state != "answered" or newest.decision != "plan_accepted" or not plan_go_held(row=newest):
        return None
    return HeldPlanGo(permission_mode="default" if newest.answered_in == "auto" else go_mode, line=PLAN_GO_LINE)
