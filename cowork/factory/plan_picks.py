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
agent in plan mode (``claude_hook_decisions.HOLD_PLAN``) and keeps the rows on the ask. Once the agent has the
approval, the ask finishes as answered and the same write saves the rows as the agent's picks for its next start
(``cowork.factory.session_picks``). The window then ends the process and starts it again on the same
conversation with them. An approval that never reaches the agent is discarded with its rows, and the agent's
picks stay as they were.

The held approval's go belongs to the plan ask and not to a launch (``held_approvals_in_transaction``). Every
start of the agent on the plan's conversation carries it (``held_plan_go``) until a prompt starts a turn in a
launch recorded after the ask opened, so a start again that failed, or whose process ended before the go's
line was typed, leaves the go for the next start.
"""

import logging
import re

from collections.abc import Collection
from typing import Literal, Protocol

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import func
from sqlalchemy.orm import aliased
from sqlmodel import Session, col, select

from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import HookMatch, PlanPicks, PlanRestart
from cowork.factory.contract import PLAN_GO_LINE, ClaudeStartEffort, HeldPlanGo
from cowork.factory.event_stream import UnknownSession
from cowork.factory.events import SessionLaunchingData
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab
from cowork.factory.resume_effort import running_level
from cowork.factory.schemas import SessionPicksWrite
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.session_picks import EffortRequired, PicksLocked, picks_take_a_save, save_picks_in_transaction
from cowork.factory.work_settings import work_settings_in_transaction

logger = logging.getLogger(__name__)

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


class SuggestPicksRead(Protocol):
    """A read of the person's "Suggest each agent's picks" in the caller's transaction, as ``suggests_picks``
    answers it, or None when the setting can't be read."""

    def __call__(self, *, session: Session) -> bool | None: ...


def suggests_picks(*, session: Session) -> bool:
    """The person's "Suggest each agent's picks", read in the caller's transaction. A read that fails raises."""
    return work_settings_in_transaction(session=session).suggest_picks


def plan_picks(*, session: Session, row: AskRow, suggest: bool) -> PlanPicks | None:
    """The rows of ``row``, a Claude Code agent's own open plan ask, or None when its agent's picks take no save
    now, since an approval that changed a row would then be refused (``hold_plan_go_in_transaction``).
    ``suggest`` is the person's "Suggest each agent's picks": with it off, the rows show no suggestion."""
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
    (``save_held_picks_in_transaction``), so an approval that never reaches the agent changes none. Raises
    ``AskError`` 409 ``plan_restart_unavailable``, having written nothing, when the agent's picks take no save
    now."""
    assert row.session_id is not None and row.hook_match is not None
    if not picks_take_a_save(db=session, owner=row.user_id, session_id=row.session_id):
        raise AskError(status_code=409, body={"reason": PLAN_RESTART_UNAVAILABLE})
    # A new value, since SQLAlchemy does not see a change made inside a JSON column's value.
    row.hook_match = HookMatch.model_validate(row.hook_match).model_copy(
        update={"held": True, "held_note": note, "held_restart": restart},
    ).model_dump(mode="json")
    session.add(row)


def save_held_picks_in_transaction(*, session: Session, row: AskRow) -> None:
    """Save the rows of ``row``'s held approval as the picks its agent's next start passes, in the write that
    finishes the ask as answered: the agent has the approval now, so the window starts it again with them.

    The answer checked that the picks take a save (``hold_plan_go_in_transaction``). An agent whose picks take
    none by now, as after it ended in between, keeps its picks, and its start again goes on to Code with them."""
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
    """Whether the hook answered ``row``'s approval with the deny that holds its agent in plan mode."""
    return row.kind == "plan_review" and bool((row.hook_match or {}).get("held"))


def held_approvals_in_transaction(*, session: Session, session_ids: Collection[str]) -> dict[str, AskRow]:
    """The held approval each agent's next start carries out, by session id, read in one query in the caller's
    transaction.

    An agent has one while the newest plan ask it opened itself closed as answered with a held approval, and no
    turn of the agent has started in a launch recorded after that ask opened. The first prompt in such a launch
    takes the go away, whether it is the go's typed line or the user's own: the agent has gone on. A launch
    that failed, or whose process ended before any prompt, leaves the go for the next start. An agent has none
    while that ask is still open, when the hold was discarded or the terminal's answer won, and once the agent
    opened another plan.

    The relaunch's go (``held_plan_go``) and the snapshot's ``plan_go_held`` (``holds_launch``) both read
    this, so a row says true only when a relaunch of the agent has a go to answer."""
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
    ).exists()
    newest = session.exec(
        select(AskRow, went_on).join(ranked, ranked.c.ask_id == AskRow.ask_id).where(ranked.c.newest == 1),
    ).all()
    return {
        row.session_id: row for row, has_gone_on in newest
        if row.session_id is not None and not has_gone_on
        and row.state == "answered" and row.decision == "plan_accepted" and plan_go_held(row=row)
    }


def holds_launch(*, held: AskRow | None, launch_seq: int | None) -> bool:
    """Whether ``held``, an agent's held approval, holds the process of the launch ``launch_seq`` names: the
    agent opened that plan since the launch, so its process is the one the approval told to wait, and the
    window ends it and starts the agent again. A held approval that a later launch has yet to carry out holds
    no process, so the window ends none for it, and the agent's next start carries it."""
    return held is not None and launch_seq is not None and held.opened_seq > launch_seq


def held_plan_go(
    *, session: Session, session_id: str, conversation: str | None, go_mode: Literal["default", "acceptEdits"],
) -> HeldPlanGo | None:
    """The held approval a start of the agent carries out, with the note the user wrote on it, or None
    (``held_approvals_in_transaction``). Every start carries it until a turn starts in a launch after the
    plan's, so a start types no second go once one was typed.

    ``conversation`` is the digest of the conversation the start resumes, as an ask's mark keeps it
    (``claude_permission_asks.id_digest``). The go's line goes only into the conversation that holds the plan,
    so a start that resumes another one carries none. ``go_mode`` is the mode Approve plan sets for this agent
    (``cowork.factory.claude_permission_asks.go_mode``)."""
    held = held_approvals_in_transaction(session=session, session_ids=[session_id]).get(session_id)
    if held is None:
        return None
    mark = HookMatch.model_validate(held.hook_match)
    if mark.conversation != conversation:
        return None
    return HeldPlanGo(
        permission_mode="default" if held.answered_in == "auto" else go_mode, line=PLAN_GO_LINE, note=mark.held_note,
    )
