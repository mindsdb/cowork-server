"""The sidecar's own turn ends: a drained turn that Claude Code never ran, and
a turn whose prompt the user's key put back in Claude Code's input.

The sidecar reads a writer ``working`` while a drained turn runs, and while
an orphan waits for the Stop hooks before it to return (``tray_turns``). It
sees no turn of Claude Code's own, so a drained turn that never ran, or that
ended with no hook, reads working until the writer's next turn end, and a
send to it answers ``working``: desktop main types at the next step of a
turn that doesn't run, and the prompt never drains.

Two positive idle signs end such a turn as a phantom, each drained turn or
orphan that no hook of its own confirmed and that opened more than
``TRAY_DRAIN_MARGIN_SECONDS`` before the sign: a ``turn.ended`` of source
``sidecar`` with ``phantom``. One is desktop main's read of the writer's
screen just before it asks for a send (``TraySendRequest.screen``), when it
reads ``idle`` for the writer the sidecar resolves for the page. A read of
another session's tab ends nothing. The other is the agent list's second
idle row in a row with no hook since the first or for ``ESC_QUIET``, when
the list ends the writer's turn (``claude_agent_view``). Its own hooks
confirm a drained turn when one carries a ``prompt_id`` that no hook of the
launch carried by the time it opened, as its tool steps and the prompts
queued under it carry. A screen that reads ``working`` or can't tell ends
nothing, and neither does a turn a prompt hook opened.

Every later read sees the phantom end as a turn end: ``tray_turns`` ends the
phantom turns at it and drains the prompts queued under them there, so their
sends are read at it (``read_drained_sends``) and the tray's queued flags and
take-backs place them by it, and the writer's projection reads idle. A
StopFailure that drained the phantom's queue was stored ``historical`` while
the phantom ran, so the phantom end names it (``hidden``), and the
projection shows that failure or limit then.

A take-back whose screen showed that the key put Cowork's prompt back in
the input ends that prompt's turn with ``restored``, when the turn has no
end and the main agent took no tool step since its prompt, since Claude Code
runs nothing then. With ``TrayDelivery.evidence`` ``fresh``, nothing of the
turn showed at the key, and the turn must also run alone. With ``restored``,
the input box held Cowork's message again, key or no key, as when the user's
UserPromptSubmit hook blocks the prompt. That covers an Esc while a
UserPromptSubmit hook still ran, which fires no Interrupt, an Up on a queue
the sidecar already read as drained, and a Claude Code that has no Interrupt
hook. When the take-back's report lands before the prompt's hook, which
started before the key, the prompt's own join ends its turn as it lands
(``tray_joins``).
"""

from datetime import UTC, datetime, timedelta

from sqlmodel import Session, select

from cowork.factory.contract import TRAY_DRAIN_MARGIN_SECONDS
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import TurnEnded, TurnEndedData, TurnStarted
from cowork.factory.models import FactoryEventRow
from cowork.factory.tray_turns import UNSTORED_SEQ, LaunchTurns, Place

_MARGIN = timedelta(seconds=TRAY_DRAIN_MARGIN_SECONDS)


def _sidecar_end(*, session: Session, launch: FactoryEventRow, at: datetime, data: TurnEndedData) -> None:
    append_in_transaction(session=session, event=TurnEnded(
        user_id=launch.user_id, project_id=launch.project_id, session_id=launch.session_id,
        work_item_id=launch.work_item_id, harness=launch.harness, source="sidecar", at=at, data=data,
    ))


def end_phantom_turn(*, session: Session, launch: FactoryEventRow, at: datetime | None = None) -> bool:
    """End as a phantom the writer's drained turn or orphan of ``launch``
    that runs at ``at`` (now by default) with no hook of its own, at a
    positive idle sign. Whether it ended one."""
    at = at or datetime.now(UTC)
    phantom = LaunchTurns(session=session, launch=launch).phantom(place=Place(at=at, seq=UNSTORED_SEQ), margin=_MARGIN)
    if phantom is None:
        return False
    hidden = None
    if phantom.drained_by is not None:
        drained_by = session.exec(select(FactoryEventRow.kind).where(FactoryEventRow.seq == phantom.drained_by.seq)).first()
        hidden = drained_by if drained_by in ("failed", "limit.reached") else None
    _sidecar_end(session=session, launch=launch, at=at, data=TurnEndedData(
        turn_index=phantom.turn_index, reason="unknown", phantom=True, hidden=hidden,
    ))
    return True


def end_restored_turn(
    *, session: Session, launch: FactoryEventRow, turn_index: int, prompt: Place, at: datetime, alone: bool,
    queued_only: bool = False,
) -> bool:
    """End ``turn_index``, whose prompt at ``prompt`` the user's key at
    ``at`` put back in the input, when it has no end and no main-agent tool
    step since its prompt, and with ``alone`` runs alone
    (``LaunchTurns.fresh_end``). Without ``alone``, the input box held the
    prompt again, or with ``queued_only`` the user's Up took it back out of
    the queue, so one still waiting in a queue never drains: its end is
    ``historical``, since the turn it queued under runs on. ``queued_only``
    ends nothing else. Whether it ended it."""
    turns = LaunchTurns(session=session, launch=launch)
    if (queued_only or not alone) and turns.waits_in_queue(turn_index=turn_index):
        _sidecar_end(session=session, launch=launch, at=max(at, prompt.at), data=TurnEndedData(
            turn_index=turn_index, reason="unknown", restored=True, historical=True,
        ))
        return True
    if queued_only or not turns.fresh_end(turn_index=turn_index, prompt=prompt, alone=alone):
        return False
    end_at = max(at, prompt.at)
    # A turn that runs on beside it keeps the writer working.
    historical = turns.runs_beside(turn_index=turn_index, place=Place(at=end_at, seq=UNSTORED_SEQ))
    _sidecar_end(session=session, launch=launch, at=end_at, data=TurnEndedData(
        turn_index=turn_index, reason="unknown", restored=True, historical=historical,
    ))
    return True


def restored_prompt_end(*, prompt: TurnStarted, at: datetime, historical: bool = False) -> TurnEnded:
    """The restored end of the turn ``prompt`` opens, which isn't stored yet:
    a take-back key or a restore at ``at``, after the prompt's hook started,
    put the prompt back in the input before its hook reached the sidecar. It
    is stored right after ``prompt``. ``historical`` when Claude Code queued
    the prompt under a turn that runs on, so the end settles nothing."""
    assert prompt.at is not None
    return TurnEnded(
        user_id=prompt.user_id, project_id=prompt.project_id, session_id=prompt.session_id,
        work_item_id=prompt.work_item_id, harness=prompt.harness, source="sidecar", at=max(at, prompt.at),
        data=TurnEndedData(turn_index=prompt.data.turn_index, reason="unknown", restored=True, historical=historical),
    )
