"""Carry a person's answer to a Codex tab writer's plan to the agent, as one line typed into its tab.

A Codex tab never shows its own plan ask: the writer reports its plan with ``step_done`` and ends its turn, and the
person answers it in Cowork's Inbox. Approve build plan and Keep planning each mark the answered ask's
``continue_line`` (``cowork.factory.handoff_answers``), and the window then types the answer's fixed line from
``PLAN_LINES`` into the tab through desktop main's send queue, box ``plan_delivery``: the person's click carried to
the agent, never a turn Cowork starts on its own. Keep planning's note stays in ``plan_review``, which the agent reads
with ``work_item_get`` (``handoffs.read_gate_decisions``), so no word the person typed is ever typed as a command.

The line goes only while it is due (_line_due): the ask is the session's newest plan, the tab still runs the
conversation that reported it, and nothing moved the agent on after the answer (moved_on_since). A turn the person
typed in the tab, or the one the line itself typed, moves it on. A turn that Cowork's send of another text started,
as the person's chat message or another agent's mail, doesn't: the line waits for that turn to end and types then,
even when the chat message was queued before the answer and typed after it. The send record's create claims the
ask's ``go_used_at`` as a compare-and-set (claim_plan_line), so one answer types one line. Each ``queued`` write of the
record checks the line again (line_still_due), so desktop main's release check drops a line that a revised plan or a
turn that moved the agent on made stale. The line never types into a running turn: the record waits as
``writer_working`` until the turn ends (``send_records.write_send_record``).

Continue carries the same answer again when the line never reached the agent, as after a quit, which closes a queued
record unsent (``cowork.factory.sign_off_line.send_continue_line``).
"""

from collections import Counter
from datetime import UTC, datetime

from sqlalchemy import func
from sqlmodel import Session, col, select

from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab, FactorySendRecordRow
from cowork.factory.send_record_contracts import PLAN_LINES

#: The answers to a Codex tab writer's plan that carry a line: Approve build plan and Keep planning.
LINE_DECISIONS = tuple(PLAN_LINES)

#: The send boxes whose fixed line carries a person's answer on to the agent, a Sign off's, a plan's or a kept card's
#: click: the turn such a line types moves the agent on from the answer.
ANSWER_LINE_BOXES = ("plan_delivery", "sign_off_delivery", "kept_ask")


def plan_line_asks():
    """The conditions that pick an answered plan of a Codex tab writer whose answer carries a line: the hand-off
    ``handoff_answers._decide`` marked ``continue_line``. The answer's receipt, the claim and Continue read them."""
    return (AskRow.kind == "plan_review", AskRow.state == "answered", AskRow.harness == "codex_tab",
            col(AskRow.decision).in_(LINE_DECISIONS), col(AskRow.session_id).is_not(None),
            col(AskRow.handoff)["continue_line"].as_boolean().is_(True))


def answered_seq(*, db: Session, row: AskRow) -> int | None:
    """The stream ``seq`` of the answer to ``row``, read in the caller's transaction, or None before it."""
    return db.exec(select(func.max(FactoryEventRow.seq)).where(
        FactoryEventRow.user_id == row.user_id, FactoryEventRow.session_id == row.session_id,
        FactoryEventRow.kind == "ask.answered", col(FactoryEventRow.data)["ask_id"].as_string() == row.ask_id,
    )).one()


def moved_on_since(*, db: Session, row: AskRow, seq: int) -> bool:
    """Whether a turn that moved ``row``'s agent on from its answer started after the stream ``seq``, read in the
    caller's transaction. Each such turn moves it on, as one the person typed in the tab or one an answer's line typed,
    unless a send of Cowork's that carries no answer typed its prompt, as the person's chat message or another agent's
    mail: the prompt's typed mark keeps that turn as the send's reading turn (``send_records.typed_record_labels``),
    one turn per send. A turn that another Claude Code session's message opened doesn't move it on either, and neither
    does a Stop's wrap-up turn after a stop its skill declares, since the wrap-up text carries no answer. A turn seen
    without its prompt keeps no mark, so it moves the agent on."""
    data = col(FactoryEventRow.data)
    stays = ("peer_message", "wrap_up") if row.kind == "skill_stop" else ("peer_message",)
    started = db.exec(select(col(FactoryEventRow.turn_index)).where(
        FactoryEventRow.user_id == row.user_id, FactoryEventRow.session_id == row.session_id,
        FactoryEventRow.kind == "turn.started", FactoryEventRow.seq > seq,
        *(data["opened_by"].as_string().is_distinct_from(opener) for opener in stays),
    )).all()
    if not started or row.answered_at is None:
        return bool(started)
    record = FactorySendRecordRow
    carried = db.exec(select(record.reading_turn_index).where(
        record.owner_user_id == row.user_id, record.session_id == row.session_id,
        col(record.box).not_in(ANSWER_LINE_BOXES), col(record.reading_turn_index).in_(started),
        col(record.typed_at) >= row.answered_at,
    )).all()
    return bool(Counter(started) - Counter(carried))


def _line_due(*, db: Session, row: AskRow) -> bool:
    """Whether the line of the answered plan ``row`` is still due, read in the caller's transaction: no later plan of
    its agent exists, its tab hasn't moved to another conversation, and nothing moved its agent on after the answer
    (moved_on_since)."""
    newest = db.exec(select(AskRow.ask_id).where(
        AskRow.user_id == row.user_id, AskRow.session_id == row.session_id,
        col(AskRow.kind).in_(("plan_review", "skill_stop")), AskRow.source == "sidecar",
    ).order_by(col(AskRow.opened_seq).desc(), col(AskRow.opened_at).desc()).limit(1)).first()
    if newest != row.ask_id:
        return False
    assert row.session_id is not None
    tab = db.get(FactoryHostedTab, row.session_id)
    if (tab is not None and row.conversation_id and tab.harness_session_id
            and tab.harness_session_id != row.conversation_id):
        return False
    seq = answered_seq(db=db, row=row)
    return seq is not None and not moved_on_since(db=db, row=row, seq=seq)


def due_plan_line(*, db: Session, owner: str, session_id: str) -> AskRow | None:
    """The answered plan whose line is due for ``owner``'s agent in ``session_id``, read in the caller's transaction,
    or None. Continue reads it (``cowork.factory.sign_off_line``)."""
    row = db.exec(select(AskRow).where(
        AskRow.user_id == owner, AskRow.session_id == session_id, *plan_line_asks(),
    ).order_by(col(AskRow.opened_seq).desc()).limit(1)).first()
    return row if row is not None and _line_due(db=db, row=row) else None


def carries_line(*, db: Session, ask_id: str) -> bool:
    """Whether the answer to ``ask_id`` was a Codex tab writer's plan answer that carries a line, read in the
    caller's transaction after the answer committed."""
    return db.exec(select(AskRow.ask_id).where(AskRow.ask_id == ask_id, *plan_line_asks())).first() is not None


def claim_plan_line(
    *, session: Session, owner: str, project_id: str, ask_id: str, session_id: str, text: str,
) -> bool:
    """Claim the line of the owner's answered plan ``ask_id`` for a send of ``text`` into the hosted tab of
    ``session_id``, inside the send record's write transaction. False when the ask is not that agent's plan with a
    due line, ``text`` is not its answer's line, or another send already claimed it."""
    row = session.exec(select(AskRow).where(
        AskRow.ask_id == ask_id, AskRow.user_id == owner, AskRow.project_id == project_id,
        AskRow.session_id == session_id, col(AskRow.go_used_at).is_(None), *plan_line_asks(),
    )).first()
    if row is None or row.decision is None or PLAN_LINES.get(row.decision) != text:
        return False
    if not _line_due(db=session, row=row):
        return False
    row.go_used_at = datetime.now(UTC)
    session.add(row)
    return True


def line_still_due(*, session: Session, ask_id: str, session_id: str) -> bool:
    """Whether the line a ``plan_delivery`` record into the tab of ``session_id`` claimed for ``ask_id`` is still due,
    in the record write's transaction: desktop main's release check drops it otherwise."""
    row = session.exec(select(AskRow).where(
        AskRow.ask_id == ask_id, AskRow.session_id == session_id, col(AskRow.go_used_at).is_not(None),
        *plan_line_asks(),
    )).first()
    return row is not None and _line_due(db=session, row=row)
