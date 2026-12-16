"""Carry a person's answer to a Codex tab writer's plan to the agent, as one line typed into its tab.

A Codex tab never shows its own plan ask: the writer reports its plan with ``step_done`` and ends its turn, and the
person answers it in Cowork's Inbox. Approve build plan and Keep planning each mark the answered ask's
``continue_line`` (``cowork.factory.handoff_answers``), and the window then types the answer's fixed line from
``PLAN_LINES`` into the tab through desktop main's send queue, box ``plan_delivery``: the person's click carried to
the agent, never a turn Cowork starts on its own. Keep planning's note stays in ``plan_review``, which the agent reads
with ``work_item_get`` (``handoffs.read_gate_decisions``), so no word the person typed is ever typed as a command.

The line goes only while it is due (_line_due): the ask is the session's newest plan, the tab still runs the
conversation that reported it, and no turn of the agent started after the answer, since such a turn means the line, or
the person in the tab, already moved the agent on. The send record's create claims the ask's ``go_used_at`` as a
compare-and-set (claim_plan_line), so one answer types one line. Each ``queued`` write of the record checks the line
again (line_still_due), so desktop main's release check drops a line that a revised plan or a new turn made stale.
The line never types into a running turn: the record waits as ``writer_working`` until the turn ends
(``send_records.write_send_record``).

Continue carries the same answer again when the line never reached the agent, as after a quit, which closes a queued
record unsent (``cowork.factory.sign_off_line.send_continue_line``).
"""

from datetime import UTC, datetime

from sqlalchemy import func
from sqlmodel import Session, col, select

from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab
from cowork.factory.send_record_contracts import PLAN_LINES

#: The answers to a Codex tab writer's plan that carry a line: Approve build plan and Keep planning.
LINE_DECISIONS = tuple(PLAN_LINES)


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


def turned_since(*, db: Session, row: AskRow, seq: int) -> bool:
    """Whether a turn of ``row``'s agent started after the stream ``seq``, read in the caller's transaction."""
    return db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.user_id == row.user_id, FactoryEventRow.session_id == row.session_id,
        FactoryEventRow.kind == "turn.started", FactoryEventRow.seq > seq,
    ).limit(1)).first() is not None


def _line_due(*, db: Session, row: AskRow) -> bool:
    """Whether the line of the answered plan ``row`` is still due, read in the caller's transaction: no later plan of
    its agent exists, its tab hasn't moved to another conversation, and no turn of its agent started after the
    answer."""
    newest = db.exec(select(AskRow.ask_id).where(
        AskRow.user_id == row.user_id, AskRow.session_id == row.session_id, AskRow.kind == "plan_review",
        AskRow.source == "sidecar",
    ).order_by(col(AskRow.opened_seq).desc(), col(AskRow.opened_at).desc()).limit(1)).first()
    if newest != row.ask_id:
        return False
    assert row.session_id is not None
    tab = db.get(FactoryHostedTab, row.session_id)
    if (tab is not None and row.conversation_id and tab.harness_session_id
            and tab.harness_session_id != row.conversation_id):
        return False
    seq = answered_seq(db=db, row=row)
    return seq is not None and not turned_since(db=db, row=row, seq=seq)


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
