"""Read the coordinator handoff recorded by the window's note-continuation go."""

from datetime import UTC, datetime, timedelta
from typing import NamedTuple

from sqlalchemy import ColumnElement
from sqlmodel import Session, col, select

from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactoryLaunchCancellation


def _replacements():
    return select(AskRow).where(
        col(AskRow.note_continuation)["replacement_ask_id"].as_string().is_not(None),
        col(AskRow.launch_session_id).is_not(None),
    )


def pending_replacement(*, owner: str, project_id: str):
    """A reserved successor whose hosted process has not confirmed its spawn."""
    return _replacements().where(
        AskRow.user_id == owner, AskRow.project_id == project_id, col(AskRow.go_used_at).is_(None),
        ~select(FactoryLaunchCancellation.session_id).where(FactoryLaunchCancellation.session_id == AskRow.launch_session_id).exists(),
    )


# The hosted launcher allows 45 minutes for worktree setup before it can register its process.
# Give its remaining preparation and registration time too. Only an explicit Start can retire this reservation.
REPLACEMENT_RESERVATION_TIMEOUT = timedelta(hours=1)


class AbandonedReplacement(Exception):
    def __init__(self, session_id: str, ask_id: str) -> None:
        super().__init__(session_id)
        self.session_id = session_id
        self.ask_id = ask_id


class ReplacementReservation(NamedTuple):
    ask: AskRow
    trust_session_id: str | None = None


def replacement_reservation(*, session: Session, owner: str, project_id: str,
                            except_ask: str | None = None) -> ReplacementReservation | None:
    """Check all reservations in this project, including a card whose predecessor has ended."""
    query = pending_replacement(owner=owner, project_id=project_id)
    if except_ask is not None:
        query = query.where(AskRow.ask_id != except_ask)
    pending = session.exec(query).first()
    if pending is None:
        return None
    launch = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.user_id == owner, FactoryEventRow.project_id == project_id,
        FactoryEventRow.session_id == pending.launch_session_id,
        FactoryEventRow.kind == "session.launching", FactoryEventRow.source == "launcher",
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if launch is not None:
        tab = session.get(FactoryHostedTab, pending.launch_session_id)
        if tab is not None and tab.launch_seq == launch.seq and (launch.data.get("trust_step") or tab.trust_step):
            review = session.get(AskRow, pending.note_continuation["replacement_ask_id"])
            if tab.pid is not None and review is not None and review.state == "open":
                return ReplacementReservation(pending, pending.launch_session_id)
            # A fresh Start can repeat a completed trust step even after desktop restart.
            receipt = session.get(FactoryHostedExit, pending.launch_session_id)
            if receipt is not None and receipt.launch_seq == launch.seq:
                raise AbandonedReplacement(pending.launch_session_id, pending.ask_id)
        if datetime.now(UTC) - launch.received_at >= REPLACEMENT_RESERVATION_TIMEOUT:
            raise AbandonedReplacement(pending.launch_session_id, pending.ask_id)
    return ReplacementReservation(pending)


def visible_coordinator(session_id: ColumnElement) -> ColumnElement[bool]:
    """Unconfirmed successors don't yet own the panel, the agent name, or mail."""
    pending = _replacements().with_only_columns(AskRow.ask_id).where(
        AskRow.launch_session_id == session_id, col(AskRow.go_used_at).is_(None),
    ).exists()
    # Reopening the click clears its launch_session_id. The durable cancellation still
    # names that exact failed attempt, including after the same click launches a successor.
    cancelled = select(FactoryLaunchCancellation.session_id).join(
        AskRow, AskRow.ask_id == FactoryLaunchCancellation.ask_id,
    ).where(
        FactoryLaunchCancellation.session_id == session_id,
        col(AskRow.note_continuation)["replacement_ask_id"].as_string().is_not(None),
    ).exists()
    return ~pending & ~cancelled


def successor_id(*, session: Session, owner: str, project_id: str, session_id: str) -> str | None:
    """Return the immediate confirmed successor, including after it has itself ended."""
    row = session.exec(_replacements().where(
        AskRow.user_id == owner, AskRow.project_id == project_id, col(AskRow.go_used_at).is_not(None),
        col(AskRow.note_continuation)["target_session_id"].as_string() == session_id,
    )).first()
    return row.launch_session_id if row else None


class ReplacementChanged(ValueError):
    """The reserved launch cannot take over from the reviewed coordinator."""


def confirm_replacement_spawn(*, session: Session, launch: FactoryEventRow, agent_spawned: bool) -> tuple[str, list[str]]:
    """Publish the successor, close the previous coordinator and redirect mail in one write."""
    from cowork.factory.coordinator_lifecycle import ReplaceNoteRefused, finish_replacement
    from cowork.factory.go_records import GoPick
    from cowork.factory.library import LibraryError
    from cowork.factory.mail import hand_off_mail
    from cowork.factory.note_continuation import consume_continuation
    from cowork.factory.session_end import end_session_in_transaction
    from cowork.factory.session_resume import ResumeError

    predecessor = launch.data["replaces"]
    scope = dict(owner=launch.user_id, project_id=launch.project_id)
    # A lost response can leave the old process running. A repeat registration
    # returns exactly the same predecessor for desktop main to retire.
    if successor_id(session=session, session_id=predecessor, **scope) == launch.session_id:
        return predecessor, []
    claim = session.exec(pending_replacement(**scope).where(AskRow.launch_session_id == launch.session_id)).first()
    if not agent_spawned or claim is None:
        raise ReplacementChanged
    try:
        reviewed, _, _ = consume_continuation(session=session, row=claim, pick=GoPick.model_validate(claim.go_pick))
    except (ResumeError, LibraryError, ReplaceNoteRefused) as exc:
        raise ReplacementChanged from exc
    if reviewed != predecessor:
        raise ReplacementChanged
    finish_replacement(session=session, session_id=predecessor, ask_id=claim.note_continuation["replacement_ask_id"], **scope)
    old, _, released = end_session_in_transaction(db=session, session_id=predecessor)
    claim.go_used_at = datetime.now(UTC)
    session.add(claim)
    hand_off_mail(session=session, session_id=launch.session_id, predecessor_id=predecessor,
                  predecessor_name=old.name, **scope)
    return predecessor, released
