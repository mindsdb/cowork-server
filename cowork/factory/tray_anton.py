"""Admit one private chat turn for the current Library tray attempt."""

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from sqlmodel import Session, col, select

from cowork.factory.branch_worktrees import has_branch_authority
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.input_contracts import TrayInput
from cowork.factory.models import FactorySessionRow, LibraryTraySendRow
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.tray_joins import QUEUED_CHECK, return_send, send_changed
from cowork.factory.write_path import read_transaction, write_transaction


class AntonTrayChanged(Exception):
    """The attempt may no longer start a turn."""


class AntonTrayBusy(Exception):
    """The existing turn or human question must finish first."""


def queue_anton_handoff(*, db: Session, send: LibraryTraySendRow, now: datetime, attempt_id: str | None = None) -> None:
    send.state, send.entered_at = "next_step", now
    send.release_attempt_id = attempt_id or "ra_" + uuid4().hex
    row = db.get(FactorySessionRow, send.session_id)
    state = row.projection if row is not None else {}
    # A running turn starts its ten minutes at its end. An idle chat must also
    # recover if the window never receives the handoff or reloads before admission.
    running = state.get("state") in {"working", "needs_you", "waiting_on_approval"} and state.get("turn_index") is not None
    send.check_due_at = None if running and not state.get("idle_under_ask") else now + QUEUED_CHECK


def _waiting(db: Session, *, send_id: str, owner: str, attempt_id: str, state: str = "next_step") -> tuple[str, str]:
    row = db.exec(select(LibraryTraySendRow.session_id, LibraryTraySendRow.project_id).where(
        LibraryTraySendRow.send_id == send_id, LibraryTraySendRow.owner_user_id == owner,
        LibraryTraySendRow.release_attempt_id == attempt_id, LibraryTraySendRow.harness == "anton",
        LibraryTraySendRow.state == state, col(LibraryTraySendRow.closed_at).is_(None),
        col(LibraryTraySendRow.reading_turn_index).is_(None),
    )).first()
    if row is None:
        raise AntonTrayChanged
    session_id, project_id = row
    launch = active_launch_in_transaction(session=db, session_id=session_id)
    if (launch is None or (launch.user_id, launch.project_id, launch.harness) != (owner, project_id, "anton")
            or not has_branch_authority(session=db, session_id=session_id)):
        raise AntonTrayChanged
    session = db.get(FactorySessionRow, session_id)
    state = session.projection if session is not None else {}
    if state.get("state") in {"stopped", "done"}:
        raise AntonTrayChanged
    if state.get("blocking_asks") or state.get("state") in {
        "needs_you", "waiting_on_approval", "waiting_on_trust", "waiting_on_setup",
    }:
        raise AntonTrayBusy
    return session_id, project_id


def ready_conversation(*, db_uri: str, owner: str, send_id: str, attempt_id: str) -> str:
    """Read a single handoff's recipient and holds, without expanding any page history."""
    with read_transaction(db_uri=db_uri) as db:
        session_id, _ = _waiting(db, send_id=send_id, owner=owner, attempt_id=attempt_id)
        return session_id


@dataclass(frozen=True)
class AntonTrayAdmission:
    db_uri: str
    owner: str
    session_id: str
    project_id: str
    attempt_id: str
    key: TrayInput

    def claim(self) -> None:
        """Take-back and chat admission serialize on the same Factory write lock."""
        with write_transaction(db_uri=self.db_uri) as db:
            recipient = _waiting(db, send_id=self.key.send_id, owner=self.owner, attempt_id=self.attempt_id)
            send = db.get(LibraryTraySendRow, self.key.send_id)
            if (send is None or recipient != (self.session_id, self.project_id)
                    or not self.key.matches(text="".join(part["text"] for part in send.parts))):
                raise AntonTrayChanged
            # Back to tray refuses "sending" until the admitted turn starts, or
            # admission fails. The normal lost-send timeout covers process death.
            send.state, send.updated_at, send.check_due_at = "sending", datetime.now(UTC), None
            db.add(send)
            db.flush()
            append_in_transaction(session=db, event=send_changed(session=db, send=send, source="sidecar"))
        notifier_for(db_uri=self.db_uri).publish()

    def confirm(self) -> None:
        """Recheck the hold after asynchronous routing, immediately before the producer starts."""
        with write_transaction(db_uri=self.db_uri) as db:
            recipient = _waiting(db, send_id=self.key.send_id, owner=self.owner, attempt_id=self.attempt_id, state="sending")
            if recipient != (self.session_id, self.project_id):
                raise AntonTrayChanged
            send = db.get(LibraryTraySendRow, self.key.send_id)
            send.updated_at = datetime.now(UTC)
            db.add(send)

    def release(self, *, busy: bool) -> None:
        with write_transaction(db_uri=self.db_uri) as db:
            send = db.get(LibraryTraySendRow, self.key.send_id)
            if (send is None or send.state != "sending" or send.release_attempt_id != self.attempt_id
                    or send.session_id != self.session_id or send.harness != "anton"):
                return
            now = datetime.now(UTC)
            if busy:
                queue_anton_handoff(db=db, send=send, now=now, attempt_id=self.attempt_id)
                send.updated_at = now
            else:
                return_send(send=send, reason="not_delivered", at=now)
            db.add(send)
            db.flush()
            append_in_transaction(session=db, event=send_changed(session=db, send=send, source="sidecar"))
        notifier_for(db_uri=self.db_uri).publish()
