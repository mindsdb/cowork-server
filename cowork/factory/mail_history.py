"""The desktop's read-only view of one agent's incoming and outgoing mail."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import or_
from sqlmodel import col, select

from cowork.factory.events import MailWakeReason
from cowork.factory.models import FactoryEventRow, FactorySessionRow, MailMessage
from cowork.factory.session_launches import agent_names, last_launch_state_in_transaction
from cowork.factory.write_path import read_transaction


class HistoryMessage(BaseModel):
    id: str
    from_session: str | None
    from_name: str
    to_session: str
    to_name: str
    subject: str
    body: str
    created_at: datetime
    read_at: datetime | None
    announced_at: datetime | None
    kind: Literal["mail", "peer_message"]
    chain_id: str | None
    wake_blocked_reason: MailWakeReason | None


class MailHistory(BaseModel):
    messages: list[HistoryMessage]


def read_history(*, db_uri: str, owner: str, session_id: str) -> MailHistory | None:
    """Reading the agent page leaves receipt and announcement timestamps untouched."""
    with read_transaction(db_uri=db_uri) as db:
        latest = last_launch_state_in_transaction(session=db, session_id=session_id)
        if latest is None or latest[0].user_id != owner:
            return None
        project = latest[0].project_id
        rows = db.exec(select(MailMessage).where(
            MailMessage.user_id == owner, MailMessage.project_id == project,
            col(MailMessage.kind).in_(("mail", "peer_message")),
            or_(MailMessage.from_session == session_id, MailMessage.to_session == session_id),
        ).order_by(MailMessage.created_at, MailMessage.id)).all()
        peers = {peer for row in rows for peer in (row.from_session, row.to_session) if peer is not None}
        names = agent_names(session=db, user_id=owner, project_id=project, session_ids=peers)
        # Several evaluations can hold a message for different reasons. Show its latest decision.
        decisions = db.exec(select(FactoryEventRow.data).where(
            FactoryEventRow.kind == "mail.wake_blocked", FactoryEventRow.user_id == owner,
            FactoryEventRow.project_id == project, FactoryEventRow.session_id == session_id,
        ).order_by(FactoryEventRow.seq))
        reasons = {data["mail_id"]: data["reason"] for data in decisions}
        # A previously recorded reason can recur without a second notification.
        # The current projection is authoritative for mail that is still held.
        recipient = db.get(FactorySessionRow, session_id)
        if recipient is not None:
            reasons.update(recipient.projection.get("mail_holds", {}))
        return MailHistory(messages=[HistoryMessage(
            id=row.id, from_session=row.from_session,
            from_name=names.get(row.from_session, row.from_session) if row.from_session else "another Claude Code session",
            to_session=row.to_session, to_name=names.get(row.to_session, row.to_session),
            subject=row.subject, body=row.body, created_at=row.created_at, read_at=row.read_at,
            announced_at=row.announced_at, kind=row.kind, chain_id=row.chain_id,
            wake_blocked_reason=reasons.get(row.id),
        ) for row in rows])
