"""The desktop's read-only view of one agent's incoming and outgoing mail."""

import hashlib
import json
from datetime import datetime
from typing import Literal, get_args

from pydantic import BaseModel
from sqlalchemy import or_, text, tuple_
from sqlalchemy.orm import defer
from sqlmodel import col, select

from cowork.factory.events import MailWakeReason, mail_blocked_source_id
from cowork.factory.mail import outside_recipient_name, wake_turn_ends
from cowork.factory.models import PEER_HISTORY_FILTER, FactoryEventRow, FactorySessionRow, MailDelivery, MailMessage
from cowork.factory.session_launches import agent_names, last_launch_state_in_transaction
from cowork.factory.write_path import read_transaction


class WakeRecipient(BaseModel):
    session_id: str
    name: str


class HistoryMessage(BaseModel):
    id: str
    from_session: str | None
    from_name: str
    from_fallback: Literal["claude_session"] | None = None
    to_session: str
    to_name: str
    #: Set when the recipient is a Claude Code session Cowork doesn't host, whose name is ``to_name``.
    to_fallback: Literal["claude_session"] | None = None
    subject: str
    body: str
    created_at: datetime
    read_at: datetime | None
    announced_at: datetime | None
    wake_recipient: WakeRecipient | None = None
    kind: Literal["mail", "peer_message"]
    chain_id: str | None
    wake_blocked_reason: MailWakeReason | None
    #: When the wake recipient ended the turn this message's wake opened (``mail.wake_turn_ends``). None when the
    #: message woke no one, that turn hasn't ended, or no turn that mail opened followed the wake.
    answered_at: datetime | None
    #: What Claude Code last said of a message to a session Cowork doesn't host. None for every other message.
    delivery: MailDelivery | None = None


class LoopSender(BaseModel):
    name: str | None


class MailHistory(BaseModel):
    loop_sender: LoopSender | None
    messages: list[HistoryMessage]
    next_cursor: str | None
    revision: str
    unchanged: bool = False


PAGE_SIZE = 32


def read_history(
    *, db_uri: str, owner: str, session_id: str, before: str | None = None, revision: str | None = None,
) -> MailHistory | None:
    """Read the newest page before a message, leaving all receipts untouched."""
    with read_transaction(db_uri=db_uri) as db:
        recipient = db.get(FactorySessionRow, session_id)
        if recipient is not None:
            if recipient.user_id != owner:
                return None
            project = recipient.project_id
        else:
            latest = last_launch_state_in_transaction(session=db, session_id=session_id)
            if latest is None or latest[0].user_id != owner:
                return None
            project = latest[0].project_id

        scope = (MailMessage.user_id == owner, MailMessage.project_id == project, text(PEER_HISTORY_FILTER))
        directions = (MailMessage.to_session, MailMessage.from_session, MailMessage.original_to_session)
        visible = (*scope, or_(*(direction == session_id for direction in directions)))
        query = select(MailMessage).options(defer(MailMessage.body)).where(*scope)
        if before is not None:
            boundary = db.exec(select(MailMessage.created_at).where(*visible, MailMessage.id == before)).first()
            if boundary is None:
                return None
            query = query.where(tuple_(MailMessage.created_at, MailMessage.id) < (boundary, before))
        # Each directional index supplies the order. A self-addressed message
        # can appear in both bounded reads, including at the page boundary.
        query = query.order_by(col(MailMessage.created_at).desc(), col(MailMessage.id).desc()).limit(PAGE_SIZE + 1)
        candidates = {row.id: row for direction in directions
                      for row in db.exec(query.where(direction == session_id))}
        page = sorted(candidates.values(), key=lambda row: (row.created_at, row.id), reverse=True)
        rows = list(reversed(page[:PAGE_SIZE]))
        cursor = rows[0].id if len(page) > PAGE_SIZE else None
        peers = {peer for row in rows for peer in (row.from_session, row.to_session, row.original_to_session, row.prior_wake_session) if peer is not None}
        ids = [row.id for row in rows]
        # Resolve only this page's possible dedupe keys. Keeping the scope
        # check outside the index probe avoids a scan of the session's events.
        keys = [mail_blocked_source_id(mail_id, reason) for mail_id in ids for reason in get_args(MailWakeReason)]
        seqs = select(FactoryEventRow.seq).where(
            FactoryEventRow.source == "sidecar", FactoryEventRow.session_id == session_id,
            col(FactoryEventRow.source_event_id).in_(keys),
        )
        decisions = db.exec(select(FactoryEventRow.data).where(
            col(FactoryEventRow.seq).in_(seqs), FactoryEventRow.user_id == owner,
            FactoryEventRow.project_id == project, FactoryEventRow.kind == "mail.wake_blocked",
        ).order_by(FactoryEventRow.seq))
        reasons = {data["mail_id"]: data["reason"] for data in decisions}
        holds = recipient.projection.get("mail_holds", {}) if recipient else {}
        reasons.update((mail_id, holds[mail_id]) for mail_id in ids if mail_id in holds)
        # Continue is available even if the held incoming row is on an older page.
        loop_mail_id = next((key for key, reason in holds.items() if reason == "loop_stopped"), None)
        loop_mail = db.execute(select(MailMessage.from_session).where(
            *visible, MailMessage.to_session == session_id, MailMessage.id == loop_mail_id,
        )).first() if loop_mail_id else None
        if loop_mail and loop_mail.from_session:
            peers.add(loop_mail.from_session)
        outside = {row.id: name for row in rows if (name := outside_recipient_name(to_session=row.to_session)) is not None}
        names = agent_names(session=db, user_id=owner, project_id=project, session_ids=peers)
        loop_sender = LoopSender(name=names.get(loop_mail.from_session, loop_mail.from_session)) if loop_mail else None

        # The address a peer typed stays in history. A wake can belong to a later recipient.
        wakes = {}
        for row in rows:
            if row.announced_at and row.original_to_session:
                woke = row.prior_wake_session or row.to_session
                wakes[row.id] = WakeRecipient(session_id=woke, name=names.get(woke, woke))

        woken = {row.id: (row.prior_wake_session or row.to_session, row.announced_at) for row in rows if row.announced_at}
        answers = wake_turn_ends(session=db, user_id=owner, project_id=project, wakes=set(woken.values()))
        answered = {mail_id: answers.get(wake) for mail_id, wake in woken.items()}

        # Message content is immutable. Only receipts, answers, deliveries, display names and hold decisions
        # can change.
        metadata = [(row.id, str(row.read_at), str(row.announced_at), row.prior_wake_session, row.to_session,
                     reasons.get(row.id), str(answered.get(row.id)), row.delivery) for row in rows]
        version = hashlib.sha256(json.dumps([cursor, metadata, names, loop_mail_id], sort_keys=True).encode()).hexdigest()
        if revision == version:
            return MailHistory(loop_sender=loop_sender, messages=[], next_cursor=cursor, revision=version, unchanged=True)
        # These IDs came from the scoped reads in this same snapshot.
        bodies = dict(db.execute(select(MailMessage.id, MailMessage.body).where(col(MailMessage.id).in_(ids))).all())
        return MailHistory(loop_sender=loop_sender, revision=version, next_cursor=cursor, messages=[HistoryMessage(
            id=row.id, from_session=row.from_session,
            from_name=names.get(row.from_session, row.from_session) if row.from_session else "another Claude Code session",
            from_fallback=None if row.from_session else "claude_session",
            to_session=row.original_to_session or row.to_session,
            to_name=outside.get(row.id, names.get(row.original_to_session or row.to_session, row.original_to_session or row.to_session)),
            to_fallback="claude_session" if row.id in outside else None,
            subject=row.subject, body=bodies[row.id], created_at=row.created_at, read_at=row.read_at,
            announced_at=row.announced_at, wake_recipient=wakes.get(row.id), kind=row.kind, chain_id=row.chain_id,
            wake_blocked_reason=reasons.get(row.id), answered_at=answered.get(row.id), delivery=row.delivery,
        ) for row in rows])
