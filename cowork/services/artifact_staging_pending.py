"""Rows that say a conversation's artifact staging still waits for a commit.

A retry runs on one replica at a time. The claim is a conditional UPDATE that
only one writer wins while the claim is free or expired, and it hands the
winner a fresh token: extending, releasing or dropping the row with that
token does nothing once another replica took the expired claim over. The
commit's own lock lives in one process, so this row is what keeps two
replicas from committing one conversation's staging at once.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.attributes import flag_modified

from cowork.common.logger import log_context
from cowork.db.scoped import ScopedSession, TenantScope, unsafe_unscoped_session
from cowork.db.units import run_db
from cowork.models.artifact_staging_pending import ArtifactStagingPending

logger = logging.getLogger(__name__)

CLAIM_TTL_S = 120
_TABLE = ArtifactStagingPending


@dataclass(frozen=True)
class PendingRow:
    conversation_id: UUID
    org_id: str | None
    project_id: UUID
    user_id: str
    attempts: int
    correlation_id: str | None = None
    created_at: datetime | None = None


def _utc(value: datetime | None) -> datetime | None:
    """SQLite hands timestamps back without their zone; they are UTC."""
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _execute(session: ScopedSession, stmt):
    """Run an UPDATE or DELETE limited to the session's partition by the very
    rule ScopedSession.select applies to a read (its _partitions and
    _org_id_for); the ORM session is not synchronized, since no caller reads
    these rows back through it."""
    if session._partitions(_TABLE):
        stmt = stmt.where(_TABLE.org_id == session._org_id_for(_TABLE))
    return unsafe_unscoped_session(session).execute(stmt.execution_options(synchronize_session=False))


def _mine(conversation_id) -> sa.ColumnElement[bool]:
    return _TABLE.conversation_id == UUID(str(conversation_id))


def record_pending(
    session: ScopedSession, *, conversation_id, project_id, user_id: str, correlation_id: str | None = None,
) -> None:
    """Write the conversation's row, or name the conversation's newest turn
    on the row it has; the row's age then counts from that turn. A new turn
    also frees the row: a retry or hold from before it no longer holds the
    row, so the old holder can neither drop the row nor remove the staging
    folder the new turn's pod writes into (see holds_claim)."""
    existing = session.exec(session.select(_TABLE).where(_mine(conversation_id))).first()
    if existing is not None:
        if correlation_id:
            existing.correlation_id = correlation_id
            existing.created_at = datetime.now(timezone.utc)
            existing.claimed_until = None
            existing.claim_token = None
            # Written even when the loaded row was free: a claim taken since
            # the read must be overwritten too.
            flag_modified(existing, "claimed_until")
            flag_modified(existing, "claim_token")
            session.add(existing)
        return
    session.add(_TABLE(
        conversation_id=UUID(str(conversation_id)), project_id=UUID(str(project_id)), user_id=str(user_id),
        correlation_id=correlation_id,
    ))
    try:
        session.flush()
    except IntegrityError:
        # Another replica queued a turn of the same conversation first.
        session.rollback()


def claim_pending(
    session: ScopedSession, *, conversation_id, now: datetime, ttl_s: float = CLAIM_TTL_S
) -> str | None:
    """Take the conversation's row for ``ttl_s`` when nobody holds it; the
    claim's token, or None when it is held."""
    token = uuid.uuid4().hex
    result = _execute(session, (
        sa.update(_TABLE)
        .where(_mine(conversation_id), sa.or_(_TABLE.claimed_until.is_(None), _TABLE.claimed_until < now))
        .values(claimed_until=now + timedelta(seconds=ttl_s), claim_token=token)
    ))
    return token if result.rowcount == 1 else None


def extend_claim(
    session: ScopedSession, *, conversation_id, token: str, now: datetime, ttl_s: float = CLAIM_TTL_S
) -> bool:
    """Push the claim on; False when ``token`` no longer holds it."""
    result = _execute(session, (
        sa.update(_TABLE)
        .where(_mine(conversation_id), _TABLE.claim_token == token)
        .values(claimed_until=now + timedelta(seconds=ttl_s))
    ))
    return result.rowcount == 1


def release_claim(session: ScopedSession, *, conversation_id, token: str, failed: bool = False) -> int | None:
    """Free the row; with ``failed``, count one more failed retry. The
    attempts the row now holds, or None when ``token`` no longer holds it."""
    values: dict = {"claimed_until": None, "claim_token": None}
    if failed:
        values["attempts"] = _TABLE.attempts + 1
    result = _execute(session, (
        sa.update(_TABLE).where(_mine(conversation_id), _TABLE.claim_token == token).values(**values)
    ))
    if result.rowcount != 1:
        return None
    row = session.exec(session.select(_TABLE).where(_mine(conversation_id))).first()
    return row.attempts if row is not None else None


def holds_claim(session: ScopedSession, *, conversation_id, token: str, correlation_id: str | None) -> bool:
    """Whether ``token`` still holds the row and the row still names the
    turn ``correlation_id``, read from the database rather than from the
    holder's last renewal."""
    row = session.exec(
        session.select(_TABLE).where(_mine(conversation_id)).execution_options(populate_existing=True)
    ).first()
    return row is not None and row.claim_token == token and row.correlation_id == correlation_id


def hold_pending(session: ScopedSession, *, conversation_id, now: datetime, hold_s: float) -> None:
    """Keep a free row out of every retry for ``hold_s``: the turn's pod may
    still write into staging. Its token is nobody's, so the hold only expires."""
    _execute(session, (
        sa.update(_TABLE)
        .where(_mine(conversation_id), sa.or_(_TABLE.claimed_until.is_(None), _TABLE.claimed_until < now))
        .values(claimed_until=now + timedelta(seconds=hold_s), claim_token=uuid.uuid4().hex)
    ))


def delete_pending(session: ScopedSession, *, conversation_id, token: str | None = None) -> bool:
    """Drop the row; with ``token``, only while that claim holds it."""
    stmt = sa.delete(_TABLE).where(_mine(conversation_id))
    if token is not None:
        stmt = stmt.where(_TABLE.claim_token == token)
    return _execute(session, stmt).rowcount == 1


def due_pending(
    session: ScopedSession, *, now: datetime, min_age_s: float = 120, limit: int = 50
) -> list[PendingRow]:
    """Rows older than ``min_age_s`` that nobody holds, oldest first."""
    rows = session.exec(
        session.select(_TABLE)
        .where(
            _TABLE.created_at < now - timedelta(seconds=min_age_s),
            sa.or_(_TABLE.claimed_until.is_(None), _TABLE.claimed_until < now),
        )
        .order_by(_TABLE.created_at)
        .limit(limit)
    ).all()
    return [
        PendingRow(
            conversation_id=row.conversation_id, org_id=row.org_id, project_id=row.project_id,
            user_id=row.user_id, attempts=row.attempts, correlation_id=row.correlation_id,
            created_at=_utc(row.created_at),
        )
        for row in rows
    ]


async def record_pending_staging(
    *, scope: TenantScope, conversation_id, project_id, user_id: str, correlation_id: str,
) -> bool:
    """The producer's write of the row, before the turn is queued; False when
    it failed, and the producer then queues the turn without staging."""
    try:
        await run_db(
            lambda session: record_pending(
                session, conversation_id=conversation_id, project_id=project_id, user_id=user_id,
                correlation_id=correlation_id,
            ),
            scope=scope,
        )
    except Exception:
        logger.warning(
            "could not record that the turn stages artifacts", exc_info=True,
            extra={"event": "artifact_staging_pending_not_recorded", **log_context(conversation_id=conversation_id)},
        )
        return False
    return True
