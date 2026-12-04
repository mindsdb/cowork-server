"""The rows that say a conversation's staging folder still waits for a commit."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
import sqlalchemy as sa
from sqlmodel import Session

from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.models.artifact_staging_pending import ArtifactStagingPending
from cowork.services.artifact_staging_pending import (
    claim_pending,
    delete_pending,
    due_pending,
    extend_claim,
    hold_pending,
    holds_claim,
    record_pending,
    release_claim,
)
from tests.test_artifact_ownership import _engine, scoped

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def org_id() -> str:
    return str(uuid4())


def _record(org_id, conversation, user="user-1"):
    with scoped(org_id, user) as session:
        record_pending(session, conversation_id=conversation, project_id=uuid4(), user_id=user)
        session.commit()


def _age(conversation, *, minutes):
    with Session(_engine()) as raw:
        raw.execute(
            sa.update(ArtifactStagingPending)
            .where(ArtifactStagingPending.conversation_id == conversation)
            .values(created_at=NOW - timedelta(minutes=minutes))
            .execution_options(synchronize_session=False)
        )
        raw.commit()


def test_a_conversation_has_one_row_naming_its_latest_turn(org_id):
    conversation = uuid4()
    for correlation_id in ("turn-1", "turn-2"):
        with scoped(org_id, "user-1") as session:
            record_pending(session, conversation_id=conversation, project_id=uuid4(), user_id="user-1",
                           correlation_id=correlation_id)
            session.commit()

    with scoped(org_id) as session:
        rows = session.exec(
            session.select(ArtifactStagingPending).where(ArtifactStagingPending.conversation_id == conversation)
        ).all()
    assert [row.correlation_id for row in rows] == ["turn-2"]


def test_a_new_turn_restarts_the_rows_age_and_a_retry_does_not(org_id):
    conversation = uuid4()
    _record(org_id, conversation)
    _age(conversation, minutes=48 * 60)
    _record(org_id, conversation)  # a retry writes the row without a correlation id

    def created_at():
        with scoped(org_id) as session:
            value = session.exec(
                session.select(ArtifactStagingPending).where(ArtifactStagingPending.conversation_id == conversation)
            ).one().created_at
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)

    assert created_at() == NOW - timedelta(minutes=48 * 60)
    with scoped(org_id, "user-1") as session:
        record_pending(session, conversation_id=conversation, project_id=uuid4(), user_id="user-1",
                       correlation_id="turn-3")
        session.commit()
    assert created_at() > datetime.now(timezone.utc) - timedelta(minutes=1)


def test_one_claim_at_a_time_until_released_or_expired(org_id):
    conversation = uuid4()
    _record(org_id, conversation)

    with scoped(org_id) as session:
        first = claim_pending(session, conversation_id=conversation, now=NOW)
        assert first is not None
        assert claim_pending(session, conversation_id=conversation, now=NOW) is None
        assert release_claim(session, conversation_id=conversation, token=first, failed=True) == 1
        assert claim_pending(session, conversation_id=conversation, now=NOW) is not None
        session.commit()


def test_an_expired_claim_goes_to_the_next_replica_and_the_first_one_learns_it(org_id):
    conversation = uuid4()
    _record(org_id, conversation)

    with scoped(org_id) as session:
        first = claim_pending(session, conversation_id=conversation, now=NOW)
        second = claim_pending(session, conversation_id=conversation, now=NOW + timedelta(minutes=3))
        assert second is not None and second != first
        assert extend_claim(session, conversation_id=conversation, token=first, now=NOW) is False
        assert release_claim(session, conversation_id=conversation, token=first) is None
        assert delete_pending(session, conversation_id=conversation, token=first) is False
        assert extend_claim(session, conversation_id=conversation, token=second, now=NOW) is True
        session.commit()


def test_a_new_turn_takes_the_row_from_an_old_claim(org_id):
    conversation = uuid4()
    _record(org_id, conversation)
    with scoped(org_id) as session:
        old = claim_pending(session, conversation_id=conversation, now=NOW)
        assert holds_claim(session, conversation_id=conversation, token=old, correlation_id=None)
        session.commit()

    with scoped(org_id, "user-1") as session:
        record_pending(session, conversation_id=conversation, project_id=uuid4(), user_id="user-1",
                       correlation_id="turn-2")
        session.commit()

    with scoped(org_id) as session:
        assert not holds_claim(session, conversation_id=conversation, token=old, correlation_id=None)
        assert extend_claim(session, conversation_id=conversation, token=old, now=NOW) is False
        assert release_claim(session, conversation_id=conversation, token=old) is None
        assert delete_pending(session, conversation_id=conversation, token=old) is False
        # The row is free for the new turn's own retry.
        assert claim_pending(session, conversation_id=conversation, now=NOW) is not None
        session.commit()


def test_a_hold_keeps_everyone_out_until_it_expires(org_id):
    conversation = uuid4()
    _record(org_id, conversation)

    with scoped(org_id) as session:
        hold_pending(session, conversation_id=conversation, now=NOW, hold_s=120)
        assert claim_pending(session, conversation_id=conversation, now=NOW + timedelta(seconds=60)) is None
        assert claim_pending(session, conversation_id=conversation, now=NOW + timedelta(seconds=121)) is not None
        session.commit()


def test_another_org_cannot_claim_the_row(org_id):
    conversation = uuid4()
    _record(org_id, conversation)

    with scoped(str(uuid4())) as session:
        assert claim_pending(session, conversation_id=conversation, now=NOW) is None


def test_due_rows_are_old_and_free(org_id):
    old, young, claimed = uuid4(), uuid4(), uuid4()
    for conversation in (old, young, claimed):
        _record(org_id, conversation)
    _age(old, minutes=5)
    _age(claimed, minutes=5)
    _age(young, minutes=1)
    with scoped(org_id) as session:
        claim_pending(session, conversation_id=claimed, now=NOW)
        session.commit()

    with Session(_engine()) as raw:
        due = due_pending(ScopedSession(raw, LOCAL_SCOPE), now=NOW)

    assert {row.conversation_id for row in due} & {old, young, claimed} == {old}
    assert [row.created_at for row in due if row.conversation_id == old] == [NOW - timedelta(minutes=5)]


def test_delete_without_a_token_removes_the_row(org_id):
    conversation = uuid4()
    _record(org_id, conversation)
    with scoped(org_id) as session:
        assert delete_pending(session, conversation_id=conversation) is True
        session.commit()
        assert claim_pending(session, conversation_id=conversation, now=NOW) is None
