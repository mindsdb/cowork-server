"""The background pass commits staging remainders no next turn will retry."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import sqlalchemy as sa
from sqlmodel import Session

from cowork.models.artifact_staging_pending import ArtifactStagingPending
from cowork.services import artifact_staging_sweep as sweep
from cowork.services import product_permissions
from cowork.services.artifact_ownership import record_artifact_owner
from cowork.services.artifact_staging_pending import claim_pending, record_pending
from cowork.services.artifact_staging_retry import RetryResult
from tests._staging import checkout, shared_artifact, staging_root
from tests.test_artifact_ownership import _engine, make_project, scoped

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects", "org_deployment")


@pytest.fixture
def org_id() -> str:
    return str(uuid4())


@pytest.fixture
def user() -> str:
    return str(uuid4())


def _row(tmp_path, org_id, user, *, minutes_old=5):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared = shared_artifact(path, "report", {"index.html": b"v1"})
    with scoped(org_id) as session:
        record_artifact_owner(session, project.id, "report", user, action="create")
        session.commit()
    conversation = uuid4()
    (checkout(path, conversation, "report") / "index.html").write_bytes(b"v2")
    with scoped(org_id, user) as session:
        record_pending(session, conversation_id=conversation, project_id=project.id, user_id=user)
        session.commit()
    with Session(_engine()) as raw:
        raw.execute(
            sa.update(ArtifactStagingPending)
            .where(ArtifactStagingPending.conversation_id == conversation)
            .values(created_at=datetime.now(timezone.utc) - timedelta(minutes=minutes_old))
        )
        raw.commit()
    return conversation, path, shared


def _claim_free(org_id, conversation) -> bool:
    with scoped(org_id) as session:
        token = claim_pending(session, conversation_id=conversation, now=datetime.now(timezone.utc))
        session.rollback()
    return token is not None


def _row_exists(org_id, conversation) -> bool:
    with scoped(org_id) as session:
        return session.exec(
            session.select(ArtifactStagingPending).where(ArtifactStagingPending.conversation_id == conversation)
        ).first() is not None


@pytest.fixture
def no_active_turn(monkeypatch):
    monkeypatch.setattr(sweep, "read_claim", AsyncMock(return_value=None))
    monkeypatch.setattr(sweep, "controller_running", AsyncMock(return_value=False))
    from cowork.services import artifact_staging_retry

    monkeypatch.setattr(artifact_staging_retry, "controller_running", AsyncMock(return_value=False))


async def test_a_row_whose_turn_the_controller_still_runs_is_left_alone(tmp_path, org_id, user, monkeypatch):
    monkeypatch.setattr(sweep, "read_claim", AsyncMock(return_value=None))
    monkeypatch.setattr(sweep, "controller_running", AsyncMock(return_value=True))
    retried = AsyncMock()
    monkeypatch.setattr(sweep, "retry_staging", retried)
    _row(tmp_path, org_id, user)

    await sweep.run_staging_sweep()

    retried.assert_not_awaited()


async def test_a_scheduled_runs_remainder_is_saved(tmp_path, org_id, user, no_active_turn, monkeypatch):
    monkeypatch.setattr(product_permissions, "has_product_permission", AsyncMock(return_value=True))
    conversation, path, shared = _row(tmp_path, org_id, user)

    await sweep.run_staging_sweep()

    assert (shared / "index.html").read_bytes() == b"v2"
    assert not _row_exists(org_id, conversation)
    assert not staging_root(path, conversation).exists()


async def test_a_conversation_with_an_active_turn_is_left_alone(tmp_path, org_id, user, monkeypatch):
    monkeypatch.setattr(sweep, "read_claim", AsyncMock(return_value=object()))
    retried = AsyncMock()
    monkeypatch.setattr(sweep, "retry_staging", retried)
    conversation, path, shared = _row(tmp_path, org_id, user)

    await sweep.run_staging_sweep()

    retried.assert_not_awaited()
    assert _row_exists(org_id, conversation)


async def test_a_young_row_is_left_alone(tmp_path, org_id, user, no_active_turn, monkeypatch):
    retried = AsyncMock()
    monkeypatch.setattr(sweep, "retry_staging", retried)
    _row(tmp_path, org_id, user, minutes_old=1)

    await sweep.run_staging_sweep()

    retried.assert_not_awaited()


async def test_the_third_failure_drops_the_remainder_and_logs_it(tmp_path, org_id, user, no_active_turn, monkeypatch, caplog):
    monkeypatch.setattr(sweep, "retry_staging", AsyncMock(return_value=RetryResult(failed=("report",))))
    conversation, path, shared = _row(tmp_path, org_id, user)

    with caplog.at_level(logging.ERROR):
        for _ in range(3):
            await sweep.run_staging_sweep()

    assert not _row_exists(org_id, conversation)
    assert not staging_root(path, conversation).exists()
    assert [(r.levelno, r.artifact_slugs) for r in caplog.records if getattr(r, "event", None) == "artifact_commit_lost"] == [
        (logging.ERROR, ["report"])
    ]


def _new_turn(org_id, user, conversation, path, slug) -> None:
    """The next turn is queued (its producer names it on the row) and its pod
    checks ``slug`` out into the conversation's staging folder."""
    with scoped(org_id, user) as session:
        record_pending(session, conversation_id=conversation, project_id=uuid4(), user_id=user,
                       correlation_id="turn-2")
        session.commit()
    (checkout(path, conversation, slug) / "index.html").write_bytes(b"n2")


def _row_turn(org_id, conversation) -> str | None:
    with scoped(org_id) as session:
        return session.exec(
            session.select(ArtifactStagingPending).where(ArtifactStagingPending.conversation_id == conversation)
        ).one().correlation_id


async def test_a_turn_started_while_the_pass_records_its_save_keeps_its_staging_and_row(
    tmp_path, org_id, user, no_active_turn, monkeypatch,
):
    from cowork.services import artifact_staging_retry as retry

    monkeypatch.setattr(product_permissions, "has_product_permission", AsyncMock(return_value=True))
    conversation, path, shared = _row(tmp_path, org_id, user)
    shared_artifact(path, "notes", {"index.html": b"n1"})
    seen_empty = []

    async def new_turn_meanwhile(**kwargs):
        # The commit emptied staging, so the next turn found no remainder to wait for.
        seen_empty.append(not staging_root(path, conversation).exists())
        _new_turn(org_id, user, conversation, path, "notes")

    monkeypatch.setattr(retry, "_write_turn_end", new_turn_meanwhile)

    await sweep.run_staging_sweep()

    assert seen_empty == [True]
    assert (shared / "index.html").read_bytes() == b"v2"
    assert (staging_root(path, conversation) / "notes" / "index.html").read_bytes() == b"n2"
    assert _row_turn(org_id, conversation) == "turn-2"


async def test_a_turn_started_before_the_pass_drops_a_remainder_keeps_its_staging_and_row(
    tmp_path, org_id, user, no_active_turn, monkeypatch,
):
    monkeypatch.setattr(sweep, "retry_staging", AsyncMock(return_value=RetryResult(failed=("report",))))
    conversation, path, shared = _row(tmp_path, org_id, user)
    shared_artifact(path, "notes", {"index.html": b"n1"})
    with Session(_engine()) as raw:
        raw.execute(
            sa.update(ArtifactStagingPending)
            .where(ArtifactStagingPending.conversation_id == conversation)
            .values(attempts=sweep.MAX_ATTEMPTS - 1)
        )
        raw.commit()
    held_row = sweep._held_row

    def held_then_new_turn(session, **kwargs):
        held = held_row(session, **kwargs)
        _new_turn(org_id, user, conversation, path, "notes")
        return held

    monkeypatch.setattr(sweep, "_held_row", held_then_new_turn)

    await sweep.run_staging_sweep()

    assert (staging_root(path, conversation) / "notes" / "index.html").read_bytes() == b"n2"
    assert (staging_root(path, conversation) / "report").is_dir()
    assert _row_turn(org_id, conversation) == "turn-2"


def _attempts(org_id, conversation) -> int:
    with scoped(org_id) as session:
        return session.exec(
            session.select(ArtifactStagingPending).where(ArtifactStagingPending.conversation_id == conversation)
        ).one().attempts


@pytest.mark.parametrize("outcome", ["unavailable", "permission_service_down", "error"])
async def test_an_outage_is_not_counted_as_a_failed_attempt(tmp_path, org_id, user, no_active_turn, monkeypatch, outcome):
    effect = {
        "unavailable": AsyncMock(return_value=RetryResult(unavailable=True)),
        "permission_service_down": AsyncMock(side_effect=product_permissions.ProductPermissionUnavailable()),
        "error": AsyncMock(side_effect=RuntimeError("database gone")),
    }[outcome]
    monkeypatch.setattr(sweep, "retry_staging", effect)
    conversation, path, shared = _row(tmp_path, org_id, user)

    for _ in range(4):
        await sweep.run_staging_sweep()

    assert _row_exists(org_id, conversation) and _attempts(org_id, conversation) == 0
    assert staging_root(path, conversation).exists()
    assert _claim_free(org_id, conversation)


async def test_a_remainder_still_unsaved_a_day_after_its_turn_is_dropped_with_its_slugs(
    tmp_path, org_id, user, no_active_turn, monkeypatch, caplog,
):
    monkeypatch.setattr(sweep, "retry_staging", AsyncMock(return_value=RetryResult(unavailable=True)))
    conversation, path, shared = _row(tmp_path, org_id, user, minutes_old=25 * 60)

    with caplog.at_level(logging.ERROR):
        await sweep.run_staging_sweep()

    assert not _row_exists(org_id, conversation)
    assert not staging_root(path, conversation).exists()
    assert (shared / "index.html").read_bytes() == b"v1"
    assert [(r.levelno, r.artifact_slugs) for r in caplog.records if getattr(r, "event", None) == "artifact_commit_lost"] == [
        (logging.ERROR, ["report"])
    ]


async def test_a_day_old_remainder_that_saves_is_kept(tmp_path, org_id, user, no_active_turn, monkeypatch):
    monkeypatch.setattr(product_permissions, "has_product_permission", AsyncMock(return_value=True))
    conversation, path, shared = _row(tmp_path, org_id, user, minutes_old=25 * 60)

    await sweep.run_staging_sweep()

    assert (shared / "index.html").read_bytes() == b"v2"
    assert not _row_exists(org_id, conversation)


async def test_a_held_row_is_not_retried(tmp_path, org_id, user, no_active_turn, monkeypatch):
    retried = AsyncMock()
    monkeypatch.setattr(sweep, "retry_staging", retried)
    conversation, path, shared = _row(tmp_path, org_id, user)
    with scoped(org_id) as session:
        claim_pending(session, conversation_id=conversation, now=datetime.now(timezone.utc))
        session.commit()

    await sweep.run_staging_sweep()

    retried.assert_not_awaited()


async def test_one_rows_error_does_not_end_the_pass(tmp_path, org_id, user, no_active_turn, monkeypatch):
    _row(tmp_path, org_id, user)
    _row(tmp_path, org_id, user)
    calls = []

    async def flaky(row):
        calls.append(row)
        if len(calls) == 1:
            raise sweep.DatabaseBusy("no connection")
        return True

    monkeypatch.setattr(sweep, "_retry_one", flaky)

    assert await sweep.run_staging_sweep() >= 1
    assert len(calls) >= 2


async def test_the_pass_starts_after_a_random_delay_then_every_interval(monkeypatch):
    monkeypatch.setattr(sweep, "_task", None)
    monkeypatch.setattr(sweep, "_next_at", None)
    monkeypatch.setattr(sweep.random, "uniform", lambda low, high: 0.0)
    monkeypatch.setattr(sweep, "run_staging_sweep", AsyncMock(return_value=0))

    first = sweep.start_staging_sweep()
    await first
    assert first is not None
    assert sweep.start_staging_sweep() is None
