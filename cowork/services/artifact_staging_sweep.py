"""The background pass over conversations whose artifact staging still waits.

The next turn of a conversation retries its staging remainder, but a
scheduled run gets a new conversation every time, and a server stopped for a
deploy cancels the turn end's commit. Every replica runs this pass from the
scheduler's poll, at start (after a random delay of up to a minute, so a
rolling deploy does not start them together) and then every five minutes.
Each row it takes is claimed first, so two replicas never retry one
conversation at once, and a conversation with a turn running is skipped.
A remainder is dropped, and the slugs it held logged, after three retries
that ended in a failed slug, or when it still can't be saved a day after its
turn; an outage (an unavailable commit or permission service) is not counted
as an attempt.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from uuid import UUID

from cowork.common.datetime_utils import ensure_utc
from cowork.common.logger import log_context
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import SYSTEM_SCOPE, scope_for_identity
from cowork.db.units import DatabaseBusy, run_db
from cowork.models.artifact_staging_pending import ArtifactStagingPending
from cowork.models.project import Project
from cowork.services.artifact_commit import StagingTurn
from cowork.services.artifact_roots import project_artifacts_base
from cowork.services.artifact_staging_pending import PendingRow, delete_pending, due_pending, release_claim
from cowork.services.artifact_staging_retry import (
    RetryResult,
    StagingRemainderBusy,
    claimed_remainder,
    controller_running,
    drop_remainder,
    ensure_claim_held,
    retry_staging,
)
from cowork.streaming.turn_claim import read_claim

logger = logging.getLogger(__name__)

SWEEP_INTERVAL_S = 300.0
FIRST_PASS_MAX_DELAY_S = 60.0
_REDIS_CALL_S = 5.0
MIN_AGE_S = 120.0
#: Retries that ended in a failed slug; an unavailable commit is not one.
MAX_ATTEMPTS = 3
#: A remainder that still can't be saved this long after its turn is dropped.
MAX_AGE_S = 24 * 3600.0

_task: asyncio.Task | None = None
_next_at: float | None = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _project_path(session, project_id: UUID) -> Path | None:
    project = session.get(Project, project_id)
    return Path(project.path) if project is not None else None


def _held_row(session, *, conversation_id: UUID, token: str) -> tuple[int, datetime | None] | None:
    """The attempts and age of the row ``token`` still holds, read in a
    session of its own: the pass's earlier read may be stale by now (another
    replica's retry, a newer turn of the conversation)."""
    row = session.exec(
        session.select(ArtifactStagingPending)
        .where(ArtifactStagingPending.conversation_id == conversation_id, ArtifactStagingPending.claim_token == token)
        .execution_options(populate_existing=True)
    ).first()
    return (row.attempts, ensure_utc(row.created_at)) if row is not None else None


async def _retry_row(row: PendingRow) -> bool:
    """Retry one row's remainder; True when it was saved and the row dropped.
    Never raises: one row's failure must not end the pass."""
    try:
        return await _retry_one(row)
    except Exception:
        logger.warning(
            "artifact staging pass could not retry a conversation", exc_info=True,
            extra={"event": "artifact_commit_failed", **log_context(conversation_id=row.conversation_id)},
        )
        return False


async def _retry_one(row: PendingRow) -> bool:
    try:
        async with asyncio.timeout(_REDIS_CALL_S):
            if await read_claim(conversation_id=str(row.conversation_id)) is not None:
                return False
    except Exception:
        return False
    if await controller_running(row.correlation_id):
        # The controller still runs the turn that staged this: its pod may write.
        return False
    scope = scope_for_identity(org_id=row.org_id, user_id=row.user_id)
    path = await run_db(partial(_project_path, project_id=row.project_id), scope=scope)
    if path is None:
        await run_db(partial(delete_pending, conversation_id=row.conversation_id), scope=scope)
        return False
    turn = StagingTurn(
        scope=scope, conversation_id=row.conversation_id, project_id=str(row.project_id), project_path=path,
        artifacts_base=project_artifacts_base(str(path)), user_id=row.user_id,
    )
    try:
        async with claimed_remainder(turn, wait_s=0) as claim:
            try:
                result = await retry_staging(turn, claim=claim, delete_on_failure=False)
            except StagingRemainderBusy:
                raise
            except Exception:
                logger.warning(
                    "artifact staging retry failed", exc_info=True,
                    extra={"event": "artifact_commit_failed", **log_context(conversation_id=row.conversation_id)},
                )
                result = RetryResult(unavailable=True)
            if result.succeeded:
                await run_db(
                    partial(delete_pending, conversation_id=row.conversation_id, token=claim.token), scope=scope,
                )
                return True
            # Only a slug that failed counts: an outage would otherwise use up
            # the attempts long before the remainder could be saved.
            counted = bool(result.failed) and not result.unavailable
            held = await run_db(
                partial(_held_row, conversation_id=row.conversation_id, token=claim.token), scope=scope,
            )
            if held is None:
                return False
            attempts, created_at = held
            attempts += 1 if counted else 0
            too_old = created_at is not None and _now() - created_at > timedelta(seconds=MAX_AGE_S)
            if attempts < MAX_ATTEMPTS and not too_old:
                await run_db(
                    partial(release_claim, conversation_id=row.conversation_id, token=claim.token, failed=counted),
                    scope=scope,
                )
                return False
            await ensure_claim_held(claim, turn)
            await drop_remainder(
                scope=scope, project_path=path, conversation_id=row.conversation_id,
                event="artifact_commit_lost", level=logging.ERROR,
                message=(
                    f"artifact staging remainder dropped after {attempts} failed attempts" if not too_old
                    else "artifact staging remainder dropped: still not saved a day after its turn"
                ),
            )
            await run_db(
                partial(delete_pending, conversation_id=row.conversation_id, token=claim.token), scope=scope,
            )
            return False
    except StagingRemainderBusy:
        return False


async def run_staging_sweep(*, now: datetime | None = None) -> int:
    """One pass over the due rows; the number of remainders saved."""
    now = now or datetime.now(timezone.utc)
    try:
        rows = await run_db(partial(due_pending, now=now, min_age_s=MIN_AGE_S), scope=SYSTEM_SCOPE)
    except Exception:
        logger.warning("artifact staging pass could not read its rows", exc_info=True,
                       extra={"event": "artifact_commit_failed"})
        return 0
    saved = 0
    for row in rows:
        if await _retry_row(row):
            saved += 1
    return saved


def start_staging_sweep() -> asyncio.Task | None:
    """Start this replica's pass when it is due, as a task of its own. The
    scheduler's poll loop calls this on every poll; it never blocks it."""
    global _task, _next_at
    if get_app_settings().tenancy_mode != "org":
        return None
    if _task is not None and not _task.done():
        return None
    now = time.monotonic()
    if _next_at is None:
        _next_at = now + random.uniform(0, FIRST_PASS_MAX_DELAY_S)
    if now < _next_at:
        return None
    _next_at = now + SWEEP_INTERVAL_S
    _task = asyncio.create_task(run_staging_sweep())
    return _task


def cancel_staging_sweep() -> asyncio.Task | None:
    """Cancel a running pass for a shutdown and return it, or None. Its rows
    keep their claims until they expire, and a later pass takes them."""
    global _task
    task, _task = _task, None
    if task is None or task.done():
        return None
    task.cancel()
    return task
