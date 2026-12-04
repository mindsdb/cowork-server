"""Commit what a conversation's staging folder still holds from an earlier turn.

A remainder is left when the turn end's commit failed, when a Stop could not
be confirmed, or when the server stopped before the turn ended. The next turn
of the conversation retries it before it starts (responses.py), and the
background pass (artifact_staging_sweep) retries it for a conversation that
has no next turn, such as a scheduled run's. Either way one replica at a
time: the retry holds the conversation's artifact_staging_pending claim, and
stops before it writes anything more once the claim was taken over or a new
turn of the conversation was recorded on the row.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from cowork.common.logger import log_context
from cowork.common.paths import dir_scandir
from cowork.db.units import run_db, run_efs, run_to_completion
from cowork.services import product_permissions
from cowork.services.artifact_commit import StagingTurn
from cowork.services.artifact_staging_pending import (
    claim_pending,
    delete_pending,
    extend_claim,
    holds_claim,
    record_pending,
    release_claim,
)
from cowork.models.artifact_staging_pending import ArtifactStagingPending
from cowork.services.artifact_staging_read import StagingRefused, open_staging, read_manifest
from cowork.services.artifact_staging_turn_end import commit_turn_staging, remove_staging
from cowork.turnqueue.redis_client import get_redis

logger = logging.getLogger(__name__)

CLAIM_WAIT_S = 60.0
CLAIM_POLL_S = 1.0
CLAIM_RENEW_S = 30.0
RETRY_PHASE = "artifact_staging_retry"
RETRY_MESSAGE = "Saving changes from the previous turn…"
BUSY_MESSAGE = "Changes from the previous turn are still being saved. Try again in a moment."
BUSY_CODE = "artifact_staging_busy"


class StagingRemainderBusy(Exception):
    """Another replica is committing this conversation's remainder."""


@dataclass
class RemainderClaim:
    token: str
    correlation_id: str | None = None
    lost: bool = False


@dataclass(frozen=True)
class RetryResult:
    failed: tuple[str, ...] = ()
    unavailable: bool = False

    @property
    def succeeded(self) -> bool:
        return not self.failed and not self.unavailable


def staging_has_remainder(project_path: Path, conversation_id) -> bool:
    """Whether the conversation's staging folder holds anything. A link in
    its place counts: the retry then removes it."""
    try:
        staging = open_staging(project_path, conversation_id)
    except (StagingRefused, OSError):
        return True
    if staging is None:
        return False
    try:
        with dir_scandir(staging) as entries:
            return any(True for _ in entries)
    finally:
        staging.close()


def staged_slugs(project_path: Path, conversation_id) -> tuple[str, ...]:
    """The slugs the conversation's staging manifest still names; empty when
    the folder or its manifest can't be read."""
    try:
        staging = open_staging(project_path, conversation_id)
    except (StagingRefused, OSError):
        return ()
    if staging is None:
        return ()
    try:
        return tuple(read_manifest(staging))
    except (StagingRefused, OSError):
        return ()
    finally:
        staging.close()


async def drop_remainder(
    *, scope, project_path: Path, conversation_id, event: str, message: str, level: int,
) -> None:
    """Remove the conversation's staging folder and log ``event`` with the
    slugs its manifest named just before: the only record of what was lost."""
    slugs = await run_efs(partial(staged_slugs, project_path, conversation_id), scope=scope, deadline=False)
    await run_efs(partial(remove_staging, project_path, conversation_id), scope=scope, deadline=False)
    logger.log(
        level, message,
        extra={"event": event, "artifact_slugs": list(slugs), **log_context(conversation_id=conversation_id)},
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


#: The key scratchpad-controller holds while it runs a turn (its _running_key).
_CONTROLLER_RUNNING_KEY = "sp:running:{}"
_REDIS_CALL_S = 5.0


async def controller_running(correlation_id: str | None) -> bool:
    """Whether scratchpad-controller still runs the turn ``correlation_id``:
    it keeps ``sp:running:<id>`` alive, on the Redis this server shares with
    it, until the turn's job ends. A Redis that does not answer counts as
    running: the retry waits rather than commit under a live pod."""
    if not correlation_id:
        return False
    try:
        async with asyncio.timeout(_REDIS_CALL_S):
            return bool(await get_redis().exists(_CONTROLLER_RUNNING_KEY.format(correlation_id)))
    except Exception:
        return True


@asynccontextmanager
async def claimed_remainder(turn: StagingTurn, *, wait_s: float) -> AsyncIterator[RemainderClaim]:
    """Hold the conversation's pending row while the body runs, renewing the
    claim; write the row first when there is none. Raises
    StagingRemainderBusy when another replica holds it past ``wait_s``. The
    yielded claim turns ``lost`` when a renewal finds another replica took
    the expired claim over."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_s
    # The token take() got, kept apart from run_db's result, which a cancel
    # discards after take() already ran.
    taken: list[str] = []

    def take(session) -> tuple[str | None, str | None]:
        record_pending(
            session, conversation_id=turn.conversation_id, project_id=turn.project_id, user_id=turn.user_id or "",
        )
        session.flush()
        token = claim_pending(session, conversation_id=turn.conversation_id, now=_now())
        if token is not None:
            taken.append(token)
        row = session.exec(
            session.select(ArtifactStagingPending)
            .where(ArtifactStagingPending.conversation_id == turn.conversation_id)
        ).first()
        return token, row.correlation_id if row is not None else None

    while True:
        taken.clear()
        try:
            token, correlation_id = await run_to_completion(run_db(take, scope=turn.scope))
            running = token is not None and await controller_running(correlation_id)
        except BaseException:
            # A Stop here must not leave the row claimed until the claim expires.
            if taken:
                with suppress(Exception):
                    await run_to_completion(run_db(
                        partial(release_claim, conversation_id=turn.conversation_id, token=taken[0]),
                        scope=turn.scope,
                    ))
            raise
        if token is not None and not running:
            break
        if token is not None:
            # The controller still runs the turn that staged this: its pod may write.
            await run_db(
                partial(release_claim, conversation_id=turn.conversation_id, token=token), scope=turn.scope,
            )
        if loop.time() >= deadline:
            raise StagingRemainderBusy(str(turn.conversation_id))
        await asyncio.sleep(CLAIM_POLL_S)
    claim = RemainderClaim(token=token, correlation_id=correlation_id)

    async def renew() -> None:
        while not claim.lost:
            await asyncio.sleep(CLAIM_RENEW_S)
            try:
                held = await run_db(
                    partial(extend_claim, conversation_id=turn.conversation_id, token=token, now=_now()),
                    scope=turn.scope,
                )
            except Exception:
                continue
            if not held:
                claim.lost = True

    renewing = asyncio.create_task(renew())
    try:
        yield claim
    finally:
        renewing.cancel()
        with suppress(asyncio.CancelledError):
            await renewing
        # Frees the row for the next retry whatever happened; a row the body
        # dropped or another replica took over is left as it is.
        with suppress(Exception):
            await run_to_completion(run_db(
                partial(release_claim, conversation_id=turn.conversation_id, token=token), scope=turn.scope,
            ))


async def ensure_claim_held(claim: RemainderClaim, turn: StagingTurn) -> None:
    """Raise StagingRemainderBusy unless ``claim`` still holds the row for the
    turn it was taken for. Read from the database, not only from the renewal
    every CLAIM_RENEW_S: a new turn frees the row as it is queued, and its pod
    then writes into the same staging folder."""
    if not claim.lost:
        claim.lost = not await run_db(
            partial(
                holds_claim, conversation_id=turn.conversation_id, token=claim.token,
                correlation_id=claim.correlation_id,
            ),
            scope=turn.scope,
        )
    if claim.lost:
        logger.warning(
            "artifact staging retry lost its claim to another replica or a newer turn; it stops here",
            extra={"event": "artifact_staging_claim_lost", **log_context(conversation_id=turn.conversation_id)},
        )
        raise StagingRemainderBusy(str(turn.conversation_id))


async def _write_turn_end(
    *, turn: StagingTurn, before_slugs: set[str], before_mtimes: dict[str, int],
    touched: set[str], content_edits: dict[str, bool],
) -> None:
    """The retry's turn end: revisions and index rows, no cards, no publish."""
    from cowork.handlers.responses import _RemoteArtifactsDir, write_turn_end

    await write_turn_end(
        scope=turn.scope,
        conversation_id=turn.conversation_id,
        directory=_RemoteArtifactsDir(
            base=turn.artifacts_base, project_id=turn.project_id, project_name="", creator=turn.user_id,
            project_path=turn.project_path,
        ),
        before_slugs=before_slugs,
        before_mtimes=before_mtimes,
        touched=touched,
        completed_cleanly=False,
        repair_slugs=None,
        schedule_id=None,
        summaries=None,
        request_id=None,
        content_edits=content_edits,
        author_id=turn.user_id,
    )


async def retry_staging(turn: StagingTurn, *, claim: RemainderClaim, delete_on_failure: bool) -> RetryResult:
    """Commit the remainder and write its turn end: a revision of each saved
    artifact and the index row of each new one, no cards and no publish (the
    turn is over). Edits are judged by content (SlugCommit.content_changed),
    since the snapshot is taken after commits the earlier turn made mid-turn;
    for the same reason the slugs that turn created are taken out of the
    snapshot. The caller holds ``claim``; a lost claim stops the retry with
    StagingRemainderBusy before the commit, or after the turn end is
    recorded and before remove_staging (the commit itself has already dropped
    the staged copies of the slugs it saved). A commit that emptied the
    staging folder already removed it: the folder found there afterwards is
    a newer turn's."""
    if not await product_permissions.has_product_permission(turn.scope, "artifact.manage"):
        await ensure_claim_held(claim, turn)
        await drop_remainder(
            scope=turn.scope, project_path=turn.project_path, conversation_id=turn.conversation_id,
            event="artifact_staging_dropped", level=logging.WARNING,
            message="artifact staging remainder dropped: the user may no longer change artifacts",
        )
        return RetryResult()
    from cowork.services.task_objects import snapshot_artifact_state

    before_slugs, before_mtimes = await run_efs(
        partial(snapshot_artifact_state, turn.artifacts_base), scope=turn.scope, deadline=False,
    )
    await ensure_claim_held(claim, turn)
    outcome = await commit_turn_staging(turn, delete_pending_row=False)
    # The files are in the shared root now: their revision and index are
    # written even when the claim was lost meanwhile.
    created = {result.slug for result in outcome.results if result.created}
    if outcome.kept:
        await _write_turn_end(
            turn=turn,
            before_slugs=set(before_slugs) - created,
            before_mtimes={slug: mtime for slug, mtime in before_mtimes.items() if slug not in created},
            touched=set(outcome.kept),
            content_edits=outcome.content_edits,
        )
    result = RetryResult(failed=tuple(r.slug for r in outcome.failed), unavailable=outcome.unavailable)
    if result.succeeded:
        await ensure_claim_held(claim, turn)
        if not outcome.emptied:
            await run_efs(
                partial(remove_staging, turn.project_path, turn.conversation_id), scope=turn.scope, deadline=False,
            )
    elif delete_on_failure and not outcome.emptied:
        await ensure_claim_held(claim, turn)
        # A remainder left for the next turn would hide the shared root's newer version.
        await drop_remainder(
            scope=turn.scope, project_path=turn.project_path, conversation_id=turn.conversation_id,
            event="artifact_commit_lost", level=logging.ERROR,
            message="artifact staging remainder could not be saved and is dropped",
        )
    return result


async def retry_staging_before_turn(turn: StagingTurn) -> None:
    """The next turn's retry: wait up to CLAIM_WAIT_S for another replica's
    retry or a held Stop, commit, and leave the staging folder and the row
    empty whatever the outcome. Raises StagingRemainderBusy when the row
    stays held or the claim is lost. A Stop of the waiting turn lets a
    started retry finish: files it moved keep their revision and index."""

    async with claimed_remainder(turn, wait_s=CLAIM_WAIT_S) as claim:
        # Only the work after the claim is shielded: a Stop while the turn waits
        # for the row leaves at once, since nothing has moved yet.
        async def run() -> None:
            await retry_staging(turn, claim=claim, delete_on_failure=True)
            await run_db(
                partial(delete_pending, conversation_id=turn.conversation_id, token=claim.token), scope=turn.scope,
            )

        await run_to_completion(run())
