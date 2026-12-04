"""Commit a staging turn's artifacts at its end, whichever way it ended.

Every slug of the manifest is compared whole with its commit state, so the
end also takes what anton's lists missed. A slug saved, unchanged or refused
is removed from the staging folder; a failed one stays there, with the
conversation's artifact_staging_pending row, for the next turn or the
background pass to retry (artifact_staging_retry).
"""
from __future__ import annotations

import asyncio
import logging
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from anton.core.artifacts import staging_contract as sc

from cowork.common.logger import log_context
from cowork.common.paths import PinnedDir, dir_lstat, dir_rmtree, dir_unlink, open_pinned_child, pinned_dir
from cowork.db.units import run_db, run_efs
from cowork.services.artifact_commit import CommitUnavailable, SlugCommit, StagingTurn, commit_staged
from cowork.services.artifact_commit_locks import SlugBusy, held_slug
from cowork.services.artifact_staging_pending import delete_pending
from cowork.services.artifact_staging_read import (
    LINK_ERRNOS,
    StagingRefused,
    open_chain,
    open_staging,
    read_manifest,
    staging_names,
)
from cowork.streaming.cancellation import stop_controller_turn
from cowork.turnqueue.redis_client import cancel_flag_key, get_redis

logger = logging.getLogger(__name__)

#: How long the turn end waits for a commit of the same slug still running mid-turn.
TURN_END_LOCK_WAIT_S = 120.0
#: How long a turn waits, from the moment it sees its cancel request, for the
#: controller to clear it. The controller waits up to 15 s for the pod's
#: deletion and publishes the turn's end before it clears the flag.
STOP_CONFIRM_WAIT_S = 30.0


@dataclass(frozen=True)
class StagingOutcome:
    results: tuple[SlugCommit, ...] = ()
    unavailable: bool = False
    emptied: bool = False

    @property
    def kept(self) -> frozenset[str]:
        """The slugs that passed the owner check: their revision and card are this turn's."""
        return frozenset(r.slug for r in self.results if r.status in ("saved", "unchanged") and not r.silent)

    @property
    def content_edits(self) -> dict[str, bool]:
        """Whether each kept slug's content differs from the turn's start: the
        turn end's card and autopublish follow it (turn_artifact_changes)."""
        return {r.slug: r.content_changed for r in self.results if r.slug in self.kept}

    @property
    def failed(self) -> tuple[SlugCommit, ...]:
        return tuple(r for r in self.results if r.status == "failed")

    @property
    def reported(self) -> tuple[SlugCommit, ...]:
        return tuple(
            r for r in self.results if not r.silent and (r.status in ("refused", "failed") or r.skipped)
        )

    @property
    def owner_ids(self) -> frozenset[str]:
        return frozenset(r.owner_id for r in self.results if r.reason == "not_owner" and r.owner_id)


def _remove_child(parent: PinnedDir, name: str) -> None:
    """Remove a folder with what it holds, or a file or link itself."""
    try:
        found = dir_lstat(parent, name)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(found.st_mode):
        dir_rmtree(parent, name)
    else:
        dir_unlink(parent, name)


def _discard_slug(staging: PinnedDir, slug: str) -> None:
    _remove_child(staging, slug)
    for folder_name, name in (
        (sc.BASE_DIRNAME, f"{slug}.json"), (sc.COMMITTED_DIRNAME, f"{slug}.json"), (sc.MANIFEST_DIRNAME, slug),
    ):
        try:
            folder = open_pinned_child(staging, folder_name)
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno not in LINK_ERRNOS:
                raise
            # The pod's code put a link where the folder goes: the link goes, not what it points at.
            _remove_child(staging, folder_name)
            continue
        try:
            _remove_child(folder, name)
        finally:
            folder.close()


def remove_staging(project_path: Path, conversation_id) -> None:
    """Remove the conversation's whole staging folder, without following a
    link on the way; a link standing in its place is removed itself. Never
    raises: a staging folder that can't go is logged and retried later."""
    names = staging_names(conversation_id)
    try:
        with pinned_dir(project_path) as project:
            parent = open_chain(project, names[:-1])
            if parent is None:
                return
            try:
                _remove_child(parent, names[-1])
            finally:
                parent.close()
    except FileNotFoundError:
        return
    except OSError:
        logger.warning(
            "artifact staging could not be removed", exc_info=True,
            extra={"event": "artifact_staging_bad_path", **log_context(conversation_id=conversation_id)},
        )


def discard_committed(turn: StagingTurn, slugs: Iterable[str]) -> bool:
    """Remove each slug's staged folder, base, commit state and marker, under
    the slug's lock; then the staging folder itself once its manifest is
    empty. True when the staging folder is gone. Runs on the file store's
    threads; never raises."""
    try:
        staging = open_staging(turn.project_path, turn.conversation_id)
    except (StagingRefused, OSError):
        remove_staging(turn.project_path, turn.conversation_id)
        return not _staging_exists(turn)
    if staging is None:
        return True
    try:
        for slug in slugs:
            try:
                with held_slug(turn.conversation_id, slug, wait_s=TURN_END_LOCK_WAIT_S):
                    _discard_slug(staging, slug)
            except (SlugBusy, OSError):
                logger.warning(
                    "a committed slug's staged copy could not be removed", exc_info=True,
                    extra={"event": "artifact_staging_bad_path",
                           **log_context(conversation_id=turn.conversation_id, artifact_slug=slug)},
                )
        empty = not read_manifest(staging)
    finally:
        staging.close()
    if empty:
        remove_staging(turn.project_path, turn.conversation_id)
    return not _staging_exists(turn)


def _staging_exists(turn: StagingTurn) -> bool:
    try:
        staging = open_staging(turn.project_path, turn.conversation_id)
    except (StagingRefused, OSError):
        return True
    if staging is None:
        return False
    staging.close()
    return True


async def commit_turn_staging(turn: StagingTurn, *, delete_pending_row: bool = True) -> StagingOutcome:
    """Commit every staged slug, try the failed ones once more, clean up the
    rest, and drop the conversation's pending row once the staging folder is
    gone."""
    try:
        results = await commit_staged(turn, lock_wait_s=TURN_END_LOCK_WAIT_S)
    except Exception:
        # CommitUnavailable, or anything a hostile staging folder could still
        # raise: the turn end goes on and records what doc tools wrote.
        logger.warning(
            "the turn's artifact staging could not be committed; it stays for a retry", exc_info=True,
            extra={"event": "artifact_commit_failed", **log_context(conversation_id=turn.conversation_id)},
        )
        return StagingOutcome(unavailable=True)
    failed = [result.slug for result in results if result.status == "failed"]
    if failed:
        try:
            again = {
                result.slug: result
                for result in await commit_staged(turn, requests=dict.fromkeys(failed), lock_wait_s=TURN_END_LOCK_WAIT_S)
            }
        except Exception:
            again = {}
        results = [again.get(result.slug, result) for result in results]
    done = [result.slug for result in results if result.status != "failed"]
    try:
        emptied = await run_efs(partial(discard_committed, turn, done), scope=turn.scope, deadline=False)
    except Exception:
        logger.warning(
            "the turn's committed staging could not be cleaned up", exc_info=True,
            extra={"event": "artifact_staging_bad_path", **log_context(conversation_id=turn.conversation_id)},
        )
        emptied = False
    if delete_pending_row and emptied:
        try:
            await run_db(partial(delete_pending, conversation_id=turn.conversation_id), scope=turn.scope)
        except Exception:
            # The background pass finds the staging folder gone and drops the row then.
            logger.warning(
                "could not drop the conversation's pending staging row", exc_info=True,
                extra=log_context(conversation_id=turn.conversation_id),
            )
    return StagingOutcome(results=tuple(results), emptied=emptied)


async def controller_stopped(
    correlation_id: str, *, flag_seen: bool, request: bool,
    wait_s: float = STOP_CONFIRM_WAIT_S, poll_s: float = 0.5,
) -> bool:
    """Whether the controller confirmed the turn's pod is gone. True only when
    the turn saw its cancel request (the cancel flag) and then the flag is
    gone: scratchpad-controller clears it only after the pod is deleted.
    ``flag_seen`` is the caller's earlier sight of the flag, taken before the
    turn end waited for its host tool calls: by now the controller may have
    cleared it already. Without it, ``request`` asks for the stop first, for a
    turn that ended without a Stop and without the controller's terminal
    reply (an idle watchdog, an error). The wait counts from the moment the
    flag is seen. False when the flag stays past ``wait_s`` or Redis does not
    answer."""
    redis = get_redis()
    flag = cancel_flag_key(correlation_id)
    try:
        present = bool(await redis.exists(flag))
        if not present and flag_seen:
            return True
        if not present and request:
            await stop_controller_turn(correlation_id, turn_id=correlation_id, reason="artifact_staging_commit")
            present = bool(await redis.exists(flag))
    except Exception:
        return False
    if not present:
        return False
    loop = asyncio.get_running_loop()
    deadline = loop.time() + wait_s
    while True:
        await asyncio.sleep(poll_s)
        try:
            if not await redis.exists(flag):
                return True
        except Exception:
            return False
        if loop.time() >= deadline:
            return False
