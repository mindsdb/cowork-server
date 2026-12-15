"""Adopt a conversation's staged new artifacts into the project's shared root.

A cloud turn whose shared artifacts root is read-only creates new artifacts in
its conversation's staging folder. The turn's end, and the conversation's next
turn before its job is queued, move them into the shared root: the checks,
then the owner row (the conversation's creator, as every new artifact gets),
then the files (artifact_adopt_files). The owner row is written before any
file, so the shared root never holds a new artifact without an owner.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal
from uuid import UUID

from anton.core.artifacts import staging_contract as sc

from cowork.common.logger import log_context
from cowork.db.scoped import TenantScope
from cowork.db.units import run_db, run_efs
from cowork.models.project import Project
from cowork.services import artifact_adopt_files as files
from cowork.services.artifact_locations import Location, find_location
from cowork.services.artifact_ownership import claim_artifact_owner, forget_artifact_owner, project_root_source
from cowork.services.artifact_roots import _ARTIFACTS_SUBPATH
from cowork.services.artifact_staging_read import StagingRefused, StagingTooLarge, staging_names
from cowork.turnqueue.redis_client import get_redis

logger = logging.getLogger(__name__)

AdoptStatus = Literal["adopted", "exists", "failed", "refused", "deferred"]
REFUSAL_TEXT = {
    "owner_conflict": "another member owns an artifact with this name",
    "invalid_id": "the artifact id is not valid",
    "too_large": "the artifact is too large",
}
_EXISTS_TEXT = "an artifact with this name already exists"
#: Only a pass of this conversation retries: a scheduled run's next run, or a
#: conversation moved to another project, may never retry it.
_RETRY_TEXT = "It is saved when this conversation gets its next message in this project."
_SKIPPED_SHOWN = 10
#: scratchpad-controller holds this key while a worker runs one of the
#: conversation's jobs, on the Redis this server shares with it.
_CONTROLLER_BUSY_KEY = "sp:busy:{}"
_REDIS_CALL_S = 5.0


@dataclass(frozen=True)
class AdoptResult:
    slug: str
    status: AdoptStatus
    name: str
    #: The refusal code for "refused": owner_conflict, invalid_id or too_large.
    reason: str | None = None
    #: An "exists" whose dropped staged folder held entries: writes that were not saved.
    dropped_writes: bool = False
    #: Staged paths left out of an adopted artifact: links, special and unreadable files.
    skipped: tuple[str, ...] = ()
    #: A refused folder's name in the conversation's not-saved-artifacts folder; None when it stayed staged.
    kept_as: str | None = None


@dataclass(frozen=True)
class AdoptOutcome:
    results: tuple[AdoptResult, ...] = ()

    @property
    def adopted(self) -> frozenset[str]:
        return frozenset(result.slug for result in self.results if result.status == "adopted")

    def moved_folders(self, conversation_id: UUID) -> dict[str, str]:
        """Where the saved answer names each staged folder of this pass, as
        project paths: the shared root's for an adopted one (and for an
        "exists", whose staged copy was dropped) and for a deferred or failed
        one, which a later pass moves there; the conversation's
        not-saved-artifacts folder for a kept one."""
        conversation_folder = "/".join(staging_names(conversation_id)[:2])
        staging = "/".join(staging_names(conversation_id))
        moved: dict[str, str] = {}
        for result in self.results:
            if result.status in ("adopted", "exists", "deferred", "failed"):
                moved[f"{staging}/{result.slug}"] = "/".join((*_ARTIFACTS_SUBPATH, result.slug))
            elif result.kept_as is not None:
                moved[f"{staging}/{result.slug}"] = f"{conversation_folder}/{files.KEPT_DIRNAME}/{result.kept_as}"
        return moved

    def lines(self) -> list[str]:
        """The lines the turn's answer carries: the model never saw these outcomes."""
        lines: list[str] = []
        for result in self.results:
            name = _printable(result.name)
            if result.status == "refused" and result.reason:
                line = f"Not saved: {name} — {REFUSAL_TEXT[result.reason]}"
                if result.kept_as is not None:
                    kept = f"{files.KEPT_DIRNAME}/{_printable(result.kept_as)}"
                    line += f". It is kept in {kept} in this conversation's files."
                lines.append(line)
            elif result.status == "exists" and result.dropped_writes:
                lines.append(f"Not saved: {name} — {_EXISTS_TEXT}")
            elif result.status in ("deferred", "failed"):
                lines.append(f"{name} is not saved to the project yet. {_RETRY_TEXT}")
            elif result.status == "adopted" and result.skipped:
                shown = ", ".join(_printable(path) for path in result.skipped[:_SKIPPED_SHOWN])
                rest = len(result.skipped) - _SKIPPED_SHOWN
                if rest > 0:
                    shown += f" and {rest} more"
                lines.append(f"Not saved in {name}: {shown} — links and special files are not saved")
        return lines


def _printable(text: str) -> str:
    """``text`` with lone surrogates escaped: an undecodable file name or a
    ``\\udcXX`` escape in metadata.json can't be encoded into the answer."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


@dataclass(frozen=True)
class _Pass:
    scope: TenantScope
    project_path: Path
    project_id: str
    conversation_id: UUID
    creator: str | None

    async def efs(self, fn, *args, **kwargs):
        """Run an artifact_adopt_files step for this conversation on the file store's threads."""
        return await run_efs(
            partial(fn, self.project_path, self.conversation_id, *args, **kwargs), scope=self.scope, deadline=False,
        )


def _log(event: str, message: str, *, conversation_id: UUID, slug: str | None = None, exc_info: bool = False) -> None:
    logger.warning(
        message, exc_info=exc_info,
        extra={"event": event, **log_context(conversation_id=conversation_id, artifact_slug=slug)},
    )


_claim_owner = partial(claim_artifact_owner, action="create")


def _forget_owner(session, *, project_id: str, slug: str, actor_id: str) -> None:
    project = session.get(Project, UUID(str(project_id)))
    if project is not None:
        forget_artifact_owner(session, project_root_source(project), slug, actor_id=actor_id)


async def adopt_staged_artifacts(
    *,
    scope: TenantScope,
    project_path: Path | None,
    project_id: str | None,
    conversation_id: UUID,
    creator: str | None,
) -> AdoptOutcome:
    """Move the conversation's staged new artifacts into the shared root.
    One pass at a time per conversation (its adoption lock), at most
    sc.ADOPT_MAX_SLUGS slugs and sc.ADOPT_MAX_BYTES bytes per pass; the rest
    is `deferred`. A slug an I/O error stopped is `failed` and stays staged
    for the next pass. Outside org mode no owner row can be written, so
    nothing moves."""
    if not scope.org_mode or project_path is None or not project_id:
        return AdoptOutcome()
    return await _adopt(_Pass(scope, Path(project_path), str(project_id), conversation_id, creator))


async def _adopt(run: _Pass) -> AdoptOutcome:
    conversation_id = run.conversation_id
    try:
        lock = await run.efs(files.take_adopt_lock)
    except (StagingRefused, OSError):
        _log("artifact_adopt_failed", "artifact staging could not be opened; nothing is adopted",
             conversation_id=conversation_id, exc_info=True)
        return AdoptOutcome()
    if lock is None:
        return AdoptOutcome()
    if lock == files.LOCK_BUSY:
        _log("artifact_adopt_skipped_locked", "another adoption of this conversation is running; skipped",
             conversation_id=conversation_id)
        return AdoptOutcome()
    try:
        return AdoptOutcome(tuple(await _adopt_all(run)))
    finally:
        try:
            await run.efs(files.release_adopt_lock, lock)
        except Exception:
            _log("artifact_adopt_failed", "the adoption lock could not be released; it goes stale",
                 conversation_id=conversation_id, exc_info=True)


async def _adopt_all(run: _Pass) -> list[AdoptResult]:
    try:
        slugs = await run.efs(files.staged_slugs)
    except (StagingRefused, OSError):
        _log("artifact_adopt_failed", "artifact staging could not be listed; nothing is adopted",
             conversation_id=run.conversation_id, exc_info=True)
        return []
    results: list[AdoptResult] = []
    moved_slugs = 0
    moved_bytes = 0
    # The lock was taken just before the listing.
    refreshed_at = time.monotonic()
    for slug in slugs:
        if time.monotonic() - refreshed_at >= sc.ADOPT_LOCK_STALE_S / 4:
            with suppress(Exception):
                await run.efs(files.refresh_adopt_lock)
            refreshed_at = time.monotonic()
        # Exception, not BaseException: one slug's surprise must not lose the
        # results of slugs already moved, while a cancel still stops the pass.
        try:
            inspection = await run.efs(files.inspect_staged, slug)
        except Exception:
            results.append(_failed(run, slug, slug, exc_info=True))
            continue
        if inspection is None:
            continue
        if inspection.status == "exists":
            results.append(await _drop_existing(run, slug, inspection.name))
            continue
        if inspection.status == "refused":
            results.append(await _refuse(run, slug, inspection.name, inspection.reason, forget=False))
            continue
        try:
            located_elsewhere = await run_db(
                partial(
                    _id_located_elsewhere, artifact_id=inspection.artifact_id, project_id=run.project_id, slug=slug,
                ),
                scope=run.scope,
            )
        except Exception:
            results.append(_failed(run, slug, inspection.name, exc_info=True))
            continue
        if located_elsewhere:
            results.append(await _refuse(run, slug, inspection.name, "invalid_id", forget=False))
            continue
        if moved_slugs >= sc.ADOPT_MAX_SLUGS or moved_bytes + inspection.total_bytes > sc.ADOPT_MAX_BYTES:
            results.append(AdoptResult(slug, "deferred", inspection.name))
            continue
        moved_slugs += 1
        moved_bytes += inspection.total_bytes
        # The pass's first move also clears what stopped servers left in the shared root.
        results.append(await _move(
            run, slug, inspection.name, artifact_id=inspection.artifact_id, drop_stale=moved_slugs == 1,
        ))
    return results


def _id_located_elsewhere(session, *, artifact_id: str, project_id: str, slug: str) -> bool:
    """Whether ``artifact_id``'s location row names a folder other than
    ``slug`` in the project's shared root. The shared-root check reads only
    folders named for the id, so an older folder under another name that
    holds it is found only here."""
    row = find_location(session, artifact_id)
    return row is not None and row.location != Location(UUID(project_id), None, slug)


async def _move(run: _Pass, slug: str, name: str, *, artifact_id: str, drop_stale: bool) -> AdoptResult:
    try:
        owner, created = await run_db(
            partial(_claim_owner, project_id=run.project_id, slug=slug, owner_user_id=run.creator), scope=run.scope,
        )
    except Exception:
        return _failed(run, slug, name, exc_info=True)
    if owner is None:
        return _failed(run, slug, name, why="no owner could be recorded")
    if owner != str(run.creator):
        return await _refuse(run, slug, name, "owner_conflict", forget=False)
    try:
        # The id _id_located_elsewhere checked: one swapped in since then is refused.
        skipped = await run.efs(files.move_staged, slug, artifact_id=artifact_id, drop_stale=drop_stale)
    except files.SlugTaken:
        if created:
            # Kept, the row would make the conversation's creator the owner
            # of the artifact that took the slug.
            await _forget_row(run, slug)
        return await _drop_existing(run, slug, name)
    except StagingTooLarge:
        return await _refuse(run, slug, name, "too_large", forget=created)
    except StagingRefused:
        return await _refuse(run, slug, name, "invalid_id", forget=created)
    except Exception:
        failed = _failed(run, slug, name, exc_info=True)
        if created:
            # Kept, the row would outlive a staged folder that goes away, or
            # make the creator the owner of an artifact that takes the slug later.
            await _forget_row(run, slug)
        return failed
    return AdoptResult(slug, "adopted", name, skipped=tuple(skipped))


async def _remove(run: _Pass, slug: str) -> bool:
    """Remove the staged folder; True when it held any entry. A folder that
    could not be removed counts as empty: the next pass sees it again."""
    try:
        return await run.efs(files.remove_staged, slug)
    except Exception:
        _log("artifact_adopt_failed", "a staged folder could not be removed; the next pass sees it again",
             conversation_id=run.conversation_id, slug=slug, exc_info=True)
        return False


async def _forget_row(run: _Pass, slug: str) -> None:
    try:
        await run_db(
            partial(_forget_owner, project_id=run.project_id, slug=slug, actor_id=str(run.creator)),
            scope=run.scope,
        )
    except Exception:
        _log("artifact_adopt_failed", "the owner row this pass wrote could not be removed",
             conversation_id=run.conversation_id, slug=slug, exc_info=True)


async def _drop_existing(run: _Pass, slug: str, name: str) -> AdoptResult:
    """An artifact holds the slug, so the staged copy goes. Entries in it
    mean a cell wrote to the staging path of an artifact already adopted,
    or after a Stop: the answer says they were not saved."""
    written = await _remove(run, slug)
    _log("artifact_adopt_exists", "an artifact holds the staged slug; the staged copy is dropped",
         conversation_id=run.conversation_id, slug=slug)
    return AdoptResult(slug, "exists", name, dropped_writes=written)


async def _refuse(run: _Pass, slug: str, name: str, reason: str, *, forget: bool) -> AdoptResult:
    """A final refusal: the owner row this pass wrote for it goes, and the
    staged folder moves to the conversation's files (files.keep_refused),
    the user's work. One that can't be moved stays staged, never removed."""
    if forget:
        await _forget_row(run, slug)
    try:
        kept_as = await run.efs(files.keep_refused, slug)
    except Exception:
        kept_as = None
        _log("artifact_adopt_failed", "a refused staged folder could not be moved to the conversation's files; "
             "it stays staged", conversation_id=run.conversation_id, slug=slug, exc_info=True)
    logger.warning(
        "a staged new artifact was refused: %s", reason,
        extra={"event": "artifact_adopt_refused", **log_context(conversation_id=run.conversation_id, artifact_slug=slug)},
    )
    return AdoptResult(slug, "refused", name, reason=reason, kept_as=kept_as)


def _failed(run: _Pass, slug: str, name: str, *, why: str = "it stays staged", exc_info: bool = False) -> AdoptResult:
    _log("artifact_adopt_failed", f"a staged new artifact could not be adopted: {why}",
         conversation_id=run.conversation_id, slug=slug, exc_info=exc_info)
    return AdoptResult(slug, "failed", name)


async def conversation_turn_running(conversation_id: UUID) -> bool:
    """Whether scratchpad-controller runs a job of the conversation now, on
    any replica. A Redis that does not answer counts as running: the
    adoption waits rather than copy a folder a pod may still write."""
    try:
        async with asyncio.timeout(_REDIS_CALL_S):
            return bool(await get_redis().exists(_CONTROLLER_BUSY_KEY.format(conversation_id)))
    except Exception:
        return True


async def adopt_before_turn(
    *,
    scope: TenantScope,
    project_path: Path | None,
    project_id: str | None,
    conversation_id: UUID,
    creator: str | None,
) -> AdoptOutcome:
    """The adoption of what an earlier turn of the conversation left staged,
    run before the next turn's job is queued. Skipped while the controller
    still runs a job of the conversation for any member: its pod may still
    write the staging folder."""
    if not scope.org_mode or project_path is None or not project_id:
        return AdoptOutcome()
    run = _Pass(scope, Path(project_path), str(project_id), conversation_id, creator)
    try:
        present = await run.efs(files.staging_present)
    except OSError:
        present = True
    if not present:
        return AdoptOutcome()
    if await conversation_turn_running(conversation_id):
        _log("artifact_adopt_skipped_active_turn", "the conversation has a running job; its staged artifacts wait",
             conversation_id=conversation_id)
        return AdoptOutcome()
    return await _adopt(run)
