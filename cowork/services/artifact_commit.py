"""Commit what a remote turn staged into the project's shared artifacts root.

The pod writes new artifacts and copies of the ones it changes into the
conversation's staging folder (anton.core.artifacts.staging_contract). This
module decides, per slug, whether the turn's user may write the artifact and
hands the copy to artifact_staging_apply. Only the recorded owner may change
an existing artifact; a new one is claimed for the turn's user before its
folder is made.
"""
from __future__ import annotations

import asyncio
import logging
import stat
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from anton.core.artifacts import staging_contract as sc

from cowork.common.logger import log_context
from cowork.common.paths import PinnedDir, dir_lstat, open_pinned_child
from cowork.db.scoped import TenantScope
from cowork.db.units import DatabaseBusy, FilesystemBusy, run_db, run_efs
from cowork.services.artifact_commit_locks import SlugBusy, held_slug
from cowork.services.artifact_ownership import (
    artifact_root_for_base,
    record_artifact_owner,
    resolve_artifact_owners,
)
from cowork.services.artifact_staging_apply import ArtifactGone, PathLists, apply_staged
from cowork.services.artifact_staging_read import (
    LINK_ERRNOS,
    METADATA,
    StagingRefused,
    TargetRefused,
    open_staging,
    opened_artifacts_root,
    read_base,
    read_json_object,
    read_manifest,
)

logger = logging.getLogger(__name__)

CommitStatus = Literal["saved", "unchanged", "refused", "failed"]
RefusalReason = Literal["not_owner", "no_owner", "deleted", "invalid_staging", "invalid_target"]


@dataclass(frozen=True)
class SourceAccess:
    """What the turn's user may do with one artifact of the shared root."""

    level: Literal["owner", "view"]
    owner_id: str | None
    recorded: bool


def effective_source_access(
    session, *, project_id, artifacts_base, slugs: Iterable[str], user_id: str | None
) -> dict[str, SourceAccess]:
    """Owner for the slugs whose attribution row names ``user_id``; View for
    every other slug, one with no row included, as the UI's canEdit. One query
    for all slugs. artifact.manage is not checked here: only a persistent
    workspace stages, and the producer gives one only to a user who has it."""
    wanted = tuple(dict.fromkeys(slugs))
    source = artifact_root_for_base(session, project_id, artifacts_base)
    if source is None:
        return {slug: SourceAccess("view", None, False) for slug in wanted}
    resolved = resolve_artifact_owners(session, source, wanted)
    access: dict[str, SourceAccess] = {}
    for slug in wanted:
        resolution = resolved[slug]
        recorded = resolution.state == "recorded" and resolution.owner_user_id is not None
        owner = str(resolution.owner_user_id) if recorded else None
        mine = recorded and user_id is not None and owner == str(user_id)
        access[slug] = SourceAccess("owner" if mine else "view", owner, recorded)
    return access


@dataclass(frozen=True)
class StagingTurn:
    """The turn whose staging folder a commit reads, and the root it writes."""

    scope: TenantScope
    conversation_id: UUID
    project_id: str
    project_path: Path
    artifacts_base: Path
    user_id: str | None


@dataclass(frozen=True)
class SlugCommit:
    """The outcome of one slug's commit. ``silent`` marks a create the pod
    undid before saving: nothing was saved and nothing is reported.
    ``content_changed`` says the artifact's content differs from the content
    the turn started from (the base), which decides its card and autopublish.
    ``created`` marks a slug the turn created (base kind ``create``)."""

    slug: str
    status: CommitStatus
    reason: RefusalReason | None = None
    detail: str | None = None
    owner_id: str | None = None
    name: str = ""
    skipped: tuple[str, ...] = ()
    silent: bool = False
    content_changed: bool = False
    created: bool = False

    @property
    def display_name(self) -> str:
        return self.name or self.slug

    def wire(self, owner_name: str | None) -> dict[str, Any]:
        """The result entry the commit_artifacts host tool answers with."""
        return {
            "slug": self.slug,
            "status": self.status,
            "reason": self.reason,
            "owner": owner_name if self.reason == "not_owner" else None,
            "detail": self.detail,
            "skipped": list(self.skipped),
        }


_TARGET_DETAIL = "a link or a file stands where the artifact's folder is"
_UNREADABLE_DETAIL = "the staged files could not be read"
#: How long a commit in the middle of a turn waits for a database connection.
MID_TURN_DB_WAIT_S = 2.0
_NAME_MAX_CHARS = 200


class CommitUnavailable(Exception):
    """The staging folder could not be read at all; nothing was decided."""


@dataclass(frozen=True)
class _Survey:
    slug: str
    marker: str | None
    kind: str | None
    refusal: str | None
    target_refused: bool
    shared_exists: bool
    staged_exists: bool
    name: str
    #: An I/O error hid what the slug holds: it fails and stays staged for a retry.
    unreadable: bool = False


def _name_in(parent: PinnedDir, slug: str) -> str | None:
    """The ``name`` in ``slug``'s metadata.json below ``parent``, or None."""
    try:
        folder = open_pinned_child(parent, slug)
    except OSError:
        return None
    try:
        document = read_json_object(folder, METADATA, sc.STATE_FILE_MAX_BYTES)
    except (StagingRefused, OSError):
        return None
    finally:
        folder.close()
    name = document.get("name") if document else None
    return name.strip()[:_NAME_MAX_CHARS] if isinstance(name, str) and name.strip() else None


def _is_folder(parent: PinnedDir, name: str) -> bool | None:
    """True for a folder, False for anything else, None when missing."""
    try:
        return stat.S_ISDIR(dir_lstat(parent, name).st_mode)
    except FileNotFoundError:
        return None


def _unread_survey(slug: str, marker: str | None, *, link: bool) -> _Survey:
    """A slug the survey could not read: refused for a link on the way;
    otherwise failed, since the error may pass and the staged copy must stay
    for a retry."""
    return _Survey(
        slug=slug, marker=marker, kind=None, refusal=_UNREADABLE_DETAIL if link else None,
        target_refused=False, shared_exists=False, staged_exists=False, name=slug, unreadable=not link,
    )


def survey_staging(turn: StagingTurn, wanted: Collection[str] | None) -> list[_Survey]:
    """What the staging folder and the shared root hold for each slug of the
    manifest (or of ``wanted`` in it). Runs on the file store's threads."""
    try:
        staging = open_staging(turn.project_path, turn.conversation_id)
    except StagingRefused as exc:
        raise CommitUnavailable(exc.detail) from exc
    if staging is None:
        return []
    try:
        markers = read_manifest(staging)
        slugs = sorted(markers) if wanted is None else sorted(set(wanted) & set(markers))
        surveys: list[_Survey] = []
        with opened_artifacts_root(turn.project_path) as root:
            for slug in slugs:
                refusal, kind = None, None
                if markers[slug] is None:
                    surveys.append(_unread_survey(slug, None, link=False))
                    continue
                try:
                    try:
                        kind = read_base(staging, slug).kind
                    except StagingRefused as exc:
                        refusal = exc.detail
                    staged = _is_folder(staging, slug)
                    shared = _is_folder(root, slug)
                except OSError as exc:
                    # One unreadable slug must not fail the others' commit.
                    logger.warning(
                        "artifact staging survey error", exc_info=True,
                        extra=log_context(conversation_id=turn.conversation_id, artifact_slug=slug),
                    )
                    surveys.append(_unread_survey(slug, markers[slug], link=exc.errno in LINK_ERRNOS))
                    continue
                name = (_name_in(root, slug) if shared else None) or (_name_in(staging, slug) if staged else None)
                if staged is False and refusal is None:
                    refusal = "the staged copy is not a folder"
                surveys.append(_Survey(
                    slug=slug, marker=markers[slug], kind=kind, refusal=refusal,
                    target_refused=shared is False, shared_exists=shared is True, staged_exists=staged is True,
                    name=name or slug,
                ))
        return surveys
    finally:
        staging.close()


def decide(session, *, turn: StagingTurn, surveys: Sequence[_Survey]) -> dict[str, str | SlugCommit]:
    """"existing" or "new" for each slug the turn may write, else its result.
    A new artifact is claimed for the turn's user here, before its folder is
    made. The decision rests on what the server sees: the folder in the
    shared root and the owner row. The staged metadata.json, which the pod's
    code can rewrite, plays no part."""
    existing = [
        s.slug for s in surveys
        if not s.unreadable and s.refusal is None and not s.target_refused and s.staged_exists and s.shared_exists
    ]
    access = effective_source_access(
        session, project_id=turn.project_id, artifacts_base=turn.artifacts_base, slugs=existing, user_id=turn.user_id,
    ) if existing else {}
    decided: dict[str, str | SlugCommit] = {}
    for s in surveys:
        refused = partial(SlugCommit, s.slug, "refused", name=s.name)
        if s.unreadable:
            decided[s.slug] = SlugCommit(s.slug, "failed", name=s.name)
        elif s.refusal is not None:
            decided[s.slug] = refused(reason="invalid_staging", detail=s.refusal)
        elif s.target_refused:
            decided[s.slug] = refused(reason="invalid_target", detail=_TARGET_DETAIL)
        elif not s.staged_exists:
            if s.kind == sc.BASE_KIND_CREATE and not s.shared_exists:
                decided[s.slug] = SlugCommit(s.slug, "unchanged", name=s.name, silent=True)
            else:
                decided[s.slug] = refused(reason="invalid_staging", detail="the staged copy is missing")
        elif s.shared_exists:
            granted = access[s.slug]
            if granted.level == "owner":
                decided[s.slug] = "existing"
            elif granted.recorded:
                decided[s.slug] = refused(reason="not_owner", owner_id=granted.owner_id)
            else:
                decided[s.slug] = refused(reason="no_owner")
        elif s.kind == sc.BASE_KIND_CHECKOUT or s.marker == sc.MARKER_SAVED:
            decided[s.slug] = refused(reason="deleted")
        elif not turn.user_id:
            decided[s.slug] = refused(reason="no_owner")
        else:
            winner = record_artifact_owner(session, turn.project_id, s.slug, turn.user_id, action="create")
            if winner is not None and str(winner) == str(turn.user_id):
                decided[s.slug] = "new"
            elif winner:
                decided[s.slug] = refused(reason="not_owner", owner_id=str(winner))
            else:
                decided[s.slug] = refused(reason="no_owner")
    return decided


def _apply_one(
    turn: StagingTurn, staging: PinnedDir, slug: str, decision: str, name: str,
    lists: PathLists | None, lock_wait_s: float,
) -> SlugCommit:
    created = False
    try:
        with held_slug(turn.conversation_id, slug, wait_s=lock_wait_s):
            base = read_base(staging, slug)
            created = base.kind == sc.BASE_KIND_CREATE
            applied = apply_staged(
                staging=staging, project_path=turn.project_path, slug=slug, base=base,
                lists=lists, expect_existing=decision == "existing",
            )
    except SlugBusy:
        return SlugCommit(slug, "failed", name=name, created=created)
    except StagingRefused as exc:
        return SlugCommit(slug, "refused", reason="invalid_staging", detail=exc.detail, name=name)
    except TargetRefused:
        return SlugCommit(slug, "refused", reason="invalid_target", detail=_TARGET_DETAIL, name=name)
    except ArtifactGone:
        return SlugCommit(slug, "refused", reason="deleted", name=name)
    except Exception:
        # Any error of one slug fails that slug only. The artifact_commit_failed
        # event follows in _log; this line keeps the traceback.
        logger.warning(
            "artifact commit error", exc_info=True,
            extra=log_context(conversation_id=turn.conversation_id, artifact_slug=slug),
        )
        return SlugCommit(slug, "failed", name=name, created=created)
    return SlugCommit(
        slug, applied.status, name=name, skipped=applied.skipped,
        content_changed=applied.content_changed, created=created,
    )


def apply_decided(
    turn: StagingTurn, decided: Mapping[str, str], names: Mapping[str, str],
    requests: Mapping[str, PathLists | None], lock_wait_s: float,
) -> list[SlugCommit]:
    """Apply every slug the decision allowed. Runs on the file store's threads."""
    try:
        staging = open_staging(turn.project_path, turn.conversation_id)
    except StagingRefused as exc:
        staging, missing = None, exc.detail
    else:
        missing = "the staging folder is missing"
    if staging is None:
        return [
            SlugCommit(slug, "refused", reason="invalid_staging", detail=missing, name=names[slug]) for slug in decided
        ]
    try:
        return [
            _apply_one(turn, staging, slug, decision, names[slug], requests.get(slug), lock_wait_s)
            for slug, decision in decided.items()
        ]
    finally:
        staging.close()


def _log(turn: StagingTurn, result: SlugCommit) -> None:
    if result.status not in ("refused", "failed"):
        return
    event = "artifact_commit_refused" if result.status == "refused" else "artifact_commit_failed"
    logger.warning(
        "artifact commit %s", result.status,
        extra={"event": event, "reason": result.reason or result.detail or "error",
               **log_context(conversation_id=turn.conversation_id, artifact_slug=result.slug)},
    )


async def commit_staged(
    turn: StagingTurn, *, requests: Mapping[str, PathLists | None] | None = None,
    lock_wait_s: float, slot_wait_s: float | None = None,
) -> list[SlugCommit]:
    """Commit the turn's staged artifacts and say what happened to each.

    Three steps: read what the staging folder and the shared root hold (file
    store), decide by the owner rows and claim new artifacts (database), and
    apply what is allowed (file store), each slug under its conversation's
    lock (held_slug). ``lock_wait_s`` 0 fails a slug whose lock is held at
    once, as a commit in the middle of a turn must; ``slot_wait_s`` bounds
    the wait for a file store slot the same way. Raises CommitUnavailable
    when the staging folder can't be read or no slot freed in time.
    """
    wanted = None if requests is None else tuple(requests)
    efs = partial(run_efs, scope=turn.scope, deadline=slot_wait_s is not None, slot_wait_s=slot_wait_s)
    try:
        surveys = await efs(partial(survey_staging, turn, wanted))
        if not surveys:
            return []
        # A commit in the middle of a turn waits for the database no longer than for the file store.
        # A cancel here may leave a new artifact's owner row without its folder: harmless, the row comes first anyway.
        async with asyncio.timeout(MID_TURN_DB_WAIT_S if slot_wait_s is not None else None):
            decided = await run_db(partial(decide, turn=turn, surveys=surveys), scope=turn.scope)
    except (FilesystemBusy, DatabaseBusy, OSError, ValueError, TimeoutError) as exc:
        # ValueError: artifact_root_for_base found no project the scope sees.
        raise CommitUnavailable(type(exc).__name__) from exc
    results = [result for result in decided.values() if isinstance(result, SlugCommit)]
    allowed = {slug: decision for slug, decision in decided.items() if isinstance(decision, str)}
    if allowed:
        names = {s.slug: s.name for s in surveys}
        try:
            results.extend(await efs(partial(apply_decided, turn, allowed, names, requests or {}, lock_wait_s)))
        except (FilesystemBusy, OSError):
            results.extend(SlugCommit(slug, "failed", name=names[slug]) for slug in allowed)
    for result in results:
        _log(turn, result)
    return sorted(results, key=lambda result: result.slug)
