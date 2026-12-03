"""Who owns an artifact in organization mode (ENG-2961).

Project-level artifacts roots (ENG-2056) are shared by every member of a
project, so a position in the tree no longer names a creator. The owner of an
artifact under a project root is a server-written row in
``shared_resource_attributions`` (kind ``artifact``), recorded when the turn
that created it ends, or by the one-time startup backfill.

Legacy per-conversation roots (``<project>/conversations/<uuid>/.anton/
artifacts``) keep path-derived ownership. That is a deliberate exception to
"never derive an owner from a directory name": nothing new is written there,
the directory is server-controlled, and on prod those roots hold almost every
artifact created before 2026-09-23.

``metadata.json`` provenance sits on the project-wide writable mount, so any
agent in the project can rewrite it. At runtime it may only DROP a slug from a
turn's claim (``turn_created_slugs``), never grant ownership.
"""
from __future__ import annotations

import hashlib
import logging
import os
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID

from cowork.common.paths import O_NOFOLLOW, O_NONBLOCK, dir_open, pinned_dir
from cowork.models.conversation import Conversation
from cowork.models.project import Project
from cowork.models.shared_resource import SharedResourceAttribution
from cowork.services.artifact_access import ArtifactAccessUnavailable
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifact_roots import (
    _ARTIFACTS_SUBPATH,
    CONVERSATIONS_DIRNAME,
    artifacts_sources_for_project,
    project_artifacts_base,
)
from cowork.services.artifacts import ProjectArtifacts
from cowork.services.shared_resources import ARTIFACT, SharedResourceAccess

logger = logging.getLogger(__name__)

_KEY_MAX_LENGTH = 255  # SharedResourceAttribution.resource_key

OwnerState = Literal["recorded", "legacy_path", "unknown", "local"]

# Keys already reported as `unknown`, so a polled listing logs each one once
# per process instead of on every refresh (deployments run at WARNING).
# Bounded: cleared when it grows past the cap, which at worst repeats a line.
_REPORTED_UNKNOWN: set[tuple[str, str]] = set()
_REPORTED_UNKNOWN_CAP = 10_000


class ArtifactOwnerUnknown(ArtifactAccessUnavailable):
    """No owner is recorded for this artifact, so no one may act as owner."""


@dataclass(frozen=True)
class OwnerResolution:
    owner_user_id: str | None
    state: OwnerState

    @property
    def unknown(self) -> bool:
        return self.state == "unknown"


@dataclass(frozen=True)
class OwnerRequest:
    """One root's slugs whose owners a listing asks for
    (resolve_artifact_owners_by_source)."""

    source: ProjectArtifacts
    slugs: tuple[str, ...]


def artifact_resource_key(project_id, slug: str) -> str:
    """The attribution key of one project-root artifact.

    Slugs may be 255 characters long (`TaskObjectService._unique_slug`), which
    with the project id would overflow the column; a long slug is hashed so the
    claim never fails on length and silently leaves the artifact ownerless.
    """
    key = f"{project_id}/{slug}"
    if len(key) <= _KEY_MAX_LENGTH:
        return key
    digest = hashlib.sha256(slug.encode("utf-8")).hexdigest()
    return f"{project_id}/sha256:{digest}"


def _org_scope(session):
    scope = getattr(session, "scope", None)
    return scope if scope is not None and scope.org_mode else None


def _root_parts(source) -> tuple[str, ...]:
    return tuple(getattr(source, "root_parts", ()) or ())


def _anchored(source, parts: tuple[str, ...]) -> bool:
    anchor = getattr(source, "trusted_anchor", None)
    return anchor is not None and Path(source.base) == Path(anchor).joinpath(*parts)


def project_root_source(project) -> ProjectArtifacts:
    """The project's shared ``<project>/.anton/artifacts`` root, from its row.

    Built directly rather than picked out of `artifacts_sources_for_project`,
    which also lists every legacy conversation root on the shared mount: a
    caller that already knows its base is the project root has nothing to
    discover. It is the same shape `artifact_roots.project_roots` gives that
    root, so `is_project_root` holds for it.
    """
    return ProjectArtifacts(
        base=project_artifacts_base(project.path),
        project_id=str(project.id),
        project_name=project.name,
        trusted_anchor=Path(project.path),
        root_parts=_ARTIFACTS_SUBPATH,
    )


def artifact_root_for_base(session, project_id, artifacts_base) -> ProjectArtifacts | None:
    """The project's root that sits at ``artifacts_base``, or None.

    Raises ``ValueError`` for a project the scope cannot see (the row is read
    through the org scope, so another organization's project is unknown), the
    same as `artifacts_sources_for_project`. The project root needs no
    discovery; only a legacy per-conversation base goes through
    `artifacts_sources_for_project`, which lists the caller's own conversation
    roots on the shared mount and returns nothing for anyone else's.
    """
    project = session.get(Project, UUID(str(project_id)))
    if project is None:
        raise ValueError("Unknown project")
    source = project_root_source(project)
    if Path(source.base) == Path(artifacts_base):
        return source
    return next(
        (
            s
            for s in artifacts_sources_for_project(session, project.id)
            if Path(s.base) == Path(artifacts_base)
        ),
        None,
    )


def is_project_root(source) -> bool:
    """True for the shared ``<project>/.anton/artifacts`` root."""
    parts = _root_parts(source)
    return parts == _ARTIFACTS_SUBPATH and _anchored(source, parts)


def _legacy_conversation_id(source) -> UUID | None:
    """The conversation a legacy root belongs to, or None for any other shape."""
    parts = _root_parts(source)
    if (
        len(parts) != 4
        or parts[0] != CONVERSATIONS_DIRNAME
        or parts[2:] != _ARTIFACTS_SUBPATH
        or not _anchored(source, parts)
    ):
        return None
    try:
        return UUID(parts[1])
    except ValueError:
        return None


def conversation_creator(session, conversation_id, *, project_id=None) -> str | None:
    """``created_by`` of a conversation visible in this scope, or None.

    With ``project_id`` the conversation must also belong to that project: a
    conversation owns artifacts only inside its own project.
    """
    return _creator_in_project(session.get(Conversation, conversation_id), project_id)


def _creator_in_project(conversation: Conversation | None, project_id) -> str | None:
    """``conversation_creator``'s answer for a row already read."""
    if conversation is None:
        return None
    if project_id is not None and str(conversation.project_id) != str(project_id):
        return None
    return conversation.created_by or None


def _report_unknown(project_id, slug: str) -> None:
    key = (str(project_id), slug)
    if key in _REPORTED_UNKNOWN:
        return
    if len(_REPORTED_UNKNOWN) >= _REPORTED_UNKNOWN_CAP:
        _REPORTED_UNKNOWN.clear()
    _REPORTED_UNKNOWN.add(key)
    logger.warning("artifact_owner unknown project=%s slug=%s", project_id, slug)


def resolve_artifact_owners(session, source, slugs: Iterable[str]) -> dict[str, OwnerResolution]:
    """Owner of each slug under one root. Read-only; one query per root."""
    request = OwnerRequest(source=source, slugs=tuple(slugs))
    return resolve_artifact_owners_by_source(session, [request])[0]


def resolve_artifact_owners_by_source(
    session, wanted: Sequence[OwnerRequest]
) -> list[dict[str, OwnerResolution]]:
    """Owner of each slug under each root, in the order of ``wanted``.

    Read-only. Every project root's owners come from one attribution query
    together, and every legacy root's from one conversation query, so a
    listing across the organization's projects reads them once, not once per
    root.
    """
    requests = [
        OwnerRequest(source=request.source, slugs=tuple(dict.fromkeys(request.slugs)))
        for request in wanted
    ]
    if _org_scope(session) is None:
        user_id = getattr(getattr(session, "scope", None), "user_id", None)
        return [
            {slug: OwnerResolution(user_id, "local") for slug in request.slugs}
            for request in requests
        ]

    keys = [
        artifact_resource_key(request.source.project_id, slug)
        for request in requests
        if _reads_recorded_owners(request.source)
        for slug in request.slugs
    ]
    recorded: dict[str, str] = {}
    if keys:
        rows = session.exec(
            session.select(SharedResourceAttribution).where(
                SharedResourceAttribution.resource_kind == ARTIFACT,
                SharedResourceAttribution.resource_key.in_(keys),
            )
        ).all()
        recorded = {
            row.resource_key: row.created_by_id
            for row in rows
            if row.created_by_id and not row.pending_claim_token
        }
    legacy_ids = {
        conversation_id
        for request in requests
        if request.slugs
        and (conversation_id := _legacy_conversation_id(request.source)) is not None
    }
    conversations: dict[UUID, Conversation] = {}
    if legacy_ids:
        # Through the scope, as conversation_creator's get reads them.
        conversations = {
            conversation.id: conversation
            for conversation in session.exec(
                session.select(Conversation).where(Conversation.id.in_(legacy_ids))
            ).all()
        }
    return [_resolve_in_root(request, recorded, conversations) for request in requests]


def _reads_recorded_owners(source) -> bool:
    """Whether a root's owners are its artifacts' attribution rows: the
    project root's, and no legacy or unanchored root's."""
    return bool(
        source.project_id
        and _legacy_conversation_id(source) is None
        and is_project_root(source)
    )


def _resolve_in_root(
    request: OwnerRequest,
    recorded: dict[str, str],
    conversations: dict[UUID, Conversation],
) -> dict[str, OwnerResolution]:
    """One root's owners, given every recorded owner by key and every legacy
    root's conversation by id."""
    source, slugs = request.source, request.slugs
    if not slugs:
        return {}

    conversation_id = _legacy_conversation_id(source)
    if conversation_id is not None:
        owner = _creator_in_project(conversations.get(conversation_id), source.project_id)
        state: OwnerState = "legacy_path" if owner else "unknown"
        return {slug: OwnerResolution(owner, state) for slug in slugs}

    if not _reads_recorded_owners(source):
        if source.project_id and getattr(source, "trusted_anchor", None) is None:
            # Every org root built by `artifact_roots.project_roots` carries an
            # anchor; one without it resolves `unknown` for every artifact.
            logger.error(
                "artifact_owner source without trusted_anchor project=%s base=%s",
                source.project_id, source.base,
            )
        return {slug: OwnerResolution(None, "unknown") for slug in slugs}

    resolutions: dict[str, OwnerResolution] = {}
    for slug in slugs:
        owner = recorded.get(artifact_resource_key(source.project_id, slug))
        if owner:
            resolutions[slug] = OwnerResolution(owner, "recorded")
        else:
            _report_unknown(source.project_id, slug)
            resolutions[slug] = OwnerResolution(None, "unknown")
    return resolutions


def resolve_artifact_owner(session, source, slug: str) -> OwnerResolution:
    return resolve_artifact_owners(session, source, [slug])[slug]


def record_artifact_owner(
    session, project_id, slug: str, owner_user_id: str | None, *, action: str
) -> str | None:
    """Claim ``slug`` for ``owner_user_id``; the first writer wins.

    Returns the owner actually recorded, which differs from the argument when
    another writer got there first. None outside org mode or without an owner.
    """
    if _org_scope(session) is None or not owner_user_id or not project_id:
        return None
    row, _created = SharedResourceAccess(session).claim_as(
        ARTIFACT,
        artifact_resource_key(project_id, slug),
        creator_id=str(owner_user_id),
        action=action,
    )
    winner = row.created_by_id if row is not None else None
    if winner and winner != str(owner_user_id):
        logger.warning(
            "artifact_owner conflict project=%s slug=%s kept=%s rejected=%s",
            project_id, slug, winner, owner_user_id,
        )
    return winner


#: The actor the server records when it moves an owner record with no
#: person behind the request. Records are removed only by explicit server
#: deletions; a folder removed outside the server keeps its record.
SERVER_ACTOR = "cowork-server"


def turn_clock(session) -> datetime:
    """When a turn starts, for replace_stale_artifact_owner: the earlier of the
    database clock (an owner row's created_at) and this server's (rekey's
    modified_at), so skew only ever makes the check stricter."""
    import sqlalchemy as sa

    from cowork.db.scoped import ScopedSelect

    # No table, so nothing for the scope to filter: just the database's clock.
    db_now = session.exec(ScopedSelect(sa.select(sa.func.now(type_=sa.DateTime(timezone=True))))).one()
    db_now = db_now if isinstance(db_now, (datetime, str)) else db_now[0]
    if isinstance(db_now, str):
        db_now = datetime.fromisoformat(db_now)
    return min(_aware(db_now), datetime.now(timezone.utc))


def _aware(when: datetime | None) -> datetime | None:
    if when is None:
        return None
    return when if when.tzinfo is not None else when.replace(tzinfo=timezone.utc)


def replace_stale_artifact_owner(
    session, project_id, slug: str, owner_user_id: str | None, *, turn_started_at: datetime, action: str
) -> str | None:
    """record_artifact_owner at a turn end, for a folder absent from the turn's
    before-snapshot: another person's row whose created_at and modified_at
    (rekey moves it) both precede the turn's start named a folder since gone,
    and is replaced. Never decided from metadata.json."""
    if _org_scope(session) is None or not owner_user_id or not project_id:
        return None
    access = SharedResourceAccess(session)
    key = artifact_resource_key(project_id, slug)
    row = access._find(ARTIFACT, key)
    if row is not None and row.created_by_id != str(owner_user_id) and not row.pending_claim_token:
        stamps = [stamp for stamp in (_aware(row.created_at), _aware(row.modified_at)) if stamp is not None]
        if stamps and max(stamps) < turn_started_at:
            logger.warning(
                "artifact_owner_replaced_stale project=%s slug=%s kept=%s new=%s",
                project_id, slug, row.created_by_id, owner_user_id,
                extra={
                    "event": "artifact_owner_replaced_stale", "project_id": str(project_id), "artifact_slug": slug,
                    "previous_owner": row.created_by_id, "owner_user_id": str(owner_user_id),
                },
            )
            access.delete_as(ARTIFACT, key, actor_id=str(owner_user_id))
    return record_artifact_owner(session, project_id, slug, owner_user_id, action=action)


class ArtifactOwnerKeyTaken(RuntimeError):
    """The destination address already has an owner record (a claim whose
    folder isn't made yet, say), so the record doesn't move over it."""


def rekey_artifact_owner(
    session, source, old_slug: str, new_project_id, new_slug: str, *, actor_id: str
) -> bool:
    """Carry ownership along when a task moves an artifact to another project.
    Refuses (ArtifactOwnerKeyTaken) when a record already sits at the new
    address, which rekey_as would drop as stale (ENG-4337)."""
    if _org_scope(session) is None or not is_project_root(source) or not source.project_id:
        return False
    access = SharedResourceAccess(session)
    new_key = artifact_resource_key(new_project_id, new_slug)
    if access._find(ARTIFACT, new_key) is not None:
        raise ArtifactOwnerKeyTaken(new_key)
    row = access.rekey_as(
        ARTIFACT,
        artifact_resource_key(source.project_id, old_slug),
        new_key,
        actor_id=actor_id,
    )
    return row is not None


def forget_artifact_owner(session, source, slug: str, *, actor_id: str) -> bool:
    """Drop ownership of a deleted project-root artifact. Legacy roots have none."""
    if _org_scope(session) is None or not is_project_root(source) or not source.project_id:
        return False
    return SharedResourceAccess(session).delete_as(
        ARTIFACT, artifact_resource_key(source.project_id, slug), actor_id=actor_id
    )


def provenance_origin(folder: Path) -> UUID | None:
    """``provenance[0].conversation`` of one artifact folder, or None.

    The folder and its ``metadata.json`` are opened without following links,
    so a link planted on the shared mount cannot point the server at a file
    outside the project. ``metadata.json`` is opened ``O_NONBLOCK`` too, so a
    FIFO in its place opens at once and reads as None, as any file that is
    not a regular file does. Never raises.
    """
    try:
        with pinned_dir(folder, nofollow_base=True) as pinned:
            fd = dir_open(pinned, "metadata.json", os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    return None
                with os.fdopen(fd, "r", encoding="utf-8") as handle:
                    fd = -1
                    data = ArtifactMetadata.parse(handle.read())
            finally:
                if fd >= 0:
                    os.close(fd)
    except (OSError, ValueError):
        return None
    from cowork.services.artifacts import origin_conversation_id

    raw = origin_conversation_id(data)
    try:
        return UUID(raw) if raw else None
    except ValueError:
        return None


def turn_created_slugs(
    base,
    before_slugs: set[str],
    conversation_id,
    *,
    after: set[str] | None = None,
    accept_unattributed: bool = False,
) -> set[str]:
    """Slugs that appeared during this turn AND name it as their creator.

    A drop-only filter: every conversation in a project shares one artifacts
    root, so a folder that merely appeared may be a concurrent sibling turn's
    (ENG-1933). Anton's artifact tools record the cowork conversation id first
    in ``provenance``; rewriting it can only remove a slug from this turn, never
    add one, because the slug must also have appeared in this turn's window.

    ``accept_unattributed`` is for a turn that did not finish cleanly (Stop,
    cancel, failure). Anton writes ``metadata.json`` with an empty provenance
    first and appends this turn's entry right after, so a turn cut short in
    between leaves a folder with no provenance at all; dropping it would leave
    it ownerless forever. Such a slug is then kept, while one naming another
    conversation is still dropped. The only way this claims a sibling's folder
    is a Stop that coincides with a parallel sibling turn caught in that same
    window, which is why a cleanly completed turn never accepts one.

    ``after`` is the caller's post-turn listing of ``base``; given, the root is
    not listed again.

    Never raises: it runs inside a turn's ``finally``.
    """
    try:
        expected = UUID(str(conversation_id))
        if after is None:
            from cowork.services.artifact_identity import artifact_folders_below

            listing = artifact_folders_below(base=Path(base))
            if listing.base_error is not None:
                raise listing.base_error
            after = listing.found
        appeared = set(after) - set(before_slugs or ())
        kept: set[str] = set()
        for slug in sorted(appeared):
            origin = provenance_origin(Path(base) / slug)
            if origin == expected:
                kept.add(slug)
                continue
            if origin is None and accept_unattributed:
                logger.info(
                    "artifact_attribution accepted slug=%s reason=unfinished_turn", slug
                )
                kept.add(slug)
                continue
            reason = "no_provenance" if origin is None else "foreign_provenance"
            logger.info("artifact_attribution skipped slug=%s reason=%s", slug, reason)
        return kept
    except Exception:
        # ERROR, not WARNING: WARNING is kept for write-time conflicts and the
        # backfill summary, and reaching this means a bug or an unreadable root.
        logger.error("artifact attribution failed; claiming nothing this turn", exc_info=True)
        return set()
