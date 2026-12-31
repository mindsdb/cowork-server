"""Which artifacts of a shared project a member sees in the app (ENG-4337).

Sharing a project shares none of its artifacts: a member other than the owner
sees one only when the artifact's own sharing includes them.

1. The owner always sees their own.
2. "Only me", password and unpublished artifacts are the owner's alone; a
   password opens the link, not the app. Public ones are seen by everyone.
3. For a restricted one, or one whose owner's choice isn't recorded, MindsHub's
   rule decides. No rule, or no answer, hides it.

Settled in two halves, so no pooled connection waits on MindsHub: ``settle``
reads the database, then ``ask`` calls MindsHub about what is left.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Mapping
from typing import Generic, NamedTuple, TypeVar
from uuid import UUID

from starlette.concurrency import run_in_threadpool

from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.artifact_identity import ArtifactIdentity
from cowork.models.artifact_location import ArtifactLocation
from cowork.models.artifact_owner_choice import AccessMode, ArtifactOwnerChoice
from cowork.models.conversation import Conversation
from cowork.services.artifact_access import (
    ArtifactAccessRefused,
    ArtifactAccessUnavailable,
    allowed_artifacts,
)
from cowork.services.artifact_locations import Location
from cowork.services.artifact_ownership import OwnerRequest, OwnerResolution, resolve_artifact_owners_by_source
from cowork.services.artifacts import ProjectArtifacts
from cowork.services.held_artifact_roots import HeldRoot
from cowork.services.mindshub_client import canonical_uuid

logger = logging.getLogger(__name__)

K = TypeVar("K", bound=Hashable)

_EVERYONE = frozenset({AccessMode.PUBLIC.value, AccessMode.WEBSITE.value})


class ArtifactFacts(NamedTuple):
    """What the caller found out about one artifact folder. ``origin`` is the
    conversation its metadata says created it, read only when the owner is
    unknown: a turn records the owner when it ends."""

    artifact_id: str
    owner: OwnerResolution
    origin: UUID | str | None = None
    # Where the folder is, so a copy that kept its original's id is told apart.
    location: Location | None = None


class Settled(NamedTuple, Generic[K]):
    """The database's answer: what is hidden, and MindsHub's key of each
    artifact its rule decides."""

    hidden: frozenset[K] = frozenset()
    ask: Mapping[K, str] = {}


class Seen(NamedTuple, Generic[K]):
    """What the caller doesn't see, and which artifacts of others they may
    comment on: those MindsHub's rule shares with them. A public artifact has
    no rule, so nobody else comments on it."""

    hidden: frozenset[K] = frozenset()
    shared: frozenset[K] = frozenset()


def _uuid_hex(value: object) -> str | None:
    canonical = canonical_uuid(value)
    return UUID(canonical).hex if canonical else None


def settle(session: ScopedSession, artifacts: Mapping[K, ArtifactFacts]) -> Settled[K]:
    """What the database alone decides. Hides nothing outside MindsHub mode,
    or for a scope with no person."""
    scope = session.scope
    if not scope.org_mode or not scope.user_id:
        return Settled()
    me = canonical_uuid(scope.user_id)
    others = {
        key: facts for key, facts in artifacts.items()
        if facts.owner.owner_user_id is None or canonical_uuid(facts.owner.owner_user_id) != me
    }
    mine = _made_by_me(session, others, me=me)
    others = {key: facts for key, facts in others.items() if key not in mine}
    if not others:
        return Settled()

    identities = _identities(session, {_uuid_hex(facts.artifact_id) for facts in others.values()})
    recorded_at = _locations(session, {_uuid_hex(facts.artifact_id) for facts in others.values()})
    choices = _choices(session, {row.canonical_artifact_id for row in identities.values()})
    hidden: set[K] = set()
    asked: dict[K, str] = {}
    for key, facts in others.items():
        identity = identities.get(_uuid_hex(facts.artifact_id))
        bound_to = canonical_uuid(identity.owner_keycloak_id) if identity else None
        if facts.owner.owner_user_id is None and bound_to == me and me is not None:
            continue
        # The id sits in a file agents can write, so an id bound to someone
        # other than the folder's owner says nothing about this folder.
        if identity is None or (
            facts.owner.owner_user_id is not None and bound_to != canonical_uuid(facts.owner.owner_user_id)
        ):
            hidden.add(key)
            continue
        # A copied folder keeps its original's id, and none of its sharing.
        held_at = recorded_at.get(_uuid_hex(facts.artifact_id))
        if facts.location is not None and held_at is not None and (
            held_at.conflicted or Location(held_at.project_id, held_at.conversation_id, held_at.slug) != facts.location
        ):
            hidden.add(key)
            continue
        choice = choices.get(identity.canonical_artifact_id)
        if choice is not None and (
            choice.owner_only or not choice.published or choice.access_mode == AccessMode.PASSWORD.value
        ):
            hidden.add(key)
        elif choice is None or choice.access_mode not in _EVERYONE:
            asked[key] = identity.canonical_artifact_id
    return Settled(frozenset(hidden), asked)


def _made_by_me(session: ScopedSession, others: Mapping[K, ArtifactFacts], *, me: str | None) -> set[K]:
    """The ownerless ones a conversation of the caller's created, so nobody
    loses sight of their own artifact while the turn making it runs."""
    origins = {
        key: UUID(origin) for key, facts in others.items()
        if facts.owner.owner_user_id is None and (origin := canonical_uuid(facts.origin))
    }
    if not origins or me is None:
        return set()
    created_by = {
        row.id: canonical_uuid(row.created_by)
        for row in session.exec(
            session.select(Conversation).where(Conversation.id.in_(set(origins.values())))  # type: ignore[attr-defined]
        ).all()
    }
    return {key for key, origin in origins.items() if created_by.get(origin) == me}


def _identities(session: ScopedSession, local_ids: set[str | None]) -> dict[str | None, ArtifactIdentity]:
    wanted = [local_id for local_id in local_ids if local_id]
    if not wanted:
        return {}
    rows = session.exec(
        session.select(ArtifactIdentity).where(
            ArtifactIdentity.local_artifact_id.in_(wanted)  # type: ignore[attr-defined]
        )
    ).all()
    return {row.local_artifact_id: row for row in rows if row.canonical_artifact_id}


def _locations(session: ScopedSession, local_ids: set[str | None]) -> dict[str, ArtifactLocation]:
    wanted = [local_id for local_id in local_ids if local_id]
    if not wanted:
        return {}
    rows = session.exec(
        session.select(ArtifactLocation).where(ArtifactLocation.artifact_id.in_(wanted))  # type: ignore[attr-defined]
    ).all()
    return {row.artifact_id: row for row in rows}


def _choices(session: ScopedSession, keys: set[str]) -> dict[str, ArtifactOwnerChoice]:
    if not keys:
        return {}
    rows = session.exec(
        session.select(ArtifactOwnerChoice).where(
            ArtifactOwnerChoice.artifact_key.in_(keys)  # type: ignore[attr-defined]
        )
    ).all()
    return {row.artifact_key: row for row in rows}


def hidden_by_records(
    session: ScopedSession, roots: Mapping[HeldRoot, ProjectArtifacts]
) -> Settled[Location]:
    """``settle`` for every artifact in ``roots`` with a location row and a
    recorded owner, opening no folder. For a list that hidden artifacts left
    short: what this leaves out, the list opens and settles as usual. That
    includes a folder two rows name, since one of them is stale."""
    rows = session.exec(
        session.select(ArtifactLocation).where(
            ArtifactLocation.project_id.in_({root.project_id for root in roots}),  # type: ignore[attr-defined]
            ArtifactLocation.conflicted.is_(False),  # type: ignore[attr-defined]
        )
    ).all()
    named: dict[HeldRoot, dict[str, list[str]]] = {}
    for row in rows:
        root = HeldRoot(row.project_id, row.conversation_id)
        if root in roots:
            named.setdefault(root, {}).setdefault(row.slug, []).append(row.artifact_id)
    ids = {
        root: {slug: held[0] for slug, held in slugs.items() if len(held) == 1} for root, slugs in named.items()
    }
    owners = resolve_artifact_owners_by_source(
        session, [OwnerRequest(source=roots[root], slugs=tuple(held)) for root, held in ids.items()]
    )
    return settle(
        session,
        {
            Location(root.project_id, root.conversation_id, slug): ArtifactFacts(held[slug], owner)
            for (root, held), resolved in zip(ids.items(), owners, strict=True)
            for slug, owner in resolved.items()
            # An ownerless one may be the caller's own, which its metadata says.
            if not owner.unknown
        },
    )


def ask(settled: Settled[K], *, scope: TenantScope) -> Seen[K]:
    """``settled`` completed with MindsHub's answer about the rest. Blocking."""
    if not settled.ask:
        return Seen(settled.hidden)
    try:
        allowed = allowed_artifacts(set(settled.ask.values()), scope=scope)
    except (ArtifactAccessUnavailable, ArtifactAccessRefused):
        logger.warning(
            "Hiding artifacts whose sharing could not be read",
            exc_info=True,
            extra={"event": "artifact_visibility_unavailable", "artifact_count": len(settled.ask)},
        )
        allowed = set()
    shared = frozenset(key for key, name in settled.ask.items() if name in allowed)
    return Seen(settled.hidden | (settled.ask.keys() - shared), shared)


async def ask_off_loop(settled: Settled[K], *, scope: TenantScope) -> Seen[K]:
    """``ask`` on a worker thread, or at once when nothing is left to ask."""
    if not settled.ask:
        return Seen(settled.hidden)
    return await run_in_threadpool(ask, settled, scope=scope)
