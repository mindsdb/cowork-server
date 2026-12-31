"""Authorization and authorship for organization-shared resources.

The gateway remains the source of role vocabulary.  This module only consumes
the trusted ``Principal`` and the existing ``can_manage_org`` adapter; it does
not invent local admin roles.  Local/desktop mode keeps its single-user
behavior and does not write audit rows.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
from threading import Lock, RLock
import time
from typing import Any, NamedTuple
from uuid import UUID, uuid4

import sqlalchemy as sa
from fastapi import HTTPException, status
from sqlalchemy.pool import NullPool

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession
from cowork.models.shared_resource import (
    SharedResourceAttribution,
    SharedResourceMutation,
)
from cowork.principal import Principal, can_manage_org
from cowork.schemas.shared_resources import AttributionActor, ResourceAttribution


PROJECT = "project"
SKILL = "skill"
PROJECT_MEMORY = "project_memory"
PROJECT_INSTRUCTIONS = "project_instructions"
SKILL_PROJECT_REFERENCES = "skill_project_references"
ARTIFACT = "artifact"
# One person's ``personal-<project>`` for one source project: its find-or-create
# (project_give_back.personal_project_for), so two give-backs never make two.
PERSONAL_PROJECT = "personal_project"
# The audit action of a change to who a skill, a project or an artifact is
# shared with, or with which roles.
SHARE_ACTION = "share"
CLAIM_TTL = timedelta(minutes=5)
RESOURCE_LOCK_TIMEOUT_SECONDS = 10.0
ADVISORY_LOCK_RETRY_SECONDS = 0.05


class ResourceDeletion(NamedTuple):
    """One resource in a deletion cascade: the row to drop and its audit action.

    A ``NamedTuple`` rather than a bare 3-tuple so the cascade reads as named
    fields on both sides of the service boundary, and rather than a pydantic
    model because nothing here is validated or serialized.
    """

    kind: str
    key: str
    action: str


@dataclass(frozen=True)
class AttributionSnapshot:
    """One attribution row's values, copied out of the ORM row.

    A listing reads every row of a kind at once and keeps these values, not
    the rows, so the listing leaves no row in the session's identity map and
    every later read in the request (``_find``) asks the database.
    """

    created_by_id: str | None
    updated_by_id: str | None
    modified_at: datetime | None
    pending_claim_token: str | None
    pending_claim_expires_at: datetime | None

    @classmethod
    def of(cls, row: SharedResourceAttribution) -> AttributionSnapshot:
        return cls(
            created_by_id=row.created_by_id,
            updated_by_id=row.updated_by_id,
            modified_at=row.modified_at,
            pending_claim_token=row.pending_claim_token,
            pending_claim_expires_at=row.pending_claim_expires_at,
        )

    @property
    def pending(self) -> bool:
        return bool(self.pending_claim_token)

    def may_be_recoverable(self) -> bool:
        """Whether this row might hold an expired claim.

        A false answer is authoritative: no pending claim, or a lease that has
        not run out yet, means there is nothing to recover. A true answer is
        only a hint, and ``recover_stale_claim`` re-decides under the
        coordination lock.
        """
        if not self.pending_claim_token:
            return False
        expires_at = self.pending_claim_expires_at
        if expires_at is None:
            return True
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        return expires_at <= datetime.now(timezone.utc)


class _KeyedProcessLock:
    """One resource key's in-process lock plus the number of threads on it.

    ``users`` counts the threads holding or waiting for ``lock``, which is what
    lets the registry discard an entry nobody is inside. Without that count the
    registry kept one ``RLock`` forever for every resource key the process ever
    touched, deleted resources included.
    """

    __slots__ = ("lock", "users")

    def __init__(self) -> None:
        self.lock = RLock()
        self.users = 0


_PROCESS_LOCKS: dict[tuple[str, str, str], _KeyedProcessLock] = {}
_PROCESS_LOCKS_GUARD = Lock()
_DATABASE_LOCK_ENGINES: dict[object, Any] = {}
_DATABASE_LOCK_ENGINES_GUARD = Lock()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _next_modified_at(previous: datetime | None) -> datetime:
    """Return a UTC timestamp strictly newer than the persisted value."""
    now = _utc_now()
    if previous is None:
        return now
    previous_utc = (
        previous.replace(tzinfo=timezone.utc)
        if previous.tzinfo is None
        else previous.astimezone(timezone.utc)
    )
    if now <= previous_utc:
        return previous_utc + timedelta(microseconds=1)
    return now


@contextmanager
def _process_lock(
    org_id: str,
    kind: str,
    key: str,
    *,
    timeout: float,
) -> Iterator[None]:
    """Hold the process-wide lock for one resource key, then release its entry.

    Registering and discarding both happen under the registry guard, and an
    entry is only discarded once its last user has released the lock. So a key
    that is held or waited on always keeps its entry, and two threads can never
    serialize on two different locks for the same key.
    """
    identity = (org_id, kind, key)
    with _PROCESS_LOCKS_GUARD:
        entry = _PROCESS_LOCKS.get(identity)
        if entry is None:
            entry = _KeyedProcessLock()
            _PROCESS_LOCKS[identity] = entry
        entry.users += 1
    try:
        if not entry.lock.acquire(timeout=timeout):
            raise _resource_busy()
        try:
            yield
        finally:
            entry.lock.release()
    finally:
        with _PROCESS_LOCKS_GUARD:
            entry.users -= 1
            if entry.users == 0 and _PROCESS_LOCKS.get(identity) is entry:
                del _PROCESS_LOCKS[identity]


def _resource_busy() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="The resource is busy; retry the request",
    )


def advisory_lock_key(identity: bytes) -> int:
    """The signed 64-bit PostgreSQL advisory-lock key for one identity."""
    return int.from_bytes(
        hashlib.blake2b(identity, digest_size=8).digest(),
        byteorder="big",
        signed=True,
    )


def _database_lock_engine(bind: Any) -> Any:
    """Return an unpooled engine reserved for session advisory locks.

    ORM sessions and advisory locks have opposite acquisition orders across
    request flows. Keeping advisory connections outside the ORM QueuePool
    prevents those flows from filling that pool while each waits for a second
    slot. ``NullPool`` also makes closing the outer lock connection release the
    physical PostgreSQL session immediately.
    """
    url = bind.url
    with _DATABASE_LOCK_ENGINES_GUARD:
        engine = _DATABASE_LOCK_ENGINES.get(url)
        if engine is None:
            settings = get_app_settings()
            engine = sa.create_engine(
                url,
                poolclass=NullPool,
                pool_pre_ping=settings.database.pool_pre_ping,
                isolation_level="AUTOCOMMIT",
                hide_parameters=True,
                connect_args={
                    "connect_timeout": max(
                        1,
                        min(10, settings.database.pool_timeout),
                    )
                },
            )
            _DATABASE_LOCK_ENGINES[url] = engine
        return engine


class _DatabaseResourceLocks:
    """One request's cross-replica locks on one dedicated connection.

    PostgreSQL session advisory locks survive commits made by the request's ORM
    session. Nested project cascades share one unpooled lock connection rather
    than opening one connection per project child. SQLite tests/local mode use
    only the keyed process lock.
    """

    def __init__(self, session: ScopedSession) -> None:
        self.session = session
        self.connection: Any | None = None

    @contextmanager
    def lock(
        self,
        org_id: str,
        kind: str,
        key: str,
        *,
        deadline: float | None = None,
    ) -> Iterator[None]:
        bind = self.session.get_bind()
        if bind.dialect.name != "postgresql":
            yield
            return

        if deadline is None:
            deadline = time.monotonic() + RESOURCE_LOCK_TIMEOUT_SECONDS
        owns_connection = self.connection is None
        connection = self.connection or _database_lock_engine(bind).connect()
        if owns_connection:
            self.connection = connection
        lock_key = advisory_lock_key(f"{org_id}\0{kind}\0{key}".encode())
        acquired = False
        try:
            while True:
                acquired = bool(
                    connection.execute(
                        sa.text("SELECT pg_try_advisory_lock(:lock_key)"),
                        {"lock_key": lock_key},
                    ).scalar()
                )
                if acquired:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _resource_busy()
                time.sleep(min(ADVISORY_LOCK_RETRY_SECONDS, remaining))
            yield
        finally:
            try:
                if acquired:
                    connection.execute(
                        sa.text("SELECT pg_advisory_unlock(:lock_key)"),
                        {"lock_key": lock_key},
                    )
            finally:
                if owns_connection:
                    self.connection = None
                    connection.close()


def project_resource_key(project_id: UUID | str) -> str:
    return str(project_id)


def project_memory_resource_key(project_id: UUID | str, slot: str) -> str:
    return f"{project_id}:{slot}"


def actor_payload(user_id: str | None, email: str | None) -> AttributionActor | None:
    """One attribution actor.

    ``email`` is only ever the viewer's own address. Rows store an id and no
    address, so another member's email is never read back out of the database.
    """
    if not user_id:
        return None
    return AttributionActor(user_id=user_id, email=email or "")


class SharedResourceAccess:
    """One request's shared-resource policy and audit writer."""

    def __init__(
        self,
        session: ScopedSession,
        principal: Principal | None = None,
    ) -> None:
        self.session = session
        self.principal = principal
        self._database_locks = _DatabaseResourceLocks(session)

    @property
    def org_mode(self) -> bool:
        return self.session.scope.org_mode

    @property
    def actor_id(self) -> str | None:
        return self.session.scope.user_id

    def _email_if_self(self, user_id: str | None) -> str | None:
        """The viewer's own address, or None for anyone else.

        Attribution must not disclose another member's email. The frontend
        falls back to the user id for every other actor.
        """
        if user_id and user_id == self.actor_id:
            return self.actor_email
        return None

    @property
    def actor_email(self) -> str | None:
        if not self._principal_matches_scope():
            return None
        return self.principal.email or None

    @property
    def is_admin(self) -> bool:
        return self._principal_matches_scope() and can_manage_org(self.principal)

    @property
    def has_trusted_actor(self) -> bool:
        return not self.org_mode or self._principal_matches_scope()

    def _principal_matches_scope(self) -> bool:
        principal = self.principal
        scope = self.session.scope
        return bool(
            isinstance(principal, Principal)
            and principal.user_id == scope.user_id
            and principal.org_id == scope.org_id
        )

    def can_change(self, creator_id: str | None) -> bool:
        """Creator or org admin; unattributed legacy resources are admin-only."""
        if not self.org_mode:
            return True
        if not self._principal_matches_scope():
            return False
        return self.is_admin or bool(
            creator_id and self.actor_id and creator_id == self.actor_id
        )

    def can_change_project(self, project, *, creator_id: str | None = None, audience=None) -> bool:
        """Whether the caller may rename, delete or reconfigure ``project``.
        In MindsHub mode its owner alone (ENG-4943): a project is private
        until shared, and an admin gets no extra access to one. A project
        nobody owns (one from before creators were recorded) stays an org
        admin's to change, as before, so it never becomes stuck. ``audience``
        is the project's, when the caller already read it (a listing reads
        every project's in one query). Elsewhere its creator or an org admin,
        as can_change, with ``creator_id`` (the attribution's) before the
        row's."""
        from cowork.services.project_access import current_viewer, project_audience, visibility_applies

        if visibility_applies(self.session.scope):
            if not self._principal_matches_scope():
                return False
            audience = audience or project_audience(self.session, project)
            if audience.owner_user_id is None:
                return self.is_admin
            return current_viewer(self.session.scope).owns(audience)
        return self.can_change(creator_id or project.created_by)

    def can_edit_project_instructions(self, project, *, audience=None) -> bool:
        """Whether the caller may change ``project``'s instructions. In
        MindsHub mode its owner or an editor (ENG-5283,
        cowork.services.project_access.edits_project), for the request's own
        person only, except on the org's General, where an org admin alone
        may (project_access.instructions_take_an_admin). Elsewhere its
        creator or an org admin, as can_change. ``audience`` is the
        project's, when the caller already read it."""
        from cowork.services.project_access import (
            edits_project,
            instructions_take_an_admin,
            visibility_applies,
        )

        if visibility_applies(self.session.scope):
            if not self._principal_matches_scope():
                return False
            if instructions_take_an_admin(project):
                return self.is_admin
            return edits_project(self.session, project, audience=audience)
        return self.can_change(project.created_by)

    def require_change_project(self, project, *, detail: str, creator_id: str | None = None) -> None:
        if not self.can_change_project(project, creator_id=creator_id):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=detail)

    def require_actor(self) -> None:
        if self.org_mode:
            self._require_actor()

    def require_change(self, creator_id: str | None, *, detail: str) -> None:
        if not self.can_change(creator_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=detail,
            )

    def attribution(
        self,
        kind: str,
        key: str,
        *,
        fallback_creator_id: str | None = None,
        fallback_modified_at: datetime | None = None,
    ) -> ResourceAttribution:
        return self.attribution_of(
            self.snapshot(kind, key) if self.org_mode else None,
            fallback_creator_id=fallback_creator_id,
            fallback_modified_at=fallback_modified_at,
        )

    def attribution_of(
        self,
        snapshot: AttributionSnapshot | None,
        *,
        fallback_creator_id: str | None = None,
        fallback_modified_at: datetime | None = None,
    ) -> ResourceAttribution:
        """``attribution`` for a row already read, as ``snapshots`` returns it."""
        if not self.org_mode:
            # Nobody else's authorship to report. Outside org mode no claim row
            # exists, and the only ids a fallback can carry are the caller's
            # own (creator_id answers actor_id there, built-ins included) or
            # the creator of a row in the caller's own partition. On a
            # trusted-identity deployment Principal carries an email only
            # where the live-apps overlay sends X-User-Email, and only
            # cowork.services.live_apps reads it there, so nothing here names
            # anyone outside org mode. The desktop has no actor at all, so it
            # reports none either way.
            return ResourceAttribution(
                created_by=None,
                last_modified_by=None,
                last_modified_at=fallback_modified_at,
            )
        if snapshot is not None:
            if snapshot.pending:
                return ResourceAttribution(
                    created_by=None,
                    last_modified_by=None,
                    last_modified_at=None,
                )
            return ResourceAttribution(
                created_by=actor_payload(
                    snapshot.created_by_id, self._email_if_self(snapshot.created_by_id)
                ),
                last_modified_by=actor_payload(
                    snapshot.updated_by_id, self._email_if_self(snapshot.updated_by_id)
                ),
                last_modified_at=snapshot.modified_at,
            )
        return ResourceAttribution(
            created_by=actor_payload(
                fallback_creator_id, self._email_if_self(fallback_creator_id)
            ),
            last_modified_by=None,
            last_modified_at=fallback_modified_at,
        )

    def creator_id(
        self,
        kind: str,
        key: str,
        *,
        fallback: str | None = None,
    ) -> str | None:
        return self.creator_id_of(
            self.snapshot(kind, key) if self.org_mode else None, fallback=fallback
        )

    def creator_id_of(
        self,
        snapshot: AttributionSnapshot | None,
        *,
        fallback: str | None = None,
    ) -> str | None:
        """``creator_id`` for a row already read, as ``snapshots`` returns it."""
        if not self.org_mode:
            return self.actor_id or fallback
        return snapshot.created_by_id if snapshot is not None else fallback

    def has_attribution(self, kind: str, key: str) -> bool:
        return self.org_mode and self._find(kind, key) is not None

    def claim_is_pending(self, kind: str, key: str) -> bool:
        snapshot = self.snapshot(kind, key) if self.org_mode else None
        return snapshot is not None and snapshot.pending

    def listed_snapshot(
        self,
        kind: str,
        key: str,
        snapshots: Mapping[str, AttributionSnapshot] | None,
    ) -> AttributionSnapshot | None:
        """The row of ``key`` as a listing read it (``snapshots``), or read
        now without one. None outside org mode, where no row exists."""
        if not self.org_mode:
            return None
        if snapshots is not None:
            return snapshots.get(key)
        return self.snapshot(kind, key)

    def snapshot(self, kind: str, key: str) -> AttributionSnapshot | None:
        """The attribution row of ``key``, copied out of the session."""
        row = self._find(kind, key)
        return AttributionSnapshot.of(row) if row is not None else None

    def snapshots(self, kind: str) -> dict[str, AttributionSnapshot]:
        """Every attribution row of ``kind`` in the org, by key, in one query.

        A listing reads these once instead of one row per resource. Empty
        outside org mode, where no attribution row exists.
        """
        if not self.org_mode:
            return {}
        rows = self.session.exec(
            self.session.select(SharedResourceAttribution).where(
                SharedResourceAttribution.resource_kind == kind
            )
        ).all()
        return {row.resource_key: AttributionSnapshot.of(row) for row in rows}

    def _claim_may_be_recoverable(self, kind: str, key: str) -> bool:
        """Whether ``key`` might hold an expired claim, read without locking.

        No row is as final as AttributionSnapshot.may_be_recoverable's false.
        """
        snapshot = self.snapshot(kind, key)
        return snapshot is not None and snapshot.may_be_recoverable()

    def recover_stale_claim(
        self,
        kind: str,
        key: str,
        *,
        resource_exists: Callable[[], bool],
        on_finalize: Callable[[str], None] | None = None,
    ) -> bool:
        """Recover a crashed filesystem claim after its bounded lease expires.

        An empty resource releases the key for a new first writer. If bytes
        exist, finalize with the reserved actor snapshot and a recovery action.
        This preserves an actor for every surviving mutation even though the
        originating process died before its audit commit. ``on_finalize``,
        given that actor, stages what the create would have committed with
        its claim, so it commits with the finalize.
        """
        if not self.org_mode:
            return False
        self._require_actor()
        # Read before locking. Every response renders through here, so taking the
        # cross-replica lock first made a plain listing acquire one lock and one
        # pooled connection per row, and serialised reads behind every writer
        # holding the same key. Skipping on this snapshot is safe because a claim
        # is always written with a future expiry: a row with no pending claim, or
        # one whose lease is still live, cannot need recovery yet, and anything
        # created after this read cannot already have expired. The authoritative
        # decision is still made under the lock below.
        if not self._claim_may_be_recoverable(kind, key):
            return False
        # The filesystem observation is part of the recovery decision. Evaluate
        # it only after acquiring the same cross-replica identity used by every
        # writer, otherwise an expired empty claim can be released from a stale
        # pre-lock snapshot while its original writer is still finalizing bytes.
        with self.coordination_lock(kind, key):
            # Both reads refresh from the database. A row this session still
            # references (a caller's claim or attribution variable) keeps the
            # values it was read with, since production sessions don't expire
            # rows on commit, and another replica may have recovered or
            # replaced that claim meanwhile.
            row = self._find(kind, key, refresh=True)
            if row is None or not AttributionSnapshot.of(row).may_be_recoverable():
                return False
            claim_token = row.pending_claim_token
            current = self._find_for_update(row.id)
            if current is None or current.pending_claim_token != claim_token:
                self.session.rollback()
                return False
            if resource_exists():
                if current.created_by_id is None:
                    raise RuntimeError("Pending claim has no reserved actor")
                current.updated_by_id = current.created_by_id
                current.pending_claim_token = None
                current.pending_claim_expires_at = None
                self.session.add(current)
                self._append_event_as(
                    current.resource_kind,
                    current.resource_key,
                    "recover",
                    actor_id=current.created_by_id,
                )
                if on_finalize is not None:
                    on_finalize(current.created_by_id)
            else:
                self.session.delete(current)
            self.session.commit()
            return True

    @contextmanager
    def coordination_lock(
        self,
        namespace: str,
        key: str,
    ) -> Iterator[None]:
        """Serialize a derived cross-resource invariant without attribution."""
        if not self.org_mode:
            yield
            return
        self._require_actor()
        org_id = self.session.scope.org_id
        if org_id is None:
            raise RuntimeError("Organization scope disappeared during coordination")
        with self._resource_lock(org_id, namespace, key):
            yield

    @contextmanager
    def _resource_lock(
        self,
        org_id: str,
        kind: str,
        key: str,
    ) -> Iterator[None]:
        deadline = time.monotonic() + RESOURCE_LOCK_TIMEOUT_SECONDS
        with _process_lock(
            org_id,
            kind,
            key,
            timeout=max(0.0, deadline - time.monotonic()),
        ):
            with self._database_locks.lock(
                org_id,
                kind,
                key,
                deadline=deadline,
            ):
                yield

    @contextmanager
    def mutation_lock(
        self,
        kind: str,
        key: str,
        *,
        fallback_creator_id: str | None = None,
        resource_exists: Callable[[], bool] | None = None,
    ) -> Iterator[SharedResourceAttribution | None]:
        """Serialize read, filesystem mutation, and audit for one resource.

        A PostgreSQL session advisory lock keyed on ``(org, kind, key)`` is
        what coordinates replicas: it is taken before anything is read, so two
        replicas cannot both enter the read-modify-write window. The row lock
        taken inside it only pins this transaction's own copy of the row. The
        keyed process lock supplies the same serialization for SQLite tests and
        same-process local concurrency. A legacy filesystem resource gets a
        null-owner row before the lock so concurrent admins share the same
        serialization identity.
        """
        if not self.org_mode:
            yield None
            return
        self._require_actor()
        org_id = self.session.scope.org_id
        if org_id is None:
            raise RuntimeError("Organization scope disappeared during mutation")
        with self._resource_lock(org_id, kind, key):
            row = self._find(kind, key)
            created_placeholder = False
            if row is None:
                # A request may have observed a legacy filesystem resource
                # before waiting behind a rename/delete. Recheck while holding
                # the serialization identity before creating a null-owner row,
                # otherwise a stale waiter leaves a ghost attribution that
                # blocks a later create of the same key.
                if resource_exists is None or not resource_exists():
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Shared resource no longer exists",
                    )
                row = SharedResourceAttribution(
                    resource_kind=kind,
                    resource_key=key,
                    created_by_id=fallback_creator_id,
                )
                try:
                    self.session.add(row)
                    self.session.commit()
                    created_placeholder = True
                except sa.exc.IntegrityError:
                    self.session.rollback()
                    row = self._find(kind, key)
                    if row is None:
                        raise
            current = self._find_for_update(row.id)
            if current is None:
                self.session.rollback()
                raise RuntimeError("Shared resource disappeared before mutation")
            if current.pending_claim_token:
                self.session.rollback()
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Shared-resource ownership is still being established",
                )
            try:
                yield current
            finally:
                # Audit helpers normally commit. A newly-created legacy lock
                # identity is provisional until an audit stamps an editor; if
                # the operation became a no-op, was denied after a recheck, or
                # failed and compensated, remove that pristine placeholder.
                self.session.rollback()
                if created_placeholder:
                    placeholder = self._find_for_update(row.id)
                    if (
                        placeholder is not None
                        and placeholder.updated_by_id is None
                        and placeholder.pending_claim_token is None
                    ):
                        self.session.delete(placeholder)
                        self.session.commit()
                    else:
                        self.session.rollback()

    def register(
        self,
        kind: str,
        key: str,
        *,
        action: str = "create",
        creator_id: str | None = None,
    ) -> SharedResourceAttribution | None:
        """Register a newly created resource and append its first event."""
        row, _created = self.claim(
            kind,
            key,
            action=action,
            creator_id=creator_id,
        )
        return row

    def claim(
        self,
        kind: str,
        key: str,
        *,
        action: str = "create",
        creator_id: str | None = None,
    ) -> tuple[SharedResourceAttribution | None, bool]:
        """Atomically create attribution and its first event.

        Filesystem-backed memory and instructions use ``reserve_claim`` around
        disk I/O. SQL-only registration and already-exclusive skill creation
        do not need a durable pending state.
        """
        if not self.org_mode:
            return None, False
        actor_id = self._require_actor()
        return self._claim(
            kind,
            key,
            created_by_id=creator_id if creator_id is not None else actor_id,
            actor_id=actor_id,
            action=action,
        )

    def _claim(
        self,
        kind: str,
        key: str,
        *,
        created_by_id: str,
        actor_id: str,
        action: str,
    ) -> tuple[SharedResourceAttribution, bool]:
        """Create attribution and its first event; the unique key arbitrates.

        A loser rolls back and re-reads the winner instead of overwriting it.
        Shared by ``claim`` (request actor) and ``claim_as`` (explicit actor).
        """
        existing = self._find(kind, key)
        if existing is not None:
            return existing, False
        row = SharedResourceAttribution(
            resource_kind=kind,
            resource_key=key,
            created_by_id=created_by_id,
            updated_by_id=actor_id,
        )
        try:
            self.session.add(row)
            self._append_event_as(kind, key, action, actor_id=actor_id)
            self.session.commit()
        except sa.exc.IntegrityError:
            self.session.rollback()
            winner = self._find(kind, key)
            if winner is None:
                raise
            return winner, False
        return row, True

    def reserve_claim(
        self,
        kind: str,
        key: str,
        *,
        creator_id: str | None = None,
    ) -> tuple[SharedResourceAttribution | None, str | None]:
        """Reserve an unowned key, returning ``(row, private claim token)``.

        The unique key is the race arbiter.  A loser rolls back its attempted
        claim and re-reads the winner before any caller touches the filesystem.
        No mutation event exists until ``finalize_claim`` succeeds.
        """
        if not self.org_mode:
            return None, None
        actor_id = self._require_actor()
        existing = self._find(kind, key)
        if existing is not None:
            # Do not let a create-shaped retry seize an existing resource.
            return existing, None
        created_by_id = creator_id if creator_id is not None else actor_id
        claim_token = str(uuid4())
        row = SharedResourceAttribution(
            resource_kind=kind,
            resource_key=key,
            created_by_id=created_by_id,
            pending_claim_token=claim_token,
            pending_claim_expires_at=datetime.now(timezone.utc) + CLAIM_TTL,
        )
        try:
            self.session.add(row)
            self.session.commit()
        except sa.exc.IntegrityError:
            self.session.rollback()
            winner = self._find(kind, key)
            if winner is None:
                raise
            return winner, None
        return row, claim_token

    def ensure_mutation_identity(
        self,
        kind: str,
        key: str,
    ) -> tuple[SharedResourceAttribution, bool]:
        """Create a null-owner lock row for a verified legacy resource.

        Callers must verify the filesystem resource before invoking this. The
        unique key arbitrates a race with a first-writer reservation; no audit
        event or author is invented merely to establish serialization.
        """
        self._require_actor()
        existing = self._find(kind, key)
        if existing is not None:
            return existing, False
        row = SharedResourceAttribution(
            resource_kind=kind,
            resource_key=key,
        )
        try:
            self.session.add(row)
            self.session.commit()
        except sa.exc.IntegrityError:
            self.session.rollback()
            winner = self._find(kind, key)
            if winner is None:
                raise
            return winner, False
        return row, True

    def release_pristine_identity(self, row: SharedResourceAttribution) -> bool:
        """Remove an unchanged null-owner row created only for locking."""
        self._require_actor()
        current = self._find_for_update(row.id)
        if (
            current is None
            or current.created_by_id is not None
            or current.updated_by_id is not None
            or current.pending_claim_token is not None
        ):
            self.session.rollback()
            return False
        self.session.delete(current)
        self.session.commit()
        return True

    # ── actor-explicit writes ─────────────────────────────────────────
    # Server-owned attribution for resources no request actor creates. An
    # artifact is claimed at the end of the turn that wrote it, and by the
    # one-time startup backfill (ENG-2961); neither path has a Principal, so
    # these take the actor explicitly instead of calling `_require_actor`.
    # They still need an organization scope: ScopedSession stamps and filters
    # every row by it, and a NULL-org row would be invisible to every request.

    def _require_org_scope(self) -> None:
        if not self.session.scope.org_id:
            raise RuntimeError(
                "Actor-explicit attribution requires an organization scope"
            )

    def claim_as(
        self,
        kind: str,
        key: str,
        *,
        creator_id: str,
        action: str,
    ) -> tuple[SharedResourceAttribution | None, bool]:
        """First-writer-wins attribution on behalf of ``creator_id``.

        Same race arbiter as ``claim`` (``_claim``); the creator is also the
        actor of the first event, since no request actor exists here.
        """
        if not self.org_mode:
            return None, False
        self._require_org_scope()
        return self._claim(
            kind, key, created_by_id=creator_id, actor_id=creator_id, action=action
        )

    def rekey_as(
        self,
        kind: str,
        key: str,
        new_key: str,
        *,
        actor_id: str,
    ) -> SharedResourceAttribution | None:
        """Move attribution from ``key`` to ``new_key``.

        The caller guarantees no resource exists under ``new_key``, so a row
        already there is stale (a delete whose attribution cleanup failed) and
        is removed, with its own ``delete`` event, before the move.
        """
        if not self.org_mode:
            return None
        self._require_org_scope()
        row = self._find(kind, key)
        if row is None:
            return None
        if new_key == key:
            return row
        stale = self._find(kind, new_key)
        if stale is not None:
            self._append_event_as(kind, new_key, "delete", actor_id=actor_id)
            self.session.delete(stale)
            self.session.flush()
        row.resource_key = new_key
        row.updated_by_id = actor_id
        row.modified_at = _next_modified_at(row.modified_at)
        self.session.add(row)
        self._append_event_as(kind, new_key, "move", actor_id=actor_id)
        self.session.commit()
        return row

    def delete_as(self, kind: str, key: str, *, actor_id: str) -> bool:
        """Remove current attribution and keep a ``delete`` event."""
        if not self.org_mode:
            return False
        self._require_org_scope()
        row = self._find(kind, key)
        if row is None:
            return False
        self._append_event_as(kind, key, "delete", actor_id=actor_id)
        self.session.delete(row)
        self.session.commit()
        return True

    def finalize_claim(
        self,
        row: SharedResourceAttribution,
        claim_token: str,
        *,
        action: str,
    ) -> SharedResourceAttribution | None:
        """Finalize only the still-pending reservation identified by ``claim_token``."""
        actor_id = self._require_actor()
        current = self._find_for_update(row.id)
        if current is None or current.pending_claim_token != claim_token:
            self.session.rollback()
            return None
        current.pending_claim_token = None
        current.pending_claim_expires_at = None
        current.updated_by_id = actor_id
        self.session.add(current)
        self._append_event(current.resource_kind, current.resource_key, action)
        self.session.commit()
        return current

    def record_update(
        self,
        kind: str,
        key: str,
        *,
        action: str,
        fallback_creator_id: str | None = None,
        new_key: str | None = None,
    ) -> SharedResourceAttribution | None:
        return self.record_updates(
            kind,
            key,
            actions=[action],
            fallback_creator_id=fallback_creator_id,
            new_key=new_key,
        )

    def record_updates(
        self,
        kind: str,
        key: str,
        *,
        actions: list[str],
        fallback_creator_id: str | None = None,
        new_key: str | None = None,
    ) -> SharedResourceAttribution | None:
        """Record all semantic actions from one filesystem mutation atomically."""
        if not self.org_mode:
            return None
        if not actions:
            self.session.rollback()
            return None
        row = self.stage_updates(
            kind,
            key,
            actions=actions,
            fallback_creator_id=fallback_creator_id,
            new_key=new_key,
        )
        self.session.commit()
        return row

    def stage_event(self, kind: str, key: str, *, action: str) -> None:
        """Stage one audit event (SharedResourceMutation) as the caller, in
        the caller's transaction, without touching the resource's
        attribution: for a change that isn't to its content, such as who an
        artifact or a project is shared with. MindsHub mode only; the caller
        commits."""
        if self.org_mode:
            self._append_event(kind, key, action)

    def stage_update(
        self,
        kind: str,
        key: str,
        *,
        action: str,
        fallback_creator_id: str | None = None,
        new_key: str | None = None,
    ) -> SharedResourceAttribution | None:
        """Stage one event without committing the surrounding transaction."""
        return self.stage_updates(
            kind,
            key,
            actions=[action],
            fallback_creator_id=fallback_creator_id,
            new_key=new_key,
        )

    def stage_updates(
        self,
        kind: str,
        key: str,
        *,
        actions: list[str],
        fallback_creator_id: str | None = None,
        new_key: str | None = None,
    ) -> SharedResourceAttribution | None:
        """Stage events and attribution in the caller's current transaction."""
        if not self.org_mode or not actions:
            return None
        actor_id = self._require_actor()
        row = self._find(kind, key)
        if row is not None and row.pending_claim_token:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Shared-resource ownership is still being established",
            )
        if new_key is not None and new_key != key:
            destination = self._find(kind, new_key)
            if destination is not None and (row is None or destination.id != row.id):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="The requested shared-resource identity already exists",
                )
        if row is None:
            row = SharedResourceAttribution(
                resource_kind=kind,
                resource_key=key,
                created_by_id=fallback_creator_id,
            )
            self.session.add(row)
        if new_key is not None:
            row.resource_key = new_key
        row.updated_by_id = actor_id
        # Assign explicitly even when the same actor edits twice. Updating only
        # the actor columns leaves SQLAlchemy with no dirty attribution fields,
        # so the model's server/on-update timestamp would not run.
        row.modified_at = _next_modified_at(row.modified_at)
        self.session.add(row)
        for action in actions:
            self._append_event(kind, new_key or key, action)
        self.session.flush()
        return row

    def release_claim(
        self,
        row: SharedResourceAttribution,
        *,
        claim_token: str,
    ) -> bool:
        """Remove only a still-pending claim whose filesystem write failed.

        Claims commit before disk I/O so the unique key can arbitrate first
        authors.  No audit event has been appended yet.  Locking and matching
        the private token prevent a delayed failure from deleting ownership
        that another turn has already finalized.
        """
        actor_id = self._require_actor()
        current = self._find_for_update(row.id)
        if (
            current is None
            or current.created_by_id != actor_id
            or current.pending_claim_token != claim_token
        ):
            self.session.rollback()
            return False
        self.session.delete(current)
        self.session.commit()
        return True

    def record_delete(self, kind: str, key: str) -> None:
        self.record_deletes([ResourceDeletion(kind, key, "delete")])

    def record_deletes(
        self,
        resources: Sequence[ResourceDeletion | tuple[str, str, str]],
        *,
        pending_claim_tokens: set[str] | None = None,
    ) -> None:
        """Audit and remove current attribution for a deletion cascade."""
        if not self.org_mode:
            return
        self.stage_deletes(
            resources,
            pending_claim_tokens=pending_claim_tokens,
        )
        self.session.commit()

    def stage_deletes(
        self,
        resources: Sequence[ResourceDeletion | tuple[str, str, str]],
        *,
        pending_claim_tokens: set[str] | None = None,
    ) -> None:
        """Stage a deletion trail and current-row cleanup without committing."""
        if not self.org_mode:
            return
        self._require_actor()
        # Coerce here so callers that still pass plain 3-tuples keep working
        # while everything below reads named fields.
        deletions = [ResourceDeletion(*resource) for resource in resources]
        rows: dict[UUID, SharedResourceAttribution] = {}
        for deletion in deletions:
            row = self._find(deletion.kind, deletion.key)
            if (
                row is not None
                and row.pending_claim_token
                and row.pending_claim_token not in (pending_claim_tokens or set())
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Shared-resource ownership is still being established",
                )
            if row is not None:
                rows[row.id] = row
        # Events survive after current attribution disappears. A later
        # resource may reuse a human key with a new owner and clean history.
        for deletion in deletions:
            self._append_event(deletion.kind, deletion.key, deletion.action)
        for row in rows.values():
            self.session.delete(row)
        self.session.flush()

    def _find(
        self, kind: str, key: str, *, refresh: bool = False
    ) -> SharedResourceAttribution | None:
        statement = self.session.select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_kind == kind,
            SharedResourceAttribution.resource_key == key,
        )
        if refresh:
            statement = statement.execution_options(populate_existing=True)
        return self.session.exec(statement).first()

    def _find_for_update(
        self,
        attribution_id: UUID,
    ) -> SharedResourceAttribution | None:
        """The row locked for update, as the database holds it now.

        ``populate_existing`` refreshes a copy this session already holds, so
        every token check under the lock (finalize_claim, release_claim,
        release_pristine_identity, mutation_lock, recover_stale_claim) sees a
        claim another replica recovered or replaced, not the token this
        session read earlier: production sessions don't expire rows on commit.
        """
        return self.session.exec(
            self.session.select(SharedResourceAttribution)
            .where(SharedResourceAttribution.id == attribution_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).first()

    def _require_actor(self) -> str:
        if (
            not self.session.scope.org_id
            or not self.actor_id
            or not self._principal_matches_scope()
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Shared-resource mutation requires a trusted organization identity",
            )
        return self.actor_id

    def _append_event(self, kind: str, key: str, action: str) -> None:
        actor_id = self._require_actor()
        self._append_event_as(
            kind,
            key,
            action,
            actor_id=actor_id,
        )

    def _append_event_as(
        self,
        kind: str,
        key: str,
        action: str,
        *,
        actor_id: str,
    ) -> None:
        self.session.add(
            SharedResourceMutation(
                resource_kind=kind,
                resource_key=key,
                action=action,
                actor_id=actor_id,
            )
        )
