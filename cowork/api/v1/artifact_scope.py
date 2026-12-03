"""Project-scoped artifact resolution shared by artifact HTTP endpoints."""
from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Generic, NamedTuple, TypeVar
from uuid import UUID

from fastapi import HTTPException, status

from cowork.db.scoped import ScopedSession, TenantScope, tenant_scope_required
from cowork.db.units import run_db, run_efs
from cowork.services.artifact_identity import (
    FolderCheck,
    FolderInRoot,
    HeldFolder,
    artifact_folders_holding,
    folders_holding_strictly,
    resolve_recorded_folder,
)
from cowork.services.artifact_locations import (
    Location,
    LocationRow,
    find_location,
    keeps_locations,
    record_checked_folders,
)
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifact_visibility import Choice, Identity
from cowork.services.artifact_roots import (
    RootsPlan,
    discover_roots,
    plan_project_roots,
    plan_scope_roots,
    recorded_location,
    recorded_source,
    scoped_project_row,
)
from cowork.services.artifacts import ProjectArtifacts, _org_mode

if TYPE_CHECKING:
    from cowork.services.projects import ProjectService

logger = logging.getLogger(__name__)

T = TypeVar("T")


def scoped_project_id_for_request(session: ScopedSession, project_ref: str) -> UUID:
    """Recover a request-selected project id from the scoped server catalog.

    Callers that will discover filesystem roots must use the returned database
    value, not the request spelling.  The client value is parsed and compared
    in memory only, so it cannot flow into path construction even though both
    values represent the same UUID.
    """
    try:
        wanted_project_id = UUID(project_ref).hex
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid project",
        ) from exc

    from cowork.services.projects import ProjectService

    service = ProjectService(session)
    project_id = next(
        (
            project.id
            for project in service.list_projects()
            if secrets.compare_digest(project.id.hex, wanted_project_id)
        ),
        None,
    )
    if project_id is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown project",
        )
    _refuse_a_persons_project_in_the_operator_view(service, project_id)
    return project_id


def _refuse_a_persons_project_in_the_operator_view(service: ProjectService, project_id: UUID) -> None:
    """The operator view (no person, so LOCAL_SCOPE) lists every project row,
    but a card's serveUrl names its project by name alone, which the serve
    route looks up in the unkeyed projects root, and a delete by id would act
    on that person's partition root. A person's project, a row with an org_id,
    is refused the operator view so neither a list nor a delete reaches it.

    Placed here, in the one project-id resolver every artifact route shares, so
    the list, the delete by id, and the drafts/workspace/review routes all
    refuse it alike. Returns early on the desktop (no tenant scope required)
    and where the scope partitions (hosted, a person), so only the operator
    view pays the extra row read."""
    if not tenant_scope_required() or service.session.scope.partitioned:
        return
    if service.get_project(project_id).org_id is not None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "This project is a person's own; the operator view lists only "
                "the deployment's artifacts."
            ),
        )


def _plan_for_project_ref(session: ScopedSession, *, project_ref: str) -> RootsPlan:
    """The database half of root discovery for one request's project, run as
    a unit (cowork.db.units.run_db)."""
    if project_ref == "local":
        if _org_mode():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown project")
        return plan_scope_roots(session)
    # Recover the project id from a tenant-scoped database row before artifact
    # root discovery.  The request value is used only for an in-memory equality
    # check; the UUID passed into the filesystem-facing source resolver is the
    # value the server loaded from its own database.
    project_id = scoped_project_id_for_request(session, project_ref)
    try:
        return plan_project_roots(session, project_id)
    except ValueError as exc:
        # The row can disappear between the scoped inventory and the second
        # scoped read performed by artifact root discovery.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown project",
        ) from exc


def _canonical_or_400(artifact_id: str) -> str:
    from cowork.services.artifact_identity import canonical_artifact_id

    # Normalized here, at the edge of the service layer, and not only inside
    # `resolve_artifact_folder`: everything downstream — the location row, the
    # identity index, the revision journal, the draft preview — takes this
    # value, and every caller of this module should be able to see that the
    # string was rejected unless it parses as a UUID. Callers over HTTP are
    # already gated by the route's `UUID` path type; the desktop delete path
    # reaches here with its own `UUID(slug)` check, and a future caller gets
    # the same guarantee for free.
    try:
        return canonical_artifact_id(artifact_id)
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid artifact identity",
        ) from exc


class ResolvedArtifact(NamedTuple):
    """An artifact folder the caller may at least review.

    `is_own` false means the caller is a reviewer whom the artifact's MindsHub
    sharing rule lets in (ENG-4337): no route may let them mutate anything.
    """

    source: ProjectArtifacts
    folder: Path
    metadata: ArtifactMetadata
    is_own: bool


class ReviewedRead(NamedTuple, Generic[T]):
    """An artifact the caller may at least review, and what a route's read of
    it returned."""

    artifact: ResolvedArtifact
    value: T


def _read_nothing(_artifact: ResolvedArtifact) -> None:
    return None


class _Pending(NamedTuple):
    """A found artifact whose read waits for the sharing check (_authorized),
    with the report id its publish record keeps, for a rule from before
    stable ids."""

    report_id: str = ""


class _Gate(NamedTuple):
    """The sharing gate of one lookup (ENG-4337): whether it applies, the
    row's folder when the database unit already found the caller owns it,
    the caller's conversations, whose legacy roots are theirs by path, the
    artifact's identity alias and its owner's recorded choice, and
    MindsHub's answer on the stable key once asked."""

    applies: bool = False
    # The caller's own check decides instead (enforce_sharing off): a
    # co-member's legacy folder is found too.
    unrestricted: bool = False
    owned: tuple[Path, str] | None = None
    conversations: frozenset[UUID] = frozenset()
    identity: Identity | None = None
    choice: Choice | None = None
    stable: bool | None = None

    @property
    def asks_the_stable_key(self) -> bool:
        return self.identity is not None and (self.choice is None or self.choice.asks_the_rule)

    @property
    def lets_in_before_the_owner_read(self) -> bool:
        """MindsHub's stable rule already let the caller in and nothing the
        owner chose overrides it, or the owner chose public or a website; the
        owner is still read (_authorized)."""
        if self.identity is not None and self.choice is not None and self.choice.open_to_the_org:
            return True
        return bool(self.stable) and self.asks_the_stable_key

    def trusts(self, artifact: ResolvedArtifact) -> bool:
        if not self.applies:
            return True
        if self.owned == (Path(artifact.source.base), artifact.folder.name):
            return True
        from cowork.services.artifact_ownership import _legacy_conversation_id

        return _legacy_conversation_id(artifact.source) in self.conversations


def _reviewed(artifact: ResolvedArtifact, read: Callable[[ResolvedArtifact], T], gate: _Gate) -> ReviewedRead:
    """``read`` now when the gate trusts the folder, else after the check,
    which reads the folder's owner first (_authorized)."""
    if gate.trusts(artifact):
        return ReviewedRead(artifact, read(artifact))
    from cowork.services.artifact_visibility import published_report_id

    return ReviewedRead(artifact, _Pending(published_report_id(artifact.folder, artifact.metadata.primary)))


class _Lookup(NamedTuple):
    """The database half of one artifact lookup: the request's roots plan,
    and the artifact's location row, if any, with the one root that row
    names, whether the caller reads that root as their own, and whether the
    row's project is the one the request names."""

    plan: RootsPlan
    row: LocationRow | None = None
    source: ProjectArtifacts | None = None
    own: bool = False
    in_plan: bool = False
    gate: _Gate = _Gate()

    @property
    def serves(self) -> bool:
        """Whether the row's folder may answer the request: it is in the
        request's project, and the id is not conflicted."""
        return self.in_plan and not self.row.conflicted


def _lookup_for_request(session: ScopedSession, *, project_ref: str, artifact_id: str) -> _Lookup:
    """Read the plan and the location row as one unit (cowork.db.units.run_db).

    The row is only a hint. It answers the request only when its project is
    the one the request names and the id is not conflicted. Its root is
    rebuilt from that project's row, and a legacy conversation root counts as
    the caller's own only when the conversation is theirs; otherwise the
    folder is a co-member's and needs the sharing check, the same as a scan
    that finds it. A row naming another project of the organization is
    opened too, never served, so the lookup learns whether its folder still
    holds the id."""
    plan = _plan_for_project_ref(session, project_ref=project_ref)
    row = find_location(session, artifact_id)
    if row is None:
        return _Lookup(plan)
    location = row.location
    project = next((p for p in plan.projects if p.id == location.project_id), None)
    in_plan = project is not None
    if project is None:
        project = scoped_project_row(session, project_id=location.project_id)
        if project is None:
            return _Lookup(plan, row)
    own = (
        location.conversation_id is None
        or not plan.owner_filter
        or location.conversation_id in plan.owned
    )
    return _Lookup(plan, row, recorded_source(project, location.conversation_id), own, in_plan)


class _Opened(NamedTuple):
    """What opening a location row's folder found, and the route's read when
    that folder answers the request."""

    check: FolderCheck
    reviewed: ReviewedRead | None = None


def _open_recorded(
    lookup: _Lookup, *, artifact_id: str, read: Callable[[ResolvedArtifact], T],
) -> _Opened:
    """The file store half of a lookup by its location row: one root, one
    folder, its metadata, then `read` when that folder answers the request
    and the gate trusts it (_reviewed). Runs on a file store thread (run_efs)."""
    recorded = resolve_recorded_folder(lookup.source, lookup.row.location.slug, artifact_id)
    if recorded.check is not FolderCheck.HOLDS or not lookup.serves:
        return _Opened(recorded.check)
    if not lookup.own:
        if not (lookup.gate.lets_in_before_the_owner_read or lookup.gate.unrestricted):
            # A co-member's folder the rule doesn't open: the scan decides,
            # so a refusal reads as a missing artifact.
            return _Opened(recorded.check)
        artifact = ResolvedArtifact(lookup.source, recorded.folder, recorded.metadata, False)
        return _Opened(recorded.check, _reviewed(artifact, read, lookup.gate))
    artifact = ResolvedArtifact(lookup.source, recorded.folder, recorded.metadata, True)
    return _Opened(recorded.check, _reviewed(artifact, read, lookup.gate))


class _Scanned(NamedTuple):
    """What a scan found: every folder of the plan's roots that holds the id,
    or None when a root or folder could not be read and nothing may be
    recorded, then the caller's answer, the route's read or the refusal to
    raise once those folders are recorded."""

    folders: tuple[Location, ...] | None
    reviewed: ReviewedRead | None = None
    refusal: HTTPException | None = None


def _not_found() -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")


def _duplicated() -> HTTPException:
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Artifact identity is duplicated")


def _reviewable_among(
    matches: list[HeldFolder], *, own: list[ProjectArtifacts], gate: _Gate,
) -> ResolvedArtifact:
    """What a scan answers from `matches`, every folder of the plan's roots
    that holds the id: the one in the caller's own roots; else, in org mode,
    a co-member's, left to the sharing check. Two folders in the roots that
    decide are a 409, and none the caller may read a 404."""
    mine = [match for match in matches if match.source in own]
    if len(mine) > 1:
        raise _duplicated()
    if mine:
        return ResolvedArtifact(mine[0].source, mine[0].folder, mine[0].metadata, True)
    if not _org_mode() or not matches:
        raise _not_found()
    if len(matches) > 1:
        raise _duplicated()
    if not (gate.applies or gate.unrestricted):
        raise _not_found()
    held = matches[0]
    return ResolvedArtifact(held.source, held.folder, held.metadata, False)


def _scan_found(
    plan: RootsPlan,
    *,
    artifact_id: str,
    gate: _Gate,
    read: Callable[[ResolvedArtifact], T],
    own_first: bool = False,
) -> _Scanned:
    """A scan of the plan's roots: every folder there that holds the id, a
    co-member's legacy roots included, the caller's answer from those, then
    `read` on it.

    A scan whose folders may change the row reads every root, an owner's
    scan too: those folders become the id's location row, which every
    member's lookup reads. Counted from one member's roots alone, the row
    would serve the shared folder to a co-member whose own workspace holds a
    copy, where their own roots answer 409. The scan runs only when no row
    answers, so a lookup by its row stats no co-member's workspace.

    With `own_first`, the caller's own roots are found and read first
    (discover_roots' `own_only`, which skips another member's workspaces by
    name before any stat), and every root only when those hold no folder.
    The answer is the same, since _reviewable_among answers from the
    caller's own folders first, but the folders found are then only the
    caller's own, so they may not change the row (_open_or_scan)."""
    found = discover_roots(plan, own_only=own_first)
    matches = artifact_folders_holding(found.sources(), artifact_id=artifact_id) if own_first else []
    if not matches:
        if own_first:
            found = discover_roots(plan)
        matches = artifact_folders_holding(found.unfiltered(), artifact_id=artifact_id)
    folders = _locations(matches)
    try:
        artifact = _reviewable_among(matches, own=found.sources(), gate=gate)
    except HTTPException as refusal:
        return _Scanned(folders, refusal=refusal)
    return _Scanned(folders, reviewed=_reviewed(artifact, read, gate))


def _locations(held: list[HeldFolder] | list[FolderInRoot]) -> tuple[Location, ...]:
    """The location rows for folders found below the lookup's roots, without
    the folders of roots no row describes."""
    return tuple(
        location for item in held
        if (location := recorded_location(item.source, item.folder)) is not None
    )


def _strictly_held(plan: RootsPlan, *, artifact_id: str) -> tuple[Location, ...] | None:
    """The folders holding the id, found again past every cache before a lone
    folder gets an unconflicted row. The scan's discovery leaves out a root
    that fails to list or stat, and its identity cache a folder that fails to
    read, so a second folder holding the id can be missing from the scan,
    and the row would then serve one of two folders. None when a root or
    folder fails to read again: the lookup records nothing, and the next one
    scans."""
    try:
        roots = discover_roots(plan, strict=True).unfiltered()
        return _locations(folders_holding_strictly(roots, artifact_id=artifact_id))
    except OSError:
        return None


#: How long one replica waits before it counts a conflicted id's folders
#: strictly again, and how many ids it remembers that for. The count reads
#: every root of the project, each co-member's legacy roots included, so a
#: lookup that otherwise reads only the caller's own roots pays for it at
#: most once per id in that time.
_RECOUNT_SECONDS = 15 * 60
_RECOUNT_IDS = 4096


class _RecountTimes:
    """When this replica last counted a conflicted id's folders strictly, per
    organization and id, oldest first. Lookups run on file store threads, so
    a lock guards the map; an entry leaves once its time is up, or once the
    map holds `limit` newer ones."""

    def __init__(self, *, seconds: float, limit: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._seconds = seconds
        self._limit = limit
        self._clock = clock
        self._times: OrderedDict[tuple[str | None, str], float] = OrderedDict()
        self._lock = threading.Lock()

    def take(self, *, org_id: str | None, artifact_id: str) -> bool:
        """Whether the id may be counted now. When it may, now is its last
        count, so the next lookup inside the window is told no."""
        now = self._clock()
        key = (org_id, artifact_id)
        with self._lock:
            while self._times and next(iter(self._times.values())) <= now - self._seconds:
                self._times.popitem(last=False)
            if key in self._times:
                return False
            self._times[key] = now
            while len(self._times) > self._limit:
                self._times.popitem(last=False)
            return True


_recount_times = _RecountTimes(seconds=_RECOUNT_SECONDS, limit=_RECOUNT_IDS)


def _replaced_row(lookup: _Lookup, opened: _Opened | None) -> Location | None:
    """The row a scan may move or drop: one whose folder is stale, and only
    for a caller who reads the row's root as their own."""
    if opened is not None and opened.check is FolderCheck.STALE and lookup.own:
        return lookup.row.location
    return None


class _Found(NamedTuple):
    """What a lookup's file store call found: what opening the row's folder
    found, when the lookup had a row to open, and the scan, which ran unless
    that folder answered the request (`opened.reviewed`).

    `records` is False when the scan read the caller's own roots first
    (_scan_found's `own_first`), so what it found may not change the row.
    `clears` is True when a strict count of every root found the conflicted
    row's folder alone, so recording it clears the mark
    (record_checked_folders)."""

    opened: _Opened | None
    scanned: _Scanned | None = None
    records: bool = True
    clears: bool = False


def _in_another_partition(lookup: _Lookup) -> bool:
    """Whether the row's project names a folder in another partition of the
    shared root (projects.sits_in_another_partition). The lookup never opens
    it, the same as root discovery leaves that project out, and treats the
    row as stale."""
    from cowork.services.projects import sits_in_another_partition

    return sits_in_another_partition(str(lookup.source.trusted_anchor), partition=lookup.plan.partition)


def _open_or_scan(
    lookup: _Lookup,
    *,
    artifact_id: str,
    org_id: str | None,
    read: Callable[[ResolvedArtifact], T],
    keeps_rows: bool,
) -> _Found:
    """The file store half of a lookup: the row's folder (_open_recorded),
    then, unless it answered, the plan's roots (_scan_found). When rows are
    kept and the scan found one folder that would get a fresh unconflicted
    row, because the id has no row or the caller replaces a stale one, the
    folders are counted again strictly (_strictly_held). Runs on a file store
    thread (run_efs), so the lookup waits for a file store slot once.

    When the row's folder holds the id but the row cannot answer, because
    the id is conflicted or the row names another project, the scan reads the
    caller's own roots first and records nothing: no row moves while its
    folder holds the id, and a co-member's legacy roots are neither statted
    nor indexed on every lookup. One exception clears a conflicted mark: when that scan
    found the row's folder alone and a strict count of every root of the
    project (_strictly_held) finds it alone too. That count reads each
    co-member's legacy roots as well, so it runs at most once per id every
    _RECOUNT_SECONDS on this replica (_RecountTimes)."""
    opened = None
    if lookup.source is not None:
        if _in_another_partition(lookup):
            # Never opened, and stale: the scan moves the row or drops it.
            opened = _Opened(FolderCheck.STALE)
        else:
            opened = _open_recorded(lookup, artifact_id=artifact_id, read=read)
            if opened.reviewed is not None:
                return _Found(opened)
    settled = opened is not None and opened.check is FolderCheck.HOLDS and not lookup.serves
    scanned = _scan_found(
        lookup.plan, artifact_id=artifact_id, gate=lookup.gate, read=read, own_first=settled,
    )
    if settled:
        row = lookup.row
        clears = (
            keeps_rows
            and lookup.in_plan
            and row.conflicted
            and scanned.folders == (row.location,)
            and _recount_times.take(org_id=org_id, artifact_id=artifact_id)
            and _strictly_held(lookup.plan, artifact_id=artifact_id) == (row.location,)
        )
        return _Found(opened, scanned, records=False, clears=clears)
    writes_a_fresh_row = keeps_rows and (lookup.row is None or _replaced_row(lookup, opened) is not None)
    if writes_a_fresh_row and len(scanned.folders) == 1:
        scanned = scanned._replace(folders=_strictly_held(lookup.plan, artifact_id=artifact_id))
    return _Found(opened, scanned)


async def _record(
    artifact_id: str, *, folders: tuple[Location, ...], replaces: Location | None, scope: TenantScope,
) -> None:
    """Record the folders a scan found holding the artifact
    (record_checked_folders). Best-effort: the request already has its
    answer, and the next lookup scans again."""
    try:
        await run_db(
            partial(record_checked_folders, artifact_id=artifact_id, folders=folders, replaces=replaces),
            scope=scope,
        )
    except Exception:
        logger.warning("could not record an artifact's location", exc_info=True)


def _visible_lookup(
    session: ScopedSession, *, project_ref: str, artifact_id: str, enforce_sharing: bool
) -> _Lookup:
    """_lookup_for_request with its sharing gate (ENG-4337), in the same
    database unit: in MindsHub mode every folder but one the caller owns is
    read only after MindsHub's rule lets them in (_authorized)."""
    from cowork.services.artifact_visibility import sharing_applies

    lookup = _lookup_for_request(session, project_ref=project_ref, artifact_id=artifact_id)
    if not enforce_sharing and session.scope.org_mode:
        return lookup._replace(gate=_Gate(unrestricted=True))
    if not sharing_applies(session.scope):
        return lookup
    from cowork.services.artifact_visibility import identities, owner_choices

    owned = None
    if lookup.source is not None and lookup.row is not None and lookup.serves and lookup.own:
        from cowork.services.artifact_ownership import resolve_artifact_owner
        from cowork.services.artifact_visibility import is_owner

        slug = lookup.row.location.slug
        if is_owner(resolve_artifact_owner(session, lookup.source, slug).owner_user_id, session.scope):
            owned = (Path(lookup.source.base), slug)
    # Read even when the row's folder is the caller's: a stale row can end in another folder.
    identity = identities(session, [artifact_id]).get(artifact_id)
    choice = owner_choices(session, [identity.key]).get(identity.key) if identity else None
    return lookup._replace(
        gate=_Gate(applies=True, owned=owned, conversations=lookup.plan.owned, identity=identity, choice=choice)
    )


async def _asked_first(scope: TenantScope, lookup: _Lookup) -> _Lookup:
    """MindsHub's answer before the file store call when the row names a
    co-member's folder, so that folder is served or left to the scan as the
    review grant was."""
    gate = lookup.gate
    if not gate.applies or not gate.asks_the_stable_key or lookup.row is None or lookup.own or lookup.source is None:
        return lookup
    from cowork.services.artifact_visibility import sharing_allows

    return lookup._replace(gate=gate._replace(stable=await sharing_allows(gate.identity.key, scope)))


def _owner_of(session: ScopedSession, *, source: ProjectArtifacts, slug: str) -> str | None:
    from cowork.services.artifact_ownership import resolve_artifact_owner

    return resolve_artifact_owner(session, source, slug).owner_user_id


async def _any_rule_allows(scope: TenantScope, gate: _Gate, keys: tuple[str, ...]) -> bool:
    """MindsHub's rule under any of ``keys``, reusing the stable key's answer
    when the lookup already has it (artifact_visibility.any_rule_allows)."""
    from cowork.services.artifact_visibility import any_rule_allows

    known = {gate.identity.key: gate.stable} if gate.identity is not None and gate.stable is not None else {}
    return await any_rule_allows(scope, keys, known=known)


def _could_open(gate: _Gate) -> bool:
    """Whether the stable key or the owner's choice could still let a
    non-owner in, before the folder's owner is known (decide)."""
    if gate.identity is None:
        return False
    if gate.choice is not None and gate.choice.open_to_the_org:
        return True
    return gate.asks_the_stable_key and gate.stable is not False


async def _authorized(
    scope: TenantScope,
    artifact: ResolvedArtifact,
    *,
    pending: _Pending,
    gate: _Gate,
    read: Callable[[ResolvedArtifact], T],
) -> ReviewedRead[T]:
    """A found artifact the gate didn't trust: its owner, or someone its
    owner's choice or MindsHub rule lets in (artifact_visibility.decide),
    gets the route's read; anyone else a 404."""
    from cowork.services.artifact_visibility import decide, is_owner, legacy_rule_key

    choice = gate.choice
    if not artifact.is_own and not pending.report_id and not _could_open(gate):
        # Nothing could let them in, whoever owns the folder: no owner read.
        raise _not_found()
    # No folder opens unless its owner is the alias's (decide), so it is read.
    owner = await run_db(partial(_owner_of, source=artifact.source, slug=artifact.folder.name), scope=scope)
    owned = artifact.is_own and is_owner(owner, scope)
    if not owned:
        legacy = legacy_rule_key(pending.report_id, owner) if choice is None else ""
        decision = decide(identity=gate.identity, choice=choice, owner=owner, legacy_key=legacy)
        allowed = decision.settled if decision.settled is not None else await _any_rule_allows(
            scope, gate, decision.keys
        )
        if not allowed:
            raise _not_found()
    artifact = artifact._replace(is_own=owned)
    return ReviewedRead(artifact, await run_efs(partial(read, artifact), scope=scope))


async def _review(
    scope: TenantScope,
    *,
    project_ref: str,
    artifact_id: str,
    read: Callable[[ResolvedArtifact], T],
    enforce_sharing: bool = True,
) -> ReviewedRead[T]:
    """The lookup behind review_artifact_for_request and
    review_artifact_and_read: the location row's folder when the row answers
    the request, else a scan of the project's roots, whose folders are then
    recorded unless they leave the row as it is. ``enforce_sharing`` off
    skips the sharing gate, for the project owner's removal of an artifact."""
    artifact_id = _canonical_or_400(artifact_id)
    lookup = await run_db(
        partial(
            _visible_lookup, project_ref=project_ref, artifact_id=artifact_id, enforce_sharing=enforce_sharing
        ),
        scope=scope,
    )
    lookup = await _asked_first(scope, lookup)
    keeps_rows = keeps_locations(scope)
    found = await run_efs(
        partial(
            _open_or_scan, lookup, artifact_id=artifact_id, org_id=scope.org_id, read=read, keeps_rows=keeps_rows,
        ),
        scope=scope,
    )
    opened, scanned, records, clears = found
    if scanned is None:
        return await _settled(scope, opened.reviewed, gate=lookup.gate, read=read)
    seen: tuple[Location, ...] = ()
    if opened is not None and opened.check is FolderCheck.HOLDS and lookup.in_plan:
        # A folder of this project holds the id, whether or not the caller
        # may be served it, so the scan's count includes it.
        seen = (lookup.row.location,)
    replaces = _replaced_row(lookup, opened)
    folders = tuple(dict.fromkeys(seen + (scanned.folders or ())))
    # With no stale row to replace, a scan that found no folder, or only the
    # one the row names, leaves the row as it is. So does a scan that could
    # not read every folder, and one from a project the row does not name:
    # without a stale row to replace, record_checked_folders keeps a row
    # naming another project whatever this one holds.
    unchanged = scanned.folders is None or (
        replaces is None
        and (
            not folders
            or (
                lookup.row is not None
                and (not lookup.in_plan or folders == (lookup.row.location,))
            )
        )
    )
    if keeps_rows and (clears or (records and not unchanged)):
        await _record(artifact_id, folders=folders, replaces=replaces, scope=scope)
    if scanned.refusal is not None:
        raise scanned.refusal
    return await _settled(scope, scanned.reviewed, gate=lookup.gate, read=read)


async def _settled(
    scope: TenantScope, reviewed: ReviewedRead, *, gate: _Gate, read: Callable[[ResolvedArtifact], T],
) -> ReviewedRead[T]:
    """``reviewed``, or, when its read waits for the sharing check, the
    check's answer (_authorized)."""
    if isinstance(reviewed.value, _Pending):
        return await _authorized(scope, reviewed.artifact, pending=reviewed.value, gate=gate, read=read)
    return reviewed


async def review_artifact_for_request(
    scope: TenantScope, project_ref: str, artifact_id: str, *, enforce_sharing: bool = True
) -> ResolvedArtifact:
    """Resolve an artifact the caller may at least review, and say which it is.

    An artifact the caller may not see is a 404 rather than a 403: the
    private case must not be distinguishable from a missing artifact. In
    MindsHub mode the artifact's owner always sees it, and anyone else only
    when its MindsHub sharing rule lets them in (ENG-4337, _authorized).

    In org tenancy the artifact's location row names its folder, and the
    lookup opens only that one. Without a row that answers, or when its folder
    no longer holds the artifact, the lookup lists the project's roots: the
    caller's own folder answers, else a co-member's, and two
    folders in the roots that decide are a 409. That scan reads every folder
    of the project holding the id and records them
    (cowork.services.artifact_locations.record_checked_folders): a row names
    the id's folder only when one folder holds it, and an id two folders hold
    is marked conflicted, so its lookups keep listing the roots. While the
    row's folder holds the id but the row cannot answer (a conflicted id, or
    a row naming another project), the lookup reads the caller's own roots
    first and records nothing, except a conflicted mark it clears
    (_open_or_scan).

    One database unit reads the project row, the conversations the caller
    owns and the location row (run_db), then one file store call opens the
    row's folder or lists the roots (run_efs): no pooled connection is held
    while a stat waits on the file server, the event loop never waits for
    either, and the lookup waits for a file store slot once. A scan whose
    folders can change the row records them in another database unit after
    that call.
    """
    return (
        await _review(
            scope,
            project_ref=project_ref,
            artifact_id=artifact_id,
            read=_read_nothing,
            enforce_sharing=enforce_sharing,
        )
    ).artifact


async def review_artifact_and_read(
    scope: TenantScope,
    project_ref: str,
    artifact_id: str,
    *,
    read: Callable[[ResolvedArtifact], T],
) -> ReviewedRead[T]:
    """`review_artifact_for_request`, with the route's own blocking ``read`` of
    the artifact run in the lookup's file store call, so the route waits for a
    file store slot once, and its read is never refused a slot after the
    lookup's work. A database unit the route runs after this, such as the
    review entry's capabilities read, can still answer 503 when no connection
    frees within POOL_TIMEOUT.

    Only for a route whose authorization ends with the review: ``read`` runs
    for a reviewer as well as the owner, so it may read only what a reviewer
    may see. An owner-only route checks ownership in a database unit after
    the lookup, and reads in a file store call of its own after that check.
    """
    return await _review(scope, project_ref=project_ref, artifact_id=artifact_id, read=read)
