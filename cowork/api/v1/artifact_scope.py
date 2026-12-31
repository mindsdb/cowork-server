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
from typing import TYPE_CHECKING, Annotated, Generic, NamedTuple, TypeVar
from uuid import UUID

from fastapi import Depends, HTTPException, status

from cowork.db.scoped import ScopedSession, TenantScope, get_tenant_scope, tenant_scope_required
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
from cowork.services.artifact_roots import (
    ProjectRow,
    RootsPlan,
    adopted_rows_for,
    discover_roots,
    plan_project_roots,
    plan_scope_roots,
    recorded_location,
    recorded_source,
    scoped_project_row,
)
from cowork.services.artifacts import ProjectArtifacts, _org_mode

if TYPE_CHECKING:
    from cowork.services.artifact_visibility import ArtifactFacts, Seen, Settled
    from cowork.services.projects import ProjectService

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def _adopted_rows(scope: TenantScope = Depends(get_tenant_scope)) -> tuple[ProjectRow, ...]:
    """FastAPI dependency for `adopted_rows_for`. Takes the tenant scope, never
    the request's session, so it reads nothing on the event loop."""
    return await adopted_rows_for(scope)


AdoptedRowsDep = Annotated[tuple[ProjectRow, ...], Depends(_adopted_rows)]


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

    `is_own` false means the bytes sit in a co-member's private conversation
    workspace and the only reason resolution succeeded is the owner's
    draft-review grant on that artifact: the caller is a reviewer, and no
    route may let them mutate anything.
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
    # The row names the caller as the artifact's owner.
    mine: bool = False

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
    folder is a co-member's and needs the owner's review grant, the same as a
    scan that finds it. A row naming another project of the organization is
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
    lookup: _Lookup, *, artifact_id: str, org_id: str | None, read: Callable[[ResolvedArtifact], T],
) -> _Opened:
    """The file store half of a lookup by its location row: one root, one
    folder, its metadata, then `read` when that folder answers the request.
    A row that may answer and whose folder holds the id owns it, so a caller
    without the owner's review grant on a co-member's folder gets a 404
    rather than any other folder holding the id. Runs on a file store thread
    (run_efs)."""
    from cowork.services.artifact_draft_review import draft_review_allows

    recorded = resolve_recorded_folder(lookup.source, lookup.row.location.slug, artifact_id)
    if recorded.check is not FolderCheck.HOLDS or not lookup.serves:
        return _Opened(recorded.check)
    if lookup.own:
        artifact = ResolvedArtifact(lookup.source, recorded.folder, recorded.metadata, True)
    elif draft_review_allows(recorded.folder, org_id):
        artifact = ResolvedArtifact(lookup.source, recorded.folder, recorded.metadata, False)
    else:
        raise _not_found()
    return _Opened(recorded.check, ReviewedRead(artifact, read(artifact)))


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


def _one_of(held: list[HeldFolder], *, recorded: Location | None) -> HeldFolder:
    """The one folder of `held`, two or more holding the id, that answers: the
    one the id's location row names, or none, a 409."""
    if recorded is not None:
        for item in held:
            if recorded_location(item.source, item.folder) == recorded:
                return item
    raise _duplicated()


def _reviewable_among(
    matches: list[HeldFolder],
    *,
    own: list[ProjectArtifacts],
    org_id: str | None,
    recorded: Location | None,
) -> ResolvedArtifact:
    """What a scan answers from `matches`, every folder of the plan's roots
    that holds the id: the one in the caller's own roots; else, in org mode,
    a co-member's behind the owner's review grant. Two folders in the roots
    that decide are a 409, unless one is `recorded`, the folder a trusted
    location row names, which then answers; none the caller may read is a
    404."""
    mine = [match for match in matches if match.source in own]
    if len(mine) > 1:
        mine = [_one_of(mine, recorded=recorded)]
    if mine:
        return ResolvedArtifact(mine[0].source, mine[0].folder, mine[0].metadata, True)
    if not _org_mode() or not matches:
        raise _not_found()
    if len(matches) > 1:
        matches = [_one_of(matches, recorded=recorded)]

    from cowork.services.artifact_draft_review import draft_review_allows

    held = matches[0]
    if not draft_review_allows(held.folder, org_id):
        raise _not_found()
    return ResolvedArtifact(held.source, held.folder, held.metadata, False)


def _return_matches(
    plan: RootsPlan, *, artifact_id: str, own_first: bool
) -> tuple[list[ProjectArtifacts], list[HeldFolder]]:
    """A return must distinguish a failed read from an absent artifact.

    Read the caller's roots without the best-effort identity cache, then
    verify matches using only folder names discovered by the server. Other
    members' legacy roots retain the usual lookup and draft-review rules.
    """
    own = discover_roots(plan, own_only=True, strict=True).sources()
    matches: list[HeldFolder] = []
    for item in folders_holding_strictly(own, artifact_id=artifact_id):
        checked = resolve_recorded_folder(item.source, item.folder.name, artifact_id)
        if checked.check is FolderCheck.UNREADABLE:
            raise OSError("Could not verify the artifact for return")
        if checked.check is FolderCheck.HOLDS:
            matches.append(HeldFolder(item.source, checked.folder, checked.metadata))
    if plan.owner_filter and (not own_first or not matches):
        # Include co-members' workspaces when deciding a review grant or
        # recording every location. Never classify those as our own.
        readable = set(own)
        others = [root for root in discover_roots(plan).unfiltered() if root not in readable]
        matches.extend(artifact_folders_holding(others, artifact_id=artifact_id))
    return own, matches


def _scan_found(
    plan: RootsPlan,
    *,
    artifact_id: str,
    org_id: str | None,
    read: Callable[[ResolvedArtifact], T],
    own_first: bool,
    recorded: Location | None,
    for_return: bool = False,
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
    caller's own, so they may not change the row (_open_or_scan).

    `recorded` is the folder a trusted location row names: among two or more
    folders that would answer 409, it answers (_reviewable_among)."""
    if for_return:
        own, matches = _return_matches(plan, artifact_id=artifact_id, own_first=own_first)
    else:
        found = discover_roots(plan, own_only=own_first)
        matches = artifact_folders_holding(found.sources(), artifact_id=artifact_id) if own_first else []
        if not matches:
            if own_first:
                found = discover_roots(plan)
            matches = artifact_folders_holding(found.unfiltered(), artifact_id=artifact_id)
        own = found.sources()
    folders = _locations(matches)
    try:
        artifact = _reviewable_among(matches, own=own, org_id=org_id, recorded=recorded)
    except HTTPException as refusal:
        return _Scanned(folders, refusal=refusal)
    return _Scanned(folders, reviewed=ReviewedRead(artifact, read(artifact)))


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


def _trusted_row(lookup: _Lookup, opened: _Opened | None) -> Location | None:
    """The folder of a row that owns the id even when another folder holds
    it too: a row of the request's project that is not conflicted, and whose
    folder was not found stale."""
    if opened is None or opened.check is FolderCheck.STALE or not lookup.serves:
        return None
    return lookup.row.location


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
    scan_read: Callable[[ResolvedArtifact], T] | None = None,
    for_return: bool = False,
) -> _Found:
    """The file store half of a lookup: the row's folder (_open_recorded),
    then, unless it answered, the plan's roots (_scan_found). When rows are
    kept and the scan found one folder that would get a fresh unconflicted
    row, because the id has no row or the caller replaces a stale one, the
    folders are counted again strictly (_strictly_held). Runs on a file store
    thread (run_efs), so the lookup waits for a file store slot once.

    A scan run while a row that is not conflicted names a folder of the
    request's project, as after its open failed to read that folder, answers
    with that folder when it finds it among two or more (_trusted_row):
    another folder holding the id is a duplicate, not a conflict.

    When the row's folder holds the id but the row cannot answer, because
    the id is conflicted or the row names another project, the scan reads
    the caller's own roots first and records nothing: no row moves while its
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
            opened = _open_recorded(lookup, artifact_id=artifact_id, org_id=org_id, read=read)
            if opened.reviewed is not None:
                return _Found(opened)
    settled = opened is not None and opened.check is FolderCheck.HOLDS
    scanned = _scan_found(
        lookup.plan,
        artifact_id=artifact_id,
        org_id=org_id,
        read=scan_read or read,
        own_first=settled,
        recorded=_trusted_row(lookup, opened),
        for_return=for_return,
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


def _lookup_with_owner(session: ScopedSession, *, project_ref: str, artifact_id: str) -> _Lookup:
    """_lookup_for_request, marked ``mine`` when the location row's folder is
    recorded as the caller's own, which spares the sharing check."""
    lookup = _lookup_for_request(session, project_ref=project_ref, artifact_id=artifact_id)
    if lookup.source is None or not session.scope.user_id:
        return lookup
    from cowork.services.artifact_ownership import recorded_owner

    location = lookup.row.location
    owner = recorded_owner(
        session, project_id=location.project_id, conversation_id=location.conversation_id, slug=location.slug
    )
    return lookup._replace(mine=owner is not None and str(owner) == str(session.scope.user_id))


async def _seen(scope: TenantScope, artifact: ResolvedArtifact, *, artifact_id: str) -> Seen[str]:
    """What the artifact's own sharing gives the caller
    (cowork.services.artifact_visibility)."""
    from cowork.services.artifact_visibility import ask_off_loop

    settled = await run_db(partial(_settled, artifact=artifact, artifact_id=artifact_id), scope=scope)
    return await ask_off_loop(settled, scope=scope)


def _settled(session: ScopedSession, *, artifact: ResolvedArtifact, artifact_id: str) -> Settled[str]:
    from cowork.services.artifact_visibility import settle

    return settle(session, {artifact_id: _facts(session, artifact, artifact_id=artifact_id)})


async def _read_if_visible(
    scope: TenantScope, artifact: ResolvedArtifact, *, artifact_id: str, read: Callable[[ResolvedArtifact], T]
) -> ReviewedRead[T]:
    """``read`` of an artifact the caller owns or its own sharing includes them
    in; else 404, as for a missing artifact. MindsHub mode only."""
    if artifact_id in (await _seen(scope, artifact, artifact_id=artifact_id)).hidden:
        raise _not_found()
    if read is _read_nothing:
        return ReviewedRead(artifact, None)
    return ReviewedRead(artifact, await run_efs(partial(read, artifact), scope=scope))


async def shared_with_caller(scope: TenantScope, artifact: ResolvedArtifact, *, artifact_id: str) -> bool:
    """Whether MindsHub's rule names the caller, so they may comment. False
    for a public artifact, which has no rule."""
    artifact_id = _canonical_or_400(artifact_id)
    return artifact_id in (await _seen(scope, artifact, artifact_id=artifact_id)).shared


def _facts(session: ScopedSession, artifact: ResolvedArtifact, *, artifact_id: str) -> ArtifactFacts:
    """What the sharing check needs to know about a resolved artifact."""
    from cowork.services.artifact_ownership import resolve_artifact_owner
    from cowork.services.artifact_visibility import ArtifactFacts
    from cowork.services.artifacts import origin_conversation_id

    return ArtifactFacts(
        artifact_id=artifact_id,
        owner=resolve_artifact_owner(session, artifact.source, artifact.folder.name),
        origin=origin_conversation_id(artifact.metadata),
        location=recorded_location(artifact.source, artifact.folder),
    )


async def _review(
    scope: TenantScope,
    *,
    project_ref: str,
    artifact_id: str,
    read: Callable[[ResolvedArtifact], T],
    hide_unshared: bool = True,
    for_return: bool = False,
) -> ReviewedRead[T]:
    """The lookup behind review_artifact_for_request and
    review_artifact_and_read: the location row's folder when the row answers
    the request, else a scan of the project's roots, whose folders are then
    recorded unless they leave the row as it is. An artifact whose sharing
    doesn't include the caller is not found (_read_if_visible), unless
    ``hide_unshared`` is off, for a removal by someone who isn't its owner."""
    artifact_id = _canonical_or_400(artifact_id)
    lookup = await run_db(
        partial(
            _lookup_with_owner, project_ref=project_ref, artifact_id=artifact_id
        ),
        scope=scope,
    )
    keeps_rows = keeps_locations(scope)
    # Unless the caller is known to own the folder, their right to see it is
    # checked before ``read`` opens anything in it.
    checked = hide_unshared and scope.org_mode and bool(scope.user_id)
    found = await run_efs(
        partial(
            _open_or_scan,
            lookup,
            artifact_id=artifact_id,
            org_id=scope.org_id,
            read=_read_nothing if checked and not lookup.mine else read,
            scan_read=_read_nothing if checked else read,
            keeps_rows=keeps_rows,
            for_return=for_return,
        ),
        scope=scope,
    )
    opened, scanned, records, clears = found
    if scanned is None:
        if checked and not lookup.mine:
            return await _read_if_visible(scope, opened.reviewed.artifact, artifact_id=artifact_id, read=read)
        return opened.reviewed
    replaces = _replaced_row(lookup, opened)
    folders = scanned.folders or ()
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
    if checked:
        return await _read_if_visible(scope, scanned.reviewed.artifact, artifact_id=artifact_id, read=read)
    return scanned.reviewed


async def review_artifact_for_request(
    scope: TenantScope, project_ref: str, artifact_id: str, *, hide_unshared: bool = True,
    for_return: bool = False,
) -> ResolvedArtifact:
    """Resolve an artifact the caller may at least review, and say which it is.

    An artifact without a grant, or whose own sharing doesn't include the
    caller, is a 404 rather than a 403: the private case must not be
    distinguishable from a missing artifact.

    In org tenancy the artifact's location row names its folder, and the
    lookup opens only that one: the caller's own, or a co-member's behind the
    owner's review grant, and without that grant a 404, whatever other
    folder holds the id. Without a row that answers, or when its folder no
    longer holds the artifact, the lookup lists the project's roots: the
    caller's own folder answers, else a co-member's behind the grant, and two
    folders in the roots that decide are a 409, unless a row that is not
    conflicted names one of them, which then answers. That scan reads every
    folder of the project holding the id and records them
    (cowork.services.artifact_locations.record_checked_folders): a row names
    the id's folder only when one folder holds it, and an id two folders hold
    before any row names one of them is marked conflicted, so its lookups
    keep listing the roots. While the row's folder holds the id but the row
    cannot answer (a conflicted id, or a row naming another project), the
    lookup reads the caller's own roots first and records nothing, except a
    conflicted mark it clears (_open_or_scan).

    One database unit reads the project row, the conversations the caller
    owns and the location row (run_db), then one file store call opens the
    row's folder or lists the roots (run_efs): no pooled connection is held
    while a stat waits on the file server, the event loop never waits for
    either, and the lookup waits for a file store slot once. A scan whose
    folders can change the row records them in another database unit after
    that call. Unless the row names the caller as the owner, one more database
    unit, and MindsHub when its rule decides, then settle whether they see the
    artifact (cowork.services.artifact_visibility).
    """
    return (
        await _review(
            scope,
            project_ref=project_ref,
            artifact_id=artifact_id,
            read=_read_nothing,
            hide_unshared=hide_unshared,
            for_return=for_return,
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
    the artifact run in the lookup's file store call when the location row
    names the caller as the owner, so the owner waits for a file store slot
    once. Anyone else's read runs in a file store call of its own, after the
    check that they may see the artifact. A database unit the route runs after this, such as the
    review entry's capabilities read, can still answer 503 when no connection
    frees within POOL_TIMEOUT.

    Only for a route whose authorization ends with the review: ``read`` runs
    for a reviewer as well as the owner, so it may read only what a reviewer
    may see. An owner-only route checks ownership in a database unit after
    the lookup, and reads in a file store call of its own after that check.
    """
    return await _review(scope, project_ref=project_ref, artifact_id=artifact_id, read=read)
