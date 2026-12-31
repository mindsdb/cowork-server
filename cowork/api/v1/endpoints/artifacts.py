"""Artifacts API endpoints.

Ported from cowork/server/routes/artifacts.py. Provides listing,
preview, iframe mount, open-in-OS, and reveal-in-finder for
agent-produced artifacts.
"""
from __future__ import annotations

import errno
import logging
import mimetypes
import os
import re
import secrets
import stat as stat_module
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NamedTuple
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.responses import Response
from pydantic import BaseModel
from sqlmodel import Session

from cowork.services.product_permissions import require_product_permission
from cowork.services.sharing_contract import ShareRole
from cowork.db.scoped import (
    ScopedSession,
    ScopedSessionDep,
    TenantScope,
    get_tenant_scope,
)
from cowork.db.session import get_session
from cowork.principal import Principal, can_manage_org, get_principal
from cowork.preview_host.capability import app_label
from cowork.preview_host.listener import preview_url
from cowork.api.v1.permissions import AuthenticatedInOrgMode, DesktopOnly, OpenByDesign, WindowProof, require
from cowork.api.v1.artifact_preview import (
    artifact_response_headers,
    html_preview_response,
    comment_layer_version,
    wants_html_preview,
)
from cowork.api.v1.artifact_scope import (
    AdoptedRowsDep, review_artifact_and_read, scoped_project_id_for_request,
)
from cowork.db.units import FilesystemBusy, run_db, run_efs, run_on_unit_threads
from cowork.common.logger import log_context
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.minds_tls import PublisherUnavailable
from cowork.common.paths import dir_scandir, dir_stat, open_pinned_child
from cowork.api.v1.endpoints.live_apps import LiveAppRoute
from cowork.schemas.artifact_access import ArtifactStatusView
from cowork.schemas.artifact_card import ArtifactCard
from cowork.schemas.live_apps import (
    LiveAppCopyRef,
    LiveAppDuplicateRequest,
    LiveAppShareRequest,
    LiveAppShareResponse,
    SharedLiveAppResponse,
)
from cowork.services import artifact_bundle
from cowork.services.adopted_preview import AdoptedPreview, PreviewSnapshot
from cowork.services.artifact_identity import canonical_artifact_id
from cowork.services.artifact_metadata import is_widget
from cowork.services.artifact_locations import Location, forget_location
from cowork.services.artifact_roots import (
    ProjectRow,
    RootsPlan,
    adopted_artifacts_sources,
    adopted_rows_for,
    artifacts_sources_for_scan,
    held_root_of,
    plan_project_roots,
    plan_scope_roots,
    readable_sources,
    recorded_location,
    with_held_roots,
)
from cowork.services.artifacts import (
    LIST_CARDS,
    BackendPreviewRefused,
    ExecutionRefused,
    ListCandidate,
    ProjectArtifacts,
    _is_single_named_file,
    _org_mode,
    _project_artifacts_base,
    artifact_id_for_folder as _artifact_id_for_folder,
    cards_for_candidates,
    delete_artifact as _delete_artifact,
    delete_artifact_from_source as _delete_artifact_from_source,
    list_artifacts as _list_artifacts,
    list_candidates,
    mount_preview,
    preview_artifact as _preview_artifact,
    preview_mount_for,
    resolve_artifact_path,
    reveal_in_file_manager,
)
from cowork.services.artifact_visibility import (
    ArtifactFacts,
    Seen,
    Settled,
    ask,
    ask_off_loop,
    hidden_by_records,
    settle,
)
from cowork.services.projects import ProjectService, is_comparison_sandbox

if TYPE_CHECKING:
    from cowork.services.artifact_export import ExportSource
    from cowork.services.artifact_sort_times import NewestFolders
    from cowork.services.live_apps import CopyOfShare

logger = logging.getLogger(__name__)

router = APIRouter()
SessionDep = Annotated[Session, Depends(get_session)]
ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]


class _PathBody(BaseModel):
    path: str


@dataclass(frozen=True)
class _ArtifactDeleteRef:
    """A canonical identity or a validated legacy folder name."""

    artifact_id: str | None = None
    legacy_slug: str | None = None


_LEGACY_SLUG = re.compile(r"[^/\\\x00]{1,255}\Z")


def _artifact_delete_ref(value: str) -> _ArtifactDeleteRef:
    """Validate the polymorphic ``/{slug}`` compatibility parameter.

    Current clients send an artifact UUID. Older desktop clients send the
    artifact folder's direct-child name, so that form cannot be narrowed to a
    UUID without breaking them. It can still be made a genuine single segment:
    separators, NUL, dot segments and overlong filesystem names are refused
    before any artifacts directory is inspected.
    """
    try:
        return _ArtifactDeleteRef(artifact_id=UUID(value).hex)
    except (ValueError, TypeError, AttributeError):
        pass
    if value in {".", ".."} or _LEGACY_SLUG.fullmatch(value) is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid artifact identity",
        )
    return _ArtifactDeleteRef(legacy_slug=value)


def _artifact_folder_name(source, folder: Path) -> str:
    """Reduce an identity result to one direct child of its authorized root."""
    try:
        relative = folder.relative_to(Path(source.base))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact not found",
        ) from exc
    if len(relative.parts) != 1 or relative.name in {"", ".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact not found",
        )
    return relative.name


def _legacy_artifact_for_sources(sources, folder_name: str, *, for_return: bool = False):
    """Find an exact, real directory entry below an authorized pinned root."""
    from cowork.services.artifact_identity import opened_artifact_root

    for source in sources:
        try:
            with opened_artifact_root(source) as root:
                with dir_scandir(root) as entries:
                    for entry in entries:
                        if entry.name != folder_name:
                            continue
                        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                            break
                        return source, root.path / entry.name
        except (FileNotFoundError, NotADirectoryError, ValueError):
            continue
        except OSError as exc:
            if for_return and exc.errno != errno.ELOOP:
                raise
    return None, None


def _legacy_artifact_for_return(plan: RootsPlan, folder_name: str):
    """Read only the authorized roots, reporting storage failures to Give back."""
    from cowork.services.artifact_roots import discover_roots

    sources = discover_roots(plan, own_only=True, strict=True).sources()
    return _legacy_artifact_for_sources(sources, folder_name, for_return=True)


def _legacy_artifact_in_plan(plan: RootsPlan, folder_name: str):
    """``_legacy_artifact_for_sources`` over the roots ``plan`` names that the
    caller may read, found on the same thread, so a legacy delete's lookup is
    one file store call."""
    return _legacy_artifact_for_sources(readable_sources(plan), folder_name)


# ``no-cache`` mirrors the FileResponse headers used elsewhere so a rebuilt
# artifact is always re-fetched.
# The two functions below hold the logic; the routes under them are thin adapters.
# Keeping them separate means the tenancy behavior is testable without FastAPI's
# Query sentinels standing in for the defaults.


def _artifact_cards(session, sources) -> list[ArtifactCard]:
    """The cards of ``sources``, with the file store and the database read in
    turn on the calling thread. The routes read the two halves in their own
    worker threads instead (``_cards_for``)."""
    # Org-mode cards leave out owner-side fields in `_prepare_artifact_card`.
    found = _sources_and_cards(find_sources=lambda: sources)
    settled = _settled_cards(session, sources=found.sources, cards=found.cards)
    return _seen_cards([card.card for card in found.cards], ask(settled, scope=session.scope))


class _FoundCard(NamedTuple):
    """One card as the file store half found it, with the export source its
    capabilities read. That is found there too: it can lstat the card's
    primary file."""

    card: ArtifactCard
    export_source: ExportSource


class _SourcesAndCards(NamedTuple):
    """The file store half of a card list: the roots, the cards of the
    artifacts in them before the owner reads, and, when the list fell back
    to reading every folder, the shared roots whose sort-time rows named a
    folder that is gone or that opened and built no card (_newest_cards)."""

    sources: list[ProjectArtifacts]
    cards: list[_FoundCard]
    stale: tuple[ProjectArtifacts, ...]


def _sources_and_cards(
    *,
    find_sources: Callable[[], list[ProjectArtifacts]],
    newest: NewestFolders | None = None,
    skip: frozenset[Location] = frozenset(),
    limit: int = LIST_CARDS,
) -> _SourcesAndCards:
    """The roots ``find_sources`` finds and their cards, each with its export
    source, on the calling thread. With ``newest``, the plan's newest folders
    (RootsPlan.newest), only those folders are opened, beside every folder
    of the projects in newest.unread (_newest_cards). ``skip`` names folders
    to leave unopened: those already known to be hidden from the caller, and
    ``limit`` is how many cards to build."""
    from cowork.services.artifact_export import card_export_source

    sources = find_sources()
    stale: tuple[ProjectArtifacts, ...] = ()
    if newest is None:
        cards = cards_for_candidates(
            _unskipped(list_candidates(sources, indexes=range(len(sources))), skip), limit=limit
        ).cards if limit > LIST_CARDS else _list_artifacts(sources)
    else:
        cards, stale = _newest_cards(sources, newest, skip=skip, limit=limit)
    return _SourcesAndCards(
        sources=sources,
        cards=[_FoundCard(card, card_export_source(card)) for card in cards],
        stale=stale,
    )


def _unskipped(candidates: list[ListCandidate], skip: frozenset[Location]) -> list[ListCandidate]:
    if not skip:
        return candidates
    return [
        candidate for candidate in candidates
        if recorded_location(candidate.source, Path(candidate.source.base) / candidate.name) not in skip
    ]


class _NewestCards(NamedTuple):
    """What _newest_cards built: the cards, and the shared roots whose rows
    named a folder its read of every folder did not find, or one that
    opened and built no card (ListedCards.no_card)."""

    cards: list[ArtifactCard]
    stale: tuple[ProjectArtifacts, ...]


def _newest_cards(
    sources: list[ProjectArtifacts],
    newest: NewestFolders,
    *,
    skip: frozenset[Location] = frozenset(),
    limit: int = LIST_CARDS,
) -> _NewestCards:
    """The cards of the folders ``newest`` names among ``sources``, and of
    every folder in the roots of the projects in newest.unread, whose rows
    the list cannot trust (NewestFolders.unread). Those roots are read here
    in full (list_candidates), and their folders sort with the rows'
    folders, newest first, then by root and name, as a walk of every folder
    orders them (cards_for_candidates). A row whose name a walk skips
    (artifact_identity.is_listable_folder_name) names no folder to open.

    When the rows were cut at the query's limit, a folder past the cut is no
    newer than the last row kept. The query cuts a run of equal times by
    name, while a walk sorts it by root first, so a folder at that row's
    time may sort above the rows kept at it. When newest_folders read the
    whole run (NewestFolders.tied, ties_read), the candidates at least as
    new as that row are sure to sort as a walk sorts them; otherwise only
    those newer are. When those build fewer than LIST_CARDS cards, every
    folder of ``sources`` is read instead, so neither a run too long to
    read nor rows of folders that are gone or build no card leave the list
    short or out of order. Then each shared root comes back in ``stale``
    when one of its rows names a folder that read did not find, or a
    folder that opened but built no card (ListedCards.no_card says when).
    The location check of the project then drops the rows of the folders
    it finds gone or holding no id, and keeps the rows of the folders it
    could not read, as on EIO. So a folder whose id read keeps failing
    that way, or that builds no card on a host without procfs, keeps its
    row, and each list that falls back asks for the check again, which
    the poll starts at most once per SELF_HEAL_INTERVAL_S. A legacy root's
    rows come back in none: the location check lists only the project's
    shared root, so it could not drop them."""
    from cowork.services.artifact_identity import is_listable_folder_name
    from cowork.services.held_artifact_roots import HeldRoot

    index: dict[HeldRoot, int] = {}
    for position, source in enumerate(sources):
        root = held_root_of(source)
        if root is not None:
            index.setdefault(root, position)
    recorded = [
        ListCandidate(row.sort_time, position, row.slug, sources[position])
        for row in newest.rows + newest.tied
        if is_listable_folder_name(row.slug)
        and (position := index.get(HeldRoot(row.project_id, row.conversation_id))) is not None
    ]
    walked_at = {
        position
        for position, source in enumerate(sources)
        if source.project_id is not None and UUID(source.project_id) in newest.unread
    }
    walked = list_candidates(sources, indexes=sorted(walked_at))
    candidates = recorded + walked
    if not newest.complete:
        oldest_kept = newest.rows[-1].sort_time
        if newest.ties_read:
            candidates = [candidate for candidate in candidates if candidate.sort_time >= oldest_kept]
        else:
            candidates = [candidate for candidate in candidates if candidate.sort_time > oldest_kept]
    listed = cards_for_candidates(_unskipped(candidates, skip), limit=limit)
    if newest.complete or len(listed.cards) >= limit:
        return _NewestCards(cards=listed.cards, stale=())
    every = walked + list_candidates(
        sources, indexes=[position for position in range(len(sources)) if position not in walked_at]
    )
    # The folders the read of every folder found, less those that opened
    # and built no card above.
    usable = {(candidate.source_index, candidate.name) for candidate in every}.difference(
        (candidate.source_index, candidate.name) for candidate in listed.no_card
    )
    shared_at = {position for root, position in index.items() if root.conversation_id is None}
    stale_at = {
        candidate.source_index
        for candidate in recorded
        if candidate.source_index in shared_at and (candidate.source_index, candidate.name) not in usable
    }
    return _NewestCards(
        cards=cards_for_candidates(_unskipped(every, skip), limit=limit).cards,
        stale=tuple(sources[position] for position in sorted(stale_at)),
    )


def _browsable_sources(*, plan: RootsPlan) -> list[ProjectArtifacts]:
    """The roots of ``plan`` the caller may read, without the model-comparison
    sides. Only the unfiltered list uses this: it means every project a person
    browses, while the same roots also resolve artifacts by id, and a
    comparison's own artifacts must keep resolving."""
    return [
        source for source in readable_sources(plan) if not is_comparison_sandbox(source.project_name)
    ]


async def _cards_for(
    scope: TenantScope,
    find_sources: Callable[[], list[ProjectArtifacts]],
    *,
    newest: NewestFolders | None = None,
    include_widgets: bool = True,
) -> list[ArtifactCard]:
    """``_artifact_cards`` with the roots found and their folders walked in one
    file store call, then the owner reads in a database unit, so no pooled
    connection waits on the file server. ``find_sources`` runs in that file
    store call. ``newest``, a plan's newest folders (RootsPlan.newest),
    limits the walk to those folders and every folder of the projects in
    newest.unread (_newest_cards).

    When the list falls back to reading every folder (_newest_cards), a
    shared root whose rows named a folder that is gone, or one that opened
    and built no card, asks for its project's location check
    (_ask_for_location_checks). That check drops the rows of the folders
    it finds gone or holding no id, so the project's later lists open only
    its newest folders again, and keeps the rows of the folders it could
    not read.

    The walk stops at LIST_CARDS, before anyone knows which artifacts are
    hidden from the caller. When it filled up and some were, it runs again
    without them (_hidden_and_rows) and builds twice as many cards each time,
    until it holds LIST_CARDS cards the caller sees or every one there is."""
    skip: frozenset[Location] = frozenset()
    limit = LIST_CARDS
    confirmed: set[str] = set()
    while True:
        found = await run_efs(
            partial(_sources_and_cards, find_sources=find_sources, newest=newest, skip=skip, limit=limit),
            scope=scope,
        )
        _ask_for_location_checks(scope, roots=found.stale)
        settled = await run_db(partial(_settled_cards, sources=found.sources, cards=found.cards), scope=scope)
        new = await ask_off_loop(
            settled._replace(ask={folder: name for folder, name in settled.ask.items() if name not in confirmed}),
            scope=scope,
        )
        # Kept across passes, so a later answer that fails takes nothing back.
        confirmed |= {settled.ask[folder] for folder in new.shared}
        shared = frozenset(folder for folder, name in settled.ask.items() if name in confirmed)
        seen = Seen(settled.hidden | (settled.ask.keys() - shared), shared)
        by_base = {Path(source.base): source for source in found.sources}
        located = {
            folder: recorded_location(by_base[Path(folder).parent], Path(folder))
            for folder in (card.card.folder for card in found.cards)
        }
        hidden = {location for folder, location in located.items() if location and folder in seen.hidden}
        if not hidden or len(found.cards) < limit or len(found.cards) - len(seen.hidden) >= LIST_CARDS:
            break
        if limit == LIST_CARDS:
            known, newest = await run_db(
                partial(_hidden_and_rows, sources=found.sources, newest=newest), scope=scope
            )
            hidden |= known - {location for folder, location in located.items() if folder not in seen.hidden}
        skip |= hidden
        limit *= 2
    cards = _seen_cards([card.card for card in found.cards], seen)[:LIST_CARDS]
    return cards if include_widgets else [card for card in cards if not is_widget(card.display)]


# The rows a list reads once hidden artifacts left it short: enough to hold
# every artifact of the projects it spans, so it needn't walk their folders.
_REFILL_CANDIDATES = 20_000


def _hidden_and_rows(
    session, *, sources: list[ProjectArtifacts], newest: NewestFolders | None
) -> tuple[frozenset[Location], NewestFolders | None]:
    """What the database alone knows to be hidden in ``sources``, and the sort-time
    rows of all their folders when the list reads those."""
    from cowork.services.artifact_sort_times import newest_folders

    roots = {root: source for source in sources if (root := held_root_of(source)) is not None}
    known = hidden_by_records(session, roots).hidden
    if newest is None:
        return known, None
    timed = [root for root in roots if root.project_id not in newest.unread]
    rows = newest_folders(session, roots=timed, limit=_REFILL_CANDIDATES)
    return known, rows._replace(unread=rows.unread | newest.unread) if rows is not None else None


def _ask_for_location_checks(scope: TenantScope, *, roots: tuple[ProjectArtifacts, ...]) -> None:
    """Ask for the location check of each shared root in ``roots``: the
    self-heal's listing of that root, which drops the sort time of each
    folder it finds gone or holding no id, and keeps that of each folder
    it could not read (artifact_sort_times.reconcile_sort_times). A root
    lands in ``roots`` when the list fell back to reading every folder and
    one of its rows named a folder that is gone or that opened and built
    no card (_newest_cards). Asked for in the scope of
    ``scope``'s organization with no user (scope_for_org), as the heal
    sweep asks (artifact_heal_sweep), so every member's list of the
    project asks for the one check. An entry in an in-memory set that the
    poll starts (artifact_autopublish.request_project_location_check): no
    write, and no file store call."""
    if not roots:
        return
    from cowork.db.scoped import scope_for_org
    from cowork.services.artifact_autopublish import request_project_location_check

    project_scope = scope_for_org(scope.org_id)
    for root in roots:
        request_project_location_check(artifacts_base=Path(root.base), scope=project_scope, project_id=root.project_id)


def _settled_cards(session, *, sources, cards: list[_FoundCard]) -> Settled[str]:
    """The database half of the cards: each card's owner, its capabilities and,
    with live apps, who shared it, then what the database says of whether the
    caller sees it, by the card's folder. Reads no artifact folder: the file
    store half found each card's export source (``_sources_and_cards``)."""
    from cowork.services.artifact_ownership import (
        OwnerRequest,
        resolve_artifact_owners_by_source,
    )
    from cowork.services.artifact_permissions import artifact_capabilities

    # Capabilities are a property of each ARTIFACT: in org mode a project root is
    # shared by every member (ENG-2056), so each card's owner is resolved on its
    # own. Project roots' owners are read in one query for every root together,
    # and legacy roots' in one more (the unfiltered listing spans every project
    # of the organization).
    by_base = {Path(source.base): source for source in sources}
    cards_by_base: dict[Path, list[tuple[str, _FoundCard]]] = {}
    for found in cards:
        folder = Path(found.card.folder)
        if folder.parent in by_base:
            cards_by_base.setdefault(folder.parent, []).append((folder.name, found))
    roots = list(cards_by_base.items())
    owners_by_root = resolve_artifact_owners_by_source(
        session,
        [
            OwnerRequest(source=by_base[base], slugs=tuple(slug for slug, _ in entries))
            for base, entries in roots
        ],
    )
    facts: dict[str, ArtifactFacts] = {}
    for (base, entries), resolutions in zip(roots, owners_by_root, strict=True):
        source = by_base[base]
        for slug, found in entries:
            facts[found.card.folder] = ArtifactFacts(
                artifact_id=found.card.id,
                owner=resolutions[slug],
                origin=found.card.origin_conversation_id,
                location=recorded_location(source, Path(found.card.folder)),
            )
            found.card.capabilities = artifact_capabilities(
                session,
                source,
                slug,
                resolution=resolutions[slug],
                export_source=found.export_source,
                display=found.card.display,
            )
    plain = [found.card for found in cards]
    _mark_received_live_apps(session, cards_by_base=cards_by_base, by_base=by_base, cards=plain)
    return settle(session, facts)


def _seen_cards(cards: list[ArtifactCard], seen: Seen[str]) -> list[ArtifactCard]:
    """The cards of the artifacts the caller sees, each saying whether they
    may comment: on someone else's, only when its sharing rule names them."""
    listed = [card for card in cards if card.folder not in seen.hidden]
    for card in listed:
        if card.capabilities and not card.capabilities["canEdit"]:
            card.capabilities = {**card.capabilities, "canComment": card.folder in seen.shared}
    return listed


def _mark_received_live_apps(
    session,
    *,
    cards_by_base: dict[Path, list[tuple[str, _FoundCard]]],
    by_base: dict[Path, ProjectArtifacts],
    cards: list[ArtifactCard],
) -> None:
    """With live apps on, give each card ``receivedFrom``: the owner's email
    for a copy the caller duplicated from a share, from the server's own
    record of the copy (cowork.services.live_apps.received_from), else None."""
    from cowork.code_sandbox import live_apps_on

    scope = getattr(session, "scope", None)
    if not live_apps_on() or scope is None or not scope.personal:
        return
    from cowork.services.live_apps import received_from

    received = received_from(session, partition_id=scope.org_id)
    for card in cards:
        card.received_from = None
    for base, entries in cards_by_base.items():
        project_id = by_base[base].project_id
        if not project_id:
            continue
        for slug, found in entries:
            owner_email = received.get((UUID(str(project_id)), slug))
            if owner_email:
                found.card.received_from = {"email": owner_email}


def _plan_scoped_project(session, *, project_ref: str) -> RootsPlan:
    """The database half of root discovery for one project, run as a unit:
    the server's own id for the selector, then the plan of that project's
    roots, with the roots its held rows name (with_held_roots). So the list
    of one project opens only those, and a delete by an old folder name
    finds only what that list shows. It reads no sort-time row: the list
    reads those in its own unit (_listed_project_plan), and the delete and
    the live-app duplicate have no use for them.

    ``scoped_project_id_for_request`` first enumerates the tenant-scoped
    project catalog and uses the client UUID only as an in-memory equality
    key, so root discovery receives the matching database value."""
    server_project_id = scoped_project_id_for_request(session, project_ref)
    try:
        return with_held_roots(session, plan_project_roots(session, server_project_id))
    except ValueError as exc:
        # The project can disappear between catalog recovery and root discovery.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown project",
        ) from exc


def _listed_project_plan(session, *, project_ref: str) -> RootsPlan:
    """The list of one project's plan: _plan_scoped_project's, with the
    newest folders of its roots (_with_newest), in one database unit."""
    plan = _plan_scoped_project(session, project_ref=project_ref)
    return _with_newest(session, plan, sources_of=readable_sources)


# Twice the cards a list shows: a folder deleted since its row was written
# costs the list one of these, and a list left short reads every folder.
_NEWEST_CANDIDATES = 2 * LIST_CARDS


def _with_newest(
    session, plan: RootsPlan, *, sources_of: Callable[[RootsPlan], list[ProjectArtifacts]]
) -> RootsPlan:
    """``plan`` with the newest folders of the roots its held rows name
    (artifact_sort_times.newest_folders): the roots ``sources_of`` expands
    the plan to, without the projects in its ``walk``. Those have no held
    rows from the held-root backfill, so their rows may not name every
    root, and finding the roots would list the file store inside this
    database unit, so the list reads every folder of them instead: they
    join newest.unread (_newest_cards). Unchanged before the plan trusts the
    held rows (no ``held``), in a scope that keeps no rows, and before the
    sort times' backfill has written its sentinel."""
    from dataclasses import replace

    from cowork.services.artifact_sort_times import newest_folders

    if plan.held is None:
        return plan
    held_only = replace(plan, projects=tuple(project for project in plan.projects if project.id not in plan.walk))
    roots = [root for source in sources_of(held_only) if (root := held_root_of(source)) is not None]
    newest = newest_folders(session, roots=roots, limit=_NEWEST_CANDIDATES)
    if newest is None:
        return plan
    return replace(plan, newest=newest._replace(unread=newest.unread | plan.walk))


def _listed_scope_plan(session) -> RootsPlan:
    """The unfiltered list's plan: every project of the caller's scope, with
    the roots the held rows name (with_held_roots) and the newest folders of
    those it browses (_with_newest), in one database unit."""
    plan = with_held_roots(session, plan_scope_roots(session))
    return _with_newest(session, plan, sources_of=lambda listed: _browsable_sources(plan=listed))


async def _scoped_project_plan(
    scope: TenantScope, project_id: UUID | str, *, listed: bool = False
) -> RootsPlan:
    """The plan of one request-selected project's roots, read in a database
    unit: with ``listed``, the list's, with the newest folders of its roots
    (_listed_project_plan), and otherwise without them
    (_plan_scoped_project), for the delete by an old folder name and the
    live-app duplicate.

    ``basename`` is intentionally applied even though FastAPI already typed the
    route value as a UUID. Snyk recognizes this standard path-leaf operation as
    a sanitizer, while it does not model FastAPI's coercion or the server-catalog
    equality boundary in ``_plan_scoped_project``. Equality with the original
    preserves UUID semantics instead of silently accepting a path whose last
    component happens to be one."""
    raw_project_ref = str(project_id)
    project_ref = os.path.basename(raw_project_ref)
    if project_ref != raw_project_ref:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid project",
        )
    unit = _listed_project_plan if listed else _plan_scoped_project
    return await run_db(partial(unit, project_ref=project_ref), scope=scope)


def _desktop_source_path_keys(source) -> set[str]:
    """Exact legacy path spellings for one server-discovered desktop source."""
    project_dir = Path(source.base).parent.parent
    candidates = {os.path.normpath(str(project_dir))}
    try:
        candidates.add(os.path.normpath(str(project_dir.resolve(strict=False))))
    except OSError:
        pass
    return candidates


@dataclass(frozen=True)
class _DesktopSourceCatalogEntry:
    """One server-discovered source and its accepted legacy path spelling."""

    path_key: str
    project_name: str
    source: object


def _desktop_registered_path_catalog(
    *, scope: TenantScope | None, adopted: tuple[ProjectRow, ...] = ()
) -> tuple[_DesktopSourceCatalogEntry, ...]:
    """Build the complete legacy source catalog of ``scope``'s projects, and
    of `adopted`, its projects in a folder the user chose, without an HTTP
    selector. `project_name` stays the folder's basename: it is the key the
    request's own basename is compared with, not the name cards show."""
    return tuple(
        _DesktopSourceCatalogEntry(
            path_key=path_key,
            project_name=os.path.basename(str(Path(source.base).parent.parent)),
            source=source,
        )
        for source in artifacts_sources_for_scan(scope=scope) + adopted_artifacts_sources(adopted)
        for path_key in sorted(_desktop_source_path_keys(source))
    )


def _desktop_registered_source(
    catalog: tuple[_DesktopSourceCatalogEntry, ...],
    requested: str,
    project_name: str,
):
    """Select the exact server source for a registered legacy path.

    This selector performs comparisons only: all Path operations happened in
    ``_desktop_registered_path_catalog`` before the HTTP path entered the
    operation. Returning the catalog's source, rather than rescanning by leaf
    name, preserves exact-path semantics when two roots share a basename.
    """
    for entry in catalog:
        if secrets.compare_digest(
            entry.path_key, requested
        ) and secrets.compare_digest(entry.project_name, project_name):
            return entry.source
    return None


def _normalized_lookup_key(value: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.expanduser(value)))


def _server_path_keys(candidate: Path, source_base: Path) -> tuple[set[str], str | None]:
    """Lookup spellings derived exclusively from a server-discovered path."""
    absolute = {_normalized_lookup_key(str(candidate))}
    try:
        absolute.add(_normalized_lookup_key(str(candidate.resolve(strict=False))))
    except OSError:
        pass
    # macOS exposes temporary/project trees through both /var and /private/var.
    for key in tuple(absolute):
        private_prefix = f"{os.sep}private{os.sep}"
        if key.startswith(private_prefix):
            absolute.add(key[len(f"{os.sep}private"):])
    try:
        relative = _normalized_lookup_key(str(candidate.relative_to(source_base)))
    except ValueError:
        relative = None
    return absolute, relative


def _matches_server_path(
    candidate: Path,
    source_base: Path,
    requested: str,
    relative_requested: str,
) -> bool:
    absolute, relative = _server_path_keys(candidate, source_base)
    return requested in absolute or (
        relative is not None and relative_requested == relative
    )


def _pinned_artifact_match(
    directory,
    logical_folder: Path,
    source_base: Path,
    requested: str,
    relative_requested: str,
    *,
    allow_directory: bool = True,
) -> Path | None:
    """Return an exactly matched real file (or the artifact root) by scanning."""
    if allow_directory and _matches_server_path(
        logical_folder, source_base, requested, relative_requested
    ):
        return logical_folder
    try:
        with dir_scandir(directory) as entries:
            discovered = sorted(entries, key=lambda entry: entry.name)
    except OSError:
        return None
    for entry in discovered:
        try:
            mode = entry.stat(follow_symlinks=False).st_mode
        except OSError:
            continue
        logical = logical_folder / entry.name
        if stat_module.S_ISREG(mode):
            if _matches_server_path(
                logical, source_base, requested, relative_requested
            ):
                return logical
            continue
        if not stat_module.S_ISDIR(mode):
            continue
        try:
            child = open_pinned_child(directory, entry.name)
        except OSError:
            continue
        try:
            matched = _pinned_artifact_match(
                child,
                logical,
                source_base,
                requested,
                relative_requested,
                allow_directory=False,
            )
        finally:
            child.close()
        if matched is not None:
            return matched
    return None


def _pinned_loose_status(directory, logical_file: Path) -> ArtifactStatusView:
    """Status for a metadata-less legacy file using its pinned parent record."""
    from cowork.services.artifacts import _load_published_map_pinned, loose_file_status

    return loose_file_status(
        directory.path, logical_file, published_map=_load_published_map_pinned(directory)
    )


def _pinned_loose_match(
    directory,
    logical_directory: Path,
    source_base: Path,
    requested: str,
    relative_requested: str,
) -> ArtifactStatusView | None:
    """Find an exact real file below a metadata-less legacy directory."""
    try:
        with dir_scandir(directory) as entries:
            discovered = sorted(entries, key=lambda entry: entry.name)
    except OSError:
        return None
    for entry in discovered:
        try:
            mode = entry.stat(follow_symlinks=False).st_mode
        except OSError:
            continue
        logical = logical_directory / entry.name
        if stat_module.S_ISREG(mode):
            if _matches_server_path(
                logical, source_base, requested, relative_requested
            ):
                return _pinned_loose_status(directory, logical)
            continue
        if not stat_module.S_ISDIR(mode):
            continue
        try:
            child = open_pinned_child(directory, entry.name)
        except OSError:
            continue
        try:
            result = _pinned_loose_match(
                child,
                logical,
                source_base,
                requested,
                relative_requested,
            )
        finally:
            child.close()
        if result is not None:
            return result
    return None


def _desktop_artifact_status_for_path(
    path: str, *, scope: TenantScope | None, adopted: tuple[ProjectRow, ...] = ()
) -> ArtifactStatusView:
    """Match a legacy path only against entries scanned from ``scope``'s roots
    and the roots of `adopted`, the caller's projects in a folder they chose.

    The request is reduced to a string lookup key. Every card and folder key is
    built first from server-discovered ``ProjectArtifacts`` roots, so no
    request-derived value is ever opened, joined to a root, or passed to a
    path-oriented status helper. Only the one exactly matched artifact is then
    built into a card, preserving legacy loose-file status without eagerly
    hashing every artifact on each window-focus poll.
    """
    if not path or "\x00" in path:
        return ArtifactStatusView()
    requested = _normalized_lookup_key(path)
    relative_requested = requested
    artifacts_prefix = f"artifacts{os.sep}"
    if relative_requested.startswith(artifacts_prefix):
        relative_requested = relative_requested[len(artifacts_prefix):]

    from cowork.services.artifact_identity import (
        _opened_child_directory,
        opened_artifact_root,
    )
    from cowork.services.artifacts import card_for_folder

    for source in artifacts_sources_for_scan(scope=scope) + adopted_artifacts_sources(adopted):
        source_base = Path(source.base)
        try:
            with opened_artifact_root(source) as root:
                with dir_scandir(root) as entries:
                    discovered = sorted(entries, key=lambda entry: entry.name)
                for entry in discovered:
                    try:
                        mode = entry.stat(follow_symlinks=False).st_mode
                    except OSError:
                        continue
                    logical = root.path / entry.name
                    if stat_module.S_ISREG(mode):
                        if _matches_server_path(
                            logical,
                            source_base,
                            requested,
                            relative_requested,
                        ):
                            return _pinned_loose_status(root, logical)
                        continue
                    if not stat_module.S_ISDIR(mode):
                        continue
                    try:
                        with _opened_child_directory(root, entry.name) as folder:
                            try:
                                metadata_stat = dir_stat(
                                    folder,
                                    "metadata.json",
                                    follow_symlinks=False,
                                )
                                is_artifact = stat_module.S_ISREG(
                                    metadata_stat.st_mode
                                )
                            except OSError:
                                is_artifact = False
                            if not is_artifact:
                                loose = _pinned_loose_match(
                                    folder,
                                    logical,
                                    source_base,
                                    requested,
                                    relative_requested,
                                )
                                if loose is not None:
                                    return loose
                                continue
                            matched = _pinned_artifact_match(
                                folder,
                                logical,
                                source_base,
                                requested,
                                relative_requested,
                            )
                            if matched is None:
                                continue
                            card = card_for_folder(
                                logical,
                                scope=scope,
                                project_id=source.project_id,
                                project_name=source.project_name,
                                _pinned_folder=folder,
                                _pinned_root=root,
                            )
                            if card is not None:
                                return ArtifactStatusView.of_card(card)
                            if matched != logical:
                                return _pinned_loose_status(folder, matched)
                            return ArtifactStatusView()
                    except (OSError, ValueError):
                        continue
        except (OSError, ValueError):
            continue
    return ArtifactStatusView()


class _SharedArtifactRef(BaseModel):
    project_id: UUID
    artifact_id: UUID


def _shared_preview_card(found, *, artifact_id: str):
    from cowork.services.artifact_identity import _opened_child_directory, opened_artifact_root
    from cowork.services.artifacts import _listed_card_for_pinned_folder

    source = found.source
    with opened_artifact_root(source) as root, _opened_child_directory(root, found.folder.name) as folder:
        card = _listed_card_for_pinned_folder(
            found.folder, 0, project_id=source.project_id, project_name=source.project_name,
            pinned_folder=folder, pinned_root=root, artifacts_base=source.base,
        )
    if card is None or card.id != artifact_id or not card.draft_url:
        raise HTTPException(404, "Artifact not found")
    # The notification opens a read-only preview. Owner controls and sharing
    # settings belong to the ordinary workspace, not this response. The
    # recipient's role is MindsHub's rule's to say, which this read doesn't
    # ask, so it reads as the least one.
    return {
        "id": card.id, "projectId": card.project_id, "path": card.path, "title": card.title,
        "ext": card.ext, "type": card.type, "draftUrl": card.draft_url, "mtime": card.mtime,
        "capabilities": {"role": ShareRole.VIEWER.value, "canEdit": False},
    }


@router.post("/shared-preview", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def shared_artifact_preview(body: _SharedArtifactRef, scope: ScopeDep):
    """Resolve a notification with the same authorization as the draft bytes."""
    if not scope.org_mode:
        raise HTTPException(404, "Artifact not found")
    artifact_id = body.artifact_id.hex
    try:
        reviewed = await review_artifact_and_read(
            scope, str(body.project_id), artifact_id,
            read=partial(_shared_preview_card, artifact_id=artifact_id),
        )
    except FileNotFoundError:
        raise HTTPException(404, "Artifact not found") from None
    return reviewed.value


# require(AuthenticatedInOrgMode), declared explicitly, refuses a caller with
# no org in scope in org mode before the route runs. Without it the route
# still fails closed: the ScopedSession each run_db unit builds (unit_session
# in cowork/db/units.py) raises MissingTenantScopeError (401,
# cowork/db/scoped.py) at its first partitioned query.
@router.get("/", dependencies=[Depends(require(AuthenticatedInOrgMode))])
async def list_artifacts(
    scope: ScopeDep,
    project_id: UUID | None = Query(default=None),
    project_path: str | None = Query(default=None, max_length=4096),
    # Widgets (metadata.json `display: "widget"`) collect input in the chat
    # and are no deliverable, so the user's list leaves them out unless asked.
    include_widgets: Annotated[bool, Query()] = False,
):
    if project_path is not None:
        if _org_mode():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="project_path is not accepted in org deployments; use project_id",
            )
        # Local requests that carry both parameters have always preferred the
        # UUID. Do not let the ignored compatibility field enter resolution.
        if project_id is None:
            adopted = await adopted_rows_for(scope)
            catalog = await run_efs(
                partial(_desktop_registered_path_catalog, scope=scope, adopted=adopted), scope=scope
            )
            if not project_path or "\x00" in project_path:
                return []
            requested = os.path.normpath(os.path.expanduser(project_path))
            # Snyk Code recognizes basename as a path-traversal sanitizer. Keep
            # it directly at the HTTP boundary. Both request-derived values are
            # consumed solely by equality checks; the card builder receives the
            # exact server-created source retained in the complete catalog.
            project_name = os.path.basename(requested)
            if not project_name:
                return []
            source = _desktop_registered_source(catalog, requested, project_name)
            if source is None:
                return []
            return [card.to_json() for card in await _cards_for(scope, lambda: [source], include_widgets=include_widgets)]
    if project_id is not None:
        raw_project_ref = str(project_id)
        # Although FastAPI has already parsed this as UUID, make the recognized
        # taint barrier explicit before the value enters root discovery.
        project_ref = os.path.basename(raw_project_ref)
        if project_ref != raw_project_ref:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid project",
            )
        plan = await _scoped_project_plan(scope, project_ref, listed=True)
        return [
            card.to_json()
            for card in await _cards_for(
                scope, partial(readable_sources, plan), newest=plan.newest, include_widgets=include_widgets
            )
        ]
    plan = await run_db(_listed_scope_plan, scope=scope)
    return [
        card.to_json()
        for card in await _cards_for(
            scope, partial(_browsable_sources, plan=plan), newest=plan.newest, include_widgets=include_widgets
        )
    ]



# AuthenticatedInOrgMode, declared explicitly: same reasoning as
# list_artifacts above.
@router.delete(
    "/{slug}", status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require(AuthenticatedInOrgMode)), Depends(require(WindowProof))],
)
async def delete_artifact_by_slug(
    slug: str,
    # Keep the dependency explicit: SAST treats the Annotated alias as an HTTP
    # parameter, then incorrectly taints the server-owned artifact roots.
    scope: TenantScope = Depends(get_tenant_scope),
    project_id: UUID = Query(...),
    # D7: an org admin may delete an artifact whose owner is unknown.
    principal: Principal | None = Depends(get_principal),
):
    ref = _artifact_delete_ref(slug)
    return await delete_artifact_for_request(
        scope, ref, project_id=project_id, principal=principal
    )


async def take_down_credential(scope: TenantScope) -> tuple[str, str]:
    """The (publish_url, api_key) a delete takes published pages down with.

    In org mode the key is minted for the acting user: unpublish acts on the
    viewer, and the viewer scopes by the token's owner, so the credential has
    to be the acting user's - not a stored provider key (org deployments have
    none). On desktop it is the provider key, "" when there is none.
    """
    from cowork.common.settings.user_settings import get_user_settings
    from cowork.services.artifact_publish_key import PublishKey
    from cowork.services.publish import _resolve_publish_endpoint

    publish_url, api_key = _resolve_publish_endpoint(await run_on_unit_threads(get_user_settings))
    if not _org_mode():
        return publish_url, api_key
    if not scope or not scope.org_id or not scope.user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="No tenant in scope")
    from cowork.services.artifact_autopublish import _active_workspace_id

    api_key = await PublishKey(
        scope.user_id, scope.org_id, min_ttl_s=120.0,
        workspace_id=await run_on_unit_threads(partial(_active_workspace_id, scope)),
    ).get()
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not mint a publish credential",
        )
    return publish_url, api_key


async def resolve_artifact_for_request(
    scope: TenantScope, ref: _ArtifactDeleteRef, *, project_id: UUID, hide_unshared: bool = True,
    for_return: bool = False,
) -> tuple[ProjectArtifacts, Path]:
    """The root and folder of one artifact of one project the caller may at
    least review, by its id or (older desktop clients) its folder name; 404
    when there is none. ``hide_unshared`` off finds an artifact its owner
    hides from others too, for the project owner's removal of it."""
    project_id = UUID(str(project_id))
    # New clients address deletion by artifact id. Keep the slug fallback for
    # older desktop clients, but never use it when the caller supplied a UUID:
    # two conversations in one project can legitimately produce the same slug.
    source = None
    folder = None
    if ref.artifact_id is not None:
        # Keep UUID validation and pass the basename output to the resolver:
        # SAST does not recognize UUID parsing or dataclass fields as a path
        # sanitizer. Parsing first rejects traversal instead of truncating it.
        # The project id was parsed as a UUID above; the review lookup below
        # recovers the server's own id for it from the scoped catalog
        # (scoped_project_id_for_request) before it finds any root.
        artifact_id = os.path.basename(UUID(ref.artifact_id).hex)
        project_ref = os.path.basename(str(project_id))
        # Resolved through the review path so a reviewer who was granted access
        # to this draft is told they cannot delete it, instead of being told it
        # does not exist. Without a grant it still 404s — `require_artifact_owner`
        # below is what refuses, the resolver only decides visibility.
        from cowork.api.v1.artifact_scope import review_artifact_for_request

        source, folder, _metadata, _is_own = await review_artifact_for_request(
            scope, project_ref, artifact_id, hide_unshared=hide_unshared, for_return=for_return
        )
    else:
        # The legacy name is compared with entries discovered under each
        # authorized root. It is never joined onto the root, and symlinked
        # artifact folders are not eligible for mutation.
        assert ref.legacy_slug is not None
        plan = await _scoped_project_plan(scope, project_id)
        lookup = _legacy_artifact_for_return if for_return else _legacy_artifact_in_plan
        source, folder = await run_efs(partial(lookup, plan, ref.legacy_slug), scope=scope)
    if source is None or folder is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")
    return source, folder


async def delete_artifact_for_request(
    scope: TenantScope,
    slug: str | _ArtifactDeleteRef,
    *,
    project_id: UUID,
    principal: Principal | None = None,
    removed_by_project_owner: bool = False,
) -> None:
    """Delete one artifact of one project. Unpublishes first; a failed unpublish
    leaves the folder in place and surfaces the error.

    ``removed_by_project_owner``: the project's owner deletes an artifact
    someone else owns (ENG-4943), which the caller checked
    (cowork.api.v1.endpoints.projects.remove_project_artifact). Then the
    artifact's recorded owner, not the caller, is checked against its
    identity, as an admin's delete of an ownerless one is."""
    # This helper is also called directly by internal/test code, so retain the
    # same concrete parsing boundary the HTTP adapter applies above. In
    # particular, no request-derived string can select a project path.
    await require_product_permission(scope, "artifact.manage")

    project_id = UUID(str(project_id))
    ref = slug if isinstance(slug, _ArtifactDeleteRef) else _artifact_delete_ref(slug)
    # An org admin may delete an ownerless artifact, which nobody is shown.
    org_admin = isinstance(principal, Principal) and can_manage_org(principal)
    source, folder = await resolve_artifact_for_request(
        scope, ref, project_id=project_id, hide_unshared=not (removed_by_project_owner or org_admin)
    )
    artifact_id = UUID(ref.artifact_id).hex if ref.artifact_id is not None else None
    folder_name = _artifact_folder_name(source, folder)

    from cowork.services.artifact_ownership import resolve_artifact_owner
    from cowork.services.artifact_permissions import (
        may_delete_ownerless_artifact,
        require_artifact_owner,
    )

    def owner_decision(unit) -> bool:
        # One resolution for both decisions, so they cannot disagree.
        resolution = resolve_artifact_owner(unit, source, folder_name)
        if removed_by_project_owner:
            # The project's owner removing someone else's artifact: never
            # their own, never one with no recorded owner.
            if resolution.state != "recorded" or resolution.owner_user_id == scope.user_id:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Artifact owner is unknown")
            return True
        # D7: the only thing an unknown owner grants anyone is an org admin's delete.
        admin_delete = may_delete_ownerless_artifact(
            unit, source, folder_name, principal, resolution=resolution
        )
        if not admin_delete:
            try:
                require_artifact_owner(unit, source, folder_name, resolution=resolution)
            except HTTPException as refused:
                # A folder name was never checked against the artifact's sharing.
                if ref.artifact_id is None and _org_mode():
                    raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Artifact not found") from refused
                raise
        return admin_delete

    admin_delete = await run_db(owner_decision, scope=scope)
    expected_artifact_id = artifact_id if ref.artifact_id is not None else None
    publish_url, api_key = await take_down_credential(scope)
    # Set once the draft review rule is gone: the delete step may then no
    # longer refuse a busy file store, which would leave the folder's review
    # marker without its rule.
    revoked = False
    if _org_mode():
        from cowork.services.artifact_access import (
            ArtifactAccessUnavailable,
            revoke_draft_review_access,
        )
        from cowork.services.artifact_authorization_identity import existing_authorization_key
        try:
            if expected_artifact_id is None:
                expected_artifact_id = await run_efs(
                    partial(_artifact_id_for_folder, source, folder_name), scope=scope
                )
            canonical_key = await run_in_threadpool(
                existing_authorization_key,
                expected_artifact_id,
                scope,
                # The admin is not the identity's owner; passing their id would
                # refuse the delete over an alias bound to the original creator.
                owner_user_id=None if admin_delete else str(scope.user_id),
            )
            # A historical grant may predate the SQL alias. The auth delete
            # checks its existing owner binding and never creates one. An
            # ownerless artifact without an alias never had a draft rule
            # provisioned (provisioning needs an owner), so there is nothing
            # to revoke on the admin path.
            if canonical_key is not None or not admin_delete:
                authorization_id = canonical_key.split("/", 1)[1] if canonical_key else expected_artifact_id
                await revoke_draft_review_access(authorization_id, scope)
                revoked = True
        except ArtifactAccessUnavailable as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Artifact not found",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
    try:
        await _delete_artifact_from_source(
            source=source,
            folder_name=folder_name,
            expected_artifact_id=expected_artifact_id,
            api_key=api_key,
            publish_url=publish_url,
            scope=scope,
            deadline=not revoked,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except OSError as e:
        # A root/folder replaced by a symlink is deliberately indistinguishable
        # from an artifact that disappeared between resolution and mutation.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found") from e
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except (HTTPException, FilesystemBusy):
        raise
    except PublisherUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail="Could not delete artifact") from e

    from cowork.services.artifact_ownership import forget_artifact_owner

    # After the bytes are gone: a later artifact with the same slug starts with
    # its own owner (a no-op outside org mode). Best-effort; a stale row is
    # replaced on rekey and never grants anything to a folder that does not
    # exist.
    try:
        await run_db(
            lambda unit: forget_artifact_owner(unit, source, folder_name, actor_id=str(scope.user_id)),
            scope=scope,
        )
    except Exception:
        logger.warning(
            "Could not drop the owner of a deleted artifact",
            exc_info=True,
            extra=log_context(project_id=source.project_id, artifact_slug=folder_name),
        )

    # The location row and the sort time go with the folder (org mode; a
    # no-op elsewhere). Best-effort: a location row left behind names a
    # folder that no longer holds the id, and the next lookup drops it. A
    # sort time left behind costs a list one failed open. The project's next
    # self-heal drops a shared root's (reconcile_sort_times). A legacy
    # root's stays, since no self-heal lists a legacy root.
    location = recorded_location(source, Path(source.base) / folder_name)
    if expected_artifact_id is not None and location is not None:
        try:
            await run_db(
                partial(
                    _forget_deleted_folder,
                    artifact_id=canonical_artifact_id(expected_artifact_id),
                    location=location,
                ),
                scope=scope,
            )
        except Exception:
            logger.warning(
                "Could not drop the location of a deleted artifact",
                exc_info=True,
                extra=log_context(project_id=source.project_id, artifact_slug=folder_name),
            )


def _forget_deleted_folder(session, *, artifact_id: str, location: Location) -> None:
    """Drop the rows of a folder just deleted: its location row
    (forget_location) and its sort time (forget_sort_time), and end its
    sharing (end_sharing_of_deleted). Each has its own try, so a failed drop
    of one still drops the others."""
    from cowork.services.artifact_owner_choice import end_sharing_of_deleted
    from cowork.services.artifact_sort_times import forget_sort_time

    context = log_context(project_id=location.project_id, artifact_slug=location.slug)
    try:
        # First: it reads the location row, to tell a deleted copy from the original.
        end_sharing_of_deleted(session, artifact_id=artifact_id, location=location)
    except Exception:
        session.rollback()
        logger.warning("Could not end the sharing of a deleted artifact", exc_info=True, extra=context)
    try:
        forget_location(session, artifact_id=artifact_id, location=location)
    except Exception:
        session.rollback()
        logger.warning("Could not drop the location of a deleted artifact", exc_info=True, extra=context)
    try:
        forget_sort_time(session, location=location)
    except Exception:
        session.rollback()
        logger.warning("Could not drop the sort time of a deleted artifact", exc_info=True, extra=context)


# The routes below (through delete_artifact_endpoint) are DesktopOnly, which
# IS the require_local_tenancy guard: it 403s them outright in org mode, so they
# only ever run in local tenancy. There the request's scope is LOCAL_SCOPE, or,
# on a deployment that trusts identity headers, a person's partition, so each
# route takes the scope and resolves a path only inside that scope's artifacts
# roots: another person's path answers 404, as an unknown one does. /proxy is
# the exception and says so at its own definition. A comment covering a range
# of routes only holds while the range does; each route carries the
# declaration itself, so inserting one here cannot inherit this paragraph by
# accident.
@router.get(
    "/status",
    response_model=ArtifactStatusView,
    dependencies=[Depends(require(DesktopOnly))],
)
def artifact_status(
    scope: ScopeDep, adopted: AdoptedRowsDep, path: str = Query(..., min_length=1, max_length=4096)
) -> ArtifactStatusView:
    # Cheap published/modified/access read for the preview viewer's in-place
    # refresh. Never raises for an unknown path — returns the blank default.
    # Plain `def`: an edited Markdown artifact's modified check renders its
    # page in the conversion process, so it runs in FastAPI's threadpool.
    status = _desktop_artifact_status_for_path(path, scope=scope, adopted=adopted)
    if status.published_url:
        from cowork.services.publish import published_link_owner_recorded

        # Resolved as Stop sharing and Update resolve the path, so False is
        # what they will do: Update shares a new link and Stop sharing leaves
        # this one live.
        status.link_owner_recorded = published_link_owner_recorded(path, scope=scope, adopted=adopted)
    # Never the plaintext password either: ArtifactStatusView has no field
    # for it.
    return status


def _refuse_a_second_name(artifact: Path) -> None:
    """404 for a file with a second name: resolve_artifact_path still finds
    it, so its owner can delete or unpublish it, but no route reads it."""
    if artifact.is_file() and not _is_single_named_file(artifact):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact file not found")


@router.get("/preview", dependencies=[Depends(require(DesktopOnly))])
async def preview_artifact(scope: ScopeDep, adopted: AdoptedRowsDep, path: str = Query(...)):
    try:
        # Off the event loop: on the desktop it checks each project's .anton
        # first (check_before_reading), and the first check walks it.
        artifact = await run_efs(partial(resolve_artifact_path, path, scope=scope, adopted=adopted), scope=scope)
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    _refuse_a_second_name(artifact)
    try:
        # Reading and counting a large file would stall every other request.
        return await run_in_threadpool(_preview_artifact, artifact)
    except ValueError as e:
        raise HTTPException(status_code=415, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Could not read artifact") from e


def _adopted_preview_file(path: str, plan: RootsPlan) -> AdoptedPreview | None:
    requested = Path(path)
    if not requested.is_absolute() or ".." in requested.parts:
        return None
    for source in readable_sources(plan):
        if source.external and requested.is_relative_to(source.base):
            try:
                return AdoptedPreview.find(source, requested)
            except (OSError, ValueError, RuntimeError):
                continue
    return None


def _add_preview_url(payload: dict, artifact: Path, *, snapshot) -> None:
    """``previewUrl``, while the preview listener runs: a fullstack app's own
    host, or a static mount's page.

    A page directly in `.anton/artifacts/` mounts the folder of every artifact
    in its project, so its link reads that one file. A snapshot copies one
    artifact's folder only."""
    if payload.get("kind") == "proxy":
        ref = {"token": payload["token"], "label": app_label(payload["artifactDir"])}
        if url := preview_url("app", ref, ()):
            payload["previewUrl"] = url
        return
    parent = artifact.parent
    one_file = (
        snapshot is None
        and parent.name.casefold() == "artifacts"
        and parent.parent.name.casefold() == ".anton"
    )
    entry = payload["entry"]
    url = preview_url("asset", {"token": payload["token"], "file": entry if one_file else "", "page": entry}, (entry,))
    if url:
        payload["previewUrl"] = url


@router.post("/preview-mount", dependencies=[Depends(require(DesktopOnly)), Depends(require(WindowProof))])
async def preview_mount_endpoint(req: _PathBody, request: Request, scope: ScopeDep):
    snapshot = None
    try:
        # Off the event loop, as in preview_artifact.
        artifact = await run_efs(partial(resolve_artifact_path, req.path, scope=scope), scope=scope)
    except FileNotFoundError as e:
        plan = await run_db(plan_scope_roots, scope=scope)
        match = await run_in_threadpool(_adopted_preview_file, req.path, plan) if plan.adopted else None
        if match is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
        try:
            snapshot = await run_in_threadpool(PreviewSnapshot.create, match)
        except OSError as exc:
            raise HTTPException(status_code=404, detail="Preview file changed or is unavailable") from exc
        except ValueError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        artifact = snapshot.root / match.entry
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    _refuse_a_second_name(artifact)
    try:
        payload = await mount_preview(artifact, scope=scope, snapshot=snapshot)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Preview directory changed") from exc
    except BackendPreviewRefused as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=415, detail=str(e))

    if payload.get("kind") == "proxy":
        # Build the absolute proxy URL from the incoming request. Using
        # scheme+netloc means the iframe loads through the same host
        # the client used to reach us — works equally for desktop
        # (127.0.0.1:port) and cloud (reverse-proxy origin).
        token = payload["token"]
        payload["proxyUrl"] = (
            f"{request.url.scheme}://{request.url.netloc}"
            f"/api/v1/artifacts/proxy/{token}/"
        )
    _add_preview_url(payload, artifact, snapshot=snapshot)
    return payload


@router.get("/preview-asset/{token}/{rel_path:path}", dependencies=[Depends(require(DesktopOnly))])
async def preview_asset(token: str, rel_path: str, request: Request, scope: ScopeDep):
    # Rows only where preview_mount_for checks containment at all, so a
    # desktop preview's many asset requests add no database unit each.
    trusted = get_app_settings().trust_identity_headers
    adopted = await adopted_rows_for(scope) if trusted else ()
    parent = preview_mount_for(token, scope=scope, adopted=adopted)
    if parent is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Preview mount has expired or is unknown")
    return await preview_asset_response(parent, rel_path, request)


async def preview_asset_response(
    parent: Path, rel_path: str, request: Request, *, refuse_service_files_for: str | None = None
) -> Response:
    """A file inside a preview mount's folder; shared by /preview-asset and the
    desktop preview listener, which also refuses service files there."""
    if refuse_service_files_for is not None and artifact_bundle.served_path_refused(
        rel_path, refuse_service_files_for
    ):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found")
    try:
        target = (parent / rel_path).resolve()
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid asset path") from exc
    try:
        resolved_rel = target.relative_to(parent).as_posix()
    except ValueError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Asset is outside the artifact directory")
    # A link inside the folder can point at a service file beside it.
    if refuse_service_files_for is not None and artifact_bundle.served_path_refused(
        resolved_rel, refuse_service_files_for
    ):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found")
    if not _is_single_named_file(target):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found")
    media_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    if wants_html_preview(media_type, request):
        # Offload the (potentially large) synchronous read so it doesn't stall
        # the event loop / other in-flight SSE streams — this endpoint is async.
        resp = await run_in_threadpool(
            html_preview_response, target, comment_layer=comment_layer_version(request)
        )
        if resp is not None:
            return resp
    return FileResponse(target, media_type=media_type, headers=artifact_response_headers(media_type))


@router.get(
    "/serve/{project_name}/{file_path:path}",
    dependencies=[Depends(require(DesktopOnly))],
)
def serve_artifact_file(
    project_name: str,
    file_path: str,
    request: Request,
    session: ScopedSessionDep,
):
    """Serve a file from `<project>/.anton/artifacts/<file_path>` over
    HTTP. Stateless, origin-relative, frame-able so the in-app iframe
    and new-tab open both work in web deployments."""
    base = _project_artifacts_base(project_name, session)
    if base is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown project")
    try:
        target = (base / file_path).resolve()
        target.relative_to(base.resolve())
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid artifact path") from exc
    if not _is_single_named_file(target):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact file not found")
    media_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    # This endpoint is a sync `def`, so FastAPI already runs it in a threadpool
    # — the blocking read here doesn't touch the event loop.
    if wants_html_preview(media_type, request):
        resp = html_preview_response(target, comment_layer=comment_layer_version(request))
        if resp is not None:
            return resp
    return FileResponse(target, media_type=media_type, headers=artifact_response_headers(media_type))


@router.post("/open", dependencies=[Depends(require(DesktopOnly)), Depends(require(WindowProof))])
async def open_artifact(req: _PathBody, scope: ScopeDep, adopted: AdoptedRowsDep):
    from cowork.services.artifacts import _org_mode, _NO_EXEC_DETAIL
    # In org mode this always refuses; see _org_mode's docstring in services/artifacts.py.
    # A person's partition refuses too: the server is not that person's
    # machine, so opening a file runs a program on a host they don't sit at.
    # Both refuse before the path resolves, so the answer says nothing about it.
    if _org_mode() or scope.personal:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_NO_EXEC_DETAIL)
    try:
        # Off the event loop, as in preview_artifact.
        artifact = await run_efs(partial(resolve_artifact_path, req.path, scope=scope, adopted=adopted), scope=scope)
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    try:
        subprocess.run(["open", str(artifact)], check=False)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not open artifact") from exc
    return {"status": "ok", "path": str(artifact)}


def _resolve_reveal_path(
    path: str, session: ScopedSession, adopted: tuple[ProjectRow, ...] = ()
) -> Path:
    try:
        return resolve_artifact_path(path, scope=session.scope, adopted=adopted)
    except FileNotFoundError:
        pass
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    if not path or "\x00" in path or path.lstrip().startswith("~"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid path")

    normalized = os.path.normpath(path.strip())
    if (
        not normalized
        or normalized == "."
        or normalized.startswith("..")
        or normalized == ".."
        or os.path.isabs(normalized)
    ):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid path")

    try:
        rel = Path(normalized)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid path") from exc

    # Fallback resolution only accepts project-relative paths.
    if rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid path")

    for project in ProjectService(session).list_projects():
        project_root = Path(project.path).resolve()
        try:
            resolved = (project_root / rel).resolve()
            resolved.relative_to(project_root)
        except Exception:
            continue
        if resolved.exists():
            return resolved
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Path is not in a known project or artifact directory")


@router.post("/reveal", dependencies=[Depends(require(DesktopOnly)), Depends(require(WindowProof))])
async def reveal_artifact(req: _PathBody, session: ScopedSessionDep, adopted: AdoptedRowsDep):
    if session.scope.personal:
        # Same refusal as /open, before the path resolves: the server's file
        # manager is not on a person's machine.
        from cowork.services.artifacts import _NO_EXEC_DETAIL

        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_NO_EXEC_DETAIL)
    # Off the event loop, as in preview_artifact; the fallback's project list
    # reads the request's session there too.
    target = await run_in_threadpool(_resolve_reveal_path, req.path, session, adopted)
    try:
        reveal_in_file_manager(target)
    except ExecutionRefused as exc:
        # reveal_in_file_manager's own _org_mode() refusal (services/artifacts.py) is a
        # deployment policy, not a failure to reveal the file: surface it as 403 with its
        # detail, matching open_artifact, instead of falling into the generic 500 below.
        # Caught by its own type rather than as RuntimeError, so a genuine RuntimeError
        # from the platform call underneath is still reported as the 500 it is.
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Could not reveal artifact") from exc
    return {"status": "ok", "path": str(target)}


@router.api_route(
    "/proxy/{token}/{rel_path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    dependencies=[Depends(require(OpenByDesign))],
)
async def proxy(token: str, rel_path: str, request: Request, scope: ScopeDep):
    """HTTP forwarder for fullstack-artifact previews.

    Streams the request to the artifact's backend running on
    `127.0.0.1:<metadata.json port>`, injects CORS, strips hop-by-hop
    headers. See `cowork.services.preview_proxy` for the body.

    OpenByDesign, not `DesktopOnly` like its siblings: the token is the
    real guard here, not tenancy. `_PREVIEW_MOUNTS` (see
    `cowork.services.artifacts.preview_mount_for`) is only ever populated by
    `/preview-mount`, which IS `DesktopOnly` — so in org mode
    this dict is permanently empty and any token 404s here regardless, by
    construction rather than by a declared guard. The token resolves only
    inside the caller's own artifacts roots, as on `/preview-asset`.
    """
    from cowork.services.preview_proxy import proxy_artifact_request
    return await proxy_artifact_request(token, rel_path, request, scope=scope)


@router.delete(
    "/",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require(DesktopOnly)), Depends(require(WindowProof))],
)
def delete_artifact_endpoint(scope: ScopeDep, adopted: AdoptedRowsDep, path: str = Query(...)):
    try:
        from cowork.services.publish import (
            PublishUrlMissing,
            desktop_artifact_and_base,
            desktop_publish_credential,
        )

        found = desktop_artifact_and_base(path, scope=scope, adopted=adopted)
        # Credential resolved after the path so an unresolvable artifact still
        # reports 404 rather than "configure your API key". Only needed at all
        # because delete unpublishes first.
        try:
            api_key, publish_url = desktop_publish_credential()
        except PublishUrlMissing:
            # No publisher: a live page refuses at its take-down, anything else deletes.
            api_key, publish_url = "", ""
        _delete_artifact(
            found.artifact, artifacts_base=found.artifacts_base,
            api_key=api_key, publish_url=publish_url, scope=scope,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except HTTPException:
        # An owner refusal (409) or unavailable ownership (503) keeps its status.
        raise
    except PublisherUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail="Could not delete artifact") from e


# ── live apps: share and duplicate ──────────────────────────────────────────
# Only with live apps on (cowork.code_sandbox.live_apps_on), which create_app
# allows only on a trusted-identity deployment with personal projects; 404
# everywhere else, before the request is read (LiveAppRoute). Their own
# router, mounted at /artifacts beside this one.

live_app_router = APIRouter(route_class=LiveAppRoute)

_SHARE_ONE_WAY = "Choose one address, or everyone on this stack."
_NOT_AN_EMAIL = "Enter a valid email address."
_OWN_ADDRESS = "That's your own address."
_NOT_A_LIVE_APP = "Only full-stack apps can be duplicated this way."
_NO_SUCH_ARTIFACT = "No artifact by that name in this project."
_NOT_CONFIRMED = "Confirm the disclaimer first."
_NO_LONGER_SHARED = "You can no longer duplicate this app."
_NO_SUCH_PROJECT = "No project by that id."
_SHARE_GONE = "That permission no longer exists."
_ALREADY_COPIED = "You already have a copy of this app. Open it, or delete it to duplicate the app again."
_NO_EMAIL = "Live apps need an email address on your account. Ask the operator to add one."

_LIVE_APP_ROUTE = [Depends(require(AuthenticatedInOrgMode))]


def _live_app_caller(principal: Principal | None):
    """The caller of a live-app route that changes something: 403 for a
    caller with no verified email (live_app_person), who can neither share
    nor be shared with."""
    from cowork.services.live_apps import live_app_person

    person = live_app_person(principal)
    if person is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_NO_EMAIL)
    return person


def _project_dir(session: ScopedSession, *, project_id: UUID) -> Path | None:
    """Project ``project_id``'s folder in the session's own scope, or None."""
    from cowork.services.projects import ProjectNotFoundError

    try:
        return Path(ProjectService(session).get_project(project_id).path)
    except ProjectNotFoundError:
        return None


async def _require_own_live_app(principal: Principal | None, *, project_id: UUID, slug: str) -> None:
    """Refuse unless ``slug`` in the caller's own project ``project_id`` is a
    full-stack app: 404 for a project outside their space or a missing
    artifact, 400 for another type, 422 for a folder the copy rule refuses."""
    from cowork.db.scoped import scope_from_principal
    from cowork.db.units import run_db
    from cowork.services.live_apps import LiveAppCopyRefused, LiveAppGone, NotALiveApp, read_app_metadata

    project_dir = await run_db(partial(_project_dir, project_id=project_id), scope=scope_from_principal(principal))
    if project_dir is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_NO_SUCH_PROJECT)
    try:
        await run_in_threadpool(read_app_metadata, project_dir, slug)
    except LiveAppGone:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_NO_SUCH_ARTIFACT) from None
    except NotALiveApp:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_NOT_A_LIVE_APP) from None
    except LiveAppCopyRefused as refusal:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(refusal)) from None


def _share_response(share) -> LiveAppShareResponse:
    return LiveAppShareResponse(
        share_id=share.share_id,
        slug=share.slug,
        email=share.recipient_email,
        everyone=share.recipient_email is None,
        shared_at=share.shared_at,
    )


@live_app_router.post("/live-app-share", dependencies=_LIVE_APP_ROUTE)
async def share_live_app(
    body: LiveAppShareRequest, principal: Principal | None = Depends(get_principal)
) -> LiveAppShareResponse:
    """Share one of the caller's full-stack apps with one colleague's address,
    or with everyone on the stack. Sharing it the same way again returns the
    same share."""
    from cowork.db.scoped import SYSTEM_SCOPE
    from cowork.db.units import run_db
    from cowork.services.live_apps import is_email, normalized_email, record_share

    owner = _live_app_caller(principal)
    if (body.email is None) == (not body.everyone):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_SHARE_ONE_WAY)
    recipient_email = None
    if body.email is not None:
        recipient_email = normalized_email(body.email)
        if not is_email(recipient_email):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_NOT_AN_EMAIL)
        if recipient_email == owner.email:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_OWN_ADDRESS)
    await _require_own_live_app(principal, project_id=body.project_id, slug=body.slug)
    share = await run_db(
        partial(
            record_share,
            owner=owner,
            project_id=body.project_id,
            slug=body.slug,
            recipient_email=recipient_email,
        ),
        scope=SYSTEM_SCOPE,
    )
    return _share_response(share)


@live_app_router.get("/live-app-shares", dependencies=_LIVE_APP_ROUTE)
async def live_app_shares(
    project_id: Annotated[UUID, Query(alias="projectId")],
    slug: Annotated[str, Query(min_length=1, max_length=255)],
    principal: Principal | None = Depends(get_principal),
) -> list[LiveAppShareResponse]:
    """Every share the caller made of their app ``slug`` in project
    ``projectId``, newest first, for the share dialog's "Stop sharing" list."""
    from cowork.db.scoped import SYSTEM_SCOPE
    from cowork.db.units import run_db
    from cowork.services.live_apps import live_app_person, shares_of_app

    owner = live_app_person(principal)
    if owner is None:
        return []
    await _require_own_live_app(principal, project_id=project_id, slug=slug)
    shares = await run_db(partial(shares_of_app, owner=owner, project_id=project_id, slug=slug), scope=SYSTEM_SCOPE)
    return [_share_response(share) for share in shares]


@live_app_router.delete("/live-app-share/{share_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=_LIVE_APP_ROUTE)
async def withdraw_live_app_share(share_id: UUID, principal: Principal | None = Depends(get_principal)) -> None:
    """Stop sharing: remove one of the caller's own shares. The recipients'
    lists drop it at once; copies already made stay theirs."""
    from cowork.db.scoped import SYSTEM_SCOPE
    from cowork.db.units import run_db
    from cowork.services.live_apps import delete_share

    owner = _live_app_caller(principal)
    if not await run_db(partial(delete_share, owner=owner, share_id=share_id), scope=SYSTEM_SCOPE):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_SHARE_GONE)


@live_app_router.get("/shared-live-apps", dependencies=_LIVE_APP_ROUTE)
async def shared_live_apps(
    scope: TenantScope = Depends(get_tenant_scope),
    principal: Principal | None = Depends(get_principal),
) -> list[SharedLiveAppResponse]:
    """The apps other people let the caller duplicate, by address or for
    everyone, newest first, each once, with the caller's copy from each while
    its folder is there. An app whose owner deleted it, or whose folder no
    longer holds a full-stack app the server can read, drops out."""
    from cowork.db.scoped import SYSTEM_SCOPE, scope_for_identity
    from cowork.db.units import run_db
    from cowork.services.live_apps import (
        LiveAppCopyRefused,
        LiveAppGone,
        copies_of_shares,
        live_app_person,
        read_app_metadata,
        shared_text,
        shares_with,
    )

    recipient = live_app_person(principal)
    if recipient is None:
        return []
    shares = await run_db(partial(shares_with, recipient=recipient), scope=SYSTEM_SCOPE)
    copies = await run_db(partial(copies_of_shares, recipient=recipient), scope=SYSTEM_SCOPE)
    listed = []
    for share in shares:
        owner_scope = scope_for_identity(org_id=share.owner_partition_id, user_id=share.owner_user_id)
        project_dir = await run_db(partial(_project_dir, project_id=share.project_id), scope=owner_scope)
        if project_dir is None:
            continue
        try:
            metadata = await run_in_threadpool(read_app_metadata, project_dir, share.slug)
        except (LiveAppGone, LiveAppCopyRefused):
            continue
        kept = await _kept_copy_of(scope, copies.get(share.share_id, []))
        listed.append(
            SharedLiveAppResponse(
                share_id=share.share_id,
                slug=share.slug,
                name=shared_text(metadata.name) or share.slug,
                description=shared_text(metadata.description),
                owner_email=share.owner_email,
                everyone=share.everyone,
                shared_at=share.shared_at,
                your_copy=None if kept is None else LiveAppCopyRef(project_id=kept.project_id, slug=kept.slug),
            )
        )
    return listed


async def _kept_copy_of(scope: TenantScope, copies: list[CopyOfShare]) -> CopyOfShare | None:
    """The caller's copy among ``copies`` whose folder is still there, in a
    project of theirs (``scope``)."""
    from cowork.services.live_apps import kept_copy

    project_dirs = {}
    for copy in copies:
        project_dirs[copy.project_id] = await run_db(partial(_project_dir, project_id=copy.project_id), scope=scope)
    return await run_in_threadpool(kept_copy, project_dirs, copies)


@live_app_router.post("/live-app-duplicate", dependencies=_LIVE_APP_ROUTE)
async def duplicate_live_app(
    body: LiveAppDuplicateRequest,
    scope: TenantScope = Depends(get_tenant_scope),
    principal: Principal | None = Depends(get_principal),
) -> dict:
    """Copy an app someone let the caller duplicate into a project of the
    caller's own, after the caller confirmed the disclaimer, and answer the
    copy's card. One copy per person per share: while the caller's copy from
    this share still has its folder, another call answers 409."""
    from cowork.db.scoped import SYSTEM_SCOPE, scope_for_identity
    from cowork.db.units import run_db
    from cowork.services.artifact_ownership import record_artifact_owner
    from cowork.services.live_apps import (
        LiveAppCopyRefused,
        LiveAppGone,
        copies_of_shares,
        forget_copy,
        read_shared_app,
        record_copy,
        remove_app_copy,
        share_for_recipient,
        write_app_copy,
    )

    recipient = _live_app_caller(principal)
    if not body.confirmed:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=_NOT_CONFIRMED)
    share = await run_db(
        partial(share_for_recipient, share_id=body.share_id, recipient=recipient), scope=SYSTEM_SCOPE
    )
    if share is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_NO_LONGER_SHARED)
    copies = await run_db(partial(copies_of_shares, recipient=recipient), scope=SYSTEM_SCOPE)
    if await _kept_copy_of(scope, copies.get(share.share_id, [])) is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_ALREADY_COPIED)
    owner_scope = scope_for_identity(org_id=share.owner_partition_id, user_id=share.owner_user_id)
    owner_dir = await run_db(partial(_project_dir, project_id=share.project_id), scope=owner_scope)
    if owner_dir is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_NO_LONGER_SHARED)
    target_dir = await run_db(partial(_project_dir, project_id=body.project_id), scope=scope)
    if target_dir is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_NO_SUCH_PROJECT)
    try:
        app = await run_in_threadpool(read_shared_app, owner_dir, share.slug)
    except LiveAppGone:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_NO_LONGER_SHARED) from None
    except LiveAppCopyRefused as refusal:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(refusal)) from None
    slug = await run_in_threadpool(write_app_copy, target_dir, app)
    try:
        await run_db(
            partial(record_copy, recipient=recipient, project_id=body.project_id, slug=slug, share=share),
            scope=SYSTEM_SCOPE,
        )
        # Writes no row where live apps run: create_app allows them only in
        # local tenancy, where the copy is the caller's by the project it
        # lands in. The one helper for that row, should live apps ever run
        # in org mode.
        await run_db(
            lambda unit: record_artifact_owner(
                unit, body.project_id, slug, recipient.user_id, action="live_app_duplicate"
            ),
            scope=scope,
        )
    except Exception:
        # A copy without its received mark would reach the agent as the
        # person's own code, so it doesn't stay.
        await run_in_threadpool(remove_app_copy, target_dir, slug)
        try:
            await run_db(
                partial(forget_copy, recipient=recipient, project_id=body.project_id, slug=slug), scope=SYSTEM_SCOPE
            )
        except Exception:
            logger.warning(
                "Live app copy mark not removed",
                exc_info=True,
                extra={
                    "event": "live_app_copy_mark_unremoved",
                    **log_context(project_id=body.project_id, artifact_slug=slug),
                },
            )
        raise
    plan = await _scoped_project_plan(scope, str(body.project_id))
    cards = await _cards_for(scope, partial(readable_sources, plan))
    card = next((card for card in cards if Path(card.folder).name == slug), None)
    if card is None:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="The copy has no card")
    return card.to_json()
