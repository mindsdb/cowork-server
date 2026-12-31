"""Reconcile a Library page with the Linear document its owner approved."""

import logging
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from hashlib import sha256
from typing import NamedTuple
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import httpx
from markdown_it import MarkdownIt
from sqlalchemy import func
from sqlmodel import Session, col, select

from cowork.coding.project_models import CodeProject
from cowork.factory import library
from cowork.factory.connector_reads import LINEAR_TEAM_MISSING
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES, LIBRARY_MAX_FILE_BYTES
from cowork.factory.findings_document import shared_findings
from cowork.factory.findings_stages import with_sections_added_since
from cowork.factory.handoffs import stage_names
from cowork.factory.library_contracts import PageActor
from cowork.factory.library_files import store_pasted_image
from cowork.factory.library_linear_contracts import ApprovedUpload, LibrarySyncState, PageSyncTarget, SyncProgress
from cowork.factory.library_linear_images import (
    UNSUPPORTED,
    Projection,
    RestoredPage,
    external_images,
    keep_shared_images,
    pasted_assets,
    plain_addresses,
    prepare_images,
    receipt_key,
    replaced_images,
    restore_images,
    upload_image,
    with_stored_images,
)
from cowork.factory.library_linear_markdown import ImageRefusal, inline_references
from cowork.factory.library_linear_state import Ticket, failed_image, findings_row, sync_name
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_documents import DocumentBody, DocumentIdentity, DocumentProvider
from cowork.factory.linear_library_provider import LibraryDocumentProvider, TargetKind
from cowork.factory.linear_provider import LinearConnectionUnusable, LinearMutationRejected
from cowork.factory.linear_writes import _connection
from cowork.factory.models import FindingsSyncRow, LibraryPageRow, PageVersionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.work_item_contracts import SourceLink
from cowork.factory.work_item_lock import library_linear_lock, linear_write_lock
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)


class SyncTarget(DocumentIdentity):
    owner_user_id: str
    page_id: str
    project_id: str
    work_item_id: str
    connection: str
    team: str
    ticket: str
    ticket_url: str


class SyncState(SyncProgress):
    destination: SyncTarget | None = None


type Target = SyncTarget | PageSyncTarget


@dataclass
class Scope:
    page: LibraryPageRow
    source: SourceLink | None


def _scope(db: Session, owner: str, item_id: str) -> Scope:
    item = get_work_item_in_transaction(session=db, owner_user_id=owner, work_item_id=item_id)
    if item.findings_page_id is None:
        raise WorkItemNotFound
    page = library.owned_page(session=db, owner_user_id=owner, page_id=item.findings_page_id)
    if page.work_item_id != item.id or page.project_id != item.project_id or page.kind != "findings":
        raise WorkItemNotFound
    source = next((link for link in item.sources if link.provider == "linear"), None)
    return Scope(page, source)


def enabled_row(db: Session, page_id: str) -> FindingsSyncRow | None:
    return db.exec(select(FindingsSyncRow).where(
        FindingsSyncRow.page_id == page_id, col(FindingsSyncRow.enabled).is_(True),
    )).one_or_none()


def page_rows(db: Session, page_id: str) -> Sequence[FindingsSyncRow]:
    """The page's running sync and each one that ended, one for every destination it ever had."""
    return db.exec(select(FindingsSyncRow).where(FindingsSyncRow.page_id == page_id)).all()


def _version(db: Session, page_id: str, version: int) -> str:
    body = library._version_body(session=db, page_id=page_id, version=version)
    if body is None:
        raise LinearRefusal("local_version_missing")
    return body.decode("utf-8")


def _provider_config(db: Session, scope: Scope) -> tuple[CodeProject, str, str]:
    return _connection(db=db, project_id=scope.page.project_id)


@contextmanager
def _destination(db_uri: str, owner: str, item_id: str) -> Iterator[tuple[SyncTarget, DocumentProvider]]:
    with read_transaction(db_uri=db_uri) as db:
        scope = _scope(db, owner, item_id)
        if scope.source is None:
            raise LinearRefusal("no_ticket")
        source = scope.source
        page_id, project_id = scope.page.page_id, scope.page.project_id
        project, name, team = _provider_config(db, scope)
    with DocumentProvider(project=project, connection=name, team=team, sources=[source]) as provider:
        identity = provider.identify(source.ref)
        yield SyncTarget(**identity.model_dump(), owner_user_id=owner, work_item_id=item_id,
                         project_id=project_id, page_id=page_id, ticket=source.ref, ticket_url=source.url,
                         connection=name, team=team), provider


def page_scope(*, db: Session, owner: str, page_id: str) -> Scope:
    page = library.owned_page(session=db, owner_user_id=owner, page_id=page_id)
    if shared_findings(page, session=db):
        raise LinearRefusal("findings_document")
    return Scope(page, None)


@contextmanager
def page_provider(*, db_uri: str, owner: str, page_id: str, kind: TargetKind) -> Iterator[tuple[LibraryDocumentProvider, dict]]:
    with read_transaction(db_uri=db_uri) as db:
        scope = page_scope(db=db, owner=owner, page_id=page_id)
        project, name, team = _provider_config(db, scope)
        fields = dict(page_id=scope.page.page_id, project_id=scope.page.project_id, owner_user_id=owner,
                      connection=name, team=team)
    with LibraryDocumentProvider(project=project, connection=name, team=team, sources=[], target_kind=kind) as provider:
        yield provider, fields


@contextmanager
def current_destination(*, db_uri: str, target: Target):
    if isinstance(target, SyncTarget):
        with _destination(db_uri, target.owner_user_id, target.work_item_id) as (current, provider):
            if current != target:
                raise LinearRefusal("destination_changed")
            yield provider
    else:
        with page_provider(db_uri=db_uri, owner=target.owner_user_id, page_id=target.page_id, kind=target.kind) as (provider, fields):
            identity = provider.identify_target(kind=target.kind, ref=target.ref)
            current = PageSyncTarget(**fields, **identity.model_dump())
            if not current.is_same_place(target):
                raise LinearRefusal("destination_changed")
            if current != target:
                # Someone renamed the ticket or project. Show its new name.
                with write_transaction(db_uri=db_uri) as db:
                    row = enabled_row(db, target.page_id)
                    if row is not None and is_approved(row, current):
                        row.destination = current.model_dump()
                        db.add(row)
            yield provider


def is_approved(row: FindingsSyncRow, target: Target) -> bool:
    """Whether the row's approval names this destination."""
    if isinstance(target, PageSyncTarget):
        return "kind" in row.destination and PageSyncTarget.model_validate(row.destination).is_same_place(target)
    return row.destination == target.model_dump()


def check_target(db: Session, target: Target) -> Scope:
    if isinstance(target, PageSyncTarget):
        scope = page_scope(db=db, owner=target.owner_user_id, page_id=target.page_id)
        _, name, team = _provider_config(db, scope)
        if (scope.page.project_id, name, team) != (target.project_id, target.connection, target.team):
            raise LinearRefusal("destination_changed")
        return scope
    scope = _scope(db, target.owner_user_id, target.work_item_id)
    _, name, team = _provider_config(db, scope)
    if (name != target.connection or team != target.team or scope.page.project_id != target.project_id
            or scope.source is None or (scope.source.ref, scope.source.url) != (target.ticket, target.ticket_url)):
        raise LinearRefusal("destination_changed")
    return scope


def granted(db: Session, target: Target) -> tuple[Scope, FindingsSyncRow]:
    scope = check_target(db, target)
    row = enabled_row(db, target.page_id)
    if row is None or not is_approved(row, target):
        raise LinearRefusal("destination_changed")
    return scope, row


def sync_state(target: Target, scope: Scope, row: FindingsSyncRow | None) -> SyncState | LibrarySyncState:
    state = (LibrarySyncState(page_id=target.page_id, state="needs_consent", destination=target)
             if isinstance(target, PageSyncTarget)
             else SyncState(page_id=target.page_id, state="needs_consent", destination=target))
    if row is None or not is_approved(row, target):
        return state
    if isinstance(state, LibrarySyncState):
        state.destination = PageSyncTarget.model_validate(row.destination)
        state.error_image = failed_image(row)
        # Only ``_offer_images`` stores the offer before the version it was made from.
        state.conflict_images = row.conflict_version is not None and (row.conflict_base_version or 0) > row.conflict_version
    state.common_version = row.common_version
    state.conflict_version = row.conflict_version
    state.document_url = row.document_url
    state.last_synced_at = row.last_synced_at
    state.error = row.last_error
    state.state = sync_name(row, head_version=scope.page.head_version)
    return state


def status(*, db_uri: str, owner_user_id: str, work_item_id: str) -> SyncState:
    """Describe the exact destination the person can approve. This performs no document write."""
    with read_transaction(db_uri=db_uri) as db:
        scope = _scope(db, owner_user_id, work_item_id)
        page_id = scope.page.page_id
        if scope.source is None:
            return SyncState(page_id=page_id, state="local")
    try:
        with _destination(db_uri, owner_user_id, work_item_id) as (target, _):
            with read_transaction(db_uri=db_uri) as db:
                return sync_state(target, check_target(db, target), db.get(FindingsSyncRow, (page_id, target.issue_id)))
    except LinearRefusal as error:
        with read_transaction(db_uri=db_uri) as db:
            current = _scope(db, owner_user_id, work_item_id)
            if current.source is not None:
                ticket = Ticket(project_id=current.page.project_id, url=current.source.url)
                row = findings_row(filter(ticket.is_destination_of, page_rows(db, page_id)))
                if row is not None:
                    state = sync_state(SyncTarget.model_validate(row.destination), current, row)
                    if row.enabled:
                        state.state, state.error = "unavailable", sync_error_code(error)
                    return state
        return SyncState(page_id=page_id, state="unavailable", error=sync_error_code(error))


def sync_error_code(error: Exception) -> str:
    if str(error) == LINEAR_TEAM_MISSING:
        # Its own code is out_of_scope, which agents read beside its text. The window shows the code alone.
        return "team_missing"
    if isinstance(error, WorkItemNotFound):
        return "not_found"
    if isinstance(error, library.LibraryError):
        return error.code
    return str(error).partition(":")[0]


def _legacy_document_id(target: SyncTarget) -> UUID:
    return uuid5(NAMESPACE_URL, f"https://linear.app/{target.workspace_id}/"
                 f"issue/{target.issue_id}/factory-findings/{target.page_id}")


def _findings_document_id(target: SyncTarget) -> str:
    # Linear requires v4 on create. Keep the same 122 bits for this workspace, issue and page
    # so re-adopting a deleted local page can find its document even after the grant is gone.
    return str(UUID(int=_legacy_document_id(target).int, version=4))


def set_consent(*, db_uri: str, owner_user_id: str, work_item_id: str, enabled: bool,
                shown: SyncTarget | None) -> SyncState:
    with linear_write_lock(work_item_id=work_item_id, target="findings"):
        # Stopping an active publication must work even when the old connection has gone offline.
        if not enabled:
            stopped = None
            with write_transaction(db_uri=db_uri) as db:
                scope = _scope(db, owner_user_id, work_item_id)
                row = enabled_row(db, scope.page.page_id)
                if row is not None:
                    if shown and shown.model_dump() != row.destination:
                        raise LinearRefusal("destination_changed")
                    row.enabled = False
                    row.last_error = None
                    db.add(row)
                    stopped = sync_state(SyncTarget.model_validate(row.destination), scope, row)
            if stopped is not None:
                notifier_for(db_uri=db_uri).publish_state_change()
                return stopped
        if shown is None:
            raise LinearRefusal("destination_changed")
        with _destination(db_uri, owner_user_id, work_item_id) as (target, provider):
            if target != shown:
                raise LinearRefusal("destination_changed")
            with write_transaction(db_uri=db_uri) as db:
                scope = check_target(db, target)
                previous = enabled_row(db, target.page_id)
                if previous is not None:
                    previous.enabled = False
                    db.add(previous)
                row = db.get(FindingsSyncRow, (target.page_id, target.issue_id))
                if row is None:
                    row = FindingsSyncRow(page_id=target.page_id, issue_id=target.issue_id,
                                          document_id=_findings_document_id(target), destination=target.model_dump())
                row.destination = target.model_dump()
                row.enabled = enabled
                row.last_error = None
                db.add(row)
                state = sync_state(target, scope, row)
            notifier_for(db_uri=db_uri).publish_state_change()
            if enabled:
                run_sync(db_uri, target, provider)
                with read_transaction(db_uri=db_uri) as db:
                    scope, row = granted(db, target)
                    state = sync_state(target, scope, row)
            return state


def _import(db: Session, page: LibraryPageRow, remote: str, *, on_disk: bool = True) -> int:
    if not on_disk:
        # Someone moved or deleted the file. Writing it again would leave two copies of the page.
        raise library.LibraryError("page_file_missing")
    body = remote.encode("utf-8")
    if len(body) > LIBRARY_MAX_BODY_BYTES:
        raise LinearRefusal("too_large")
    library._refuse_a_file_the_save_cannot_write(session=db, page=page, size=len(body))
    library._save_version(session=db, page=page, body=body, actor=PageActor(kind="external", id=None, provider="linear"),
                          base_version=page.head_version, at=datetime.now(UTC), summary="Updated from Linear")
    return page.head_version


@dataclass(frozen=True)
class Push:
    body: str
    title: str
    version: int


@dataclass(frozen=True)
class _ConflictHistory:
    common: int
    head: int
    retained: int | None
    retained_base: int | None

    def compose(self, db_uri: str, target: Target) -> bytes:
        """Replay each editor's changes against the version that editor actually saw."""
        page_id = target.page_id
        read: list[str] = []

        def text(version: int) -> str:
            body = _version(db, page_id, version)
            # A merge takes lines, and an image named by a label has its address on another line.
            body = inline_references(markdown=body) if isinstance(target, PageSyncTarget) else body
            read.append(body)
            return body

        with read_transaction(db_uri=db_uri) as db:
            saves = db.exec(select(PageVersionRow).where(
                PageVersionRow.page_id == page_id, PageVersionRow.version > self.common,
                PageVersionRow.version <= self.head,
            ).order_by(PageVersionRow.version)).all()
            places = _places(db, target)
            common = text(self.common)
            candidate = text(self.retained) if self.retained is not None else common
            if self.retained_base is not None:
                candidate = _with_local_edits(base=text(self.retained_base), local=candidate, remote=common, places=places)
            for save in saves:
                base = text(save.base_version) if save.base_version is not None else common
                candidate = _with_local_edits(base=base, local=text(save.version), remote=candidate, places=places)
            if isinstance(target, PageSyncTarget):
                path = library._stored_path(page=db.get(LibraryPageRow, page_id))
                candidate = keep_shared_images(markdown=candidate, shared=read, page_path=path)
        return library._body_bytes(markdown=candidate)


def _keep_conflict(db: Session, page: LibraryPageRow, row: FindingsSyncRow, edit_base: int | None,
                   prepared: tuple[_ConflictHistory, bytes] | None) -> _ConflictHistory | None:
    """Ask for a merge outside the writer lock, then install it only if the history still matches."""
    if row.common_version is None or (row.conflict_version is None and page.head_version == row.common_version + 1):
        row.conflict_base_version = edit_base
        row.conflict_version = page.head_version
        return None

    history = _ConflictHistory(row.common_version, page.head_version, row.conflict_version, row.conflict_base_version)
    if prepared is None or prepared[0] != history:
        return history
    candidate = prepared[1]
    row.conflict_base_version = row.common_version
    if candidate == library._head_body(session=db, page=page):
        row.conflict_version = page.head_version
    else:
        # Only Linear's immediately following import should update the file, search index and Inbox.
        row.conflict_version = library._append_version_to_history(
            session=db, page=page, body=candidate, actor=PageActor(kind="auto", id=None),
            base_version=row.common_version, at=datetime.now(UTC), summary="Retained local edits",
        )
    return None


def _offer_images(db: Session, page: LibraryPageRow, row: FindingsSyncRow, *, text: str, with_images: str,
                  on_disk: bool) -> int:
    """Import Linear's text, and offer it with the page's images where only a link or a name says they were.

    Applying the offer keeps every edit made in Linear. Discarding it leaves the links and names."""
    row.conflict_version = library._append_version_to_history(
        session=db, page=page, body=library._body_bytes(markdown=with_images), actor=PageActor(kind="auto", id=None),
        base_version=page.head_version, at=datetime.now(UTC), summary="Linear's version with the page's images",
    )
    row.conflict_base_version = _import(db, page, text, on_disk=on_disk)
    return row.conflict_base_version


def _confirmed(row: FindingsSyncRow, *, version: int, remote: DocumentBody) -> None:
    row.common_version = version
    row.remote_digest = sha256(remote.content.encode("utf-8")).hexdigest()
    row.document_url = remote.url
    row.last_synced_at = datetime.now(UTC)
    row.pending_version = None
    # An upload's pass can still reach an image that Linear refuses, so ``run_sync`` clears its error at the end. Until
    # then the Library list would read the page as synced.
    if "kind" not in row.destination:
        row.last_error = None


def _settle_error(db_uri: str, target: Target, *, synced_before: datetime | None) -> None:
    """Clear an upload's error after a pass that confirmed the page and met no problem."""
    with write_transaction(db_uri=db_uri) as db:
        row = enabled_row(db, target.page_id)
        if row is not None and row.issue_id == target.id and row.last_synced_at != synced_before:
            row.last_error = None
            db.add(row)


_LINEAR_FILES = "https://uploads.linear.app/"


@dataclass(frozen=True)
class _Incoming:
    """Linear's document in the page's own form, read before the writer lock is taken."""

    page: RestoredPage
    #: The version whose push had no answer, when Linear shows exactly that.
    landed: int | None = None
    #: Whether Linear's text already holds the unanswered push beside a teammate's edit.
    included: bool = False


_CODE = re.compile(r"(<pre>.*?</pre>|<code>.*?</code>)", re.DOTALL)
_BARE_LINK = re.compile(r'<a href="([^"]*)">\1</a>')
_LINK_TITLE = re.compile(r' title="[^"]*"')
#: The paragraph breaks Linear adds around an image, and those of a list's items, which it adds or drops.
_LOOSE_BREAKS = re.compile(r"</p>\s*<p>\s*(?=<img)|(?<=/>)\s*</p>\s*<p>|(?<=<li>)\s*<p>|</p>\s*(?=</li>|<[uo]l)|<br />")
_AROUND_TAGS = re.compile(r" *(<[^>]*>) *")


def _reads_alike(a: str, b: str) -> bool:
    """Whether two texts show a reader the same words, links and formatting.

    Linear writes its own Markdown for bullets, links and tables. It also drops link titles and hard line breaks,
    turns a bare address into a link, and gives an image within a line its own paragraph.
    """
    parser = MarkdownIt("commonmark").enable("table")

    def loose(html: str) -> str:
        html = _LINK_TITLE.sub("", _BARE_LINK.sub(r"\1", html))
        return _AROUND_TAGS.sub(r"\1", " ".join(_LOOSE_BREAKS.sub(" ", html).split()))

    def shown(text: str) -> str:
        # Every other part is code, where each space counts.
        return "".join(part if n % 2 else loose(part) for n, part in enumerate(_CODE.split(parser.render(text))))

    return a == b or shown(a) == shown(b)


def _incoming(db_uri: str, target: PageSyncTarget, remote: DocumentBody) -> _Incoming:
    """Read Linear's text into the page's own form: with its image files, and with the images Linear can't hold."""
    with read_transaction(db_uri=db_uri) as db:
        scope, row = granted(db, target)
        path = library._stored_path(page=scope.page)
        common = _version(db, target.page_id, row.common_version) if row.common_version is not None else None
        pending = _version(db, target.page_id, row.pending_version) if row.pending_version is not None else None
        digest, receipts, sent = row.remote_digest, row.image_receipts or {}, row.sent_images or {}
        approved = ApprovedUpload.model_validate(row.first_upload) if row.first_upload is not None else None
        unanswered = {row.pending_version: pending} if row.pending_version is not None and pending is not None else {}
        if common is None and approved is not None:
            unanswered.update((version, _version(db, target.page_id, version)) for version in approved.unanswered)
    if common is not None and digest == sha256(remote.content.encode("utf-8")).hexdigest():
        # Linear hasn't changed, so its text is still the common version, in the page's own spelling.
        if _LINEAR_FILES not in common:
            return _Incoming(RestoredPage(common, sent))
        return _Incoming(with_stored_images(markdown=common, receipts=receipts, page_path=path, sent=sent))

    def restored(base: str) -> RestoredPage:
        return restore_images(markdown=remote.content, receipts=receipts, page_path=path, base_markdown=base, sent=sent)

    for version, body in unanswered.items():
        page = restored(body)
        if _reads_alike(plain_addresses(markdown=body, page_path=path), page.text):
            return _Incoming(page, landed=version)
    page = restored(pending if pending is not None else common or "")
    included = (pending is not None and common is not None
                and _apply_local_edits(common, pending, page.text) == page.text)
    return _Incoming(page, included=included)


def _compare(db_uri: str, target: Target, remote: DocumentBody | None,
             *, included_update: tuple[int, int] | None = None) -> Push | None:
    incoming = None
    if remote is not None and isinstance(target, PageSyncTarget):
        incoming = _incoming(db_uri, target, remote)
    prepared = None
    while True:
        result = _compare_heads(db_uri, target, remote, incoming=incoming, included_update=included_update, prepared=prepared)
        if not isinstance(result, _ConflictHistory):
            return result
        prepared = result, result.compose(db_uri, target)


def _stale_base(db: Session, target: Target, common: int) -> int | None:
    """The oldest editor base that missed a change protected by this document's sync."""
    # A dirty editor can miss a signed plan, a hand-off or a peer's save just as it can
    # miss a Linear import. Keep all intervening findings, even between two local saves.
    limit = col(PageVersionRow.version) - 1 if isinstance(target, SyncTarget) else common
    earliest = db.exec(select(func.min(PageVersionRow.base_version)).where(
        PageVersionRow.page_id == target.page_id, PageVersionRow.version > common,
        col(PageVersionRow.base_version) < limit,
    )).one()
    if earliest is None or isinstance(target, SyncTarget):
        return earliest
    # Ordinary pages keep their local version policy unless the editor missed a Linear import.
    imported = db.exec(select(PageVersionRow.version).where(
        PageVersionRow.page_id == target.page_id, PageVersionRow.version > earliest,
        PageVersionRow.version <= common, col(PageVersionRow.actor)["provider"].as_string() == "linear",
    ).limit(1)).first()
    return earliest if imported is not None else None


def _compare_heads(db_uri: str, target: Target, remote: DocumentBody | None, *, incoming: _Incoming | None,
                   included_update: tuple[int, int] | None,
                   prepared: tuple[_ConflictHistory, bytes] | None) -> Push | _ConflictHistory | None:
    """Choose a version to send, or install Linear's head alongside the retained local edits."""
    with write_transaction(db_uri=db_uri) as db:
        scope, row = granted(db, target)
        page = scope.page
        file = library._keep_outside_edit_before_save(session=db, page=page, at=datetime.now(UTC))
        # A version still waiting for its file isn't a file that someone moved.
        on_disk = incoming is None or page.pending_version is not None or file.body != "missing"
        local = _version(db, page.page_id, page.head_version)
        if remote is None:
            if row.common_version is not None:
                raise LinearRefusal("document_unavailable")
            if isinstance(target, PageSyncTarget) and row.pending_version is not None:
                # Ordinary pages have a separate first-upload approval for text and images.
                return Push(_version(db, page.page_id, row.pending_version), page.title, row.pending_version)
        else:
            text = remote.content if incoming is None else incoming.page.text
            row.document_url = remote.url
            digest = sha256(remote.content.encode("utf-8")).hexdigest()
            landed = None if incoming is None else incoming.landed
            if landed is None and row.pending_version is not None and _version(db, page.page_id, row.pending_version) == text:
                landed = row.pending_version
            # A lost reply can leave a confirmed push outstanding while the user continues to edit.
            if landed is not None:
                _confirmed(row, version=landed, remote=remote)
            elif row.pending_version is not None:
                if row.common_version is None:
                    # Only a create whose outcome is still unknown can remain pending here.
                    # Explicit refusals never establish a common version for a re-adopted ID.
                    row.common_version = row.pending_version
                    row.pending_version = None
                elif included_update == (row.common_version, row.pending_version) or (
                        incoming is not None and incoming.included):
                    # The later remote head already contains our sent edits. Compare subsequent local edits
                    # against that sent version and import the teammate's remaining changes.
                    row.common_version = row.pending_version
                    row.pending_version = None
            if incoming is not None:
                row.sent_images = incoming.page.images
            base = _version(db, page.page_id, row.common_version) if row.common_version else None
            if row.conflict_version is not None:
                version = row.common_version
                if page.head_version != version:
                    history = _keep_conflict(db, page, row, version, prepared)
                    if history is not None:
                        return history
                    version = _import(db, page, text, on_disk=on_disk)
                elif digest != row.remote_digest:
                    version = _import(db, page, text, on_disk=on_disk)
                _confirmed(row, version=version, remote=remote)
                db.add(row)
                return None
            # The unchanged document reads differently only when an image Linear stores has a file now.
            stored = incoming is not None and landed is None and text != base
            same = local == text or (local == base and digest == row.remote_digest and not stored)
            stale_base = None
            if row.common_version is not None and page.head_version > row.common_version:
                if not same or (isinstance(target, SyncTarget) and page.head_version > row.common_version + 1):
                    stale_base = _stale_base(db, target, row.common_version)
            if same and stale_base is None:
                _confirmed(row, version=page.head_version, remote=remote)
                db.add(row)
                return None
            # The document API has no conditional update. After a lost reply a matching old
            # digest could also mean a teammate reverted the write. Ask before replaying it.
            uncertain_update = isinstance(target, SyncTarget) and row.pending_version is not None
            if base is None or digest != row.remote_digest or local == base or stale_base is not None or uncertain_update:
                if base is None or local != base or stale_base is not None:
                    edit_base = stale_base if stale_base is not None else row.common_version
                    history = _keep_conflict(db, page, row, edit_base, prepared)
                    if history is not None:
                        return history
                elif incoming is not None and incoming.page.unplaced is not None:
                    _confirmed(row, version=_offer_images(db, page, row, text=text, with_images=incoming.page.unplaced,
                                                          on_disk=on_disk), remote=remote)
                    db.add(row)
                    return None
                _confirmed(row, version=_import(db, page, text, on_disk=on_disk), remote=remote)
                db.add(row)
                return None
        return Push(local, page.title, page.head_version)


class SyncStopped(Exception):
    """The app is closing. The receipts and the page's versions say where the next start goes on."""


def _project_for_linear(*, db_uri: str, target: PageSyncTarget, provider: LibraryDocumentProvider, push: Push,
                        remote: DocumentBody | None, stopping: Callable[[], bool]) -> Projection:
    with read_transaction(db_uri=db_uri) as db:
        scope, row = granted(db, target)
        path = library._stored_path(page=scope.page)
        approved = (ApprovedUpload.model_validate(row.first_upload)
                    if row.common_version is None and row.first_upload is not None else None)
        receipts, sent = dict(row.image_receipts or {}), row.sent_images or {}

    def upload(**image) -> str:
        if stopping():
            raise SyncStopped
        # The person can stop the sync at any time, also between two images.
        with read_transaction(db_uri=db_uri) as db:
            granted(db, target)
        return upload_image(provider=provider, **image)

    def remember(key: str, url: str) -> None:
        _remember_receipt(db_uri, target, key=key, url=url)

    with prepare_images(db_uri=db_uri, owner_user_id=target.owner_user_id, page_id=target.page_id,
                        page_path=path, markdown=push.body, approved=approved is not None) as files:
        if approved is not None and not approved.covers(version=push.version, title=push.title, digest=files.digest):
            raise LinearRefusal("preview_changed")
        return files.project(
            receipts=receipts, upload=upload, remember=remember,
            shown=external_images(markdown=remote.content) if remote is not None else frozenset(),
            sent=None if approved is not None else sent,
        )


def _remember_receipt(db_uri: str, target: PageSyncTarget, *, key: str, url: str) -> None:
    with write_transaction(db_uri=db_uri) as db:
        _, row = granted(db, target)
        row.image_receipts = {**(row.image_receipts or {}), key: url}
        db.add(row)


def _keep_pasted_images(db_uri: str, target: PageSyncTarget, provider: LibraryDocumentProvider, remote: DocumentBody,
                        stopping: Callable[[], bool]) -> None:
    """Store each image a teammate pasted in Linear beside the page's own, before its text is imported."""
    with read_transaction(db_uri=db_uri) as db:
        _, row = granted(db, target)
        markdown = remote.content
        if row.remote_digest == sha256(markdown.encode("utf-8")).hexdigest():
            # A download that failed left the image's Linear address in the page. Try that one again.
            markdown = _version(db, target.page_id, row.common_version) if row.common_version is not None else ""
        receipts = dict(row.image_receipts or {})
    if _LINEAR_FILES not in markdown:
        return
    for url in pasted_assets(markdown=markdown, receipts=receipts):
        if stopping():
            raise SyncStopped
        try:
            data = provider.read_image(url=url, max_bytes=LIBRARY_MAX_FILE_BYTES)
            stored = store_pasted_image(db_uri=db_uri, owner_user_id=target.owner_user_id, page_id=target.page_id, data=data)
            key = receipt_key(digest=sha256(data).hexdigest(), path=stored.path)
        except (LinearRefusal, library.LibraryError, OSError) as error:
            # The page keeps the image's Linear address, and its text still arrives.
            logger.warning("Could not store an image from Linear", extra={
                "event": "factory_linear_image_failed", "page_id": target.page_id, "error_class": type(error).__name__,
            })
            if sync_error_code(error) not in {"too_large", "unsupported_image"}:
                continue
            # These bytes will never be a Library image. A receipt without a path says not to ask again.
            key = receipt_key(digest=sha256(url.encode()).hexdigest(), path="")
        _remember_receipt(db_uri, target, key=key, url=url)


def _push_for_images(db_uri: str, target: PageSyncTarget) -> Push | None:
    """The common version again, when a file one of its images shows was replaced on disk."""
    with read_transaction(db_uri=db_uri) as db:
        scope, row = granted(db, target)
        if row.conflict_version is not None or row.common_version != scope.page.head_version:
            return None
        sent, title, version = row.sent_images or {}, scope.page.title, row.common_version
        body = _version(db, target.page_id, version)
    # Only the page's text names an image whose address Linear can't take, so that problem is read from there again.
    if (UNSUPPORTED not in sent and not replaced_images(
            db_uri=db_uri, owner_user_id=target.owner_user_id, page_id=target.page_id, sent=sent)):
        return None
    return Push(body, title, version)


class _DocumentRead(NamedTuple):
    document_id: str
    body: DocumentBody | None


def _missing_findings_document(db_uri: str, target: SyncTarget, provider: DocumentProvider, *,
                               reserved: str, pending: int | None) -> _DocumentRead:
    """Check both generations of the same page before changing an unconfirmed reservation."""
    legacy = str(_legacy_document_id(target))
    current = _findings_document_id(target)
    if reserved == legacy:
        selected = current
        remote = provider.read_document(issue_id=target.issue_id, document_id=current)
        if pending is not None:
            # A lost create can become visible during the lookup. Prefer its original ID.
            original = provider.read_document(issue_id=target.issue_id, document_id=legacy)
            if original is not None:
                return _DocumentRead(legacy, original)
    elif reserved == current and pending is None:
        # A re-adopted page has lost its local grant but may already have a Linear document.
        selected = legacy
        remote = provider.read_document(issue_id=target.issue_id, document_id=legacy)
        if remote is None:
            return _DocumentRead(current, None)
    else:
        # Never rotate a pending v4 ID or an ID we didn't generate.
        return _DocumentRead(reserved, None)

    with write_transaction(db_uri=db_uri) as db:
        _, row = granted(db, target)
        if (row.document_id, row.pending_version, row.common_version) != (reserved, pending, None):
            raise LinearRefusal("document_unavailable")
        row.document_id = selected
        # A sent version belongs to its ID. It cannot confirm a write to the new one.
        row.pending_version = None
        row.last_error = None
        db.add(row)
    return _DocumentRead(selected, remote)


class _CardState(NamedTuple):
    common_version: int | None
    pending_version: int | None
    conflict_version: int | None
    document_url: str | None
    last_error: str | None
    error_image: str | None


def _card_state(row: FindingsSyncRow | None) -> _CardState | None:
    # A successful read also updates last_synced_at. Ignore that timestamp so refreshing
    # the card in response to an event cannot turn into a loop of reads and events.
    if row is None:
        return None
    return _CardState(row.common_version, row.pending_version, row.conflict_version, row.document_url, row.last_error,
                      row.error_image)


def run_sync(db_uri: str, target: Target, provider: DocumentProvider, *,
             stopping: Callable[[], bool] = lambda: False) -> bool:
    """Bring both copies in step. True when a replaced image still has to go, since a teammate edited meanwhile."""
    before = earlier_error = reserved_version = None
    failed = False
    try:
        with read_transaction(db_uri=db_uri) as db:
            scope, row = granted(db, target)
            doc_id, earlier_error = row.document_id, row.last_error
            unconfirmed = row.common_version is None
            pending_version = row.pending_version
            before = scope.page.head_version
            card, synced_before = _card_state(row), row.last_synced_at
            pending_update = None
            if isinstance(target, SyncTarget) and row.common_version is not None and row.pending_version is not None:
                pending_update = (row.common_version, row.pending_version, row.remote_digest,
                                  _version(db, target.page_id, row.common_version),
                                  _version(db, target.page_id, row.pending_version))

        def compare(remote: DocumentBody | None) -> Push | None:
            included = None
            if remote is not None and pending_update is not None:
                common, pending, previous_digest, base, sent = pending_update
                # On recovery, compare immutable versions outside the SQLite writer transaction.
                if (sha256(remote.content.encode("utf-8")).hexdigest() != previous_digest
                        and _apply_local_edits(base, sent, remote.content) == remote.content):
                    included = (common, pending)
            return _compare(db_uri, target, remote, included_update=included)

        container_id = target.id if isinstance(target, PageSyncTarget) else target.issue_id

        def read() -> DocumentBody | None:
            remote = provider.read_document(issue_id=container_id, document_id=doc_id)
            if remote is not None and isinstance(target, PageSyncTarget):
                _keep_pasted_images(db_uri, target, provider, remote, stopping)
            return remote

        remote = read()
        if remote is None and unconfirmed and isinstance(target, SyncTarget):
            reserved = doc_id
            doc_id, remote = _missing_findings_document(db_uri, target, provider, reserved=doc_id, pending=pending_version)
            if remote is None and doc_id != reserved and pending_version is not None:
                # Both lookups can miss an older client's document during one outage. Leave
                # the new reservation queued. A fresh pass checks both IDs again before creating.
                return False
        push = compare(remote)
        images_only = push is None and isinstance(target, PageSyncTarget)
        if images_only:
            push = _push_for_images(db_uri, target)
        projection = None
        if push:
            # Check again before reserving the outgoing version. Linear has no conditional Markdown update.
            latest = read()
            if remote != latest:
                compare(latest)
                return images_only
            body = push.body
            if isinstance(target, PageSyncTarget):
                identity = provider.identify_target(kind=target.kind, ref=target.ref)
                if (identity.id, identity.workspace_id, identity.viewer_id) != (
                    target.id, target.workspace_id, target.viewer_id,
                ):
                    raise LinearRefusal("destination_changed")
                projection = _project_for_linear(db_uri=db_uri, target=target, provider=provider, push=push, remote=remote,
                                                 stopping=stopping)
                if images_only and not _shows_other_images(db_uri, target, projection):
                    if projection.problem is not None:
                        raise projection.problem
                    return False
                body = projection.body
                # The images took time to go. A teammate may have edited the document since.
                if remote is not None and read() != remote:
                    return images_only
            else:
                if remote is not None and not body:
                    raise LinearRefusal("empty_document")
                identity = provider.identify(target.ticket)
                if (identity.issue_id, identity.workspace_id, identity.viewer_id) != (
                    target.issue_id, target.workspace_id, target.viewer_id,
                ):
                    raise LinearRefusal("destination_changed")
            if stopping():
                raise SyncStopped
            with write_transaction(db_uri=db_uri) as db:
                scope, row = granted(db, target)
                if scope.page.head_version != push.version and (
                        isinstance(target, SyncTarget) or row.pending_version != push.version):
                    return False
                if remote is not None and not body:
                    # Linear ignores an empty content string on update. Refuse before the version counts as sent.
                    raise LinearRefusal("empty_document")
                # Retry a missing findings document with the current text at the same ID. A
                # previous unanswered create may be hidden. Keep its version until proof
                # of the new create, even if this retry receives an explicit rejection.
                if row.pending_version is None or isinstance(target, PageSyncTarget):
                    row.pending_version = push.version
                    reserved_version = push.version
                    db.add(row)
            if remote is None:
                ack = provider.create_document(document_id=doc_id, issue_id=container_id, title=push.title, body=body)
            else:
                ack = provider.update_document(document_id=doc_id, issue_id=container_id, body=body)
            with write_transaction(db_uri=db_uri) as db:
                _, row = granted(db, target)
                _confirmed(row, version=push.version, remote=ack)
                if projection is not None:
                    row.sent_images = projection.images
                db.add(row)
            # A read which follows the mutation may already include someone else's edit. Only the
            # mutation payload ties Linear's stored Markdown to the exact local version just sent.
            confirmed = read()
            if confirmed is None:
                raise LinearRefusal("document_unavailable")
            _compare(db_uri, target, confirmed)
            if projection is not None and projection.problem is not None:
                raise projection.problem
    except (LinearRefusal, library.LibraryError) as error:
        failed = True
        rejected = isinstance(error, (LinearMutationRejected, LinearConnectionUnusable))
        _remember_error(db_uri, target, error, earlier=earlier_error,
                        rejected_version=reserved_version if rejected else None)
    finally:
        if not failed and earlier_error is not None and isinstance(target, PageSyncTarget):
            _settle_error(db_uri, target, synced_before=synced_before)
        library.publish_pending_page(db_uri=db_uri, page_id=target.page_id)
        with read_transaction(db_uri=db_uri) as db:
            page = db.get(LibraryPageRow, target.page_id)
            changed = before is not None and page is not None and page.head_version != before
            # A replaced image goes out under the version already in step, and a list read meanwhile shows it pending.
            if reserved_version is not None and card.pending_version is None and card.last_error is None:
                changed = True
            if before is not None and not changed:
                changed = card != _card_state(enabled_row(db, target.page_id))
        if changed:
            notifier_for(db_uri=db_uri).publish_state_change()
    return False


def _shows_other_images(db_uri: str, target: PageSyncTarget, projection: Projection) -> bool:
    with read_transaction(db_uri=db_uri) as db:
        _, row = granted(db, target)
        return projection.images != (row.sent_images or {})


def _failure_class(error: BaseException) -> str:
    """The HTTP client's own error behind a refusal, such as ReadTimeout, or else the first cause."""
    while not isinstance(error, httpx.HTTPError):
        cause = error.__cause__ or error.__context__
        if cause is None:
            break
        error = cause
    return type(error).__name__


def _remember_error(db_uri: str, target: Target, error: Exception, *, earlier: str | None,
                    rejected_version: int | None = None) -> bool:
    """Keep the failure for the page's line, and return whether the card changed, including failures before the first
    document read. ``earlier`` is the failure of the pass before, which this one may have cleared on its way."""
    code = sync_error_code(error)
    changed = False
    with write_transaction(db_uri=db_uri) as db:
        row = enabled_row(db, target.page_id)
        if row and is_approved(row, target):
            if code != earlier:
                # Once, not on every retry. Linear's own text stays out, since it can quote the document.
                logger.warning("Linear sync failed", extra={
                    "event": "factory_linear_sync_failed", "page_id": target.page_id, "reason": code,
                    "error_class": _failure_class(error),
                })
            previous = row.last_error, row.error_image
            if isinstance(target, SyncTarget) and rejected_version is not None and row.pending_version == rejected_version:
                # A refused write is no evidence of shared history. Keep the document ID.
                row.pending_version = None
            row.last_error = code
            row.error_image = error.image if isinstance(error, ImageRefusal) else None
            if row.last_error == "preview_changed" or (
                    row.last_error == "destination_changed" and isinstance(target, SyncTarget)):
                row.enabled = False
            db.add(row)
            changed = previous != (row.last_error, row.error_image) or not row.enabled
    return changed


def reconcile_page(*, db_uri: str, owner_user_id: str, page_id: str,
                   stopping: Callable[[], bool] = lambda: False) -> bool:
    """Reconcile an enabled page. An unapproved page makes no provider call. True asks for another pass."""
    with read_transaction(db_uri=db_uri) as db:
        row = enabled_row(db, page_id)
        if row is None or row.destination["owner_user_id"] != owner_user_id:
            return False
        target = (PageSyncTarget.model_validate(row.destination) if "kind" in row.destination
                  else SyncTarget.model_validate(row.destination))
        earlier_error = row.last_error
    lock = (library_linear_lock(page_id=target.page_id) if isinstance(target, PageSyncTarget)
            else linear_write_lock(work_item_id=target.work_item_id, target="findings"))
    with lock:
        try:
            with read_transaction(db_uri=db_uri) as db:
                granted(db, target)
            with current_destination(db_uri=db_uri, target=target) as provider:
                return run_sync(db_uri, target, provider, stopping=stopping)
        except (LinearRefusal, library.LibraryError, WorkItemNotFound) as error:
            if _remember_error(db_uri, target, error, earlier=earlier_error):
                notifier_for(db_uri=db_uri).publish_state_change()
        except SyncStopped:
            pass
    return False


@dataclass
class _Edit:
    start: int
    end: int
    replacement: list[str]
    local: bool

    def parts(self) -> Iterator["_Edit"]:
        """Adjacent line replacements can be resolved independently. Keep insertions and deletions intact."""
        if self.end - self.start == len(self.replacement) > 1:
            for index, line in enumerate(self.replacement, self.start):
                yield _Edit(index, index + 1, [line], self.local)
        else:
            yield self


def _neutral(line: str) -> str:
    """The line without what Linear alone rewrites: its indent, bullet, table padding and way to write a link."""
    line = re.sub(r"\]\(<([^<>]*)>", r"](\1", line.strip())
    line = re.sub(r'(\]\([^()\s]+) "[^"]*"\)', r"\1)", line)
    line = re.sub(r"\[([^\]]+)\]\(\1\)", r"\1", line)
    if "|" in line and "-" in line and not line.strip("|:- \t"):
        return re.sub(r"-+", "-", re.sub(r"\s", "", line))
    if line.startswith("|"):
        return re.sub(r"\s*(?<!\\)\|\s*", "|", line)
    return re.sub(r"^[-+*] ", "* ", line)


def _lines(text: str) -> list[str]:
    return (text if not text or text.endswith("\n") else text + "\n").splitlines(keepends=True)


def _changes(before: list[str], after: list[str]) -> list[tuple[int, int, int, int]]:
    """The ranges that differ. Lines added or removed among equal ones, such as a paragraph and its blank line, count
    at the last place they can have, so two comparisons with ``before`` put the same change at the same place."""
    found = [change for tag, *change in SequenceMatcher(None, before, after).get_opcodes() if tag != "equal"]
    changes = []
    for n, (a, b, c, d) in enumerate(found):
        stop = found[n + 1][0] if n + 1 < len(found) else len(before)
        while b < stop and ((a == b and after[c] == after[d]) or (c == d and before[a] == before[b])):
            a, b, c, d = a + 1, b + 1, c + 1, d + 1
        changes.append((a, b, c, d))
    return changes


_ITEM = re.compile(r"([ \t]*)([-+*]|\d{1,9}[.)])[ \t]+")
_FENCE = re.compile(r"\s*(?:[-+*>]\s+)*(?:```|~~~)")


def _width(line: str) -> int:
    line = line.expandtabs(4)
    return len(line) - len(line.lstrip(" "))


def _code_indents(lines: list[str]) -> list[int | None]:
    """For each line of a fenced code block, its fences included, the indent of the fence that opens it."""
    indents: list[int | None] = []
    opened: int | None = None
    for line in lines:
        fence = _FENCE.match(line) is not None
        indents.append(_width(line) if fence and opened is None else opened)
        if fence:
            opened = _width(line) if opened is None else None
    return indents


class _ListSpelling:
    """How Linear writes the page's lists, from the lines both texts hold."""

    def __init__(self) -> None:
        #: Each list item and each code fence: its place, then its indent here and in Linear.
        self.items: list[tuple[int, int, int]] = []
        self.fences: list[tuple[int, int, int]] = []
        self.bullets: list[tuple[int, str, str]] = []
        self.differs = False

    def learn(self, *, at: int, ours: str, theirs: str, code: int | None) -> None:
        widths = at, _width(ours), _width(theirs)
        item, written = _ITEM.match(ours), _ITEM.match(theirs)
        if code is None and item and written:
            self.items.append(widths)
            self.bullets.append((at, item[2], written[2]))
        elif _FENCE.match(ours) and _FENCE.match(theirs):
            self.fences.append(widths)
        else:
            return
        self.differs |= widths[1] != widths[2] or bool(item and written and item[2] != written[2])

    def write(self, lines: list[str], *, at: int, code: list[int | None]) -> list[str]:
        """The page's changed lines as Linear would write them beside their neighbors, the nearest ones first."""
        if not self.differs:
            return lines

        def nearest[T](pairs: list[tuple[int, T, T]]) -> dict[T, T]:
            return {ours: theirs for _, ours, theirs in sorted(pairs, key=lambda pair: abs(pair[0] - at), reverse=True)}

        widths, fences, bullets = nearest(self.items), nearest(self.fences), nearest(self.bullets)

        def moved(width: int, *, deeper: int) -> int:
            if width not in widths:
                above = max((known for known in widths if known < width), default=None)
                widths[width] = width if above is None else widths[above] + (deeper or width - above)
            return widths[width]

        written = []
        for line, fence in zip(lines, code):
            text, width = line.lstrip(" \t"), _width(line)
            if not line.strip() or fence == 0:
                written.append(line)
            elif fence is not None:
                # A code block moves with the list item that holds it, and keeps the indents of its own lines.
                shift = (fences[fence] if fence in fences else moved(fence, deeper=0)) - fence
                written.append(" " * max(width + shift, 0) + text if shift else line)
            elif item := _ITEM.match(line):
                bullet = bullets.get(item[2], item[2]) if item[2] in "-+*" else item[2]
                # Linear puts an item two spaces deeper than the one that holds it.
                written.append(" " * moved(width, deeper=2) + bullet + text[len(item[2]):])
            else:
                written.append(" " * moved(width, deeper=0) + text if width else line)
        return written


def _holds(edit: _Edit, change: _Edit, original: list[str]) -> bool:
    """Whether Linear's edit covers the same lines and already has ours: every line we wrote, at the same list level,
    or none of the lines we only removed."""
    start, end = change.start, change.end
    while start == end > edit.end and not original[start - 1].strip():
        # Only blank lines stand between what we added and the paragraph they changed above it.
        start = end = start - 1
    while start < end and not original[start].strip():
        start += 1
    while start < end and not original[end - 1].strip():
        end -= 1
    if not edit.start <= start <= end <= edit.end:
        return False

    def key(line: str) -> tuple[int, str]:
        return _width(line) if _ITEM.match(line) else 0, _neutral(line)

    added = [key(line) for line in change.replacement]
    while added and not added[0][1]:
        del added[0]
    while added and not added[-1][1]:
        del added[-1]
    held = [key(line) for line in edit.replacement]
    if added:
        if start < end and len(held) == edit.end - edit.start:
            # In aligned replacements, identical text in a neighboring row is not our edit.
            held = held[start - edit.start:end - edit.start]
        return any(held[n:n + len(added)] == added for n in range(len(held) - len(added) + 1))
    removed = [key(line) for line in original[start:end] if line.strip()]
    left = sum(bool(line.strip()) for line in original[edit.start:edit.end]) - len(removed)
    # As many lines as before would mean that they rewrote the lines we removed.
    return bool(removed) and sum(bool(text) for _, text in held) <= left and not any(line in held for line in removed)


def _apply_local_edits(base: str, local: str, remote: str) -> str:
    """Keep both sides' disjoint edits. The user's Apply choice settles overlapping hunks in favor of local.

    A line that Linear only spells its own way is Linear's line, and never makes its neighbors one edit with it."""
    original, theirs, mine = _lines(base), _lines(remote), _lines(local)
    edits: list[_Edit] = []
    spelling, code = _ListSpelling(), _code_indents(original)
    done = shift = 0
    changes = _changes([*map(_neutral, original)], [*map(_neutral, theirs)])
    for a, b, c, d in [*changes, (len(original), len(original), len(theirs), len(theirs))]:
        for n in range(done, a):
            spelling.learn(at=n, ours=original[n], theirs=theirs[n + shift], code=code[n])
            if original[n] != theirs[n + shift]:
                edits.append(_Edit(n, n + 1, [theirs[n + shift]], False))
        if a < b or c < d:
            edits.append(_Edit(a, b, theirs[c:d], False))
        done, shift = b, d - b
    code = _code_indents(mine)
    for a, b, c, d in _changes(original, mine):
        change = _Edit(a, b, spelling.write(mine[c:d], at=a, code=code[c:d]), True)
        # Linear may already hold it, when the answer to an earlier update was lost.
        if not any(_holds(edit, change, original) for edit in edits if not edit.local):
            edits.append(change)
    # Check for already-applied edits in the full hunks above, then choose the winning
    # side per aligned row so changing one decision cannot roll back its neighbor.
    edits = sorted((part for edit in edits for part in edit.parts()), key=lambda edit: (edit.start, edit.end))
    merged: list[str] = []
    cursor = 0
    index = 0
    while index < len(edits):
        first = edits[index]
        group = [first]
        index += 1
        end = first.end
        # Insertions at the beginning/end of a replacement stay independent. Two insertions
        # at exactly the same position form a conflict, as do edits inside a replacement.
        while index < len(edits) and (edits[index].start < end or first.start == end == edits[index].end):
            group.append(edits[index])
            end = max(end, edits[index].end)
            index += 1
        local_changes = [change for change in group if change.local]
        for edit in (local_changes or group):
            merged.extend(original[cursor:edit.start])
            merged.extend(edit.replacement)
            cursor = edit.end
        merged.extend(original[cursor:end])
        cursor = end
    merged.extend(original[cursor:])
    text = "".join(merged)
    return text if not remote or remote.endswith("\n") else text.removesuffix("\n")


class _Places(NamedTuple):
    """Where a new section goes on a work item's Findings (``with_section``)."""

    #: The work item's stages, in flow order.
    stages: tuple[str, ...]
    #: The agents above each session, its stage first.
    sessions: Mapping[str, Sequence[str]]


def _places(db: Session, target: Target) -> _Places | None:
    """Where the sections go on the Findings that ``target`` syncs. None for a Library page, which has no stages."""
    if isinstance(target, PageSyncTarget):
        return None
    item = get_work_item_in_transaction(session=db, owner_user_id=target.owner_user_id, work_item_id=target.work_item_id)
    return _Places(stages=tuple(stage_names(item).values()), sessions=library._session_places(session=db, item=item))


def _with_local_edits(*, base: str, local: str, remote: str, places: _Places | None) -> str:
    """``remote`` with the local edits applied (``_apply_local_edits``). On a work item's Findings, a section that
    ``remote`` added stays too: a stage's first section and the change log can go in at the very line where the user
    adds text, and that is no edit of the user's."""
    merged = _apply_local_edits(base, local, remote)
    if places is None:
        return merged
    return with_sections_added_since(merged, base=base, other=remote, stages=places.stages, sessions=places.sessions)


def resolve_conflict(*, db_uri: str, owner_user_id: str, work_item_id: str, local_version: int,
                     common_version: int, apply: bool, shown: SyncTarget) -> SyncState:
    with linear_write_lock(work_item_id=work_item_id, target="findings"):
        with _destination(db_uri, owner_user_id, work_item_id) as (target, provider):
            if shown != target:
                raise LinearRefusal("destination_changed")
            return settle_conflict(db_uri=db_uri, target=target, provider=provider,
                                   local_version=local_version, common_version=common_version, apply=apply)


def settle_conflict(*, db_uri: str, target: Target, provider: DocumentProvider, local_version: int,
                    common_version: int, apply: bool):
    """Resolve exactly the two versions shown, while the caller holds the page's sync lock."""
    run_sync(db_uri, target, provider)
    chosen: bytes | None = None
    if apply:
        # The two versions are immutable. Compare their content outside the writer lock and
        # revalidate the destination, conflict and head before saving the result.
        with read_transaction(db_uri=db_uri) as db:
            scope, row = granted(db, target)
            path = library._stored_path(page=scope.page)
            if row.conflict_version != local_version or row.common_version != common_version:
                raise LinearRefusal("conflict_changed")
            body = _version(db, target.page_id, local_version)
            remote = _version(db, target.page_id, common_version)
            base = (_version(db, target.page_id, row.conflict_base_version)
                    if row.conflict_base_version is not None else None)
            places = _places(db, target)
        if isinstance(target, PageSyncTarget):
            body, remote = inline_references(markdown=body), inline_references(markdown=remote)
            base = None if base is None else inline_references(markdown=base)
        merged = body if base is None else _with_local_edits(base=base, local=body, remote=remote, places=places)
        if isinstance(target, PageSyncTarget):
            merged = keep_shared_images(markdown=merged, shared=[body, remote], page_path=path)
        chosen = merged.encode("utf-8")
        if len(chosen) > LIBRARY_MAX_BODY_BYTES:
            raise LinearRefusal("too_large")
    with write_transaction(db_uri=db_uri) as db:
        scope, row = granted(db, target)
        library._keep_outside_edit_before_save(session=db, page=scope.page, at=datetime.now(UTC))
        if row.last_error and isinstance(target, PageSyncTarget):
            raise LinearRefusal(row.last_error)
        if (row.last_error or row.conflict_version != local_version or row.common_version != common_version
                or scope.page.head_version != common_version):
            raise LinearRefusal("conflict_changed")
        if chosen is not None:
            library._refuse_a_file_the_save_cannot_write(session=db, page=scope.page, size=len(chosen))
            library._save_as_user(session=db, owner_user_id=target.owner_user_id, page=scope.page,
                                  body=chosen, base_version=common_version,
                                  summary=("Applied the local findings edit" if isinstance(target, SyncTarget)
                                           else "Applied the local edit"), save_id=str(uuid4()),
                                  restored_from=None)
        row.conflict_version = None
        row.conflict_base_version = None
        db.add(row)
    notifier_for(db_uri=db_uri).publish_state_change()
    if apply:
        run_sync(db_uri, target, provider)
    with read_transaction(db_uri=db_uri) as db:
        scope, row = granted(db, target)
        return sync_state(target, scope, row)
