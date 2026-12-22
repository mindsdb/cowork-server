"""Reconcile a Library page with the Linear document its owner approved."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from functools import partial
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid4, uuid5

from pydantic import BaseModel
from sqlmodel import Session, col, select

from cowork.coding.project_models import CodeProject
from cowork.factory import library
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.findings_document import findings_page_id, shared_findings
from cowork.factory.library_contracts import PageActor
from cowork.factory.library_linear_images import local_image_comparison, prepare_images, restore_images, upload_image
from cowork.factory.library_linear_contracts import LibrarySyncState, PageSyncTarget, SyncProgress
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_documents import DocumentBody, DocumentIdentity, DocumentProvider
from cowork.factory.linear_library_provider import LibraryDocumentProvider, TargetKind
from cowork.factory.linear_provider import _normalized
from cowork.factory.linear_writes import _connection
from cowork.factory.models import FindingsSyncRow, LibraryPageRow, PageVersionRow
from cowork.factory.notifier import notifier_for
from cowork.factory.work_item_contracts import SourceLink
from cowork.factory.work_item_lock import library_linear_lock, linear_write_lock
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction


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
    page = library.owned_page(session=db, owner_user_id=owner, page_id=findings_page_id(item.id))
    if page.work_item_id != item.id or page.project_id != item.project_id or page.kind != "findings":
        raise WorkItemNotFound
    source = next((link for link in item.sources if link.provider == "linear"), None)
    return Scope(page, source)


def _enabled(db: Session, page_id: str) -> FindingsSyncRow | None:
    return db.exec(select(FindingsSyncRow).where(
        FindingsSyncRow.page_id == page_id, col(FindingsSyncRow.enabled).is_(True),
    )).one_or_none()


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
    if shared_findings(page):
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
def _current_destination(*, db_uri: str, target: Target):
    if isinstance(target, SyncTarget):
        with _destination(db_uri, target.owner_user_id, target.work_item_id) as (current, provider):
            if current != target:
                raise LinearRefusal("destination_changed")
            yield provider
    else:
        with page_provider(db_uri=db_uri, owner=target.owner_user_id, page_id=target.page_id, kind=target.kind) as (provider, fields):
            identity = provider.identify_target(kind=target.kind, ref=target.ref)
            current = PageSyncTarget(**fields, **identity.model_dump())
            if current.model_dump(exclude={"label", "url"}) != target.model_dump(exclude={"label", "url"}):
                raise LinearRefusal("destination_changed")
            yield provider


def _check(db: Session, target: Target) -> Scope:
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


def _granted(db: Session, target: Target) -> tuple[Scope, FindingsSyncRow]:
    scope = _check(db, target)
    row = _enabled(db, target.page_id)
    if row is None or row.destination != target.model_dump():
        raise LinearRefusal("destination_changed")
    return scope, row


def _state(target: Target, scope: Scope, row: FindingsSyncRow | None) -> SyncState | LibrarySyncState:
    state = (LibrarySyncState(page_id=target.page_id, state="needs_consent", destination=target)
             if isinstance(target, PageSyncTarget)
             else SyncState(page_id=target.page_id, state="needs_consent", destination=target))
    if row is None or row.destination != target.model_dump():
        return state
    state.common_version = row.common_version
    state.conflict_version = row.conflict_version
    state.document_url = row.document_url
    state.last_synced_at = row.last_synced_at
    state.error = row.last_error
    if not row.enabled:
        state.state = "stopped"
    elif row.last_error:
        state.state = "unavailable"
    elif row.conflict_version is not None:
        state.state = "conflict"
    elif row.common_version == scope.page.head_version and row.pending_version is None:
        state.state = "synced"
    else:
        state.state = "pending"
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
                return _state(target, _check(db, target), db.get(FindingsSyncRow, (page_id, target.issue_id)))
    except LinearRefusal as error:
        with read_transaction(db_uri=db_uri) as db:
            row = _enabled(db, page_id)
            if row is not None:
                prior = SyncTarget.model_validate(row.destination)
                current = _scope(db, owner_user_id, work_item_id)
                if (prior.project_id == current.page.project_id and current.source is not None
                        and prior.ticket_url == current.source.url):
                    state = _state(prior, current, row)
                    state.state, state.error = "unavailable", sync_error_code(error)
                    return state
        return SyncState(page_id=page_id, state="unavailable", error=sync_error_code(error))


def sync_error_code(error: Exception) -> str:
    if isinstance(error, WorkItemNotFound):
        return "not_found"
    if isinstance(error, library.LibraryError):
        return error.code
    return str(error).partition(":")[0]


def set_consent(*, db_uri: str, owner_user_id: str, work_item_id: str, enabled: bool,
                shown: SyncTarget | None) -> SyncState:
    with linear_write_lock(work_item_id=work_item_id, target="findings"):
        # Stopping an active publication must work even when the old connection has gone offline.
        if not enabled:
            with write_transaction(db_uri=db_uri) as db:
                scope = _scope(db, owner_user_id, work_item_id)
                row = _enabled(db, scope.page.page_id)
                if row is not None:
                    if shown and shown.model_dump() != row.destination:
                        raise LinearRefusal("destination_changed")
                    row.enabled = False
                    row.last_error = None
                    db.add(row)
                    return _state(SyncTarget.model_validate(row.destination), scope, row)
        if shown is None:
            raise LinearRefusal("destination_changed")
        with _destination(db_uri, owner_user_id, work_item_id) as (target, provider):
            if target != shown:
                raise LinearRefusal("destination_changed")
            with write_transaction(db_uri=db_uri) as db:
                scope = _check(db, target)
                previous = _enabled(db, target.page_id)
                if previous is not None:
                    previous.enabled = False
                    db.add(previous)
                row = db.get(FindingsSyncRow, (target.page_id, target.issue_id))
                if row is None:
                    # Re-adopting a local page after an explicit deletion must rediscover its
                    # original issue document, even if the old local grant no longer exists.
                    document_id = uuid5(NAMESPACE_URL, f"https://linear.app/{target.workspace_id}/"
                                        f"issue/{target.issue_id}/factory-findings/{target.page_id}")
                    row = FindingsSyncRow(page_id=target.page_id, issue_id=target.issue_id,
                                          document_id=str(document_id), destination=target.model_dump())
                row.destination = target.model_dump()
                row.enabled = enabled
                row.last_error = None
                db.add(row)
                state = _state(target, scope, row)
            if enabled:
                _run(db_uri, target, provider)
                with read_transaction(db_uri=db_uri) as db:
                    scope, row = _granted(db, target)
                    state = _state(target, scope, row)
            return state


def _import(db: Session, page: LibraryPageRow, remote: str) -> int:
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


def _compare(db_uri: str, target: Target, remote: DocumentBody | None) -> Push | None:
    """Commit the receipt before sending, or import Linear's head together with the recoverable local version."""
    with write_transaction(db_uri=db_uri) as db:
        scope, row = _granted(db, target)
        page = scope.page
        library._keep_outside_edit_before_save(session=db, page=page, at=datetime.now(UTC))
        local = _version(db, page.page_id, page.head_version)

        def comparable(text: str) -> str:
            if isinstance(target, PageSyncTarget):
                return _normalized(local_image_comparison(markdown=text, page_path=library._stored_path(page=page)))
            return text

        if isinstance(target, PageSyncTarget) and remote is not None:
            sent_version = row.pending_version or row.common_version
            sent_body = _version(db, page.page_id, sent_version) if sent_version is not None else None
            path = library._stored_path(page=page)
            restored = restore_images(markdown=remote.content, page_path=path, receipts=row.image_receipts or {},
                                      base_markdown=sent_body)
        else:
            restored = remote.content if remote is not None else ""
        if remote is None:
            if row.common_version is not None:
                raise LinearRefusal("document_unavailable")
        else:
            row.document_url = remote.url
            checked_at = datetime.now(UTC)
            digest = sha256(remote.content.encode("utf-8")).hexdigest()
            # A lost reply can leave a confirmed push outstanding while the user continues to edit.
            if row.pending_version is not None:
                sent = _version(db, page.page_id, row.pending_version)
                if _normalized(comparable(sent)) == _normalized(comparable(restored)):
                    row.common_version = row.pending_version
                    row.remote_digest = digest
                    row.pending_version = None
            base = _version(db, page.page_id, row.common_version) if row.common_version else None
            if comparable(local) == comparable(restored):
                row.common_version = page.head_version
                row.remote_digest = digest
                row.last_synced_at = checked_at
                row.pending_version = None
                row.last_error = None
                db.add(row)
                return None
            # The editor can stay dirty while a remote read installs a new common head. Its later
            # save still names the older edit base; do not send that draft over the remote edit.
            head = db.get(PageVersionRow, (page.page_id, page.head_version))
            stale_local = False
            if head and head.base_version is not None and row.common_version and head.base_version < row.common_version:
                stale_local = db.exec(select(PageVersionRow.version).where(
                    PageVersionRow.page_id == target.page_id, PageVersionRow.version > head.base_version,
                    PageVersionRow.version <= row.common_version,
                    col(PageVersionRow.actor)["provider"].as_string() == "linear",
                ).limit(1)).first() is not None
            if base is None or digest != row.remote_digest or local == base or stale_local:
                if base is None or local != base:
                    row.conflict_base_version = head.base_version if stale_local else row.common_version
                    row.conflict_version = page.head_version
                row.common_version = _import(db, page, restored)
                row.remote_digest = digest
                row.last_synced_at = checked_at
                row.pending_version = None
                row.last_error = None
                db.add(row)
                return None
        if row.conflict_version is not None:
            # New local changes made during an unresolved clash stay recoverable alongside the current Linear head.
            if remote is not None and comparable(local) != comparable(restored):
                row.conflict_base_version = row.common_version
                row.conflict_version = page.head_version
                row.common_version = _import(db, page, restored)
            db.add(row)
            return None
        row.pending_version = page.head_version
        db.add(row)
        return Push(local, page.title, page.head_version)


def _project_for_linear(*, db_uri: str, target: PageSyncTarget, provider: LibraryDocumentProvider, push: Push) -> str:
    with read_transaction(db_uri=db_uri) as db:
        scope, row = _granted(db, target)
        path = library._stored_path(page=scope.page)
        initial = row.first_upload if row.common_version is None else None
        receipts = dict(row.image_receipts or {})
        if initial and (scope.page.head_version, scope.page.title) != (push.version, push.title):
            raise LinearRefusal("preview_changed")

    def remember(key: str, url: str) -> None:
        with write_transaction(db_uri=db_uri) as db:
            _, row = _granted(db, target)
            row.image_receipts = {**(row.image_receipts or {}), key: url}
            db.add(row)

    with prepare_images(db_uri=db_uri, owner_user_id=target.owner_user_id, page_id=target.page_id,
                        page_path=path, markdown=push.body) as manifest:
        if initial is not None and initial != {"version": push.version, "title": push.title, "digest": manifest.digest}:
            raise LinearRefusal("preview_changed")

        return manifest.project(receipts=receipts, upload=partial(upload_image, provider=provider), remember=remember)


def _run(db_uri: str, target: Target, provider: DocumentProvider) -> None:
    before = None
    try:
        with read_transaction(db_uri=db_uri) as db:
            scope, row = _granted(db, target)
            doc_id = row.document_id
            before = scope.page.head_version

        container_id = target.id if isinstance(target, PageSyncTarget) else target.issue_id

        def read() -> DocumentBody | None:
            return provider.read_document(issue_id=container_id, document_id=doc_id)

        remote = read()
        push = _compare(db_uri, target, remote)
        if push:
            # Check again after the reservation. Linear has no conditional Markdown update.
            latest = read()
            if remote != latest:
                _compare(db_uri, target, latest)
                return
            if isinstance(target, PageSyncTarget):
                identity = provider.identify_target(kind=target.kind, ref=target.ref)
                if (identity.id, identity.workspace_id, identity.viewer_id) != (
                    target.id, target.workspace_id, target.viewer_id,
                ):
                    raise LinearRefusal("destination_changed")
                body = _project_for_linear(db_uri=db_uri, target=target, provider=provider, push=push)
            else:
                identity = provider.identify(target.ticket)
                if (identity.issue_id, identity.workspace_id, identity.viewer_id) != (
                    target.issue_id, target.workspace_id, target.viewer_id,
                ):
                    raise LinearRefusal("destination_changed")
                body = push.body
            with read_transaction(db_uri=db_uri) as db:
                _granted(db, target)
            if remote is None:
                provider.create_document(document_id=doc_id, issue_id=container_id, title=push.title, body=body)
            else:
                if isinstance(target, PageSyncTarget) and read() != remote:
                    return
                provider.update_document(document_id=doc_id, body=body)
            confirmed = read()
            if confirmed is None:
                raise LinearRefusal("document_unavailable")
            next_push = _compare(db_uri, target, confirmed)
            if next_push and next_push == push:
                raise LinearRefusal("write_unconfirmed")
    except (LinearRefusal, library.LibraryError) as error:
        _remember_error(db_uri, target, error)
    finally:
        library.publish_pending_page(db_uri=db_uri, page_id=target.page_id)
        with read_transaction(db_uri=db_uri) as db:
            page = db.get(LibraryPageRow, target.page_id)
            changed = before is not None and page is not None and page.head_version != before
        if changed:
            notifier_for(db_uri=db_uri).publish_state_change()


def _remember_error(db_uri: str, target: Target, error: Exception) -> None:
    with write_transaction(db_uri=db_uri) as db:
        row = _enabled(db, target.page_id)
        if row and row.destination == target.model_dump():
            row.last_error = sync_error_code(error)
            if row.last_error == "preview_changed" or (
                    row.last_error == "destination_changed" and isinstance(target, SyncTarget)):
                row.enabled = False
            db.add(row)


def reconcile_page(*, db_uri: str, owner_user_id: str, page_id: str) -> None:
    """Reconcile an enabled page. An unapproved page makes no provider call."""
    with read_transaction(db_uri=db_uri) as db:
        row = _enabled(db, page_id)
        if row is None or row.destination["owner_user_id"] != owner_user_id:
            return
        target = (PageSyncTarget.model_validate(row.destination) if "kind" in row.destination
                  else SyncTarget.model_validate(row.destination))
    lock = (library_linear_lock(page_id=target.page_id) if isinstance(target, PageSyncTarget)
            else linear_write_lock(work_item_id=target.work_item_id, target="findings"))
    with lock:
        try:
            with read_transaction(db_uri=db_uri) as db:
                _granted(db, target)
            with _current_destination(db_uri=db_uri, target=target) as provider:
                _run(db_uri, target, provider)
        except (LinearRefusal, library.LibraryError, WorkItemNotFound) as error:
            _remember_error(db_uri, target, error)


@dataclass
class _Edit:
    start: int
    end: int
    replacement: list[str]
    local: bool


def _apply_local_edits(base: str, local: str, remote: str) -> str:
    """Keep both sides' disjoint edits. The user's Apply choice settles overlapping hunks in favor of local."""
    original = base.splitlines(keepends=True)
    edits: list[_Edit] = []
    for text, is_local in ((remote, False), (local, True)):
        lines = text.splitlines(keepends=True)
        edits.extend(_Edit(a, b, lines[c:d], is_local) for tag, a, b, c, d in
                     SequenceMatcher(None, original, lines).get_opcodes() if tag != "equal")
    edits.sort(key=lambda edit: (edit.start, edit.end))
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
        for edit in ([change for change in group if change.local] or group):
            merged.extend(original[cursor:edit.start])
            merged.extend(edit.replacement)
            cursor = edit.end
        merged.extend(original[cursor:end])
        cursor = end
    merged.extend(original[cursor:])
    return "".join(merged)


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
    _run(db_uri, target, provider)
    chosen: bytes | None = None
    if apply:
        # The two versions are immutable. Compare their content outside the writer lock and
        # revalidate the destination, conflict and head before saving the result.
        with read_transaction(db_uri=db_uri) as db:
            _, row = _granted(db, target)
            if row.conflict_version != local_version or row.common_version != common_version:
                raise LinearRefusal("conflict_changed")
            body = _version(db, target.page_id, local_version)
            remote = _version(db, target.page_id, common_version)
            base = (_version(db, target.page_id, row.conflict_base_version)
                    if row.conflict_base_version is not None else None)
        chosen = (body if base is None else _apply_local_edits(base, body, remote)).encode("utf-8")
        if len(chosen) > LIBRARY_MAX_BODY_BYTES:
            raise LinearRefusal("too_large")
    with write_transaction(db_uri=db_uri) as db:
        scope, row = _granted(db, target)
        library._keep_outside_edit_before_save(session=db, page=scope.page, at=datetime.now(UTC))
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
    if apply:
        _run(db_uri, target, provider)
    with read_transaction(db_uri=db_uri) as db:
        scope, row = _granted(db, target)
        return _state(target, scope, row)
