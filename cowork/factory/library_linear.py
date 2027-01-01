"""A signed-in person's selection and approval of a Library page's Linear destination."""

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from cowork.factory import findings_sync as sync
from cowork.factory import library
from cowork.factory.library_linear_contracts import (
    ApprovedUpload,
    LibrarySyncState,
    PageSyncTarget,
    PageTargets,
    TargetChoice,
    UploadPreview,
)
from cowork.factory.library_linear_images import prepare_images
from cowork.factory.library_linear_state import is_refused, upload_row
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_library_provider import LibraryDocumentProvider
from cowork.factory.models import FindingsSyncRow
from cowork.factory.notifier import notifier_for
from cowork.factory.work_item_lock import library_linear_lock
from cowork.factory.write_path import read_transaction, write_transaction


def targets(*, db_uri: str, owner: str, page_id: str, query: str) -> PageTargets:
    with sync.page_provider(db_uri=db_uri, owner=owner, page_id=page_id, kind="issue") as (provider, _):
        return PageTargets(targets=provider.search_targets(query=query))


def preview(*, db_uri: str, owner: str, page_id: str, choice: TargetChoice) -> UploadPreview:
    with sync.page_provider(db_uri=db_uri, owner=owner, page_id=page_id, kind=choice.kind) as (provider, fields):
        identity = provider.identify_target(kind=choice.kind, ref=choice.ref)
        destination = PageSyncTarget(**fields, **identity.model_dump())
        page = library.get_page(db_uri=db_uri, owner_user_id=owner, page_id=destination.page_id)
        with prepare_images(db_uri=db_uri, owner_user_id=owner, page_id=page.page_id, page_path=page.path,
                            markdown=page.body_markdown) as files:
            return UploadPreview(page_id=page.page_id, destination=destination, title=page.title, version=page.version,
                                 image_count=len(files.paths), image_names=files.paths, image_digest=files.digest,
                                 hidden_comments=files.page.comments)


def _ended(scope: sync.Scope, row: FindingsSyncRow | None) -> LibrarySyncState:
    """The state of a page with no running sync, from the row that ``upload_row`` chose."""
    if row is None:
        return LibrarySyncState(page_id=scope.page.page_id, state="local")
    return sync.sync_state(PageSyncTarget.model_validate(row.destination), scope, row)


def status(*, db_uri: str, owner: str, page_id: str) -> LibrarySyncState:
    with read_transaction(db_uri=db_uri) as db:
        scope = sync.page_scope(db=db, owner=owner, page_id=page_id)
        row = upload_row(sync.page_rows(db, scope.page.page_id))
        if row is None or not row.enabled:
            return _ended(scope, row)
        target = PageSyncTarget.model_validate(row.destination)
        try:
            sync.check_target(db, target)
        except LinearRefusal as error:
            # An unsettled conflict stays in the state, so Stop still asks about it.
            state = sync.sync_state(target, scope, row)
            state.state, state.error, state.error_image = "unavailable", sync.sync_error_code(error), None
            return state
        return sync.sync_state(target, scope, row)


def _earlier_document(*, provider: LibraryDocumentProvider, target: PageSyncTarget,
                      document_id: str) -> Literal["there", "absent", "gone"]:
    """What Linear has of the document an earlier approval reserved. One deleted or moved away is ``gone``."""
    try:
        document = provider.read_document(issue_id=target.id, document_id=document_id)
    except LinearRefusal as error:
        if sync.sync_error_code(error) != "document_unavailable":
            raise
        return "gone"
    return "absent" if document is None else "there"


def confirm(*, db_uri: str, owner: str, page_id: str, shown: UploadPreview) -> LibrarySyncState:
    """Commit the approval. The worker sends the page, so a slow upload never holds the person's window."""
    with library_linear_lock(page_id=shown.page_id):
        current = preview(db_uri=db_uri, owner=owner, page_id=page_id,
                          choice=TargetChoice(kind=shown.destination.kind, ref=shown.destination.ref))
        if current.destination != shown.destination:
            raise LinearRefusal("destination_changed")
        if current != shown:
            raise LinearRefusal("preview_changed")
        target = current.destination
        with sync.current_destination(db_uri=db_uri, target=target) as provider:
            with read_transaction(db_uri=db_uri) as db:
                earlier = db.get(FindingsSyncRow, (target.page_id, target.id))
                stopped_id = earlier.document_id if earlier is not None and not earlier.enabled else None
            found = (_earlier_document(provider=provider, target=target, document_id=stopped_id)
                     if stopped_id is not None else "absent")
            with write_transaction(db_uri=db_uri) as db:
                scope = sync.check_target(db, target)
                if scope.page.head_version != shown.version or scope.page.title != shown.title:
                    raise LinearRefusal("preview_changed")
                row = sync.enabled_row(db, target.page_id)
                if row is not None:
                    if not sync.is_approved(row, target):
                        raise LinearRefusal("already_linked")
                    return sync.sync_state(target, scope, row)
                for refused in filter(is_refused, sync.page_rows(db, target.page_id)):
                    refused.last_error = None
                    db.add(refused)
                unanswered: list[int] = []
                row = db.get(FindingsSyncRow, (target.page_id, target.id))
                if row is None:
                    row = FindingsSyncRow(page_id=target.page_id, issue_id=target.id, document_id=str(uuid4()),
                                          destination=target.model_dump())
                elif found == "gone" or (found == "absent" and row.common_version is not None):
                    _start_over(row)
                elif row.common_version is None:
                    # A rollback of the upload's migration drops the approval and keeps the row.
                    if row.first_upload is not None:
                        unanswered = ApprovedUpload.model_validate(row.first_upload).unanswered
                    if found == "absent":
                        # Nothing arrived, so this approval's version goes first, under the id already reserved.
                        unanswered = [*unanswered, *([row.pending_version] if row.pending_version else [])]
                        row.pending_version = None
                if PageSyncTarget.model_validate(row.destination).workspace_id != target.workspace_id:
                    row.image_receipts = row.sent_images = None
                row.destination = target.model_dump()
                row.first_upload = ApprovedUpload(version=shown.version, title=shown.title,
                                                  digest=shown.image_digest, unanswered=unanswered,
                                                  approved_at=datetime.now(UTC)).model_dump(mode="json")
                # The person approved the page as it shows now, so an earlier conflict's offer is over.
                row.conflict_version = row.conflict_base_version = None
                row.enabled = True
                row.last_error = None
                db.add(row)
                state = sync.sync_state(target, scope, row)
            # After the commit, so a list that reads again on this event finds the approval.
            notifier_for(db_uri=db_uri).publish_state_change()
            return state


def _start_over(row: FindingsSyncRow) -> None:
    """Reserve a new document in place of one that Linear no longer has."""
    row.document_id = str(uuid4())
    row.document_url = row.remote_digest = row.last_synced_at = None
    row.common_version = row.pending_version = None
    row.image_receipts = row.sent_images = None


def stop(*, db_uri: str, owner: str, page_id: str) -> LibrarySyncState:
    """End the page's sync and keep both copies. This takes no page lock, so it also stops a transfer that is running:
    each write to Linear checks the approval first."""
    with write_transaction(db_uri=db_uri) as db:
        scope = sync.page_scope(db=db, owner=owner, page_id=page_id)
        rows = sync.page_rows(db, scope.page.page_id)
        ending = [row for row in rows if row.enabled or is_refused(row)]
        for row in ending:
            row.enabled = False
            row.last_error = None
            db.add(row)
        state = _ended(scope, upload_row(rows))
    if ending:
        notifier_for(db_uri=db_uri).publish_state_change()
    return state


def resolve(*, db_uri: str, owner: str, page_id: str, shown: PageSyncTarget, action: str,
            common_version: int, conflict_version: int) -> LibrarySyncState:
    with library_linear_lock(page_id=shown.page_id):
        with read_transaction(db_uri=db_uri) as db:
            page = sync.page_scope(db=db, owner=owner, page_id=page_id).page
            if (page.page_id, owner) != (shown.page_id, shown.owner_user_id):
                raise LinearRefusal("destination_changed")
            sync.granted(db, shown)
        with sync.current_destination(db_uri=db_uri, target=shown) as provider:
            return sync.settle_conflict(db_uri=db_uri, target=shown, provider=provider, local_version=conflict_version,
                                        common_version=common_version, apply=action == "apply")
