"""A signed-in person's selection and approval of a Library page's Linear destination."""

from uuid import uuid4

from cowork.factory import findings_sync as sync
from cowork.factory import library
from cowork.factory.library_linear_contracts import LibrarySyncState, PageSyncTarget, PageTargets, TargetChoice, UploadPreview
from cowork.factory.library_linear_images import prepare_images
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.models import FindingsSyncRow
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
                                 image_count=files.image_count, image_names=files.paths, image_digest=files.digest)


def status(*, db_uri: str, owner: str, page_id: str) -> LibrarySyncState:
    with read_transaction(db_uri=db_uri) as db:
        scope = sync.page_scope(db=db, owner=owner, page_id=page_id)
        row = sync._enabled(db, scope.page.page_id)
        if row is None:
            return LibrarySyncState(page_id=scope.page.page_id, state="local")
        target = PageSyncTarget.model_validate(row.destination)
        try:
            sync._check(db, target)
        except LinearRefusal as error:
            return LibrarySyncState(page_id=scope.page.page_id, state="unavailable", error=sync.sync_error_code(error),
                                    destination=target, document_url=row.document_url)
        return sync._state(target, scope, row)


def confirm(*, db_uri: str, owner: str, page_id: str, shown: UploadPreview) -> LibrarySyncState:
    with library_linear_lock(page_id=shown.page_id):
        current = preview(db_uri=db_uri, owner=owner, page_id=page_id,
                          choice=TargetChoice(kind=shown.destination.kind, ref=shown.destination.ref))
        if current.destination != shown.destination:
            raise LinearRefusal("destination_changed")
        if current != shown:
            raise LinearRefusal("preview_changed")
        target = current.destination
        with sync._current_destination(db_uri=db_uri, target=target) as provider:
            with write_transaction(db_uri=db_uri) as db:
                scope = sync._check(db, target)
                if scope.page.head_version != shown.version or scope.page.title != shown.title:
                    raise LinearRefusal("preview_changed")
                row = sync._enabled(db, target.page_id)
                if row is not None:
                    if row.destination != target.model_dump():
                        raise LinearRefusal("already_linked")
                    return sync._state(target, scope, row)
                row = db.get(FindingsSyncRow, (target.page_id, target.id))
                if row is None:
                    row = FindingsSyncRow(page_id=target.page_id, issue_id=target.id, document_id=str(uuid4()),
                                          destination=target.model_dump())
                elif row.destination != target.model_dump():
                    # Never reuse receipts obtained under a different account or in another workspace.
                    raise LinearRefusal("destination_changed")
                row.first_upload = {"version": shown.version, "title": shown.title, "digest": shown.image_digest}
                row.enabled = True
                row.last_error = None
                db.add(row)
            sync._run(db_uri, target, provider)
    result = status(db_uri=db_uri, owner=owner, page_id=page_id)
    if result.state == "local":
        raise LinearRefusal("preview_changed")
    return result


def resolve(*, db_uri: str, owner: str, page_id: str, shown: PageSyncTarget, action: str,
            common_version: int, conflict_version: int) -> LibrarySyncState:
    with library_linear_lock(page_id=shown.page_id):
        with read_transaction(db_uri=db_uri) as db:
            page = sync.page_scope(db=db, owner=owner, page_id=page_id).page
            if (page.page_id, owner) != (shown.page_id, shown.owner_user_id):
                raise LinearRefusal("destination_changed")
            sync._granted(db, shown)
        with sync._current_destination(db_uri=db_uri, target=shown) as provider:
            return sync.settle_conflict(db_uri=db_uri, target=shown, provider=provider, local_version=conflict_version,
                                        common_version=common_version, apply=action == "apply")
