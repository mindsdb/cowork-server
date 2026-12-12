"""Commit one user submission once, including its optional file and the verified file identity."""

import hashlib
import json
import logging
from datetime import UTC, datetime
import os
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

from sqlmodel import Session, col, select

from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, tenant_scope_required
from cowork.factory.attachment_files import (
    directory_identity, entry_stat, project_directory, publish_attachment, remove_stage, stage_upload, valid_attachment_name,
)
from cowork.factory.library import LibraryError, _new_page, _save_version, page_key, publish_pending_page
from cowork.factory.library_contracts import (
    LibraryAttachment, PageActor, PageWriteResult, SourcePageCreate, SourceProjectFile, SourceText, SourceThread,
)
from cowork.factory.models import FactoryWorkItemRow, LibrarySourceRequestRow
from cowork.factory.notifier import notifier_for
from cowork.factory.source_page_body import SourceBodyTooLarge, SourceTitleInvalid, build_source_markdown, normalize_source_title
from cowork.factory.source_text import SourceThreadEmpty
from cowork.factory.work_item_contracts import canonical_work_item_id
from cowork.factory.write_path import read_transaction, startup_sessions, write_transaction
from cowork.models.project import Project
from cowork.services.projects import ProjectNotFoundError, ProjectService

logger = logging.getLogger(__name__)


def _body(*, title: str, source: SourceText | SourceThread | SourceProjectFile) -> tuple[str, bytes]:
    try:
        title = normalize_source_title(title=title)
        return title, build_source_markdown(title=title, source=source).encode("utf-8")
    except SourceTitleInvalid as error:
        raise LibraryError("invalid_title") from error
    except SourceThreadEmpty as error:
        raise LibraryError("empty_thread") from error
    except SourceBodyTooLarge as error:
        raise LibraryError("too_large", size=error.size, limit=error.limit) from error
    except (UnicodeError, ValueError) as error:
        raise LibraryError("invalid_argument") from error


def _intent(
    *, owner: str, request_id: UUID, project_id: str, work_item_id: str | None, title: str,
    source_type: str, body: bytes, file_name: str | None = None, file_sha256: str | None = None,
) -> LibrarySourceRequestRow:
    try:
        project_id = str(UUID(project_id))
    except ValueError:
        raise LibraryError("project_not_found") from None
    context = [project_id, work_item_id, title, source_type, hashlib.sha256(body).hexdigest(), file_name, file_sha256]
    return LibrarySourceRequestRow(
        owner_user_id=owner, request_id=str(request_id), project_id=project_id, work_item_id=work_item_id,
        title=title, file_name=file_name, file_sha256=file_sha256,
        fingerprint=hashlib.sha256(json.dumps(context, separators=(",", ":")).encode()).hexdigest(),
    )


def _existing(*, session: Session, intent: LibrarySourceRequestRow) -> LibrarySourceRequestRow | None:
    row = session.get(LibrarySourceRequestRow, (intent.owner_user_id, intent.request_id))
    if row is not None and row.fingerprint != intent.fingerprint:
        raise LibraryError("request_conflict")
    return row


def _selected_project(*, session: Session, project_id: UUID) -> Project:
    # Factory runs in the active account's desktop store only.
    if tenant_scope_required():
        raise LibraryError("project_not_found")
    try:
        return ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project_id)
    except ProjectNotFoundError:
        raise LibraryError("project_not_found") from None


def attachment_available(*, db_uri: str, project_id: UUID, name: str) -> bool:
    name = valid_attachment_name(name=name)
    with read_transaction(db_uri=db_uri) as session:
        project = _selected_project(session=session, project_id=project_id)
        # valid_attachment_name already holds the name to one bare child. CodeQL
        # counts only a normalized prefix check as a path guard, and Snyk only a
        # returned ``basename``. ``normpath`` keeps a trailing dot, which
        # Windows' ``abspath`` would strip.
        folder = os.path.normpath(project.path)
        entry = os.path.normpath(os.path.join(folder, name))
        if not entry.startswith(folder + os.sep):
            raise LibraryError("invalid_attachment_name")
        with project_directory(path=Path(project.path)) as root:
            return entry_stat(root=root, name=os.path.basename(entry)) is None


def _project(*, session: Session, intent: LibrarySourceRequestRow) -> Project:
    project = _selected_project(session=session, project_id=UUID(intent.project_id))
    if intent.work_item_id is not None:
        key = canonical_work_item_id(work_item_id=intent.work_item_id)
        item = session.get(FactoryWorkItemRow, key) if key is not None else None
        if item is None or item.owner_user_id != intent.owner_user_id or item.project_id != intent.project_id:
            raise LibraryError("work_item_not_found")
    if intent.file_name:
        ProjectService(ScopedSession(session, LOCAL_SCOPE)).ensure_dir_exists(project)
    return project


def _save(*, session: Session, intent: LibrarySourceRequestRow, body: bytes) -> None:
    at = datetime.now(UTC)
    page = _new_page(owner_user_id=intent.owner_user_id, project_id=intent.project_id, work_item_id=intent.work_item_id,
                     title=intent.title, kind="source", at=at)
    _save_version(session=session, page=page, body=body, actor=PageActor(kind="user", id=intent.owner_user_id),
                  base_version=None, at=at)
    intent.page_id = page.page_id
    session.add(intent)


def _result(*, db_uri: str, page_id: str, created: bool) -> PageWriteResult:
    publish_pending_page(db_uri=db_uri, page_id=page_key(page_id))
    if created:
        notifier_for(db_uri=db_uri).publish_state_change()
    return PageWriteResult(page_id=page_id, version=1, concurrent_with=None)


def create_source_page(*, db_uri: str, owner_user_id: str, page: SourcePageCreate) -> PageWriteResult:
    title, body = _body(title=page.title, source=page.source)
    intent = _intent(owner=owner_user_id, request_id=page.request_id, project_id=page.project_id,
                     work_item_id=page.work_item_id, title=title, source_type=page.source.type, body=body)
    with write_transaction(db_uri=db_uri) as session:
        existing = _existing(session=session, intent=intent)
        if existing is None:
            _project(session=session, intent=intent)
            _save(session=session, intent=intent, body=body)
            page_id = intent.page_id
        else:
            page_id = existing.page_id
    assert page_id is not None
    return _result(db_uri=db_uri, page_id=page_id, created=existing is None)


def _reserve_attachment(*, db_uri: str, intent: LibrarySourceRequestRow) -> None:
    with write_transaction(db_uri=db_uri) as session:
        if _existing(session=session, intent=intent) is not None:
            return
        project = _project(session=session, intent=intent)
        with project_directory(path=Path(project.path)) as root:
            assert intent.file_name is not None
            if entry_stat(root=root, name=intent.file_name) is not None:
                raise LibraryError("project_file_exists")
            intent.directory_path = project.path
            intent.directory_device, intent.directory_inode = directory_identity(root=root)
        # Commit the scratch name before writing anything into the user's project.
        intent.stage_name = f".cowork-library-{uuid4().hex}.tmp"
        session.add(intent)


def _finish_attachment(
    *, db_uri: str, key: tuple[str, str], source: BinaryIO | None,
) -> PageWriteResult | None:
    # The staged inode is durable before the final name appears, so recovery
    # can identify our file even after a crash between its publish and the page commit.
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(LibrarySourceRequestRow, key)
        if row is None:
            return None
        if row.attachment is None:
            project = _project(session=session, intent=row)
            with project_directory(path=Path(project.path)) as root:
                if directory_identity(root=root) != (row.directory_device, row.directory_inode):
                    raise LibraryError("attachment_unavailable")
                assert row.stage_name and row.file_name and row.file_sha256
                if source is None:
                    # Nothing was published yet. Drop an interrupted copy; the
                    # same request can send its original bytes again.
                    remove_stage(root=root, name=row.stage_name)
                    session.delete(row)
                    return None
                if entry_stat(root=root, name=row.file_name) is not None:
                    raise LibraryError("project_file_exists")
                attachment = stage_upload(root=root, stage=row.stage_name, name=row.file_name, digest=row.file_sha256, source=source)
                row.attachment = attachment.model_dump()

    with write_transaction(db_uri=db_uri) as session:
        row = session.get(LibrarySourceRequestRow, key)
        if row is None:
            return None
        created = row.page_id is None
        if created:
            assert row.file_name and row.stage_name and row.attachment
            project = _project(session=session, intent=row)
            with project_directory(path=Path(project.path)) as root:
                if directory_identity(root=root) != (row.directory_device, row.directory_inode):
                    raise LibraryError("attachment_unavailable")
                _, body = _body(title=row.title, source=SourceProjectFile(type="project_file", name=row.file_name))
                publish_attachment(root=root, stage=row.stage_name, attachment=LibraryAttachment.model_validate(row.attachment))
                _save(session=session, intent=row, body=body)
        page_id = row.page_id
    assert page_id is not None
    # Cleanup is post-commit. An unavailable directory leaves a tracked stage
    # for a later retry and must not hide a successful submission.
    try:
        _drop_stage(db_uri=db_uri, key=key)
    except LibraryError as error:
        logger.warning("Library attachment cleanup deferred", extra={"reason": error.code, "page_id": page_id})
    return _result(db_uri=db_uri, page_id=page_id, created=created)


def _drop_stage(*, db_uri: str, key: tuple[str, str], conflicted: bool = False) -> None:
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(LibrarySourceRequestRow, key)
        if row is None or row.stage_name is None:
            return
        try:
            project_path = _selected_project(session=session, project_id=UUID(row.project_id)).path
        except LibraryError as error:
            if error.code != "project_not_found" or not row.directory_path:
                raise
            # Use the recorded path only for scratch cleanup after a project
            # deletion. The directory identity still has to match.
            project_path = row.directory_path
        path = Path(project_path)
        if path.exists():
            with project_directory(path=path) as root:
                if directory_identity(root=root) != (row.directory_device, row.directory_inode):
                    raise LibraryError("attachment_unavailable")
                remove_stage(root=root, name=row.stage_name)
        if conflicted and row.page_id is None:
            session.delete(row)
        else:
            row.stage_name = None


def _resume(*, db_uri: str, key: tuple[str, str], source: BinaryIO | None) -> PageWriteResult | None:
    try:
        return _finish_attachment(db_uri=db_uri, key=key, source=source)
    except LibraryError as error:
        if error.code in {"project_file_exists", "project_not_found", "work_item_not_found"}:
            _drop_stage(db_uri=db_uri, key=key, conflicted=True)
        raise


def create_attachment_page(
    *, db_uri: str, owner_user_id: str, request_id: UUID, project_id: str, work_item_id: str | None,
    title: str, name: str, source: BinaryIO,
) -> PageWriteResult:
    name = valid_attachment_name(name=name)
    title, body = _body(title=title, source=SourceProjectFile(type="project_file", name=name))
    digest = hashlib.file_digest(source, "sha256").hexdigest()
    intent = _intent(owner=owner_user_id, request_id=request_id, project_id=project_id, work_item_id=work_item_id,
                     title=title, source_type="project_file", body=body, file_name=name, file_sha256=digest)
    _reserve_attachment(db_uri=db_uri, intent=intent)
    result = _resume(db_uri=db_uri, key=(owner_user_id, str(request_id)), source=source)
    if result is None:
        raise LibraryError("attachment_unavailable")
    return result


def recover_source_attachments(*, db_uri: str) -> None:
    with startup_sessions(db_uri=db_uri) as (reader, _):
        with reader.begin():
            pending = reader.exec(select(LibrarySourceRequestRow.owner_user_id, LibrarySourceRequestRow.request_id)
                                  .where(col(LibrarySourceRequestRow.stage_name).is_not(None))).all()
    for owner, request_id in pending:
        try:
            _resume(db_uri=db_uri, key=(owner, request_id), source=None)
        except LibraryError as error:
            logger.warning("Library attachment recovery deferred", extra={"reason": error.code, "request_id": request_id})
