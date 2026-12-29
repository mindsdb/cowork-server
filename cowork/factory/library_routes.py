"""Library pages and read state in the desktop owner's active store, and the user's source pages."""

from contextlib import contextmanager
from functools import partial
from io import BytesIO
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from cowork import app_secret
from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, tenant_scope_required
from cowork.db.units import busy_retry_seconds, run_to_completion
from cowork.factory.contract import (
    FACTORY_SIGNED_IN_HEADER,
    LIBRARY_FOLDER_LEVEL_MAX,
    LIBRARY_FOLDER_LEVEL_PART,
    LIBRARY_MAX_FILE_BYTES,
    FirstReadRefusal,
    PastedImageRefusal,
    SaveRefusal,
)
from cowork.factory.environment import factory_owner_user_id, require_signed_in_owner
from cowork.factory.library import (
    LibraryError,
    delete_archived,
    get_page_version,
    get_window_page,
    list_page_versions,
    list_pages,
    page_key,
    restore_page_file,
    restore_page_version,
    restore_trashed_page,
    save_page_version,
    set_page_read_state,
    trash_page,
)
from cowork.factory.library_action_contracts import LibraryActionRequest, LibraryActionResult, LibraryUndoRequest
from cowork.factory.library_actions import apply_action, undo_action
from cowork.factory.library_contracts import (
    FolderLevel,
    ListedFileKind,
    PageDetail,
    PageKind,
    PageListItem,
    PageSummary,
    PageVersionDetail,
    PageVersionList,
    PageWriteResult,
    SourcePageCreate,
)
from cowork.factory.library_files import (
    PAGE_IMAGE_HEADERS,
    PastedImage,
    ProjectImage,
    read_page_image,
    store_pasted_image,
    store_project_image,
)
from cowork.factory.library_folder_tree import read_folder_level
from cowork.factory.library_intake import attachment_available, create_attachment_page, create_source_page
from cowork.factory.library_watcher import WatcherStopStatus, watcher_status
from cowork.factory.tray import page_writer_context
from cowork.factory.tray_contracts import TrayWriterContext
from cowork.services.content_safety import MAX_FILE_BYTES, ContentSafetySettings, check_file_bytes

#: The Library's pages, by page id.
pages_router = APIRouter(prefix="/library/pages")
#: The Library's project folders, for a surface with no page yet. The project is read in the desktop's active
#: store (``local_project_in_transaction``), so a deployment that scopes requests to tenants has none.
projects_router = APIRouter(prefix="/library/projects", dependencies=[Depends(require_single_user)])
#: One level of a project's own Library folder, which the Library list's folder group reads as each folder opens.
#: Outside ``/library/pages``, whose ``/{page_id}`` would take it.
folder_tree_router = APIRouter(prefix="/library/folder-tree")


class PageList(BaseModel):
    pages: list[PageListItem]
    watcher_stopped: WatcherStopStatus | None = None


class WindowPageDetail(PageDetail):
    writer_context: TrayWriterContext | None = None
    watcher_stopped: WatcherStopStatus | None = None


class PageOpened(BaseModel):
    """The version the window displayed: 0 for an image, whose page has none."""

    version: int = Field(ge=0, strict=True)


class PageSave(BaseModel):
    """The text the user saved in the window's editor, with the version the
    editor started from, an optional one-line summary, and the id the window
    gave the save, which it sends again with the same save when it got no
    answer."""

    base_version: int = Field(ge=1, strict=True)
    body_markdown: str
    summary: PageSummary = None
    save_id: UUID


class PageRestore(BaseModel):
    """The head the window showed when the user chose Restore, and the id the
    window gave the restore, which it sends again with the same restore when
    it got no answer."""

    base_version: int = Field(ge=1, strict=True)
    restore_id: UUID


class FileRestore(BaseModel):
    """Restore file's request. ``confirmed`` is true only when the user
    answered the window's ask to replace a file Cowork can't keep as a
    version. No body means not confirmed."""

    confirmed: bool = Field(default=False, strict=True)


class ArchivedPageDelete(BaseModel):
    """Delete for good's request. ``keep_file`` is what the window's Delete
    dialog said about the page's file: true when it said the file stays in
    the folder (``PageListItem.delete_keeps_file``)."""

    model_config = ConfigDict(extra="forbid")

    keep_file: bool = Field(strict=True)


def library_owner() -> str:
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return owner


def refuse_without_handoff(request: Request) -> None:
    """Refuse a window-only route outside a desktop launch, where WindowProof
    has no handoff to validate."""
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)


@contextmanager
def _page_or_404():
    try:
        yield
    except LibraryError as error:
        if error.code == "not_found":
            raise HTTPException(status_code=404, detail="not_found") from None
        raise


@pages_router.get("", response_model=PageList, response_model_exclude_unset=True)
def read_library_pages(
    project_id: str | None = None, work_item_id: str | None = None, writer_session_id: str | None = None,
    q: str = "", kind: Annotated[list[PageKind] | None, Query()] = None, unread_only: bool = False,
    include_trashed: bool = False, include_reminded: bool = False, folder_tree: bool = False, path: str | None = None,
) -> PageList:
    """The Library list. ``folder_tree`` leaves out the pages the list's
    folder group reads a level at a time (``read_library_folder_level``),
    and ``path`` answers only the project's page at that path, which needs
    ``project_id`` (422 ``project_required``). An image is in the list only
    while it is archived or reminded, or when ``kind`` or ``path`` asks for
    it."""
    db_uri = get_app_settings().database.uri
    owner = library_owner()
    try:
        pages = list_pages(
            db_uri=db_uri, owner_user_id=owner, project_id=project_id,
            work_item_id=work_item_id, writer_session_id=writer_session_id, q=q, kinds=kind or (),
            unread_only=unread_only, include_trashed=include_trashed, include_reminded=include_reminded,
            folder_tree=folder_tree, path=path,
        )
    except LibraryError as error:
        raise HTTPException(status_code=422, detail=error.code) from None
    stopped = watcher_status(db_uri=db_uri, owner=owner, project_id=project_id)
    return PageList(pages=pages, watcher_stopped=stopped) if stopped else PageList(pages=pages)


@folder_tree_router.get("", response_model=FolderLevel)
def read_library_folder_level(
    project_id: str, level: Annotated[str, Query(alias="dir")] = "",
    limit: Annotated[int, Query(ge=1, le=LIBRARY_FOLDER_LEVEL_MAX)] = LIBRARY_FOLDER_LEVEL_PART,
    after: str | None = None, kind: ListedFileKind = "source",
) -> FolderLevel:
    """One level of the project's own Library folder: ``dir`` is its path
    from the folder's root, ``""`` for the root, and ``after`` the ``next``
    of the part before of the same ``kind``. ``kind`` picks the notes or the
    images as the level's folders and files, and changes no count. A path
    with a leading or trailing ``/``, an empty part, or a ``.`` or ``..``
    part answers 422 ``invalid_dir``, and an ``after`` that no part answered
    422 ``invalid_cursor``."""
    owner = library_owner()
    try:
        return read_folder_level(
            db_uri=get_app_settings().database.uri, owner_user_id=owner, project_id=project_id, level=level,
            limit=limit, after=after, kind=kind,
        )
    except LibraryError as error:
        raise HTTPException(status_code=422, detail=error.code) from None


@contextmanager
def _action_errors():
    try:
        with _page_or_404():
            yield
    except LibraryError as error:
        status = {"request_conflict": 409, "action_expired": 410, "reminder_in_past": 422}.get(error.code)
        if status is None:
            raise
        raise HTTPException(status_code=status, detail=error.code) from None


@pages_router.post("/actions", dependencies=[Depends(require(WindowProof))])
def act_on_library_pages(request: Request, action: LibraryActionRequest) -> LibraryActionResult:
    refuse_without_handoff(request)
    with _action_errors():
        return apply_action(db_uri=get_app_settings().database.uri, owner=library_owner(), request=action)


@pages_router.post("/actions/{action_id}/undo", dependencies=[Depends(require(WindowProof))])
def undo_library_action(request: Request, action_id: UUID, undo: LibraryUndoRequest) -> LibraryActionResult:
    refuse_without_handoff(request)
    with _action_errors():
        return undo_action(
            db_uri=get_app_settings().database.uri, owner=library_owner(), project=undo.project_id, action_id=action_id,
        )


@pages_router.get("/{page_id}", response_model=WindowPageDetail)
def read_library_page(page_id: str, request: Request) -> WindowPageDetail:
    """The page as its file holds it. A page whose file its first read can't
    keep as version 1 answers 409 with the file's refusal and its details,
    and one whose first read the store refused answers as a save does: 503
    ``store_busy`` with Retry-After, or 507 ``disk_full``. An image answers
    version 0 with no text, whatever its file holds."""
    db_uri = get_app_settings().database.uri
    owner = library_owner()
    try:
        with _page_or_404():
            page = get_window_page(db_uri=db_uri, owner_user_id=owner, page_id=page_id)
    except LibraryError as error:
        status_code = _FIRST_READ_REFUSALS.get(error.code)
        if status_code is None:
            raise
        raise _refused(error=error, status_code=status_code) from None
    worker = getattr(request.app.state, "findings_sync_worker", None)
    if worker:
        worker.page_opened(owner=owner, page_id=page.page_id)
    stopped = watcher_status(db_uri=db_uri, owner=owner, project_id=page.project_id, page_id=page.page_id)
    context = page_writer_context(db_uri=db_uri, owner=owner, page_id=page.page_id) if page.writer_session_id else None
    return WindowPageDetail(**page.model_dump(), watcher_stopped=stopped, writer_context=context)


@pages_router.get("/{page_id}/versions/{version}", response_model=PageVersionDetail)
def read_library_page_version(page_id: str, version: int) -> PageVersionDetail:
    with _page_or_404():
        return get_page_version(
            db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_id, version=version,
        )


@pages_router.get("/{page_id}/versions", response_model=PageVersionList)
def read_library_page_versions(page_id: str) -> PageVersionList:
    with _page_or_404():
        return list_page_versions(
            db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_key(page_id),
        )


#: A page file a save or a restore won't replace: one the sidecar can't read, a link, or one it can't keep as a version.
_PAGE_FILE_CONFLICTS = frozenset({
    "page_file_unreadable", "page_file_link", "page_file_too_large", "page_file_not_text",
})

#: The status of each refusal a save from the editor or a restore answers with its code and details.
#: Any other refusal but ``not_found`` is 422.
_SAVE_REFUSALS: dict[SaveRefusal, int] = {
    **dict.fromkeys(_PAGE_FILE_CONFLICTS, 409), "page_file_read_only": 409, "user_story_signed": 409,
    "too_large": 413, "disk_full": 507, "store_busy": 503,
}

#: The status of each refusal the first read of a page with no version answers with its code and details: a file
#: it can't keep, no file there (``page_file_missing``), and a store that couldn't write the file's version 1.
_FIRST_READ_REFUSALS: dict[FirstReadRefusal, int] = {
    **dict.fromkeys(_PAGE_FILE_CONFLICTS, 409), "page_file_missing": 409, "disk_full": 507, "store_busy": 503,
}


def _refused(*, error: LibraryError, status_code: int) -> HTTPException:
    """The answer to a refusal: its status, code and details. A busy store also names the wait in Retry-After, as
    the server's busy-database answer does."""
    headers = {"Retry-After": str(busy_retry_seconds())} if error.code == "store_busy" else None
    return HTTPException(status_code=status_code, detail={"error": error.code, **error.details}, headers=headers)


@contextmanager
def _save_refusals():
    """Answer a refused save or restore: ``not_found`` with 404, a code in
    ``_SAVE_REFUSALS`` as ``_refused`` answers it, and any other with 422."""
    try:
        with _page_or_404():
            yield
    except LibraryError as error:
        status_code = _SAVE_REFUSALS.get(error.code)
        if status_code is None:
            raise HTTPException(status_code=422, detail=error.code) from None
        raise _refused(error=error, status_code=status_code) from None


@pages_router.post(
    "/{page_id}/versions", status_code=201, response_model=PageWriteResult,
    dependencies=[Depends(require(WindowProof))],
)
def save_library_page_version(request: Request, page_id: str, save: PageSave) -> PageWriteResult:
    # A save writes a version as the user, so it comes only from Cowork's window.
    refuse_without_handoff(request)
    with _save_refusals():
        return save_page_version(
            db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_key(page_id),
            base_version=save.base_version, markdown=save.body_markdown, summary=save.summary,
            save_id=str(save.save_id),
        )


@pages_router.post(
    "/{page_id}/versions/{version}/restore", status_code=201, dependencies=[Depends(require(WindowProof))],
)
def restore_library_page_version(request: Request, page_id: str, version: int, restore: PageRestore) -> PageWriteResult:
    # A restore saves a version as the user, so it comes only from Cowork's window.
    refuse_without_handoff(request)
    with _save_refusals():
        return restore_page_version(
            db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_key(page_id),
            version=version, base_version=restore.base_version, restore_id=str(restore.restore_id),
        )


@pages_router.delete("/{page_id}", status_code=204, dependencies=[Depends(require(WindowProof))])
def move_library_page_to_trash(request: Request, page_id: str) -> Response:
    # Archiving a page takes it out of every list and agent read, so only Cowork's window may.
    refuse_without_handoff(request)
    try:
        with _page_or_404():
            trash_page(db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_id)
    except LibraryError as error:
        raise HTTPException(status_code=409, detail={"error": error.code}) from None
    return Response(status_code=204)


@pages_router.post("/{page_id}/restore", status_code=204, dependencies=[Depends(require(WindowProof))])
def restore_library_page_from_trash(request: Request, page_id: str) -> Response:
    refuse_without_handoff(request)
    with _page_or_404():
        restore_trashed_page(db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_id)
    return Response(status_code=204)


@pages_router.post("/{page_id}/delete", status_code=204, dependencies=[Depends(require(WindowProof))])
def delete_archived_library_page(request: Request, page_id: str, delete: ArchivedPageDelete) -> Response:
    # Deleting an archived page removes the user's records for good, so only Cowork's window may.
    refuse_without_handoff(request)
    try:
        with _page_or_404():
            delete_archived(
                db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_id,
                keep_file=delete.keep_file,
            )
    except LibraryError as error:
        raise HTTPException(status_code=409, detail={"error": error.code}) from None
    return Response(status_code=204)


@pages_router.post("/{page_id}/file", status_code=204, dependencies=[Depends(require(WindowProof))])
def restore_library_page_file(request: Request, page_id: str, restore: FileRestore | None = None) -> Response:
    # Writes over the page's file for the user, so only Cowork's window may.
    refuse_without_handoff(request)
    try:
        with _page_or_404():
            restore_page_file(
                db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_id,
                confirmed=restore is not None and restore.confirmed,
            )
    except LibraryError as error:
        raise _refused(error=error, status_code=409) from None
    return Response(status_code=204)


def _mark_page(request: Request, page_id: str, opened_version: int | None) -> Response:
    refuse_without_handoff(request)
    with _page_or_404():
        set_page_read_state(
            db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_id,
            opened_version=opened_version,
        )
    return Response(status_code=204)


@pages_router.post("/{page_id}/read", dependencies=[Depends(require(WindowProof))], status_code=204)
def mark_page_read(request: Request, page_id: str, opened: PageOpened) -> Response:
    return _mark_page(request, page_id, opened.version)


@pages_router.post("/{page_id}/unread", dependencies=[Depends(require(WindowProof))], status_code=204)
def mark_page_unread(request: Request, page_id: str) -> Response:
    return _mark_page(request, page_id, None)


def signed_in_owner(
    request: Request, signed_in: str | None = Header(default=None, alias=FACTORY_SIGNED_IN_HEADER),
) -> str:
    refuse_without_handoff(request)
    # A deployment that scopes each request to a tenant holds no Factory owner, so it refuses as a signed-out window
    # does, whatever the header says.
    if tenant_scope_required():
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return require_signed_in_owner(request=request, signed_in=signed_in)


@contextmanager
def _intake_errors():
    try:
        yield
    except LibraryError as error:
        if error.code == "too_large":
            raise HTTPException(413, detail={"error": error.code, **error.details}) from None
        statuses = {
            "project_not_found": 404, "work_item_not_found": 404,
            "project_file_exists": 409, "request_conflict": 409, "attachment_unavailable": 503,
        }
        raise HTTPException(status_code=statuses.get(error.code, 422), detail=error.code) from None


@pages_router.post("", status_code=201, dependencies=[Depends(require(WindowProof))])
def add_source_page(page: SourcePageCreate, owner: Annotated[str, Depends(signed_in_owner)]) -> PageWriteResult:
    with _intake_errors():
        return create_source_page(db_uri=get_app_settings().database.uri, owner_user_id=owner, page=page)


class AttachmentAvailability(BaseModel):
    available: bool


@pages_router.get("/attachment/availability", dependencies=[Depends(require(WindowProof)), Depends(signed_in_owner)])
def read_attachment_availability(project_id: UUID, name: str) -> AttachmentAvailability:
    with _intake_errors():
        return AttachmentAvailability(available=attachment_available(
            db_uri=get_app_settings().database.uri, project_id=project_id, name=name,
        ))


@pages_router.post("/attachment", status_code=201, dependencies=[Depends(require(WindowProof))])
async def add_attachment(
    owner: Annotated[str, Depends(signed_in_owner)], request_id: Annotated[UUID, Form()],
    project_id: Annotated[str, Form()], title: Annotated[str, Form()], file: Annotated[UploadFile, File()],
    work_item_id: Annotated[str | None, Form()] = None,
) -> PageWriteResult:
    # Match project uploads: checks run on the exact bytes later handed to the writer.
    source = file.file
    if ContentSafetySettings().required:
        data = await file.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, "These files are too large for a safety check.")
        await check_file_bytes(data, content_type=file.content_type or "", purpose="input", scope=LOCAL_SCOPE)
        source = BytesIO(data)
    with _intake_errors():
        return await run_to_completion(run_in_threadpool(partial(
            create_attachment_page, db_uri=get_app_settings().database.uri, owner_user_id=owner,
            project_id=project_id, work_item_id=work_item_id, title=title, request_id=request_id,
            name=file.filename or "", source=source,
        )))


#: The status of each refusal a pasted image's store answers with its code and details.
_PASTED_IMAGE_REFUSALS: dict[PastedImageRefusal, int] = {
    "too_large": 413,
    "unsupported_image": 415,
    "images_folder_link": 409,
    "images_folder_not_a_folder": 409,
    "images_folder_read_only": 409,
    "images_folder_missing": 409,
    "disk_full": 507,
}


@contextmanager
def _pasted_image_errors():
    """Answer an image store's refusal with its status and details, and an unknown page or project with 404."""
    try:
        with _page_or_404():
            yield
    except LibraryError as error:
        status = _PASTED_IMAGE_REFUSALS.get(error.code)
        if status is None:
            raise
        raise HTTPException(status_code=status, detail={"error": error.code, **error.details}) from None


@pages_router.post("/{page_id}/images", status_code=201, dependencies=[Depends(require(WindowProof))])
async def add_pasted_image(request: Request, page_id: str, file: Annotated[UploadFile, File()]) -> PastedImage:
    """Store an image the user pasted into the page's editor, under ``images/``
    in the page's project Library folder. The sidecar names the file, and the
    upload's own file name is never read."""
    # Stores the user's paste, which the page's next version links as the
    # user's, so only Cowork's window may.
    refuse_without_handoff(request)
    owner = library_owner()
    # Reads at most one byte past the limit into memory. FastAPI has already
    # spooled the whole upload before this route runs.
    data = await file.read(LIBRARY_MAX_FILE_BYTES + 1)
    with _pasted_image_errors():
        return await run_to_completion(run_in_threadpool(partial(
            store_pasted_image, db_uri=get_app_settings().database.uri, owner_user_id=owner,
            page_id=page_key(page_id), data=data,
        )))


@projects_router.post("/{project_id}/images", status_code=201, dependencies=[Depends(require(WindowProof))])
async def add_project_image(request: Request, project_id: str, file: Annotated[UploadFile, File()]) -> ProjectImage:
    """Store an image the user pasted or dropped where no page exists yet, such
    as the Start box or an agent's terminal, under ``images/`` in the project's
    Library folder, and answer its absolute path beside the page route's answer.
    The sidecar names the file, and the upload's own file name is never read."""
    # Writes into the project's Library folder as the user's paste, so only Cowork's window may.
    refuse_without_handoff(request)
    # The desktop opens the active store for the signed-in account alone, so the owner holds every project there.
    # Without an owner, nothing is stored.
    library_owner()
    # Reads at most one byte past the limit into memory. FastAPI has already
    # spooled the whole upload before this route runs.
    data = await file.read(LIBRARY_MAX_FILE_BYTES + 1)
    with _pasted_image_errors():
        return await run_to_completion(run_in_threadpool(partial(
            store_project_image, db_uri=get_app_settings().database.uri, project_id=project_id, data=data,
        )))


@pages_router.get("/{page_id}/files/{path:path}")
def read_library_page_file(page_id: str, path: str) -> Response:
    """An image file the page names, by its path in the page's project Library folder, or an image's own file, by
    the image's own path. An image's own file over ``LIBRARY_MAX_FILE_BYTES`` answers 413, as any file does, and one
    whose bytes are no PNG, JPEG, GIF or WebP 415 ``unsupported_image``."""
    try:
        with _page_or_404():
            image = read_page_image(
                db_uri=get_app_settings().database.uri, owner_user_id=library_owner(), page_id=page_key(page_id), path=path,
            )
    except LibraryError as error:
        if error.code in ("too_large", "unsupported_image"):
            raise _refused(error=error, status_code=_PASTED_IMAGE_REFUSALS[error.code]) from None
        raise
    return Response(content=image.data, media_type=image.media_type, headers=PAGE_IMAGE_HEADERS)


#: Every Library page and project route, which the Factory router mounts.
router = APIRouter()
router.include_router(pages_router)
router.include_router(folder_tree_router)
router.include_router(projects_router)
