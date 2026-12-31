"""Authenticated artifact draft editing, revisions, review access and repair routes."""
from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
import stat
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NamedTuple
from urllib.parse import quote
from uuid import UUID

import anyio
from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, StrictBool, model_validator
from starlette.background import BackgroundTask
from anton.core.artifacts.internal_files import NON_CONTENT_NAMES

from cowork.api.v1.artifact_preview import comment_layer_version, wants_download
from cowork.api.v1.content_disposition import attachment_disposition
from cowork.api.v1.pinned_response import PinnedStreamingResponse
from cowork.common.paths import (
    dir_lstat,
    open_pinned_child,
    read_bounded,
)
from cowork.api.v1.artifact_scope import (
    ResolvedArtifact,
    review_artifact_and_read,
    review_artifact_for_request,
    shared_with_caller,
)
from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.common.settings.app_settings import default_draft_env_label, get_app_settings
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.units import FilesystemBusy, run_db, run_efs, run_on_unit_threads
from cowork.preview_host.listener import current_preview_listener, preview_url
from cowork.draft_host.token import DRAFT_TTL_SECONDS, issue_draft_token
from cowork.principal import Principal, caller_bearer, get_principal
from cowork.services.product_permissions import has_product_permission, require_product_permission
from cowork.services.artifact_permissions import (
    artifact_capabilities,
    require_artifact_owner,
    with_display_limits,
    with_export_formats,
)
from cowork.services import artifact_bundle
from cowork.services import artifact_files
from cowork.services import artifact_video
from cowork.services import pdf_viewer
from cowork.services.artifact_autopublish import (
    LIVE_PUBLISH_LOCK_TTL_S,
    LIVE_PUBLISH_TIMEOUT_S,
    acquire_live_publish_lock,
    job_budget_for,
    org_publish_context,
)
from cowork.services.preview_html import prepare_preview_html
from cowork.services.quick_edit import direct_edit_available, edits_in_place, quick_edit_available
from cowork.services.artifact_identity import opened_artifact_folder
from cowork.services.artifact_metadata import WIDGET_PUBLISH_REFUSAL, ArtifactMetadata, is_widget
from cowork.schemas.artifact_export import ExportRequest, ExportResult
from cowork.schemas.artifact_access import (
    ROLES_FIELD,
    ArtifactAccessRequest,
    ArtifactAccessView,
    ArtifactSharedAudienceView,
    access_refusal,
)
from cowork.schemas.base import CamelResponse
from cowork.services.sharing_contract import (
    EMAIL_PRINCIPAL_PREFIX,
    ORG_PRINCIPAL,
    AudienceField,
    SharedKind,
    ShareRole,
    audience_principals,
    checked_roles,
    team_principal,
    user_principal,
)
from cowork.services.artifact_export import (
    ExportRefusal,
    ExportRefused,
    ExportSource,
    export_primary_file,
    export_slot,
    metadata_is_deck,
    org_export_refused,
    primary_export_source,
)
from cowork.services.render_pdf_client import RenderPdfFailed
from cowork.services.artifact_revisions import (
    INLINE_PAGE_FILES,
    JOURNAL_DIRNAME,
    RepairAlreadyPending,
    RevisionConflict,
    RevisionValidationError,
    active_agent_repair,
    agent_repair_detail,
    cancel_agent_repair,
    create_agent_repair,
    current_source,
    current_workspace,
    finalize_agent_repair,
    is_document,
    list_revisions,
    release_repairs_for_comment,
    restore_revision,
    revision_content,
    revision_file,
    revision_page_path,
    revision_with_content,
    save_source,
)

if TYPE_CHECKING:
    from cowork.services.artifact_access import ArtifactRule

logger = logging.getLogger(__name__)

# AuthenticatedInOrgMode, declared explicitly: a ScopedSession already fails
# closed on its own (MissingTenantScopeError -> 401, cowork/db/scoped.py)
# whenever org mode has no org in scope. Declaring it too makes the
# requirement visible to a route walker instead of something only
# discoverable by reading scoped.py.
router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

ScopeDep = Annotated[TenantScope, Depends(get_tenant_scope)]

_DRAFT_RESPONSE_HEADERS = {
    "Cache-Control": "private, no-store",
    "X-Content-Type-Options": "nosniff",
}


def _cors_headers(cors: bool) -> dict[str, str]:
    return {"Access-Control-Allow-Origin": "*"} if cors else {}


def _pdf_headers(cors: bool) -> dict[str, str]:
    """For both answers of a PDF address: the bytes and the viewer page."""
    return {"Vary": "Sec-Fetch-Dest", **_cors_headers(cors)}


# The viewer's files change only with the server, so on the desktop /drafts
# route, whose addresses carry no credential, the browser may reuse them for
# every PDF of a page; after a server update it may use the old files for up
# to an hour. The draft host keeps no-store: its addresses carry the token.
_PDF_ASSET_CACHE_CONTROL = "private, max-age=3600"


def _pdf_asset_response(name: str, *, cors: bool) -> Response:
    """A file of the bundled PDF viewer, never one of the artifact."""
    found = pdf_viewer.asset(name)
    if found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact file not found")
    body, content_type = found
    headers = {**_DRAFT_RESPONSE_HEADERS, **_cors_headers(cors)}
    if cors:
        headers["Cache-Control"] = _PDF_ASSET_CACHE_CONTROL
    return Response(body, media_type=content_type, headers=headers)


def _pdf_viewer_page(rel_path: str, *, cors: bool) -> HTMLResponse:
    page = prepare_preview_html(pdf_viewer.viewer_page(rel_path, draft=True), comment_layer=None)
    return HTMLResponse(page, headers={**_DRAFT_RESPONSE_HEADERS, **_pdf_headers(cors)})


_LIVE_PUBLISH_TIMEOUT_S = LIVE_PUBLISH_TIMEOUT_S
_LIVE_PUBLISH_LOCK_TTL_S = LIVE_PUBLISH_LOCK_TTL_S
# The stats tracking toggle waits only briefly for an in-flight publish:
# the full publish wait would freeze the switch for a minute.
_STATS_TRACKING_LOCK_TIMEOUT_S = 5.0
# Matched against the first path component of a draft request. The file
# walk refuses them there casefolded too, and the store-owned ones at any
# depth (`artifact_files.refuse_housekeeping`).
_PRIVATE_DRAFT_ENTRIES = NON_CONTENT_NAMES
#: The draft responses that keep today's headers: pages, which run as the
#: preview on the draft origin, and PDFs, which a sandboxed document could not
#: show in the browser's own viewer. Every other file gets
#: ``Content-Security-Policy: sandbox`` beside ``nosniff``.
_DRAFT_DOCUMENT_TYPES = frozenset({"text/html", pdf_viewer.PDF_TYPE})


def _artifact_folder_component(source, folder: Path) -> str:
    """Return the direct child of ``source.base`` selected by resolution, or 404.

    ``artifact_files.artifact_folder_name`` holds the rule: a folder whose
    parent is not the source's base is refused, so a grant for one resolved
    folder can't select a same-named folder under another source.
    """
    try:
        return artifact_files.artifact_folder_name(source=source, folder=folder)
    except artifact_files.ArtifactFileRefused as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact file not found",
        ) from exc


def _editable_source_selector(source, folder: Path, requested: str | None) -> str | None:
    """Translate a request-supplied source path into the folder's own spelling.

    ``None`` (or blank) leaves the choice to the service, which falls back to
    ``metadata.primary``. That is not a trusted value either: it is read
    from `metadata.json` inside the artifact folder, which is pod-writable on
    shared storage, so what makes the fallback safe is the inner gate's own
    containment, symlink and extension checks rather than where it came from.
    Anything else is the same kind of request-derived string
    ``open_pinned_draft_file`` refuses to
    hand to the filesystem: it is validated into single components, each one
    is matched against a ``dir_scandir`` pass on a pinned descriptor, and the
    path the revision service receives is joined from the ``DirEntry`` names
    the OS returned — never from the HTTP string. A symlink on any component
    is refused rather than resolved, which the inner gate does not do for an
    intermediate directory: it resolves those and only checks containment, so
    a link inside the folder pointing back into the folder was accepted.
    This leaves ``resolve_source``'s own resolve-then-read window exactly as
    it was, neither narrowed nor closed. That pair is untouched here, and
    closing it means reading from a descriptor rather than a path, in the
    service.
    ``resolve_source`` keeps its own containment and extension checks as the
    inner gate; this is the outer one, at the request boundary, and it is what
    keeps ``?path=`` out of ``pathlib`` in the service layer altogether.
    """
    if requested is None or not requested.strip():
        return None
    try:
        parts = artifact_files.relative_file_parts(requested.strip())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid artifact source path") from exc
    # Only the journal (any depth), like the inner gate: the private-listing
    # set is not rejected because `metadata.primary` or an explicit path may
    # legitimately name README.md or prd.md as the editable source.
    if JOURNAL_DIRNAME in parts:
        raise HTTPException(status_code=422, detail="Invalid artifact source path")
    folder_name = _artifact_folder_component(source, folder)
    disk_parts: list[str] = []
    try:
        with ExitStack() as resources:
            current = resources.enter_context(opened_artifact_folder(source, folder_name))
            for part in parts[:-1]:
                disk_name = artifact_files.existing_draft_entry_name(
                    current, part, native_case=True
                )
                current = open_pinned_child(current, disk_name)
                resources.callback(current.close)
                disk_parts.append(disk_name)
            try:
                disk_name = artifact_files.existing_draft_entry_name(
                    current, parts[-1], native_case=True
                )
            except FileNotFoundError:
                # An inline html-app's state.json or snapshot.json before its
                # first save (ENG-4684): the service answers a read 404, lets
                # a save create it, and refuses it for any other artifact type.
                if len(parts) != 1 or parts[0] not in INLINE_PAGE_FILES:
                    raise
                return parts[0]
            if not stat.S_ISREG(dir_lstat(current, disk_name).st_mode):
                raise OSError("draft source is not a regular file")
            disk_parts.append(disk_name)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact source not found",
        ) from exc
    return "/".join(disk_parts)


def _recorded_source_selector(source, folder: Path, metadata: ArtifactMetadata) -> str | None:
    """The folder's own spelling of the source `metadata` records.

    Without this the two routes disagree: the request path is translated to
    the disk spelling while an absent one leaves the service reporting
    `metadata.primary` verbatim, and the revision journal is keyed by
    whichever string arrived. A read under one spelling and a write under the
    other then answer 409 rather than the 404 a case-exact boundary gave.

    A primary that resolves to nothing yields ``None``, which leaves the
    service to answer for it exactly as it did before this indirection: it
    reads the same recorded value and refuses it. Note that is a refusal, not
    a fallback -- the service only picks a file itself when the primary is
    *empty*, and a set-but-absent one raises. Returning ``None`` here is
    therefore about not adding a second, earlier failure for the same cause,
    not about rescuing stale metadata.
    """
    recorded = metadata.primary
    if not recorded or not recorded.strip():
        return None
    try:
        return _editable_source_selector(source, folder, recorded)
    except HTTPException:
        return None


def _preview_html_from_fd(fd: int, *, comment_layer: int | None, pdf_assets: str | None = None) -> HTMLResponse | None:
    """Build the preview HTML from the already-authorized file descriptor."""
    payload = bytearray()
    try:
        while chunk := os.read(fd, 1 << 16):
            payload.extend(chunk)
        html = bytes(payload).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    finally:
        # A non-UTF8 document falls back to the ordinary byte stream, which
        # must start at byte zero. Regular files are seekable; if the descriptor
        # itself failed, the eventual stream will fail rather than reopen a path.
        try:
            os.lseek(fd, 0, os.SEEK_SET)
        except OSError:
            pass
    return HTMLResponse(
        prepare_preview_html(html, comment_layer=comment_layer, pdf_assets=pdf_assets), headers=_DRAFT_RESPONSE_HEADERS
    )


def _draft_stream(
    resources: ExitStack,
    fd: int,
    size: int,
    media_type: str,
    *,
    scope: TenantScope,
    extra_headers: dict[str, str] | None = None,
    offset: int = 0,
    status_code: int = 200,
):
    """Stream at most *size* bytes from the pinned descriptor and close every
    held handle, reading and closing on the file store's threads in *scope*
    (PinnedStreamingResponse).

    No ``Content-Length``: the agent may still be writing the file, and a
    length taken from ``fstat`` would then disagree with the bytes read, which
    the browser reports as ``ERR_CONTENT_LENGTH_MISMATCH`` (ENG-2950). Chunked
    transfer sends exactly what the descriptor yields. *size* (the ``fstat``
    size at authorization) still bounds the body, so a file that keeps growing
    cannot keep the response open.

    *offset* starts the read further in, for a byte range (``_video_range``).
    """
    from cowork.api.v1.pinned_response import MEDIA_HEAD_BYTES

    return PinnedStreamingResponse(
        _read_from(fd, offset, size),
        resources=resources,
        scope=scope,
        media_type=media_type,
        status_code=status_code,
        headers={**_DRAFT_RESPONSE_HEADERS, **(extra_headers or {})},
        head=partial(_read_head, fd, MEDIA_HEAD_BYTES),
    )


def _read_head(fd: int, size: int) -> bytes:
    """The file's own first *size* bytes, whatever range is served, leaving the
    descriptor's offset where it was. ``os.pread`` where there is one (not on
    Windows); else a seek there and back, which runs before the body's first
    read (PinnedStreamingResponse)."""
    if hasattr(os, "pread"):
        return os.pread(fd, size, 0)
    at = os.lseek(fd, 0, os.SEEK_CUR)
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        return os.read(fd, size)
    finally:
        os.lseek(fd, at, os.SEEK_SET)


def _read_from(fd: int, offset: int, size: int):
    """``read_bounded`` from *offset*; the seek runs with the first read, on
    the file store's threads."""
    if offset:
        os.lseek(fd, offset, os.SEEK_SET)
    yield from read_bounded(fd, size)


def _video_range(http_range: str, if_range: str, size: int) -> tuple[int, int] | None:
    """The one byte range ``(start, end)`` (end exclusive) a video request
    asks for, or None to send the whole file.

    The whole file goes out for no Range header, for an ``If-Range`` (a draft
    has no validator to compare it with) and for several ranges (a player asks
    for one). Parsed as Starlette's FileResponse parses it, which the API's
    other file routes answer with: a malformed header is a 400 and a range
    that starts past the end is a 416 naming the size.
    """
    from starlette.responses import FileResponse, MalformedRangeHeader, RangeNotSatisfiable

    if not http_range or if_range:
        return None
    try:
        ranges = FileResponse._parse_range_header(http_range, size)
    except MalformedRangeHeader as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.content) from exc
    except RangeNotSatisfiable as exc:
        raise HTTPException(
            status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
            detail="Requested range not satisfiable",
            headers={"Content-Range": f"bytes */{size}"},
        ) from exc
    return ranges[0] if len(ranges) == 1 else None


def _video_accepts_ranges(media_type: str) -> bool:
    """Ranges for a video or a sound stem served as one of RANGE_MEDIA_TYPES, content safety
    or not: every draft response carries ``nosniff`` (_DRAFT_RESPONSE_HEADERS),
    which PinnedStreamingResponse lets a video's 206 through on."""
    from cowork.api.v1.pinned_response import RANGE_MEDIA_TYPES

    return media_type in RANGE_MEDIA_TYPES


def _draft_selectors(project_ref: str, artifact_id: str) -> tuple[str, str]:
    """The project and artifact selectors a draft route resolves with.

    Parse before taking basename so a path ending in a valid UUID is rejected,
    never silently accepted. Keep the recognized sanitizer at this filesystem
    boundary; SAST does not model the UUID dependency or catalog lookup.
    """
    if project_ref == "local":
        project_selector = "local"
    else:
        try:
            project_selector = os.path.basename(str(UUID(project_ref)))
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid project",
            ) from exc
    try:
        artifact_selector = os.path.basename(UUID(artifact_id).hex)
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid artifact identity",
        ) from exc
    return project_selector, artifact_selector


def _draft_file_parts(rel_path: str, metadata: ArtifactMetadata) -> tuple[str, ...]:
    """Validate a draft file path against the artifact it is read from.

    Shared by the authenticated ``/drafts`` route, the draft-link route and the
    draft host (cowork/draft_host/app.py), so all three refuse the same paths:
    400 for a path that is not a plain relative one, 404 for the private
    entries and, in a full-stack artifact, anything outside its public subtree.
    """
    try:
        parts = artifact_files.relative_file_parts(rel_path)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid artifact path",
        ) from exc
    if parts[0] in _PRIVATE_DRAFT_ENTRIES:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact file not found")
    if (metadata.type or "").startswith("fullstack-"):
        try:
            primary_parts = artifact_files.relative_file_parts(metadata.primary or "static/index.html")
        except ValueError:
            primary_parts = ()
        public_parts = primary_parts[:-1]
        if not public_parts:
            # A full-stack artifact needs a distinct public subtree. Serving its
            # root would let a reviewer guess backend.py or credential-bearing
            # runtime files. The dedicated runtime can handle legacy root-level
            # apps; the private source preview must stay fail-closed.
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Artifact file not found",
            )
        if parts[:len(public_parts)] != public_parts:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Artifact file not found",
            )
    return parts


def _draft_file_response(
    artifact: ResolvedArtifact,
    rel_path: str,
    *,
    scope: TenantScope,
    comment_layer: int | None,
    download: bool = False,
    pdf_assets: str | None = None,
    cors: bool = False,
    dest: str = "",
    refuse_service_files: bool = False,
    http_range: str = "",
    if_range: str = "",
):
    """Check ``rel_path`` against the artifact the lookup found
    (``_draft_file_parts``), then open the draft file there and answer with it.

    Shared by the authenticated ``/drafts`` route and the draft host, which run
    it as their lookup's own read (``review_artifact_and_read``): the checks
    and the open share the lookup's file store call, and run only once the
    lookup authorized the caller. HTML goes out as the preview document unless
    ``download`` asks for the bytes; every other file, and HTML that is not
    UTF-8, streams from the pinned descriptor, read on the file store's
    threads in ``scope``.

    PDFs in sandboxed previews, only where ``pdf_assets`` (the viewer's
    address the shim gets in an HTML document) is set, that is on the draft
    host and the desktop ``/drafts`` route: ``_anton_pdf/<file>`` is the
    bundled pdf.js viewer (pdf_viewer/), and a navigation to a PDF (``dest``)
    gets the viewer page instead of the bytes. ``cors`` lets the desktop frame
    (opaque origin) read the viewer's files and the PDF.

    Videos (``.mp4``, ``.webm``, ENG-6072) answer ``http_range`` (the request's
    Range header) with ``206`` and ``Content-Range``, so a player seeks without
    downloading the whole file, and say ``Accept-Ranges: bytes``
    (``_video_range``). Every other file streams whole, as before.
    """
    viewer = pdf_assets is not None
    name = pdf_viewer.asset_name(rel_path) if viewer else None
    if name is not None:
        return _pdf_asset_response(name, cors=cors)
    parts = _draft_file_parts(rel_path, artifact.metadata)
    # The preview listener answers with ACAO *, so a page could read whatever
    # this serves; artifacts not served as a bundle skip draft_path_refused below.
    if refuse_service_files and artifact_bundle.served_path_refused(
        rel_path, (artifact.metadata.primary or "index.html").strip().replace("\\", "/")
    ):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact file not found")
    bundled = artifact_bundle.serves_as_bundle(artifact.metadata)
    # The path exactly as the framework decoded it (once), before any split:
    # a backslash, an empty or dot segment is refused here, not normalized.
    # The page itself always loads; a dot-file, anton's own files and a
    # secret-looking sibling never do; anything else off anton's rules only
    # while COWORK_MULTI_FILE_ARTIFACTS is on (ENG-5509).
    if bundled and artifact_bundle.draft_path_refused(artifact.metadata, rel_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact file not found")
    media_type = artifact_video.streamed_media_type(parts[-1]) or (
        artifact_bundle.media_type_for(parts[-1])
        if bundled
        else mimetypes.guess_type(parts[-1])[0] or "application/octet-stream"
    )
    try:
        resources, fd, file_stat = artifact_files.open_pinned_draft_file(
            artifact.source, artifact.folder, parts
        )
    except artifact_files.ArtifactFileRefused as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact file not found",
        ) from exc
    try:
        # The draft host serves top-level opens itself, sandboxed, and a popup
        # of the draft frame inherits the sandbox: a document gets the viewer too.
        if viewer and not download and pdf_viewer.wants_viewer_page(media_type, dest, document=True):
            resources.close()
            return _pdf_viewer_page("/".join(parts), cors=cors)
        if not download and media_type == "text/html":
            response = _preview_html_from_fd(fd, comment_layer=comment_layer, pdf_assets=pdf_assets)
            if response is not None:
                resources.close()
                return response
        extra = (
            {"Content-Disposition": attachment_disposition(parts[-1])}
            if download else {}
        )
        if viewer and media_type == pdf_viewer.PDF_TYPE:
            extra |= _pdf_headers(cors)
        if media_type not in _DRAFT_DOCUMENT_TYPES:
            # A file that isn't a page, opened on its own (an SVG, a script),
            # runs nothing on this origin (ENG-5509).
            extra["Content-Security-Policy"] = "sandbox"
        if artifact_video.is_streamed_media(parts[-1]) and _video_accepts_ranges(media_type):
            size = file_stat.st_size
            extra["Accept-Ranges"] = "bytes"
            byte_range = _video_range(http_range, if_range, size)
            if byte_range is not None:
                start, end = byte_range
                extra |= {"Content-Range": f"bytes {start}-{end - 1}/{size}", "Content-Length": str(end - start)}
                return _draft_stream(
                    resources, fd, end - start, media_type, scope=scope, extra_headers=extra,
                    offset=start, status_code=status.HTTP_206_PARTIAL_CONTENT,
                )
        return _draft_stream(resources, fd, file_stat.st_size, media_type, scope=scope, extra_headers=extra)
    except BaseException:
        resources.close()
        raise


async def _artifact_id_from_path(artifact_id: UUID) -> str:
    """The identity gate for every route in this file.

    Declaring the path parameter as a `UUID` makes FastAPI answer 422 before any
    handler body runs, so a request-supplied string never reaches the identity
    resolver, the revision journal or the filesystem. `resolve_artifact_folder`
    normalizes again and the index only ever yields folders it walked itself, so
    this is the outer of several gates rather than the only one — but it is the
    one that keeps unvalidated input out of the service layer entirely.

    Returns the canonical 32-hex spelling, which is what metadata carries and
    what the responses echo, so both the dashed and undashed URL forms resolve
    to one identity.
    """
    return artifact_id.hex


#: Path-validated artifact identity. Routes keep `{artifact_id}` in their path;
#: the dependency claims that parameter and hands the handler a canonical id.
ArtifactIdDep = Annotated[str, Depends(_artifact_id_from_path)]


def _not_found_detail(exc: FileNotFoundError) -> str:
    """A 404's detail. The service's own messages ("Revision not found") pass
    through; an OS error carries the server's path, so it answers as a missing
    artifact instead."""
    return "Artifact not found" if exc.filename is not None else str(exc)


class _SourceUpdateBody(BaseModel):
    content: str
    # Null only for the save that creates an inline page's state.json or
    # snapshot.json (ENG-4684); for a file that exists it answers 409 like a stale token.
    expectedRevisionId: str | None = Field(min_length=1, max_length=80)
    path: str | None = Field(default=None, max_length=1000)
    summary: str = Field(default="Edited artifact", max_length=240)


class _RenameBody(BaseModel):
    # Checked in the route so a refusal reads as one line, not a validation list.
    name: str = Field(max_length=4000)


class _RestoreBody(BaseModel):
    expectedRevisionId: str = Field(min_length=1, max_length=80)


class _AgentRepairAuthor(BaseModel):
    user_id: str | None = Field(default=None, max_length=100)
    email: str | None = Field(default=None, max_length=320)


class _AgentRepairThreadEntry(BaseModel):
    author: _AgentRepairAuthor | None = None
    text: str = Field(max_length=10_000)
    createdAt: str | None = Field(default=None, max_length=100)


class _AgentRepairBody(BaseModel):
    expectedRevisionId: str = Field(min_length=1, max_length=80)
    commentThreadId: str = Field(min_length=1, max_length=100)
    selector: str | None = Field(default=None, max_length=2000)
    thread: list[_AgentRepairThreadEntry] = Field(min_length=1, max_length=501)
    conversationId: UUID
    # Deliberately untyped. A typed model would answer 422 on the first odd
    # entry, which would fail the repair over a diagnostic — the opposite of
    # what diagnostics are for. create_agent_repair drops anything malformed.
    previewErrors: Any = None


class _RepairDecisionBody(BaseModel):
    status: Literal["accepted", "rejected"]
    # The head the user confirmed against. Rejecting restores over it, so a
    # head that moved between the confirm and this request must not be written.
    expectedHeadRevisionId: str | None = Field(default=None, max_length=80)


class _RepairCancelBody(BaseModel):
    # An older client posts `{}`, which must keep the queued-only behaviour.
    discardReady: bool = False


class _RepairReleaseBody(BaseModel):
    commentThreadId: str = Field(min_length=1, max_length=100)


async def _owner_workspace(scope: TenantScope, project_ref: str, artifact_id: str):
    """Resolve one scoped artifact and enforce its source-mutation boundary.

    Resolution goes through the review path so a reviewer the owner granted
    access to is refused with 403 rather than 404: they are looking at the
    draft, and "not found" would read as deleted. Anything without a grant is
    still invisible — `review_artifact_for_request` raises 404 there.
    """
    source, folder, metadata, _is_own = await review_artifact_for_request(
        scope, project_ref, artifact_id
    )
    capabilities = await run_db(
        lambda unit: require_artifact_owner(unit, source, folder.name), scope=scope
    )
    return source, folder, metadata, capabilities


async def _sync_live_artifact(
    scope: TenantScope, folder: Path, *, project_id: str | None = None
) -> bool | None:
    """Re-publish a live artifact after an editor write.

    ``None`` means the artifact is only a draft, ``True`` means its stable URL
    was updated, and ``False`` means the source was saved but publishing failed.
    A publish failure must not turn a committed source edit into a false save
    failure: retrying that request with the old revision token would only create
    a conflict. Org autopublish can retry on the next turn, while Desktop keeps
    the artifact's modified state visible for a manual retry.
    """
    from cowork.services.publish import (
        AccessModeChanged,
        DatasourceApprovalRequired,
        MarkdownRenderBusy,
        PageNotPublishable,
        PublishOwnedByOtherUser,
        PublishTooLarge,
        PublishUrlMissing,
        ShareOrgRequired,
        WebsiteRefused,
        desktop_publish_credential,
        publish_artifact,
        published_artifact_access,
    )
    from cowork.services.artifact_locks import refresh, release

    artifacts_base = folder.parent
    if not await _acquire_live_publish_lock(folder, scope):
        logger.warning("Could not synchronize live artifact %s: publish lock busy", folder)
        return False

    key = None
    publish_abandoned = False
    publish_started = False
    try:
        try:
            # In MindsHub mode who a restricted artifact is shared with is
            # read from MindsHub's rule by the publish itself, and a
            # failed read fails this sync rather than guessing.
            access = await run_efs(
                partial(
                    published_artifact_access,
                    folder,
                    artifacts_base=artifacts_base,
                    org_mode=scope.org_mode,
                ),
                scope=scope,
            )
        except FileNotFoundError:
            return None
        except Exception:
            logger.warning("Could not read live publish state for %s", folder, exc_info=True)
            return False

        if scope.org_mode:
            artifacts_base, publish_url, key = await run_on_unit_threads(partial(_owner_publish_context, scope, folder))
            api_key = await key.get()
            if not api_key:
                logger.warning("Could not synchronize live artifact %s: no publish key", folder)
                return False
        else:
            api_key, publish_url = await run_in_threadpool(desktop_publish_credential)

        publish_started = True
        try:
            await asyncio.wait_for(
                asyncio.to_thread(
                    publish_artifact,
                    folder,
                    artifacts_base=artifacts_base,
                    api_key=api_key,
                    publish_url=publish_url,
                    access=access,
                    scope=scope,
                    project_id=project_id,
                    job_budget_s=job_budget_for(_LIVE_PUBLISH_LOCK_TTL_S),
                    on_job_accepted=lambda _job: refresh(folder.parent, folder.name),
                ),
                timeout=_LIVE_PUBLISH_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            publish_abandoned = True
            logger.warning(
                "Could not synchronize live artifact %s: publish timed out", folder
            )
            return False
        return True
    except asyncio.CancelledError:
        publish_abandoned = publish_started
        raise
    except PublishOwnedByOtherUser:
        # Repeats on every save of this artifact, so no traceback.
        logger.warning("Could not synchronize live artifact %s: another account owns its report", folder)
        return False
    except PublishTooLarge:
        # Repeats on every save until the artifact shrinks, so no traceback.
        logger.warning("Could not synchronize live artifact %s: it is too large to publish", folder)
        return False
    except PublishUrlMissing:
        # A self-hosted server with no publisher: repeats on every save until one is set, so no traceback.
        logger.warning("Could not synchronize live artifact %s: no publish URL is set", folder)
        return False
    except PageNotPublishable:
        # Repeats on every save until the file changes, so no traceback.
        logger.warning(
            "Could not synchronize live artifact %s: its page can't be rendered", folder
        )
        return False
    except MarkdownRenderBusy:
        # Another conversion held the server's one slot; the next save tries again.
        logger.warning("Could not synchronize live artifact %s: another conversion runs", folder)
        return False
    except DatasourceApprovalRequired:
        # Repeats on every save until the person approves the app's new
        # connections in the publish dialog, so no traceback.
        logger.warning("Could not synchronize live artifact %s: new connections need approval", folder)
        return False
    except (AccessModeChanged, ShareOrgRequired, WebsiteRefused):
        # publish_artifact logged the refusal: a mode changed after the
        # owner's last save, or MindsHub refusing a share with everyone that
        # an entry from before the rule changed still asks for. It repeats on
        # every save until the owner saves the artifact's sharing again. A
        # website refusal was logged with its code; a refusal as not the
        # owner's is remembered for a while (cowork.services.publish._website_refusals).
        return False
    except Exception:
        logger.warning("Could not synchronize live artifact %s", folder, exc_info=True)
        return False
    finally:
        if not publish_abandoned:
            # Waits for a slot: a lock left behind would block the next publish.
            await run_efs(
                partial(release, folder.parent, folder.name), scope=scope, deadline=False
            )
        if key is not None and not publish_abandoned:
            await key.revoke()


async def _acquire_live_publish_lock(
    folder: Path, scope: TenantScope, *, timeout_s: float | None = None
) -> bool:
    return await acquire_live_publish_lock(
        folder, scope, timeout_s=_LIVE_PUBLISH_TIMEOUT_S if timeout_s is None else timeout_s
    )


async def _current_capabilities(
    scope: TenantScope, capabilities: dict, *, source_path: str | None = None, org_bearer: str = ""
) -> dict:
    """*capabilities* narrowed by the caller's current product permissions.

    ``canQuickEdit`` (ENG-4227): the viewer's chat bar is offered. It needs
    what an agent repair needs, plus the server setting and an anton with the
    quick editor (``quick_edit_available``), so it is false on a server whose
    anton predates it. ``quickEditDirect``: the bar can also edit directly,
    because a decisions model serves the caller's provider; without one the
    bar still shows and hands every message to the chat.

    ``source_path`` is the tracked source the viewer has open. A document the
    quick editor can't change itself (a PDF, or an OOXML package on an anton
    without ``OOXML_EDITS``, ``quick_edit.edits_in_place``) keeps the bar,
    as a shortcut into the chat, so ``quickEditDirect`` is false for it.
    """
    if not capabilities["canEdit"]:
        return {**capabilities, "canQuickEdit": False, "quickEditDirect": False, "canRename": False}
    can_edit = await has_product_permission(scope, "artifact.manage")
    can_execute = await has_product_permission(scope, "product.execute")
    can_address = capabilities["canAddressWithAgent"] and can_edit and can_execute
    current = {
        **capabilities,
        "canEdit": can_edit,
        "canRename": can_edit,
        "canAddressWithAgent": can_address,
        "canResolveComments": capabilities["canResolveComments"] and can_edit,
    }
    can_quick_edit = bool(can_address and quick_edit_available())
    current["canQuickEdit"] = can_quick_edit
    current["quickEditDirect"] = (
        can_quick_edit
        and edits_in_place(source_path)
        and await direct_edit_available(scope, org_bearer=org_bearer)
    )
    # The export route needs `artifact.manage` too, so it offers nothing here.
    if not can_edit and "exportFormats" in capabilities:
        current["exportFormats"] = []
    # A deck's PowerPoint and Google Slides run a turn in its task; printing
    # to PDF needs nothing beyond the preview.
    if not can_address and "deckExports" in capabilities:
        current["deckExports"] = [f for f in capabilities["deckExports"] if f == "pdf"]
    return current


def _selected_source(source, folder: Path, metadata: ArtifactMetadata, requested: str | None) -> str | None:
    """The source file a workspace read or write addresses: the request's own
    path when it names an editable file, else the one the folder records."""
    selected = _editable_source_selector(source, folder, requested)
    if selected is None:
        selected = _recorded_source_selector(source, folder, metadata)
    return selected


class _WorkspaceState(NamedTuple):
    """What the workspace GET reads from the folder."""

    # The source and its revision.
    result: dict
    # The agent repair in progress on that source, if any.
    repair: dict | None
    export_source: ExportSource


def _workspace_state(
    source,
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    requested: str | None,
    *,
    with_export: bool,
) -> _WorkspaceState:
    """What the workspace GET returns from the folder, in one file store hop:
    the source the request addresses and its revision, the repair in
    progress, and the export source."""
    selected = _selected_source(source, folder, metadata, requested)
    result = current_workspace(folder, metadata, artifact_id, selected)
    result = {**result, "publishedRevision": _published_revision(folder, metadata, result.get("path"))}
    repair = active_agent_repair(folder, result.get("path"))
    export_source = (
        primary_export_source(folder=folder, metadata=metadata)
        if with_export
        else ExportSource(source_name="", is_backend=False, is_deck=metadata_is_deck(metadata))
    )
    return _WorkspaceState(result, repair, export_source)


def _published_revision(folder: Path, metadata: ArtifactMetadata, rel_path: str | None) -> dict | None:
    """The revision of *rel_path* the live page shows (ENG-4595), for the
    viewer's "Review changes": None when unpublished or unknown. Never raises,
    so the workspace still loads without it."""
    from cowork.services.artifact_revisions import published_revision
    from cowork.services.artifacts import _rel_in_folder, load_published_map, published_page

    try:
        primary_rel = _rel_in_folder(folder, _artifact_primary(folder, metadata))
        page = published_page(folder, primary_rel, artifact_type=metadata.type)
        if page is None:
            return None
        entry = load_published_map(page.parent).get(page.name)
        return published_revision(folder, entry, rel_path)
    except Exception:
        logger.debug("Could not tell which revision is published", exc_info=True)
        return None


def _save_selected_source(
    source,
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    requested: str | None,
    *,
    content: str,
    expected_revision_id: str,
    actor_id: str | None,
    summary: str,
) -> dict:
    """A manual edit's file store work, in one hop: the source the request
    addresses, then the save."""
    return save_source(
        folder,
        metadata,
        artifact_id,
        content=content,
        expected_revision_id=expected_revision_id,
        rel_path=_selected_source(source, folder, metadata, requested),
        actor_kind="manual",
        actor_id=actor_id,
        summary=summary,
    )


@router.get("/workspace/{project_ref}/{artifact_id}")
async def artifact_source(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    # Spell out the dependency so SAST does not treat the server-derived
    # scope (and the artifact roots it discovers) as an HTTP parameter.
    scope: TenantScope = Depends(get_tenant_scope),
    path: str | None = Query(default=None, max_length=1000),
    request: Request = None,
):
    """Authenticated source + revision token for Desktop and Cowork SaaS.

    ``_owner_workspace`` is the owner gate. The capabilities it returns gain
    ``exportFormats``, which read the artifact's primary file, once the folder
    is resolved, through the helper ``artifact_capabilities`` adds it with.
    """
    source, folder, metadata, owner_capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    # No format is offered whatever the folder holds while org export is off,
    # so the walk that finds the primary is skipped, and the source names none.
    with_export = not org_export_refused(org_mode=bool(scope.org_mode))
    try:
        result, repair, export_source = await run_efs(
            partial(
                _workspace_state, source, folder, metadata, artifact_id, path, with_export=with_export
            ),
            scope=scope,
        )
        capabilities = await _current_capabilities(
            scope,
            with_display_limits(
                with_export_formats(scope, owner_capabilities, export_source), metadata.display
            ),
            source_path=result.get("path"),
            org_bearer=caller_bearer(request),
        )
        return {**result, "capabilities": capabilities, "repair": repair}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except RevisionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.put("/workspace/{project_ref}/{artifact_id}", dependencies=[Depends(require(WindowProof))])
async def update_artifact_source(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    body: _SourceUpdateBody,
    scope: ScopeDep,
):
    """Optimistic, atomic manual edit. A stale tab receives 409, never overwrite."""
    await require_product_permission(scope, "artifact.manage")
    source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    actor_id = str(scope.user_id) if scope and scope.user_id else None
    try:
        saved = await run_efs(
            partial(
                _save_selected_source,
                source,
                folder,
                metadata,
                artifact_id,
                body.path,
                content=body.content,
                expected_revision_id=body.expectedRevisionId,
                actor_id=actor_id,
                summary=body.summary,
            ),
            scope=scope,
        )
        # An inline page's saved state is no part of its published page, so
        # saving it re-publishes nothing.
        if saved["revision"]["id"] != body.expectedRevisionId and saved["path"] not in INLINE_PAGE_FILES:
            await _sync_live_artifact(scope, folder, project_id=source.project_id)
        return saved
    except RevisionConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": str(exc), "currentRevision": exc.current},
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except (RevisionValidationError, TimeoutError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.patch("/workspace/{project_ref}/{artifact_id}", dependencies=[Depends(require(WindowProof))])
async def rename_artifact(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    body: _RenameBody,
    scope: ScopeDep,
):
    """Rename the artifact: its name, never its slug, so its links keep working.

    A published artifact's link takes the name as its title, also when the
    name is unchanged: sending the same name again retries a link that
    failed to update."""
    from cowork.services import artifact_rename

    await require_product_permission(scope, "artifact.manage")
    try:
        name = artifact_rename.normalize_artifact_name(body.name)
    except artifact_rename.ArtifactNameError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    from cowork.docs.store import DocError

    source, folder, _metadata, _capabilities = await _owner_workspace(scope, project_ref, artifact_id)
    try:
        await run_efs(partial(artifact_rename.write_artifact_name, source, folder, name), scope=scope)
    except artifact_rename.DocRenameRefused as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="A doc is renamed from the doc itself.") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except (OSError, ValueError, DocError) as exc:
        # A link or a damaged file where metadata.json should be.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="The artifact's metadata can't be renamed safely."
        ) from exc
    try:
        link = await artifact_rename.sync_link_title(scope, folder, project_id=source.project_id)
    except Exception:
        # The name is saved; only the link lags, and a retry catches it up.
        logger.warning("Link title sync failed after a rename", exc_info=True)
        link = "failed"
    return {"name": name, "linkTitle": link}


_EXPORT_REFUSAL_STATUS = {
    ExportRefusal.NOT_OFFERED: status.HTTP_422_UNPROCESSABLE_CONTENT,
    ExportRefusal.TOO_LARGE: status.HTTP_413_CONTENT_TOO_LARGE,
    ExportRefusal.NOT_FOUND: status.HTTP_404_NOT_FOUND,
    ExportRefusal.BUSY: status.HTTP_429_TOO_MANY_REQUESTS,
}
# What the route says for each status a failed PDF export answers with.
_PDF_FAILURE_DETAIL = {
    413: "This file can't be exported.",
    422: "This file can't be exported.",
    502: "Couldn't export this file.",
    503: "PDF export is busy; try again.",
    504: "PDF export took too long.",
}


@router.post("/workspace/{project_ref}/{artifact_id}/export", dependencies=[Depends(require(WindowProof))])
async def export_workspace_artifact(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    body: ExportRequest,
    scope: ScopeDep,
) -> ExportResult:
    """Export the artifact's primary file as a new HTML, Word or PDF file beside it.

    One route for every tenancy, checked the way a source edit is: the caller
    needs ``artifact.manage`` and must own the artifact, and both checks run
    before the format is read, so a caller who may not export gets 403 or 404
    whatever they ask for. While org export is off, the owner gets 403 too,
    after those checks, so a caller with no grant still gets 404. A busy
    server answers 429 at once. The conversion runs in a worker thread, a PDF
    that doesn't come back answers the render client's status, and only a
    200 leaves a file behind.
    """
    await require_product_permission(scope, "artifact.manage")
    source, folder, metadata, capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    if org_export_refused(org_mode=bool(scope.org_mode)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Export isn't available on this deployment.",
        )
    folder_name = _artifact_folder_component(source, folder)
    try:
        async with export_slot(scope=scope, export_format=body.format):
            return await run_efs(
                partial(
                    export_primary_file,
                    source=source,
                    folder_name=folder_name,
                    metadata=metadata,
                    artifact_id=artifact_id,
                    export_format=body.format,
                    can_edit=bool(capabilities.get("canEdit")),
                ),
                scope=scope,
            )
    except ExportRefused as exc:
        raise HTTPException(
            status_code=_EXPORT_REFUSAL_STATUS[exc.refusal], detail=str(exc)
        ) from exc
    except RenderPdfFailed as exc:
        # The reason never quotes the render service, so it is safe to log.
        logger.info("PDF export failed for %s: %s", artifact_id, exc)
        raise HTTPException(
            status_code=exc.status, detail=_PDF_FAILURE_DETAIL[exc.status]
        ) from exc
    except FilesystemBusy:
        raise  # 503 with Retry-After (cowork.server), not a failed export
    except Exception as exc:
        logger.warning(
            "Artifact export to %s failed for %s", body.format, artifact_id, exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Export failed"
        ) from exc


@router.get("/workspace/{project_ref}/{artifact_id}/revisions")
async def artifact_revisions(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
    path: str | None = Query(default=None, max_length=1000),
):
    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    return {"revisions": await run_efs(partial(list_revisions, folder, rel_path=path), scope=scope)}


def _current_revision(folder: Path, metadata: ArtifactMetadata, artifact_id: str) -> dict | None:
    """The revision comments anchor to, or None for an artifact with no
    editable source."""
    try:
        return current_source(folder, metadata, artifact_id).get("revision")
    except (FileNotFoundError, OSError, ValueError, TimeoutError):
        # Binary/oversized artifacts still support general review comments.
        return None


@router.get("/workspace/{project_ref}/{artifact_id}/review")
async def artifact_review_entry(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    # Spell out the dependency so SAST does not treat the server-derived
    # scope (and the artifact roots it discovers) as an HTTP parameter.
    scope: TenantScope = Depends(get_tenant_scope),
    request: Request = None,
):
    """What a reviewer needs to comment, and nothing that reveals the source.

    Separate from the `comments-access` POST below because that one mints an
    auth rule: provisioning is the owner's decision, so a reviewer opening the
    artifact must not be what performs it. A reviewer lands here instead and
    gets the revision to anchor comments to; the source itself stays behind
    `require_artifact_owner`.
    """
    from cowork.services.artifact_identity import artifact_key

    # The revision is what a reviewer may see, so it is read in the lookup's
    # own file store call.
    artifact, current_revision = await review_artifact_and_read(
        scope,
        project_ref,
        artifact_id,
        read=lambda found: _current_revision(found.folder, found.metadata, artifact_id),
    )
    capabilities = await run_db(
        lambda unit: artifact_capabilities(
            unit, artifact.source, artifact.folder.name, display=artifact.metadata.display
        ),
        scope=scope,
    )
    if scope.org_mode and not capabilities["canEdit"]:
        # MindsHub takes a comment only from people the artifact's rule names.
        shared = await shared_with_caller(scope, artifact, artifact_id=artifact_id)
        capabilities = {**capabilities, "canComment": shared}
    capabilities = await _current_capabilities(
        scope,
        capabilities,
        source_path=(current_revision or {}).get("path"),
        org_bearer=caller_bearer(request),
    )
    return {
        "artifactKey": artifact_key(artifact_id),
        "capabilities": capabilities,
        "currentRevision": current_revision,
    }


class _AccessBody(BaseModel):
    """The Share dialog's save: ``access``, an ArtifactAccessRequest. A body
    that isn't one answers 400 with a sentence saying what is wrong
    (_AccessSaveRoute).

    A restricted audience goes by MindsHub's artifact rule names:
    ``org_allowed``, ``allowed_emails`` (people outside the org, by address),
    and in MindsHub mode ``allowed_team_ids`` and ``allowed_user_ids`` (user
    ids of people in the org), which this server writes to MindsHub itself
    (cowork.services.artifact_audience.sync_team_audience). In MindsHub mode a
    field a restricted save leaves out keeps what MindsHub's rule holds. A
    top-level ``emails`` is a 400 saying to send ``allowed_emails``. Teams or
    people alone keep the rule restricted to them, never public. ``notify:
    {user_ids, emails}`` names the people this save added and chose to tell;
    MindsHub emails them. It applies to this save only and is never stored.
    """

    access: ArtifactAccessRequest


# Where the save's access object sits in a validation error's location.
_ACCESS_IN_BODY = ("body", "access")
ACCESS_BODY_REFUSAL = "Send the access to save as an object under access."


def _access_save_refusal(errors: Sequence[Any]) -> str | None:
    """The 400 sentence for an access save FastAPI couldn't read, from its
    validation ``errors``: access_refusal for errors inside ``access``,
    named from inside it, and ACCESS_BODY_REFUSAL for a body with no access
    object at all. None when an error isn't the body's, such as a path
    parameter's, which keeps FastAPI's own answer."""
    if not errors or any(tuple(error["loc"][:1]) != _ACCESS_IN_BODY[:1] for error in errors):
        return None
    if any(tuple(error["loc"][:2]) != _ACCESS_IN_BODY for error in errors):
        return ACCESS_BODY_REFUSAL
    return access_refusal({**error, "loc": tuple(error["loc"][2:])} for error in errors)


class _AccessSaveRoute(APIRoute):
    """PUT .../access: a body that isn't a save answers 400 with a sentence
    saying what is wrong with it (_access_save_refusal), which the Share
    dialog shows as it is, never FastAPI's 422 with a list of errors."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def route_handler(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exc:
                refusal = _access_save_refusal(exc.errors())
                if refusal is None:
                    raise
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=refusal) from None

        return route_handler


OWN_EMAIL_REFUSAL = "Your own email address can't be added: you can always open your own artifact."
MISPLACED_EDITOR_REFUSAL = "Only a doc can have editors, and only people in your organization can edit it."
ROLES_UNAVAILABLE_REFUSAL = "Roles are available in organizations only: share with people by email."


class CheckedAccess(NamedTuple):
    """A save's access after _checked_team_audience, and the artifact's
    rule it was checked against: None when the check didn't read it."""

    access: ArtifactAccessRequest
    stored: ArtifactRule | None = None


async def _checked_team_audience(
    access: ArtifactAccessRequest,
    *,
    bearer_token: str,
    scope: TenantScope,
    principal: Principal | None,
    stored_rule: Callable[[], Awaitable[ArtifactRule]],
) -> CheckedAccess:
    """``access``, a restricted save of the share dialog, checked against the
    caller and against the artifact's rule as MindsHub stores it
    (``stored_rule``, read only when the save names teams, people or the org
    flag), the one record of who the artifact is shared with. What the
    artifact's .published.json says decides nothing: an agent can write it.
    The rule it read comes back with the access, so the publish plans
    against the same rule (publish_artifact's ``stored``).

    - The caller's own address among the emails is a 400.
    - Teams and people are normalized, at most MAX_TEAMS_PER_RULE and
      MAX_PEOPLE_PER_RULE each (400), before anything is published.
    - The org's default team is never sent: naming it sets ``org_allowed``
      (skill_sharing.default_team_as_org). While the caller's teams can't be
      read the default team can't be told apart, so a save that adds a team
      is a 503 ``mindshub_unreachable``, an admin's included.
    - ``org_allowed`` the stored rule doesn't have takes
      ``artifacts.share_org``: without it the save is refused with
      ShareOrgRequired (403). An owner without it can still save an
      artifact already shared with everyone.
    - A team the stored rule doesn't have must be one the caller belongs to
      (400), by the caller's teams read now, past the cache
      (mindshub_teams.read_mindshub_teams_now): a team deleted since the
      cached read is refused here, before anything is published, never by
      MindsHub after the upload (503 while they can't be read, 429 while
      MindsHub throttles the caller). An org admin may name any team of the
      organization: one they aren't in is checked against the organization's
      teams, read now (mindshub_teams.org_team_ids), and one that isn't the
      organization's is a 400 before anything is published (503 while they
      can't be read). A team the rule has is kept unchecked: MindsHub drops a
      deleted team's id from every rule itself.
    - When the save changes the people, each one it names is asked about in
      one batched org-member lookup (503 while it can't be asked). One the
      stored rule doesn't have must be a member (400 naming them). One it
      has who has left the org is dropped: MindsHub keeps a departed person's
      id on the rule and refuses it on the next write.

    The caller's teams and permissions, and the org's members, are read with
    ``bearer_token``: the Authorization the gateway validated
    (cowork.principal.caller_bearer), the route's or the turn's.
    ``principal`` is the route's get_principal dependency, so an override of
    it applies here too.

    - ``roles`` (each principal's role) is checked against the audience the
      save leaves, the stored rule's for each field the save leaves out: a
      key naming no principal of it, ``org`` without ``org_allowed``, or a
      role an artifact doesn't give is a 400, and a principal it leaves out
      gets ``commenter`` (sharing_contract.checked_roles). A role given to
      the org's default team becomes the org's, as the team does; one given
      to a person who has left the org is dropped with them.

    Outside MindsHub mode roles are refused (400): people are named by
    address only there. Otherwise, there and for a save that isn't
    restricted, ``access`` is returned as it is: there are no teams or org
    members there, and artifact_audience.for_publisher keeps a rule that
    names them restricted to its owner."""
    from anton.publish_access import normalize_emails

    from cowork.services.artifact_access import FOREIGN_TEAM_REFUSAL, NOT_A_MEMBER_REFUSAL
    from cowork.services.mindshub_client import (
        PERMISSIONS_UNREACHABLE,
        TEAMS_UNREACHABLE,
        MindsHubUnreachable,
    )
    from cowork.services.mindshub_teams import org_team_ids, read_mindshub_teams_now
    from cowork.services.publish import ShareOrgRequired
    from cowork.services.skill_sharing import (
        default_team_as_org,
        members_checked,
        org_member_lookup,
        normalize_team_ids,
        normalize_user_ids,
        resolve_skill_viewer,
    )

    if not scope.org_mode and access.roles is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=ROLES_UNAVAILABLE_REFUSAL)
    if not scope.org_mode or not access.restricted:
        return CheckedAccess(access)
    own_email = (principal.email if principal is not None else "").strip().lower()
    if own_email and own_email in {e.strip().lower() for e in access.allowed_emails or []}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=OWN_EMAIL_REFUSAL)
    try:
        team_ids = list(normalize_team_ids(access.allowed_team_ids or [], subject="an artifact"))
        user_ids = list(normalize_user_ids(access.allowed_user_ids or [], subject="an artifact"))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    org_allowed = access.org_allowed
    roles = dict(access.roles) if access.roles is not None else None
    rule: ArtifactRule | None = None
    if team_ids or user_ids or org_allowed or roles is not None:
        rule = await stored_rule()
        if team_ids or (org_allowed and not rule.org_allowed):
            viewer = await resolve_skill_viewer(
                scope=scope, principal=principal, bearer_token=bearer_token
            )
            # The org's default team has everyone in the org as members:
            # naming it is "Everyone at <org>", which is org_allowed.
            teams = default_team_as_org(team_ids, viewer.default_team_id)
            team_ids = list(teams.team_ids)
            if teams.named_default:
                org_allowed = True
                default_role = (roles or {}).pop(team_principal(viewer.default_team_id), None)
                if roles is not None and default_role is not None:
                    roles.setdefault(ORG_PRINCIPAL, default_role)
            added = [t for t in team_ids if t not in rule.allowed_team_ids]
            if added and not viewer.teams_known:
                # Without the caller's teams the default team can't be told
                # apart, and MindsHub is never sent it.
                raise MindsHubUnreachable(TEAMS_UNREACHABLE)
            if org_allowed and not rule.org_allowed and not viewer.can_share_artifacts_org:
                if not viewer.permissions_known:
                    raise MindsHubUnreachable(PERMISSIONS_UNREACHABLE)
                raise ShareOrgRequired()
            outside: list[str] = []
            if added:
                # The caller's teams read now: one deleted since the cached
                # read would pass here and be refused by MindsHub only after
                # the upload had made the save's emails and org flag live.
                current = await read_mindshub_teams_now(
                    bearer_token=bearer_token,
                    org_id=scope.org_id or "",
                    user_id=scope.user_id or "",
                )
                if not current.reachable:
                    raise MindsHubUnreachable(TEAMS_UNREACHABLE)
                outside = [t for t in added if t not in current.team_ids]
            if outside and not viewer.is_admin:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"You can only share with teams you belong to: {', '.join(outside)}.",
                )
            if outside:
                # An admin's team they aren't in. Checked before the publish:
                # MindsHub would refuse it only after the lambda had already
                # made the save's emails and org flag live.
                org_teams = await org_team_ids(bearer_token=bearer_token)
                if org_teams is None:
                    raise MindsHubUnreachable(TEAMS_UNREACHABLE)
                foreign = [t for t in outside if t not in org_teams]
                if foreign:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"{FOREIGN_TEAM_REFUSAL}: {', '.join(foreign)}",
                    )
        stored_people = {u.lower() for u in rule.allowed_user_ids}
        if user_ids and set(user_ids) != stored_people:
            me = (scope.user_id or "").lower()
            asked = [u for u in user_ids if u != me]
            members = await members_checked(
                org_member_lookup(bearer_token),
                added=[u for u in asked if u not in stored_people],
                kept=[u for u in asked if u in stored_people],
                refusal=NOT_A_MEMBER_REFUSAL,
            )
            departed = [u for u in user_ids if u != me and u not in members]
            user_ids = [u for u in user_ids if u == me or u in members]
            for gone in departed:
                (roles or {}).pop(user_principal(gone), None)
    if roles is not None:
        assert rule is not None
        try:
            roles = checked_roles(
                SharedKind.ARTIFACT,
                roles,
                principals=audience_principals(
                    org_allowed=rule.org_allowed if org_allowed is None else org_allowed,
                    team_ids=rule.allowed_team_ids if access.allowed_team_ids is None else team_ids,
                    user_ids=rule.allowed_user_ids if access.allowed_user_ids is None else user_ids,
                    emails=(
                        rule.allowed_emails
                        if access.allowed_emails is None
                        else normalize_emails([e for e in access.allowed_emails if e.strip()])
                    ),
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    checked = access.model_copy(
        update={
            AudienceField.ORG_ALLOWED.value: org_allowed,
            AudienceField.ALLOWED_TEAM_IDS.value: team_ids if access.allowed_team_ids is not None else None,
            AudienceField.ALLOWED_USER_IDS.value: user_ids if access.allowed_user_ids is not None else None,
            ROLES_FIELD: roles,
        }
    )
    return CheckedAccess(checked, rule)


def _owner_publish_context(scope: TenantScope, folder: Path):
    """The (artifacts_base, publish_url, key) an org-mode publish needs.

    The same three `autopublish_project_artifacts` resolves, and deliberately
    not `publish.py`'s `_desktop_context`: that one wants an absolute path from
    the request plus a credential out of stored provider settings, neither of
    which exists on an org deployment — which is why the whole `/publish` router
    is local-only.
    """
    return (folder.parent, *org_publish_context(scope, lock_ttl_s=_LIVE_PUBLISH_LOCK_TTL_S))


def _refuse_widget(metadata: ArtifactMetadata | None) -> None:
    """400 for a widget: it is never published or shared (ENG-4684). Checked
    before the publish lock and the audience checks; publish_artifact refuses
    it again for every other path."""
    if metadata is not None and is_widget(metadata.display):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=WIDGET_PUBLISH_REFUSAL)


def _artifact_primary(folder: Path, metadata: ArtifactMetadata | None):
    from cowork.services.artifacts import _pick_primary, _user_files

    hint = metadata.primary if metadata is not None else None
    # A recorded primary that resolves needs no walk of the artifact tree.
    return _pick_primary(folder, [], primary_hint=hint) or _pick_primary(folder, _user_files(folder))


def _access_state(folder: Path, metadata: ArtifactMetadata) -> ArtifactAccessView:
    """The access state of the page the folder is published as, in one file
    store hop; 404 when the folder has no publishable file."""
    from cowork.services.artifacts import published_access_view
    from cowork.services.publish import _resolve_publish_target

    if _artifact_primary(folder, metadata) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="This artifact has no publishable file.",
        )
    # Read under the key a publish writes: a doc's is its page, not its primary.
    _target, published_dir, published_key, _is_fullstack = _resolve_publish_target(
        folder, container_dirs=[folder.parent]
    )
    return published_access_view(published_dir, published_dir / published_key)


class _AccessRead(NamedTuple):
    """What artifact_access reads from the file store in its one hop: the
    published page's access state, and in MindsHub mode the keys the artifact's
    rule is read under, which only MindsHub then answers."""

    state: ArtifactAccessView
    rule_keys: list[str]


def _access_read(
    folder: Path, metadata: ArtifactMetadata, *, scope: TenantScope, project_id: str | None
) -> _AccessRead:
    """_access_state, and in MindsHub mode the rule's keys: those
    stored_artifact_rule reads for a restricted entry, else those
    rule_held_over_entry reads (cowork.services.publish)."""
    from cowork.models.artifact_owner_choice import AccessMode
    from cowork.services.publish import held_rule_keys_over_entry, stored_rule_keys

    state = _access_state(folder, metadata)
    if not scope.org_mode:
        return _AccessRead(state, [])
    rule_keys = stored_rule_keys if state.access_mode is AccessMode.RESTRICTED else held_rule_keys_over_entry
    return _AccessRead(
        state, rule_keys(folder, artifacts_base=folder.parent, scope=scope, project_id=project_id)
    )


@router.get("/workspace/{project_ref}/{artifact_id}/access", response_model=ArtifactAccessView)
async def artifact_access(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
) -> ArtifactAccessView:
    """The owner's full access state for the Share control.

    Owner-only, and that is the point. The artifact CARD drops `accessEmails`
    and `accessPassword` in MindsHub mode because one artifacts root is shared
    by everyone in the organization, so the card cannot tell owner from
    co-member. This route can: `_owner_workspace` refuses anyone else, so the
    owner gets back what they need to pre-fill the dialog without widening
    what a card exposes.

    In MindsHub mode who a restricted artifact is shared with comes from its
    rule as MindsHub stores it, the one record of it
    (cowork.services.publish.stored_artifact_rule): 503 while it can't be
    read, 409 when MindsHub refuses the read. The pod can write
    .published.json, so an entry that isn't restricted is checked too: when
    MindsHub still holds a rule for the artifact
    (cowork.services.publish.rule_held_over_entry, the check a re-publish
    makes before it goes ahead), the artifact is restricted to that rule's
    audience, which is what this answers. The rule's keys are read from the
    file store with the access state, in one call on its threads (run_efs),
    and MindsHub is asked on one of anyio's default threads.
    """
    source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    state = await _read_access_state(scope, folder, metadata, project_id=source.project_id)
    return state.model_copy(update={"editor_offered": await _offers_editor(scope, source, folder)})


async def _offers_editor(scope: TenantScope, source, folder: Path) -> bool:
    """Whether the artifact can have editors: a doc that people here edit
    together, in a project someone else sees."""
    from cowork.docs import live
    from cowork.docs.access import project_of
    from cowork.docs.store import is_doc_folder
    from cowork.services.project_access import project_audience

    if not scope.org_mode or not source.project_id or not live.available():
        return False
    if not await run_efs(partial(is_doc_folder, folder), scope=scope):
        return False

    def shared(unit) -> bool:
        project = project_of(unit, source)
        return project is not None and project_audience(unit, project).mode != "private"

    return await run_db(shared, scope=scope)


async def _refuse_misplaced_editors(scope: TenantScope, folder: Path, roles: Mapping[str, str] | None) -> None:
    """400 for ``editor`` given on anything but a doc, or to an address: such a
    person can't sign in to this organization's Cowork, where docs are edited."""
    from cowork.docs.store import is_doc_folder

    editors = [key.strip().lower() for key, role in (roles or {}).items() if role == ShareRole.EDITOR]
    if editors and (
        any(key.startswith(EMAIL_PRINCIPAL_PREFIX) for key in editors)
        or not await run_efs(partial(is_doc_folder, folder), scope=scope)
    ):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=MISPLACED_EDITOR_REFUSAL)


async def _read_access_state(
    scope: TenantScope,
    folder: Path,
    metadata: ArtifactMetadata,
    *,
    project_id: str | None,
    rule_scope: TenantScope | None = None,
) -> ArtifactAccessView:
    """The artifact's access state as GET .../access answers it (see there):
    503 while MindsHub's rule can't be read, 409 when it refuses the read.

    ``rule_scope`` is who the rule is read as, the caller's scope by default.
    MindsHub binds an artifact's rule to its owner, so a read for anyone else
    (GET .../audience) passes the owner's: the same organization, the owner's
    user id."""
    from cowork.models.artifact_owner_choice import AccessMode
    from cowork.services.artifact_access import ArtifactAccessRefused, ArtifactAccessUnavailable
    from cowork.services.publish import held_rule_under, stored_rule_under

    rule_scope = scope if rule_scope is None else rule_scope
    try:
        state, keys = await run_efs(
            partial(_access_read, folder, metadata, scope=rule_scope, project_id=project_id), scope=scope
        )
        if not scope.org_mode:
            return state
        rule_under: Callable[[list[str], TenantScope], ArtifactRule | None] = (
            stored_rule_under if state.access_mode is AccessMode.RESTRICTED else held_rule_under
        )
        rule = await run_in_threadpool(rule_under, keys, rule_scope)
    except ArtifactAccessUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ArtifactAccessRefused as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return state if rule is None else state.restricted_to(rule)


def _member_of_artifact_org(scope: TenantScope, principal: Principal | None) -> bool:
    """True when the caller belongs to the organization the artifact lives in.

    Outside org mode there is one person behind the scope (the desktop, or a
    personal partition on a trusted-identity deployment), who is the owner.
    In org mode an artifact is only ever resolved inside the scope's own
    organization, and the scope is built from the request's principal
    (cowork.db.scoped.scope_from_principal), so every caller who reaches this
    is a member; the check is kept so a scope that doesn't come from the
    request's own principal never sees names."""
    if not scope.org_mode:
        return True
    return (
        isinstance(principal, Principal)
        and bool(scope.org_id)
        and principal.org_id == scope.org_id
        and principal.user_id == scope.user_id
    )


@router.get(
    "/workspace/{project_ref}/{artifact_id}/audience",
    response_model=ArtifactSharedAudienceView,
)
async def artifact_audience(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
    principal: Annotated[Principal | None, Depends(get_principal)],
) -> ArtifactSharedAudienceView:
    """Who the artifact is shared with, for anyone who may preview it: the
    read-only "Shared with" panel a non-owner opens from the viewer.

    Resolved the way the review route resolves it (a caller with no grant
    gets 404), never through `_owner_workspace`, and read the way GET
    .../access reads it (`_read_access_state`, 503 and 409 alike), so a
    member sees the audience the owner sees. In org mode the rule is read as
    the artifact's recorded owner, since MindsHub binds it to them; an owner
    nobody is recorded as fails closed there with 503 once a rule must be
    read. Never the password, nor the live page's ids. A caller outside the
    artifact's organization gets how it is shared and no names
    (`_member_of_artifact_org`).
    """
    _source, _folder, _metadata, state = await artifact_audience_state(scope, project_ref, artifact_id)
    return ArtifactSharedAudienceView.of_access(
        state, names=_member_of_artifact_org(scope, principal)
    )


async def artifact_audience_state(scope: TenantScope, project_ref: str, artifact_id: str):
    """(source, folder, metadata, access state) of an artifact, for anyone who
    may preview it: GET .../audience's read, and the agent's share_artifact
    "who can see this?" (cowork.services.agent_share). Resolved the way the
    review route resolves it; in org mode the rule is read as the artifact's
    recorded owner, since MindsHub binds it to them. The state carries the
    owner's password too: callers answer from it without it."""
    from dataclasses import replace

    from cowork.services.artifact_ownership import resolve_artifact_owner

    source, folder, metadata, _is_own = await review_artifact_for_request(
        scope, project_ref, artifact_id
    )
    rule_scope = scope
    if scope.org_mode:
        resolution = await run_db(
            lambda unit: resolve_artifact_owner(unit, source, folder.name), scope=scope
        )
        owner_id = resolution.owner_user_id
        if owner_id and not resolution.unknown and str(owner_id) != str(scope.user_id):
            rule_scope = replace(scope, user_id=str(owner_id))
    state = await _read_access_state(
        scope, folder, metadata, project_id=source.project_id, rule_scope=rule_scope
    )
    return source, folder, metadata, state


def _push_share(
    scope, principal: Principal | None, notices: list, *, artifact_ref: str, bearer_token: str,
) -> None:
    """Push the people the save asked to notify, the ones MindsHub emails:
    individuals by id only. People named by address alone, and the members
    of a team or the whole organization a share opens to, get no push, as
    they get no email. Returns at once: the ZDR read and the pushes run on a
    detached task, so they never hold the publish lock or the response.
    Never raises."""
    try:
        from cowork.services.push.dispatch import push_enabled, spawn

        org_id = scope.org_id if scope.org_mode else None
        if not org_id or not any(notice.recipients.user_ids for notice in notices) or not push_enabled():
            return
        spawn(_send_share_push(
            org_id=org_id, user_id=scope.user_id or "",
            sharer_id=principal.user_id if principal else None,
            sharer_name=principal.email if principal else None,
            notices=list(notices), artifact_ref=artifact_ref, bearer_token=bearer_token,
        ))
    except Exception:
        logger.warning("Could not push an artifact share", exc_info=True, extra={"event": "push_share_failed"})


async def _send_share_push(
    *, org_id: str, user_id: str, sharer_id: str | None, sharer_name: str | None,
    notices: list, artifact_ref: str, bearer_token: str,
) -> None:
    """Read ZDR as the sharer (unknown leaves the title out), then push. Never raises."""
    try:
        from cowork.services.mindshub_zdr import zdr_state_quietly
        from cowork.services.push.hooks import artifact_shared

        zdr = await zdr_state_quietly(bearer_token=bearer_token, org_id=org_id, user_id=user_id)
        for notice in notices:
            artifact_shared(
                org_id=org_id,
                sharer_id=sharer_id,
                sharer_name=sharer_name,
                recipient_ids=notice.recipients.user_ids,
                artifact_title=notice.artifact_title,
                url=notice.artifact_url,
                artifact_ref=artifact_ref,
                zdr=zdr,
            )
    except Exception:
        logger.warning("Could not push an artifact share", exc_info=True, extra={"event": "push_share_failed"})


async def set_artifact_access(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    body: _AccessBody,
    scope: ScopeDep,
    request: Request,
    principal: Principal | None = Depends(get_principal),
):
    """Re-publish this artifact with a new audience. Owner-only.

    A publish, not a separate access API, because the publish target stores
    access alongside the bundle and reuses the existing `report_id` — so the
    shared URL survives the change. This is the same call autopublish makes on
    every turn, with the owner's selection in place of the first-publish default.
    """
    return await save_artifact_access(
        scope, project_ref, artifact_id, body.access,
        principal=principal, bearer_token=caller_bearer(request),
    )


async def save_artifact_access(
    scope: TenantScope,
    project_ref: str,
    artifact_id: str,
    access: ArtifactAccessRequest,
    *,
    principal: Principal | None,
    bearer_token: str,
):
    """The Share dialog's save, for its route and for the agent's
    share_artifact tool (cowork.services.agent_share): the same checks, the
    same publish, the same refusals as HTTPExceptions. ``bearer_token`` is the
    caller's validated Authorization, which MindsHub's reads act as."""
    await require_product_permission(scope, "artifact.manage")
    source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    _refuse_widget(metadata)
    if await run_efs(partial(_artifact_primary, folder, metadata), scope=scope) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="This artifact has no publishable file.",
        )
    await _refuse_misplaced_editors(scope, folder, access.roles)
    from cowork.services.artifact_audience import share_notify
    from cowork.services.publish import stored_rule_keys, stored_rule_under

    # "Notify people" belongs to this save alone: read here and passed on its
    # own, so it is never stored with the access a later re-publish reads.
    try:
        notify = share_notify(access.notify)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    async def stored_rule() -> ArtifactRule:
        # The keys from the file store on its threads, then MindsHub on a
        # default thread, as artifact_access reads the rule.
        keys = await run_efs(
            partial(
                stored_rule_keys, folder, artifacts_base=folder.parent, scope=scope, project_id=source.project_id
            ),
            scope=scope,
        )
        return await run_in_threadpool(stored_rule_under, keys, scope)

    async def plan() -> tuple[ArtifactAccessRequest, ArtifactRule | None]:
        # Checked under the lock, so no other publish of this artifact writes
        # its rule between the check's read and this publish, which plans
        # against the rule the check read rather than reading it again.
        checked = await _checked_team_audience(
            access, bearer_token=bearer_token, scope=scope, principal=principal, stored_rule=stored_rule
        )
        return checked.access, checked.stored

    published = await _publish_live(
        scope, source, folder, artifact_id,
        plan=plan, notify=notify or None, owner_save=True, principal=principal,
        failure_log="Could not change access for artifact %s", bearer_token=bearer_token,
    )
    if isinstance(published, dict):
        await _audit_share(scope, principal, source=source, slug=folder.name)
    return published


async def _audit_share(scope: TenantScope, principal: Principal | None, *, source, slug: str) -> None:
    """Record the save of an artifact's sharing as an audit event
    (SharedResourceMutation, action ``share``), as a skill's sharing save
    does, once the save is live. MindsHub mode only. The share already
    stands, so a failed write is logged, never answered as a failed save."""
    from cowork.services.artifact_ownership import artifact_resource_key
    from cowork.services.shared_resources import ARTIFACT, SHARE_ACTION, SharedResourceAccess

    if not scope.org_mode:
        return

    def record(unit) -> None:
        SharedResourceAccess(unit, principal).stage_event(
            ARTIFACT, artifact_resource_key(source.project_id, slug), action=SHARE_ACTION
        )
        unit.commit()

    try:
        await run_db(record, scope=scope)
    except Exception:
        logger.warning(
            "Could not record an artifact share in the audit log",
            exc_info=True,
            extra={"event": "artifact_share_audit_failed"},
        )


async def _publish_live(
    scope: TenantScope,
    source,
    folder: Path,
    artifact_id: str,
    *,
    plan: Callable[[], Awaitable[tuple[ArtifactAccessRequest, ArtifactRule | None]]],
    notify,
    owner_save: bool,
    principal: Principal | None,
    failure_log: str,
    bearer_token: str = "",
):
    """Publish *folder* now, under its live publish lock, as the owner asked:
    the access and stored rule come from *plan*, run under the lock. Shared by
    the Share dialog's save and Publish changes (ENG-4595), with the same
    refusals mapped to the same statuses."""
    from cowork.services.publish import PublishRejected, PublisherUnavailable, ShareOrgRequired, WebsiteRefused
    from cowork.services.publish import publish_artifact as _publish_bundle
    from cowork.services.artifact_access import ArtifactAccessRefused, ArtifactAccessUnavailable
    from cowork.services.artifact_locks import refresh

    if not await _acquire_live_publish_lock(folder, scope):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Publishing is busy right now. Try again in a moment.",
        )
    from cowork.services.artifact_locks import release

    key = None
    publish_abandoned = False
    publish_started = False
    try:
        planned_access, planned_stored = await plan()
        artifacts_base, publish_url, key = await run_on_unit_threads(partial(_owner_publish_context, scope, folder))
        api_key = await key.get()
        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Publishing is unavailable right now. Try again in a moment.",
            )
        publish_started = True
        notices: list = []
        try:
            published = await asyncio.wait_for(
                asyncio.to_thread(
                    _publish_bundle,
                    folder,
                    artifacts_base=artifacts_base,
                    api_key=api_key,
                    publish_url=publish_url,
                    access=planned_access,
                    scope=scope,
                    project_id=source.project_id,
                    notify=notify,
                    stored=planned_stored,
                    owner_save=owner_save,
                    job_budget_s=job_budget_for(_LIVE_PUBLISH_LOCK_TTL_S),
                    on_job_accepted=lambda _job: refresh(folder.parent, folder.name),
                    notices=notices,
                ),
                timeout=_LIVE_PUBLISH_TIMEOUT_S,
            )
            _push_share(
                scope, principal, notices, artifact_ref=f"{source.project_id}/{artifact_id}",
                bearer_token=bearer_token,
            )
            return published
        except asyncio.TimeoutError as exc:
            publish_abandoned = True
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Publishing timed out. Try again in a moment.",
            ) from exc
    except asyncio.CancelledError:
        publish_abandoned = publish_started
        raise
    except ArtifactAccessUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ArtifactAccessRefused as exc:
        # Asking again gets the same answer, so never the retryable 503.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    # PublisherUnavailable and PublishRejected are RuntimeErrors, so they come first.
    except PublisherUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except (ShareOrgRequired, WebsiteRefused) as exc:
        # Refused before anything was published: the status and the code the
        # app tells apart (403 share_org_required, 409 for a website).
        return JSONResponse(exc.refusal().model_dump(), status_code=exc.status_code)
    except PublishRejected as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except (RuntimeError, OSError) as exc:
        # A local failure's text can name shared-storage paths, so only the log
        # gets it. Not every such error passed publish_artifact's own log.
        logger.warning(failure_log, artifact_id, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Publishing failed. Try again in a moment.",
        ) from exc
    finally:
        if not publish_abandoned:
            # Waits for a slot: a lock left behind would block the next publish.
            await run_efs(
                partial(release, folder.parent, folder.name), scope=scope, deadline=False
            )
        if key is not None and not publish_abandoned:
            await key.revoke()


router.add_api_route(
    "/workspace/{project_ref}/{artifact_id}/access",
    set_artifact_access,
    methods=["PUT"],
    dependencies=[Depends(require(WindowProof))],
    route_class_override=_AccessSaveRoute,
)


@router.post("/workspace/{project_ref}/{artifact_id}/republish", dependencies=[Depends(require(WindowProof))])
async def republish_artifact(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    """Publish changes: put the draft live at the same link, with the access
    it already has. Owner-only (ENG-4595).

    Desktop's Update, for every deployment: in MindsHub mode the viewer had
    no way to publish a draft that moved past its page. The access is the
    stored one (`published_artifact_access`, as autopublish re-publishes), so
    nobody gains or loses access and nobody is notified. 404 when nothing is
    published.
    """
    await require_product_permission(scope, "artifact.manage")
    from cowork.services.publish import published_artifact_access

    source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    _refuse_widget(metadata)
    if await run_efs(partial(_artifact_primary, folder, metadata), scope=scope) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="This artifact has no publishable file.",
        )

    async def plan() -> tuple[ArtifactAccessRequest, ArtifactRule | None]:
        # Read under the lock, so the access kept is the one the last publish
        # wrote, not one a concurrent save is replacing.
        try:
            kept = await run_efs(
                partial(
                    published_artifact_access, folder,
                    artifacts_base=folder.parent, org_mode=bool(scope.org_mode),
                ),
                scope=scope,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="This artifact isn't shared yet, so there is nothing to update.",
            ) from exc
        return kept, None

    return await _publish_live(
        scope, source, folder, artifact_id,
        plan=plan, notify=None, owner_save=False, principal=principal,
        failure_log="Could not publish changes for artifact %s",
    )


class CommentsAccessResponse(CamelResponse):
    """The owner's draft comments, turned on."""

    enabled: Literal[True] = True
    artifact_key: str
    # "organization": same-org reviewers may comment; "owner": only the owner.
    scope: Literal["organization", "owner"]
    capabilities: dict[str, Any]
    current_revision: dict[str, Any] | None


async def _call_stats_service(
    scope: TenantScope, folder: Path, call: Callable[..., Any], *, allow_website: bool = False
) -> Any:
    """Run one stats request with a publish key minted for it, then revoke the key."""
    from cowork.services import artifact_stats as stats

    key = None
    try:
        report_id = await run_efs(partial(stats.report_id_for_folder, folder, allow_website=allow_website), scope=scope)
        _artifacts_base, publish_url, key = await run_on_unit_threads(
            partial(_owner_publish_context, scope, folder)
        )
        api_key = await key.get()
        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Publishing is unavailable right now. Try again in a moment.",
            )
        return await run_in_threadpool(
            call, publish_url=publish_url, key=api_key, report_id=report_id,
        )
    except stats.STATS_ROUTE_ERRORS as exc:
        if isinstance(exc, stats.PublishCredentialRejected):
            logger.warning("artifact_stats_upstream_unauthorized artifact=%s", folder.name)
        raise stats.stats_http_exception(exc, desktop=False) from exc
    finally:
        if key is not None:
            # Under a cancelled anyio scope this await would be cancelled too,
            # leaving the key live until its TTL.
            with anyio.CancelScope(shield=True):
                await key.revoke()


class _StatsTrackingBody(BaseModel):
    """At least one setting; an omitted one stays as it is."""

    enabled: StrictBool | None = None
    require_email: StrictBool | None = None

    @model_validator(mode="after")
    def _one_setting(self):
        if self.enabled is None and self.require_email is None:
            raise ValueError("Send enabled, require_email or both")
        return self


@router.get("/workspace/{project_ref}/{artifact_id}/stats")
async def read_artifact_stats(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
):
    """View statistics of this published artifact, as the publishing service returns them.

    Owner-only. artifact.manage is checked here too: auth mints the publish
    key only with it, and a refusal at the mint would read as a key failure.
    """
    await require_product_permission(scope, "artifact.manage")
    from cowork.services import artifact_stats as stats

    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    return await _call_stats_service(scope, folder, stats.fetch_stats)


@router.put(
    "/workspace/{project_ref}/{artifact_id}/stats/tracking",
    dependencies=[Depends(require(WindowProof))],
)
async def set_artifact_stats_tracking(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    body: _StatsTrackingBody,
    scope: ScopeDep,
):
    """Turn viewer analytics, or the email gate, on or off for this published
    artifact. Owner-only. Returns `{"tracking": bool, "require_email": bool}`.

    The publishing service rewrites the artifact's metadata file to store the
    flag, so the request holds the publish lock: a live sync or autopublish
    rewriting the same file in between would drop the change.
    """
    await require_product_permission(scope, "artifact.manage")

    from cowork.services import artifact_stats as stats
    from cowork.services.artifact_locks import release

    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    if not await _acquire_live_publish_lock(
        folder, scope, timeout_s=_STATS_TRACKING_LOCK_TIMEOUT_S
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Publishing is busy right now. Try again in a moment.",
        )
    try:
        settings = await _call_stats_service(
            scope,
            folder,
            partial(stats.set_tracking, enabled=body.enabled, require_email=body.require_email),
        )
    finally:
        # Shielded for the same reason: an unreleased lock blocks publishing
        # of this artifact until its TTL. Waits for a file store slot.
        with anyio.CancelScope(shield=True):
            await run_efs(
                partial(release, folder.parent, folder.name), scope=scope, deadline=False
            )
    return settings


@router.get("/workspace/{project_ref}/{artifact_id}/stats/viewers/{viewer_id}")
async def read_artifact_stats_viewer(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    viewer_id: str,
    scope: ScopeDep,
):
    """One viewer's visits and per-section times, as the publishing service
    returns them. Owner-only, like the stats themselves."""
    await require_product_permission(scope, "artifact.manage")
    from cowork.services import artifact_stats as stats

    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    return await _call_stats_service(
        scope, folder, partial(stats.fetch_viewer, viewer_id=viewer_id)
    )


@router.delete(
    "/workspace/{project_ref}/{artifact_id}/stats",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require(WindowProof))],
)
async def delete_artifact_stats(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
):
    """Delete this artifact's viewer analytics (views, visits, viewers). Owner-only."""
    await require_product_permission(scope, "artifact.manage")
    from cowork.services import artifact_stats as stats

    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    await _call_stats_service(scope, folder, stats.delete_stats, allow_website=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _open_comments(
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    *,
    review_scope: TenantScope | None,
) -> dict | None:
    """The comments-access file store work, in one hop: when ``review_scope``
    is set, the marker that opens the draft to that scope's organization for
    review, granted by its user; then the revision comments anchor to."""
    from cowork.services.artifact_draft_review import enable_draft_review

    if review_scope is not None:
        enable_draft_review(
            folder, org_id=str(review_scope.org_id), enabled_by=str(review_scope.user_id)
        )
    return _current_revision(folder, metadata, artifact_id)


@router.post("/workspace/{project_ref}/{artifact_id}/comments-access")
async def enable_artifact_comments(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
    request: Request = None,
) -> CommentsAccessResponse:
    """Turn on draft comments for the artifact's owner.

    Owner-only. In org mode this mints the owner's own draft comment rule and
    marks a private conversation workspace as reviewable. Neither shares the
    artifact: a co-member still needs its own sharing to include them. A
    reviewer's client calls the `review` GET above instead.

    Local tenancy provisions nothing. Its comment routes keep the threads in the
    artifact's own folder (`LocalArtifactComments`), which finds the artifact
    only among the caller's artifacts roots, so the owner is the one person who
    reaches them.
    """
    await require_product_permission(scope, "artifact.manage")
    from cowork.services.artifact_access import (
        ArtifactAccessUnavailable,
        provision_draft_review_access,
    )
    from cowork.services.artifact_authorization_identity import ensure_authorization_key
    from cowork.services.artifact_identity import artifact_key
    from cowork.services.projects import path_in_comparison_sandbox

    source, folder, metadata, capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    # Nothing leaves a model comparison until the user continues with a side.
    if path_in_comparison_sandbox(folder):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Sharing is off while models are being compared. Continue with this side to share it.",
        )
    capabilities = await _current_capabilities(scope, capabilities, org_bearer=caller_bearer(request))
    review_scope = None
    if scope.org_mode:
        # `_owner_workspace` already refused anyone but the owner, so the owner is
        # the caller; resolving it again would only repeat that query.
        owner_user_id = str(scope.user_id) if scope.user_id else None
        try:
            canonical_key = await run_in_threadpool(
                ensure_authorization_key,
                artifact_id,
                scope,
                owner_user_id=owner_user_id,
            )
            await provision_draft_review_access(
                canonical_key.split("/", 1)[1],
                scope,
                owner_user_id=owner_user_id,
            )
        except ArtifactAccessUnavailable as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        # The review marker is written below, after the auth rule, never before:
        # the marker is what reopens the folder to co-members on this server, and
        # a rule-less grant would show a draft the comments service then refuses
        # to talk about.
        review_scope = scope
        comments_scope = "organization"
    else:
        comments_scope = "owner"
    current_revision = await run_efs(
        partial(_open_comments, folder, metadata, artifact_id, review_scope=review_scope),
        scope=scope,
    )
    return CommentsAccessResponse(
        # Workspace routes/cards keep the local id. The authenticated comments
        # proxy translates it through the same durable alias used to publish.
        artifact_key=artifact_key(artifact_id),
        scope=comments_scope,
        capabilities=capabilities,
        current_revision=current_revision,
    )


def _revision_content_url(project_ref: str, artifact_id: str, revision_id: str) -> str:
    """Where the app fetches a document revision's bytes (the route below)."""
    return (
        f"/api/v1/artifacts/workspace/{quote(project_ref, safe='')}/{quote(artifact_id, safe='')}"
        f"/revisions/{quote(revision_id, safe='')}/content"
    )


@router.get("/workspace/{project_ref}/{artifact_id}/revisions/{revision_id}")
async def artifact_revision(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    revision_id: str,
    scope: ScopeDep,
):
    """One revision with its text. A document's revision has no text: it
    answers with its metadata and ``contentUrl``, where the viewer's document
    preview fetches the bytes of that version."""
    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        revision = await run_efs(partial(revision_with_content, folder, revision_id), scope=scope)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except RevisionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if is_document(revision.get("path")):
        return {**revision, "contentUrl": _revision_content_url(project_ref, artifact_id, revision["id"])}
    return revision


@router.get("/workspace/{project_ref}/{artifact_id}/revisions/{revision_id}/content")
async def artifact_revision_content(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    revision_id: str,
    scope: ScopeDep,
):
    """The saved bytes of a document revision, owner-authorized as the
    revision GET is, with the file's Content-Type. Never cached: the bytes
    are a private draft. A text revision answers 422 (its text is in the
    revision GET)."""
    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        found = await run_efs(partial(revision_content, folder, revision_id), scope=scope)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except RevisionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(content=found.data, media_type=found.content_type, headers=_DRAFT_RESPONSE_HEADERS)


#: Every file the API origin serves out of a revision: no script in it runs
#: with the API's origin, whatever its type, and the type is never guessed.
_REVISION_FILE_HEADERS = {**_DRAFT_RESPONSE_HEADERS, "Content-Security-Policy": "sandbox"}


@router.get("/workspace/{project_ref}/{artifact_id}/revisions/{revision_id}/files/{rel_path:path}")
async def artifact_revision_file(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    revision_id: str,
    rel_path: str,
    scope: ScopeDep,
):
    """One file of a multi-file page as it was at a revision (ENG-5509): the
    page itself or one of its images, styles, scripts or data files, so an
    earlier version (a chat card, the comparison view, the history) shows with
    the files it had, not today's.

    Owner-authorized as the revision GET is. Only bundle paths are served
    (anton's allowlist; no ``..``, dot or internal names); a revision recorded
    before ENG-5509 serves today's file under the same rules. Every answer has
    its real media type, ``nosniff``, ``Content-Security-Policy: sandbox`` and
    no caching: these bytes come from the API's own origin, so they are only
    ever data for the app (which inlines them into a sandboxed preview),
    never a page that runs here.
    """
    return await revision_file_response(scope, project_ref, artifact_id, revision_id, rel_path)


async def revision_file_response(
    scope: TenantScope, project_ref: str, artifact_id: str, revision_id: str, rel_path: str
) -> Response:
    """The body of ``artifact_revision_file``, shared with the preview listener."""
    source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        found = await run_efs(
            partial(
                artifact_bundle.run_trusted, source, folder,
                revision_file, folder, metadata, revision_id, rel_path,
            ),
            scope=scope,
        )
    except (FileNotFoundError, artifact_bundle.BundleUnavailable) as exc:
        detail = _not_found_detail(exc) if isinstance(exc, FileNotFoundError) else "Revision file not found"
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=detail) from exc
    except RevisionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    headers = dict(_REVISION_FILE_HEADERS)
    if found.current:
        # A revision from before ENG-5509 recorded its page alone: this file
        # is today's, which the app may label as such.
        headers["X-Cowork-Revision-File"] = "current"
    return Response(content=found.data, media_type=found.content_type, headers=headers)


@router.get("/workspace/{project_ref}/{artifact_id}/files")
async def artifact_bundle_files(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
):
    """The files that make up the artifact (ENG-5509): for a page, its bundle
    (the page first, then every file beside it that anton's rules allow: what
    a download zips, a version keeps and a publish sends); for anything else,
    its primary file alone.

    ``{"multi_file": bool, "files": [{"path", "size", "sha256", "media_type"}],
    "total_bytes": int}``. 413 when the folder is over a bundle cap (500
    files, 15 MB per file, 50 MB in all), 404 when it has no file.
    """
    source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        return await run_efs(
            partial(artifact_bundle.run_trusted, source, folder, artifact_bundle.list_files, folder, metadata),
            scope=scope,
        )
    except artifact_bundle.BundleTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except (artifact_bundle.BundleUnavailable, OSError) as exc:
        # OSError: a link where the folder or a file should be (ELOOP), or
        # one gone since the lookup.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found") from exc


@router.get("/workspace/{project_ref}/{artifact_id}/download")
async def download_artifact(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    scope: ScopeDep,
    download_format: Literal["auto", "zip", "page"] = Query(default="auto", alias="format"),
):
    """The artifact as a file to save (ENG-5509).

    ``auto``: a ``<slug>.zip`` of the page's bundle when it has more than the
    page, else the page alone (``<slug>.html``, or the primary's own suffix
    for a document). ``zip`` always zips; ``page`` is the primary file alone.
    The zip is anton's (sorted, fixed timestamps, names from the listing
    only), built within the bundle caps and streamed. 413 over a cap.
    """
    source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        download = await run_efs(
            partial(
                artifact_bundle.run_trusted, source, folder,
                artifact_bundle.build_download, folder, metadata, download_format,
            ),
            scope=scope,
        )
    except artifact_bundle.BundleTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except (artifact_bundle.BundleUnavailable, OSError) as exc:
        # OSError: a link where the folder or a file should be (ELOOP), or
        # one gone since the lookup.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found") from exc
    return StreamingResponse(
        artifact_bundle.iter_body(download.body),
        media_type=download.media_type,
        headers={
            **_DRAFT_RESPONSE_HEADERS,
            # An attachment, and never a page that runs on the API's origin.
            "Content-Security-Policy": "sandbox",
            "Content-Disposition": attachment_disposition(download.filename),
            "Content-Length": str(download.size),
        },
        background=BackgroundTask(download.body.close),
    )


@router.post(
    "/workspace/{project_ref}/{artifact_id}/revisions/{revision_id}/restore",
    dependencies=[Depends(require(WindowProof))],
)
async def restore_artifact_revision(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    revision_id: str,
    body: _RestoreBody,
    scope: ScopeDep,
):
    await require_product_permission(scope, "artifact.manage")
    source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        actor_id = str(scope.user_id) if scope and scope.user_id else None
        saved = await run_efs(
            partial(
                artifact_bundle.run_trusted,
                source,
                folder,
                restore_revision,
                folder,
                metadata,
                artifact_id,
                revision_id,
                expected_revision_id=body.expectedRevisionId,
                actor_id=actor_id,
            ),
            scope=scope,
        )
        if saved["revision"]["id"] != body.expectedRevisionId and saved["path"] not in INLINE_PAGE_FILES:
            await _sync_live_artifact(scope, folder, project_id=source.project_id)
        return saved
    except RevisionConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": str(exc), "currentRevision": exc.current},
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except (RevisionValidationError, TimeoutError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/workspace/{project_ref}/{artifact_id}/agent-repairs", dependencies=[Depends(require(WindowProof))])
async def request_agent_repair(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    body: _AgentRepairBody,
    scope: ScopeDep,
):
    await require_product_permission(scope, "artifact.manage")
    await require_product_permission(scope, "product.execute")
    _source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    # Before the repair is queued, so the end of the conversation's turn
    # checks this folder; a failed write queues nothing.
    from cowork.services.queued_repairs import record_queued_repair, take_back_queued_repair

    added_row = await run_db(
        partial(record_queued_repair, conversation_id=body.conversationId, slug=folder.name), scope=scope
    )
    try:
        try:
            return await run_efs(
                partial(
                    create_agent_repair,
                    folder,
                    metadata,
                    artifact_id,
                    expected_revision_id=body.expectedRevisionId,
                    comment_thread_id=body.commentThreadId,
                    selector=body.selector,
                    thread=[entry.model_dump() for entry in body.thread],
                    conversation_id=str(body.conversationId),
                    preview_errors=body.previewErrors,
                ),
                scope=scope,
            )
        except (FilesystemBusy, RevisionConflict, RepairAlreadyPending, RevisionValidationError, TimeoutError):
            # Refused before anything was queued.
            await take_back_queued_repair(conversation_id=body.conversationId, row_id=added_row, scope=scope)
            raise
    except RevisionConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": str(exc), "currentRevision": exc.current},
        ) from exc
    except RepairAlreadyPending as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": str(exc),
                "repairId": exc.repair.get("id"),
                "commentThreadId": exc.repair.get("commentThreadId"),
            },
        ) from exc
    except (RevisionValidationError, TimeoutError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/workspace/{project_ref}/{artifact_id}/agent-repairs/{repair_id}")
async def get_agent_repair(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    repair_id: str,
    scope: ScopeDep,
):
    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        return await run_efs(partial(agent_repair_detail, folder, repair_id), scope=scope)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except RevisionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/workspace/{project_ref}/{artifact_id}/agent-repairs/release",
    dependencies=[Depends(require(WindowProof))],
)
async def release_agent_repairs_for_comment(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    body: _RepairReleaseBody,
    scope: ScopeDep,
):
    """Release the repairs waiting on a comment thread the owner resolved.

    This lives on the workspace router rather than the comments one because
    the comments route forwards to inference in org mode and carries no tenant
    scope, so only here can one call serve both desktop and cloud.
    """
    await require_product_permission(scope, "artifact.manage")
    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        released = await run_efs(
            partial(
                release_repairs_for_comment, folder, body.commentThreadId,
            ),
            scope=scope,
        )
        return {"released": released}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except (RevisionValidationError, TimeoutError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/workspace/{project_ref}/{artifact_id}/agent-repairs/{repair_id}/cancel",
    dependencies=[Depends(require(WindowProof))],
)
async def cancel_queued_agent_repair(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    repair_id: str,
    scope: ScopeDep,
    body: _RepairCancelBody | None = None,
):
    """Release a queued repair, or discard a ready one the owner is done with."""
    await require_product_permission(scope, "artifact.manage")
    _source, folder, _metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        return await run_efs(
            partial(
                cancel_agent_repair,
                folder,
                repair_id,
                discard_ready=bool(body and body.discardReady),
            ),
            scope=scope,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except RevisionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/workspace/{project_ref}/{artifact_id}/agent-repairs/{repair_id}/decision",
    dependencies=[Depends(require(WindowProof))],
)
async def decide_agent_repair(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    repair_id: str,
    body: _RepairDecisionBody,
    scope: ScopeDep,
):
    await require_product_permission(scope, "artifact.manage")
    source, folder, metadata, _capabilities = await _owner_workspace(
        scope, project_ref, artifact_id
    )
    try:
        actor_id = str(scope.user_id) if scope and scope.user_id else None
        return await run_efs(
            partial(
                artifact_bundle.run_trusted,
                source,
                folder,
                finalize_agent_repair,
                folder,
                metadata,
                artifact_id,
                repair_id,
                body.status,
                actor_id=actor_id,
                expected_head_revision_id=body.expectedHeadRevisionId,
            ),
            scope=scope,
        )
    except RevisionConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": str(exc), "currentRevision": exc.current},
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except RevisionValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _primary_rel_path(folder: Path, primary: Path | None) -> str:
    """The primary file's path inside ``folder``, as the draft link names it."""
    if primary is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="This artifact has no previewable file.",
        )
    try:
        return primary.resolve(strict=False).relative_to(folder.resolve(strict=False)).as_posix()
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact file not found",
        ) from exc


def _draft_link_file_parts(folder: Path, metadata: ArtifactMetadata) -> tuple[str, ...]:
    """Name the draft's primary file for the link.

    Blocking (path resolution on the file store), so the endpoint runs it in
    the lookup's file store thread.
    """
    return _draft_file_parts(_primary_rel_path(folder, _artifact_primary(folder, metadata)), metadata)


class _DraftLinkBody(BaseModel):
    revision: str | None = Field(default=None, min_length=1, max_length=80)
    # A file of the draft to link to instead of its primary, such as one of a
    # video's variants or its poster, for a <video> or <img> that can't send
    # the bearer (ENG-6072). Checked as the /drafts route checks a path.
    path: str | None = Field(default=None, min_length=1, max_length=1000)


def _link_file_parts(found, path: str | None) -> tuple[str, ...]:
    """The linked file: ``path`` when the request names one, else the primary."""
    if path is not None:
        return _draft_file_parts(path, found.metadata)
    return _draft_link_file_parts(found.folder, found.metadata)


@router.post("/drafts/{project_ref}/{artifact_id}/link", dependencies=[Depends(require(WindowProof))])
async def create_draft_link(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    # Spell out the dependency so SAST does not treat the server-derived
    # scope (and the artifact roots it discovers) as an HTTP parameter.
    scope: TenantScope = Depends(get_tenant_scope),
    # Annotated, so a direct call (the tests') gets None, not a FieldInfo.
    body: Annotated[_DraftLinkBody | None, Body()] = None,
):
    """A 30-minute signed link to this draft on the draft host.

    On a desktop launch the link points at the preview listener instead
    (cowork/preview_host): no expiry, and with ``revision`` at that
    revision's files.

    The same access check as ``serve_private_draft``: the owner, or a same-org
    reviewer the owner granted. The link carries the caller's identity and
    points at the primary file; its relative assets reuse the token. The web
    app asks for a new link on every open, reload and "open in a browser tab",
    so nothing caches or reuses one.

    ``path`` names another file of the draft (a video variant, a poster); the
    link is to that file, with the same expiry and checks. A video on the
    draft host is served with Range, so a ``<video src>`` can seek.
    """
    path = body.path if body else None
    if path is not None and body is not None and body.revision:
        raise HTTPException(status_code=422, detail="A link names a revision or a path, not both.")
    if current_preview_listener() is not None:
        return await _desktop_draft_link(project_ref, artifact_id, scope, body.revision if body else None, path)
    settings = get_app_settings()
    if not settings.draft_links_enabled():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Draft links are not available",
        )
    if not scope.user_id or not scope.org_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")
    project_selector, artifact_selector = _draft_selectors(project_ref, artifact_id)
    # A reviewer may open the draft, so its primary file is named in the
    # lookup's own file store call.
    _artifact, parts = await review_artifact_and_read(
        scope,
        project_selector,
        artifact_selector,
        read=lambda found: _link_file_parts(found, path),
    )
    now = int(time.time())
    token = issue_draft_token(
        env=default_draft_env_label(),
        sub=str(scope.user_id),
        org=str(scope.org_id),
        proj=project_selector,
        art=artifact_selector,
        keys=settings.draft_link_keyring(),
        kid=settings.draft_link_kid,
        now=now,
    )
    # Counted at WARNING so LOG_LEVEL=WARNING deployments keep it during the
    # rollout. The link itself is never logged.
    logger.warning("Draft link issued", extra={"event": "draft_link_issued"})
    url = f"{settings.draft_link_origin()}/_t/{token}/{quote('/'.join(parts), safe='/')}"
    return JSONResponse(
        {"url": url, "expiresAt": now + DRAFT_TTL_SECONDS},
        headers={"Cache-Control": "no-store"},
    )


async def _desktop_draft_link(
    project_ref: str, artifact_id: str, scope: TenantScope, revision: str | None, path: str | None = None,
):
    project_selector, artifact_selector = _draft_selectors(project_ref, artifact_id)
    if revision:
        # Owner only, as the revision routes are. The page path comes from the
        # revision's manifest: today's primary may be gone or renamed.
        source, folder, _metadata, _caps = await _owner_workspace(scope, project_ref, artifact_id)
        try:
            path = await run_efs(
                partial(artifact_bundle.run_trusted, source, folder, revision_page_path, folder, revision),
                scope=scope,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
        except RevisionValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        ref = {"proj": project_selector, "art": artifact_selector, "rev": revision}
        url = preview_url("revision", ref, tuple(path.split("/")))
    else:
        _artifact, parts = await review_artifact_and_read(
            scope,
            project_selector,
            artifact_selector,
            read=lambda found: _link_file_parts(found, path),
        )
        url = preview_url("draft", {"proj": project_selector, "art": artifact_selector}, parts)
    if url is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft links are not available")
    return JSONResponse({"url": url}, headers={"Cache-Control": "no-store"})


@router.get("/drafts/{project_ref}/{artifact_id}/{rel_path:path}")
async def serve_private_draft(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    rel_path: str,
    request: Request,
    # Spell out the dependency so SAST does not treat the server-derived
    # scope (and the artifact roots it discovers) as an HTTP parameter.
    scope: TenantScope = Depends(get_tenant_scope),
    download: Annotated[bool, Query()] = False,
    sec_fetch_dest: Annotated[str, Header()] = "",
    range_header: Annotated[str, Header(alias="range")] = "",
    if_range: Annotated[str, Header()] = "",
):
    """Authenticated draft preview with project/org containment and relative assets.

    Open to a reviewer as well as the owner, but only through the review
    lookup (`review_artifact_and_read`): a co-member's draft is reachable here
    solely because its owner granted same-org review on that one artifact.

    ``?download=1`` returns the same bytes as an attachment (ENG-2044). On an
    org deployment this is the ONLY way to obtain a non-HTML artifact: the
    stateless ``/serve`` route is desktop-only there, and autopublish skips
    anything that is not HTML/Markdown. Authorization is unchanged — a review
    grant already lets its holder read every byte through the preview, so the
    header changes how the response is labelled, not who may read it.
    ``Annotated[..., Query()] = False`` rather than ``= Query(False)`` so a
    direct call (the tests') gets a real ``False``, not the ``Query`` object.
    The effective flag below also folds in ``wants_download(request)``, the
    same predicate `/serve` and `/preview-asset` use, so all three routes
    agree on what a raw query string like ``?download=0`` means; a direct
    call still controls the outcome through the keyword argument, since its
    bare ``request`` carries no query string of its own.

    PDFs: ``sec_fetch_dest`` (the request's Sec-Fetch-Dest) picks the viewer
    page for a frame navigating to a PDF. On desktop the preview frame has an
    opaque origin and Electron adds the bearer to every request it makes, so
    this route answers the viewer's files and PDFs with
    ``Access-Control-Allow-Origin: *`` and gives the shim the viewer's
    address; any desktop draft page can then read the PDFs of the user's other
    drafts, which is accepted. In org mode this route serves only the legacy
    srcdoc path, where nothing is replaced: it serves no viewer files and
    answers a PDF with its bytes, as before.

    A video (``.mp4``, ``.webm``) answers its ``Range`` header with the bytes
    asked for (``_draft_file_response``), so the viewer's player can seek.
    """
    project_selector, artifact_selector = _draft_selectors(project_ref, artifact_id)
    desktop = get_app_settings().tenancy_mode != "org"
    pdf_assets = None
    if desktop:
        from cowork.services.artifacts import draft_url_for

        pdf_assets = draft_url_for(
            project_id=None if project_selector == "local" else project_selector,
            artifact_id=artifact_selector,
            rel_path=pdf_viewer.ASSET_PREFIX,
        )
    # A reviewer may read every file of the draft, so the path checks and the
    # open run in the lookup's own file store call.
    _artifact, response = await review_artifact_and_read(
        scope,
        project_selector,
        artifact_selector,
        read=partial(
            _draft_file_response,
            rel_path=rel_path,
            scope=scope,
            comment_layer=comment_layer_version(request),
            download=download or wants_download(request),
            pdf_assets=pdf_assets,
            cors=desktop,
            dest=sec_fetch_dest.strip().lower(),
            http_range=range_header,
            if_range=if_range,
        ),
    )
    return response
