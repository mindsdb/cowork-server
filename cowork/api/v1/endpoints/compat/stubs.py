"""Compat stub endpoints.  # SHIM:client-compat

These exist solely so the Cowork renderer doesn't 404 on endpoints that
haven't been migrated to cowork-server yet. Each returns a safe empty
response. Replace with real implementations as they're ported over.
"""
from __future__ import annotations

import logging
import mimetypes
import os
import shutil
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from cowork.api.body_limits import UploadFormRoute
from cowork.api.v1.permissions import AuthenticatedInOrgMode, OpenByDesign, WindowProof, require
from cowork.common.logger import log_context
from cowork.db.scoped import MissingTenantScopeError, ScopedSession, ScopedSessionDep, TenantScopeDep
from cowork.db.units import FilesystemBusy, run_db, run_efs_unit
from cowork.schemas.files import AttachmentMoveResponse
from cowork.services.artifact_roots import CONVERSATIONS_DIRNAME
from cowork.services.project_file_view import NOT_A_PROJECT_FILE_NAME, ordinary_path
from cowork.services.upload_types import UnsupportedFileType

logger = logging.getLogger(__name__)

# ── Integrations ─────────────────────────────────────────────────────

integrations_router = APIRouter()


# OpenByDesign, standalone reason: both routes below return a hardcoded stub
# value, ignoring their input entirely — there is nothing caller identity
# could change or expose.
@integrations_router.get("", dependencies=[Depends(require(OpenByDesign))])
def list_integrations():
    return []


@integrations_router.post("/{service}/oauth/start", dependencies=[Depends(require(OpenByDesign))])
def oauth_start(service: str, body: dict[str, Any] | None = None):
    return {"url": None, "error": "OAuth not yet available in cowork-server"}


# ── Attachments ──────────────────────────────────────────────────────
# TODO(migration): Per MIGRATION.md, attachments should be removed.
# The client should upload via POST /v1/files/ and reference files as
# input_file content blocks in the Responses request input field.
# These endpoints exist as a compat bridge for the current client.

# AuthenticatedInOrgMode, declared explicitly: ScopedSessionDep already fails
# closed on its own (MissingTenantScopeError -> 401, cowork/db/scoped.py)
# whenever org mode has no org in scope. Declaring it too makes the
# requirement visible to a route walker instead of something only
# discoverable by reading scoped.py.
attachments_router = APIRouter(route_class=UploadFormRoute, dependencies=[Depends(require(AuthenticatedInOrgMode))])


def _attachment_purpose(project_name: str, session_id: str) -> str:
    # `project_name` is still part of the client-facing route but is
    # deliberately ignored: purposes are keyed by conversation id only, so a
    # project rename can't strand attachments (ENG-338).
    from cowork.services.files import attachment_purpose
    return attachment_purpose(session_id)


def _to_attachment(file) -> dict:
    """Legacy FileAttachment shape the rail's Task Uploads rows render
    (name / mime / size + ISO timestamps). Returning the OpenAI-style
    FileResponse here (filename / bytes / epoch-seconds) left the rows
    showing raw file ids and a 1970s age (ENG-264)."""
    created = file.created_at.isoformat() if file.created_at else None
    return {
        "id": str(file.id),
        "name": file.filename,
        "mime": file.content_type,
        "size": file.size,
        "created_at": created,
        # File rows are immutable once uploaded — created is updated.
        "updated_at": created,
        "purpose": file.purpose,
    }


@attachments_router.get("/{project_name}/{session_id}")
def list_attachments(
    project_name: str,
    session_id: str,
    scoped: ScopedSessionDep,
    ids: list[str] | None = Query(default=None),
):
    from cowork.services.files import FileService
    rows = FileService(scoped).list_file_rows(purpose=_attachment_purpose(project_name, session_id))
    if ids:
        wanted = {str(i) for i in ids}
        rows = [r for r in rows if str(r.id) in wanted]
    return [_to_attachment(r) for r in rows]


async def _delete_saved_attachments(saved: list[dict], *, scope) -> None:
    from cowork.services.files import FileService
    for attachment in saved:
        file_id = UUID(attachment["id"])
        try:
            await run_efs_unit(lambda session, file_id=file_id: FileService(session).delete_file(file_id), scope=scope)
        except Exception:
            logger.exception("Could not remove attachment %s of a refused upload", file_id)


@attachments_router.post("/{project_name}/{session_id}/upload", dependencies=[Depends(require(WindowProof))])
async def upload_attachment(
    project_name: str,
    session_id: str,
    scope: TenantScopeDep,
    files: list[UploadFile] = File(...),
):
    from cowork.services.files import save_upload
    if ":" in session_id:
        # Real clients mint UUIDs (or the legacy timestamp format) — neither
        # contains a colon. Rejecting colon-bearing ids keeps every
        # "attachment:{session_id}" tag unambiguously parseable by the
        # legacy-format rekey in cowork.db.migrations (ENG-338).
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="session_id must not contain ':'",
        )
    purpose = _attachment_purpose(project_name, session_id)
    results = []
    for f in files:
        try:
            saved = await save_upload(f, purpose=purpose, scope=scope)
            results.append(_to_attachment(saved))
        except UnsupportedFileType as exc:
            # A refused request saves nothing, so drop the files it already saved.
            await _delete_saved_attachments(results, scope=scope)
            raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=exc.detail) from exc
        except MissingTenantScopeError:
            raise  # auth problem — the app-level handler answers 401
        except (FilesystemBusy, PoolTimeoutError):
            raise  # busy file store or database: the app-level handlers answer 503
        except Exception as exc:
            # Previously any failure here surfaced as an opaque 500 with no
            # server log (e.g. an over-long `purpose` failing model
            # validation — see the files.purpose width fix). Log the real
            # cause and return an actionable error instead of a bare crash.
            logger.exception(
                "Attachment upload failed (project=%s file=%s)",
                project_name, getattr(f, "filename", "?"),
                extra=log_context(conversation_id=session_id),
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to store attachment '{getattr(f, 'filename', '')}'.",
            ) from exc
    return results


@attachments_router.delete("/{attachment_id}", dependencies=[Depends(require(WindowProof))])
async def delete_attachment(attachment_id: UUID, scope: TenantScopeDep):
    from cowork.services.files import FileService
    await run_efs_unit(lambda session: FileService(session).delete_file(attachment_id), scope=scope)
    return {"ok": True}


@attachments_router.delete("/{project_name}/{session_id}/{attachment_id}", dependencies=[Depends(require(WindowProof))])
async def delete_attachment_scoped(
    project_name: str,
    session_id: str,
    attachment_id: UUID,
    scope: TenantScopeDep,
):
    from cowork.services.files import FileService
    await run_efs_unit(lambda session: FileService(session).delete_file(attachment_id), scope=scope)
    return {"ok": True}


@attachments_router.get("/{project_name}/{session_id}/{attachment_id}/raw")
async def attachment_raw(
    project_name: str,
    session_id: str,
    attachment_id: UUID,
    scope: TenantScopeDep,
):
    from cowork.api.v1.efs_file_response import EfsFileResponse
    from cowork.services.files import FileService
    # The row only: the response opens the file itself on the file store's
    # threads, and answers 404 when its bytes are gone.
    try:
        stored = await run_db(lambda session: FileService(session).stored_file(file_id=attachment_id), scope=scope)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    # Inline, not attachment: the rail's row click opens this URL in a
    # browser tab expecting the file to RENDER (image/pdf/text). The
    # default attachment disposition silently downloads instead, which
    # reads as "open does nothing" (ENG-264).
    return EfsFileResponse(
        stored.path,
        scope=scope,
        media_type=stored.content_type,
        filename=stored.filename,
        content_disposition_type="inline",
    )


#: Project-root names the server owns. `.anton` holds instructions, memory and
#: skill drafts; `conversations` holds every member's private workspace. An
#: attachment named for either is refused before anything is copied, rather
#: than moved under another name.
_RESERVED_PROJECT_ROOT_NAMES = frozenset({".anton", CONVERSATIONS_DIRNAME})


def _attachment_name(filename: str | None) -> str:
    """A moved attachment's own filename, as its last path part."""
    return os.path.basename(filename or "upload").strip() or "upload"


def _project_destination_name(filename: str | None) -> str:
    """The project-root filename a moved attachment lands on: its own name
    with any leading dots taken off. A hidden name is a project file the
    project's listing hides and no cloud turn reads, so `.budget.csv` lands
    as `budget.csv`, as a name already taken lands under a new one."""
    return _attachment_name(filename).lstrip(".").strip() or "upload"


def _unique_project_target(project_dir: Path, filename: str) -> Path:
    safe_name = _project_destination_name(filename)
    target = project_dir / safe_name
    if not target.exists():
        return target
    stem = target.stem or "upload"
    suffix = target.suffix
    for i in range(2, 10_000):
        candidate = project_dir / f"{stem}-{i}{suffix}"
        if not candidate.exists():
            return candidate
    raise HTTPException(status_code=409, detail="Could not choose a unique project filename")


@attachments_router.post(
    "/{project_name}/{session_id}/{attachment_id}/move-to-project", response_model=AttachmentMoveResponse,
    dependencies=[Depends(require(WindowProof))],
)
async def move_attachment_to_project(
    project_name: str,
    session_id: str,
    attachment_id: UUID,
    scope: TenantScopeDep,
):
    # The copy into the project and the attachment's delete run together, as
    # one unit on the file store's threads.
    return await run_efs_unit(
        partial(_move_attachment_to_project, project_name=project_name, attachment_id=attachment_id),
        scope=scope,
    )


def _move_attachment_to_project(
    scoped: ScopedSession, *, project_name: str, attachment_id: UUID
) -> AttachmentMoveResponse:
    from cowork.services.files import FileService
    from cowork.services.projects import ProjectService

    try:
        project = ProjectService(scoped).get_project_by_name(project_name)
        stored = FileService(scoped).get_file_content(attachment_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    # Settled before anything is copied or deleted, so a refused move keeps
    # the attachment.
    attachment_name = _attachment_name(stored.filename)
    if scoped.scope.org_mode and attachment_name in _RESERVED_PROJECT_ROOT_NAMES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"The {attachment_name} project namespace is reserved",
        )
    # A cloud turn's agent reads a project's ordinary files only, so a name
    # that is still not ordinary at the project's root is refused rather
    # than moved where no turn reads it.
    if scoped.scope.org_mode and not ordinary_path((_project_destination_name(stored.filename),)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=NOT_A_PROJECT_FILE_NAME)

    project_dir = Path(project.path)
    project_dir.mkdir(parents=True, exist_ok=True)
    target = _unique_project_target(project_dir, stored.filename)
    shutil.copy2(stored.path, target)
    FileService(scoped).delete_file(attachment_id)
    return AttachmentMoveResponse(
        ok=True,
        project_path=target.name,
        absolute_path=str(target),
        content_type=stored.content_type or mimetypes.guess_type(str(target))[0] or "application/octet-stream",
    )


# ── Scratchpad ───────────────────────────────────────────────────────

scratchpad_router = APIRouter()


# OpenByDesign, standalone reason: hardcoded stub response, nothing to expose.
@scratchpad_router.post("/cancel", dependencies=[Depends(require(OpenByDesign))])
def cancel_scratchpad():
    return {"ok": True}


