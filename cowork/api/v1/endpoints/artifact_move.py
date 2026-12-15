"""Moving an artifact from Cowork Desktop to the person's Cowork Cloud (ENG-4938).

Two halves, one per deployment (cowork.services.artifact_move has the rules):

- The desktop's ``POST /artifacts/move-to-cloud/preview`` and
  ``POST /artifacts/move-to-cloud``: desktop only, with the window proof,
  since they send the person's files off the machine as them and then remove
  the local folder. Owner-only, as every source change is.
- The cloud's ``POST /artifacts/import``: org mode only, the caller's own
  project, ``artifact.manage``. It is the route the desktop's move calls
  through the cloud pass-through's allowlist (``artifacts``).
"""

from __future__ import annotations

import json
import logging
from functools import partial
from pathlib import PurePosixPath
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import Field

from cowork.api.v1.artifact_scope import review_artifact_for_request
from cowork.api.v1.permissions import AuthenticatedInOrgMode, DesktopOnly, WindowProof, require
from cowork.db.scoped import TenantScope, get_tenant_scope
from cowork.db.units import run_db, run_efs, run_efs_unit
from cowork.schemas.base import CamelRequest, CamelResponse
from cowork.services.artifact_bundle import BundleFile, CopyRefused, check_name
from cowork.services.artifact_move import (
    MOVE_CAPS,
    PUBLISHED_MAX_BYTES,
    ImportConflict,
    check_moved_paths,
    datasource_names,
    finish_move,
    from_desktop_project_id,
    guess_content_type,
    list_own_pages,
    live_link,
    moved_artifact_id,
    pin_for_move,
    project_holds_artifact,
    proven_published,
    published_entries,
    record_moved_sharing,
    remove_moved_artifact,
    send_to_cloud,
    write_moved_artifact,
)
from cowork.services.artifact_permissions import require_artifact_owner
from cowork.services.cloud_proxy import CloudRefused, cloud_api_base, held_session_token
from cowork.services.product_permissions import require_product_permission

logger = logging.getLogger(__name__)

router = APIRouter()


def _refused(status_code: int, code: str, message: str) -> JSONResponse:
    return CloudRefused(status_code, code, message).response()


def _artifact_id(value: str) -> str:
    from anton.core.artifacts.models import canonical_artifact_id

    try:
        return canonical_artifact_id(value)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found") from None


# ── the desktop's half ───────────────────────────────────────────────────────


class MoveRequest(CamelRequest):
    project_id: str = Field(min_length=1, max_length=255)
    artifact_id: str = Field(min_length=1, max_length=64)
    cloud_project_id: UUID | None = None


class MovePreview(CamelResponse):
    files: int
    bytes: int
    left_behind: list[str]
    local_connectors: list[str]
    published: bool
    link: str | None


class MoveResult(CamelResponse):
    cloud_project_id: str
    artifact_id: str
    slug: str
    link: str | None
    # False only when the cloud took the artifact but the local folder could
    # not be removed; the person then has both until they delete the local one.
    local_removed: bool = True


async def _pinned_own_artifact(scope: TenantScope, body: MoveRequest):
    """Pin the caller's own artifact for a move, after the cloud checks that
    need no file store work: no cloud, or no session, answers before anything
    is read."""
    if cloud_api_base() is None:
        raise CloudRefused(404, "cloud_unavailable", "This desktop has no MindsHub cloud.")
    if held_session_token() is None:
        raise CloudRefused(409, "cloud_sign_in_required", "Sign in to MindsHub to reach your cloud.")
    artifact_id = _artifact_id(body.artifact_id)
    await require_product_permission(scope, "artifact.manage")
    source, folder, _metadata, _is_own = await review_artifact_for_request(scope, body.project_id, artifact_id)
    await run_db(lambda unit: require_artifact_owner(unit, source, folder.name), scope=scope)
    return artifact_id, folder.name, await pin_for_move(
        source=source, folder_name=folder.name, artifact_id=artifact_id, scope=scope
    )


_DESKTOP_MOVE = [Depends(require(DesktopOnly)), Depends(require(WindowProof))]


@router.post("/move-to-cloud/preview", dependencies=_DESKTOP_MOVE, response_model=MovePreview)
async def preview_move_to_cloud(body: MoveRequest, scope: TenantScope = Depends(get_tenant_scope)):
    """What moving this artifact to the cloud would send and leave behind,
    for the dialog the person confirms. Reads only; nothing leaves the machine."""
    try:
        _artifact_id_checked, _slug, move = await _pinned_own_artifact(scope, body)
    except CloudRefused as refused:
        return refused.response()
    except CopyRefused as refusal:
        return _refused(422, "bundle_refused", str(refusal))
    await finish_move(move, remove=False, scope=scope)
    bundle = move.bundle
    link = live_link(bundle.published)
    return MovePreview(
        files=len(bundle.files),
        bytes=sum(len(file.content) for file in bundle.files),
        left_behind=list(bundle.left_behind),
        local_connectors=datasource_names(bundle.files),
        published=link is not None,
        link=link,
    )


@router.post("/move-to-cloud", dependencies=_DESKTOP_MOVE, response_model=MoveResult)
async def move_to_cloud(body: MoveRequest, scope: TenantScope = Depends(get_tenant_scope)):
    """Move this artifact to the person's cloud: send it, and once the cloud
    has it, remove the local folder without taking any page down. Any failure
    before the cloud confirms leaves the folder as it was."""
    try:
        artifact_id, slug, move = await _pinned_own_artifact(scope, body)
    except CloudRefused as refused:
        return refused.response()
    except CopyRefused as refusal:
        return _refused(422, "bundle_refused", str(refusal))
    taken = None
    try:
        cloud_project_id = str(body.cloud_project_id or await from_desktop_project_id())
        taken = await send_to_cloud(move.bundle, cloud_project_id=cloud_project_id, slug=slug)
    except CloudRefused as refused:
        return refused.response()
    finally:
        if taken is None:
            await finish_move(move, remove=False, scope=scope)
    local_removed = True
    try:
        await finish_move(move, remove=True, scope=scope)
    except Exception:
        local_removed = False
        logger.error(
            "An artifact moved to the cloud kept its local folder",
            exc_info=True,
            extra={"event": "artifact_move_local_kept"},
        )
    return MoveResult(
        cloud_project_id=str(taken.get("cloudProjectId") or taken.get("cloud_project_id") or cloud_project_id),
        artifact_id=artifact_id,
        slug=str(taken.get("slug") or slug),
        link=taken.get("link"),
        local_removed=local_removed,
    )


# ── the cloud's half ─────────────────────────────────────────────────────────


class ImportResult(CamelResponse):
    cloud_project_id: str
    artifact_id: str
    slug: str
    link: str | None


async def _read_capped(upload: UploadFile, *, limit: int) -> bytes:
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise CopyRefused(f"a file is larger than {limit} bytes")
    return data


def _record_moved_folder(unit, *, project_id: UUID, slug: str, user_id: str) -> str | None:
    """Record the person as the moved artifact's owner and tell the list the
    shared root holds a folder; the owner actually recorded."""
    from cowork.services.artifact_ownership import record_artifact_owner
    from cowork.services.held_artifact_roots import hold_root

    winner = record_artifact_owner(unit, project_id, slug, user_id, action="desktop_move")
    hold_root(unit, project_id=project_id)
    return winner


def _project_dir(unit, *, project_id: UUID):
    from pathlib import Path

    from cowork.services.projects import ProjectNotFoundError, ProjectService

    try:
        return Path(ProjectService(unit).get_project(project_id).path)
    except ProjectNotFoundError:
        return None


def _sort_time(project_dir, slug: str):
    from cowork.services.artifact_roots import project_artifacts_base
    from cowork.services.artifact_sort_times import id_holder_times

    return id_holder_times(base=project_artifacts_base(str(project_dir)), slugs=[slug]).times


@router.post(
    "/import",
    status_code=status.HTTP_201_CREATED,
    response_model=ImportResult,
    dependencies=[Depends(require(AuthenticatedInOrgMode))],
)
async def import_moved_artifact(
    scope: TenantScope = Depends(get_tenant_scope),
    project_id: UUID = Form(...),
    slug: str = Form(..., min_length=1, max_length=255),
    paths: str = Form(...),
    files: list[UploadFile] = File(...),
    published: UploadFile | None = File(None),
):
    """Take an artifact a person moves from their desktop into their own cloud
    project, under its own id, as theirs. The files are checked as the desktop
    checked them, content safety runs where it is on, and the publish record
    keeps only pages this person's publisher list confirms."""
    if not scope.org_mode:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="not available outside org deployments")
    await require_product_permission(scope, "artifact.manage")
    from cowork.services.content_safety import ContentSafetySettings, check_file_bytes

    try:
        check_name(slug, path=PurePosixPath(slug))
        if slug.startswith("."):
            raise CopyRefused(f"{slug} has a name the copy refuses")
        try:
            listed_paths = json.loads(paths)
        except ValueError:
            raise CopyRefused("the file list doesn't parse") from None
        if not isinstance(listed_paths, list) or not all(isinstance(p, str) for p in listed_paths):
            raise CopyRefused("the file list doesn't parse")
        checked = check_moved_paths(listed_paths)
        if len(files) != len(checked):
            raise CopyRefused("the files don't match the file list")
        bundle: list[BundleFile] = []
        total = 0
        for path, upload in zip(checked, files, strict=True):
            data = await _read_capped(upload, limit=MOVE_CAPS.file_bytes)
            total += len(data)
            if total > MOVE_CAPS.total_bytes:
                raise CopyRefused(f"the artifact's files are larger than {MOVE_CAPS.total_bytes} bytes")
            bundle.append(BundleFile(path, data))
        artifact_id = moved_artifact_id(bundle)
        published_bytes = await _read_capped(published, limit=PUBLISHED_MAX_BYTES) if published else None
    except CopyRefused as refusal:
        return _refused(422, "bundle_refused", str(refusal))

    if ContentSafetySettings().required:
        for file in bundle:
            await check_file_bytes(
                file.content, content_type=guess_content_type(file.path), purpose="input", scope=scope
            )

    entries = published_entries(published_bytes)
    kept: dict = {}
    if entries:
        try:
            kept = proven_published(entries, await list_own_pages(scope))
        except Exception:
            logger.warning("Could not read the person's publisher list for a move", exc_info=True)
            return _refused(502, "publisher_unavailable", "Your published pages couldn't be checked. Try again.")
    kept_record = json.dumps(kept).encode() if kept else None

    project_dir = await run_db(partial(_project_dir, project_id=project_id), scope=scope)
    if project_dir is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
    # Reads every root's folders, so on the file store's threads.
    if await run_efs_unit(
        partial(project_holds_artifact, project_id=project_id, artifact_id=artifact_id), scope=scope
    ):
        return _refused(409, "artifact_already_in_cloud", "This artifact is already in that cloud project.")

    name = await run_efs(
        partial(write_moved_artifact, project_dir, slug=slug, files=bundle, published=kept_record), scope=scope
    )
    try:
        winner = await run_db(
            partial(_record_moved_folder, project_id=project_id, slug=name, user_id=str(scope.user_id)), scope=scope
        )
        if winner != str(scope.user_id):
            raise ImportConflict("Another writer claimed the moved artifact's folder")
    except BaseException as exc:
        await run_efs(partial(remove_moved_artifact, project_dir, name), scope=scope, deadline=False)
        if isinstance(exc, ImportConflict):
            return _refused(409, "artifact_already_in_cloud", "This artifact is already in that cloud project.")
        raise
    try:
        times = await run_efs(partial(_sort_time, project_dir, name), scope=scope)
        from cowork.services.artifact_sort_times import record_sort_times

        await run_db(lambda unit: record_sort_times(unit, project_id=project_id, times=times), scope=scope)
    except Exception:
        # The folder is listed once the project's location check next reads it.
        logger.warning("Could not record a moved artifact's sort time", exc_info=True)
    if kept:
        from pathlib import Path

        from cowork.services.artifact_roots import project_artifacts_base

        folder = Path(project_artifacts_base(str(project_dir))) / name
        await run_efs(
            partial(record_moved_sharing, folder=folder, entries=kept, project_id=str(project_id), scope=scope),
            scope=scope,
        )
    return ImportResult(
        cloud_project_id=str(project_id), artifact_id=artifact_id, slug=name, link=live_link(kept_record)
    )
