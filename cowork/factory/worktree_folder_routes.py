"""Desktop settings for the location of new Factory worktrees."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request

from cowork import app_secret
from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.worktree_folder_settings import WorktreeFolderSetting, WorktreeFolderWrite, get_setting, save_setting
from cowork.factory.worktree_roots import WorktreeFolderError
from cowork.services.projects import ProjectNotFoundError

router = APIRouter(dependencies=[Depends(require_single_user)])


def _owner() -> str:
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return owner


@router.get("/worktrees-folder")
def default_folder() -> WorktreeFolderSetting:
    return get_setting(db_uri=get_app_settings().database.uri, owner=_owner(), project=None)


@router.get("/projects/{project_id}/worktrees-folder")
def project_folder(project_id: UUID) -> WorktreeFolderSetting:
    try:
        return get_setting(db_uri=get_app_settings().database.uri, owner=_owner(), project=project_id)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None


def _save(request: Request, body: WorktreeFolderWrite, project_id: UUID | None) -> WorktreeFolderSetting:
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)
    try:
        return save_setting(db_uri=get_app_settings().database.uri, owner=_owner(), project=project_id, folder=body.folder)
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except WorktreeFolderError as error:
        raise HTTPException(status_code=422, detail={"code": error.code, "message": str(error)}) from None


@router.put("/worktrees-folder", dependencies=[Depends(require(WindowProof))])
def put_default_folder(request: Request, body: WorktreeFolderWrite) -> WorktreeFolderSetting:
    return _save(request, body, None)


@router.put("/projects/{project_id}/worktrees-folder", dependencies=[Depends(require(WindowProof))])
def put_project_folder(request: Request, body: WorktreeFolderWrite, project_id: UUID) -> WorktreeFolderSetting:
    return _save(request, body, project_id)
