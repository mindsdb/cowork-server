"""The signed-in desktop's repository folder picker."""

from contextlib import contextmanager
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request

from cowork.api.v1.permissions import WindowProof, require
from cowork.coding.project_models import CodeProject
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.launch_routes import factory_route
from cowork.factory.project_extra_folders import ExtraFolderRefused, refusal_headers
from cowork.factory.repository_import import RepositoryImportRefused, add_repositories, preview_repositories
from cowork.factory.repository_import_grant import require_picked_folder
from cowork.factory.repository_import_contract import (
    REPOSITORY_IMPORT_ADD_PATH, REPOSITORY_IMPORT_PREVIEW_PATH, REPOSITORY_IMPORT_REFUSAL_STATUS,
    RepositoryImportFolder, RepositoryImportPreview, RepositoryImportSelection,
)
from cowork.factory.start_routes import start_owner
from cowork.services.projects import ProjectNotFoundError

router = APIRouter(dependencies=[Depends(require(WindowProof))])


@contextmanager
def _import_errors():
    try:
        yield
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except (ExtraFolderRefused, RepositoryImportRefused) as refused:
        detail = refused.detail
        raise HTTPException(
            status_code=REPOSITORY_IMPORT_REFUSAL_STATUS[detail.code], detail=detail.model_dump(mode="json"),
            headers=refusal_headers(code=detail.code, folder=detail.folder),
        ) from None


@router.post(factory_route(REPOSITORY_IMPORT_PREVIEW_PATH))
def preview(*, project_id: UUID, body: RepositoryImportFolder, request: Request) -> RepositoryImportPreview:
    start_owner(request=request)
    require_picked_folder(request=request, project_id=project_id, folder=body.folder)
    with _import_errors():
        return preview_repositories(db_uri=get_app_settings().database.uri, project_id=project_id, folder=body.folder)


@router.post(factory_route(REPOSITORY_IMPORT_ADD_PATH))
def add(*, project_id: UUID, body: RepositoryImportSelection, request: Request) -> CodeProject:
    start_owner(request=request)
    require_picked_folder(request=request, project_id=project_id, folder=body.folder)
    with _import_errors():
        return add_repositories(db_uri=get_app_settings().database.uri, project_id=project_id, body=body)
