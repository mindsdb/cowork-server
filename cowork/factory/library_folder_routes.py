"""A project's own Library folder: read the setting, plan and save it, and look for new files."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import (
    FACTORY_PROJECT_LIBRARY_FOLDER_LISTING_PATH,
    FACTORY_PROJECT_LIBRARY_FOLDER_PATH,
    FACTORY_PROJECT_LIBRARY_FOLDER_PLAN_PATH,
)
from cowork.factory.launch_routes import factory_route
from cowork.factory.library_folder import (
    LibraryFolderError,
    LibraryFolderProjectNotFound,
    ProjectLibraryFolder,
    ProjectLibraryFolderListing,
    ProjectLibraryFolderPlan,
    ProjectLibraryFolderPlanRequest,
    ProjectLibraryFolderSave,
    list_project_library_folder,
    plan_library_folder,
    read_library_folder,
    save_library_folder,
)
from cowork.factory.library_routes import library_owner
from cowork.factory.start_routes import start_owner

router = APIRouter(dependencies=[Depends(require_single_user)])
#: The signed-in owner of the window that sent the proof (``start_owner``).
WindowOwner = Annotated[str, Depends(start_owner)]


def _project_id(*, project_id: str) -> UUID:
    """A Project's id, a UUID; any other id names no project."""
    try:
        return UUID(project_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="not_found") from None


@contextmanager
def _folder_errors() -> Iterator[None]:
    try:
        yield
    except LibraryFolderProjectNotFound:
        raise HTTPException(status_code=404, detail="not_found") from None
    except LibraryFolderError as error:
        raise HTTPException(status_code=409, detail=error.detail.model_dump()) from None


@router.get(factory_route(FACTORY_PROJECT_LIBRARY_FOLDER_PATH), response_model=ProjectLibraryFolder)
def read_project_library_folder(*, project_id: str) -> ProjectLibraryFolder:
    library_owner()
    with _folder_errors():
        return read_library_folder(db_uri=get_app_settings().database.uri, project_id=_project_id(project_id=project_id))


@router.patch(
    factory_route(FACTORY_PROJECT_LIBRARY_FOLDER_PATH), dependencies=[Depends(require(WindowProof))],
    response_model=ProjectLibraryFolder,
)
def save_project_library_folder(
    *, project_id: str, body: ProjectLibraryFolderSave, owner: WindowOwner,
) -> ProjectLibraryFolder:
    # Points the project's pages at a folder of the person's and answers once it is saved; a thread then lists its
    # files as source pages, each version 1 recorded as changed outside Cowork, since the listing can't know who
    # wrote a file it finds there, and the answer's ``run`` and each GET after it report that listing. Only the
    # top-level files the body hands over become the project's own pages, which the coordinator then writes.
    with _folder_errors():
        return save_library_folder(
            db_uri=get_app_settings().database.uri, owner_user_id=owner,
            project_id=_project_id(project_id=project_id), picked=body.folder, hand_over=body.hand_over,
        )


@router.post(
    factory_route(FACTORY_PROJECT_LIBRARY_FOLDER_PLAN_PATH),
    dependencies=[Depends(require(WindowProof))], response_model=ProjectLibraryFolderPlan,
)
def plan_project_library_folder(
    *, project_id: str, body: ProjectLibraryFolderPlanRequest, owner: WindowOwner,
) -> ProjectLibraryFolderPlan:
    # Checks a picked folder as its Save would and names the top-level files the Save may hand over as the
    # project's own pages, with a hash of the bytes it read; it writes nothing. It asks for the Save's owner.
    del owner
    with _folder_errors():
        return plan_library_folder(
            db_uri=get_app_settings().database.uri, project_id=_project_id(project_id=project_id), picked=body.folder,
        )


@router.post(
    factory_route(FACTORY_PROJECT_LIBRARY_FOLDER_LISTING_PATH), dependencies=[Depends(require(WindowProof))],
    response_model=ProjectLibraryFolderListing,
)
def list_project_library_folder_files(*, project_id: str, owner: WindowOwner) -> ProjectLibraryFolderListing:
    # Lists the folder's new files as source pages, which every agent in the project reads, each version 1 recorded
    # as changed outside Cowork rather than as the person's.
    with _folder_errors():
        return list_project_library_folder(
            db_uri=get_app_settings().database.uri, project_id=_project_id(project_id=project_id),
            owner_user_id=owner,
        )
