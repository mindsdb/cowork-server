"""Settings' standards and Claude Code's memory folder."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_answers import AskError
from cowork.factory.environment import require_factory_owner
from cowork.factory.launch_routes import factory_route
from cowork.factory.memory_versions import save_standard
from cowork.factory.standards import (
    MemoryFolderRefused,
    StandardTooLarge,
    clear_memory_folder,
    list_standards,
    memory_folders,
    set_memory_folder,
)
from cowork.factory.standards_contract import (
    FACTORY_MEMORY_FOLDER_PATH,
    FACTORY_STANDARD_PATH,
    FACTORY_STANDARDS_PATH,
    MemoryFolders,
    MemoryFolderWrite,
    Standard,
    StandardTooLargeDetail,
    StandardWrite,
)
from cowork.factory.start_routes import start_owner
from cowork.factory.write_path import read_transaction
from cowork.harnesses.memory.registry import StandardSlot
from cowork.services.projects import ProjectNotFoundError

router = APIRouter(dependencies=[Depends(require_single_user)])
_WINDOW = [Depends(require(WindowProof))]
WindowOwner = Annotated[str, Depends(start_owner)]
SignedInOwner = Annotated[str, Depends(require_factory_owner)]


def _db_uri() -> str:
    return get_app_settings().database.uri


@router.get(factory_route(FACTORY_STANDARDS_PATH))
def standards() -> list[Standard]:
    with read_transaction(db_uri=_db_uri()) as session:
        return list_standards(session=session)


def _save(*, owner: str, kind: StandardSlot, text: str, source_name: str | None) -> Standard:
    try:
        return save_standard(db_uri=_db_uri(), owner=owner, kind=kind, text=text, source_name=source_name)
    except StandardTooLarge as error:
        detail = StandardTooLargeDetail(bytes=error.size, limit=error.limit)
        raise HTTPException(status_code=413, detail=detail.model_dump(mode="json")) from None
    except AskError as error:
        raise HTTPException(status_code=error.status_code, detail=error.body["detail"]) from None


@router.put(factory_route(FACTORY_STANDARD_PATH), dependencies=_WINDOW)
def save(kind: StandardSlot, body: StandardWrite, owner: WindowOwner) -> Standard:
    return _save(owner=owner, kind=kind, text=body.text, source_name=body.source_name)


@router.delete(factory_route(FACTORY_STANDARD_PATH), dependencies=_WINDOW)
def clear(kind: StandardSlot, owner: WindowOwner) -> Standard:
    """Clear writes a new, empty version, so the standard's history keeps what it held."""
    return _save(owner=owner, kind=kind, text="", source_name=None)


@contextmanager
def _folder_refusals() -> Iterator[None]:
    """Answer an unknown project with 404 ``project_not_found``, and a refused folder with 422 and its code."""
    try:
        yield
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except MemoryFolderRefused as error:
        raise HTTPException(status_code=422, detail=error.code) from None


@router.get(factory_route(FACTORY_MEMORY_FOLDER_PATH))
def memory_folder(owner: SignedInOwner, project_id: UUID | None = None) -> MemoryFolders:
    """``effective`` is null while Cowork refuses the stored folder, as every launch then does."""
    return memory_folders(db_uri=_db_uri(), owner=owner, project_id=project_id)


@router.put(factory_route(FACTORY_MEMORY_FOLDER_PATH), dependencies=_WINDOW)
def set_folder(body: MemoryFolderWrite, owner: WindowOwner) -> MemoryFolders:
    """422 with a ``MemoryFolderRefusal`` for a folder Cowork refuses, and 404 ``project_not_found``."""
    with _folder_refusals():
        return set_memory_folder(db_uri=_db_uri(), owner=owner, project_id=body.project_id, path=body.path)


@router.delete(factory_route(FACTORY_MEMORY_FOLDER_PATH), dependencies=_WINDOW)
def clear_folder(owner: WindowOwner, project_id: UUID | None = None) -> MemoryFolders:
    """Clear the default, or with ``project_id`` the project's own folder, so it uses the default."""
    with _folder_refusals():
        return clear_memory_folder(db_uri=_db_uri(), owner=owner, project_id=project_id)
