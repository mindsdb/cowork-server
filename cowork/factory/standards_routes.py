"""Settings' standards and Claude Code's memory folder."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_answers import AskError
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.launch_routes import factory_route
from cowork.factory.memory_versions import save_standard
from cowork.factory.standards import (
    InvalidMemoryFolder,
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
    STANDARD_EDITED,
    MemoryFolders,
    MemoryFolderWrite,
    Standard,
    StandardWrite,
)
from cowork.factory.start_routes import start_owner
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.harnesses.memory.registry import StandardSlot
from cowork.services.projects import ProjectNotFoundError

router = APIRouter(dependencies=[Depends(require_single_user)])
_WINDOW = [Depends(require(WindowProof))]
WindowOwner = Annotated[str, Depends(start_owner)]


def _db_uri() -> str:
    return get_app_settings().database.uri


def _owner() -> str:
    owner = factory_owner_user_id()
    if owner is None:
        raise HTTPException(status_code=401, detail="signed_in_account_required")
    return owner


@router.get(factory_route(FACTORY_STANDARDS_PATH))
def standards() -> list[Standard]:
    with read_transaction(db_uri=_db_uri()) as session:
        return list_standards(session=session)


def _save(*, owner: str, kind: StandardSlot, text: str, source_name: str | None) -> Standard:
    try:
        return save_standard(db_uri=_db_uri(), owner=owner, kind=kind, text=text, source_name=source_name)
    except StandardTooLarge as error:
        raise HTTPException(
            status_code=413, detail={"error": "too_large", "bytes": error.size, "limit": error.limit},
        ) from None
    except AskError as error:
        raise HTTPException(status_code=error.status_code, detail=error.body["detail"]) from None


@router.put(factory_route(FACTORY_STANDARD_PATH), dependencies=_WINDOW)
def save(kind: StandardSlot, body: StandardWrite, owner: WindowOwner) -> Standard:
    return _save(owner=owner, kind=kind, text=body.text, source_name=body.source_name)


@router.delete(factory_route(FACTORY_STANDARD_PATH), dependencies=_WINDOW)
def clear(kind: StandardSlot, owner: WindowOwner) -> Standard:
    """Clear writes a new, empty version, so the standard's history keeps what it held."""
    return _save(owner=owner, kind=kind, text="", source_name=STANDARD_EDITED)


@contextmanager
def _edit_folders() -> Iterator[Session]:
    try:
        with write_transaction(db_uri=_db_uri()) as session:
            yield session
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except InvalidMemoryFolder:
        raise HTTPException(status_code=422, detail="invalid_argument") from None


@router.get(factory_route(FACTORY_MEMORY_FOLDER_PATH))
def memory_folder(project_id: UUID | None = None) -> MemoryFolders:
    with read_transaction(db_uri=_db_uri()) as session:
        return memory_folders(session=session, owner=_owner(), project_id=project_id)


@router.put(factory_route(FACTORY_MEMORY_FOLDER_PATH), dependencies=_WINDOW)
def set_folder(body: MemoryFolderWrite, owner: WindowOwner) -> MemoryFolders:
    with _edit_folders() as session:
        return set_memory_folder(session=session, owner=owner, project_id=body.project_id, path=body.path)


@router.delete(factory_route(FACTORY_MEMORY_FOLDER_PATH), dependencies=_WINDOW)
def clear_folder(owner: WindowOwner, project_id: UUID | None = None) -> MemoryFolders:
    """Clear the default, or with ``project_id`` the project's own folder, so it uses the default."""
    with _edit_folders() as session:
        return clear_memory_folder(session=session, owner=owner, project_id=project_id)
