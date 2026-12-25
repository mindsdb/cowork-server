"""Read and save a Project's Shared context setting."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import FACTORY_PROJECT_SHARED_CONTEXT_PATH
from cowork.factory.launch_routes import factory_route
from cowork.factory.library_routes import library_owner
from cowork.factory.shared_context import SharedContext, SharedContextWrite, get_shared_context, save_shared_context
from cowork.factory.start_routes import start_owner
from cowork.services.projects import ProjectNotFoundError

router = APIRouter(dependencies=[Depends(require_single_user)])


@contextmanager
def project_errors() -> Iterator[None]:
    """Answer 404 ``project_not_found`` when the block finds no Project of the route's ID."""
    try:
        yield
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None


@router.get(factory_route(FACTORY_PROJECT_SHARED_CONTEXT_PATH), response_model=SharedContext)
def read_project_shared_context(*, project_id: UUID, _owner: Annotated[str, Depends(library_owner)]) -> SharedContext:
    with project_errors():
        return get_shared_context(db_uri=get_app_settings().database.uri, project_id=project_id)


@router.patch(
    factory_route(FACTORY_PROJECT_SHARED_CONTEXT_PATH), dependencies=[Depends(require(WindowProof))],
    response_model=SharedContext,
)
def save_project_shared_context(
    *, project_id: UUID, body: SharedContextWrite, _owner: Annotated[str, Depends(start_owner)],
) -> SharedContext:
    # Opens the project's pages and each agent's note and findings to every agent in the project, so no agent may
    # turn it on for itself.
    with project_errors():
        return save_shared_context(db_uri=get_app_settings().database.uri, project_id=project_id, write=body)
