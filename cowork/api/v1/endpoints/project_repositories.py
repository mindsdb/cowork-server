"""A project's repositories and local folders: /projects/{project_id}/repositories.

Each answers in the caller's own partition only, as the other project
services do: another organization's or person's project answers 404.
"""

from collections.abc import Callable
from functools import partial
from typing import Annotated, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError

from cowork.api.v1.endpoints.guards import LOCAL_REQUESTS_ONLY, require_local
from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.coding.project_models import LocalFolderResource, ProjectResource, RepositoryResource
from cowork.db.scoped import ScopedSession, TenantScopeDep
from cowork.db.units import run_db
from cowork.models.project import Project
from cowork.principal import Principal, get_principal
from cowork.schemas.project_repositories import ProjectResourcePatch
from cowork.services.project_repositories import (
    ProjectRepositoryService,
    ProjectResourceLocalOnlyError,
    ProjectResourceNotFoundError,
    carries_local_data,
)
from cowork.services.projects import (
    ProjectNotFoundError,
    ProjectPathNotAllowedError,
    ProjectService,
)
from cowork.services.shared_resources import PROJECT, SharedResourceAccess, project_resource_key

# AuthenticatedInOrgMode, declared as on the projects router: a ScopedSession
# already fails closed without an org in org mode, and declaring it makes the
# requirement visible to the route walker.
router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

T = TypeVar("T")

_CHANGE_DETAIL = "Only the project creator or an organization admin can change this project's repositories"


async def require_local_for_local_resource(
    body: ProjectResource, request: Request
) -> ProjectResource:
    """A new resource that names this machine is accepted only over loopback.

    A local folder, a local checkout, a local ``source_url`` or a command
    (``carries_local_data``). ``require_local`` reads the socket the request
    landed on, so it holds on a local-mode server bound to 0.0.0.0. The
    service refuses the same body in org mode and with trusted identity
    headers as a second layer (``refuse_local_data_on_shared_deployments``).

    Returns the body, and the handler takes its body from here: a body
    declared here and on the handler too is validated twice, and a bad one
    lists each error twice.
    """
    if carries_local_data(body):
        require_local(request)
    return body


async def require_local_for_local_change(
    body: ProjectResourcePatch, request: Request
) -> ProjectResourcePatch:
    """``require_local_for_local_resource`` for a change: a change that sets a
    local folder, a local checkout, a local ``source_url`` or a command."""
    if carries_local_data(body):
        require_local(request)
    return body


# The body each write takes, checked by its guard first.
CheckedResource = Annotated[ProjectResource, Depends(require_local_for_local_resource)]
CheckedChange = Annotated[ProjectResourcePatch, Depends(require_local_for_local_change)]


async def caller_on_this_machine(request: Request) -> bool:
    """Whether ``require_local`` takes the request, without refusing it.

    A change's own body can name nothing local and still leave a row that
    does, such as a new remote under a stored command. The service refuses
    that change from off this machine
    (``refuse_local_data_off_this_machine``), so the route passes it this.
    """
    try:
        require_local(request)
    except HTTPException as exc:
        if exc.status_code != status.HTTP_403_FORBIDDEN:
            raise
        return False
    return True


def _project(session: ScopedSession, project_id: UUID) -> Project:
    try:
        return ProjectService(session).get_project(project_id)
    except ProjectNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


def _answered(fn: Callable[[], T]) -> T:
    """Run a repositories change and answer its refusals: 404 for a missing
    resource, 403 for a local body on a shared deployment or a change from off
    this machine that leaves a local row, and 422 for a broken rule (too many
    rows, a repeated id or location, a relative folder path, an invalid merge)."""
    try:
        return fn()
    except ProjectResourceNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ProjectPathNotAllowedError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ProjectResourceLocalOnlyError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=LOCAL_REQUESTS_ONLY) from exc
    except ValidationError as exc:
        # A merged resource that breaks its kind's rules answers as a body
        # that breaks them does: FastAPI's 422, shaped by cowork.server, with
        # each location under "body".
        raise RequestValidationError(
            [{**error, "loc": ("body", *error["loc"])} for error in exc.errors()]
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


def _change(
    session: ScopedSession,
    *,
    project_id: UUID,
    principal: Principal | None,
    apply: Callable[[ProjectRepositoryService, Project], T],
) -> T:
    """Apply one change to a project's repositories.

    In org mode the caller must be the project's creator or an organization
    admin, the check a rename takes, held under the project's mutation lock so
    the creator read and the change can't interleave with another replica's.
    Elsewhere the project lookup already scopes the caller to their own
    partition.
    """
    service = ProjectRepositoryService(session)
    project = _project(session, project_id)
    if not session.scope.org_mode:
        return _answered(lambda: apply(service, project))

    access = SharedResourceAccess(session, principal)
    key = project_resource_key(project.id)

    def exists() -> bool:
        return session.get(Project, project_id) is not None

    access.recover_stale_claim(PROJECT, key, resource_exists=exists)
    if access.claim_is_pending(PROJECT, key):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Project creation is still being finalized",
        )
    with access.mutation_lock(
        PROJECT, key, fallback_creator_id=project.created_by, resource_exists=exists
    ) as attribution:
        project = _project(session, project_id)
        creator = attribution.created_by_id if attribution is not None else None
        access.require_change_project(project, creator_id=creator, detail=_CHANGE_DETAIL)
        return _answered(lambda: apply(service, project))


@router.get(
    "/{project_id}/repositories",
    response_model=list[ProjectResource],
)
async def list_project_repositories(project_id: UUID, scope: TenantScopeDep):
    def unit(session: ScopedSession) -> list[RepositoryResource | LocalFolderResource]:
        return ProjectRepositoryService(session).list_resources(_project(session, project_id))

    return await run_db(unit, scope=scope)


@router.post(
    "/{project_id}/repositories",
    status_code=status.HTTP_201_CREATED,
    response_model=ProjectResource,
    dependencies=[Depends(require(WindowProof))],
)
async def add_project_repository(
    project_id: UUID,
    body: CheckedResource,
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
):
    return await run_db(
        partial(
            _change,
            project_id=project_id,
            principal=principal,
            apply=lambda service, project: service.add_resource(project, body),
        ),
        scope=scope,
    )


@router.patch(
    "/{project_id}/repositories/{resource_id}",
    response_model=ProjectResource,
    dependencies=[Depends(require(WindowProof))],
)
async def update_project_repository(
    project_id: UUID,
    resource_id: str,
    body: CheckedChange,
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
    from_this_machine: bool = Depends(caller_on_this_machine),
):
    return await run_db(
        partial(
            _change,
            project_id=project_id,
            principal=principal,
            apply=lambda service, project: service.update_resource(
                project, resource_id=resource_id, patch=body, from_this_machine=from_this_machine
            ),
        ),
        scope=scope,
    )


@router.delete(
    "/{project_id}/repositories/{resource_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require(WindowProof))],
)
async def remove_project_repository(
    project_id: UUID,
    resource_id: str,
    scope: TenantScopeDep,
    principal: Principal | None = Depends(get_principal),
) -> None:
    await run_db(
        partial(
            _change,
            project_id=project_id,
            principal=principal,
            apply=lambda service, project: service.remove_resource(project, resource_id=resource_id),
        ),
        scope=scope,
    )
