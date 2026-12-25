"""Capture and delete the person's to-dos, from the signed-in desktop window or in org mode, and read and add their
comments, from that window."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import JSONResponse

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.cloud import learn_callers_teams, run_factory_write
from cowork.factory.environment import require_factory_owner
from cowork.factory.library import LibraryError
from cowork.factory.start_routes import start_owner
from cowork.factory.todos import (
    NotATodo, NotRemovable, OriginPageUnknown, add_comment, capture_todo, delete_todo, list_comments,
)
from cowork.factory.work_item_contracts import (
    TodoCapture, WorkItem, WorkItemComment, WorkItemCommentCreate, WorkItemComments,
)
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, WorkItemRepositoryError, refusal_detail
from cowork.factory.work_items import WorkItemNotFound
from cowork.services.project_access import ProjectRoleRefused

#: The capture's path under ``/api/v1/factory``. Mirrored as FACTORY_TODOS_PATH in cowork's
#: src/shared/factory-contract.ts.
TODO_CAPTURE_PATH = "/work-items/todos"
#: A work item's comments' path under ``/api/v1/factory``. Mirrored by cowork's comments path in
#: src/shared/factory-contract.ts.
TODO_COMMENTS_PATH = "/work-items/{work_item_id}/comments"

router = APIRouter()
Owner = Annotated[str, Depends(start_owner)]
_PROVED = [Depends(require(WindowProof))]
_NOT_FOUND = HTTPException(status_code=404, detail="work_item_not_found")


def _db_uri() -> str:
    return get_app_settings().database.uri


@router.post(TODO_CAPTURE_PATH, dependencies=_PROVED, response_model=WorkItem, status_code=201)
async def capture(*, body: TodoCapture, owner: Owner) -> WorkItem:
    """Make a Draft to-do with its note. The first of ``ticket_refs`` that the Project's Linear team names links
    its Linear issue when Linear answers within a few seconds; the to-do is made either way. In org mode it links
    none, and a person who can only view the Project gets **403**. One whose role rests on teams MindsHub couldn't
    name gets **503** ``mindshub_unreachable``."""
    await learn_callers_teams()
    try:
        return await run_factory_write(lambda: capture_todo(db_uri=_db_uri(), owner=owner, capture=body))
    except WorkItemProjectNotFound:
        raise HTTPException(status_code=404, detail="project_not_found") from None
    except WorkItemRepositoryError as error:
        raise HTTPException(status_code=422, detail=refusal_detail(error=error)) from None
    except ProjectRoleRefused as error:
        raise HTTPException(status_code=403, detail=str(error)) from None
    except OriginPageUnknown:
        raise HTTPException(status_code=422, detail="origin_page_unknown") from None
    except LibraryError as error:
        # Text UTF-8 can't encode, such as a lone surrogate, which the note can't keep.
        raise HTTPException(status_code=422, detail=error.code) from None


@router.delete("/work-items/{work_item_id}", dependencies=_PROVED, status_code=204)
async def delete(work_item_id: str, owner: Owner) -> Response:
    """Delete a to-do that never started, with its note. Any other work item, or a to-do with comments or a note
    the person changed, stays and answers 409 ``not_removable``."""
    try:
        await run_factory_write(lambda: delete_todo(db_uri=_db_uri(), owner=owner, work_item_id=work_item_id))
    except WorkItemNotFound:
        raise _NOT_FOUND from None
    except NotRemovable:
        return JSONResponse(status_code=409, content={"error": "not_removable"})
    except LibraryError as error:
        return JSONResponse(status_code=409, content={"error": error.code})
    return Response(status_code=204)


@router.get(TODO_COMMENTS_PATH, dependencies=[Depends(require_single_user)], response_model=WorkItemComments)
def read_comments(work_item_id: str, owner: str = Depends(require_factory_owner)) -> WorkItemComments:
    """The comments on one of the signed-in person's work items, oldest first. It writes nothing, so it needs no
    window proof."""
    try:
        return list_comments(db_uri=_db_uri(), owner=owner, work_item_id=work_item_id)
    except WorkItemNotFound:
        raise _NOT_FOUND from None


@router.post(TODO_COMMENTS_PATH, dependencies=_PROVED, response_model=WorkItemComment, status_code=201)
def comment(work_item_id: str, body: WorkItemCommentCreate, owner: Owner) -> WorkItemComment | JSONResponse:
    """Add the person's comment to one of their to-dos. Any other work item answers 409 ``not_a_todo``."""
    try:
        return add_comment(db_uri=_db_uri(), owner=owner, work_item_id=work_item_id, body=body.body)
    except WorkItemNotFound:
        raise _NOT_FOUND from None
    except NotATodo:
        return JSONResponse(status_code=409, content={"error": "not_a_todo"})
