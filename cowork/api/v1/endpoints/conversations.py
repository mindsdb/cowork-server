from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from cowork.api.v1.permissions import AuthenticatedInOrgMode, LoopbackDesktopOnly, WindowProof, require
from cowork.db.scoped import ScopedSession, ScopedSessionDep, TenantScopeDep
from cowork.db.units import run_db, run_efs_unit
from cowork.models.conversation import Conversation
from cowork.models.conversation_folder import ConversationFolder
from cowork.schemas.conversations import (
    ConversationCreateRequest,
    ConversationFolderAddRequest,
    ConversationListItem,
    ConversationListResponse,
    ConversationMoveRequest,
    ConversationUpdateRequest,
)
from cowork.services import folder_listing
from cowork.services.conversation_folders import (
    ConversationFolderService,
    FolderAlreadyAttached,
    FolderLimitReached,
    FolderNotFound,
    FolderRefused,
    folder_refusal,
)
from cowork.services.conversations import ConversationService, FactoryConversationMove, InvalidPaginationParams
from cowork.services.project_access import (
    VIEWER_RUN_REFUSAL,
    ProjectRoleRefused,
    require_project_editor,
    visible_project_or_none,
)
from cowork.services.task_objects import TaskObjectService

# AuthenticatedInOrgMode, declared explicitly: ScopedSessionDep already fails
# closed on its own (MissingTenantScopeError -> 401, cowork/db/scoped.py)
# whenever org mode has no org in scope. Declaring it too makes the
# requirement visible to a route walker instead of something only
# discoverable by reading scoped.py.
router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

# A route below that works on the file store runs that work as one unit on the
# file store's threads (run_efs_unit), never on anyio's default threads. A
# list or create that names no project by id, and an update that names its
# project by name, may resolve the general project, which checks that
# project's folder. A request that names its project by id, asks for every
# project, or changes only a title needs only the database and runs as a
# run_db unit.


def _scheduled_ids(scoped, conversations) -> dict:
    from cowork.services.schedules import ScheduleRunService

    return ScheduleRunService(scoped).schedules_for_conversations([c.id for c in conversations])


def _serialize_conversation(c, updated_at=None, scheduled_id=None) -> ConversationListItem:
    # `updated_at` is the conversation's last-activity time, derived from its
    # messages (ENG-961) — the stored `modified_at` only moves on rename/move,
    # so it can't be trusted as "recent". Callers pass the derived value;
    # falling back to `created_at` keeps a message-less conversation stable.
    return ConversationListItem.model_validate({
        "id": c.id,
        "title": c.topic,
        "preview": c.topic,
        "updated_at": updated_at or c.created_at,
        "created_at": c.created_at,
        "project": c.project.name if c.project else None,
        "project_path": c.project.path if c.project else None,
        "project_id": c.project_id,
        "harness": c.harness,
        "model": c.model,
        "reasoning_effort": c.reasoning_effort,
        "scheduled_id": scheduled_id,
    })


@router.get("/", response_model=ConversationListResponse)
async def list_conversations(
    scope: TenantScopeDep,
    project_id: UUID | None = None,
    project: str | None = None,
    limit: int = 50,
):
    unit = run_db if project_id is not None or project == "all" else run_efs_unit
    return await unit(
        partial(_list_conversations, project_id=project_id, project=project, limit=limit), scope=scope
    )


def _list_conversations(
    scoped: ScopedSession, *, project_id: UUID | None, project: str | None, limit: int
) -> ConversationListResponse:
    all_projects = project == "all"
    resolved_project_id = project_id
    if not all_projects and resolved_project_id is None and project:
        from cowork.services.projects import ProjectService
        proj = ProjectService(scoped).get_project_by_name_or_none(project)
        if proj is not None:
            resolved_project_id = proj.id
    convs = ConversationService(scoped).list_conversations_with_activity(
        project_id=resolved_project_id, limit=limit, all_projects=all_projects,
    )
    scheduled = _scheduled_ids(scoped, [c for c, _ in convs])
    return ConversationListResponse(
        conversations=[
            _serialize_conversation(c, updated_at=activity, scheduled_id=scheduled.get(c.id))
            for c, activity in convs
        ]
    )


@router.post(
    "/",
    status_code=status.HTTP_201_CREATED,
    response_model=ConversationListItem,
    dependencies=[Depends(require(WindowProof))],
)
async def create_conversation(body: ConversationCreateRequest, scope: TenantScopeDep):
    unit = run_db if body.project_id is not None else run_efs_unit
    return await unit(partial(_create_conversation, body=body), scope=scope)


def _create_conversation(scoped: ScopedSession, *, body: ConversationCreateRequest) -> ConversationListItem:
    svc = ConversationService(scoped)
    project_id = body.project_id
    if project_id is None and body.project:
        project = svc.project_by_name(body.project)
        if project is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
        project_id = project.id
    try:
        conversation = svc.create_conversation(
            topic=body.topic or body.title or "Untitled task",
            project_id=project_id,
            harness=body.harness,
            model=body.model,
            reasoning_effort=body.reasoning_effort,
        )
    except ValueError as e:
        # e.g. a project_id that isn't visible in this scope
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ProjectRoleRefused as e:
        # A viewer of the project: tasks there are its owner's and editors'.
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    return _serialize_conversation(conversation)


@router.get("/{conversation_id}")
def get_conversation(conversation_id: UUID, scoped: ScopedSessionDep):
    svc = ConversationService(scoped)
    try:
        conversation = svc.get_conversation(conversation_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    return _serialize_conversation(
        conversation, updated_at=svc.last_message_at(conversation_id),
        scheduled_id=_scheduled_ids(scoped, [conversation]).get(conversation.id),
    )


@router.patch("/{conversation_id}", response_model=ConversationListItem, dependencies=[Depends(require(WindowProof))])
async def update_conversation(conversation_id: UUID, body: ConversationUpdateRequest, scope: TenantScopeDep):
    # A project named by name may be the general one, provisioned on first
    # use, and a move removes the conversation's copy of the files of the
    # project it leaves: both work on the file store.
    unit = run_efs_unit if body.project_id is not None or body.project else run_db
    return await unit(partial(_update_conversation, conversation_id=conversation_id, body=body), scope=scope)


def _update_conversation(
    scoped: ScopedSession, *, conversation_id: UUID, body: ConversationUpdateRequest
) -> ConversationListItem:
    svc = ConversationService(scoped)
    project_id = body.project_id
    if project_id is None and body.project:
        project = svc.project_by_name(body.project)
        if project is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
        project_id = project.id
    try:
        conversation = svc.update_conversation(
            conversation_id, topic=body.topic or body.title, project_id=project_id
        )
        return _serialize_conversation(
            conversation, updated_at=svc.last_message_at(conversation_id),
            scheduled_id=_scheduled_ids(scoped, [conversation]).get(conversation.id),
        )
    except FactoryConversationMove as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ProjectRoleRefused as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))


@router.post(
    "/{conversation_id}/move",
    response_model=ConversationListItem,
    dependencies=[Depends(require(WindowProof))],
)
async def move_conversation(conversation_id: UUID, body: ConversationMoveRequest, scope: TenantScopeDep):
    """Move a task to another project. With `move_objects` (default), the
    artifacts the task created are relocated into the destination project;
    otherwise only the task's project pointer changes. Attachment files
    follow the conversation automatically — purpose tags are keyed by
    conversation id, not project (ENG-338). The destination project must
    already exist (the client creates a new one first, then moves to its
    id)."""
    return await run_efs_unit(partial(_move_conversation, conversation_id=conversation_id, body=body), scope=scope)


def _move_conversation(
    scoped: ScopedSession, *, conversation_id: UUID, body: ConversationMoveRequest
) -> ConversationListItem:
    svc = ConversationService(scoped)
    try:
        conversation = svc.get_conversation(conversation_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    dest = None
    if body.project_id is not None:
        # A project the caller can't see is not found (ENG-4943).
        dest = visible_project_or_none(scoped, body.project_id)
    elif body.project:
        dest = svc.project_by_name(body.project)
    if dest is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Destination project not found")
    # Before anything is relocated into it: a viewer of the destination
    # brings no task or file into it (ENG-5283).
    try:
        require_project_editor(scoped, dest.id, refusal=VIEWER_RUN_REFUSAL)
    except ProjectRoleRefused as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))

    try:
        svc.check_project_move(conversation, dest.id)
    except FactoryConversationMove as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e

    source = conversation.project
    if body.move_objects and source is not None and dest.id != source.id:
        TaskObjectService(scoped).relocate_to_project(conversation, source, dest)

    conversation = svc.update_conversation(conversation_id, project_id=dest.id)
    return _serialize_conversation(
        conversation, updated_at=svc.last_message_at(conversation_id),
        scheduled_id=_scheduled_ids(scoped, [conversation]).get(conversation.id),
    )


@router.get("/{conversation_id}/items")
def get_messages(
    conversation_id: UUID,
    scoped: ScopedSessionDep,
    limit: int | None = None,
    before: str | None = None,
):
    """Omitting both `limit` and `before` returns the full, unbounded
    history as a bare list — unchanged from before this endpoint supported
    pagination, so an existing caller that doesn't pass either param (e.g.
    cowork_evals, outside this repo) keeps working exactly as today. Passing
    either opts into the cursor-paginated envelope."""
    svc = ConversationService(scoped)
    try:
        if limit is None and before is None:
            return svc.get_messages(conversation_id)
        page_kwargs = {"before": before}
        if limit is not None:
            page_kwargs["limit"] = limit
        page = svc.get_messages_page(conversation_id, **page_kwargs)
    except InvalidPaginationParams as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    return page.model_dump(by_alias=True)


@router.delete("/{conversation_id}", dependencies=[Depends(require(WindowProof))])
async def delete_conversation(conversation_id: UUID, scope: TenantScopeDep):
    found = await run_efs_unit(
        lambda session: ConversationService(session).delete_conversation(conversation_id), scope=scope
    )
    if not found:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    return {"ok": True}


@router.delete("/{conversation_id}/turns/{message_id}", dependencies=[Depends(require(WindowProof))])
async def delete_conversation_turn(conversation_id: UUID, message_id: UUID, scope: TenantScopeDep):
    """Delete a turn (user+assistant exchange) and everything after it.

    message_id anchors the turn: the visible assistant message it produced,
    or (for a turn stopped/failed before any answer) the opening user
    message itself. A positional index doesn't survive lazy-loaded/
    paginated history, so this took over from an earlier
    `turn_index: int` path param — an old client still sending an int 422s
    here, and a new client sending a UUID would have 422d against the old
    route, so the break is fail-closed both directions.
    """
    try:
        deleted = await run_efs_unit(
            lambda session: ConversationService(session).delete_turn(conversation_id, message_id), scope=scope
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    return {"ok": True, "deleted": deleted}


# Working folder routes name local paths, so they only answer over loopback, on desktop.
_FOLDER_ROUTE_GUARDS = [Depends(require(LoopbackDesktopOnly))]


def _project_path(conversation: Conversation) -> str | None:
    """The chat's project folder, which a working folder may not sit inside."""
    return conversation.project.path if conversation.project else None


def _is_hidden(relative_path: str) -> bool:
    """True when any segment of the slash-separated `relative_path` starts with a dot."""
    return any(segment.startswith(".") for segment in relative_path.split("/"))


def _serialize_folder(folder: ConversationFolder, *, available: bool) -> dict[str, Any]:
    """One folder as the desktop app reads it; `available` is decided by the caller."""
    return {
        "id": folder.id,
        "path": folder.path,
        "name": Path(folder.path).name,
        "available": available,
    }


@router.get("/{conversation_id}/folders", dependencies=_FOLDER_ROUTE_GUARDS)
def list_conversation_folders(conversation_id: UUID, scoped: ScopedSessionDep):
    """The chat's working folders, oldest first, each marked available or not."""
    try:
        conversation, folders = ConversationFolderService(scoped).list_folders(conversation_id)
    except FolderNotFound as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    project_path = _project_path(conversation)
    return {
        "folders": [
            _serialize_folder(f, available=folder_refusal(f.path, project_path) is None)
            for f in folders
        ]
    }


@router.post(
    "/{conversation_id}/folders",
    status_code=status.HTTP_201_CREATED,
    dependencies=[*_FOLDER_ROUTE_GUARDS, Depends(require(WindowProof))],
)
def add_conversation_folder(
    conversation_id: UUID, body: ConversationFolderAddRequest, scoped: ScopedSessionDep
):
    """Attach a local folder to the chat. The refusal text is meant for the user."""
    try:
        folder = ConversationFolderService(scoped).add_folder(conversation_id, body.path)
    except FolderNotFound as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except FolderRefused as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except FolderAlreadyAttached as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except FolderLimitReached as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    return _serialize_folder(folder, available=True)


@router.delete(
    "/{conversation_id}/folders/{folder_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[*_FOLDER_ROUTE_GUARDS, Depends(require(WindowProof))],
)
def remove_conversation_folder(conversation_id: UUID, folder_id: UUID, scoped: ScopedSessionDep):
    """Detach one working folder from the chat. Nothing on disk changes."""
    try:
        ConversationFolderService(scoped).remove_folder(conversation_id, folder_id)
    except FolderNotFound as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))


@router.get("/{conversation_id}/folders/{folder_id}/files", dependencies=_FOLDER_ROUTE_GUARDS)
def list_conversation_folder_files(
    conversation_id: UUID, folder_id: UUID, scoped: ScopedSessionDep
):
    """Files under one working folder, bounded like the project file listing.

    The path comes from the stored row, never from the request, and is checked
    again here in case the folder changed since it was attached.
    """
    try:
        conversation, folder = ConversationFolderService(scoped).get_folder(
            conversation_id, folder_id
        )
    except FolderNotFound as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    if folder_refusal(folder.path, _project_path(conversation)) is not None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Folder not available")
    base = Path(folder.path)
    budget = folder_listing.WalkBudget()
    files: list[dict[str, Any]] = []
    truncated = False
    # The card never shows hidden paths, so they must not use up either budget.
    for p in folder_listing.iter_folder_files(base, budget, skip_hidden=True):
        meta = folder_listing.file_meta(p, base)
        # A visible link can still resolve to a hidden target.
        if meta is None or _is_hidden(meta["path"]):
            continue
        if len(files) >= folder_listing.MAX_LISTED_FILES:
            truncated = True
            break
        files.append(meta)
    files.sort(key=lambda f: f["path"])
    response: dict[str, Any] = {"files": files}
    if truncated or budget.exhausted:
        response["truncated"] = True
    return response
