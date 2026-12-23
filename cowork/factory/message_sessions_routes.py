"""Read and save the Claude Code sessions a Project's agents may message."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import (
    ERROR_CODE_HEADER, FACTORY_PROJECT_MESSAGE_SESSIONS_PATH, MessageSessions, MessageSessionsWrite,
)
from cowork.factory.launch_routes import factory_route
from cowork.factory.library_routes import library_owner
from cowork.factory.message_sessions import MessageSessionRefused, get_message_sessions, save_message_sessions
from cowork.factory.start_routes import start_owner
from cowork.services.projects import ProjectNotFoundError

router = APIRouter(dependencies=[Depends(require_single_user)])


@contextmanager
def _project_errors() -> Iterator[None]:
    try:
        yield
    except ProjectNotFoundError:
        raise HTTPException(status_code=404, detail="project_not_found") from None


@router.get(factory_route(FACTORY_PROJECT_MESSAGE_SESSIONS_PATH), response_model=MessageSessions)
def read_project_message_sessions(
    *, project_id: UUID, _owner: Annotated[str, Depends(library_owner)],
) -> MessageSessions:
    with _project_errors():
        return get_message_sessions(db_uri=get_app_settings().database.uri, project_id=project_id)


@router.put(
    factory_route(FACTORY_PROJECT_MESSAGE_SESSIONS_PATH), dependencies=[Depends(require(WindowProof))],
    response_model=MessageSessions,
    responses={422: {"description": "MessageSessionRefusalDetail: the first name a check refused; nothing changed"}},
)
def save_project_message_sessions(
    *, project_id: UUID, body: MessageSessionsWrite, _owner: Annotated[str, Depends(start_owner)],
) -> MessageSessions:
    # Opens the user's own sessions to every Claude Code agent in the project, so no agent may add one for itself.
    try:
        with _project_errors():
            return save_message_sessions(
                db_uri=get_app_settings().database.uri, project_id=project_id, write=body,
            )
    except MessageSessionRefused as refused:
        raise HTTPException(
            status_code=422, detail=refused.detail.model_dump(mode="json"),
            headers={ERROR_CODE_HEADER: refused.detail.code},
        ) from None
