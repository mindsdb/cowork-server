"""Desktop window reads and confirms the resume note before it delivers any input."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from cowork.api.v1.permissions import WindowProof, require
from cowork.factory.contract import (
    SESSION_RESUME_CONFIRM_PATH, SESSION_RESUME_MISSING_TRANSCRIPT_PATH, SESSION_RESUME_PATH,
    SESSION_RESUME_RECEIPT_PATH, SESSION_RESUME_SIGNAL_PATH,
)
from cowork.factory.launch_routes import LaunchRoute, factory_route, require_launch_app_secret
from cowork.factory.library import LibraryError
from cowork.factory.session_resume import (
    MissingTranscript, ResumeConfirm, ResumeError, ResumePreview, ResumeReceipt, ResumeSignal, ResumeTypingSignal, confirm_resume,
    mark_missing_transcript, preview_resume,
    record_resume_receipt, resume_signal,
)
from cowork.factory.start_routes import start_owner
from cowork.factory.token_routes import RegistrationStore

router = APIRouter(route_class=LaunchRoute, dependencies=[Depends(require(WindowProof))])
Owner = Annotated[str, Depends(start_owner)]


@contextmanager
def _resume_errors() -> Iterator[None]:
    try:
        yield
    except ResumeError as error:
        raise HTTPException(status_code=404 if str(error) == "session_not_found" else 409, detail=str(error)) from None
    except LibraryError as error:
        raise HTTPException(status_code=422 if error.code == "invalid_argument" else 409, detail=error.code) from None


@router.get(factory_route(SESSION_RESUME_PATH))
def get_resume(
    *, session_id: str, db_uri: RegistrationStore, owner: Owner, missing_transcript: bool = False, reopen: bool = False,
) -> ResumePreview:
    with _resume_errors():
        return preview_resume(db_uri=db_uri, owner=owner, session_id=session_id,
                              missing_transcript=missing_transcript, reopen=reopen)


@router.post(factory_route(SESSION_RESUME_CONFIRM_PATH))
def confirm(*, session_id: str, body: ResumeConfirm, db_uri: RegistrationStore, owner: Owner) -> ResumePreview:
    with _resume_errors():
        return confirm_resume(db_uri=db_uri, owner=owner, session_id=session_id, request=body)


@router.post(factory_route(SESSION_RESUME_MISSING_TRANSCRIPT_PATH), status_code=204)
def missing_transcript(*, session_id: str, body: MissingTranscript, db_uri: RegistrationStore, owner: Owner) -> Response:
    with _resume_errors():
        mark_missing_transcript(db_uri=db_uri, owner=owner, session_id=session_id, evidence=body)
    return Response(status_code=204)


@router.get(factory_route(SESSION_RESUME_SIGNAL_PATH))
def signal(*, request: Request, session_id: str, db_uri: RegistrationStore, owner: Owner,
           typing: bool = False) -> ResumeTypingSignal | ResumeSignal:
    if typing:
        require_launch_app_secret(request)
    with _resume_errors():
        return resume_signal(db_uri=db_uri, owner=owner, session_id=session_id, typing=typing)


@router.post(factory_route(SESSION_RESUME_RECEIPT_PATH), status_code=204)
def receipt(*, session_id: str, body: ResumeReceipt, db_uri: RegistrationStore, owner: Owner) -> Response:
    with _resume_errors():
        record_resume_receipt(db_uri=db_uri, owner=owner, session_id=session_id, receipt=body)
    return Response(status_code=204)
