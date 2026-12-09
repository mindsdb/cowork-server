"""The Library tray's routes.

The window adds, lists and removes a page's notes, lists a page's sends, and
resolves one or takes it back to the tray (Back to tray). Desktop main alone
makes a send and reports its delivery, so those two take the launch's app
secret as well as the window's proof. Every
write also takes the signed-in assertion and refuses under a tenant scope, as
the Library's intake does, since a note's text is later typed as the user's
own words. The reads check only the signed-in owner, as the Library's page
reads do.

Every refusal names a ``TrayRefusal`` code, or the ``TrayReason`` of a send
refused before it is made. A body or query the route can't read answers 422
``invalid_argument``.
"""

from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from typing import Annotated, Any, get_args

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from cowork import app_secret
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import (
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_NOTE_PATH,
    FACTORY_TRAY_NOTES_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_SEND_PATH,
    FACTORY_TRAY_SENDS_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
)
from cowork.factory.launch_routes import FACTORY_PREFIX, require_launch_app_secret
from cowork.factory.library_routes import library_owner, signed_in_owner
from cowork.factory.tray import (
    TrayError,
    TraySendRefusal,
    TrayStale,
    create_note,
    delete_note,
    list_notes,
    list_sends,
    record_delivery,
    resolve_send,
    send_notes,
    take_back_send,
)
from cowork.factory.tray_contracts import (
    TrayDelivery,
    TrayNote,
    TrayNoteCreate,
    TrayNoteList,
    TrayRefusal,
    TraySendAnswer,
    TraySendList,
    TraySendRequest,
    TraySendRow,
    TrayStaleNotes,
)


class _TrayRoute(APIRoute):
    """FastAPI answers unreadable input with its own list of errors; the
    tray answers it with its one refusal code."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def tray(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError:
                raise HTTPException(status_code=422, detail="invalid_argument") from None

        return tray


router = APIRouter(route_class=_TrayRoute)

_REASON_HEADER = "X-Cowork-Reason"
#: Each refusal's status. A send refused before it is made also names its
#: reason in ``X-Cowork-Reason``.
REFUSAL_STATUS: dict[TrayRefusal | TraySendRefusal, int] = {
    "not_found": 404,
    "request_conflict": 409,
    "note_not_in_tray": 409,
    "delivery_conflict": 409,
    "send_not_open": 409,
    "delivery_pending": 409,
    "page_check_failed": 409,
    "invalid_argument": 422,
    "stale_passage": 422,
    "no_writer": 422,
    "harness_not_supported": 422,
}
_SEND_REFUSALS = frozenset(get_args(TraySendRefusal))


def _route(*, path: str) -> str:
    return path.removeprefix(FACTORY_PREFIX)


def _db_uri() -> str:
    return get_app_settings().database.uri


def _handoff_held(*, request: Request) -> None:
    # Outside a desktop launch WindowProof has no handoff to validate.
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)


@contextmanager
def _tray_errors() -> Iterator[None]:
    try:
        yield
    except TrayError as error:
        headers = {_REASON_HEADER: error.code} if error.code in _SEND_REFUSALS else None
        raise HTTPException(status_code=REFUSAL_STATUS[error.code], detail=error.code, headers=headers) from None


_WINDOW = [Depends(require(WindowProof))]
Owner = Annotated[str, Depends(library_owner)]
#: The owner of a write: a held hand-off, the signed-in assertion and no tenant scope.
WriteOwner = Annotated[str, Depends(signed_in_owner)]
HandoffHeld = Annotated[None, Depends(_handoff_held)]
LaunchAppSecret = Annotated[None, Depends(require_launch_app_secret)]


@router.post(_route(path=FACTORY_TRAY_NOTES_PATH), status_code=201, dependencies=_WINDOW)
def add_tray_note(*, create: TrayNoteCreate, _held: HandoffHeld, owner: WriteOwner) -> TrayNote:
    with _tray_errors():
        return create_note(db_uri=_db_uri(), owner_user_id=owner, create=create)


@router.get(_route(path=FACTORY_TRAY_NOTES_PATH))
def read_tray_notes(*, page_id: str, owner: Owner) -> TrayNoteList:
    with _tray_errors():
        return list_notes(db_uri=_db_uri(), owner_user_id=owner, page_id=page_id)


@router.delete(_route(path=FACTORY_TRAY_NOTE_PATH), status_code=204, dependencies=_WINDOW)
def remove_tray_note(*, note_id: str, _held: HandoffHeld, owner: WriteOwner) -> Response:
    with _tray_errors():
        delete_note(db_uri=_db_uri(), owner_user_id=owner, note_id=note_id)
    return Response(status_code=204)


@router.post(_route(path=FACTORY_TRAY_SEND_PATH), response_model=TraySendAnswer, dependencies=_WINDOW)
def send_tray_notes(
    *, send: TraySendRequest, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> TraySendAnswer | JSONResponse:
    with _tray_errors():
        try:
            return send_notes(db_uri=_db_uri(), owner_user_id=owner, request=send)
        except TrayStale as stale:
            return JSONResponse(
                status_code=422, content=TrayStaleNotes(notes=stale.note_ids).model_dump(),
                headers={_REASON_HEADER: "stale_passage"},
            )


@router.post(_route(path=FACTORY_TRAY_DELIVERY_PATH), dependencies=_WINDOW)
def report_tray_delivery(
    *, send_id: str, delivery: TrayDelivery, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> TraySendRow:
    with _tray_errors():
        return record_delivery(db_uri=_db_uri(), owner_user_id=owner, send_id=send_id, delivery=delivery)


@router.get(_route(path=FACTORY_TRAY_SENDS_PATH))
def read_tray_sends(*, page_id: str, owner: Owner, open: bool = True) -> TraySendList:
    """``open`` lists the sends that may still change, which desktop main's
    watch reads; ``open=false`` lists the Sent tab's sends (``list_sends``)."""
    with _tray_errors():
        return TraySendList(sends=list_sends(db_uri=_db_uri(), owner_user_id=owner, page_id=page_id, open_only=open))


@router.post(_route(path=FACTORY_TRAY_RESOLVE_PATH), dependencies=_WINDOW)
def resolve_tray_send(*, send_id: str, _held: HandoffHeld, owner: WriteOwner) -> TraySendRow:
    with _tray_errors():
        return resolve_send(db_uri=_db_uri(), owner_user_id=owner, send_id=send_id)


@router.post(_route(path=FACTORY_TRAY_TAKE_BACK_PATH), dependencies=_WINDOW)
def take_back_tray_send(*, send_id: str, _held: HandoffHeld, owner: WriteOwner) -> TraySendRow:
    with _tray_errors():
        return take_back_send(db_uri=_db_uri(), owner_user_id=owner, send_id=send_id)
