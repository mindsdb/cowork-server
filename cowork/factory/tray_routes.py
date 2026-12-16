"""The Library tray's routes, and the routes of the text sends desktop main
queues beside the tray's sends.

The window adds, lists and removes a page's notes, lists a page's sends, a
work item's sends across its pages or every open send, and resolves one or
takes it back to the tray (Back to tray). Desktop main alone makes a send,
reports its delivery, releases a queued send, edits a queued send's notes
and types a stalled send again (Retry or Ask again), so those take the
launch's app secret as well as the window's proof. It also writes each text
send's record, marks the words of a closed one taken back into a box,
resolves a stalled one, and reads every queued send and the words owed back
at the first sidecar ready of an app run for each store. The window lists a
session's text sends after their typing. That start read closes each record
a prompt already took as typed, so it takes the app secret and the guards of
a write too. The release, the notes edit, the Retry and the send-record
routes rebuild the path's send or record id from its number
(``tray.send_key``, ``send_records.record_key``), so no read takes the
request's text, and an id they can't rebuild is ``not_found``. Every write
also takes the signed-in assertion and refuses under a tenant scope, as the
Library's intake does, since a note's text and a text send's words are later
typed as the user's own words. The window's reads check only the signed-in
owner, as the Library's page reads do.

Every refusal names a ``TrayRefusal`` code, the ``TrayReason`` of a send
refused before it is made, or a ``SendRecordRefusal`` code, in ``detail``
and in ``ERROR_CODE_HEADER``. A body or query the route can't read answers
422 ``invalid_argument``.
"""

from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from typing import Annotated, Any, get_args

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import (
    ERROR_CODE_HEADER,
    FACTORY_QUEUED_SENDS_PATH,
    FACTORY_SEND_RECORD_PATH,
    FACTORY_SEND_RECORD_RESOLVE_PATH,
    FACTORY_SEND_RECORD_TAKEN_PATH,
    FACTORY_SEND_RECORDS_PATH,
    FACTORY_TRAY_COORDINATOR_PATH,
    FACTORY_TRAY_PREVIEW_PATH,
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_NOTE_PATH,
    FACTORY_TRAY_NOTES_PATH,
    FACTORY_TRAY_RELEASE_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    FACTORY_TRAY_REOPEN_PATH,
    FACTORY_TRAY_RETRY_PATH,
    FACTORY_TRAY_SEND_NOTES_PATH,
    FACTORY_TRAY_SEND_PATH,
    FACTORY_TRAY_SENDS_PATH,
    FACTORY_TRAY_TAKE_BACK_PATH,
)
from cowork.factory.launch_routes import FACTORY_PREFIX, require_launch_app_secret
from cowork.factory.library_routes import library_owner, refuse_without_handoff, signed_in_owner
from cowork.factory.send_record_contracts import (
    QueuedSends,
    SendRecordAnswer,
    SendRecordList,
    SendRecordRefusal,
    SendRecordRow,
    SendRecordWrite,
)
from cowork.factory.send_records import (
    SendRecordError,
    list_send_records,
    queued_sends,
    record_key,
    resolve_send_record,
    take_send_record,
    write_send_record,
)
from cowork.factory.tray import (
    TrayError,
    TraySendRefusal,
    TrayStale,
    create_note,
    delete_note,
    edit_send_notes,
    list_notes,
    list_sends,
    list_work_item_sends,
    preview_send,
    record_delivery,
    release_send,
    resolve_send,
    retry_send,
    send_key,
    send_notes,
    take_back_send,
)
from cowork.factory.tray_contracts import (
    TrayDelivery,
    TrayNote,
    TrayNoteCreate,
    TrayNoteList,
    TrayNotesEdit,
    TrayPreview,
    TrayRefusal,
    TrayRelease,
    TrayRetry,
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
                raise HTTPException(
                    status_code=422, detail="invalid_argument", headers={ERROR_CODE_HEADER: "invalid_argument"},
                ) from None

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
    "send_queued": 409,
    "send_not_queued": 409,
    "send_not_retryable": 409,
    "reopen_unavailable": 409,
    "checkout_unavailable": 409,
    "go_used": 409,
    "skill_unavailable": 409,
    "team_sources_unreadable": 409,
    "branch_not_held": 409,
    "work_item_not_found": 404,
    "invalid_argument": 422,
    "stale_passage": 422,
    "no_writer": 422,
    "no_coordinator": 422,
    "queue_full": 422,
    "engine_unavailable": 422,
    "message_too_long": 422,
    "harness_not_supported": 422,
}
_SEND_REFUSALS = frozenset(get_args(TraySendRefusal))
#: Each send-record refusal's status.
SEND_RECORD_REFUSAL_STATUS: dict[SendRecordRefusal, int] = {
    "not_found": 404,
    "send_record_closed": 409,
    "send_record_queued": 409,
    "send_record_not_open": 409,
    "invalid_argument": 422,
    "harness_not_supported": 422,
}


def _route(*, path: str) -> str:
    return path.removeprefix(FACTORY_PREFIX)


def _db_uri() -> str:
    return get_app_settings().database.uri


@contextmanager
def _tray_errors() -> Iterator[None]:
    try:
        yield
    except TrayError as error:
        headers = {ERROR_CODE_HEADER: error.code}
        if error.code in _SEND_REFUSALS:
            headers[_REASON_HEADER] = error.code
        raise HTTPException(status_code=REFUSAL_STATUS[error.code], detail=error.code, headers=headers) from None


@contextmanager
def _send_record_errors() -> Iterator[None]:
    try:
        yield
    except SendRecordError as error:
        raise HTTPException(
            status_code=SEND_RECORD_REFUSAL_STATUS[error.code], detail=error.code,
            headers={ERROR_CODE_HEADER: error.code},
        ) from None


def _send_key(*, send_id: str) -> str:
    """The send id rebuilt from its number (``tray.send_key``); any other text is ``not_found``."""
    key = send_key(send_id)
    if key is None:
        raise TrayError(code="not_found")
    return key


def _record_key(*, record_id: str) -> str:
    """The record id rebuilt from its number (``send_records.record_key``); any other text is ``not_found``."""
    key = record_key(record_id)
    if key is None:
        raise SendRecordError(code="not_found")
    return key


_WINDOW = [Depends(require(WindowProof))]
Owner = Annotated[str, Depends(library_owner)]
#: The owner of a write: a held hand-off, the signed-in assertion and no tenant scope.
WriteOwner = Annotated[str, Depends(signed_in_owner)]
#: A held hand-off, which the send and the delivery check ahead of the app
#: secret, so a server outside a desktop launch refuses them as it refuses
#: every other tray write.
HandoffHeld = Annotated[None, Depends(refuse_without_handoff)]
LaunchAppSecret = Annotated[None, Depends(require_launch_app_secret)]


@router.post(_route(path=FACTORY_TRAY_NOTES_PATH), status_code=201, dependencies=_WINDOW)
def add_tray_note(*, create: TrayNoteCreate, owner: WriteOwner) -> TrayNote:
    with _tray_errors():
        return create_note(db_uri=_db_uri(), owner_user_id=owner, create=create)


@router.get(_route(path=FACTORY_TRAY_NOTES_PATH))
def read_tray_notes(*, page_id: str, owner: Owner) -> TrayNoteList:
    with _tray_errors():
        return list_notes(db_uri=_db_uri(), owner_user_id=owner, page_id=page_id)


@router.delete(_route(path=FACTORY_TRAY_NOTE_PATH), status_code=204, dependencies=_WINDOW)
def remove_tray_note(*, note_id: str, owner: WriteOwner) -> Response:
    with _tray_errors():
        delete_note(db_uri=_db_uri(), owner_user_id=owner, note_id=note_id)
    return Response(status_code=204)


def _stale_refusal(*, stale: TrayStale) -> JSONResponse:
    """The 422 ``stale_passage`` refusal, which names the stale notes (``TrayStaleNotes``)."""
    return JSONResponse(
        status_code=422, content=TrayStaleNotes(notes=stale.note_ids).model_dump(),
        headers={_REASON_HEADER: "stale_passage", ERROR_CODE_HEADER: "stale_passage"},
    )


@router.post(_route(path=FACTORY_TRAY_PREVIEW_PATH), response_model=TrayPreview, dependencies=_WINDOW)
def preview_tray_send(*, send: TraySendRequest, owner: WriteOwner) -> TrayPreview | JSONResponse:
    with _tray_errors():
        try:
            return preview_send(db_uri=_db_uri(), owner_user_id=owner, request=send)
        except TrayStale as stale:
            return _stale_refusal(stale=stale)


@router.post(_route(path=FACTORY_TRAY_COORDINATOR_PATH), response_model=TraySendAnswer, dependencies=_WINDOW)
def transfer_tray_send(
    *, send_id: str, retry: TrayRetry, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> TraySendAnswer | JSONResponse:
    with _tray_errors():
        try:
            return retry_send(db_uri=_db_uri(), owner_user_id=owner, send_id=_send_key(send_id=send_id),
                              retry=retry, to_coordinator=True)
        except TrayStale as stale:
            return _stale_refusal(stale=stale)


@router.post(_route(path=FACTORY_TRAY_SEND_PATH), response_model=TraySendAnswer, dependencies=_WINDOW)
def send_tray_notes(
    *, send: TraySendRequest, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> TraySendAnswer | JSONResponse:
    with _tray_errors():
        try:
            return send_notes(db_uri=_db_uri(), owner_user_id=owner, request=send)
        except TrayStale as stale:
            return _stale_refusal(stale=stale)


@router.post(_route(path=FACTORY_TRAY_DELIVERY_PATH), dependencies=_WINDOW)
def report_tray_delivery(
    *, send_id: str, delivery: TrayDelivery, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> TraySendRow:
    with _tray_errors():
        return record_delivery(db_uri=_db_uri(), owner_user_id=owner, send_id=send_id, delivery=delivery)


@router.get(_route(path=FACTORY_TRAY_SENDS_PATH))
def read_tray_sends(
    *, owner: Owner, page_id: str | None = None, work_item_id: str | None = None, open: bool = True,
) -> TraySendList:
    """A page's sends, or with ``work_item_id`` a work item's sends across
    its pages (``list_work_item_sends``), or with neither the open sends of
    every page; both together are refused with ``invalid_argument``.
    ``open`` lists the sends that may still change, which desktop main's
    watch reads; ``open=false`` lists the Sent tab's sends (``list_sends``),
    and with neither id it is refused with ``invalid_argument``."""
    with _tray_errors():
        if work_item_id is None:
            sends = list_sends(db_uri=_db_uri(), owner_user_id=owner, page_id=page_id, open_only=open)
        elif page_id is None:
            sends = list_work_item_sends(
                db_uri=_db_uri(), owner_user_id=owner, work_item_id=work_item_id, open_only=open,
            )
        else:
            raise TrayError(code="invalid_argument")
        return TraySendList(sends=sends)


@router.post(_route(path=FACTORY_TRAY_RESOLVE_PATH), dependencies=_WINDOW)
def resolve_tray_send(*, send_id: str, owner: WriteOwner) -> TraySendRow:
    with _tray_errors():
        return resolve_send(db_uri=_db_uri(), owner_user_id=owner, send_id=send_id)


@router.post(_route(path=FACTORY_TRAY_TAKE_BACK_PATH), dependencies=_WINDOW)
def take_back_tray_send(*, send_id: str, owner: WriteOwner) -> TraySendRow:
    with _tray_errors():
        return take_back_send(db_uri=_db_uri(), owner_user_id=owner, send_id=send_id)


@router.post(_route(path=FACTORY_TRAY_RELEASE_PATH), dependencies=_WINDOW)
def release_tray_send(
    *, send_id: str, release: TrayRelease, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> TraySendAnswer:
    with _tray_errors():
        return release_send(db_uri=_db_uri(), owner_user_id=owner, send_id=_send_key(send_id=send_id), release=release)


@router.post(_route(path=FACTORY_TRAY_RETRY_PATH), response_model=TraySendAnswer, dependencies=_WINDOW)
def retry_tray_send(
    *, send_id: str, retry: TrayRetry, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> TraySendAnswer | JSONResponse:
    """The user's Retry or Ask again (``retry_send``), refused as a send is."""
    with _tray_errors():
        try:
            return retry_send(db_uri=_db_uri(), owner_user_id=owner, send_id=_send_key(send_id=send_id), retry=retry)
        except TrayStale as stale:
            return _stale_refusal(stale=stale)


@router.post(_route(path=FACTORY_TRAY_REOPEN_PATH), response_model=TraySendAnswer, dependencies=_WINDOW)
def reopen_tray_send(
    *, send_id: str, retry: TrayRetry, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> TraySendAnswer | JSONResponse:
    """Send from the composer of an ended Codex · MindsHub or Anton writer, or desktop main's fallback
    for a writer of any harness that runs again. A hosted reopen can report not_reopenable, or running
    when this run holds the live tab. Both paths call retry_send with reopen."""
    with _tray_errors():
        try:
            return retry_send(db_uri=_db_uri(), owner_user_id=owner, send_id=_send_key(send_id=send_id), retry=retry,
                              reopen=True)
        except TrayStale as stale:
            return _stale_refusal(stale=stale)


@router.post(_route(path=FACTORY_TRAY_SEND_NOTES_PATH), dependencies=_WINDOW)
def edit_tray_send_notes(
    *, send_id: str, edit: TrayNotesEdit, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> TraySendRow:
    with _tray_errors():
        return edit_send_notes(db_uri=_db_uri(), owner_user_id=owner, send_id=_send_key(send_id=send_id), edit=edit)


@router.put(_route(path=FACTORY_SEND_RECORD_PATH), dependencies=_WINDOW)
def write_text_send_record(
    *, record_id: str, write: SendRecordWrite, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> SendRecordAnswer:
    with _send_record_errors():
        return write_send_record(
            db_uri=_db_uri(), owner_user_id=owner, record_id=_record_key(record_id=record_id), write=write,
        )


@router.post(_route(path=FACTORY_SEND_RECORD_TAKEN_PATH), dependencies=_WINDOW)
def take_text_send_record(
    *, record_id: str, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> SendRecordRow:
    """A box took back the words of a text send that closed unsent (``take_send_record``)."""
    with _send_record_errors():
        return take_send_record(db_uri=_db_uri(), owner_user_id=owner, record_id=_record_key(record_id=record_id))


@router.post(_route(path=FACTORY_SEND_RECORD_RESOLVE_PATH), dependencies=_WINDOW)
def resolve_text_send_record(
    *, record_id: str, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner,
) -> SendRecordRow:
    """The user's Resolve of a stalled text send (``resolve_send_record``)."""
    with _send_record_errors():
        return resolve_send_record(db_uri=_db_uri(), owner_user_id=owner, record_id=_record_key(record_id=record_id))


@router.get(_route(path=FACTORY_SEND_RECORDS_PATH))
def read_text_send_records(*, session_id: str, owner: Owner) -> SendRecordList:
    """The owner's text sends to ``session_id`` after their typing, with
    their text, which Chat and the coordinator's panel show
    (``list_send_records``)."""
    return list_send_records(db_uri=_db_uri(), owner_user_id=owner, session_id=session_id)


@router.get(_route(path=FACTORY_QUEUED_SENDS_PATH), dependencies=_WINDOW)
def read_queued_sends(*, _held: HandoffHeld, _secret: LaunchAppSecret, owner: WriteOwner) -> QueuedSends:
    """Every send that waits in desktop main's queue, and the words of each
    text send that closed unsent and that no box took back yet, which
    desktop main reads at the first sidecar ready of an app run for each
    store (``queued_sends``). The read first closes each record a prompt
    already took as typed, so it takes the guards of desktop main's writes."""
    return queued_sends(db_uri=_db_uri(), owner_user_id=owner)
