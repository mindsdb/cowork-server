"""Read and advance desktop main's notification cursor in the active Factory store."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from cowork import app_secret
from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.contract import FACTORY_NOTIFIER_CURSOR_PATH, NotifierCursor
from cowork.factory.event_stream import EventCursor, read_stream_position
from cowork.factory.models import STREAM_ROW_ID, FactoryNotifierCursorRow
from cowork.factory.schemas import StreamRefusal
from cowork.factory.write_path import read_transaction, write_transaction

router = APIRouter(prefix=FACTORY_NOTIFIER_CURSOR_PATH.removeprefix("/api/v1/factory"))


@router.get("")
def read_notifier_cursor() -> NotifierCursor | None:
    with read_transaction(db_uri=get_app_settings().database.uri) as session:
        row = session.get(FactoryNotifierCursorRow, STREAM_ROW_ID)
        return NotifierCursor.model_validate(row) if row is not None else None


@router.put(
    "", dependencies=[Depends(require(WindowProof))], response_model=NotifierCursor,
    responses={409: {"model": StreamRefusal}},
)
def save_notifier_cursor(*, cursor: NotifierCursor, request: Request) -> NotifierCursor | JSONResponse:
    if app_secret.held_handoff() is None:
        raise WindowProof.refusal(request=request)
    with write_transaction(db_uri=get_app_settings().database.uri) as session:
        position = read_stream_position(session=session)
        if not position.serves(EventCursor(epoch=cursor.epoch, seq=cursor.last_notified_seq)):
            return JSONResponse(status_code=409, content=StreamRefusal(error="cursor_stale").model_dump())
        row = session.get(FactoryNotifierCursorRow, STREAM_ROW_ID)
        # A delayed retry may follow a newer write. After a restore the previous
        # epoch's sequence can be much larger and has no bearing on this one.
        if (
            row is not None and row.epoch == cursor.epoch
            and cursor.last_notified_seq <= row.last_notified_seq <= position.last_seq
        ):
            return NotifierCursor.model_validate(row)
        session.merge(FactoryNotifierCursorRow(
            id=STREAM_ROW_ID, epoch=cursor.epoch, last_notified_seq=cursor.last_notified_seq,
        ))
        return cursor
