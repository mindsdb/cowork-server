"""Private margin conversations in the Library. Reply goes through desktop main's protected tray delivery."""

from fastapi import APIRouter, Depends

from cowork.api.v1.permissions import WindowProof, require
from cowork.factory.contract import (
    FACTORY_LIBRARY_PASSAGE_WRITER_PATH, FACTORY_LIBRARY_THREAD_PATH, FACTORY_LIBRARY_THREADS_PATH,
)
from cowork.factory.library_contracts import Anchor
from cowork.factory.library_threads import (
    LibraryThread,
    PassageWriter,
    ThreadChange,
    ThreadCreate,
    change_thread,
    create_thread,
    list_threads,
    read_passage_writer,
)
from cowork.factory.tray_routes import HandoffHeld, Owner, WriteOwner, _db_uri, _route, _tray_errors, _TrayRoute

router = APIRouter(route_class=_TrayRoute, dependencies=[Depends(require(WindowProof))])


@router.get(_route(path=FACTORY_LIBRARY_THREADS_PATH))
def read_threads(*, page_id: str, _held: HandoffHeld, owner: Owner) -> list[LibraryThread]:
    with _tray_errors():
        return list_threads(db_uri=_db_uri(), owner_user_id=owner, page_id=page_id)


@router.post(_route(path=FACTORY_LIBRARY_THREADS_PATH), status_code=201)
def comment(*, page_id: str, create: ThreadCreate, owner: WriteOwner) -> LibraryThread:
    with _tray_errors():
        return create_thread(db_uri=_db_uri(), owner_user_id=owner, page_id=page_id, create=create)


@router.post(_route(path=FACTORY_LIBRARY_PASSAGE_WRITER_PATH))
def passage_writer(*, page_id: str, anchor: Anchor, _held: HandoffHeld, owner: Owner) -> PassageWriter:
    with _tray_errors():
        return read_passage_writer(db_uri=_db_uri(), owner_user_id=owner, page_id=page_id, anchor=anchor)


@router.patch(_route(path=FACTORY_LIBRARY_THREAD_PATH))
def update_thread(*, page_id: str, thread_id: str, change: ThreadChange, owner: WriteOwner) -> LibraryThread:
    with _tray_errors():
        return change_thread(
            db_uri=_db_uri(), owner_user_id=owner, page_id=page_id, thread_id=thread_id, change=change,
        )
