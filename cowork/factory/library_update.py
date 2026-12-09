"""Start an agent that updates one Library page, with the page's writer kept.

A Start request can name one of the user's analysis pages in its project as
``update_page_id``, while its text still holds that page's ``library:``
address. The Start's ask keeps the page, and the go records the first agent's
launch, and so its session record, as ``started_by == "library_update"`` with
the page. That record alone lets the agent read the page with
``library_read`` and save new versions of it with ``library_write``. Each
version names the agent as its actor, and the page keeps its writer, its
writer's agent and the request its writer answered. Every other write to a
page the agent didn't write still refuses with ``not_your_page``.
"""

import re

from sqlalchemy import ColumnElement, false
from sqlmodel import Session, col

from cowork.factory.ask_answers import AskError
from cowork.factory.contract import StartRefusal
from cowork.factory.library_contracts import ANALYSIS_KINDS
from cowork.factory.models import FactorySessionRecordRow, LibraryPageRow
from cowork.factory.records import LibraryUpdateSessionRecord, session_record
from cowork.factory.write_path import read_transaction


def _updatable_page(*, session: Session, owner_user_id: str, project_id: str, page_id: str) -> LibraryPageRow | None:
    page = session.get(LibraryPageRow, page_id)
    if page is None or (page.owner_user_id, page.project_id) != (owner_user_id, project_id):
        return None
    return page if page.kind in ANALYSIS_KINDS else None


def text_names_page(*, text: str, page_id: str) -> bool:
    """Whether ``text`` holds the page's ``library:`` address: ``library:<page_id>``
    followed by a character that can't continue the id, or by the end of the
    text. A bare id, or one inside another URL, doesn't name the page."""
    return re.search(rf"library:{re.escape(page_id)}(?![0-9a-f])", text) is not None


def _refused(*, detail: StartRefusal) -> AskError:
    return AskError(status_code=422, body={"detail": detail})


def check_update_page(*, session: Session, owner_user_id: str, project_id: str, page_id: str | None, text: str) -> None:
    """Refuse a Start that names a page its first agent can't update. A page in
    the Trash counts as gone, as every Library read treats it."""
    if page_id is None:
        return
    page = _updatable_page(session=session, owner_user_id=owner_user_id, project_id=project_id, page_id=page_id)
    if page is None or page.trashed_at is not None:
        raise _refused(detail="update_page_not_found")
    # The text can take the page away but never add it: a request whose text
    # lost the page's address carries no page.
    if not text_names_page(text=text, page_id=page_id):
        raise _refused(detail="update_page_not_in_text")


def update_page_of(*, session: Session, owner_user_id: str, project_id: str, session_id: str) -> str | None:
    """The page ``session_id`` was started to update, from that session's own record, or None.

    Only the record names it: its launch, its note, its start line and its
    work item name nothing, so text an agent or a user typed can never name a
    page into the grant. A run again of the session carries the page to its
    next attempt (``cowork.factory.handoff_answers``).
    """
    row = session.get(FactorySessionRecordRow, session_id)
    # No other agent's record can grant a page, so its library reads and saves
    # never parse it.
    if row is None or row.started_by != "library_update":
        return None
    record = session_record(row=row)
    if not isinstance(record, LibraryUpdateSessionRecord) or (record.user_id, record.project_id) != (
        owner_user_id, project_id,
    ):
        return None
    return record.update_page_id


def granted_page(
    *, session: Session, owner_user_id: str, project_id: str, session_id: str, page_id: str,
) -> LibraryPageRow | None:
    """The page ``session_id`` was started to update, when that page is ``page_id``
    (``update_page_of``). A page in the Trash is returned as it is, so its
    caller can answer ``not_found`` as it does for the writer.
    """
    if update_page_of(session=session, owner_user_id=owner_user_id, project_id=project_id, session_id=session_id) != page_id:
        return None
    return _updatable_page(session=session, owner_user_id=owner_user_id, project_id=project_id, page_id=page_id)


def granted_read(
    *, db_uri: str, owner_user_id: str, project_id: str, session_id: str, page_id: str,
) -> ColumnElement[bool]:
    """A page filter that matches ``page_id`` when ``session_id`` was started to update it, and nothing otherwise."""
    with read_transaction(db_uri=db_uri) as session:
        granted = granted_page(
            session=session, owner_user_id=owner_user_id, project_id=project_id, session_id=session_id, page_id=page_id,
        )
    return col(LibraryPageRow.page_id) == granted.page_id if granted is not None else false()
