"""A work item's history: its stored events, one page at a time, which the
work item's page reads before it follows the stream
(``cowork.factory.contract.WORK_ITEM_EVENTS_PATH``).

An event belongs to the work item by the snapshot's own rule
(``snapshot.of_work_item``): it names the item
(``snapshot.named_by_work_item``), or it names none and its session joined
the item (``snapshot.joined_member``). So the page and the snapshot's
``changed_seq`` agree on which events are the item's. The page reads each
of the two ways as its own arm of one ``UNION ALL``, so each arm finds its
rows through ``ix_factory_events_work_item_seq`` from ``after`` on, never
through the owner's whole history. Each item is the body the stream's
frame carries for its reader (``event_stream.frame_body``), so
the page and the live stream share one shape. The page leaves out the
kinds in ``WORK_ITEM_EVENTS_LEFT_OUT``, and for anyone but the item's author
the events of the asks that are that person's alone
(``snapshot.OWNER_ONLY_ASK_KINDS``). It stops before the item that
would take its JSON past ``event_stream.SESSION_EVENTS_PAGE_BYTES``, as an
agent's page does (``event_stream.page_frames``).

The page is read from the stored events alone, so a sidecar that starts
again on the same store answers the same history.
"""

from collections.abc import Callable

from sqlalchemy import Select, exists, or_, union_all
from sqlalchemy.orm import aliased
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import col, func, select

from cowork.factory.access import readable_owner, work_item_owner
from cowork.factory.contract import SESSION_EVENT_KINDS
from cowork.factory.event_stream import EventCursor, page_frames, read_stream_position
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.schemas import WorkItemEventsPage
from cowork.factory.snapshot import OWNER_ONLY_ASK_KINDS, joined_member, named_by_work_item, with_members
from cowork.factory.work_items import WorkItemNotFound
from cowork.factory.write_path import read_transaction

#: The event kinds a work item's history leaves out: each model request's
#: usage, and the chat kinds an agent's Chat reads by its session
#: (``SESSION_EVENT_KINDS``). Every other kind of the item's events counts,
#: ``send_record.changed`` among them: the Chat read never serves it, and it
#: carries a send's state and reason with no text.
WORK_ITEM_EVENTS_LEFT_OUT = ("usage.request", *SESSION_EVENT_KINDS)


class CursorStale(LookupError):
    """The page's cursor is from another epoch, or past the newest event, as
    ``StreamPosition.serves`` judges a stream's cursor."""


def _of_an_owners_ask() -> ColumnElement[bool]:
    """Whether an event is one of an ask in ``OWNER_ONLY_ASK_KINDS``. A close names its ask's kind only sometimes, so
    the ask's row says it, and the opening of an ask whose row is gone says it itself."""
    data = col(FactoryEventRow.data)
    asked = exists().where(AskRow.ask_id == data["ask_id"].as_string(), col(AskRow.kind).in_(OWNER_ONLY_ASK_KINDS))
    return col(FactoryEventRow.kind).startswith("ask.") & or_(
        asked, func.coalesce(data["kind"].as_string(), "").in_(OWNER_ONLY_ASK_KINDS),
        func.coalesce(data["display_kind"].as_string(), "").in_(OWNER_ONLY_ASK_KINDS),
    )


def work_item_events_query(
    *, owner_user_id: str, work_item_id: str, after: int, limit: int, for_owner: bool = True,
) -> Select:
    """The owner's events of the stored work item ``work_item_id`` with
    ``seq`` above ``after``, in ``seq`` order, at most ``limit`` of them:
    the events that name the item, and the events that name none from the
    item's member sessions, as two arms of one ``UNION ALL``. A page that
    isn't ``for_owner`` leaves out ``_of_an_owners_ask``."""
    def arm(*, query: Select, belongs: Callable[..., ColumnElement[bool]]) -> Select:
        query = query.where(
            FactoryEventRow.user_id == owner_user_id, belongs(work_item_id=work_item_id),
            col(FactoryEventRow.kind).not_in(WORK_ITEM_EVENTS_LEFT_OUT), FactoryEventRow.seq > after,
        )
        return query if for_owner else query.where(~_of_an_owners_ask())

    both = union_all(
        arm(query=select(FactoryEventRow), belongs=named_by_work_item),
        arm(query=with_members(select(FactoryEventRow)), belongs=joined_member),
    ).subquery()
    row = aliased(FactoryEventRow, both)
    return select(row).order_by(col(row.seq)).limit(limit)


def read_work_item_events(
    *, db_uri: str, reader: str, work_item_id: str, after: int, limit: int, epoch: int | None,
) -> WorkItemEventsPage:
    """Up to ``limit`` of the work item's events with ``seq`` above
    ``after``, in ``seq`` order, read with the stream's position in one
    snapshot. The page stops sooner, with at least one item, once its items'
    JSON passes ``SESSION_EVENTS_PAGE_BYTES`` (``page_frames``).

    Every row the snapshot holds has a ``seq`` at or below its ``last_seq``,
    since ``_store_event`` raises ``last_seq`` in the row's own transaction.
    Raises ``WorkItemNotFound`` for a work item ``reader`` may not read
    (``access.readable_owner``), and ``CursorStale`` when ``epoch`` names another epoch or ``after`` is past
    the newest event.
    """
    with read_transaction(db_uri=db_uri) as session:
        item = readable_owner(
            session=session, owner=work_item_owner(session=session, work_item_id=work_item_id), reader=reader,
        )
        if item is None:
            raise WorkItemNotFound
        position = read_stream_position(session=session)
        if not position.serves(EventCursor(epoch=epoch, seq=after)):
            raise CursorStale
        # One row past the page says whether another page follows.
        rows = session.exec(work_item_events_query(
            owner_user_id=item.author, work_item_id=work_item_id, after=after, limit=limit + 1,
            for_owner=item.author == reader,
        )).all()
    items = page_frames(rows=rows, limit=limit, reader=reader)
    return WorkItemEventsPage(
        items=items, as_of_seq=position.last_seq, epoch=position.epoch, more=len(rows) > len(items),
    )
