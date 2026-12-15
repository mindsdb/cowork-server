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
frame carries for the owner's own event (``event_stream.frame_body``), so
the page and the live stream share one shape. The page leaves out the
kinds in ``WORK_ITEM_EVENTS_LEFT_OUT``, and it stops before the item that
would take its JSON past ``event_stream.SESSION_EVENTS_PAGE_BYTES``, as an
agent's page does (``event_stream.page_frames``).

The page is read from the stored events alone, so a sidecar that starts
again on the same store answers the same history.
"""

from collections.abc import Callable

from sqlalchemy import Select, union_all
from sqlalchemy.orm import aliased
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import col, select

from cowork.factory.contract import SESSION_EVENT_KINDS
from cowork.factory.event_stream import EventCursor, page_frames, read_stream_position
from cowork.factory.models import FactoryEventRow
from cowork.factory.schemas import WorkItemEventsPage
from cowork.factory.snapshot import joined_member, named_by_work_item, with_members
from cowork.factory.work_items import WorkItemNotFound, owned_work_item_id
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


def work_item_events_query(*, owner_user_id: str, work_item_id: str, after: int, limit: int) -> Select:
    """The owner's events of the stored work item ``work_item_id`` with
    ``seq`` above ``after``, in ``seq`` order, at most ``limit`` of them:
    the events that name the item, and the events that name none from the
    item's member sessions, as two arms of one ``UNION ALL``."""
    def arm(*, query: Select, belongs: Callable[..., ColumnElement[bool]]) -> Select:
        return query.where(
            FactoryEventRow.user_id == owner_user_id, belongs(work_item_id=work_item_id),
            col(FactoryEventRow.kind).not_in(WORK_ITEM_EVENTS_LEFT_OUT), FactoryEventRow.seq > after,
        )

    both = union_all(
        arm(query=select(FactoryEventRow), belongs=named_by_work_item),
        arm(query=with_members(select(FactoryEventRow)), belongs=joined_member),
    ).subquery()
    row = aliased(FactoryEventRow, both)
    return select(row).order_by(col(row.seq)).limit(limit)


def read_work_item_events(
    *, db_uri: str, owner_user_id: str, work_item_id: str, after: int, limit: int, epoch: int | None,
) -> WorkItemEventsPage:
    """Up to ``limit`` of the owner's work item's events with ``seq`` above
    ``after``, in ``seq`` order, read with the stream's position in one
    snapshot. The page stops sooner, with at least one item, once its items'
    JSON passes ``SESSION_EVENTS_PAGE_BYTES`` (``page_frames``).

    Every row the snapshot holds has a ``seq`` at or below its ``last_seq``,
    since ``_store_event`` raises ``last_seq`` in the row's own transaction.
    Raises ``WorkItemNotFound`` for a work item that isn't the owner's, and
    ``CursorStale`` when ``epoch`` names another epoch or ``after`` is past
    the newest event.
    """
    with read_transaction(db_uri=db_uri) as session:
        stored_id = owned_work_item_id(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
        if stored_id is None:
            raise WorkItemNotFound
        position = read_stream_position(session=session)
        if not position.serves(EventCursor(epoch=epoch, seq=after)):
            raise CursorStale
        # One row past the page says whether another page follows.
        rows = session.exec(work_item_events_query(
            owner_user_id=owner_user_id, work_item_id=stored_id, after=after, limit=limit + 1,
        )).all()
    items = page_frames(rows=rows, limit=limit)
    return WorkItemEventsPage(
        items=items, as_of_seq=position.last_seq, epoch=position.epoch, more=len(rows) > len(items),
    )
