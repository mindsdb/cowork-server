"""The timed checks of the tray's sends and of the text sends' records, which
move a stalled send to Needs attention.

A ``typed`` tray send, or a ``next_step`` one whose turn ended, that no
prompt held by its check (``TRAY_SUBMIT_CHECK_SECONDS``) moves to
``needs_attention`` with ``typed_not_sent``, an unread reopen to ``reopen_unconfirmed``, and a ``queued`` one that waited
in desktop main's queue past its check (``TRAY_QUEUED_CHECK_SECONDS``) with
``queued_too_long``. A text send's record does the same from ``written`` and
``queued`` (``send_records.settle_due_records``). The delivery reports, the
record writes and the turn-end joins set each check (``tray``,
``send_records``, ``tray_joins``). A message typed into a tab whose hooks
can't confirm a prompt gets no submit check, and drops one it still has when
that falls due. A background worker settles the sends and records that fall
due every ``TRAY_CHECK_INTERVAL_SECONDS``, and once at the sidecar's start.
"""

import asyncio
import logging
from datetime import UTC, datetime

from sqlalchemy import and_, or_
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, select

from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import STREAM_SOURCES
from cowork.factory.models import FactorySendRecordRow, FactorySessionRow, LibraryTraySendRow
from cowork.factory.notifier import notifier_for
from cowork.factory.send_records import due_records, settle_due_records
from cowork.factory.tray_joins import QUEUED_CHECK, attend, hooks_can_confirm, send_changed
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: How often the worker looks for sends whose check fell due. A check reads
#: Needs attention at most this long after it falls due.
TRAY_CHECK_INTERVAL_SECONDS = 5.0


def _due(*, now: datetime) -> tuple[ColumnElement[bool], ...]:
    """The sends whose check fell due by ``now`` and that still wait on it:
    a typed send or a hosted reopen no prompt holds, and a queued one that doesn't wait on the
    user's dialog (``needs_you``)."""
    send = LibraryTraySendRow
    projection = col(FactorySessionRow.projection)
    active_anton = select(FactorySessionRow.session_id).where(
        FactorySessionRow.session_id == send.session_id, FactorySessionRow.user_id == send.owner_user_id,
        FactorySessionRow.project_id == send.project_id,
        projection["state"].as_string().in_(("working", "needs_you", "waiting_on_approval")),
        projection["turn_index"].as_integer().is_not(None), projection["idle_under_ask"].as_boolean().is_not(True),
    ).exists()
    anton_queue = and_(send.harness == "anton", send.state == "next_step")
    return (
        # Earlier sends in idle chats had no deadline and can have lost their window.
        or_(col(send.check_due_at) <= now, and_(anton_queue, col(send.check_due_at).is_(None),
                                               col(send.updated_at) <= now - QUEUED_CHECK)),
        ~and_(anton_queue, active_anton),
        or_(
            and_(col(LibraryTraySendRow.state).in_(("typed", "next_step", "proposed")),
                 col(LibraryTraySendRow.reading_turn_index).is_(None)),
            and_(LibraryTraySendRow.state == "queued", LibraryTraySendRow.reason != "needs_you"),
        ),
    )


def _settle(*, session: Session, now: datetime) -> int:
    """Move each due send to ``needs_attention`` at ``now``, with its change
    event, under the writer lock, which rechecks that the send still waits
    on the check; how many moved. A send typed into a hosted tab whose hooks
    can no longer confirm a prompt drops its check instead: the sidecar
    learns that of a tab only some time after its start."""
    # An earlier queued Anton send has no deadline, and SQLite sorts its NULL first.
    sends = session.exec(select(LibraryTraySendRow).where(*_due(now=now)).order_by(
        col(LibraryTraySendRow.check_due_at).nulls_first(), col(LibraryTraySendRow.send_id),
    )).all()
    moved: list[LibraryTraySendRow] = []
    for send in sends:
        session.add(send)
        if (send.state in ("typed", "next_step") and send.harness not in STREAM_SOURCES
                and not hooks_can_confirm(session=session, send=send)):
            send.check_due_at = None
            continue
        waited = send.state == "queued" or (send.state == "next_step" and send.harness in STREAM_SOURCES)
        reason = "queued_too_long" if waited else "typed_not_sent"
        attend(send=send, reason="reopen_unconfirmed" if send.state == "proposed" else reason, at=now)
        moved.append(send)
    session.flush()
    for send in moved:
        append_in_transaction(session=session, event=send_changed(session=session, send=send, source="sidecar"))
    return len(moved)


def settle_due_sends(*, db_uri: str, now: datetime | None = None) -> int:
    """Move each tray send and each text send's record whose check fell due
    by ``now``, the clock by default, to ``needs_attention``; how many
    moved. A store with no due send or record takes no writer lock."""
    now = now or datetime.now(UTC)
    with read_transaction(db_uri=db_uri) as session:
        send = session.exec(select(LibraryTraySendRow.send_id).where(*_due(now=now)).limit(1)).first()
        record = session.exec(select(FactorySendRecordRow.record_id).where(*due_records(now=now)).limit(1)).first()
        if send is None and record is None:
            return 0
    with write_transaction(db_uri=db_uri) as session:
        moved = _settle(session=session, now=now) + settle_due_records(session=session, now=now)
    if moved:
        notifier_for(db_uri=db_uri).publish()
    return moved


async def watch_send_checks(*, db_uri: str) -> None:
    """Settle the due checks at once, for the ones that fell due while no
    sidecar ran, and then every ``TRAY_CHECK_INTERVAL_SECONDS``. The clock is
    read after each wait, so an OS sleep or a clock change strands no check.
    A failed pass, as with a writer lock another process holds, is logged,
    and the next pass tries again."""
    from cowork.factory.tray_native import wake_engine_sends

    while True:
        try:
            await asyncio.to_thread(settle_due_sends, db_uri=db_uri)
            await asyncio.to_thread(wake_engine_sends, db_uri=db_uri)
        except Exception:
            logger.exception(
                "Could not settle the sends' due checks", extra={"event": "factory_send_checks_failed"},
            )
        await asyncio.sleep(TRAY_CHECK_INTERVAL_SECONDS)
