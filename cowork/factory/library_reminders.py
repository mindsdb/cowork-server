"""Return waiting Library pages to the list when their local reminder falls due."""

import asyncio
import logging
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy import func, literal_column
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, col, select, update

from cowork.factory.dialect import on_postgresql
from cowork.factory.library import _sqlite_busy
from cowork.factory.library_contracts import reminder_timestamp
from cowork.factory.models import LibraryPageRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, startup_sessions, write_transaction

logger = logging.getLogger(__name__)


def _due(*, session: Session, now: datetime):
    # The fixed JSON path matches the partial index, whose expression each
    # database spells its own way. All writers store the instant as UTC, with
    # the same number of fractional digits.
    if on_postgresql(session):
        deadline = col(LibraryPageRow.remind_later).op("->>", return_type=sa.String)(literal_column("'until'"))
    else:
        deadline = func.json_extract(col(LibraryPageRow.remind_later), literal_column("'$.until'"))
    return (
        col(LibraryPageRow.remind_later).is_not(None),
        col(LibraryPageRow.trashed_at).is_(None),
        deadline <= reminder_timestamp(at=now),
    )


def _has_due(*, session: Session, now: datetime) -> bool:
    return session.exec(select(LibraryPageRow.page_id).where(*_due(session=session, now=now)).limit(1)).first() is not None


def _expire(*, session: Session, now: datetime) -> int:
    # Recheck the deadline under the writer lock. Another window may have
    # postponed or trashed a page since the read.
    result = session.exec(update(LibraryPageRow).where(*_due(session=session, now=now)).values(
        read_at=None, remind_later=None, reminder_action_id=None,
    ).execution_options(synchronize_session=False))
    return result.rowcount


def expire_due_reminders(*, db_uri: str, now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    with read_transaction(db_uri=db_uri) as session:
        if not _has_due(session=session, now=now):
            return 0
    with write_transaction(db_uri=db_uri) as session:
        changed = _expire(session=session, now=now)
    if changed:
        notifier_for(db_uri=db_uri).publish_state_change()
    return changed


def expire_reminders_at_start(*, db_uri: str) -> None:
    now = datetime.now(UTC)
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            if not _has_due(session=reader, now=now):
                return
        try:
            with writer.begin():
                _expire(session=writer, now=now)
        except OperationalError as error:
            if not _sqlite_busy(error=error):
                raise
            logger.warning("A busy Library will return overdue reminders on its next check")


async def watch_library_reminders(*, db_uri: str) -> None:
    # Read the wall clock after each wait so an OS sleep or clock change
    # cannot strand a reminder. An idle store takes only an indexed read.
    while True:
        try:
            await asyncio.to_thread(expire_due_reminders, db_uri=db_uri)
        except Exception:
            logger.exception("Could not return due Library reminders")
        await asyncio.sleep(15)
