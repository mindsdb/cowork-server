"""The event stream's epoch: the first half of every frame id,
``<epoch>:<seq>``.

``seq`` never goes back within an epoch. A restore can bring it back: desktop
main writes the ``VACUUM INTO`` backup over ``cowork.db`` after a failed start
and leaves the restore marker, ``cowork.db.restored``
(``cowork.factory.contract.RESTORE_MARKER_SUFFIX``). The first start that
finds the marker moves the epoch, so every cursor a consumer holds from
before the restore gets **409** ``cursor_stale`` instead of a replay that
skips the events at or below its ``seq``.

The restored tables hold the backup's older epoch, and a dev can copy an
older ``cowork.db`` back by hand, so a counter could repeat an epoch an
earlier start already served. The epoch is read from the clock instead, in
Unix milliseconds, and is never less than the stored one plus one. The
factory lineage's revision seeds it the same way.

On PostgreSQL each organization has a stream of its own, with its own epoch
and its own ``seq`` from 1. ``writable_stream`` makes its row at the
organization's first write.
"""

import logging
import time
from datetime import UTC, datetime

from sqlmodel import Session

from cowork.db.session import sqlite_database_file
from cowork.factory.contract import RESTORE_MARKER_SUFFIX
from cowork.factory.dialect import on_postgresql
from cowork.factory.models import STREAM_ROW_ID, FactoryStreamState
from cowork.factory.write_path import write_transaction

logger = logging.getLogger(__name__)


def next_epoch(*, stored: int) -> int:
    """An epoch above ``stored`` that no earlier start served."""
    return max(stored + 1, time.time_ns() // 1_000_000)


def writable_stream(*, session: Session) -> FactoryStreamState:
    """The stream's row in a write transaction. The Factory's writers run one
    at a time, so two first writes of one organization can't both make it."""
    stream = session.get(FactoryStreamState, STREAM_ROW_ID)
    if stream is not None:
        return stream
    if not on_postgresql(session):
        raise RuntimeError("factory_stream has no row: the factory lineage hasn't run on this database")
    stream = FactoryStreamState(id=STREAM_ROW_ID, epoch=next_epoch(stored=0), last_seq=0, epoch_set_at=datetime.now(UTC))
    session.add(stream)
    session.flush()
    return stream


def settle_stream_epoch(*, db_uri: str) -> None:
    """Move the epoch when the restore marker is there, then delete the marker.

    Runs at start, once the factory lineage is at head, so ``factory_stream``
    exists even in a backup taken before it did. The marker goes only after
    the new epoch commits; a start that stops between the two finds it again
    and moves the epoch once more, which costs nothing.
    """
    database = sqlite_database_file(db_uri=db_uri)
    if database is None:
        return
    marker = database.with_name(database.name + RESTORE_MARKER_SUFFIX)
    if not marker.exists():
        return
    with write_transaction(db_uri=db_uri) as session:
        stream = writable_stream(session=session)
        stream.epoch = next_epoch(stored=stream.epoch)
        stream.epoch_set_at = datetime.now(UTC)
        session.add(stream)
    marker.unlink(missing_ok=True)
    logger.warning(
        "Moved the event stream's epoch after a restore",
        extra={"event": "factory_stream_epoch_moved", "outcome": str(stream.epoch)},
    )
