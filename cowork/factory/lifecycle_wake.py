"""Wake deferred cleanup after a holder's release commits, including an End in a nested transaction."""

from functools import lru_cache

from sqlalchemy import event
from sqlmodel import Session

from cowork.factory.dialect import bound_db_uri
from cowork.factory.notifier import StreamNotifier


@lru_cache
def cleanup_wake(db_uri: str) -> StreamNotifier:
    return StreamNotifier()


def _after_commit(session: Session) -> None:
    if not session.in_nested_transaction() and session.info.pop("factory_cleanup_release", False):
        cleanup_wake(bound_db_uri(session)).publish()


def notify_folder_release(session: Session) -> None:
    if not event.contains(session, "after_commit", _after_commit):
        event.listen(session, "after_commit", _after_commit)
    session.info["factory_cleanup_release"] = True
