"""Register the desktop's canonical memory files and reconcile edits with their version history."""

import errno
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from sqlalchemy import event, inspect
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import ORMExecuteState, Session as OrmSession, SessionTransaction, object_session
from sqlmodel import Session, col, select

from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.ask_answers import AskError
from cowork.factory.library import _sqlite_busy
from cowork.factory.memory_change_versions import recover_memory_change_asks
from cowork.factory.memory_versions import capture_slot_file, changed_slot_file
from cowork.factory.models import MemorySlotVersion
from cowork.factory.repository_memory import repository_store, repository_tier_keys, tier_of
from cowork.factory.watched_files import MANAGED_PROJECT_KEY, REPOSITORY_KEY_PREFIX, STANDARDS_KEY, memory_tier_folder
from cowork.factory.write_path import read_transaction, startup_sessions, write_transaction
from cowork.harnesses.memory.registry import SLOT_REGISTRY, STANDARD_REGISTRY, MemorySlot
from cowork.harnesses.memory.store import PROJECT_SLOTS, GlobalMemoryStore, ProjectMemoryStore, StandardsStore
from cowork.managed import managed_folder
from cowork.models.project import Project

logger = logging.getLogger(__name__)
_project_listeners: dict[URL, list[Callable[[], None]]] = {}
_listener_lock = Lock()
_PROJECT_CHANGES = "factory_changed_memory_projects"


def _targets(*, session: Session) -> dict[Path, tuple[str, str]]:
    global_dir = GlobalMemoryStore(scope=LOCAL_SCOPE).root.absolute()
    files = {global_dir / meta.filename: ("", slot.value) for slot, meta in SLOT_REGISTRY.items()}
    standards_dir = StandardsStore().root.absolute()
    files.update({standards_dir / meta.filename: (STANDARDS_KEY, kind.value) for kind, meta in STANDARD_REGISTRY.items()})
    if managed := managed_folder():
        files.update({managed.memory_dir.absolute() / meta.filename: (MANAGED_PROJECT_KEY, slot.value)
                      for slot, meta in SLOT_REGISTRY.items()})
    # Factory-only stores have no public project inventory.
    if inspect(session.connection()).has_table(Project.__tablename__):
        projects = session.exec(select(Project.id, Project.path).where(col(Project.org_id).is_(None)))
        for project_id, path in projects:
            directory = ProjectMemoryStore(Path(path)).root.absolute()
            for slot in PROJECT_SLOTS:
                files[directory / SLOT_REGISTRY[slot].filename] = (str(project_id), slot.value)
    # A repository tier on disk, and one Cowork versioned whose folder is gone, so its removal is seen.
    versioned = session.exec(select(MemorySlotVersion.project_key).distinct().where(
        col(MemorySlotVersion.project_key).startswith(REPOSITORY_KEY_PREFIX, autoescape=True),
    )).all()
    for key in sorted({*repository_tier_keys(), *versioned}):
        if tier_of(key=key) is not None:
            files[repository_store(key=key).root.absolute() / SLOT_REGISTRY[MemorySlot.LESSONS].filename] = (
                key, MemorySlot.LESSONS.value)
    return files


def memory_watch_targets(*, db_uri: str) -> dict[Path, tuple[str, str]]:
    with read_transaction(db_uri=db_uri) as session:
        return _targets(session=session)


def memory_tier_exists(*, directory: Path, project_key: str) -> bool:
    """Check the tier itself, including a project's directory and its .anton parent, without following links."""
    try:
        with memory_tier_folder(directory=directory, project_key=project_key):
            return True
    except ValueError:
        logger.warning("Ignoring an invalid registered memory tier")
        return False
    except OSError as error:
        if error.errno not in (errno.ELOOP, errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM):
            logger.warning("Could not inspect a memory tier", extra={"error_class": type(error).__name__})
        return False


def check_memory_slot(*, db_uri: str, project_key: str, slot: str) -> None:
    try:
        with write_transaction(db_uri=db_uri) as session:
            capture_slot_file(session=session, key=project_key, slot=slot)
    except AskError as error:
        # The writer wraps filesystem errors for the rule-card API. Let the
        # watcher retry temporary open failures; a refused link or invalid text
        # has a different cause and keeps the previous history.
        if isinstance(error.__cause__, OSError):
            raise error.__cause__ from None
        logger.warning("Could not check a watched memory slot", extra={"slot": slot, "reason": error.body["detail"]})


def capture_outside_slots(*, db_uri: str) -> None:
    """Recover edits made while the sidecar was down. An unchanged slot takes no writer lock."""
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            targets = _targets(session=reader)
        for key, slot in targets.values():
            try:
                with reader.begin():
                    changed = changed_slot_file(session=reader, key=key, slot=slot) is not None
                if changed:
                    with writer.begin():
                        capture_slot_file(session=writer, key=key, slot=slot)
            except AskError as error:
                logger.warning("Could not check a memory slot at start", extra={"slot": slot, "reason": error.body["detail"]})
            except OperationalError as error:
                if not _sqlite_busy(error=error):
                    raise
                logger.warning("Deferred memory checks at start while another process holds the store writer")
                return

    try:
        recover_memory_change_asks(db_uri=db_uri, include_legacy=True)
    except OperationalError as error:
        if not _sqlite_busy(error=error):
            raise
        logger.warning("Deferred outside memory cards until the watcher can acquire the store writer")


@event.listens_for(Project, "after_insert")
@event.listens_for(Project, "after_delete")
def _project_changed(mapper, connection, project: Project) -> None:
    session = object_session(project)
    if session is not None and connection.engine.url in _project_listeners:
        transaction = session.get_nested_transaction() or session.get_transaction()
        session.info.setdefault(_PROJECT_CHANGES, set()).add(transaction)


def watch_repository_tiers(*, session: Session) -> None:
    """Refresh the watched files after ``session`` commits, as a Project change does. A repository tier's first
    saved fact makes a file the watcher's targets don't name yet."""
    if session.get_bind().engine.url in _project_listeners:
        transaction = session.get_nested_transaction() or session.get_transaction()
        session.info.setdefault(_PROJECT_CHANGES, set()).add(transaction)


@event.listens_for(Project, "after_update")
def _project_updated(mapper, connection, project: Project) -> None:
    attrs = inspect(project).attrs
    if attrs.path.history.has_changes() or attrs.is_active.history.has_changes():
        _project_changed(mapper, connection, project)


@event.listens_for(OrmSession, "do_orm_execute")
def _project_statement(state: ORMExecuteState) -> None:
    # Provisioning General and repairing a stale path issue SQL directly,
    # so neither change emits the mapper callbacks used by other projects.
    if not _project_listeners or not (state.is_update or state.is_insert or state.is_delete):
        return
    if getattr(state.statement.table, "name", None) != Project.__tablename__:
        return
    session = state.session
    if session.get_bind(**state.bind_arguments).engine.url in _project_listeners:
        # The first statement in a session fires this hook just before autobegin.
        transaction = session.get_nested_transaction() or session.get_transaction()
        session.info.setdefault(_PROJECT_CHANGES, set()).add(transaction)


@event.listens_for(OrmSession, "after_commit")
def _project_committed(session: OrmSession) -> None:
    changed = session.info.get(_PROJECT_CHANGES)
    if not changed:
        return
    transaction = session.get_nested_transaction() or session.get_transaction()
    if transaction is None:
        return
    if transaction.parent is not None:
        if transaction in changed:
            changed.add(transaction.parent)
        return
    if transaction not in changed and None not in changed:
        return
    with _listener_lock:
        callbacks = tuple(_project_listeners.get(session.get_bind(mapper=Project).engine.url, ()))
    for callback in callbacks:
        callback()


@event.listens_for(OrmSession, "after_transaction_end")
def _transaction_ended(session: OrmSession, transaction: SessionTransaction) -> None:
    changed = session.info.get(_PROJECT_CHANGES)
    if changed:
        changed.discard(transaction)
        if transaction.parent is None or not changed:
            session.info.pop(_PROJECT_CHANGES)


@contextmanager
def track_memory_projects(*, db_uri: str, refresh: Callable[[], None]) -> Iterator[None]:
    """Refresh after a registered project changes, without altering ORM listeners during a concurrent flush."""
    database = make_url(db_uri)
    with _listener_lock:
        _project_listeners.setdefault(database, []).append(refresh)
    try:
        yield
    finally:
        with _listener_lock:
            callbacks = _project_listeners[database]
            callbacks.remove(refresh)
            if not callbacks:
                del _project_listeners[database]
