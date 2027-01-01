"""Shared fixtures for deletions and their recovery in a project's own Library folder."""

import hashlib
import json
import logging
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy.exc import OperationalError

from cowork.common.structured_logging import make_formatter
from cowork.factory import library, library_purge
from tests.factory.test_factory_lineage import LIBRARY_FOLDER_ROLLBACK
from tests.factory.test_library_own_folder_files import _own_folder
from tests.factory.test_library_project_folder import OWNER, _keeps_file, _row, _store_page


def _fingerprint(*, file: Path) -> tuple[str, int, int]:
    """What a delete that rewrote or replaced the file would change: its bytes' sha256, its inode and its mtime."""
    info = os.lstat(file)
    return hashlib.sha256(file.read_bytes()).hexdigest(), info.st_ino, info.st_mtime_ns


def _archived_page_in_own_folder(*, db_uri: str, project_id: str, tmp_path: Path) -> tuple[str, Path]:
    """A page Cowork made in the project's own Library folder, archived, and its file."""
    folder = _own_folder(db_uri=db_uri, project_id=project_id, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project_id, kind="source")
    file = folder / _row(db_uri=db_uri, page_id=page_id).path
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    return page_id, file


def _left_in(folder: Path) -> dict[str, bytes]:
    return {entry.name: entry.read_bytes() for entry in sorted(folder.iterdir()) if entry.is_file()}


#: The hidden name the delete gives a page's file while it checks it.
SET_ASIDE = re.compile(r"\.cowork-purge-[0-9a-f]{12}-[0-9a-f]{16}\.purge")


def _logged(record: logging.LogRecord) -> dict[str, object]:
    """A delete warning's event, page and file, as the sidecar's JSON log line keeps them (``make_formatter``)."""
    line = json.loads(make_formatter().format(record))
    return {field: line[field] for field in ("event", "page_id", "kept_file", "set_aside_file") if field in line}


def _marker(*, db_uri: str, page_id: str) -> tuple[str, str] | None:
    """What the page's marker records, its Library folder and the hidden file's path there, or None."""
    row = _row(db_uri=db_uri, page_id=page_id)
    return None if row is None or row.set_aside_root is None else (row.set_aside_root, row.set_aside_path)


def _marker_of(*, own: Path, aside: str, folder: str = "source") -> tuple[str, str]:
    """The marker a delete writes for a file it moves to ``aside`` in ``folder`` of the Library folder ``own``."""
    return str(own), f"{folder}/{aside}"


def _delete_refusal(*, db_uri: str, page_id: str, keep_file: bool | None = None) -> str | None:
    """The code the window's Delete of ``page_id`` answers (``library.delete_archived``), or None when the page went.
    It sends ``keep_file``, by default what the page's dialog says about its file (``_keeps_file``)."""
    if keep_file is None:
        keep_file = _keeps_file(db_uri=db_uri, page_id=page_id)
    try:
        library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=keep_file)
    except library.LibraryError as error:
        return error.code
    return None


def _crash_after_the_move(*, home, page_id: str, file: Path, monkeypatch) -> str:
    """A delete of the page alone that stops right after it moved the page's file aside, as a crash does: the file
    sits under the delete's hidden name, alone in its folder, and the page stays archived. The delete's dialog said
    the file goes, as when the person edited it after the window's list was read. Returns the hidden name."""

    class Crash(BaseException):
        pass

    def crash(**_arguments):
        raise Crash

    with monkeypatch.context() as patch:
        patch.setattr(library_purge, "_settle_set_aside", crash)
        with pytest.raises(Crash):
            library.delete_archived(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    left = _files_in(file.parent)
    assert len(left) == 1 and SET_ASIDE.fullmatch(next(iter(left)))
    assert home.rows(sql="SELECT COUNT(*) FROM library_pages WHERE page_id = ? AND trashed_at IS NOT NULL",
                     parameters=(page_id,)) == [(1,)]
    return next(iter(left))


def _warnings(*, caplog, logger_name: str) -> list[tuple[str, str, str]]:
    return [
        (record.event, record.page_id, record.reason) for record in caplog.records
        if record.name == logger_name and record.levelno == logging.WARNING
    ]


def _downgrade_here(*, db_uri: str) -> tuple[str, ...]:
    """Roll the Library folder back in this process (``LIBRARY_FOLDER_ROLLBACK``), as the alembic command line does,
    and return the heads it reaches."""
    from alembic import command

    from cowork.factory import lineage
    from cowork.factory.connection_rules import migration_engine

    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, LIBRARY_FOLDER_ROLLBACK)
            return lineage.factory_heads(connection=connection)
    finally:
        engine.dispose()


def _warned_about(*, caplog, page_id: str) -> list[str]:
    """The events of each warning logged about the page."""
    return [
        record.event for record in caplog.records
        if record.levelno >= logging.WARNING and getattr(record, "page_id", None) == page_id
    ]


class _Crash(BaseException):
    """Stands in for the sidecar's process ending at this point: no ``except Exception`` of the delete runs, as none
    does when the process ends."""


def _crash(**_arguments) -> None:
    raise _Crash


def _mark_with_nothing_aside(*, home, page_id: str, monkeypatch, trigger: str) -> None:
    """One delete that commits the page's marker and leaves no file under its hidden name: another process holds the
    writer when the delete's own write starts and when the write that clears its marker after the failure starts
    (``busy-writer``), so the Delete fails with SQLite's busy error, the sidecar ends between the mark and the move
    (``crash-before-the-move``), or it ends after the delete unlinked the file, Cowork's own bytes, and before its
    write committed (``crash-after-the-unlink``)."""
    db_uri = home.db_uri
    with monkeypatch.context() as patch:
        if trigger == "busy-writer":
            writes = []

            def busy_after_the_mark(write):
                @contextmanager
                def busy_write(*, db_uri: str) -> Iterator:
                    writes.append(db_uri)
                    other = None
                    if len(writes) >= 2:
                        other = sqlite3.connect(db_uri.removeprefix("sqlite:///"), timeout=0)
                        other.execute("BEGIN IMMEDIATE")
                    try:
                        with write(db_uri=db_uri) as session:
                            yield session
                    finally:
                        if other is not None:
                            other.rollback()
                            other.close()

                return busy_write

            patch.setattr(library, "write_transaction", busy_after_the_mark(library.write_transaction))
            patch.setattr(library_purge, "write_transaction", busy_after_the_mark(library_purge.write_transaction))
            with pytest.raises(OperationalError, match="database is locked"):
                library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
        else:
            crashes = "_remove_page_file" if trigger == "crash-before-the-move" else "_sync_folder"
            patch.setattr(library_purge, crashes, _crash)
            with pytest.raises(_Crash):
                library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=False)
    assert _marker(db_uri=db_uri, page_id=page_id) is not None


class _OneInodeNumber:
    """A stat result as a volume that reports one inode number for every file gives it, as some network drives on
    Windows do: ``st_ino`` 0."""

    def __init__(self, result: os.stat_result) -> None:
        self._result = result

    def __getattr__(self, name: str):
        return 0 if name == "st_ino" else getattr(self._result, name)


def _files_in(folder: Path) -> dict[str, bytes]:
    """``_left_in`` without the ``._`` files macOS's exFAT and FAT32 keep a file's metadata in."""
    return {name: body for name, body in _left_in(folder).items() if not name.startswith("._")}
