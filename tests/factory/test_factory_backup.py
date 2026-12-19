"""The backup holds every committed row, including rows still in
``cowork.db-wal``, and only the newest backup is kept. A backup that fails
leaves no partial file, and the start that took it says so and stops."""

from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.db import session as db_session
from cowork.dev_setup import run_dev_setup
from cowork.factory import backup as backup_module
from cowork.factory.backup import backup_path, keep_pre_orphan_repair_copy, pre_orphan_repair_path, take_backup
from cowork.factory.contract import FACTORY_BACKUP_SUFFIX, FACTORY_BACKUP_TEMP_SUFFIX

# These tests run the lineages from a first start.
pytestmark = pytest.mark.usefixtures("empty_factory_database")


def _rows(*, path) -> list[tuple]:
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT v FROM t ORDER BY v").fetchall()
    finally:
        connection.close()


def _commit_rows_held_in_the_wal(*, database, values) -> tuple[sqlite3.Connection, sqlite3.Connection]:
    """Commit ``values`` in WAL mode while checkpoints can't run: autocheckpoint
    is off and a second connection holds a read transaction. Returns both
    connections, still open, so the rows stay in the WAL."""
    writer = sqlite3.connect(database, autocommit=True)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    writer.execute("CREATE TABLE IF NOT EXISTS t (v TEXT)")
    reader = sqlite3.connect(database, autocommit=True)
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM sqlite_master").fetchall()
    for value in values:
        writer.execute("INSERT INTO t (v) VALUES (?)", (value,))
    return writer, reader


def test_the_backup_holds_rows_still_in_the_wal(tmp_path):
    database = tmp_path / "cowork.db"
    writer, reader = _commit_rows_held_in_the_wal(database=database, values=["a", "b", "c"])
    try:
        assert (tmp_path / "cowork.db-wal").stat().st_size > 0
        # A copy of the database file alone misses the rows in the WAL.
        shutil.copyfile(database, tmp_path / "file-copy.db")
        copy = sqlite3.connect(tmp_path / "file-copy.db")
        assert copy.execute("SELECT name FROM sqlite_master WHERE name = 't'").fetchall() == []
        copy.close()

        backup = take_backup(database=database)
    finally:
        reader.close()
        writer.close()

    assert backup == tmp_path / ("cowork.db" + FACTORY_BACKUP_SUFFIX)
    assert backup.name == "cowork.db.factory-backup"
    assert _rows(path=backup) == [("a",), ("b",), ("c",)]


def test_only_the_newest_backup_is_kept_and_a_stale_partial_is_replaced(tmp_path):
    database = tmp_path / "cowork.db"
    writer, reader = _commit_rows_held_in_the_wal(database=database, values=["a"])
    reader.close()
    take_backup(database=database)
    writer.execute("INSERT INTO t (v) VALUES ('b')")
    partial = tmp_path / "cowork.db.factory-backup.tmp"
    partial.write_bytes(b"left over from a start that stopped")

    take_backup(database=database)
    writer.close()

    assert _rows(path=backup_path(database=database)) == [("a",), ("b",)]
    assert not partial.exists()
    assert sorted(p.name for p in tmp_path.iterdir() if "factory-backup" in p.name) == ["cowork.db.factory-backup"]


def test_a_start_backs_up_rows_still_in_the_wal_before_it_migrates(factory_home, lineage_copy):
    run_dev_setup()
    lineage_copy.add_revision(
        revision="1b2c3d4e5f60",
        down_revision=lineage_copy.shipped_head,
        upgrade='op.create_table("factory_probe", sa.Column("id", sa.Integer(), primary_key=True))',
    )
    writer, reader = _commit_rows_held_in_the_wal(database=factory_home.database, values=["kept"])
    try:
        assert (factory_home.home / "cowork.db-wal").stat().st_size > 0
        run_dev_setup()
    finally:
        reader.close()
        writer.close()

    backup = backup_path(database=factory_home.database)
    assert _rows(path=backup) == [("kept",)]
    # The backup is from before the factory revision ran.
    connection = sqlite3.connect(backup)
    assert sorted(connection.execute("SELECT version_num FROM alembic_version_factory").fetchall()) == [
        (head,) for head in lineage_copy.shipped_heads
    ]
    connection.close()


class _VacuumFailsHalfway:
    """A connection whose ``VACUUM INTO`` writes part of its file and then
    fails, as it does when the disk fills."""

    def execute(self, sql: str, parameters: tuple[str, ...]) -> None:
        Path(parameters[0]).write_bytes(b"half a backup")
        raise sqlite3.OperationalError("database or disk is full")

    def close(self) -> None:
        pass


def _vacuum_fails_halfway(*, monkeypatch) -> None:
    """Only the backup module's ``sqlite3.connect`` fails; every other
    connection in the test opens as usual."""
    monkeypatch.setattr(
        backup_module, "sqlite3", SimpleNamespace(connect=lambda *args, **kwargs: _VacuumFailsHalfway())
    )


def _partial(*, database: Path) -> Path:
    return database.with_name(database.name + FACTORY_BACKUP_TEMP_SUFFIX)


def test_a_failed_vacuum_into_deletes_its_partial_file_and_keeps_the_previous_backup(tmp_path, monkeypatch):
    database = tmp_path / "cowork.db"
    writer, reader = _commit_rows_held_in_the_wal(database=database, values=["a"])
    reader.close()
    take_backup(database=database)
    writer.execute("INSERT INTO t (v) VALUES ('b')")
    writer.close()
    _vacuum_fails_halfway(monkeypatch=monkeypatch)

    with pytest.raises(sqlite3.OperationalError):
        take_backup(database=database)

    assert not _partial(database=database).exists()
    assert _rows(path=backup_path(database=database)) == [("a",)]


def test_a_failed_fsync_deletes_the_partial_file(tmp_path, monkeypatch):
    database = tmp_path / "cowork.db"
    writer, reader = _commit_rows_held_in_the_wal(database=database, values=["a"])
    reader.close()
    writer.close()

    def fsync_fails(descriptor: int) -> None:
        raise OSError("fsync failed")

    monkeypatch.setattr(backup_module.os, "fsync", fsync_fails)

    with pytest.raises(OSError, match="fsync failed"):
        take_backup(database=database)

    assert not _partial(database=database).exists()
    assert not backup_path(database=database).exists()


def test_the_pre_orphan_repair_copy_is_fsynced(tmp_path, monkeypatch):
    database = tmp_path / "cowork.db"
    writer, reader = _commit_rows_held_in_the_wal(database=database, values=["a"])
    reader.close()
    writer.close()
    take_backup(database=database)
    fsynced: list[int] = []
    fsync = backup_module.os.fsync

    def recording_fsync(descriptor: int) -> None:
        fsynced.append(os.fstat(descriptor).st_ino)
        fsync(descriptor)

    monkeypatch.setattr(backup_module.os, "fsync", recording_fsync)

    kept = keep_pre_orphan_repair_copy(database=database)

    assert fsynced == [kept.stat().st_ino]


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes and descriptor flags")
def test_the_backup_is_owner_only_and_each_copy_is_flushed_through_a_descriptor_open_for_writing(
    tmp_path, monkeypatch,
):
    """The backup holds every record, so only its owner can read it. Each copy is flushed on a descriptor open
    for writing, since Windows flushes only a file opened for writing."""
    import fcntl

    database = tmp_path / "cowork.db"
    writer, reader = _commit_rows_held_in_the_wal(database=database, values=["a"])
    reader.close()
    writer.close()
    fsynced: list[tuple[int, bool]] = []
    fsync = backup_module.os.fsync

    def recording_fsync(descriptor: int) -> None:
        access = fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE
        fsynced.append((os.fstat(descriptor).st_ino, access in (os.O_WRONLY, os.O_RDWR)))
        fsync(descriptor)

    monkeypatch.setattr(backup_module.os, "fsync", recording_fsync)

    backup = take_backup(database=database)
    kept = keep_pre_orphan_repair_copy(database=database)

    assert backup.stat().st_mode & 0o777 == 0o600
    assert fsynced == [(backup.stat().st_ino, True), (kept.stat().st_ino, True)]


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes and links")
@pytest.mark.parametrize("earlier", ["copy_readable_by_others", "link"])
def test_the_pre_orphan_repair_copy_is_owner_only_and_replaces_what_was_at_its_name(tmp_path, earlier):
    """The copy holds every record, as the backup does, so it is owner-only too. An earlier copy that others can
    read is replaced, not written into, and a link at the name is replaced, so its target stays as it was."""
    database = tmp_path / "cowork.db"
    writer, reader = _commit_rows_held_in_the_wal(database=database, values=["a"])
    reader.close()
    writer.close()
    take_backup(database=database)
    target = tmp_path / "elsewhere"
    target.write_bytes(b"untouched")
    kept_name = pre_orphan_repair_path(database=database)
    if earlier == "link":
        kept_name.symlink_to(target)
    else:
        kept_name.write_bytes(b"earlier")
        kept_name.chmod(0o644)

    kept = keep_pre_orphan_repair_copy(database=database)

    assert not kept.is_symlink() and kept.stat().st_mode & 0o777 == 0o600
    assert kept.read_bytes() == backup_path(database=database).read_bytes()
    assert target.read_bytes() == b"untouched"
    assert [path.name for path in tmp_path.iterdir() if path.name.endswith(".tmp")] == []


def test_a_start_whose_backup_fails_writes_its_line_and_changes_nothing(
    factory_home, lineage_copy, capsys, monkeypatch
):
    run_dev_setup()
    lineage_copy.add_revision(
        revision="1b2c3d4e5f60",
        down_revision=lineage_copy.shipped_head,
        upgrade='op.create_table("factory_probe", sa.Column("id", sa.Integer(), primary_key=True))',
    )
    # The first start's connections close, so cowork.db alone holds every row.
    db_session._engines.pop(factory_home.db_uri).dispose()
    digest = factory_home.sha256()
    _vacuum_fails_halfway(monkeypatch=monkeypatch)
    capsys.readouterr()

    with pytest.raises(sqlite3.OperationalError):
        run_dev_setup()

    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith(SERVER_REFUSAL_PREFIX)]
    # The exception's class, never its message.
    assert lines == ["cowork-server: factory backup failed: OperationalError"]
    assert not _partial(database=factory_home.database).exists()
    assert not backup_path(database=factory_home.database).exists()
    assert factory_home.sha256() == digest
    assert sorted(factory_home.rows(sql="SELECT version_num FROM alembic_version_factory")) == [
        (head,) for head in lineage_copy.shipped_heads
    ]
