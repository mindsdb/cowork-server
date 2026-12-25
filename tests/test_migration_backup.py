"""A SQLite file migrates in one transaction, after a copy of it is taken.

The Cowork desktop app's src/main/migration-backup.ts renames
``<db>.pre-migration`` back over the database after a start that took the
copy fails. These tests pin when the copy is taken, what it holds, when it is
removed, and that a migration that fails leaves the database file as it was.
"""

import contextlib
import errno
import json
import logging
import os
import shutil
import sqlite3
import stat
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.pool import StaticPool

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.common import paths
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.structured_logging import make_formatter
from cowork.db import migration_backup, migrations
from cowork.db.migration_backup import MigrationBackupError, migration_backup_path
from cowork.db.migrations import INITIAL_REVISION, DatabaseSchemaAheadError, run_schema_migrations
from test_schema_migrations import (
    _alembic_version,
    _downgrade_to,
    _set_alembic_version,
    _upgrade_to,
    expected_head,
)
from tests._logging_assertions import assert_log_fields

# The revision before 4b8e2c6d1f37, which creates the notices table, so a
# migration from here changes the schema in its first revision.
BEFORE_NOTICES = "a8d3f6c1e924"
# The revision before c3a91f7e5d20, which rebuilds schedules, the parent of
# schedule_runs' ON DELETE CASCADE key (added by a7f4c2e9d1b8).
BEFORE_SCHEDULES_REBUILD = "a7f4c2e9d1b8"
# An mtime older than any test process: a file an earlier process left.
LONG_AGO = 946_684_800

PROBE_REVISION = '''"""A revision that fails after it changes the schema."""
import sqlalchemy as sa
from alembic import op

revision = "f00dfa11ed00"
down_revision = {down!r}
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("projects", sa.Column("probe_color", sa.String(16), nullable=True))
    op.create_table("probe_gadgets", sa.Column("id", sa.Integer(), primary_key=True))
    with op.batch_alter_table("skills", recreate="always") as batch:
        batch.add_column(sa.Column("probe_flag", sa.Boolean(), nullable=True))
    op.execute("UPDATE projects SET name = name || '-changed'")
{ending}


def downgrade() -> None:
    pass
'''
FAILS = '    raise RuntimeError("the probe revision failed after changing the schema")'
# SQLite ends the transaction by itself after an I/O error, so the
# migration's own rollback then finds none to end.
ENDS_THE_TRANSACTION_THEN_FAILS = (
    '    op.get_bind().exec_driver_sql("ROLLBACK")\n'
    '    raise RuntimeError("the probe revision failed after SQLite rolled back")'
)


@pytest.fixture(autouse=True)
def own_projects_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def probe_revision(tmp_path, monkeypatch):
    """Install a script directory whose head is a probe revision ending with
    *ending*, on top of the real head. Returns the real head."""
    def install(ending: str) -> str:
        head = expected_head()
        source = migrations._script_location()
        scripts = tmp_path / "alembic"
        scripts.mkdir()
        shutil.copy(source / "env.py", scripts / "env.py")
        shutil.copy(source / "script.py.mako", scripts / "script.py.mako")
        shutil.copytree(source / "versions", scripts / "versions", ignore=shutil.ignore_patterns("__pycache__"))
        (scripts / "versions" / "f00dfa11ed00_probe.py").write_text(
            PROBE_REVISION.format(down=head, ending=ending), encoding="utf-8"
        )
        monkeypatch.setattr(migrations, "_script_location", lambda: scripts)
        return head

    return install


def _database_at(folder: Path, revision: str) -> tuple[Path, str]:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "cowork.db"
    uri = f"sqlite:///{path}"
    engine = create_engine(uri)
    _upgrade_to(engine, uri, revision)
    engine.dispose()
    return path, uri


def _migrate(uri: str) -> None:
    engine = create_engine(uri)
    try:
        run_schema_migrations(engine, uri)
    finally:
        engine.dispose()


def _seed(path: Path) -> None:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "INSERT INTO projects (id, name, path, is_active) VALUES ('p1', 'alpha', '/projects/alpha', 1)"
        )
        connection.execute(
            "INSERT INTO skills (id, label, name, instructions) VALUES ('sk1', 'alpha', 'Alpha', 'Summarize')"
        )
        connection.commit()


def _seed_project(path: Path, *, run: int) -> None:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute(
            "INSERT INTO projects (id, name, path, is_active) VALUES (?, ?, ?, 1)",
            (f"p{run}", f"run {run}", f"/projects/run-{run}"),
        )
        connection.commit()


def _project_names(path: Path) -> set[str]:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        return {row[0] for row in connection.execute("SELECT name FROM projects")}


def _dump(path: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        return list(connection.iterdump())


def _tables(path: Path) -> set[str]:
    with contextlib.closing(sqlite3.connect(path)) as connection:
        return {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _entries_beside(path: Path) -> list[str]:
    """Every entry the database's name prefixes with a dot: the backup files."""
    return sorted(entry.name for entry in path.parent.iterdir() if entry.name.startswith(path.name + "."))


def _age(path: Path) -> None:
    os.utime(path, (LONG_AGO, LONG_AGO))


def _cannot_open_the_temp(*, connection, destination):
    """Fail the copy with SQLite's own error, which carries its code's name."""
    connection.execute("VACUUM INTO ?", (str(destination.parent / "gone" / destination.name),))


def test_a_revision_that_fails_after_changing_the_schema_leaves_the_file_unchanged(tmp_path, probe_revision):
    head = probe_revision(FAILS)
    path, uri = _database_at(tmp_path, head)
    _seed(path)
    before = _dump(path)

    with pytest.raises(RuntimeError, match="the probe revision failed after changing the schema"):
        _migrate(uri)

    assert _dump(path) == before
    assert _alembic_version(path) == head
    assert not {table for table in _tables(path) if table.startswith("_alembic_tmp_")}


def test_the_first_error_is_raised_when_sqlite_already_rolled_back(tmp_path, probe_revision, caplog):
    """The migration's rollback then raises "no transaction is active"; that
    error must not replace the one that failed the migration, and the pool
    must not roll back a second time as it takes the connection back."""
    head = probe_revision(ENDS_THE_TRANSACTION_THEN_FAILS)
    path, uri = _database_at(tmp_path, head)
    _seed(path)
    before = _dump(path)

    with pytest.raises(RuntimeError, match="the probe revision failed after SQLite rolled back"):
        _migrate(uri)

    assert _dump(path) == before
    assert not [
        record for record in caplog.records
        if record.name.startswith("sqlalchemy") and record.levelno >= logging.ERROR
    ]


def test_a_failure_after_the_upgrade_leaves_an_older_database_unchanged(tmp_path, monkeypatch):
    path, uri = _database_at(tmp_path, BEFORE_NOTICES)
    _seed(path)
    before = _dump(path)

    def fail(connection):
        raise RuntimeError("the rekey failed")

    monkeypatch.setattr(migrations, "_rekey_stray_legacy_attachment_rows", fail)

    with pytest.raises(RuntimeError, match="the rekey failed"):
        _migrate(uri)

    assert _dump(path) == before
    assert _alembic_version(path) == BEFORE_NOTICES


def test_an_older_database_is_backed_up_at_its_revision_before_it_migrates(tmp_path, owned_logger):
    """The folder's apostrophe would break a path written into the SQL text."""
    logged = owned_logger(migrations.logger.name, level=logging.WARNING)
    path, uri = _database_at(tmp_path / "O'Brien's cowork", BEFORE_NOTICES)
    _seed(path)
    before = _dump(path)

    _migrate(uri)

    backup = path.parent / "cowork.db.pre-migration"
    assert backup == migration_backup_path(database_file=path)
    assert _dump(backup) == before
    assert _alembic_version(backup) == BEFORE_NOTICES
    assert _alembic_version(path) == expected_head()
    if os.name == "posix":
        assert stat.S_IMODE(backup.stat().st_mode) == 0o600
    assert _entries_beside(path) == ["cowork.db.pre-migration"]
    assert_log_fields(
        logged.output(),
        log_level="WARNING",
        event="migration_backup_taken",
        from_revision=BEFORE_NOTICES,
        to_revision=expected_head(),
        backup_bytes=backup.stat().st_size,
    )


def test_a_database_at_head_takes_no_backup(tmp_path):
    path, uri = _database_at(tmp_path, expected_head())
    _seed(path)

    _migrate(uri)

    assert _entries_beside(path) == []


def test_a_database_from_a_newer_build_takes_no_backup_and_keeps_the_one_there(tmp_path):
    path, uri = _database_at(tmp_path, expected_head())
    _set_alembic_version(path, "ffffffffffff_from_the_future")
    backup = path.parent / "cowork.db.pre-migration"
    backup.write_bytes(b"the copy an earlier migration took")
    # Older than this process, so a cleanup that ran before the ahead guard
    # would remove it.
    _age(backup)

    with pytest.raises(DatabaseSchemaAheadError) as refused:
        _migrate(uri)

    assert backup.read_bytes() == b"the copy an earlier migration took"
    assert _entries_beside(path) == ["cowork.db.pre-migration"]
    assert _alembic_version(path) == "ffffffffffff_from_the_future"
    assert "Update to the latest version" in str(refused.value)
    assert "reset" not in str(refused.value)


def test_three_migrating_runs_leave_one_backup_and_no_temp(tmp_path):
    """Each run seeds its own row first, so only a copy the last run replaced
    holds the last run's row."""
    path, uri = _database_at(tmp_path, BEFORE_NOTICES)
    engine = create_engine(uri)
    try:
        for run in range(3):
            if run:
                _downgrade_to(engine, uri, BEFORE_NOTICES)
                engine.dispose()
            _seed_project(path, run=run)
            _migrate(uri)
    finally:
        engine.dispose()

    backup = path.parent / "cowork.db.pre-migration"
    assert _entries_beside(path) == ["cowork.db.pre-migration"]
    assert _alembic_version(backup) == BEFORE_NOTICES
    # A migration also adds its own rows, such as the general project.
    assert {"run 0", "run 1", "run 2"} <= _project_names(backup)


def test_a_pre_alembic_database_is_backed_up_before_the_stamp(tmp_path):
    """A database from before Alembic holds the first revision's tables and no
    alembic_version, which the migration stamps first (_stamp_existing_schema)."""
    path, uri = _database_at(tmp_path, INITIAL_REVISION)
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("DROP TABLE alembic_version")
        connection.commit()
    _seed(path)
    before = _dump(path)

    _migrate(uri)

    backup = path.parent / "cowork.db.pre-migration"
    assert _dump(backup) == before
    assert "alembic_version" not in _tables(backup)
    assert _alembic_version(path) == expected_head()


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_link_planted_at_the_temp_name_is_not_followed(tmp_path):
    """_write_backup unlinks whatever sits at the temp name before it creates
    the temp, so this test pins that unlink. The link is gone by the time the
    ``O_CREAT | O_EXCL | O_NOFOLLOW`` open runs, so that open's
    ``O_NOFOLLOW`` is never exercised here."""
    path, uri = _database_at(tmp_path, BEFORE_NOTICES)
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"keep")
    temp = path.parent / "cowork.db.pre-migration.tmp"
    temp.symlink_to(victim)

    _migrate(uri)

    assert victim.read_bytes() == b"keep"
    backup = path.parent / "cowork.db.pre-migration"
    assert stat.S_ISREG(backup.lstat().st_mode)
    assert _alembic_version(backup) == BEFORE_NOTICES
    assert not os.path.lexists(temp)


def test_a_failed_copy_refuses_the_migration_and_leaves_no_temp(tmp_path, monkeypatch):
    path, uri = _database_at(tmp_path, BEFORE_NOTICES)
    _seed(path)
    before = _dump(path)

    def vacuum_into_a_full_disk(*, connection, destination):
        destination.write_bytes(b"half a copy")
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(migration_backup, "_vacuum_into", vacuum_into_a_full_disk)

    with pytest.raises(MigrationBackupError):
        _migrate(uri)

    assert _dump(path) == before
    assert _alembic_version(path) == BEFORE_NOTICES
    assert _entries_beside(path) == []


@pytest.mark.parametrize(
    ("failing_step", "error_type", "reason"),
    [("copy", "OperationalError", "SQLITE_CANTOPEN"), ("rename", "PermissionError", "EACCES")],
)
def test_a_failed_copy_logs_its_type_and_reason_as_fields_the_json_log_keeps(
    tmp_path, monkeypatch, caplog, owned_logger, failing_step, error_type, reason
):
    """The JSON formatter keeps only the extra fields EVENT_FIELDS names and
    no exception text, and the deployments log at WARNING, so the type and
    reason reach the operator only as this record's fields."""
    owned_logger(migration_backup.logger.name, level=logging.WARNING)
    path, uri = _database_at(tmp_path, BEFORE_NOTICES)
    if failing_step == "copy":
        monkeypatch.setattr(migration_backup, "_vacuum_into", _cannot_open_the_temp)
    else:
        def held_for_good(folder, source_name, destination_name):
            raise PermissionError(errno.EACCES, "Permission denied")

        monkeypatch.setattr(migration_backup, "dir_replace", held_for_good)
        monkeypatch.setattr(paths, "_HELD_FILE_RETRY_S", 0)

    with pytest.raises(MigrationBackupError):
        _migrate(uri)

    [record] = [
        record for record in caplog.records
        if record.name == migration_backup.logger.name and record.levelno >= logging.WARNING
    ]
    line = json.loads(make_formatter().format(record))
    assert {field: line.get(field) for field in ("log_level", "event", "error_type", "reason")} == {
        "log_level": "ERROR",
        "event": "migration_backup_failed",
        "error_type": error_type,
        "reason": reason,
    }
    assert _entries_beside(path) == []


def test_a_failed_copy_prints_the_refusal_line_the_desktop_app_shows(tmp_path, monkeypatch, capsys):
    """The desktop app shows the server's line that starts with
    SERVER_REFUSAL_PREFIX as the start error. Without it, a start that stopped
    here reads only "exited"."""
    _path, uri = _database_at(tmp_path, BEFORE_NOTICES)
    monkeypatch.setattr(migration_backup, "_vacuum_into", _cannot_open_the_temp)

    with pytest.raises(MigrationBackupError) as refused:
        _migrate(uri)

    assert f"{SERVER_REFUSAL_PREFIX}{refused.value}" in capsys.readouterr().err.splitlines()
    assert "Free some disk space" in str(refused.value)


def test_a_rename_a_scanner_holds_up_is_tried_again(tmp_path, monkeypatch):
    """Windows antivirus and indexers hold a just-written file open for a
    moment, and the rename over the backup name fails until they let go."""
    path, uri = _database_at(tmp_path, BEFORE_NOTICES)
    replace = migration_backup.dir_replace
    holds = iter([PermissionError(errno.EACCES, "held"), PermissionError(errno.EACCES, "held")])
    tries: list[str] = []

    def held_twice(folder, source_name, destination_name):
        tries.append(source_name)
        hold = next(holds, None)
        if hold is not None:
            raise hold
        replace(folder, source_name, destination_name)

    monkeypatch.setattr(migration_backup, "dir_replace", held_twice)
    monkeypatch.setattr(paths, "_HELD_FILE_RETRY_S", 0)

    _migrate(uri)

    assert tries == ["cowork.db.pre-migration.tmp"] * 3
    assert _entries_beside(path) == ["cowork.db.pre-migration"]
    assert _alembic_version(path.parent / "cowork.db.pre-migration") == BEFORE_NOTICES
    assert _alembic_version(path) == expected_head()


class _RecordingPostgresConnection:
    dialect = SimpleNamespace(name="postgresql")

    def __init__(self) -> None:
        self.statements: list[str] = []

    def exec_driver_sql(self, statement: str) -> None:
        self.statements.append(statement)


class _PostgresShapedEngine:
    def __init__(self) -> None:
        self.connection = _RecordingPostgresConnection()
        self.begun = 0

    @contextlib.contextmanager
    def begin(self):
        self.begun += 1
        yield self.connection


@pytest.mark.parametrize("kind", ["sqlite://", "sqlite:///:memory:", "query string"])
def test_a_database_that_is_not_a_plain_sqlite_file_migrates_on_the_engine_it_was_given(tmp_path, monkeypatch, kind):
    def no_sqlite_file_path(**_kwargs):
        pytest.fail("only a plain SQLite file migrates on its own connection")

    if kind == "query string":
        path, _plain_uri = _database_at(tmp_path, BEFORE_NOTICES)
        uri = f"sqlite:///file:{path}?mode=rwc&uri=true"
        engine = create_engine(uri)
    else:
        path, uri = tmp_path / "cowork.db", kind
        engine = create_engine(uri, poolclass=StaticPool)
    monkeypatch.setattr(migrations, "_migrate_sqlite_file", no_sqlite_file_path)

    try:
        run_schema_migrations(engine, uri)
        assert inspect(engine).has_table("notices")
    finally:
        engine.dispose()

    assert _entries_beside(path) == []


def test_a_postgresql_database_migrates_on_the_engine_it_was_given(monkeypatch):
    """The timeouts and the advisory lock ride on this one transaction
    (tests/test_db_session_timeouts.py, the lock tests in
    tests/test_schema_migrations.py)."""
    def no_sqlite_file_path(**_kwargs):
        pytest.fail("only a plain SQLite file migrates on its own connection")

    upgraded: list[object] = []
    monkeypatch.setattr(migrations, "_migrate_sqlite_file", no_sqlite_file_path)
    monkeypatch.setattr(migrations, "_refuse_unstamped_schema", lambda connection, **_kwargs: None)
    monkeypatch.setattr(migrations, "_stamp_existing_schema", lambda config, connection: None)
    monkeypatch.setattr(migrations, "_assert_db_not_ahead", lambda config, connection: None)
    monkeypatch.setattr(
        migrations.command, "upgrade", lambda config, revision: upgraded.append(config.attributes["connection"])
    )
    monkeypatch.setattr(migrations, "_rekey_stray_legacy_attachment_rows", lambda connection: 0)
    engine = _PostgresShapedEngine()

    run_schema_migrations(engine, "postgresql://cowork@db.example.test/cowork")

    assert engine.begun == 1
    assert upgraded == [engine.connection]
    assert engine.connection.statements == [
        "SET LOCAL statement_timeout = 0",
        "SET LOCAL idle_in_transaction_session_timeout = 0",
    ]


def test_a_cascade_child_of_a_rebuilt_table_survives_the_migration(tmp_path, monkeypatch):
    """c3a91f7e5d20 rebuilds schedules, whose schedule_runs rows cascade on
    delete. With foreign keys on, the rebuild's DROP TABLE would delete them.
    The connect below turns them on, as a SQLite built with foreign keys on by
    default would, so only the migration's own PRAGMA keeps the rows."""
    path, uri = _database_at(tmp_path, BEFORE_SCHEDULES_REBUILD)
    with contextlib.closing(sqlite3.connect(path)) as connection:
        connection.execute("INSERT INTO projects (id, name, path) VALUES ('p1', 'alpha', '/projects/alpha')")
        connection.execute(
            "INSERT INTO schedules (id, title, prompt, cadence, next_run_at, project_id, model) "
            "VALUES ('s1', 'Daily', 'Summarize', 'daily', '2026-01-01 09:00:00', 'p1', 'model')"
        )
        connection.execute(
            "INSERT INTO schedule_runs (id, schedule_id, started_at, status) "
            "VALUES ('r1', 's1', '2026-01-01 09:00:00', 'succeeded')"
        )
        connection.commit()
    connect = sqlite3.connect

    def connect_with_foreign_keys_on(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    # SQLAlchemy connects through sqlite3.dbapi2.
    monkeypatch.setattr(sqlite3, "connect", connect_with_foreign_keys_on)
    monkeypatch.setattr(sqlite3.dbapi2, "connect", connect_with_foreign_keys_on)

    _migrate(uri)

    with contextlib.closing(connect(path)) as connection:
        assert connection.execute("SELECT id FROM schedule_runs").fetchall() == [("r1",)]
    assert _alembic_version(path) == expected_head()


def test_a_start_with_nothing_to_migrate_removes_what_an_earlier_process_left(tmp_path):
    path, uri = _database_at(tmp_path, expected_head())
    backup = path.parent / "cowork.db.pre-migration"
    temp = path.parent / "cowork.db.pre-migration.tmp"
    for leftover in (backup, temp):
        leftover.write_bytes(b"left by an earlier process")
        _age(leftover)

    _migrate(uri)

    assert _entries_beside(path) == []


def test_a_backup_this_process_took_stays_at_a_later_start(tmp_path):
    path, uri = _database_at(tmp_path, BEFORE_NOTICES)
    _migrate(uri)
    backup = path.parent / "cowork.db.pre-migration"
    taken = backup.read_bytes()

    _migrate(uri)

    assert backup.read_bytes() == taken


def test_nothing_is_removed_while_the_desktop_app_restores(tmp_path):
    path, uri = _database_at(tmp_path, expected_head())
    backup = path.parent / "cowork.db.pre-migration"
    backup.write_bytes(b"the copy the restore renames back")
    _age(backup)
    restoring = path.parent / "cowork.db.pre-migration.restoring"
    restoring.write_bytes(b"the restore's intent")

    _migrate(uri)

    assert backup.read_bytes() == b"the copy the restore renames back"
    assert restoring.read_bytes() == b"the restore's intent"


@pytest.mark.parametrize("refused", [("temp",), ("temp", "backup")], ids=["the_temp", "both"])
@pytest.mark.parametrize("remove", ["leftover", "after_delete"])
def test_a_copy_whose_removal_fails_still_lets_the_other_go_and_raises_the_first_failure(
    tmp_path, monkeypatch, refused, remove,
):
    path = tmp_path / "cowork.db"
    path.write_bytes(b"")
    copies = {"temp": path.parent / "cowork.db.pre-migration.tmp", "backup": path.parent / "cowork.db.pre-migration"}
    for copy in copies.values():
        copy.write_bytes(b"left by an earlier process")
        _age(copy)
    unlink = migration_backup.dir_unlink

    def refuse(folder, name):
        if name in {copies[kind].name for kind in refused}:
            raise PermissionError(errno.EACCES, "Permission denied", name)
        unlink(folder, name)

    monkeypatch.setattr(migration_backup, "dir_unlink", refuse)
    removal = {
        "leftover": migration_backup.remove_leftover_backup,
        "after_delete": migration_backup.remove_backup_after_delete,
    }[remove]

    with pytest.raises(PermissionError) as raised:
        removal(database_file=path)

    assert raised.value.filename == copies["temp"].name
    assert [kind for kind, copy in copies.items() if copy.exists()] == list(refused)


def test_a_leftover_that_cannot_be_removed_is_logged_and_the_start_goes_on(tmp_path, monkeypatch, owned_logger):
    logged = owned_logger(migrations.logger.name, level=logging.WARNING)
    _path, uri = _database_at(tmp_path, expected_head())

    def refuse(*, database_file):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(migrations, "remove_leftover_backup", refuse)

    _migrate(uri)

    assert_log_fields(
        logged.output(),
        log_level="WARNING",
        event="migration_backup_not_removed",
        error_type="PermissionError",
        reason="EACCES",
    )


def test_a_start_time_that_cannot_be_read_is_logged_and_the_start_goes_on(tmp_path, monkeypatch, owned_logger):
    """psutil raises its own error, not an OSError, when it can't read this
    process's start time."""
    logged = owned_logger(migrations.logger.name, level=logging.WARNING)
    path, uri = _database_at(tmp_path, expected_head())
    backup = path.parent / "cowork.db.pre-migration"
    backup.write_bytes(b"left by an earlier process")
    _age(backup)

    class _ProcessWithNoStartTime:
        def create_time(self) -> float:
            raise psutil.AccessDenied()

    monkeypatch.setattr(migration_backup, "psutil", SimpleNamespace(Process=_ProcessWithNoStartTime))

    _migrate(uri)

    assert backup.read_bytes() == b"left by an earlier process"
    assert_log_fields(
        logged.output(),
        log_level="WARNING",
        event="migration_backup_not_removed",
        error_type="AccessDenied",
        reason="unknown",
    )
