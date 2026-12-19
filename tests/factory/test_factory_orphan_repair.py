"""The one-time repair of rows whose foreign key names no row, on the first
start that runs the factory lineage, behind the backup. The backup as it
stood before a repair that changed rows is kept for good, and an orphan
written later stops each start with a line that names the check."""

from __future__ import annotations

import logging
import sqlite3
import uuid

import pytest
from sqlalchemy import create_engine

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.db.migrations import run_schema_migrations
from cowork.dev_setup import run_dev_setup
from cowork.factory import foreign_keys, start
from cowork.factory.backup import backup_path, pre_orphan_repair_path
from cowork.factory.foreign_keys import ForeignKeyCheckFailed, OrphanRepairStuck, RepairAction, repair_orphans

# The repair runs only where the factory lineage has never run.
pytestmark = pytest.mark.usefixtures("empty_factory_database")

SECRET_TOPIC = "orphan topic 7f3a"


class Ids:
    project = uuid.uuid4().hex
    missing = uuid.uuid4().hex
    orphan_conversation = uuid.uuid4().hex
    kept_conversation = uuid.uuid4().hex
    orphan_message = uuid.uuid4().hex
    kept_message = uuid.uuid4().hex
    orphan_event = uuid.uuid4().hex
    schedule = uuid.uuid4().hex
    orphan_run = uuid.uuid4().hex
    binding = uuid.uuid4().hex
    location = uuid.uuid4().hex


def _app_database(*, factory_home) -> None:
    """The app's schema at head, and the factory never run."""
    engine = create_engine(factory_home.db_uri)
    run_schema_migrations(engine, factory_home.db_uri)
    engine.dispose()


def _app_database_with_orphans(*, factory_home) -> None:
    """The app's schema at head, the factory never run, and one orphan per
    kind of key, inserted with foreign keys off as the app writes them."""
    _app_database(factory_home=factory_home)
    connection = sqlite3.connect(factory_home.database)
    statements = [
        ("INSERT INTO projects (id, name, path) VALUES (?, 'research', '/tmp/research')", (Ids.project,)),
        # NO ACTION on a NOT NULL key: the row goes, then its message and that
        # message's event, one pass each.
        ("INSERT INTO conversations (id, topic, project_id) VALUES (?, ?, ?)",
         (Ids.orphan_conversation, SECRET_TOPIC, Ids.missing)),
        ("INSERT INTO messages (id, conversation_id, role, content) VALUES (?, ?, 'user', '\"hi\"')",
         (Ids.orphan_message, Ids.orphan_conversation)),
        ("INSERT INTO message_events (id, message_id, sequence_number, event_data) VALUES (?, ?, 0, '{}')",
         (Ids.orphan_event, Ids.orphan_message)),
        ("INSERT INTO conversations (id, topic, project_id) VALUES (?, 'kept', ?)",
         (Ids.kept_conversation, Ids.project)),
        ("INSERT INTO messages (id, conversation_id, role, content) VALUES (?, ?, 'user', '\"hi\"')",
         (Ids.kept_message, Ids.kept_conversation)),
        # NO ACTION on a nullable key: the key is nulled.
        ("INSERT INTO schedules (id, title, prompt, cadence, next_run_at, project_id, model, "
         "last_result_conversation_id) VALUES (?, 'daily', 'report', 'daily', '2026-12-01 09:00:00', ?, 'm', ?)",
         (Ids.schedule, Ids.project, Ids.missing)),
        # CASCADE: the row goes.
        ("INSERT INTO schedule_runs (id, schedule_id, started_at, status) "
         "VALUES (?, ?, '2026-11-30 09:00:00', 'success')", (Ids.orphan_run, Ids.missing)),
        # CASCADE on a nullable key: the row goes too, since nulling the key
        # would move the artifact to the project's shared root.
        ("INSERT INTO artifact_locations (id, org_id, artifact_id, project_id, conversation_id, slug) "
         "VALUES (?, 'org', 'art', ?, ?, 'slug')", (Ids.location, Ids.project, Ids.missing)),
        # SET NULL: the key is nulled.
        ("INSERT INTO channel_bindings (id, channel_type, external_group_id, anton_project_id) "
         "VALUES (?, 'slack', 'group', ?)", (Ids.binding, Ids.missing)),
    ]
    for sql, parameters in statements:
        connection.execute(sql, parameters)
    connection.commit()
    connection.close()


def _orphans_in(*, path) -> int:
    connection = sqlite3.connect(path)
    try:
        return len(connection.execute("PRAGMA foreign_key_check").fetchall())
    finally:
        connection.close()


def test_the_first_factory_start_repairs_each_orphan_by_its_keys_action(factory_home, caplog):
    _app_database_with_orphans(factory_home=factory_home)
    assert len(factory_home.rows(sql="PRAGMA foreign_key_check")) == 5

    with (
        caplog.at_level(logging.WARNING, logger=foreign_keys.logger.name),
        caplog.at_level(logging.WARNING, logger=start.logger.name),
    ):
        run_dev_setup()

    assert factory_home.rows(sql="PRAGMA foreign_key_check") == []
    assert factory_home.rows(sql="SELECT id FROM conversations") == [(Ids.kept_conversation,)]
    assert factory_home.rows(sql="SELECT id FROM messages") == [(Ids.kept_message,)]
    assert factory_home.rows(sql="SELECT id FROM message_events") == []
    assert factory_home.rows(sql="SELECT id FROM schedule_runs") == []
    assert factory_home.rows(sql="SELECT id FROM artifact_locations") == []
    assert factory_home.rows(sql="SELECT id, last_result_conversation_id FROM schedules") == [(Ids.schedule, None)]
    assert factory_home.rows(sql="SELECT id, anton_project_id FROM channel_bindings") == [(Ids.binding, None)]

    (record,) = [r for r in caplog.records if r.name == foreign_keys.logger.name]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == "Repaired rows whose foreign key named no row"
    assert record.event == "factory_orphan_repair"
    assert record.count == 7
    assert record.outcome == (
        "artifact_locations:delete=1, channel_bindings:set_null=1, conversations:delete=1, "
        "message_events:delete=1, messages:delete=1, schedule_runs:delete=1, schedules:set_null=1"
    )
    # No row value reaches the line.
    for value in (SECRET_TOPIC, Ids.missing, Ids.orphan_conversation, Ids.schedule):
        assert value not in record.getMessage() and value not in record.outcome

    # The repair ran behind the backup, which still holds the orphans.
    assert _orphans_in(path=backup_path(database=factory_home.database)) == 5
    # The backup is also kept where desktop main never deletes it, and the
    # start's log names that file.
    kept = pre_orphan_repair_path(database=factory_home.database)
    assert kept.name == "cowork.db.pre-orphan-repair"
    assert _orphans_in(path=kept) == 5
    (copy_record,) = [r for r in caplog.records if r.name == start.logger.name]
    assert copy_record.levelno == logging.WARNING
    assert copy_record.event == "factory_orphan_repair_copy"
    assert copy_record.outcome == "cowork.db.pre-orphan-repair"
    assert copy_record.count == 7


def test_a_first_factory_start_with_no_orphans_keeps_no_copy(factory_home):
    _app_database(factory_home=factory_home)

    run_dev_setup()

    assert backup_path(database=factory_home.database).exists()
    assert not pre_orphan_repair_path(database=factory_home.database).exists()


def test_a_later_start_runs_no_repair(factory_home, caplog):
    _app_database_with_orphans(factory_home=factory_home)
    run_dev_setup()
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger=foreign_keys.logger.name):
        run_dev_setup()

    assert [r for r in caplog.records if r.name == foreign_keys.logger.name] == []


def test_an_orphan_written_later_stops_a_start_with_nothing_to_apply_naming_the_check(factory_home, capsys):
    """The repair runs once. A row orphaned afterwards, from a sqlite3 shell
    with foreign keys off, fails the check as the app's transaction commits,
    although no revision ran, so the line names the check, not a migration."""
    run_dev_setup()
    connection = sqlite3.connect(factory_home.database)
    connection.execute(
        "INSERT INTO schedule_runs (id, schedule_id, started_at, status) "
        "VALUES (?, ?, '2026-11-30 09:00:00', 'success')",
        (Ids.orphan_run, Ids.missing),
    )
    connection.commit()
    connection.close()
    capsys.readouterr()

    with pytest.raises(ForeignKeyCheckFailed) as failure:
        run_dev_setup()

    assert failure.value.step == "the start's foreign key check"
    assert failure.value.tables == ["schedule_runs"]
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith(SERVER_REFUSAL_PREFIX)]
    assert lines == [
        (
            "cowork-server: the start's foreign key check failed: rows in schedule_runs have a foreign key "
            "that names no row"
        )
    ]
    assert Ids.missing not in str(failure.value)
    # No repair ran: the row is still there.
    assert factory_home.rows(sql="SELECT id FROM schedule_runs") == [(Ids.orphan_run,)]


def test_a_row_no_repair_can_change_stops_the_repair():
    connection = sqlite3.connect(":memory:", autocommit=False)
    connection.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
    connection.execute(
        "CREATE TABLE child (id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL REFERENCES parent(id)) WITHOUT ROWID"
    )
    connection.execute("INSERT INTO child (id, parent_id) VALUES (1, 99)")

    with pytest.raises(OrphanRepairStuck, match="child"):
        repair_orphans(dbapi_connection=connection)
    connection.close()


def test_a_set_null_key_on_a_not_null_column_deletes_the_row():
    connection = sqlite3.connect(":memory:", autocommit=False)
    connection.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
    connection.execute(
        "CREATE TABLE child (id INTEGER PRIMARY KEY, "
        "parent_id INTEGER NOT NULL REFERENCES parent(id) ON DELETE SET NULL)"
    )
    connection.execute("INSERT INTO child (id, parent_id) VALUES (1, 99)")

    assert repair_orphans(dbapi_connection=connection) == {("child", RepairAction.DELETE): 1}
    assert connection.execute("SELECT count(*) FROM child").fetchone() == (0,)
    connection.close()


def test_a_cascade_key_on_a_nullable_column_deletes_the_row():
    connection = sqlite3.connect(":memory:", autocommit=False)
    connection.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
    connection.execute(
        "CREATE TABLE child (id INTEGER PRIMARY KEY, "
        "parent_id INTEGER REFERENCES parent(id) ON DELETE CASCADE)"
    )
    connection.execute("INSERT INTO child (id, parent_id) VALUES (1, 99)")

    assert repair_orphans(dbapi_connection=connection) == {("child", RepairAction.DELETE): 1}
    assert connection.execute("SELECT count(*) FROM child").fetchone() == (0,)
    connection.close()
