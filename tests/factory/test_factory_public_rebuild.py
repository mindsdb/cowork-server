"""The app's chain runs with foreign keys off, so a revision that rebuilds a
parent table in batch mode keeps its children, and ``PRAGMA
foreign_key_check`` runs before the chain commits.

The app's revision c3a91f7e5d20 rebuilds ``schedules`` in batch mode (it moves
the key to ``projects`` to ON DELETE CASCADE). Its child ``schedule_runs``
declares ON DELETE CASCADE since a7f4c2e9d1b8, the revision before it. With
foreign keys on, the rebuild's DROP TABLE deletes every run.
"""

from __future__ import annotations

import uuid

import pytest
from alembic import command
from sqlalchemy import create_engine

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.db import foreign_keys as app_foreign_keys
from cowork.db import session as db_session
from cowork.db.migrations import _alembic_config, run_schema_migrations
from cowork.dev_setup import run_dev_setup
from cowork.factory.foreign_keys import ForeignKeyCheckFailed
from cowork.factory.lineage import run_factory_migrations

# These tests run the app's chain from a first start.
pytestmark = pytest.mark.usefixtures("empty_factory_database")

BEFORE_REBUILD = "a7f4c2e9d1b8"
REBUILD = "c3a91f7e5d20"


def _upgrade_app_to(*, db_uri: str, revision: str) -> None:
    engine = create_engine(db_uri)
    config = _alembic_config(db_uri)
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, revision)
    finally:
        engine.dispose()


def _seed_schedules_with_runs(*, factory_home) -> list[str]:
    """One project, one conversation, two schedules and five runs; returns
    the runs' ids."""
    project, conversation = uuid.uuid4().hex, uuid.uuid4().hex
    schedules = [uuid.uuid4().hex, uuid.uuid4().hex]
    runs = [uuid.uuid4().hex for _ in range(5)]
    connection = factory_home.connect()
    try:
        connection.execute(
            "INSERT INTO projects (id, name, path) VALUES (?, 'research', '/tmp/research')", (project,)
        )
        connection.execute(
            "INSERT INTO conversations (id, topic, project_id) VALUES (?, 'chat', ?)", (conversation, project)
        )
        for schedule in schedules:
            connection.execute(
                "INSERT INTO schedules (id, title, prompt, cadence, next_run_at, project_id, model, "
                "last_result_conversation_id) VALUES (?, 'daily', 'report', 'daily', '2026-12-01 09:00:00', ?, "
                "'model', ?)",
                (schedule, project, conversation),
            )
        for index, run in enumerate(runs):
            connection.execute(
                "INSERT INTO schedule_runs (id, schedule_id, started_at, status, conversation_id) "
                "VALUES (?, ?, '2026-11-30 09:00:00', 'success', ?)",
                (run, schedules[index % 2], conversation),
            )
        connection.commit()
    finally:
        connection.close()
    return runs


def _run_ids(*, factory_home) -> list[str]:
    return sorted(row[0] for row in factory_home.rows(sql="SELECT id FROM schedule_runs"))


def test_the_rebuild_of_schedules_keeps_every_run(factory_home):
    _upgrade_app_to(db_uri=factory_home.db_uri, revision=BEFORE_REBUILD)
    runs = _seed_schedules_with_runs(factory_home=factory_home)

    run_dev_setup()

    assert _run_ids(factory_home=factory_home) == sorted(runs)
    assert factory_home.rows(sql="PRAGMA foreign_key_check") == []
    # The rebuild ran: schedules' key to projects now cascades.
    keys = factory_home.rows(sql="PRAGMA foreign_key_list(schedules)")
    assert any(key[2] == "projects" and key[6] == "CASCADE" for key in keys), keys


def test_the_apps_chain_keeps_the_runs_even_on_the_apps_engine(factory_home):
    """The control for the test above: handed the app's engine, which has
    foreign keys on, the app's chain still keeps every run, because it migrates
    a SQLite file on a connection of its own with foreign keys off."""
    _upgrade_app_to(db_uri=factory_home.db_uri, revision=BEFORE_REBUILD)
    runs = _seed_schedules_with_runs(factory_home=factory_home)
    app_engine = db_session.get_engine(factory_home.db_uri)
    with app_engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1

    run_schema_migrations(app_engine, factory_home.db_uri)

    assert _run_ids(factory_home=factory_home) == sorted(runs)


def test_a_row_left_without_its_parent_rolls_the_whole_app_chain_back(factory_home, capsys, monkeypatch):
    """The check runs as the app's transaction commits, and its failure rolls
    back every revision, the batch rebuild's DDL included. Its line names
    the app's migrations, which had revisions to apply, and the table.

    The app's chain repairs orphaned rows itself, in 27ad57520236, so the
    planted orphan would be gone before the check. The test turns that repair
    off and stands for a later app revision that leaves an orphan behind.
    Alembic loads each revision's file again on every run, so the revision
    picks up the stand-in."""
    monkeypatch.setattr(app_foreign_keys, "repair_orphans", lambda connection: None)
    _upgrade_app_to(db_uri=factory_home.db_uri, revision=BEFORE_REBUILD)
    _seed_schedules_with_runs(factory_home=factory_home)
    # The factory lineage has run, so no orphan repair runs at this start.
    run_factory_migrations(db_uri=factory_home.db_uri)
    connection = factory_home.connect()
    connection.execute(
        "INSERT INTO schedule_runs (id, schedule_id, started_at, status) "
        "VALUES (?, ?, '2026-11-30 09:00:00', 'success')",
        (uuid.uuid4().hex, uuid.uuid4().hex),
    )
    connection.commit()
    connection.close()
    schema_before = factory_home.rows(sql="SELECT type, name, sql FROM sqlite_master ORDER BY name")
    capsys.readouterr()

    with pytest.raises(ForeignKeyCheckFailed) as failure:
        run_dev_setup()

    assert failure.value.step == "the app's migrations"
    assert failure.value.tables == ["schedule_runs"]
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith(SERVER_REFUSAL_PREFIX)]
    assert lines == [
        "cowork-server: the app's migrations failed: rows in schedule_runs have a foreign key that names no row"
    ]
    assert factory_home.rows(sql="SELECT version_num FROM alembic_version") == [(BEFORE_REBUILD,)]
    assert factory_home.rows(sql="SELECT type, name, sql FROM sqlite_master ORDER BY name") == schema_before
    assert len(_run_ids(factory_home=factory_home)) == 6
