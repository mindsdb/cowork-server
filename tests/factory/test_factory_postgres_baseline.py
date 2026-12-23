"""The Factory's PostgreSQL lineage builds what the models describe, once.

Org mode's ``db-migrate`` step (``cowork.db.hosted_migrate``) runs cowork's
lineage, then the Factory's baseline. These tests run that step on throwaway
databases of a real PostgreSQL (``COWORK_TEST_POSTGRES_URI``) and read the
catalog back: every table, column, index and constraint the models describe
is there with the same definition, the objects the baseline writes by hand
are there too, a second run changes nothing, and two runs at once wait for
each other. The baseline file matching the models runs without PostgreSQL.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa

from cowork.db.hosted_migrate import migrate
from cowork.factory import measurement_rollup_tables  # noqa: F401  (adds its tables to the metadata)
from cowork.factory.models import FACTORY_METADATA
from cowork.factory.postgres_lineage import FACTORY_VERSION_TABLE, PROJECT_CASCADE_TABLES
from scripts import generate_factory_postgres_baseline as generator
from tests.factory import postgres_databases

REPO = Path(__file__).resolve().parents[2]


def test_the_baseline_file_matches_the_models():
    result = subprocess.run(
        [sys.executable, "scripts/generate_factory_postgres_baseline.py", "--check"],
        cwd=REPO, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stderr


def _shipped_baseline() -> Path:
    (path,) = (path for path in generator.VERSIONS.glob("*_postgres_baseline.py"))
    return path


@pytest.fixture
def frozen_baseline(monkeypatch, tmp_path) -> Path:
    """The baseline's file, copied to a folder of its own and frozen at its revision."""
    path = _shipped_baseline()
    copy = tmp_path / path.name
    copy.write_bytes(path.read_bytes())
    monkeypatch.setattr(generator, "VERSIONS", tmp_path)
    monkeypatch.setattr(generator, "FROZEN_BASELINE", path.name.partition("_")[0])
    return copy


def test_a_frozen_baseline_is_never_written_again(frozen_baseline, monkeypatch, capsys):
    before = frozen_baseline.read_bytes()
    monkeypatch.setattr(sys, "argv", ["generate"])

    assert generator.main() == 1
    assert "Write a PostgreSQL revision for this change" in capsys.readouterr().err
    assert [(path, path.read_bytes()) for path in frozen_baseline.parent.glob("*.py")] == [(frozen_baseline, before)]


def test_the_check_of_a_frozen_baseline_reads_its_file_and_not_the_models(frozen_baseline, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["generate", "--check"])
    monkeypatch.setattr(generator, "baseline_statements", lambda: ["CREATE TABLE a_later_model (id INTEGER)"])
    assert generator.main() == 0

    changed = frozen_baseline.read_text(encoding="utf-8").replace("CREATE TABLE asks", "CREATE TABLE asked", 1)
    frozen_baseline.write_text(changed, encoding="utf-8")
    assert generator.main() == 1
    assert f"restore {frozen_baseline.name}" in capsys.readouterr().err


@pytest.fixture(scope="module")
def server_uri() -> str:
    return postgres_databases.postgres_server_uri()


@pytest.fixture
def migrated(server_uri) -> str:
    with postgres_databases.fresh_database(server_uri=server_uri) as database_uri:
        migrate(db_uri=database_uri)
        yield database_uri


_CATALOG = {
    "columns": """
        SELECT table_name, column_name, data_type, is_nullable, coalesce(column_default, ''),
               coalesce(generation_expression, '')
        FROM information_schema.columns WHERE table_schema = 'public' AND table_name = ANY(%s)""",
    "indexes": "SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' AND tablename = ANY(%s)",
    "constraints": """
        SELECT c.conrelid::regclass::text, c.conname, pg_get_constraintdef(c.oid)
        FROM pg_constraint c WHERE c.connamespace = 'public'::regnamespace AND c.conrelid::regclass::text = ANY(%s)""",
}


def _catalog(db_uri: str) -> dict[str, set[tuple]]:
    tables = sorted(FACTORY_METADATA.tables)
    engine = sa.create_engine(db_uri, poolclass=sa.pool.NullPool)
    try:
        with engine.connect() as connection:
            return {
                name: {tuple(row) for row in connection.exec_driver_sql(sql, (tables,))}
                for name, sql in _CATALOG.items()
            }
    finally:
        engine.dispose()


@pytest.mark.postgres_service
@pytest.mark.filterwarnings("ignore:Computed column .* is being created as 'STORED'")
def test_the_baseline_builds_every_table_column_index_and_constraint_of_the_models(server_uri, migrated):
    with postgres_databases.fresh_database(server_uri=server_uri) as models_uri:
        engine = sa.create_engine(models_uri, poolclass=sa.pool.NullPool)
        try:
            FACTORY_METADATA.create_all(engine)
        finally:
            engine.dispose()
        from_models = _catalog(models_uri)
    from_lineage = _catalog(migrated)
    hand_written = {
        *(("constraints", f"{table}_project_id_fkey") for table in PROJECT_CASCADE_TABLES),
        ("constraints", "ck_factory_project_mode"),
    }

    assert from_lineage["columns"] == from_models["columns"]
    assert from_lineage["indexes"] == from_models["indexes"]
    assert {("constraints", row[1]) for row in from_lineage["constraints"] - from_models["constraints"]} == hand_written
    assert from_models["constraints"] - from_lineage["constraints"] == set()


@pytest.mark.postgres_service
def test_the_baseline_writes_the_views_the_cascades_and_the_stream_row(migrated):
    engine = sa.create_engine(migrated, poolclass=sa.pool.NullPool)
    try:
        with engine.connect() as connection:
            views = set(connection.exec_driver_sql("SELECT viewname FROM pg_views WHERE schemaname = 'public'").scalars())
            cascades = set(connection.exec_driver_sql(
                "SELECT conrelid::regclass::text FROM pg_constraint "
                "WHERE contype = 'f' AND confrelid = 'projects'::regclass AND confdeltype = 'c'"
            ).scalars())
            stream = connection.exec_driver_sql("SELECT id, last_seq FROM factory_stream").all()
            for view in views:
                connection.exec_driver_sql(f"SELECT * FROM {view} LIMIT 1").all()
    finally:
        engine.dispose()

    assert views == {"factory_turn_records", "factory_claude_managed_hook_gaps"}
    assert set(PROJECT_CASCADE_TABLES) <= cascades
    assert stream == [(1, 0)]


@pytest.mark.postgres_service
def test_a_second_run_changes_nothing(migrated):
    before = _catalog(migrated)

    migrate(db_uri=migrated)

    assert _catalog(migrated) == before


@pytest.mark.postgres_service
def test_two_pods_at_once_take_turns_and_record_one_revision(server_uri, tmp_path):
    # Separate processes, as two pods are: Alembic's context is one per process.
    with postgres_databases.fresh_database(server_uri=server_uri) as database_uri:
        env = {**os.environ, "DATABASE_URI": database_uri, "COWORK_HOME": str(tmp_path)}
        pods = [
            subprocess.Popen(
                [sys.executable, "-m", "cowork.db.hosted_migrate"], cwd=REPO, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            for _ in range(2)
        ]
        outputs = [pod.communicate(timeout=300)[0] for pod in pods]
        engine = sa.create_engine(database_uri, poolclass=sa.pool.NullPool)
        try:
            with engine.connect() as connection:
                versions = connection.exec_driver_sql(f"SELECT count(*) FROM {FACTORY_VERSION_TABLE}").scalar_one()
        finally:
            engine.dispose()

    assert [pod.returncode for pod in pods] == [0, 0], outputs
    assert versions == 1
    # The pod that went first logs each revision it applied, and both log what the database holds.
    baseline = _shipped_baseline().name.partition("_")[0]
    assert sorted(f"-> {baseline}" in output for output in outputs) == [False, True], outputs
    assert all(re.search(rf"newest revisions: cowork \w+, factory {baseline}$", output, re.M) for output in outputs), outputs


def _insert_ask(connection: sa.Connection, *, ask_id: str, opened_seq: int) -> None:
    connection.exec_driver_sql(
        "INSERT INTO asks (ask_id, user_id, project_id, source, kind, summary, state, opened_seq, opened_at, "
        "files, answerable_in, questions, parts, rules, changes, secret, messages_unchecked) "
        "VALUES (%s, 'u', 'p', 's', 'k', 'summary', 'open', %s, %s, "
        "'[]', '[]', '[]', '[]', '[]', '[]', false, false)",
        (ask_id, opened_seq, datetime.now(timezone.utc)),
    )


@pytest.mark.postgres_service
def test_asks_share_opened_seq_zero_and_no_other(migrated):
    engine = sa.create_engine(migrated, poolclass=sa.pool.NullPool)
    try:
        with engine.begin() as connection:
            _insert_ask(connection, ask_id="a", opened_seq=0)
            _insert_ask(connection, ask_id="b", opened_seq=0)
            _insert_ask(connection, ask_id="c", opened_seq=7)
        with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
            _insert_ask(connection, ask_id="d", opened_seq=7)
    finally:
        engine.dispose()


def _pick(connection: sa.Connection, *, pick_id: str, project_id: str | None) -> None:
    connection.exec_driver_sql(
        "INSERT INTO factory_kind_of_work_picks (id, owner_user_id, project_id, work_kind, harness, mode, ultracode) "
        "VALUES (%s, 'u', %s, 'build', 'claude', 'auto', false)",
        (pick_id, project_id),
    )


@pytest.mark.postgres_service
def test_one_person_picks_per_project_and_once_without_one(migrated):
    engine = sa.create_engine(migrated, poolclass=sa.pool.NullPool)
    try:
        with engine.begin() as connection:
            _pick(connection, pick_id="first", project_id="p1")
            _pick(connection, pick_id="second", project_id="p2")
            _pick(connection, pick_id="everywhere", project_id=None)
        with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
            _pick(connection, pick_id="again", project_id=None)
    finally:
        engine.dispose()
