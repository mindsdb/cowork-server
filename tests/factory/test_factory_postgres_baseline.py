"""The Factory's PostgreSQL lineage builds what the models describe, once.

Org mode's ``db-migrate`` step (``cowork.db.hosted_migrate``) runs cowork's
lineage, then the Factory's baseline. These tests run that step on throwaway
databases of a real PostgreSQL (``COWORK_TEST_POSTGRES_URI``) and read the
catalog back: every table, column, index and constraint the models describe
is there with the same definition, the objects the baseline writes by hand
are there too, a second run changes nothing, and two runs at once wait for
each other. The baseline file matching the models runs without PostgreSQL.

``unfenced`` reads the row-level security of every Factory table from the
catalog. It names the tables that need none, and the policy's text, itself, so
a mistake in ``cowork.factory.organization_schema`` can't hide from it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from sqlalchemy.dialects import postgresql

from cowork.db.hosted_migrate import migrate
from cowork.db.migrations import _model_tables
from cowork.factory import measurement_rollup_tables  # noqa: F401  (adds its tables to the metadata)
from cowork.factory import postgres_lineage
from cowork.factory.models import FACTORY_METADATA
from cowork.factory.organization_schema import PERSON_TABLES, organization_metadata
from cowork.factory.postgres_lineage import FACTORY_VERSION_TABLE, PROJECT_CASCADE_TABLES, fenced_metadata
from scripts import generate_factory_postgres_baseline as generator
from tests.factory import postgres_databases

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("seed", ["1", "2", "3"])
def test_the_baseline_file_matches_the_models(seed):
    """In every process: a set's order changes with the hash seed, and the file must not."""
    result = subprocess.run(
        [sys.executable, "scripts/generate_factory_postgres_baseline.py", "--check"],
        cwd=REPO, capture_output=True, text=True, check=False, env={**os.environ, "PYTHONHASHSEED": seed},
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


@pytest.fixture(scope="module")
def unchanged(server_uri) -> str:
    """One migrated database for every test that commits nothing to it."""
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
def test_the_baseline_builds_every_table_column_index_and_constraint_of_the_models(server_uri, unchanged):
    with postgres_databases.fresh_database(server_uri=server_uri) as models_uri:
        engine = sa.create_engine(models_uri, poolclass=sa.pool.NullPool)
        try:
            fenced_metadata().create_all(engine)
        finally:
            engine.dispose()
        from_models = _catalog(models_uri)
    from_lineage = _catalog(unchanged)
    hand_written = {
        *(("constraints", f"{table}_project_id_fkey") for table in PROJECT_CASCADE_TABLES),
        ("constraints", "ck_factory_project_mode"),
    }

    assert from_lineage["columns"] == from_models["columns"]
    # The aliases' model declares the index on its project_id itself.
    assert {row[1] for row in from_lineage["indexes"] - from_models["indexes"]} == {
        f"ix_{table}_project_id" for table in PROJECT_CASCADE_TABLES if table != "factory_code_project_aliases"
    }
    assert from_models["indexes"] - from_lineage["indexes"] == set()
    assert {("constraints", row[1]) for row in from_lineage["constraints"] - from_models["constraints"]} == hand_written
    assert from_models["constraints"] - from_lineage["constraints"] == set()


@pytest.mark.postgres_service
def test_the_baseline_writes_the_views_and_the_cascades_and_no_row(unchanged):
    engine = sa.create_engine(unchanged, poolclass=sa.pool.NullPool)
    try:
        with engine.connect() as connection:
            views = set(connection.exec_driver_sql("SELECT viewname FROM pg_views WHERE schemaname = 'public'").scalars())
            cascades = set(connection.exec_driver_sql(
                "SELECT conrelid::regclass::text FROM pg_constraint "
                "WHERE contype = 'f' AND confrelid = 'projects'::regclass AND confdeltype = 'c'"
            ).scalars())
            # A project's delete looks each cascade's rows up by the key's own column, which must lead an index.
            unindexed = set(connection.exec_driver_sql(
                "SELECT k.conrelid::regclass::text FROM pg_constraint k "
                "WHERE k.contype = 'f' AND k.confrelid = 'projects'::regclass AND k.confdeltype = 'c' "
                "AND NOT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = k.conrelid AND i.indkey[0] = k.conkey[1])"
            ).scalars())
            written = {
                table for table in FACTORY_METADATA.tables
                # A count of the table's pages needs no organization, and an empty table has none.
                if connection.exec_driver_sql("SELECT pg_relation_size(%s::regclass)", (table,)).scalar_one()
            }
            for view in views:
                connection.exec_driver_sql(f"SELECT * FROM {view} LIMIT 1").all()
            as_the_caller = set(connection.exec_driver_sql(
                "SELECT relname FROM pg_class WHERE relkind = 'v' AND 'security_invoker=true' = ANY (reloptions)"
            ).scalars())
    finally:
        engine.dispose()

    assert views == {"factory_turn_records", "factory_claude_managed_hook_gaps"}
    # Any other view reads its tables with its owner's rights, which can skip the policies.
    assert views <= as_the_caller
    assert set(PROJECT_CASCADE_TABLES) <= cascades
    assert unindexed & set(PROJECT_CASCADE_TABLES) == set()
    assert written == set()


#: The Factory tables that hold no organization's records, each with why.
SHARED = {
    "factory_price_catalog": "the prices of models are the same for everyone",
    "factory_price_entries": "the prices of models are the same for everyone",
    "factory_lineage_commits": "it holds the commits this lineage ran at",
    "factory_code_project_aliases": "the desktop's Code import, which org mode never runs",
    "factory_code_project_import_files": "the desktop's Code import, which org mode never runs",
    "factory_code_project_import_state": "the desktop's Code import, which org mode never runs",
}
_THE_ORGANIZATION = "(org_id = (NULLIF(current_setting('cowork.org_id'::text, true), ''::text))::uuid)"
_THE_PERSON = "((person_id)::text = NULLIF(current_setting('cowork.user_id'::text, true), ''::text))"
#: The tables that hold one person's settings under a key that names nobody, each with what it holds.
PERSONS_OWN = {
    "factory_notifier_cursor": "how far the person's window has notified them",
    "factory_project_claude_trust": "the folders the person lets Claude Code work in",
    "factory_project_extra_folders": "folders on the person's computer that agents may read and write",
    "factory_project_message_sessions": "Claude Code sessions on the person's computer",
    "factory_project_modes": "the Mode the person last picked",
}


def unfenced(connection: sa.Connection) -> dict[str, str]:
    """Each table of the Factory's lineage that row-level security doesn't hold to one organization, with what is
    wrong. A table is the Factory's when cowork's own lineage doesn't make it, so one that only a revision makes
    counts too, and so does a partitioned table or a materialized view, which no policy can hold."""
    ours = _model_tables()
    tables = connection.exec_driver_sql("""
        SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity, coalesce(a.attnotnull, false),
               ARRAY(SELECT i.indexrelid::regclass::text FROM pg_index i
                     WHERE i.indrelid = c.oid AND (i.indisunique OR i.indisexclusion) AND i.indkey[0] <> a.attnum),
               ARRAY(SELECT k.confrelid::regclass::text FROM pg_constraint k
                     LEFT JOIN pg_attribute p ON p.attrelid = k.confrelid AND p.attname = 'org_id'
                     WHERE k.conrelid = c.oid AND k.contype = 'f'
                       AND (k.conkey[1], k.confkey[1]) IS DISTINCT FROM (a.attnum, p.attnum))
        FROM pg_class c LEFT JOIN pg_attribute a ON a.attrelid = c.oid AND a.attname = 'org_id'
        WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p', 'm')""").all()
    policies: dict[str, list[tuple]] = {}
    for table, *policy in connection.exec_driver_sql(
        "SELECT tablename, permissive, roles::text, cmd, qual, with_check FROM pg_policies WHERE schemaname = 'public'"
    ):
        policies.setdefault(table, []).append(tuple(policy))
    wrong: dict[str, str] = {}
    for name, enabled, forced, not_null, unique_keys, parents in tables:
        if name in ours or name in SHARED or name.startswith("alembic_version"):
            continue
        if not not_null:
            wrong[name] = "no org_id, or a nullable one"
        elif unique_keys:
            wrong[name] = f"unique without org_id first: {unique_keys}"
        elif set(parents) - ours - set(SHARED):
            wrong[name] = f"a foreign key without org_id first to {parents}"
        elif not (enabled and forced):
            wrong[name] = "row-level security isn't enabled and forced"
        else:
            held_to = f"({_THE_ORGANIZATION} AND {_THE_PERSON})" if name in PERSONS_OWN else _THE_ORGANIZATION
            if policies.get(name) != [("PERMISSIVE", "{public}", "ALL", held_to, held_to)]:
                wrong[name] = f"its policies are {policies.get(name, [])}"
    return wrong


@pytest.mark.postgres_service
def test_every_factory_table_is_held_to_one_organization(unchanged):
    engine = sa.create_engine(unchanged, poolclass=sa.pool.NullPool)
    try:
        with engine.connect() as connection:
            assert unfenced(connection) == {}
            names = set(connection.exec_driver_sql("SELECT tablename FROM pg_policies").scalars())
    finally:
        engine.dispose()

    assert names == set(FACTORY_METADATA.tables) - set(SHARED)


def test_a_persons_own_settings_are_keyed_by_the_person_after_the_organization():
    derived = organization_metadata(FACTORY_METADATA)

    assert PERSON_TABLES == set(PERSONS_OWN)
    assert {name: [column.name for column in table.primary_key.columns][:2] for name, table in derived.tables.items()
            if "person_id" in table.c} == {name: ["org_id", "person_id"] for name in PERSONS_OWN}
    # The models know nothing of it, so the desktop's file doesn't change.
    assert [name for name in PERSONS_OWN if "person_id" in FACTORY_METADATA.tables[name].c] == []


def test_a_second_unique_key_on_a_persons_table_is_refused():
    metadata = sa.MetaData()
    sa.Table("factory_project_modes", metadata, sa.Column("project_id", sa.Uuid, primary_key=True),
             sa.Column("name", sa.String, unique=True))
    with pytest.raises(ValueError, match="two people to one row"):
        organization_metadata(metadata)


def test_a_key_that_would_clear_the_organization_is_refused():
    metadata = sa.MetaData()
    sa.Table("parents", metadata, sa.Column("id", sa.Integer, primary_key=True))
    sa.Table("children", metadata, sa.Column("id", sa.Integer, primary_key=True),
             sa.Column("parent", sa.ForeignKey("parents.id", ondelete="SET NULL")))

    with pytest.raises(ValueError, match="children: a key to a fenced table"):
        organization_metadata(metadata)


def test_a_key_keeps_what_it_says_besides_its_columns():
    metadata = sa.MetaData()
    sa.Table(
        "parents", metadata, sa.Column("id", sa.Integer), sa.Column("name", sa.Text),
        sa.PrimaryKeyConstraint("id", name="pk_parents", deferrable=True),
        sa.UniqueConstraint("name", name="uq_parents", deferrable=True, initially="DEFERRED",
                            postgresql_nulls_not_distinct=True),
    )
    ddl = str(sa.schema.CreateTable(organization_metadata(metadata).tables["parents"]).compile(dialect=postgresql.dialect()))

    assert "CONSTRAINT pk_parents PRIMARY KEY (org_id, id) DEFERRABLE" in ddl
    assert "CONSTRAINT uq_parents UNIQUE NULLS NOT DISTINCT (org_id, name) DEFERRABLE INITIALLY DEFERRED" in ddl


@pytest.mark.postgres_service
def test_a_revision_that_would_miss_every_row_fails(migrated, monkeypatch, tmp_path):
    """The policies hide each row from a migration, which names no organization, so its UPDATE would report success
    and change nothing. One that lifts FORCE and restores it reaches them all."""
    change = "UPDATE factory_kind_of_work_picks SET harness = 'codex'"
    lifted = [f"ALTER TABLE factory_kind_of_work_picks {word} ROW LEVEL SECURITY" for word in ("NO FORCE", "FORCE")]
    engine = sa.create_engine(migrated, poolclass=sa.pool.NullPool)
    folder = tmp_path / "alembic_pg"
    shutil.copytree(postgres_lineage.FACTORY_POSTGRES_SCRIPT_LOCATION, folder)
    monkeypatch.setattr(postgres_lineage, "FACTORY_POSTGRES_SCRIPT_LOCATION", folder)

    def revision(*statements: str) -> None:
        (folder / "versions" / "a_later_revision.py").write_text(
            "from alembic import op\n\nrevision = 'a_later_revision'\n"
            f"down_revision = {_shipped_baseline().name.partition('_')[0]!r}\n\n\n"
            f"def upgrade():\n    for statement in {statements!r}:\n        op.execute(statement)\n"
        )

    try:
        with engine.begin() as connection:
            _pick(connection, pick_id="p1", project_id=None)
        revision(change)
        with pytest.raises(sa.exc.ProgrammingError, match="row-level security"), engine.begin() as connection:
            postgres_lineage.run_factory_postgres_migrations(connection)
        revision(lifted[0], change, lifted[1])
        with engine.begin() as connection:
            postgres_lineage.run_factory_postgres_migrations(connection)
        with engine.connect() as connection:
            assert unfenced(connection) == {}
            postgres_databases.set_organization(connection=connection)
            assert connection.exec_driver_sql("SELECT harness FROM factory_kind_of_work_picks").scalars().all() == ["codex"]
    finally:
        engine.dispose()


@pytest.mark.postgres_service
@pytest.mark.parametrize(("break_it", "tables"), [
    ("DROP POLICY organization ON asks", "asks"),
    ("CREATE POLICY everyone ON asks USING (true)", "asks"),
    ("ALTER POLICY organization ON asks WITH CHECK (true)", "asks"),
    ("ALTER POLICY organization ON asks TO pg_monitor", "asks"),
    ("ALTER TABLE asks NO FORCE ROW LEVEL SECURITY", "asks"),
    ("ALTER TABLE asks DISABLE ROW LEVEL SECURITY", "asks"),
    ("ALTER TABLE library_threads ADD UNIQUE (owner_user_id, request_id)", "library_threads"),
    ("CREATE UNIQUE INDEX a_later_index ON library_threads (lower(owner_user_id), request_id)", "library_threads"),
    ("CREATE UNIQUE INDEX one_page ON library_pages (page_id); "
     "ALTER TABLE library_threads ADD FOREIGN KEY (page_id) REFERENCES library_pages (page_id)", "library_pages library_threads"),
    ("CREATE UNIQUE INDEX a_later_index ON library_threads (request_id, org_id)", "library_threads"),
    ("ALTER TABLE library_threads ADD EXCLUDE USING btree (request_id WITH =)", "library_threads"),
    ("ALTER TABLE library_threads ADD FOREIGN KEY (page_id, org_id) REFERENCES library_pages (page_id, org_id)",
     "library_threads"),
    ("CREATE TABLE factory_a_later_table (id INTEGER PRIMARY KEY)", "factory_a_later_table"),
    ("CREATE TABLE factory_a_later_table (id INTEGER) PARTITION BY RANGE (id)", "factory_a_later_table"),
    ("CREATE MATERIALIZED VIEW factory_a_later_view AS SELECT * FROM asks WITH NO DATA", "factory_a_later_view"),
    # The code allows a key to a table that holds no organization's records.
    ("ALTER TABLE library_threads ADD COLUMN price INTEGER REFERENCES factory_price_catalog (id)", ""),
])
def test_the_check_names_a_table_that_lost_its_fence(unchanged, break_it, tables):
    engine = sa.create_engine(unchanged, poolclass=sa.pool.NullPool)
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql(break_it)
            assert sorted(unfenced(connection)) == tables.split()
    finally:
        engine.dispose()


def test_the_tables_hold_one_index_of_each_name():
    """The models declare some indexes twice, for SQLite and for PostgreSQL."""
    names = [index.name for table in postgres_lineage.fenced_metadata().tables.values() for index in table.indexes]

    assert sorted(names) == sorted(set(names))
    assert "ix_library_reminder_due" in names


@pytest.mark.postgres_service
def test_a_second_run_changes_nothing(unchanged):
    before = _catalog(unchanged)

    migrate(db_uri=unchanged)

    assert _catalog(unchanged) == before


@pytest.mark.postgres_service
def test_a_drafted_revision_changes_nothing(unchanged):
    """``alembic revision --autogenerate`` compares the database with the tables PostgreSQL holds, organization
    included, and leaves out cowork's own tables and what the baseline writes by hand."""
    drafted = []

    def read(_context, _revision, directives) -> None:
        drafted.extend(directives[0].upgrade_ops.as_diffs())
        directives.clear()

    engine = sa.create_engine(unchanged, poolclass=sa.pool.NullPool)
    try:
        with engine.connect() as connection:
            config = postgres_lineage.factory_postgres_config(connection=connection)
            command.revision(config, autogenerate=True, process_revision_directives=read)
    finally:
        engine.dispose()

    assert drafted == []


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
    postgres_databases.set_organization(connection=connection)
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
    postgres_databases.set_organization(connection=connection)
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
