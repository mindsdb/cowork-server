"""The Factory's lineage on PostgreSQL, for cowork-server's org mode.

The desktop's Factory builds its tables in SQLite through the revisions in
``cowork/factory/alembic/versions``. Those revisions stay SQLite-only. On
PostgreSQL the lineage starts at one baseline revision in
``cowork/factory/alembic_pg/versions``, which creates the schema the SQLite
revisions reach at their head, and records itself in the same version table,
``alembic_version_factory``.

The baseline's statements come from three places:

- ``FACTORY_METADATA`` compiled for PostgreSQL: every table, column, key,
  CHECK and index the models declare, with each partial index's
  ``postgresql_where``. ``organization_schema.organization_metadata`` first
  gives each table its ``org_id`` and puts it in the table's keys;
- ``HAND_WRITTEN``: what only the SQLite revisions make, in PostgreSQL's form.
  That is the two views, the nine cascade keys to cowork's ``projects`` table
  and one CHECK. ``SQLITE_REVISION_ONLY_OBJECTS`` names their SQLite side, and
  a test fails when the SQLite head gains an object that no entry here covers.
  The indexes that serve those cascades exist on PostgreSQL alone
  (``PROJECT_INDEXES``);
- ``organization_schema.fence_statements``: row-level security on each table
  that has an ``org_id``. It comes last, since adding a key to a table reads
  the table, and a forced policy refuses that read.

The stream's one row, which a SQLite revision writes, isn't in the baseline:
each organization gets its own at its first write (``cowork.factory.epoch``).

The SQLite FTS5 word index and its trigger have no PostgreSQL form here, and
search on PostgreSQL scans ``page_blobs``
(``cowork.factory.library_text_index``).

Until dev, staging or production first runs this lineage, the
baseline is written again when the models change, with
``scripts/generate_factory_postgres_baseline.py``, and a test fails when the
file and the models disagree. Its revision id is a hash of its statements, so
a database that ran an earlier baseline, such as a pull request's own
environment, names a revision this build doesn't ship and is refused at once
instead of running on a stale schema. Once one of them runs it, the baseline
is frozen (``FROZEN_BASELINE``), and each SQLite revision gets a PostgreSQL
revision of its own (FACTORY.md).

Org mode's ``db-migrate`` init container runs this lineage after cowork's own,
in the same transaction and under the same advisory lock
(``cowork.db.hosted_migrate``).
"""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory

from cowork.factory.organization_schema import fence_statements, organization_metadata

FACTORY_POSTGRES_SCRIPT_LOCATION = Path(__file__).resolve().parent / "alembic_pg"
FACTORY_VERSION_TABLE = "alembic_version_factory"
#: The revision id of the baseline that dev, staging or production runs, and
#: None until one of them does. The pull request that first rolls this lineage
#: out to one of them sets it. A baseline written again after that has another
#: id, which ``db-migrate`` refuses on those databases, cowork's own migrations
#: included, so the generator writes none while this is set.
FROZEN_BASELINE: str | None = None
#: The PostgreSQL the baseline is compiled for: 16, which has no virtual generated
#: columns, as CI's service job runs it (postgres:16.13).
POSTGRESQL_VERSION = (16, 13)

#: The Factory tables whose ``project_id`` the SQLite revisions key to
#: ``projects.id`` with ``ON DELETE CASCADE``. The models keep the column plain,
#: since ``projects`` belongs to cowork's lineage.
PROJECT_CASCADE_TABLES = (
    "factory_code_project_aliases",
    "factory_project_claude_trust",
    "factory_project_extra_folders",
    "factory_project_library_folders",
    "factory_project_linear_teams",
    "factory_project_message_sessions",
    "factory_project_modes",
    "factory_project_shared_contexts",
    "factory_project_worktree_folders",
)

#: The index each cascade from ``projects`` finds its rows by, as ``name: table``. The cascade names ``project_id``
#: alone, and a fenced table's keys start with ``org_id``, so without one PostgreSQL reads the whole table, every
#: organization's rows, for each deleted project. The aliases' model declares its own.
PROJECT_INDEXES = {
    f"ix_{table}_project_id": table for table in PROJECT_CASCADE_TABLES if table != "factory_code_project_aliases"
}

#: A ``timestamptz`` past every real one: the SQLite view's text sentinel
#: ``'9999-12-31 23:59:59.999999'``, typed, so the view's columns keep their type.
_OPEN_END = "TIMESTAMPTZ '9999-12-31 23:59:59.999999+00'"

# A view reads its tables with its owner's rights unless it says otherwise, so
# one a superuser made would read every organization's rows: security_invoker
# reads them with the caller's.
_MANAGED_HOOK_GAPS_VIEW = f"""CREATE VIEW factory_claude_managed_hook_gaps WITH (security_invoker = true) AS SELECT w.session_id, w.launch_seq,
  GREATEST(w.began_at, p.at) AS began_at,
  LEAST(coalesce(w.ended_at, {_OPEN_END}), coalesce(
    (SELECT min(q.at) FROM factory_claude_hook_policies q WHERE q.session_id = p.session_id
     AND q.launch_seq = p.launch_seq AND q.at > p.at), {_OPEN_END})) AS ended_at
FROM factory_claude_hook_windows w JOIN factory_claude_hook_policies p USING (session_id, launch_seq)
WHERE p.cause IS NOT NULL"""

# SQLite's two-argument max() is NULL when either argument is, so the coalesce
# falls back to the facts' value; PostgreSQL's GREATEST skips a NULL, so the
# CASE keeps that fallback.
_TURN_RECORDS_VIEW = """CREATE VIEW factory_turn_records WITH (security_invoker = true) AS SELECT f.session_id, f.harness_session_id,
  f.conversation_index, f.turn_index, f.schema_version, f.opened_by, f.began_at, f.ended_at,
  CASE WHEN c.working IS NULL THEN f.working_seconds ELSE GREATEST(0, c.working) END AS working_seconds,
  f.waiting_on_person_seconds,
  CASE WHEN c.idle IS NULL THEN f.idle_gap_seconds ELSE GREATEST(0, c.idle) END AS idle_gap_seconds,
  f.interrupted, f.source, (f.complete AND NOT EXISTS (
    SELECT 1 FROM factory_measurement_gaps g WHERE g.session_id = f.session_id
    AND g.began_at <= f.ended_at AND g.ended_at >= f.began_at) AND NOT EXISTS (
    SELECT 1 FROM factory_claude_managed_hook_gaps m WHERE m.session_id = f.session_id
    AND m.began_at <= f.ended_at AND m.ended_at > f.began_at AND m.began_at < m.ended_at)) AS complete,
  f.compactions
FROM factory_turn_record_facts f LEFT JOIN factory_turn_clocks c
  ON c.session_id = f.session_id AND c.turn_index = f.turn_index AND c.ended_at = f.ended_at"""

#: What only the SQLite revisions make, in PostgreSQL's form, and
#: ``PROJECT_INDEXES``, in the order the baseline runs them, after the models'
#: tables and indexes.
HAND_WRITTEN: tuple[str, ...] = (
    _MANAGED_HOOK_GAPS_VIEW,
    _TURN_RECORDS_VIEW,
    *(
        f"ALTER TABLE {table} ADD CONSTRAINT {table}_project_id_fkey "
        "FOREIGN KEY (project_id) REFERENCES projects (id) ON DELETE CASCADE"
        for table in PROJECT_CASCADE_TABLES
    ),
    *(f"CREATE INDEX {name} ON {table} (project_id)" for name, table in PROJECT_INDEXES.items()),
    "ALTER TABLE factory_project_modes ADD CONSTRAINT ck_factory_project_mode CHECK (mode IN ('manual', 'auto'))",
)

#: The SQLite head's objects that ``FACTORY_METADATA`` doesn't make, as
#: ``(kind, name)``: views, triggers and tables from ``sqlite_master``, cascade
#: keys as ``("foreign_key", "<table>.<column>")``, and CHECKs as
#: ``("check", "<name>")``. Each has its PostgreSQL form in ``HAND_WRITTEN``,
#: except the FTS5 index, its shadow tables and its trigger, which PostgreSQL
#: replaces with a scan.
SQLITE_REVISION_ONLY_OBJECTS = frozenset({
    ("view", "factory_claude_managed_hook_gaps"),
    ("view", "factory_turn_records"),
    ("table", "library_page_text_index"),
    ("table", "library_page_text_index_config"),
    ("table", "library_page_text_index_data"),
    ("table", "library_page_text_index_docsize"),
    ("table", "library_page_text_index_idx"),
    ("trigger", "library_page_texts_drop_words"),
    *(("foreign_key", f"{table}.project_id") for table in PROJECT_CASCADE_TABLES),
    ("check", "ck_factory_project_mode"),
})


def fenced_metadata() -> sa.MetaData:
    """The Factory's tables as PostgreSQL holds them, each keyed by organization."""
    from cowork.factory import measurement_rollup_tables  # noqa: F401  (adds its tables to the metadata)
    from cowork.factory.models import FACTORY_METADATA

    return organization_metadata(FACTORY_METADATA)


def metadata_statements() -> list[str]:
    """``fenced_metadata``'s DDL for PostgreSQL, in ``create_all``'s order,
    with each index made only for the dialect its ``ddl_if`` names."""
    statements: list[str] = []
    engine = sa.create_mock_engine(
        "postgresql+psycopg2://", lambda ddl, *args, **kwargs: statements.append(str(ddl.compile(dialect=engine.dialect)).strip())
    )
    # Compiled for PostgreSQL 16 (``POSTGRESQL_VERSION``), which has no virtual
    # generated columns: SQLite's virtual ``Computed`` columns are STORED there.
    engine.dialect.server_version_info = POSTGRESQL_VERSION
    engine.dialect.supports_virtual_generated_columns = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Computed column .* is being created as 'STORED'")
        fenced_metadata().create_all(engine, checkfirst=False)
    # create_all walks a table's indexes in set order, which changes from one
    # process to the next; each table's run of CREATE INDEX statements is sorted.
    ordered: list[str] = []
    indexes: list[str] = []
    for statement in statements:
        if statement.startswith(("CREATE INDEX", "CREATE UNIQUE INDEX")):
            indexes.append(statement)
            continue
        ordered.extend(sorted(indexes))
        indexes = []
        ordered.append(statement)
    ordered.extend(sorted(indexes))
    return ordered


def baseline_statements() -> list[str]:
    """Every statement the baseline runs, in order."""
    return [*metadata_statements(), *HAND_WRITTEN, *fence_statements(fenced_metadata())]


def baseline_revision(statements: list[str]) -> str:
    """The baseline's revision id: the first 12 hex digits of its statements' SHA-256."""
    return hashlib.sha256("\n".join(statements).encode()).hexdigest()[:12]


def factory_postgres_config(*, connection: sa.Connection) -> Config:
    config = Config()
    config.set_main_option("script_location", str(FACTORY_POSTGRES_SCRIPT_LOCATION))
    config.attributes["connection"] = connection
    return config


def run_factory_postgres_migrations(connection: sa.Connection) -> None:
    """Upgrade the Factory's PostgreSQL lineage on ``connection``, inside the
    transaction cowork's own migration holds, after it.

    The caller holds the migration lock (``cowork.db.migrations.lock_migrations``);
    taking it again on the same transaction returns at once, and keeps a call
    from another place safe. A database stamped at a Factory revision this build
    doesn't ship is refused before anything is written, as cowork's own lineage
    refuses one.
    """
    from cowork.db.migrations import DatabaseSchemaAheadError, lock_migrations, refuse_unknown_heads

    if connection.dialect.name != "postgresql":
        raise ValueError("the factory's PostgreSQL lineage runs on PostgreSQL only")
    lock_migrations(connection)
    config = factory_postgres_config(connection=connection)
    current = MigrationContext.configure(connection, opts={"version_table": FACTORY_VERSION_TABLE}).get_current_heads()
    try:
        refuse_unknown_heads(script=ScriptDirectory.from_config(config), current_heads=frozenset(current))
    except DatabaseSchemaAheadError as refused:
        raise DatabaseSchemaAheadError(
            f"{refused} The Factory's tables hold a revision this build doesn't ship: a newer build's, or, while the "
            "PostgreSQL baseline is still written again on each model change, an earlier baseline's."
        ) from refused
    command.upgrade(config, "heads")
