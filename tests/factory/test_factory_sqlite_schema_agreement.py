"""The desktop's SQLite schema and the models agree, so the PostgreSQL
baseline, which is built from the models, matches what the SQLite revisions
build.

The SQLite head here is the migrated template every Factory test copies:
the SQLite lineage run on an empty file. The models' side is
``FACTORY_METADATA.create_all`` on another empty file. The Alembic check in
test_factory_lineage.py compares their tables, columns and types; these tests
add each index's full SQL, its ``WHERE`` included, and the objects only the
revisions make, which the PostgreSQL baseline writes by hand
(``cowork.factory.postgres_lineage.SQLITE_REVISION_ONLY_OBJECTS``).
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest
import sqlalchemy as sa

from cowork.factory import measurement_rollup_tables  # noqa: F401  (adds its tables to the metadata)
from cowork.factory.models import FACTORY_METADATA
from cowork.factory.postgres_lineage import SQLITE_REVISION_ONLY_OBJECTS
from tests.factory import postgres_databases

pytestmark = pytest.mark.skipif(
    postgres_databases.factory_tests_on_postgresql(), reason="reads the SQLite head's file"
)

_CHECK = re.compile(r"CONSTRAINT (\w+) CHECK")


class _SchemaObjects:
    """What one SQLite file holds, read from ``sqlite_master`` and its pragmas."""

    def __init__(self, database: Path) -> None:
        connection = sqlite3.connect(database)
        try:
            master = connection.execute(
                "SELECT type, name, tbl_name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
            ).fetchall()
            self.objects = {(kind, name) for kind, name, _, _ in master}
            self.index_sql = {
                name: " ".join(sql.replace('"', "").split()) for kind, name, _, sql in master if kind == "index" and sql
            }
            tables = [name for kind, name, _, _ in master if kind == "table"]
            self.checks = {name for _, _, _, sql in master for name in _CHECK.findall(sql or "")}
            self.foreign_keys = {
                f"{table}.{row[3]}->{row[2]} ON DELETE {row[6]}" for table in tables
                for row in connection.execute(f"PRAGMA foreign_key_list('{table}')")
            }
        finally:
            connection.close()


@pytest.fixture(scope="module")
def models_database(tmp_path_factory) -> Path:
    database = tmp_path_factory.mktemp("factory-models") / "models.db"
    engine = sa.create_engine(f"sqlite:///{database}")
    try:
        FACTORY_METADATA.create_all(engine)
    finally:
        engine.dispose()
    return database


def test_every_index_is_the_same_on_the_sqlite_head_and_in_the_models(migrated_factory_database, models_database):
    head = _SchemaObjects(migrated_factory_database)
    models = _SchemaObjects(models_database)

    assert head.index_sql == models.index_sql


def test_only_the_baselines_hand_written_objects_are_missing_from_the_models(migrated_factory_database, models_database):
    head = _SchemaObjects(migrated_factory_database)
    models = _SchemaObjects(models_database)
    version_table = {("table", "alembic_version_factory")}

    revision_only = (
        (head.objects - models.objects - version_table)
        | {("foreign_key", key.split("->")[0]) for key in head.foreign_keys - models.foreign_keys}
        | {("check", name) for name in head.checks - models.checks}
    )

    assert revision_only == SQLITE_REVISION_ONLY_OBJECTS, (
        "The SQLite head and the models differ by objects the PostgreSQL baseline doesn't write: give each its "
        "PostgreSQL form in cowork.factory.postgres_lineage.HAND_WRITTEN and name it in SQLITE_REVISION_ONLY_OBJECTS"
    )
    assert models.objects - head.objects == set()
