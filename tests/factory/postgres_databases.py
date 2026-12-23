"""Throwaway PostgreSQL databases for the Factory's tests.

``COWORK_TEST_POSTGRES_URI`` names a disposable server and database, as CI's
service job sets it. Each test here gets a database of its own on that
server, since the Factory's PostgreSQL baseline has no downgrade. A migrated
template is built once per test process, by the same step org mode's
``db-migrate`` runs (``cowork.db.hosted_migrate``), and each test's database
is a copy of it (``CREATE DATABASE ... TEMPLATE``).

With ``COWORK_FACTORY_TEST_DATABASE=postgres``, ``factory_home`` hands each
Factory test one of these databases instead of a SQLite file, so a test file
runs on PostgreSQL as written (tests/factory/conftest.py).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.engine import make_url

from cowork.db.hosted_migrate import migrate
from tests.integration.prereq import missing_prerequisite

FACTORY_TEST_DATABASE = "COWORK_FACTORY_TEST_DATABASE"


def factory_tests_on_postgresql() -> bool:
    """True when this run gives the Factory's tests PostgreSQL databases."""
    return os.environ.get(FACTORY_TEST_DATABASE, "sqlite") == "postgres"


def postgres_server_uri() -> str:
    """``COWORK_TEST_POSTGRES_URI``; skips the test without it, or fails it
    when ``COWORK_REQUIRE_SERVICES`` says the service must be there."""
    uri = os.environ.get("COWORK_TEST_POSTGRES_URI")
    if not uri:
        missing_prerequisite("set COWORK_TEST_POSTGRES_URI to a disposable database", required_by="COWORK_REQUIRE_SERVICES")
    return uri


def _admin_engine(server_uri: str) -> sa.Engine:
    return sa.create_engine(server_uri, isolation_level="AUTOCOMMIT", poolclass=sa.pool.NullPool)


def _database_uri(server_uri: str, name: str) -> str:
    return make_url(server_uri).set(database=name).render_as_string(hide_password=False)


def create_database(*, server_uri: str, template: str | None = None) -> str:
    """A new empty database on the server, or a copy of ``template``; returns its URI."""
    name = f"factory_{uuid4().hex[:16]}"
    clause = f" TEMPLATE {template}" if template else ""
    engine = _admin_engine(server_uri)
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql(f"CREATE DATABASE {name}{clause}")
    finally:
        engine.dispose()
    return _database_uri(server_uri, name)


def drop_database(*, server_uri: str, database_uri: str) -> None:
    name = make_url(database_uri).database
    engine = _admin_engine(server_uri)
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")
    finally:
        engine.dispose()


@contextmanager
def fresh_database(*, server_uri: str, template: str | None = None) -> Iterator[str]:
    """A database that lives for the block, dropped afterwards."""
    database_uri = create_database(server_uri=server_uri, template=template)
    try:
        yield database_uri
    finally:
        drop_database(server_uri=server_uri, database_uri=database_uri)


@contextmanager
def migrated_template(*, server_uri: str) -> Iterator[str]:
    """A database org mode's ``db-migrate`` ran on, for copies; yields its name."""
    with fresh_database(server_uri=server_uri) as database_uri:
        migrate(db_uri=database_uri)
        yield make_url(database_uri).database


def _driver_sql(sql: str, parameters: tuple) -> str:
    """``sql``, written with SQLite's ``?`` placeholders, in psycopg's ``%s``
    form, which reads a literal ``%`` only doubled when it takes parameters."""
    return sql.replace("%", "%%").replace("?", "%s") if parameters else sql


def rows(*, db_uri: str, sql: str, parameters: tuple = ()) -> list[tuple]:
    """The rows ``sql`` returns, written with SQLite's ``?`` placeholders, as
    the Factory's tests write them, on a PostgreSQL database."""
    engine = sa.create_engine(db_uri, poolclass=sa.pool.NullPool)
    try:
        with engine.connect() as connection:
            result = connection.exec_driver_sql(_driver_sql(sql, parameters), parameters)
            return [tuple(row) for row in result.fetchall()] if result.returns_rows else []
    finally:
        engine.dispose()


def execute(*, db_uri: str, sql: str, parameters: tuple = ()) -> None:
    """Run and commit ``sql``, written as ``rows`` takes it, on a PostgreSQL database."""
    engine = sa.create_engine(db_uri, poolclass=sa.pool.NullPool)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(_driver_sql(sql, parameters), parameters)
    finally:
        engine.dispose()
