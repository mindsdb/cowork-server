"""Throwaway PostgreSQL databases for the Factory's tests.

``COWORK_TEST_POSTGRES_URI`` names a disposable server and database, as CI's
service job sets it. Each test here gets a database of its own on that
server, since the Factory's PostgreSQL baseline has no downgrade. A migrated
template is built once per test process, by the same step org mode's
``db-migrate`` runs (``cowork.db.hosted_migrate``), and each test's database
is a copy of it (``CREATE DATABASE ... TEMPLATE``).

``COWORK_TEST_POSTGRES_URI`` connects as a superuser, which every row-level
security policy lets through. So the databases belong to a role of their own,
``APP_ROLE``, which is no superuser, as the deployed application's isn't, and
their URIs connect as it.

The Factory's rows belong to an organization there. A test that names none
works for ``TEST_ORGANIZATION``: ``rows`` and ``execute`` set it here, and the
``test_organization`` fixture gives it to the Factory's own transactions,
except in org mode.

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
from cowork.factory import caller
from tests.integration.prereq import missing_prerequisite

FACTORY_TEST_DATABASE = "COWORK_FACTORY_TEST_DATABASE"
APP_ROLE = "cowork_factory_app"
TEST_ORGANIZATION = "0f0f0f0f-0000-4000-8000-000000000001"
#: The person whose own settings a test outside org mode reads and writes.
TEST_PERSON = "0c000000-0000-4000-8000-0000000000ff"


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
    return make_url(server_uri).set(username=APP_ROLE, database=name).render_as_string(hide_password=False)


def _make_app_role(connection: sa.Connection) -> None:
    """The role the databases belong to, with the server address's own password. Two workers can make it at once."""
    password = connection.engine.url.password
    login = f"LOGIN PASSWORD {sa.String().literal_processor(connection.dialect)(str(password))}" if password else "LOGIN"
    connection.exec_driver_sql(
        f"DO $$ BEGIN CREATE ROLE {APP_ROLE} {login}; EXCEPTION WHEN duplicate_object OR unique_violation THEN NULL; END $$"
    )


def set_organization(
    *, connection: sa.Connection, organization: str = TEST_ORGANIZATION, person: str = TEST_PERSON,
) -> None:
    """Let the connection's open transaction read and write ``organization``'s Factory rows, and ``person``'s own."""
    connection.exec_driver_sql(
        "SELECT set_config('cowork.org_id', %s, true), set_config('cowork.user_id', %s, true)", (organization, person),
    )


def use_test_organization() -> None:
    """Work for ``TEST_ORGANIZATION`` and ``TEST_PERSON`` in a child process a test starts, which the
    ``test_organization`` fixture doesn't reach."""
    caller.organization_id = lambda: TEST_ORGANIZATION
    caller.person_id = lambda: TEST_PERSON


def create_database(*, server_uri: str, template: str | None = None) -> str:
    """A new empty database on the server, or a copy of ``template``; returns its URI."""
    name = f"factory_{uuid4().hex[:16]}"
    clause = f" TEMPLATE {template}" if template else ""
    engine = _admin_engine(server_uri)
    try:
        with engine.connect() as connection:
            _make_app_role(connection)
            connection.exec_driver_sql(f"CREATE DATABASE {name} OWNER {APP_ROLE}{clause}")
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
            set_organization(connection=connection)
            result = connection.exec_driver_sql(_driver_sql(sql, parameters), parameters)
            return [tuple(row) for row in result.fetchall()] if result.returns_rows else []
    finally:
        engine.dispose()


def execute(*, db_uri: str, sql: str, parameters: tuple = ()) -> None:
    """Run and commit ``sql``, written as ``rows`` takes it, on a PostgreSQL database."""
    engine = sa.create_engine(db_uri, poolclass=sa.pool.NullPool)
    try:
        with engine.begin() as connection:
            set_organization(connection=connection)
            connection.exec_driver_sql(_driver_sql(sql, parameters), parameters)
    finally:
        engine.dispose()
