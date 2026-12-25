"""The Factory's PostgreSQL lineage's Alembic environment.

Its revisions record themselves in ``alembic_version_factory``. It runs only
on the connection ``cowork.factory.postgres_lineage.run_factory_postgres_migrations``
hands in, inside the transaction and under the lock of cowork's own migration,
so it opens no engine and no transaction of its own. The SQLite lineage's
environment (``cowork/factory/alembic/env.py``) stays SQLite's.

A migration names no organization, and the policies are forced on the role it
runs as, so an UPDATE of a fenced table would change no row and report
success. ``row_security = off`` makes such a statement fail instead. A revision
that must read or write the rows lifts FORCE on each table it names, and puts
it back (FACTORY.md).
"""

from alembic import context
from sqlalchemy import ForeignKeyConstraint

from cowork.factory.postgres_lineage import FACTORY_VERSION_TABLE, PROJECT_INDEXES, fenced_metadata

config = context.config
target_metadata = fenced_metadata()


def _include_name(name: str | None, type_: str, parent_names) -> bool:
    """Autogenerate looks at the Factory's own tables only, so cowork's never show up as tables to drop."""
    return type_ != "table" or name in target_metadata.tables


def _include_object(obj, name, type_, reflected, compare_to) -> bool:
    """The keys to cowork's tables and the indexes that serve them are written by hand (``HAND_WRITTEN``), so the
    models don't name them."""
    if reflected and isinstance(obj, ForeignKeyConstraint):
        return all(key.target_fullname.rsplit(".", 1)[0] in target_metadata.tables for key in obj.elements)
    return name not in PROJECT_INDEXES


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if connection is None:
        raise RuntimeError("the factory's PostgreSQL lineage runs only through run_factory_postgres_migrations")
    context.configure(
        connection=connection, target_metadata=target_metadata, version_table=FACTORY_VERSION_TABLE,
        include_name=_include_name, include_object=_include_object,
    )
    with context.begin_transaction():
        connection.exec_driver_sql("SET LOCAL row_security = off")
        context.run_migrations()


if context.is_offline_mode():
    raise RuntimeError("the factory's PostgreSQL lineage has no offline mode")
run_migrations_online()
