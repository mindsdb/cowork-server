"""The factory lineage's Alembic environment.

Its revisions record themselves in ``alembic_version_factory``, never in
the app's ``alembic_version``, and autogenerate compares only the factory's
own tables (``cowork.factory.models.FACTORY_METADATA``).

At start, ``cowork.factory.lineage.run_factory_migrations`` hands in its
connection through ``config.attributes["connection"]``, already inside one
transaction with foreign keys off. After each revision, ``PRAGMA
foreign_key_check`` runs inside that transaction, and a row it returns fails
the step with an error that names the revision.

The alembic command line (``-c cowork/factory/alembic.ini``) runs only on the
database ``DATABASE_URI`` names in the environment, and refuses without it. It
never falls back to the app settings' default, the everyday app's
``~/.cowork/cowork.db``, which the factory's revisions must never touch.
"""

import os

from alembic import context
from alembic.runtime.migration import MigrationContext, MigrationInfo
from alembic.util import CommandError
from sqlalchemy import ForeignKeyConstraint

from cowork.factory.connection_rules import migration_engine
from cowork.factory.foreign_keys import check_foreign_keys
from cowork.factory.lineage import APPLIED_REVISIONS_KEY, FACTORY_VERSION_TABLE
from cowork.factory.models import FACTORY_METADATA

config = context.config
target_metadata = FACTORY_METADATA


def _include_name(name: str | None, type_: str, parent_names) -> bool:
    """Autogenerate looks at the factory's own tables only, so the app's
    tables never show up as tables to drop."""
    if type_ == "table":
        return name in target_metadata.tables
    return True


def _include_object(obj, name, type_, reflected, compare_to) -> bool:
    # Factory models keep references to the app's rows as plain columns. Their
    # cross-lineage database keys are installed and removed by hand in revisions.
    if reflected and isinstance(obj, ForeignKeyConstraint):
        return all(key.target_fullname.rsplit(".", 1)[0] in target_metadata.tables for key in obj.elements)
    return True


def _after_each_revision(*, ctx: MigrationContext, step: MigrationInfo, heads, run_args) -> None:
    revision = step.up_revision_id or ",".join(step.up_revision_ids)
    check_foreign_keys(
        dbapi_connection=ctx.connection.connection.driver_connection, step=f"factory revision {revision}"
    )
    applied = config.attributes.get(APPLIED_REVISIONS_KEY)
    if applied is not None:
        applied.append(revision)


def _configure(**options) -> None:
    context.configure(
        target_metadata=target_metadata,
        version_table=FACTORY_VERSION_TABLE,
        render_as_batch=True,
        include_name=_include_name,
        include_object=_include_object,
        **options,
    )


def _database_url() -> str:
    """The command line's database: ``DATABASE_URI`` from the environment."""
    database_uri = os.environ.get("DATABASE_URI")
    if not database_uri:
        raise CommandError("Set DATABASE_URI to a throwaway copy of a factory database")
    return database_uri


def run_migrations_offline() -> None:
    _configure(url=_database_url(), literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        _configure(connection=connection, on_version_apply=_after_each_revision)
        with context.begin_transaction():
            context.run_migrations()
        return

    # The alembic command line, run with -c cowork/factory/alembic.ini.
    engine = migration_engine(db_uri=_database_url())
    try:
        with engine.begin() as connection:
            _configure(connection=connection, on_version_apply=_after_each_revision)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
