"""Org mode's ``db-migrate`` step: cowork's lineage, then the Factory's.

Every pod a rollout creates runs this in its ``db-migrate`` init container
(``deployment/cowork-server/values.yaml``), on the database ``DATABASE_URI``
names. Both lineages run in one transaction: cowork's ``env.py`` takes the
migration lock (``cowork.db.migrations.lock_migrations``) before it reads its
revision, and the Factory's PostgreSQL lineage
(``cowork.factory.postgres_lineage``) runs after it under that same lock. The
pods therefore migrate one at a time, a pod that waited finds nothing to do,
and a failure in either lineage leaves both where they were.

On a database that isn't PostgreSQL, it runs cowork's lineage alone, as
``alembic upgrade head`` does. The step logs each revision it applies, as that
command does, and at its end the revisions the database holds.

    python -m cowork.db.hosted_migrate
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Connection, create_engine
from sqlalchemy.pool import NullPool

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.postgres_lineage import FACTORY_VERSION_TABLE, run_factory_postgres_migrations

# ``python -m`` runs this module as ``__main__``.
logger = logging.getLogger("cowork.db.hosted_migrate")

COWORK_SCRIPT_LOCATION = Path(__file__).resolve().parent / "alembic"


def _revisions(*, connection: Connection, version_table: str) -> str:
    """The revisions ``version_table`` holds, for the log."""
    context = MigrationContext.configure(connection, opts={"version_table": version_table})
    return ", ".join(context.get_current_heads()) or "none"


def migrate(*, db_uri: str) -> None:
    """Upgrade cowork's lineage, then on PostgreSQL the Factory's, in one transaction on ``db_uri``."""
    engine = create_engine(db_uri, poolclass=NullPool, hide_parameters=True)
    try:
        with engine.begin() as connection:
            config = Config()
            config.set_main_option("script_location", str(COWORK_SCRIPT_LOCATION))
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            held = f"cowork {_revisions(connection=connection, version_table='alembic_version')}"
            if connection.dialect.name == "postgresql":
                run_factory_postgres_migrations(connection)
                held += f", factory {_revisions(connection=connection, version_table=FACTORY_VERSION_TABLE)}"
    finally:
        engine.dispose()
    logger.info("The database is at its newest revisions: %s", held)


def _log_to_stderr() -> None:
    """Log as ``alembic.ini`` has the ``alembic`` command log: each revision it applies, on stderr. The two loggers
    get a handler of their own, since the import of cowork's models sets up the server's logging, which replaces the
    root's handlers and drops what is below ``LOG_LEVEL`` (``cowork.common.logger.setup_logging``)."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)-5.5s [%(name)s] %(message)s"))
    for target in (logging.getLogger("alembic"), logger):
        target.handlers = [handler]
        target.setLevel(logging.INFO)
        target.propagate = False


def main() -> None:
    _log_to_stderr()
    db_uri = get_app_settings().database.uri
    if not db_uri:
        raise SystemExit("Set DATABASE_URI to the database to migrate")
    migrate(db_uri=db_uri)


if __name__ == "__main__":
    main()
