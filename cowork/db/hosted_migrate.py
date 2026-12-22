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
``alembic upgrade head`` does.

    python -m cowork.db.hosted_migrate
"""

from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.postgres_lineage import run_factory_postgres_migrations

COWORK_SCRIPT_LOCATION = Path(__file__).resolve().parent / "alembic"


def migrate(*, db_uri: str) -> None:
    """Upgrade cowork's lineage, then on PostgreSQL the Factory's, in one transaction on ``db_uri``."""
    engine = create_engine(db_uri, poolclass=NullPool, hide_parameters=True)
    try:
        with engine.begin() as connection:
            config = Config()
            config.set_main_option("script_location", str(COWORK_SCRIPT_LOCATION))
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            if connection.dialect.name == "postgresql":
                run_factory_postgres_migrations(connection)
    finally:
        engine.dispose()


def main() -> None:
    db_uri = get_app_settings().database.uri
    if not db_uri:
        raise SystemExit("Set DATABASE_URI to the database to migrate")
    migrate(db_uri=db_uri)


if __name__ == "__main__":
    main()
