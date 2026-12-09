"""Keeps the factory's tables out of the app's Alembic autogenerate.

The app's models don't hold the factory's tables, so the app's
``alembic revision --autogenerate``, run against a database that a start has
brought to both heads, would propose to drop every factory table and
``alembic_version_factory``. The app's ``cowork/db/alembic/env.py`` passes
``skip_factory_tables`` as its ``include_name`` on the command line's path.
"""

from cowork.factory.lineage import FACTORY_VERSION_TABLE
from cowork.factory.models import FACTORY_METADATA


def skip_factory_tables(name: str | None, type_: str, parent_names) -> bool:
    """Alembic's ``include_name`` hook: False for a factory table and the
    factory lineage's version table, True for everything else. A factory
    table counts once its model is imported with ``cowork.factory.models``."""
    if type_ != "table":
        return True
    return name != FACTORY_VERSION_TABLE and name not in FACTORY_METADATA.tables
