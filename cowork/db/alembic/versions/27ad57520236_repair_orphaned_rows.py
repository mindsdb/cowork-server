"""Repair the rows whose foreign key names a missing parent, on SQLite

A SQLite database whose connections left foreign keys off can hold rows that
point at a parent row that no longer exists: a delete that skipped a child
table left the child behind. The app's connections enforce foreign keys
(cowork.db.connection_rules.APP_RULES), so this revision repairs those rows
first (cowork.db.foreign_keys.repair_orphans): a row whose key is ON DELETE
CASCADE or NOT NULL is deleted, and any other loses the dangling link to NULL.
It runs with foreign keys off, as every migration on SQLite does
(cowork.db.migrations), and changes no row of a database that holds none.

PostgreSQL has enforced its foreign keys all along, so it holds no such row
and the revision does nothing there.

Revision ID: 27ad57520236
Revises: 520cc442e726
Create Date: 2026-12-02 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op

from cowork.db.foreign_keys import repair_orphans


# revision identifiers, used by Alembic.
revision: str = "27ad57520236"
down_revision: Union[str, Sequence[str], None] = "520cc442e726"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    connection = op.get_bind()
    if connection.dialect.name != "sqlite":
        return
    repair_orphans(connection)


def downgrade() -> None:
    """Nothing to undo: a deleted orphan and a cleared link pointed at a row
    that no longer exists."""
