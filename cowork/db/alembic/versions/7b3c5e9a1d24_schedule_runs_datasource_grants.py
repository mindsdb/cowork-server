"""schedule_runs: datasource_grants and datasource_lost

A scheduled run records the database connections its turn was granted, and
the ones it had in its last run with a known set but lost since, so its
result can name them. Both NULL when the run never learned what it may use.

Revision ID: 7b3c5e9a1d24
Revises: e5283a1b2c3d
Create Date: 2026-12-15 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


# revision identifiers, used by Alembic.
revision: str = "7b3c5e9a1d24"
down_revision: Union[str, Sequence[str], None] = "e5283a1b2c3d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_COLUMNS = ("datasource_grants", "datasource_lost")


def upgrade() -> None:
    """Upgrade schema.

    Guarded: a database first built from the models (pre-Alembic desktops)
    already has them.
    """
    present = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("schedule_runs")}
    for name in _COLUMNS:
        if name not in present:
            op.add_column("schedule_runs", sa.Column(name, sa.JSON(), nullable=True))


def downgrade() -> None:
    """Downgrade schema. Scheduled runs stop naming the connections they lost."""
    # Plain drops, not batch copies: SQLite drops a column in place, so a downgrade that fails in an
    # older revision leaves no copied table behind to break the next attempt.
    present = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("schedule_runs")}
    for name in _COLUMNS:
        if name in present:
            op.drop_column("schedule_runs", name)
