"""add message origin

Where a user message came from when it wasn't typed: "voice" for a request a
voice call handed to the agent (ENG-5766). Nullable, so every existing row
reads as typed.

Revision ID: e5766c0a1b2d
Revises: e5283a1b2c3d
Create Date: 2026-12-17 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "e5766c0a1b2d"
down_revision: Union[str, Sequence[str], None] = "e5283a1b2c3d"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _has_column(table_name: str, column_name: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    return column_name in {column["name"] for column in inspector.get_columns(table_name)}


def upgrade() -> None:
    """Upgrade schema."""
    if not _has_column("messages", "origin"):
        op.add_column("messages", sa.Column("origin", sa.String(length=16), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    # Plain drop_column, not batch_alter_table: batch mode rebuilds the table
    # on SQLite through _alembic_tmp_messages, and a downgrade that fails
    # further down the chain leaves that table behind, so the next attempt
    # fails on it. SQLite has dropped columns itself since 3.35, Postgres always.
    if _has_column("messages", "origin"):
        op.drop_column("messages", "origin")
