"""add channel_bindings.instructions

Per-chat operator instructions (persona, tone, scope) appended to the
channel-mode system prompt for turns served through that binding.

Revision ID: e8b3c5d7a9f1
Revises: d5f3a8c1e6b2
Create Date: 2026-07-08 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from cowork.db.model_built_store import to_add


# revision identifiers, used by Alembic.
revision: str = "e8b3c5d7a9f1"
down_revision: Union[str, Sequence[str], None] = "d5f3a8c1e6b2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _columns(table: str) -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    """Upgrade schema."""
    # A database first built from the models already has it (to_add).
    if to_add(present="instructions" in _columns("channel_bindings")):
        op.add_column("channel_bindings", sa.Column("instructions", sa.Text(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("channel_bindings", "instructions")
