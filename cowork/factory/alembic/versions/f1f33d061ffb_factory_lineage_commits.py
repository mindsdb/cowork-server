"""factory lineage base: factory_lineage_commits

The factory lineage's first revision. It creates the one bookkeeping table:
one row per start that moved either lineage, with the checkout's commit and
both heads. A build that finds a factory revision it doesn't ship names the
newest row's commit in its refusal.

Revision ID: f1f33d061ffb
Revises:
Create Date: 2026-11-30 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "f1f33d061ffb"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "factory_lineage_commits",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("commit", sa.String(length=64), nullable=False),
        sa.Column("public_head", sa.String(length=255), nullable=False),
        sa.Column("factory_head", sa.String(length=255), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("factory_lineage_commits")
