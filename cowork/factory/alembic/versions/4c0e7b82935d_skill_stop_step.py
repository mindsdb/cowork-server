"""Bind a skill stop's ask to the step reported by its agent."""

import sqlalchemy as sa
from alembic import op

revision = "4c0e7b82935d"
down_revision = "c31b48d256a9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("skill_step_id", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "skill_step_id")
