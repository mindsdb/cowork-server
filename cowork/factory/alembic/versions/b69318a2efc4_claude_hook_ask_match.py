"""Keep a private correlation key on Claude hook asks."""

import sqlalchemy as sa
from alembic import op

revision = "b69318a2efc4"
down_revision = "8cb3ad074f26"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("hook_match", sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "hook_match")
