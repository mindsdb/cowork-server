"""Remember desktop main's notification cursor in the active store."""

import sqlalchemy as sa
from alembic import op

revision = "f98a265c3d14"
down_revision = "b7f2c8104d96"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_notifier_cursor",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("epoch", sa.BigInteger(), nullable=False),
        sa.Column("last_notified_seq", sa.Integer(), nullable=False),
        sa.CheckConstraint("id = 1", name="ck_factory_notifier_cursor_one_row"),
    )


def downgrade() -> None:
    op.drop_table("factory_notifier_cursor")
