"""Keep each user's read state for each Inbox entry: whether it is New, and its line."""

import sqlalchemy as sa
from alembic import op

revision = "b4e1d7c2a9f0"
down_revision = "a6e9c78b1510"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_inbox_read_state",
        sa.Column("user_id", sa.String(), primary_key=True),
        sa.Column(
            "entry_key", sa.String(), sa.ForeignKey("factory_work_items.id", ondelete="CASCADE"), primary_key=True,
        ),
        sa.Column("last_read_seq", sa.Integer(), nullable=False),
        sa.Column("marked_seq", sa.Integer(), nullable=False),
        sa.Column("unread_reason", sa.String(), nullable=True),
        sa.Column("unread_params", sa.JSON(none_as_null=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("factory_inbox_read_state")
