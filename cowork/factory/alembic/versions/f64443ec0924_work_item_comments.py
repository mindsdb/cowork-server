"""Keep the comments the person leaves on a work item, which go with the work item when it is deleted."""

import sqlalchemy as sa
from alembic import op

revision = "f64443ec0924"
down_revision = "bdc97d44705d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_work_item_comments",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column(
            "work_item_id", sa.String(), sa.ForeignKey("factory_work_items.id", ondelete="CASCADE"), nullable=False,
        ),
        sa.Column("body", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("length(body) BETWEEN 1 AND 10000", name="ck_factory_work_item_comment_body"),
    )
    op.create_index(
        "ix_factory_work_item_comments_item", "factory_work_item_comments",
        ["work_item_id", "owner_user_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_factory_work_item_comments_item", table_name="factory_work_item_comments")
    op.drop_table("factory_work_item_comments")
