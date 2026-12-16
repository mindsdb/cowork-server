"""Keep the project coordinator's newest suggestion for each work item or to-do, which goes with the work item when it
is deleted."""

import sqlalchemy as sa
from alembic import op

revision = "6f5d8a86da0c"
down_revision = "56c8dfc6713b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_coordinator_suggestions",
        sa.Column(
            "work_item_id", sa.String(), sa.ForeignKey("factory_work_items.id", ondelete="CASCADE"), primary_key=True,
        ),
        sa.Column("work_kind", sa.String(), nullable=True),
        sa.Column("model", sa.String(), nullable=True),
        sa.Column("depth", sa.String(), nullable=True),
        sa.Column("reason", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("stored_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "depth IS NULL OR depth IN ('lean', 'thorough')", name="ck_factory_coordinator_suggestion_depth",
        ),
    )


def downgrade() -> None:
    op.drop_table("factory_coordinator_suggestions")
