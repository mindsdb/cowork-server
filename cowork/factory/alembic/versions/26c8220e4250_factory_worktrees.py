"""Record each session's working folders, so a removed worktree can come back where it was.

Each row also records when its ``.worktreeinclude`` copy and setup finished and
what setup answered, so a later call prepares a folder that never finished.
"""

import sqlalchemy as sa
from alembic import op

revision = "26c8220e4250"
down_revision = "b54d2631af82"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_worktrees",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("public_id", sa.String(), unique=True),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column(
            "work_item_id", sa.Integer(), sa.ForeignKey("factory_work_items.id", ondelete="CASCADE"), nullable=False,
        ),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("resource_id", sa.String()),
        sa.Column("source_path", sa.String()),
        sa.Column("path", sa.String(), nullable=False),
        sa.Column("commit", sa.String()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("removed_at", sa.DateTime(timezone=True)),
        sa.Column("prepared_at", sa.DateTime(timezone=True)),
        sa.Column("setup", sa.Text()),
        sa.UniqueConstraint("session_id", "position"),
        sqlite_autoincrement=True,
    )
    op.create_index("ix_factory_worktrees_work_item_id", "factory_worktrees", ["work_item_id"])


def downgrade() -> None:
    op.drop_index("ix_factory_worktrees_work_item_id", table_name="factory_worktrees")
    op.drop_table("factory_worktrees")
