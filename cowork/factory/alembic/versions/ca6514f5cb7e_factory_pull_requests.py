"""Persist branch worktree confirmations and observed GitHub PR state."""

import sqlalchemy as sa
from alembic import op

revision = "ca6514f5cb7e"
down_revision = "fb4bf7e75675"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_session_records", sa.Column("confirmed_worktrees", sa.JSON()))
    op.create_index("ix_factory_work_item_repositories_repo", "factory_work_item_repositories",
                    [sa.text("repo COLLATE NOCASE")])
    op.create_table(
        "factory_pull_requests",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("origin", sa.String(), primary_key=True),
        sa.Column("repo", sa.String(collation="NOCASE"), primary_key=True),
        sa.Column("number", sa.Integer(), primary_key=True),
        sa.Column("work_item_id", sa.Integer(), sa.ForeignKey("factory_work_items.id", ondelete="CASCADE"), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("superseded_by", sa.JSON()),
        sa.Column("opened_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("merged_at", sa.DateTime(timezone=True)),
        sa.Column("closed_at", sa.DateTime(timezone=True)),
        sa.Column("head_sha", sa.String(), nullable=False),
        sa.Column("ci", sa.String()),
        sa.Column("ci_updated_at", sa.DateTime(timezone=True)),
        sa.Column("failing_checks", sa.JSON(), nullable=False),
    )
    op.create_index("ix_factory_pull_requests_item", "factory_pull_requests", ["work_item_id"])


def downgrade() -> None:
    op.drop_table("factory_pull_requests")
    op.drop_index("ix_factory_work_item_repositories_repo", table_name="factory_work_item_repositories")
    op.drop_column("factory_session_records", "confirmed_worktrees")
