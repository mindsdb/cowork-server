"""Keep local worktree consent and grouped Undo across restarts."""

import sqlalchemy as sa
from alembic import op

revision = "6b35af0c1ed8"
down_revision = "3c7a9e1d5b20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_work_items", sa.Column("merge_check_due", sa.Boolean(), nullable=False, server_default="0"))
    op.add_column("factory_work_items", sa.Column("pending_close", sa.String()))
    op.add_column("factory_work_items", sa.Column("cleanup_consent", sa.JSON(none_as_null=True)))
    op.add_column("factory_work_items", sa.Column("lifecycle_receipt", sa.JSON(none_as_null=True)))
    op.add_column("factory_work_items", sa.Column("dropped_from", sa.String()))
    op.add_column("factory_work_items", sa.Column("undo_token", sa.String()))
    op.create_index(
        "ix_factory_work_items_pending_lifecycle", "factory_work_items", ["owner_user_id"],
        sqlite_where=sa.text("merge_check_due IS 1 OR (cleanup_consent IS NOT NULL AND pending_close IS NULL)"),
    )
    op.create_index("ix_factory_work_items_undo_token", "factory_work_items", ["undo_token"])
    for table in ("factory_work_item_repositories", "factory_branch_worktrees"):
        op.add_column(table, sa.Column("branch_retired_at", sa.DateTime()))
    op.add_column("factory_work_item_repositories", sa.Column("branch_checkout", sa.String()))
    op.add_column("factory_session_records", sa.Column("finished_at", sa.DateTime()))
    # Earlier versions recorded the PR outcome but had no close/reopen action.
    # Give already-merged open items the same guarded check as a new merge.
    op.execute("""
        UPDATE factory_work_items SET merge_check_due = 1
        WHERE state = 'in_progress' AND item_type = 'work_item'
          AND id IN (SELECT work_item_id FROM factory_work_item_rollups WHERE outcome = 'merged')
    """)
    op.execute("""
        UPDATE factory_session_records
        SET finished_at = (
            SELECT r.finished_at FROM factory_work_item_rollups AS r
            WHERE r.work_item_id = factory_session_records.work_item_id
        )
        WHERE outcome = 'merged'
    """)


def downgrade() -> None:
    op.drop_column("factory_work_item_repositories", "branch_checkout")
    for table in ("factory_work_item_repositories", "factory_branch_worktrees"):
        op.drop_column(table, "branch_retired_at")
    op.drop_column("factory_session_records", "finished_at")
    op.drop_index("ix_factory_work_items_pending_lifecycle", table_name="factory_work_items")
    op.drop_index("ix_factory_work_items_undo_token", table_name="factory_work_items")
    for name in ("undo_token", "dropped_from", "lifecycle_receipt", "cleanup_consent", "pending_close", "merge_check_due"):
        op.drop_column("factory_work_items", name)
