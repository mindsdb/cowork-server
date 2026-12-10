"""Keep a work item's branch worktrees and each session's confirmed holdings."""

import sqlalchemy as sa
from alembic import op

revision = "b3a911077a01"
down_revision = "2b89218899b9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_branch_worktrees",
        sa.Column("worktree_id", sa.Integer(), sa.ForeignKey("factory_worktrees.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("work_item_id", sa.Integer(), sa.ForeignKey("factory_work_items.id", ondelete="CASCADE"), nullable=False),
        sa.Column("resource_id", sa.String(), nullable=False),
        sa.Column("branch", sa.String(), nullable=False),
        sa.Column("holder_session_id", sa.String()),
        sa.UniqueConstraint("work_item_id", "resource_id", "branch"),
    )
    op.create_table(
        "factory_branch_leases",
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("worktree_id", sa.Integer(), sa.ForeignKey("factory_branch_worktrees.worktree_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("ask_id", sa.String(), nullable=False),
        sa.Column("opened_seq", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("acquired_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("confirmed", sa.Boolean(), nullable=False),
    )


def downgrade() -> None:
    # Older builds remove every folder a session holds at exit. A downgrade
    # cannot silently give them a live shared folder to delete.
    if op.get_bind().scalar(sa.text("SELECT count(*) FROM factory_branch_worktrees b JOIN factory_worktrees w ON w.id=b.worktree_id WHERE w.removed_at IS NULL")):
        raise RuntimeError("Remove the Factory branch worktrees before downgrading")
    op.drop_table("factory_branch_leases")
    op.drop_table("factory_branch_worktrees")
