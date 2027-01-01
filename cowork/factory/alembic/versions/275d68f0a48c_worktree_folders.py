"""Remember the manager root of existing worktrees and the folder each Project chooses."""

from pathlib import PureWindowsPath

import sqlalchemy as sa
from alembic import op

revision = "275d68f0a48c"
down_revision = "9983229dba77"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_worktrees", sa.Column("root_path", sa.String(), nullable=True))
    op.create_table(
        "factory_project_worktree_folders",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("folder", sa.String(), nullable=False),
    )


def downgrade() -> None:
    # Both live and removed folders can be restored. An older sidecar would search only its
    # data home and discard the root it needs to take over, restore or remove a picked worktree.
    roots = op.get_bind().exec_driver_sql(
        "SELECT DISTINCT root_path FROM factory_worktrees WHERE root_path IS NOT NULL"
    ).scalars()
    if any(PureWindowsPath(root).name == "_cowork-factory" for root in roots):
        raise RuntimeError(
            "This Factory store has worktrees in a chosen folder. Keep this version or restore a backup "
            "from before those worktrees were created to use an earlier sidecar."
        )
    op.drop_table("factory_project_worktree_folders")
    op.drop_column("factory_worktrees", "root_path")
