"""Let a coordinator's working folders belong to its project, since it works on no work item.

Each row now belongs to exactly one of a work item or a project.
"""

import sqlalchemy as sa
from alembic import op


revision = "d06c49d85b45"
down_revision = "bc5b137184e2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table(
        "factory_worktrees", recreate="always", table_kwargs={"sqlite_autoincrement": True},
    ) as batch:
        batch.alter_column("work_item_id", existing_type=sa.Integer(), nullable=True)
        batch.add_column(sa.Column("project_id", sa.String(), nullable=True))
        batch.create_check_constraint(
            "ck_factory_worktrees_owner", "(work_item_id IS NULL) <> (project_id IS NULL)",
        )


def downgrade() -> None:
    # A coordinator's rows have no work item to belong to before this revision.
    # Deleting the row of a folder still in place would leave the folder and
    # its Git worktree record with nothing that removes them. The Project's
    # own folder is never removed, so its row can go.
    if op.get_bind().exec_driver_sql(
        "SELECT 1 FROM factory_worktrees WHERE work_item_id IS NULL AND removed_at IS NULL"
        " AND kind <> 'project_folder' LIMIT 1"
    ).first():
        raise RuntimeError(
            "End each coordinator, so Cowork removes its working folders, before downgrading Factory worktrees"
        )
    op.execute("DELETE FROM factory_worktrees WHERE work_item_id IS NULL")
    with op.batch_alter_table(
        "factory_worktrees", recreate="always", table_kwargs={"sqlite_autoincrement": True},
    ) as batch:
        batch.drop_constraint("ck_factory_worktrees_owner", type_="check")
        batch.drop_column("project_id")
        batch.alter_column("work_item_id", existing_type=sa.Integer(), nullable=False)
