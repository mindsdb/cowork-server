"""Record a next-agent ask's go and its launch, and each hosted agent's tab.

Revision ID: e149ee570c33
Revises: 863f40b5d671
"""

import sqlalchemy as sa
from alembic import op

revision = "e149ee570c33"
down_revision = "863f40b5d671"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("go_pick", sa.JSON(none_as_null=True)))
    op.add_column("asks", sa.Column("go_start_line", sa.Text()))
    op.add_column("asks", sa.Column("go_by", sa.String()))
    op.add_column("asks", sa.Column("go_recorded_at", sa.DateTime()))
    op.add_column("asks", sa.Column("go_used_at", sa.DateTime()))
    op.add_column("asks", sa.Column("launch_session_id", sa.String()))
    op.create_index(
        "ux_asks_launch_session", "asks", ["launch_session_id"], unique=True,
        sqlite_where=sa.text("launch_session_id IS NOT NULL"),
    )
    op.create_table(
        "factory_hosted_tabs",
        sa.Column("tab_id", sa.String(), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=False),
        sa.Column("harness_session_id", sa.String()),
        sa.Column("pid", sa.Integer()),
        sa.Column("harness", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("flow_agent", sa.String(), nullable=False),
        sa.Column("work_item_id", sa.String()),
        sa.Column("cwd", sa.String(), nullable=False),
        sa.Column("worktree", sa.String()),
        sa.Column("extra_dirs", sa.JSON(), nullable=False),
        sa.Column("launch_mode", sa.String(), nullable=False),
        sa.Column("ultracode", sa.Boolean(), nullable=False),
        sa.Column("resume_effort", sa.String()),
        sa.Column("permission_mode", sa.String()),
        sa.Column("permission_pick", sa.String()),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("opened_at", sa.DateTime(), nullable=False),
        sa.Column("tab_open", sa.Boolean(), nullable=False),
        sa.Column("closed_at", sa.DateTime()),
    )


def downgrade() -> None:
    op.drop_table("factory_hosted_tabs")
    op.drop_index("ux_asks_launch_session", table_name="asks")
    for column in ("launch_session_id", "go_used_at", "go_recorded_at", "go_by", "go_start_line", "go_pick"):
        op.drop_column("asks", column)
