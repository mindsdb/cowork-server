"""Record the cloud volume of each work item's branch and the agent that has it."""

import sqlalchemy as sa
from alembic import op

revision = "feac0d64feaf"
down_revision = "af9e55528a2d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_branch_volumes",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=False),
        sa.Column("work_item_id", sa.String(), nullable=False),
        sa.Column("branch", sa.String(), nullable=False),
        sa.Column("generation", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("first_started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("zone", sa.String(), nullable=True),
        sa.Column("holder_agent_id", sa.String(), nullable=True),
        sa.Column("holder_organization_id", sa.String(), nullable=True),
        sa.Column("holder_user_id", sa.String(), nullable=True),
        sa.Column("holder_project_id", sa.String(), nullable=True),
        sa.Column("incoming_agent_id", sa.String(), nullable=True),
        sa.Column("incoming_organization_id", sa.String(), nullable=True),
        sa.Column("incoming_user_id", sa.String(), nullable=True),
        sa.Column("incoming_project_id", sa.String(), nullable=True),
        sa.Column("handoff_phase", sa.String(), nullable=True),
        sa.Column("handoff_started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("delete_after", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("work_item_id", "branch", "generation"),
        sa.CheckConstraint("state IN ('kept', 'deleting', 'deleted')", name="ck_factory_branch_volume_state"),
        sa.CheckConstraint(
            "(handoff_phase IS NULL AND handoff_started_at IS NULL) OR "
            "(handoff_phase IS NOT NULL AND handoff_phase IN ('stopping', 'starting') AND handoff_started_at IS NOT NULL)",
            name="ck_factory_branch_volume_handoff",
        ),
    )
    op.create_index(
        "ux_factory_branch_volumes_kept", "factory_branch_volumes", ["work_item_id", "branch"], unique=True,
        sqlite_where=sa.text("state = 'kept'"),
    )


def downgrade() -> None:
    op.drop_table("factory_branch_volumes")
