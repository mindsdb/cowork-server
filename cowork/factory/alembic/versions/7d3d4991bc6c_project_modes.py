"""Store the Mode the Start box last picked in each Project, which the Project's next work item starts in."""

import sqlalchemy as sa
from alembic import op

revision = "7d3d4991bc6c"
down_revision = "2692017a9f83"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_project_modes",
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("mode", sa.String(), nullable=False),
        sa.CheckConstraint("mode IN ('manual', 'auto')", name="ck_factory_project_mode"),
    )


def downgrade() -> None:
    op.drop_table("factory_project_modes")
