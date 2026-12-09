"""Store a Project's Linear team beside its existing connection settings."""

import sqlalchemy as sa
from alembic import op

revision = "27b8942fa371"
down_revision = "c619e0527a74"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_project_linear_teams",
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("connection_name", sa.String(512), nullable=False),
        sa.Column("team_key", sa.String(64), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_project_linear_teams")
