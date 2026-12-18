"""Store the person's answer, per repository and per extra folder of a Project, to whether Claude Code agents may
work there."""

import sqlalchemy as sa
from alembic import op

revision = "c41d7e2a9b6f"
down_revision = "2692017a9f83"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_project_claude_trust",
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("target_kind", sa.String(), primary_key=True),
        sa.Column("target", sa.String(), primary_key=True),
        sa.Column("trusted", sa.Boolean(), nullable=False),
        sa.Column("answered_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_project_claude_trust")
