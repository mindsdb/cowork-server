"""Store whether each Project's agents may read its pages and each other's notes and findings."""

import sqlalchemy as sa
from alembic import op

revision = "e7c4b1a95d32"
down_revision = "678c9dfa935a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_project_shared_contexts",
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("enabled", sa.Boolean(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_project_shared_contexts")
