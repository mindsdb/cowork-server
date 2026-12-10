"""Store the folders outside each Project that its agents may read and write."""

import sqlalchemy as sa
from alembic import op

revision = "af65798f277f"
down_revision = "e3005ebe55c5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_project_extra_folders",
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("folders", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_project_extra_folders")
