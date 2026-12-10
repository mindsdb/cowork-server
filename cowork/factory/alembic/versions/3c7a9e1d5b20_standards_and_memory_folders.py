"""Record where a standard's version came from, and keep Claude Code's memory folder per owner and project."""

import sqlalchemy as sa
from alembic import op

revision = "3c7a9e1d5b20"
down_revision = "9983229dba77"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_memory_slot_versions", sa.Column("source_name", sa.String(), nullable=True))
    op.create_table(
        "factory_memory_folders",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("project_key", sa.String(), primary_key=True),
        sa.Column("path", sa.String(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_memory_folders")
    op.drop_column("factory_memory_slot_versions", "source_name")
