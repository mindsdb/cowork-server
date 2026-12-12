"""Keep where each saved repository fact came from: the agent, the command and a copy of its evidence event."""

import sqlalchemy as sa
from alembic import op

revision = "9137e8a10e7d"
down_revision = "b4e7d2a91c06"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_memory_repository_facts",
        sa.Column("project_key", sa.String(), primary_key=True),
        sa.Column("text_hash", sa.String(), primary_key=True),
        sa.Column("saved_by", sa.String(), nullable=False),
        sa.Column("agent", sa.String()),
        sa.Column("work_item_id", sa.String()),
        sa.Column("session_id", sa.String()),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("command", sa.String()),
        sa.Column("tool_use_id", sa.String()),
        sa.Column("source", sa.String()),
        sa.Column("evidence", sa.JSON()),
    )


def downgrade() -> None:
    op.drop_table("factory_memory_repository_facts")
