"""Keep where each saved repository fact came from: the agent, the command and a copy of its evidence event. Keep the
facts tier each work item repository named when the work item selected it."""

import sqlalchemy as sa
from alembic import op

revision = "9137e8a10e7d"
down_revision = "3c7a9e1d5b20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_memory_sources",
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
    # A row from before this revision has no tier, so its work item reads and writes no repository facts.
    op.add_column("factory_work_item_repositories", sa.Column("tier_key", sa.String(), nullable=True))


def downgrade() -> None:
    # The code before this revision can't parse a repository's facts, so delete their outside-edit cards, the rule
    # cards that hold one and their slot versions first. The facts files stay on disk.
    op.execute(
        "DELETE FROM asks WHERE kind = 'memory_change' AND json_extract(memory_change, '$.scope') = 'repository'"
    )
    op.execute(
        "DELETE FROM asks WHERE kind = 'rule_proposal' AND EXISTS "
        "(SELECT 1 FROM json_each(asks.rules) WHERE json_extract(json_each.value, '$.scope') = 'repository')"
    )
    op.execute("DELETE FROM factory_memory_slot_versions WHERE project_key LIKE 'repo:%'")
    op.drop_table("factory_memory_sources")
    op.drop_column("factory_work_item_repositories", "tier_key")
