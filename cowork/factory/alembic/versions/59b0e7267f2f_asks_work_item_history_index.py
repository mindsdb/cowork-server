"""Index the asks by work item and agent, so a work item's History reads its own asks and its agents' asks
without reading every ask."""

from alembic import op

revision = "59b0e7267f2f"
down_revision = "3c7a9e1d5b20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_asks_work_item_history", "asks", ["work_item_id", "session_id", "opened_seq"])


def downgrade() -> None:
    op.drop_index("ix_asks_work_item_history", table_name="asks")
