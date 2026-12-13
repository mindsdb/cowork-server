"""Index a work item's asks by their opening, so its History pages through them without reading every ask."""

from alembic import op

revision = "59b0e7267f2f"
down_revision = "3c7a9e1d5b20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_asks_work_item_history", "asks", ["work_item_id", "opened_seq"])


def downgrade() -> None:
    op.drop_index("ix_asks_work_item_history", table_name="asks")
