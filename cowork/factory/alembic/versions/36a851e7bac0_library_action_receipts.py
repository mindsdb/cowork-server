"""Keep the results of Library actions and index waiting pages by their due time."""

import sqlalchemy as sa
from alembic import op

revision = "36a851e7bac0"
down_revision = "9c3e5f1a2b7d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("library_pages", sa.Column("reminder_action_id", sa.String()))
    op.create_index(
        "ix_library_reminder_due", "library_pages", [sa.text("json_extract(remind_later, '$.until')")],
        sqlite_where=sa.text("remind_later IS NOT NULL AND trashed_at IS NULL"),
    )
    op.create_table(
        "library_action_receipts",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("request_id", sa.String(), primary_key=True),
        sa.Column("project_id", sa.String(), nullable=False),
        sa.Column("action", sa.String(), nullable=False),
        sa.Column("fingerprint", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("changes", sa.JSON(), nullable=False),
        sa.Column("undone_page_ids", sa.JSON(none_as_null=True)),
    )
    op.create_index("ix_library_action_created", "library_action_receipts", ["created_at"])


def downgrade() -> None:
    # Earlier readers accept only null for a page's reminder.
    op.execute("UPDATE library_pages SET remind_later = NULL WHERE remind_later IS NOT NULL")
    op.drop_table("library_action_receipts")
    op.drop_index("ix_library_reminder_due", table_name="library_pages")
    op.drop_column("library_pages", "reminder_action_id")
