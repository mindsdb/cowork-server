"""Record a Factory ask and its answer on the factory lineage.

Revision ID: a3f69bc21480
Revises: 5de9f63b8021
"""

from alembic import op
import sqlalchemy as sa

revision = "a3f69bc21480"
down_revision = "5de9f63b8021"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "asks",
        sa.Column("ask_id", sa.String(), primary_key=True),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=False),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("session_id", sa.String()),
        sa.Column("work_item_id", sa.String()),
        sa.Column("harness", sa.String()),
        sa.Column("summary", sa.String(), nullable=False),
        sa.Column("grant", sa.JSON()),
        sa.Column("questions", sa.JSON(), nullable=False),
        sa.Column("plan", sa.String()),
        sa.Column("parts", sa.JSON(), nullable=False),
        sa.Column("draft_message", sa.String()),
        sa.Column("secret", sa.Boolean(), nullable=False),
        sa.Column("rules", sa.JSON(), nullable=False),
        sa.Column("messages_unchecked", sa.Boolean(), nullable=False),
        sa.Column("memory_change", sa.JSON()),
        sa.Column("proposal", sa.JSON()),
        sa.Column("changes", sa.JSON(), nullable=False),
        sa.Column("files", sa.JSON(), nullable=False),
        sa.Column("answerable_in", sa.JSON(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("opened_at", sa.DateTime(), nullable=False),
        sa.Column("expires_at", sa.DateTime()),
        sa.Column("expiry_effect", sa.String()),
        sa.Column("sent_at", sa.DateTime()),
        sa.Column("answered_at", sa.DateTime()),
        sa.Column("answered_in", sa.String()),
        sa.Column("decision", sa.String()),
        sa.Column("memory_level", sa.String()),
        sa.Column("answer_chars", sa.Integer()),
        sa.Column("answer_text", sa.String()),
        sa.Column("page_id", sa.String()),
        sa.Column("line", sa.Integer()),
        sa.Column("item_key", sa.String()),
        sa.Column("waited_seconds", sa.Float()),
        sa.Column("conversation_id", sa.String()),
        sa.Column("question_id", sa.String()),
        sa.Column("refused_at", sa.DateTime()),
        sa.CheckConstraint(
            "answer_text IS NULL OR (kind = 'question' AND page_id IS NOT NULL "
            "AND item_key IS NOT NULL AND NOT secret)", name="ck_asks_library_answer",
        ),
    )
    op.create_index("ix_asks_queue", "asks", ["state", "session_id", "opened_at", "ask_id"])
    op.create_index(
        "ix_factory_events_recent_asks", "factory_events", ["received_at", "session_id"],
        sqlite_where=sa.text("kind = 'ask.opened'"),
    )


def downgrade() -> None:
    op.drop_index("ix_factory_events_recent_asks", table_name="factory_events")
    op.drop_table("asks")
