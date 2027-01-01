"""Preserve allowlisted telemetry until its turn opens and retain managed switches."""

import sqlalchemy as sa
from alembic import op

revision = "8cb3ad074f26"
down_revision = "e76ffd10777c"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_factory_event_prompt_opener", "factory_events", ["session_id", "prompt_id", "seq"],
        sqlite_where=sa.text("kind = 'turn.started' AND source = 'hook' AND prompt_id IS NOT NULL"),
    )
    op.create_table(
        "factory_pending_claude_observations",
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("launch_seq", sa.Integer(), primary_key=True),
        sa.Column("digest", sa.String(64), primary_key=True),
        sa.Column("prompt_id", sa.String()),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observation", sa.JSON(), nullable=False),
    )
    for suffix, column in (("prompt", "prompt_id"), ("time", "at")):
        op.create_index(f"ix_factory_claude_pending_{suffix}", "factory_pending_claude_observations", ["session_id", column])
    op.create_table(
        "factory_claude_managed_settings",
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("launch_seq", sa.Integer(), primary_key=True),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("settings", sa.JSON(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_claude_managed_settings")
    op.drop_table("factory_pending_claude_observations")
    op.drop_index("ix_factory_event_prompt_opener", table_name="factory_events")
