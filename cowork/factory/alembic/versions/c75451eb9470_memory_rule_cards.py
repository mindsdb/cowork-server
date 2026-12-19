"""Keep typed input receipts, per-turn proposals, and versioned memory decisions."""

import sqlalchemy as sa
from alembic import op

revision = "c75451eb9470"
down_revision = "c6f39bddcce9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_prompt_submissions",
        sa.Column("launch_seq", sa.Integer(), sa.ForeignKey("factory_events.seq", ondelete="CASCADE"), primary_key=True),
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("native_turn", sa.String(), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("prompt", sa.String(), nullable=False),
        sa.Column("spans", sa.JSON(), nullable=False),
    )
    op.create_index("ix_factory_prompt_native_turn", "factory_prompt_submissions", ["launch_seq", "kind", "native_turn"])
    op.create_table(
        "factory_rule_turns",
        sa.Column("turn_seq", sa.Integer(), sa.ForeignKey("factory_events.seq"), primary_key=True),
        sa.Column("ask_id", sa.String(), nullable=False, unique=True),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("launch_seq", sa.Integer(), nullable=False),
        sa.Column("items", sa.JSON(), nullable=False),
        sa.Column("undone_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "factory_dropped_rules",
        sa.Column("user_id", sa.String(), primary_key=True),
        sa.Column("text_hash", sa.String(64), primary_key=True),
    )
    op.create_table(
        "factory_memory_slot_versions",
        sa.Column("project_key", sa.String(), primary_key=True),
        sa.Column("slot", sa.String(), primary_key=True),
        sa.Column("version", sa.Integer(), primary_key=True),
        sa.Column("sha256", sa.String(), sa.ForeignKey("page_blobs.sha256"), nullable=False),
        sa.Column("base_version", sa.Integer()),
        sa.Column("actor", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("restored_from", sa.Integer()),
        sa.Column("ask_id", sa.String()),
        sa.Column("summary", sa.String()),
        sa.Column("publish_from", sa.String()),
    )
    op.create_index("ix_factory_memory_slot_versions_ask_id", "factory_memory_slot_versions", ["ask_id"])
    op.create_table(
        "factory_memory_rule_quotes",
        sa.Column("project_key", sa.String(), primary_key=True),
        sa.Column("slot", sa.String(), primary_key=True),
        sa.Column("text_hash", sa.String(), primary_key=True),
        sa.Column("version", sa.Integer(), primary_key=True),
        sa.Column("quote", sa.String()), sa.Column("turn_id", sa.String()), sa.Column("session_id", sa.String()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_memory_rule_quotes")
    op.drop_table("factory_memory_slot_versions")
    op.drop_table("factory_dropped_rules")
    op.drop_table("factory_rule_turns")
    op.drop_table("factory_prompt_submissions")
