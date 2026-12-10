"""Persist Claude hook receipts and bind hosted process observations to a launch."""

import sqlalchemy as sa
from alembic import op

revision = "ad83942dbe31"
down_revision = "b1a61f009c25"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Every preexisting exit came from a desktop that omitted the sequence on this route.
    op.add_column("factory_hosted_exits", sa.Column("sequence_supplied", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.create_table(
        "factory_claude_hook_state",
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("launch_seq", sa.Integer(), nullable=False),
        sa.Column("harness_session_id", sa.String()),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("pending_end_reason", sa.String()),
        sa.Column("last_received_at", sa.DateTime(timezone=True), nullable=False),
    )
    for table, key in (("factory_hosted_tabs", "tab_id"), ("factory_hosted_exits", "session_id")):
        op.add_column(table, sa.Column("launch_seq", sa.Integer()))
        # A legacy receipt for a relaunched session has no proven generation.
        op.execute(f"""
            UPDATE {table} SET launch_seq = (
                SELECT MIN(seq) FROM factory_events
                WHERE session_id = {table}.{key} AND kind = 'session.launching' AND source = 'launcher'
                HAVING COUNT(*) = 1
            )
        """)


def downgrade() -> None:
    op.drop_column("factory_hosted_exits", "sequence_supplied")
    op.drop_column("factory_hosted_exits", "launch_seq")
    op.drop_column("factory_hosted_tabs", "launch_seq")
    op.drop_table("factory_claude_hook_state")
