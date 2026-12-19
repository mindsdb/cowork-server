"""Remember observed Claude tool reports even when no ask was open."""

import sqlalchemy as sa
from alembic import op

revision = "d4b9c781f6a2"
down_revision = "b69318a2efc4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_claude_hook_receipts",
        sa.Column("launch_seq", sa.Integer(), sa.ForeignKey("factory_events.seq", ondelete="CASCADE"), primary_key=True),
        sa.Column("conversation", sa.String(64), primary_key=True),
        sa.Column("kind", sa.String(16), primary_key=True),
        sa.Column("source_id", sa.String(64), primary_key=True),
    )
    op.execute("""
        INSERT INTO factory_claude_hook_receipts (launch_seq, conversation, kind, source_id)
        SELECT DISTINCT json_extract(hook_match, '$.launch'), json_extract(hook_match, '$.conversation'),
               'tool', json_extract(hook_match, '$.reported_tool_id')
        FROM asks JOIN factory_events ON factory_events.seq = json_extract(hook_match, '$.launch')
        WHERE json_extract(hook_match, '$.reported_tool_id') IS NOT NULL
          AND json_extract(hook_match, '$.conversation') IS NOT NULL
          AND json_extract(hook_match, '$.launch') IS NOT NULL
    """)


def downgrade() -> None:
    op.drop_table("factory_claude_hook_receipts")
