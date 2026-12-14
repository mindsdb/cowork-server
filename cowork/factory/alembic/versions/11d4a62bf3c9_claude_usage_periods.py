"""Preserve separate usage totals for each paying identity and records lifetime."""

import sqlalchemy as sa
from alembic import op

revision = "11d4a62bf3c9"
down_revision = ("c6835d42ea91", "f17cfa212d09")
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_mindshub_reads", sa.Column("claude_usage_id", sa.String(), nullable=True))
    op.create_table(
        "factory_claude_usage_periods",
        sa.Column("gateway_id", sa.String(), primary_key=True),
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("account", sa.String(), nullable=False),
        sa.Column("org", sa.String(), nullable=False),
        sa.Column("origin", sa.String(), nullable=False),
        sa.Column("key_digest", sa.String(), nullable=True),
        sa.Column("legacy_digest", sa.Boolean(), nullable=False),
        sa.Column("needs_read", sa.Boolean(), nullable=False),
        sa.Column("covered", sa.Boolean(), nullable=False),
        sa.Column("exhausted_seq", sa.Integer(), nullable=True),
        sa.Column("usd_micros", sa.Integer(), nullable=True),
        sa.Column("unpriced_requests", sa.Integer(), nullable=True),
        sa.Column("truncated", sa.Boolean(), nullable=True),
    )
    op.create_index("ix_factory_claude_usage_periods_session_id", "factory_claude_usage_periods", ["session_id"])
    op.execute("""
        INSERT INTO factory_claude_usage_periods
            (gateway_id, session_id, account, org, origin, key_digest, legacy_digest, needs_read, covered,
             usd_micros, unpriced_requests, truncated)
        SELECT r.session_id, r.session_id, r.claude_proxy_account, r.claude_proxy_org, r.claude_proxy_origin,
               r.claude_proxy_key_digest, r.claude_proxy_key_digest IS NOT NULL,
               r.due_at IS NOT NULL OR r.read_activity_at IS NOT s.last_activity_at OR t.mindshub_unpriced_requests IS NULL,
               r.due_at IS NULL AND r.read_activity_at IS s.last_activity_at AND t.mindshub_unpriced_requests IS NOT NULL,
               t.usd_mindshub_total, t.mindshub_unpriced_requests, t.mindshub_truncated
        FROM factory_mindshub_reads r JOIN factory_session_records s ON s.session_id = r.session_id
        LEFT JOIN factory_run_rollups t ON t.session_id = r.session_id
        WHERE r.claude_proxy_account IS NOT NULL AND r.claude_proxy_org IS NOT NULL AND r.claude_proxy_origin IS NOT NULL
    """)
    op.execute("""
        UPDATE factory_mindshub_reads SET claude_usage_id = session_id
        WHERE session_id IN (SELECT session_id FROM factory_claude_usage_periods)
    """)
    # A pre-upgrade visit after a records delete used the same lifetime ID as the
    # deleted visits. The gateway cannot separate those charges. Keep an unreadable
    # coverage gap and make the next request use a fresh ID.
    op.execute("""
        UPDATE factory_claude_usage_periods SET needs_read = 0, covered = 0,
               usd_micros = NULL, unpriced_requests = NULL, truncated = NULL
        WHERE session_id IN (SELECT session_id FROM factory_session_rows
              WHERE json_extract(projection, '$.reseeded_launch_seq') IS NOT NULL
                 OR json_extract(projection, '$.records_deleted') = 1)
    """)
    op.execute("""
        UPDATE factory_run_rollups SET usd_mindshub_total = NULL, mindshub_unpriced_requests = NULL,
               mindshub_truncated = 0
        WHERE session_id IN (SELECT session_id FROM factory_claude_usage_periods WHERE NOT needs_read AND NOT covered)
    """)
    op.execute("""
        UPDATE factory_work_item_rollups SET cost_line = NULL WHERE work_item_id IN (
            SELECT work_item_id FROM factory_run_rollups WHERE session_id IN (
                SELECT session_id FROM factory_claude_usage_periods WHERE NOT needs_read AND NOT covered))
    """)
    op.execute("""
        UPDATE factory_mindshub_reads SET claude_usage_id = lower(hex(randomblob(16))), claude_proxy_launch_seq = NULL
        WHERE EXISTS (
            SELECT 1 FROM factory_session_rows s JOIN factory_session_records r ON r.session_id = s.session_id
            WHERE s.session_id = factory_mindshub_reads.session_id AND r.agent = 'claude_code'
              AND (json_extract(s.projection, '$.reseeded_launch_seq') IS NOT NULL
                   OR json_extract(s.projection, '$.records_deleted') = 1))
    """)


def downgrade() -> None:
    # The older binary selects usage by Factory session ID alone. Running it on a
    # rotated ID could re-import deleted spend or silently lose another payer.
    if op.get_bind().execute(sa.text("""
        SELECT 1 FROM factory_mindshub_reads WHERE claude_usage_id <> session_id
        UNION ALL SELECT 1 FROM factory_claude_usage_periods WHERE gateway_id <> session_id LIMIT 1
    """)).first():
        raise RuntimeError("This store contains separated Claude usage periods. Rollback requires a compatible backup.")
    op.drop_table("factory_claude_usage_periods")
    op.drop_column("factory_mindshub_reads", "claude_usage_id")
