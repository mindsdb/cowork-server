"""Reconcile delayed Claude measurements and keep tool replay keys private."""

import sqlalchemy as sa
from alembic import op

from cowork.factory.alembic.claude_pending_privacy import downgrade_pending_claude_observations, redact_pending_claude_agents
from cowork.factory.alembic.claude_tool_backfill import reconcile_tool_counts

revision = "5d8c21a073bf"
down_revision = "d46ae7f16144"
branch_labels = None
depends_on = None


def _turn_view(*, corrected: bool) -> None:
    working = "coalesce(max(0, c.working), f.working_seconds)" if corrected else "f.working_seconds"
    idle = "coalesce(max(0, c.idle), f.idle_gap_seconds)" if corrected else "f.idle_gap_seconds"
    join = """LEFT JOIN factory_turn_clocks c ON c.session_id=f.session_id
              AND c.turn_index=f.turn_index AND c.ended_at=f.ended_at""" if corrected else ""
    op.execute("DROP VIEW factory_turn_records")
    op.execute(f"""
        CREATE VIEW factory_turn_records AS SELECT f.session_id, f.harness_session_id, f.conversation_index,
          f.turn_index, f.schema_version, f.opened_by, f.began_at, f.ended_at, {working} AS working_seconds,
          f.waiting_on_person_seconds, {idle} AS idle_gap_seconds, f.interrupted, f.source,
          (f.complete AND NOT EXISTS (SELECT 1 FROM factory_measurement_gaps g WHERE g.session_id=f.session_id
              AND g.began_at <= f.ended_at AND g.ended_at >= f.began_at)) AS complete, f.compactions
        FROM factory_turn_record_facts f {join}
    """)


def upgrade() -> None:
    pending = "factory_pending_claude_observations"
    settings = "factory_claude_managed_settings"
    for table, column, index in (
        (pending, "replay_at", "ix_factory_claude_pending_replay"),
        (pending, "expires_at", "ix_factory_claude_pending_expiry"),
        ("factory_unclaimed_work", "idle_expires_at", "ix_factory_unclaimed_idle_expiry"),
    ):
        op.add_column(table, sa.Column(column, sa.DateTime(timezone=True)))
        op.create_index(index, table, [column], sqlite_where=sa.text(f"{column} IS NOT NULL"))
    op.execute("""UPDATE factory_pending_claude_observations SET replay_at=CURRENT_TIMESTAMP,
               expires_at=CASE WHEN session_id IN
                 (SELECT session_id FROM factory_session_records WHERE ended_at IS NOT NULL
                  UNION SELECT session_id FROM factory_session_rows
                  WHERE json_extract(projection,'$.state') IN ('done','failed','interrupted','stopped'))
                 THEN datetime('now','+30 seconds') END""")
    op.add_column(settings, sa.Column("event_sequence", sa.Integer()))
    op.add_column(settings, sa.Column("settings_truncated", sa.Boolean(), nullable=False, server_default="0"))
    op.create_table(
        "factory_claude_tool_receipts",
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("receipt_key", sa.String(), primary_key=True),
        sa.Column("event_seq", sa.Integer(), sa.ForeignKey("factory_events.seq", ondelete="CASCADE"), nullable=False),
    )
    op.execute("""INSERT INTO factory_claude_tool_receipts(session_id,receipt_key,event_seq)
                  SELECT session_id, source_event_id, seq FROM factory_events e
                  WHERE kind='tool.used' AND source='otel' AND harness='claude_code'
                    AND source_event_id GLOB 'tool_result:*'
                    AND EXISTS (SELECT 1 FROM factory_session_records r WHERE r.session_id=e.session_id)""")
    # Move the old synthetic identifiers into the private receipt table without changing stream order.
    op.execute("""UPDATE factory_events SET source_event_id=NULL
                  WHERE seq IN (SELECT event_seq FROM factory_claude_tool_receipts)""")
    op.create_table(
        "factory_claude_unkeyed_tool_counts",
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("turn_index", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(), primary_key=True),
        *(sa.Column(field, sa.Integer(), nullable=False) for field in ("hooks", "hook_failures", "reports", "report_failures")),
    )
    redact_pending_claude_agents(op.get_bind())
    reconcile_tool_counts(op.get_bind(), upgrade=True)
    _turn_view(corrected=True)


def downgrade() -> None:
    downgrade_pending_claude_observations(op.get_bind())
    # Preserve the effective settled times for the previous version of the view.
    op.execute("""UPDATE factory_turn_record_facts AS f
                  SET (working_seconds,idle_gap_seconds)=(max(0,c.working),max(0,c.idle))
                  FROM factory_turn_clocks AS c WHERE c.session_id=f.session_id
                    AND c.turn_index=f.turn_index AND c.ended_at=f.ended_at
                    AND (c.working<>f.working_seconds OR c.idle<>f.idle_gap_seconds)""")
    _turn_view(corrected=False)
    # The previous receiver uses the journal key to recognize an exporter replay.
    op.execute("""UPDATE factory_events AS e SET source_event_id=r.receipt_key
                  FROM factory_claude_tool_receipts AS r WHERE e.seq=r.event_seq AND e.source_event_id IS NULL""")
    reconcile_tool_counts(op.get_bind(), upgrade=False)
    op.drop_table("factory_claude_unkeyed_tool_counts")
    op.drop_table("factory_claude_tool_receipts")
    for table, column, index in (
        ("factory_pending_claude_observations", "replay_at", "ix_factory_claude_pending_replay"),
        ("factory_pending_claude_observations", "expires_at", "ix_factory_claude_pending_expiry"),
        ("factory_unclaimed_work", "idle_expires_at", "ix_factory_unclaimed_idle_expiry"),
    ):
        op.drop_index(index, table_name=table)
        if column == "idle_expires_at":
            op.execute("DELETE FROM factory_unclaimed_work WHERE idle_expires_at IS NOT NULL")
        op.drop_column(table, column)
    op.drop_column("factory_claude_managed_settings", "settings_truncated")
    op.drop_column("factory_claude_managed_settings", "event_sequence")
