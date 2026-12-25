"""Retain request ordering, tool identity and the original closed turn facts."""

import sqlalchemy as sa
from alembic import op

from cowork.factory.alembic.measurement_backfill import backfill_session_rollups
from cowork.factory.alembic.tool_observation_backfill import migrate_tool_observations

revision = "bf61e84a20d9"
down_revision = "aa09f73c815b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_factory_events_measurement_time", "factory_events", ["session_id", "at"])
    op.create_index("ix_factory_event_turn_boundary", "factory_events",
                    ["session_id", "kind", sa.text("json_extract(data, '$.turn_index')"), "at", "seq"])
    op.add_column("factory_unclaimed_work", sa.Column("claimed", sa.Boolean(), nullable=False, server_default="0"))
    # The previous writer removed settled working spans. Their complement in an open
    # clock is still needed when a delayed event reclassifies the turn's time.
    op.execute("""
        WITH remaining AS (
          SELECT c.session_id, c.turn_index, c.began_at AS start, s.began_at, s.ended_at
          FROM factory_unclaimed_work s JOIN factory_turn_clocks c USING(session_id, turn_index)
          WHERE c.ended_at IS NULL
          UNION ALL
          SELECT session_id, turn_index, began_at, observed_at, observed_at
          FROM factory_turn_clocks WHERE ended_at IS NULL
        ), gaps AS (
          SELECT session_id, turn_index, lag(ended_at, 1, start) OVER (
            PARTITION BY session_id, turn_index ORDER BY began_at, ended_at
          ) AS left_at, began_at AS right_at FROM remaining
        )
        INSERT INTO factory_unclaimed_work(session_id, turn_index, began_at, ended_at, idle, waiting, claimed)
        SELECT session_id, turn_index, left_at, right_at, 0, 0, 1 FROM gaps WHERE left_at < right_at
    """)
    pending = "factory_pending_requests"
    op.add_column(pending, sa.Column("priority", sa.Integer(), nullable=False, server_default="0"))
    op.add_column(pending, sa.Column("retry_at", sa.DateTime(timezone=True)))
    op.add_column(pending, sa.Column("claim_until", sa.DateTime(timezone=True)))
    op.add_column(pending, sa.Column("reserved_seconds", sa.Float()))
    op.drop_index("ix_factory_pending_agent", table_name=pending)
    op.create_index("ix_factory_pending_agent", pending, ["session_id", "agent_key", "priority", "began_at"],
                    sqlite_where=sa.text("claim_until IS NULL"))
    op.drop_index("ix_factory_pending_deadline", table_name=pending)
    op.create_index("ix_factory_pending_deadline", pending, ["due_at", "priority", "began_at"])
    op.create_index("ix_factory_pending_turn_priority", pending, ["session_id", "turn_index", "priority", "began_at"])
    # Stop was observed by the previous writer but could have preceded the first
    # request, or the opener was missing. Preserve all six UTC fractional digits.
    op.execute("""
        UPDATE factory_pending_requests AS p SET due_at = (
          SELECT strftime('%Y-%m-%d %H:%M:%S',substr(e.at,1,19),'+30 seconds') || substr(e.at,20)
          FROM factory_events e WHERE e.session_id=p.session_id AND e.kind='turn.ended'
          AND json_extract(e.data,'$.turn_index')=p.turn_index ORDER BY e.at, e.seq LIMIT 1
        ) WHERE due_at IS NULL
    """)

    op.rename_table("factory_turn_records", "factory_turn_record_facts")
    op.execute("""
        CREATE VIEW factory_turn_records AS SELECT session_id, harness_session_id, conversation_index,
          turn_index, schema_version, opened_by, began_at, ended_at, working_seconds, waiting_on_person_seconds,
          idle_gap_seconds, interrupted, source, (f.complete AND NOT EXISTS (
            SELECT 1 FROM factory_measurement_gaps g WHERE g.session_id=f.session_id
            AND g.began_at <= f.ended_at AND g.ended_at >= f.began_at
          )) AS complete, compactions FROM factory_turn_record_facts f
    """)

    op.create_table(
        "factory_model_first_use", sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("model", sa.String(), primary_key=True), sa.Column("effort", sa.String(), primary_key=True),
        sa.Column("began_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_factory_model_first_use_order", "factory_model_first_use", ["session_id", "began_at"])
    op.execute("""
        INSERT INTO factory_model_first_use
        SELECT r.session_id, json_extract(j.value,'$.model'), coalesce(json_extract(j.value,'$.effort'),''),
               replace(replace(json_extract(j.value,'$.at'),'T',' '),'+00:00','')
        FROM factory_run_rollups r, json_each(r.model_first_use) j ORDER BY r.session_id, j.key
    """)
    op.execute("ALTER TABLE factory_run_rollups DROP COLUMN model_first_use")

    op.create_table(
        "factory_measurement_tool_observations",
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("turn_index", sa.Integer(), primary_key=True), sa.Column("tool_use_id", sa.String(), primary_key=True),
        sa.Column("source", sa.String(), nullable=False), sa.Column("name", sa.String(), nullable=False),
        sa.Column("failed", sa.Boolean(), nullable=False),
    )
    backfill_session_rollups(op.get_bind())
    migrate_tool_observations(op.get_bind(), upgrade=True)


def downgrade() -> None:
    # aa09 cannot represent a failed attempt’s existing time reservation. Retrying
    # first preserves the settled credits when reverting to that schema.
    if op.get_bind().exec_driver_sql("SELECT 1 FROM factory_pending_requests WHERE reserved_seconds>0 LIMIT 1").first():
        raise RuntimeError("Settle pending requests with reserved working time before downgrading Factory measurements")
    migrate_tool_observations(op.get_bind(), upgrade=False)
    op.drop_table("factory_measurement_tool_observations")
    op.add_column("factory_run_rollups", sa.Column("model_first_use", sa.JSON(), nullable=False, server_default="[]"))
    op.execute("""
        UPDATE factory_run_rollups AS r SET model_first_use = (
          SELECT json_group_array(json_object('model',m.model,'effort',nullif(m.effort,''),
            'at',replace(m.began_at,' ','T') || '+00:00')) FROM (
            SELECT * FROM factory_model_first_use WHERE session_id=r.session_id ORDER BY began_at, rowid
          ) m
        )
    """)
    op.drop_table("factory_model_first_use")
    op.execute("UPDATE factory_turn_record_facts SET complete=0 WHERE complete AND EXISTS ("
               "SELECT 1 FROM factory_measurement_gaps g WHERE g.session_id=factory_turn_record_facts.session_id "
               "AND g.began_at <= factory_turn_record_facts.ended_at AND g.ended_at >= factory_turn_record_facts.began_at)")
    op.execute("DROP VIEW factory_turn_records")
    op.rename_table("factory_turn_record_facts", "factory_turn_records")
    pending = "factory_pending_requests"
    op.drop_index("ix_factory_pending_turn_priority", table_name=pending)
    op.drop_index("ix_factory_pending_deadline", table_name=pending)
    op.create_index("ix_factory_pending_deadline", pending, ["due_at"])
    op.drop_index("ix_factory_pending_agent", table_name=pending)
    op.create_index("ix_factory_pending_agent", pending, ["session_id", "agent_key", "began_at"])
    for column in ("reserved_seconds", "claim_until", "retry_at", "priority"):
        op.execute(f"ALTER TABLE factory_pending_requests DROP COLUMN {column}")
    op.execute("DELETE FROM factory_unclaimed_work WHERE claimed")
    op.execute("ALTER TABLE factory_unclaimed_work DROP COLUMN claimed")
    op.drop_index("ix_factory_event_turn_boundary", table_name="factory_events")
    op.drop_index("ix_factory_events_measurement_time", table_name="factory_events")
