"""Keep settled measurements and their incremental totals in the Factory store."""

import sqlalchemy as sa
from alembic import op

revision = "aa09f73c815b"
down_revision = "9a07d75e4f21"
branch_labels = None
depends_on = None


def upgrade() -> None:
    upgrade_records()
    upgrade_timing()
    upgrade_rollups()


def downgrade() -> None:
    downgrade_rollups()
    downgrade_timing()
    downgrade_records()


def upgrade_records() -> None:
    op.create_table(
        "factory_request_records",
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), nullable=False),
        sa.Column("harness_session_id", sa.String(), nullable=True),
        sa.Column("conversation_index", sa.Integer(), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("request_id", sa.String(), nullable=False),
        sa.Column("attempt_key", sa.Integer(), nullable=False),
        sa.Column("maker", sa.String(), nullable=False),
        sa.Column("agent_id", sa.String(), nullable=True),
        sa.Column("parent_agent_id", sa.String(), nullable=True),
        sa.Column("agent_type", sa.String(), nullable=True),
        sa.Column("workflow_run_id", sa.String(), nullable=True),
        sa.Column("query_source", sa.String(), nullable=True),
        sa.Column("skill", sa.String(), nullable=True),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("requested_model", sa.String(), nullable=True),
        sa.Column("provider", sa.String(), nullable=True),
        sa.Column("effort", sa.String(), nullable=True),
        sa.Column("speed", sa.String(), nullable=True),
        sa.Column("began_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("attempt", sa.Integer(), nullable=True),
        sa.Column("tokens", sa.JSON(), nullable=False),
        sa.Column("search_calls", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("working_seconds", sa.Float(), nullable=False),
        sa.Column("usd_list", sa.BigInteger(), nullable=True),
        sa.Column("price_source", sa.String(), nullable=False),
        sa.Column("unpriced_reason", sa.String(), nullable=True),
        sa.PrimaryKeyConstraint("session_id", "request_id", "attempt_key"),
    )
    op.create_index("ix_factory_request_turn_time", "factory_request_records", ["session_id", "turn_index", "began_at"])
    op.create_table(
        "factory_turn_records",
        sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), nullable=False),
        sa.Column("harness_session_id", sa.String(), nullable=True),
        sa.Column("conversation_index", sa.Integer(), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("opened_by", sa.String(), nullable=False),
        sa.Column("began_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("working_seconds", sa.Float(), nullable=False),
        sa.Column("waiting_on_person_seconds", sa.Float(), nullable=False),
        sa.Column("idle_gap_seconds", sa.Float(), nullable=False),
        sa.Column("interrupted", sa.Boolean(), nullable=False),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("complete", sa.Boolean(), nullable=False),
        sa.Column("compactions", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("session_id", "turn_index"),
    )


def downgrade_records() -> None:
    op.drop_table("factory_turn_records")
    op.drop_table("factory_request_records")


def upgrade_timing() -> None:
    def session_key():
        return sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), primary_key=True)

    timestamp = sa.DateTime(timezone=True)
    op.create_table(
        "factory_turn_clocks", session_key(), sa.Column("turn_index", sa.Integer(), primary_key=True),
        sa.Column("conversation_index", sa.Integer(), nullable=False),
        sa.Column("harness_session_id", sa.String()),
        sa.Column("opened_by", sa.String(), nullable=False), sa.Column("source", sa.String(), nullable=False),
        sa.Column("began_at", timestamp, nullable=False), sa.Column("observed_at", timestamp, nullable=False),
        sa.Column("ended_at", timestamp), sa.Column("working", sa.Float(), nullable=False),
        sa.Column("waiting", sa.Float(), nullable=False), sa.Column("idle", sa.Float(), nullable=False),
        sa.Column("open_asks", sa.JSON(), nullable=False), sa.Column("compactions", sa.JSON(), nullable=False),
        sa.Column("background_after_end", sa.Boolean(), nullable=False),
    )
    op.create_index("ix_factory_turn_clocks_time", "factory_turn_clocks", ["session_id", "began_at"])
    op.create_index("ix_factory_turn_clocks_open", "factory_turn_clocks", ["session_id", "ended_at", "turn_index"])
    op.create_table(
        "factory_pending_requests", session_key(), sa.Column("request_id", sa.String(), primary_key=True),
        sa.Column("attempt_key", sa.Integer(), primary_key=True), sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("agent_key", sa.String(), nullable=False), sa.Column("began_at", timestamp, nullable=False),
        sa.Column("source", sa.String(), nullable=False), sa.Column("source_event_id", sa.String()),
        sa.Column("due_at", timestamp), sa.Column("payload", sa.JSON(), nullable=False),
    )
    op.create_index("ix_factory_pending_agent", "factory_pending_requests", ["session_id", "agent_key", "began_at"])
    op.create_index("ix_factory_pending_turn", "factory_pending_requests", ["session_id", "turn_index", "began_at"])
    op.create_index("ux_factory_pending_event", "factory_pending_requests", ["session_id", "source", "source_event_id"], unique=True)
    op.create_index("ix_factory_pending_deadline", "factory_pending_requests", ["due_at"])
    op.create_table(
        "factory_unclaimed_work", session_key(), sa.Column("turn_index", sa.Integer(), primary_key=True),
        sa.Column("began_at", timestamp, primary_key=True), sa.Column("ended_at", timestamp, nullable=False),
        sa.Column("idle", sa.Boolean(), nullable=False), sa.Column("waiting", sa.Boolean(), nullable=False),
    )
    op.create_index("ix_factory_unclaimed_end", "factory_unclaimed_work", ["session_id", "turn_index", "ended_at"])
    op.create_table(
        "factory_measurement_ask_windows", session_key(), sa.Column("ask_id", sa.String(), primary_key=True),
        sa.Column("began_at", timestamp), sa.Column("resolved_at", timestamp),
    )
    op.create_index("ix_factory_measurement_asks_resolved", "factory_measurement_ask_windows", ["session_id", "resolved_at"])
    op.create_table(
        "factory_measurement_gaps", session_key(), sa.Column("began_at", timestamp, primary_key=True),
        sa.Column("ended_at", timestamp, nullable=False),
    )
    op.create_index("ix_factory_measurement_gaps_end", "factory_measurement_gaps", ["session_id", "ended_at"])


def downgrade_timing() -> None:
    op.drop_table("factory_measurement_ask_windows")
    op.drop_table("factory_measurement_gaps")
    op.drop_table("factory_unclaimed_work")
    op.drop_table("factory_pending_requests")
    op.drop_table("factory_turn_clocks")


def _key(name: str, type_=sa.String):
    return sa.Column(name, type_, primary_key=True)


def _count(name: str, type_=sa.Integer):
    return sa.Column(name, type_, nullable=False, server_default="0")


def _json(name: str, default: str):
    return sa.Column(name, sa.JSON(), nullable=False, server_default=default)


def _time_columns(*names: str):
    for name in names:
        yield _count(f"{name}_seconds", sa.Float)
        yield sa.Column(f"{name}_hours", sa.Float, sa.Computed(f"{name}_seconds / 3600.0"))


def _price_columns():
    return (
        _count("usd_priced", sa.BigInteger), _count("unpriced_requests"),
        sa.Column("usd_list", sa.BigInteger, sa.Computed("CASE WHEN unpriced_requests = 0 THEN usd_priced END")),
    )


def _scope_columns():
    # -1 stands for a whole run or item. A real turn index is nonnegative.
    return (_key("scope"), _key("scope_id"), _key("turn_index", sa.Integer))


def _token_columns():
    return [_count(name, sa.BigInteger) for name in (
        "input_uncached", "cache_read", "cache_write_5m", "cache_write_1h",
        "cache_write_unsplit", "output", "reasoning_output",
    )]


def upgrade_rollups() -> None:
    op.create_table(
        "factory_turn_rollups",
        _key("session_id"), _key("turn_index", sa.Integer),
        _count("working_seconds", sa.Float), _count("closed", sa.Boolean),
        _json("tool_calls", "{}"), sa.Column("tool_failures", sa.Integer),
        sa.Column("vendor_turn_usd", sa.BigInteger),
    )

    op.create_table(
        "factory_run_rollups",
        _key("session_id"), sa.Column("work_item_id", sa.String), sa.Column("work_kind", sa.String),
        *_time_columns("working", "waiting_on_person", "idle_gap", "background"),
        _count("turns"), *_price_columns(), sa.Column("usd_mindshub_total", sa.BigInteger),
        sa.Column("mindshub_unpriced_requests", sa.Integer), _count("mindshub_truncated", sa.Boolean),
        sa.Column("findings", sa.JSON(none_as_null=True)), _json("model_first_use", "[]"), _json("interventions", "{}"), _json("estimates", "[]"),
        sa.Column("took_hours", sa.Float), _json("compactions", "{}"), _json("tool_calls", "{}"),
        sa.Column("tool_failures", sa.Integer),
    )
    op.create_index("ix_factory_run_rollups_work_item", "factory_run_rollups", ["work_item_id"])

    op.create_table(
        "factory_work_item_rollups",
        _key("work_item_id"), sa.Column("work_kind", sa.String), _json("source_refs", "[]"), _json("prs", "[]"),
        sa.Column("outcome", sa.String), sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        *_time_columns("working", "waiting_on_person"), *_price_columns(),
        sa.Column("first_estimate", sa.JSON(none_as_null=True)), sa.Column("took_hours", sa.Float),
        sa.Column("estimate_ratio", sa.Float), _json("interventions", "{}"), _count("redos"),
        _count("review_rounds"), _count("first_pass_reviews"), sa.Column("ci_failed_runs", sa.Integer),
        sa.Column("reverted", sa.Boolean), _count("finding_reports"), sa.Column("findings", sa.JSON(none_as_null=True)),
    )

    op.create_table(
        "factory_measurement_slices",
        *_scope_columns(), _key("maker"), _key("model"), _key("effort"),
        _count("requests"), _count("errors"), *_token_columns(), *_price_columns(), _count("working_seconds", sa.Float),
    )

    op.create_table(
        "factory_subagent_rollups",
        _key("session_id"), _key("agent_type"), _key("model"), _key("effort"),
        _count("runs"), _count("requests"), *_token_columns(), *_price_columns(),
    )

    op.create_table(
        "factory_subagent_ids",
        _key("session_id"), _key("agent_type"), _key("model"), _key("effort"), _key("agent_id"),
    )

    # Prior builds already wrote launches and interventions. Give those sessions
    # their opening balances even if they never emit another event.
    op.execute("""
        INSERT INTO factory_run_rollups (session_id, work_item_id, work_kind, interventions)
        SELECT session_id, work_item_id, work_kind, interventions FROM factory_session_records
    """)
    op.execute("""
        INSERT INTO factory_work_item_rollups (work_item_id, started_at, work_kind, redos, source_refs)
        SELECT work_item_id, min(started_at), max(work_kind), sum(redo_of IS NOT NULL),
               json_group_array(DISTINCT json(source_ref)) FILTER (WHERE json_type(source_ref) = 'object')
        FROM factory_session_records WHERE work_item_id IS NOT NULL GROUP BY work_item_id
    """)
    op.execute("""
        WITH counts AS (
            SELECT s.work_item_id, i.key AS kind, sum(i.value) AS n
            FROM factory_session_records s, json_each(s.interventions) i
            WHERE s.work_item_id IS NOT NULL GROUP BY s.work_item_id, i.key
        )
        UPDATE factory_work_item_rollups AS w SET interventions = (
            SELECT json_group_object(kind, n) FROM counts WHERE work_item_id = w.work_item_id
        )
    """)


def downgrade_rollups() -> None:
    op.drop_table("factory_subagent_ids")
    op.drop_table("factory_subagent_rollups")
    op.drop_table("factory_measurement_slices")
    op.drop_table("factory_work_item_rollups")
    op.drop_table("factory_run_rollups")
    op.drop_table("factory_turn_rollups")
