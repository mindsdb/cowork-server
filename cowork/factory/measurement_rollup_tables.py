"""Factory measurement totals and their indexed dimensions, separate from request history."""

import sqlalchemy as sa

from cowork.factory.dialect import JSON_DOCUMENT, NULLABLE_JSON_DOCUMENT, widen_for_postgresql
from cowork.factory.models import FACTORY_METADATA, UTCDateTime


def _key(name: str, type_=sa.String):
    return sa.Column(name, type_, primary_key=True)


def _count(name: str, type_=sa.Integer):
    return sa.Column(name, type_, nullable=False, server_default="0")


def _json(name: str, default: str):
    return sa.Column(name, JSON_DOCUMENT, nullable=False, server_default=default)


def _time_columns(*names: str):
    for name in names:
        yield _count(f"{name}_seconds", sa.Float)
        yield sa.Column(f"{name}_hours", sa.Float, sa.Computed(f"{name}_seconds / 3600.0"))


def _price_columns():
    return (
        _count("usd_priced", sa.BigInteger),
        _count("unpriced_requests"),
        sa.Column("usd_list", sa.BigInteger, sa.Computed("CASE WHEN unpriced_requests = 0 THEN usd_priced END")),
    )


def _scope_columns():
    # -1 stands for a whole run or item. A real turn index is nonnegative.
    return (_key("scope"), _key("scope_id"), _key("turn_index", sa.Integer))


def _token_columns():
    return [
        _count(name, sa.BigInteger)
        for name in (
            "input_uncached",
            "cache_read",
            "cache_write_5m",
            "cache_write_1h",
            "cache_write_unsplit",
            "output",
            "reasoning_output",
            "image_input",
            "image_output",
        )
    ]


turns = sa.Table(
    "factory_turn_rollups",
    FACTORY_METADATA,
    _key("session_id"),
    _key("turn_index", sa.Integer),
    _count("working_seconds", sa.Float),
    _count("closed", sa.Boolean),
    _json("tool_calls", "{}"),
    sa.Column("tool_failures", sa.Integer),
    sa.Column("vendor_turn_usd", sa.BigInteger),
)

runs = sa.Table(
    "factory_run_rollups",
    FACTORY_METADATA,
    _key("session_id"),
    sa.Column("work_item_id", sa.String),
    sa.Column("work_kind", sa.String),
    *_time_columns("working", "waiting_on_person", "idle_gap", "background"),
    _count("turns"),
    *_price_columns(),
    sa.Column("usd_mindshub_total", sa.BigInteger),
    sa.Column("mindshub_unpriced_requests", sa.Integer),
    sa.Column("mindshub_included_requests", sa.Integer),
    _count("mindshub_truncated", sa.Boolean),
    sa.Column("findings", NULLABLE_JSON_DOCUMENT),
    _json("interventions", "{}"),
    sa.Column("took_hours", sa.Float),
    sa.Column("work_item_close_seconds", sa.Float),
    _json("compactions", "{}"),
    _json("tool_calls", "{}"),
    sa.Column("tool_failures", sa.Integer),
)
sa.Index("ix_factory_run_rollups_work_item", runs.c.work_item_id)

estimates = sa.Table(
    "factory_plan_estimates",
    FACTORY_METADATA,
    _key("id", sa.Integer),
    sa.Column("session_id", sa.String, nullable=False),
    sa.Column("value", JSON_DOCUMENT, nullable=False),
)
sa.Index("ix_factory_plan_estimates_session", estimates.c.session_id)

model_first_use = sa.Table(
    "factory_model_first_use",
    FACTORY_METADATA,
    _key("session_id"),
    _key("model"),
    _key("effort"),
    sa.Column("began_at", UTCDateTime, nullable=False),
)
sa.Index("ix_factory_model_first_use_order", model_first_use.c.session_id, model_first_use.c.began_at)

items = sa.Table(
    "factory_work_item_rollups",
    FACTORY_METADATA,
    _key("work_item_id"),
    sa.Column("work_kind", sa.String),
    _json("source_refs", "[]"),
    _json("prs", "[]"),
    sa.Column("outcome", sa.String),
    sa.Column("finished_at", UTCDateTime),
    sa.Column("started_at", UTCDateTime, nullable=False),
    _count("awaiting_first_session", sa.Boolean),
    *_time_columns("working", "waiting_on_person"),
    *_price_columns(),
    sa.Column("first_estimate", NULLABLE_JSON_DOCUMENT),
    sa.Column("took_hours", sa.Float),
    sa.Column("estimate_ratio", sa.Float),
    _json("interventions", "{}"),
    _count("redos"),
    _count("review_rounds"),
    _count("first_pass_reviews"),
    sa.Column("ci_failed_runs", sa.Integer),
    sa.Column("reverted", sa.Boolean),
    _count("finding_reports"),
    sa.Column("findings", NULLABLE_JSON_DOCUMENT),
    # The work item's saved cost line (``cowork.factory.work_item_cost``), set once its outcome is.
    sa.Column("cost_line", NULLABLE_JSON_DOCUMENT),
)

slices = sa.Table(
    "factory_measurement_slices",
    FACTORY_METADATA,
    *_scope_columns(),
    _key("maker"),
    _key("model"),
    _key("effort"),
    _count("requests"),
    _count("errors"),
    *_token_columns(),
    *_price_columns(),
    _count("working_seconds", sa.Float),
)

subagents = sa.Table(
    "factory_subagent_rollups",
    FACTORY_METADATA,
    _key("session_id"),
    _key("agent_type"),
    _key("model"),
    _key("effort"),
    _count("runs"),
    _count("requests"),
    *_token_columns(),
    *_price_columns(),
)

subagent_ids = sa.Table(
    "factory_subagent_ids",
    FACTORY_METADATA,
    _key("session_id"),
    _key("agent_type"),
    _key("model"),
    _key("effort"),
    _key("agent_id"),
)

# models.py imports this module partway through its own tables, and this module
# imports models.py, so whichever of the two finishes last widens what the other
# left: both call it at their end, and it skips a column it widened before.
widen_for_postgresql(FACTORY_METADATA)
