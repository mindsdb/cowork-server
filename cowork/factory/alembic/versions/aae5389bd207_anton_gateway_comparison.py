"""Track the coverage of Anton local history and correlate gateway rows after records deletion."""

import sqlalchemy as sa
from alembic import op

revision = "aae5389bd207"
down_revision = ("cf4a2937b851", "5aa32511ba41")
branch_labels = None
depends_on = None


def upgrade() -> None:
    sessions = "factory_session_records"
    for name in ("anton_partial_history", "anton_uncorrelated_dispatch"):
        op.add_column(sessions, sa.Column(name, sa.Boolean(), nullable=False, server_default="0"))
    # A store running the earlier PR revision already recorded newer turns. Preserve its actual install boundary.
    # When both revisions run in this startup, every existing turn predates the observer.
    op.execute("""UPDATE factory_session_records SET anton_partial_history = 1
                  WHERE agent = 'anton' AND anton_usage_after IS NULL AND EXISTS (
                    SELECT 1 FROM factory_events WHERE factory_events.session_id = factory_session_records.session_id
                    AND kind = 'turn.started' AND at <= coalesce((
                      SELECT min(recorded_at) FROM factory_lineage_commits
                      WHERE instr(',' || factory_head || ',', ',cf4a2937b851,') > 0
                    ), '9999-12-31'))""")
    op.execute("""UPDATE factory_session_records SET anton_uncorrelated_dispatch = 1
                  WHERE agent = 'anton' AND anton_usage_after IS NOT NULL AND anton_mindshub_used""")
    # A timestamp-only subtotal may include a stream from the deleted generation.
    # read_cost_lines rebuilds a cleared cached line from all of the item's runs, even for a closed work item.
    op.execute("""UPDATE factory_work_item_rollups SET cost_line = NULL WHERE cost_line IS NOT NULL
                  AND work_item_id IN (SELECT work_item_id FROM factory_run_rollups
                    WHERE mindshub_unpriced_requests IS NOT NULL AND session_id IN (
                      SELECT session_id FROM factory_session_records WHERE agent = 'anton' AND anton_usage_after IS NOT NULL))""")
    op.execute("""UPDATE factory_run_rollups SET usd_mindshub_total = NULL, mindshub_unpriced_requests = NULL,
                  mindshub_truncated = 0, mindshub_included_requests = NULL WHERE session_id IN (
                    SELECT session_id FROM factory_session_records WHERE agent = 'anton' AND anton_usage_after IS NOT NULL)""")
    op.create_table("factory_anton_gateway_dispatches",
                    sa.Column("session_id", sa.String(), sa.ForeignKey(sessions + ".session_id", ondelete="CASCADE"),
                              primary_key=True),
                    sa.Column("trace_id", sa.String(), primary_key=True))


def downgrade() -> None:
    if op.get_bind().exec_driver_sql("""SELECT 1 FROM factory_session_records WHERE agent = 'anton'
                                       AND anton_usage_after IS NOT NULL AND anton_mindshub_used LIMIT 1""").first():
        raise RuntimeError("This store contains post-deletion Anton gateway usage. Rollback requires a compatible backup.")
    op.drop_table("factory_anton_gateway_dispatches")
    op.drop_column("factory_session_records", "anton_uncorrelated_dispatch")
    op.drop_column("factory_session_records", "anton_partial_history")
