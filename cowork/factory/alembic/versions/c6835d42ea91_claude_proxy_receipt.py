"""Keep the billing identity of a hosted Claude session that reached the Messages proxy."""

import sqlalchemy as sa
from alembic import op

revision = "c6835d42ea91"
down_revision = "a6e9c78b1510"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_mindshub_reads", sa.Column("claude_proxy_launch_seq", sa.Integer(), nullable=True))
    for column in ("claude_proxy_account", "claude_proxy_org", "claude_proxy_origin", "claude_proxy_key_digest"):
        op.add_column("factory_mindshub_reads", sa.Column(column, sa.String(), nullable=True))


def downgrade() -> None:
    # The parent prices hosted telemetry differently. Let the current writer
    # settle these calls with its original evidence before handing off the DB.
    db = op.get_bind()
    if db.exec_driver_sql("""
        SELECT 1 FROM factory_pending_requests
         WHERE json_extract(payload, '$.claude_proxy') IS NOT NULL
        UNION ALL
        SELECT 1 FROM factory_pending_claude_observations p
         WHERE json_extract(observation, '$.kind') IN ('api_request', 'api_error')
           AND (json_extract(observation, '$.served_model') IS NOT NULL
             OR json_extract(observation, '$.proxy_miss') IS NOT NULL
             OR json_extract(observation, '$.proxy_requested_model') IS NOT NULL
             OR EXISTS (SELECT 1 FROM factory_events e WHERE e.seq = p.launch_seq
                         AND json_extract(e.data, '$.launch_mode') = 'mindshub'))
        LIMIT 1
    """).first():
        raise RuntimeError("End the hosted Claude tabs in the current sidecar and allow pending "
                           "measurements to settle before retrying the Factory downgrade.")
    # The previous writer rejects extra keys, even when their JSON value is null.
    op.execute("""UPDATE factory_pending_requests SET payload = json_remove(payload, '$.claude_proxy')
                   WHERE json_type(payload, '$.claude_proxy') IS NOT NULL""")
    op.execute("""UPDATE factory_pending_claude_observations
                     SET observation = json_remove(observation, '$.served_model', '$.proxy_requested_model', '$.proxy_miss')
                   WHERE json_type(observation, '$.served_model') IS NOT NULL
                      OR json_type(observation, '$.proxy_requested_model') IS NOT NULL
                      OR json_type(observation, '$.proxy_miss') IS NOT NULL""")
    # The previous request and event readers understand an unpriced result
    # with no reason. Preserve the amounts, models, identities and event order.
    op.execute("""UPDATE factory_request_records SET unpriced_reason = NULL
                   WHERE unpriced_reason IN ('not_proxied', 'served_unknown')""")
    op.execute("""UPDATE factory_events SET data = json_remove(data, '$.unpriced_reason')
                   WHERE kind = 'usage.request'
                     AND json_extract(data, '$.unpriced_reason') IN ('not_proxied', 'served_unknown')""")
    for column in ("claude_proxy_key_digest", "claude_proxy_origin", "claude_proxy_org", "claude_proxy_account"):
        op.drop_column("factory_mindshub_reads", column)
    op.drop_column("factory_mindshub_reads", "claude_proxy_launch_seq")
