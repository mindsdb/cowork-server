"""Keep Anton's payment and measurement provenance, including image token totals."""

import sqlalchemy as sa
from alembic import op

revision = "cf4a2937b851"
down_revision = "d6b9ae850cab"
branch_labels = None
depends_on = None

REQUESTS = "factory_request_records"
TOKEN_ROLLUPS = ("factory_measurement_slices", "factory_subagent_rollups")


def upgrade() -> None:
    op.add_column("factory_run_rollups", sa.Column("mindshub_included_requests", sa.Integer()))
    for name in ("payer", "anton_role", "gateway_session_id"):
        op.add_column(REQUESTS, sa.Column(name, sa.String()))
    op.add_column(REQUESTS, sa.Column("usage_known", sa.Boolean(), nullable=False, server_default="1"))
    op.add_column("factory_session_records", sa.Column("anton_mindshub_used", sa.Boolean(), nullable=False, server_default="0"))
    op.add_column("factory_session_records", sa.Column("anton_usage_after", sa.DateTime()))
    # Older versions retained the launch sequence but did not record the time of the delete.
    # The first future dispatch can account for new rows without resurrecting deleted history.
    op.execute("""UPDATE factory_session_records SET anton_usage_after = STRFTIME('%Y-%m-%d %H:%M:%f', 'now')
                  WHERE agent = 'anton' AND session_id IN (
                      SELECT session_id FROM factory_session_rows
                      WHERE json_extract(projection, '$.reseeded_launch_seq') IS NOT NULL
                  )""")
    op.add_column("factory_price_catalog", sa.Column("image_rates_loaded", sa.Boolean(), nullable=False, server_default="0"))
    for table in TOKEN_ROLLUPS:
        for name in ("image_input", "image_output"):
            op.add_column(table, sa.Column(name, sa.BigInteger(), nullable=False, server_default="0"))


def downgrade() -> None:
    db = op.get_bind()
    # The old request schema cannot read these JSON fields or replay a provider-key request.
    # Preserve a store containing such records instead of dropping its per-call accounting.
    if db.exec_driver_sql("""
        SELECT 1 FROM factory_request_records WHERE payer IS NOT NULL OR NOT usage_known
            OR unpriced_reason = 'cost_out_of_range'
        UNION ALL SELECT 1 FROM factory_pending_requests WHERE json_extract(payload, '$.route') = 'provider_key'
            OR json_type(payload, '$.anton_role') IS NOT NULL OR json_type(payload, '$.gateway_session_id') IS NOT NULL
            OR json_type(payload, '$.usage_known') IS NOT NULL OR json_type(payload, '$.anton_attempt_id') IS NOT NULL
        UNION ALL SELECT 1 FROM factory_session_records WHERE anton_mindshub_used
        LIMIT 1
    """).first():
        raise RuntimeError("This store contains Anton call accounting. Rollback requires a compatible backup.")
    # The previous PriceEntry validator rejects additional fields, even when their values are null.
    # A future upgrade can recover these lanes from the same catalog publication.
    op.execute("""UPDATE factory_price_entries SET details =
                  json_remove(details, '$.usd_per_mtok_image_input', '$.usd_per_mtok_image_output')
                  WHERE json_type(details, '$.usd_per_mtok_image_input') IS NOT NULL
                     OR json_type(details, '$.usd_per_mtok_image_output') IS NOT NULL""")
    op.drop_column("factory_run_rollups", "mindshub_included_requests")
    for table in TOKEN_ROLLUPS:
        for name in ("image_input", "image_output"):
            op.drop_column(table, name)
    op.drop_column("factory_price_catalog", "image_rates_loaded")
    op.drop_column("factory_session_records", "anton_mindshub_used")
    op.drop_column("factory_session_records", "anton_usage_after")
    for name in ("payer", "anton_role", "gateway_session_id", "usage_known"):
        op.drop_column(REQUESTS, name)
