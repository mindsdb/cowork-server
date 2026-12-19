"""Remember the user's Agents list filters and cost toggle, keep each MindsHub
request's failover model as the request settles, and index the request records
the snapshot reads.

A request settled before this revision keeps no failover model: the catalog in
force when it settled is gone, and today's catalog can't stand in for it.
"""

import sqlalchemy as sa
from alembic import op

revision = "40e0b0680bfa"
down_revision = "5d8c21a073bf"
branch_labels = None
depends_on = None

REQUESTS = "factory_request_records"


def upgrade() -> None:
    op.create_table(
        "factory_agents_views",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("work_item_id", sa.String(), nullable=True),
        sa.Column("harness", sa.String(), nullable=True),
        sa.Column("show_cost", sa.Boolean(), nullable=False),
    )
    op.add_column(REQUESTS, sa.Column("served_model", sa.String(), nullable=True))
    op.create_index("ix_factory_request_session_time", REQUESTS, ["session_id", "began_at"])
    op.create_index("ix_factory_request_served_model", REQUESTS, ["session_id", "served_model", "began_at"],
                    sqlite_where=sa.text("served_model IS NOT NULL"))


def downgrade() -> None:
    # SQLite drops a column only once no index names it.
    op.drop_index("ix_factory_request_served_model", table_name=REQUESTS)
    op.drop_index("ix_factory_request_session_time", table_name=REQUESTS)
    op.drop_column(REQUESTS, "served_model")
    op.drop_table("factory_agents_views")
