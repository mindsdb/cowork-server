"""Append plan revisions individually and retain each run's contribution at Close."""

import sqlalchemy as sa
from alembic import op

revision = "79ea341bc602"
down_revision = "7d89e1c4f60b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_plan_estimates",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("value", sa.JSON(), nullable=False),
    )
    op.execute("""
        INSERT INTO factory_plan_estimates(session_id, value)
        SELECT r.session_id, entry.value
        FROM factory_run_rollups AS r, json_each(r.estimates) AS entry
        ORDER BY r.session_id, entry.key
    """)
    op.create_index("ix_factory_plan_estimates_session", "factory_plan_estimates", ["session_id"])
    op.drop_column("factory_run_rollups", "estimates")
    # Historical runs may have worked past Close. Their previous contributions are unknown.
    op.add_column("factory_run_rollups", sa.Column("work_item_close_seconds", sa.Float()))
    # An earlier deletion may have kept the old total alongside surviving or reseeded runs.
    # Without the original contributions, an affected positive snapshot cannot be apportioned.
    op.execute("""
        UPDATE factory_work_item_rollups AS item
        SET took_hours=NULL, estimate_ratio=NULL,
            cost_line=json_set(cost_line, '$.took_hours', NULL)
        WHERE took_hours > 0 AND (
            NOT EXISTS (SELECT 1 FROM factory_run_rollups AS r WHERE r.work_item_id=item.work_item_id)
            OR EXISTS (
                SELECT 1 FROM factory_work_item_members AS m
                JOIN factory_session_rows AS s ON s.session_id=m.session_id
                WHERE m.work_item_id=item.work_item_id AND (
                    json_extract(s.projection, '$.records_deleted') = 1
                    OR json_extract(s.projection, '$.reseeded_launch_seq') IS NOT NULL
                )
            )
        )
    """)


def downgrade() -> None:
    op.add_column("factory_run_rollups", sa.Column("estimates", sa.JSON(), nullable=False, server_default="[]"))
    op.execute("""
        UPDATE factory_run_rollups AS r SET estimates=(
            SELECT json_group_array(json(value)) FROM (
                SELECT value FROM factory_plan_estimates WHERE session_id=r.session_id ORDER BY id
            )
        ) WHERE EXISTS (SELECT 1 FROM factory_plan_estimates WHERE session_id=r.session_id)
    """)
    op.drop_table("factory_plan_estimates")
    op.drop_column("factory_run_rollups", "work_item_close_seconds")
