"""Keep the running coordinator's reminder clock across records deletion."""

import sqlalchemy as sa
from alembic import op

revision = "4d72b9ea6f31"
down_revision = "e97b69664e07"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_session_rows", sa.Column("coordinator_first_started_at", sa.DateTime(timezone=True)))
    # A prior deletion can leave only the live launch. Use its clock when the projection saw a conversation start.
    op.execute("""
        UPDATE factory_session_rows AS agent
        SET coordinator_first_started_at = COALESCE((
            SELECT at FROM factory_events AS event
            WHERE event.session_id = agent.session_id AND event.user_id = agent.user_id
              AND event.project_id = agent.project_id AND event.work_item_id IS NULL
              AND event.harness = json_extract(agent.projection, '$.harness') AND event.kind = 'session.started'
              AND (event.source = CASE event.harness WHEN 'codex_engine' THEN 'engine'
                                                     WHEN 'anton' THEN 'anton_stream' ELSE 'hook' END
                   OR (event.harness = 'codex_tab' AND event.source = 'otel' AND event.harness_session_id IS NOT NULL))
            ORDER BY event.seq LIMIT 1
        ), CASE WHEN json_extract(agent.projection, '$.reseeded_launch_seq') IS NOT NULL
                     AND json_extract(agent.projection, '$.conversation_count') > 0
                THEN (SELECT at FROM factory_events WHERE seq = json_extract(agent.projection, '$.reseeded_launch_seq'))
           END)
        WHERE json_extract(projection, '$.flow_agent') = 'coordinator'
    """)
    op.create_index(
        "ix_factory_coordinator_reminders", "factory_session_rows", ["coordinator_first_started_at"],
        sqlite_where=sa.text(
            "json_extract(projection, '$.flow_agent') = 'coordinator' AND "
            "json_extract(projection, '$.state') IN ('working', 'idle', 'needs_you', 'waiting_outside', 'limit_reached', 'stopped')"
        ),
    )


def downgrade() -> None:
    op.drop_index("ix_factory_coordinator_reminders", table_name="factory_session_rows")
    op.drop_column("factory_session_rows", "coordinator_first_started_at")
