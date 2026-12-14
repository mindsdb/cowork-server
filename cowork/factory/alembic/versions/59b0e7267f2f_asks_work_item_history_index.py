"""Keep each ask's close time, and index the asks by work item and agent, so a work item's History reads its own
asks and its agents' asks without reading every ask."""

import sqlalchemy as sa
from alembic import op

revision = "59b0e7267f2f"
down_revision = "9f6704ea8d32"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_asks_work_item_history", "asks", ["work_item_id", "session_id", "opened_seq"])
    op.add_column("asks", sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True))
    # An answer closed at its answer, and a withdrawn or expired ask at its latest closing event, whose session is
    # the one ask_broker._scope writes: none for a Library question that no harness holds. A closed ask whose event
    # is gone takes its opening's time. Ordered on an expression, the event lookup searches the (session_id, kind)
    # index instead of walking the session's events backwards.
    op.execute("""
        UPDATE asks SET closed_at = COALESCE(
            CASE WHEN state IN ('answered', 'answered_in_tab') THEN answered_at ELSE (
                SELECT events.at FROM factory_events AS events
                WHERE events.user_id = asks.user_id AND events.kind = 'ask.' || asks.state
                    AND events.session_id IS (CASE WHEN asks.kind = 'question' AND asks.page_id IS NOT NULL
                        AND asks.harness IS NULL THEN NULL ELSE asks.session_id END)
                    AND json_extract(events.data, '$.ask_id') = asks.ask_id
                ORDER BY events.seq + 0 DESC LIMIT 1
            ) END,
            opened_at
        )
        WHERE state IN ('answered', 'answered_in_tab', 'withdrawn', 'expired')
    """)


def downgrade() -> None:
    op.drop_column("asks", "closed_at")
    op.drop_index("ix_asks_work_item_history", table_name="asks")
