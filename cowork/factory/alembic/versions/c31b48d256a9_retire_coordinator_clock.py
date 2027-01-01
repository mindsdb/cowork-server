"""Retire the coordinator's four-hour offers and index only stopped coordinators."""

from datetime import UTC, datetime
from uuid import uuid4

import sqlalchemy as sa
from alembic import op

revision = "c31b48d256a9"
down_revision = "b452265957dc"
branch_labels = None
depends_on = None


def upgrade() -> None:
    db = op.get_bind()
    # A coordinator Replace is nonblocking: its opening never made the session wait. Only an
    # unanswered offer closes here. A click already sent keeps its handoff, including its note.
    offers = db.exec_driver_sql("""
        SELECT ask_id, opened_seq, user_id, project_id, session_id, harness FROM asks
        WHERE kind = 'coordinator_replace' AND json_extract(proposal, '$.replace_reason') = 'four_hours'
          AND state = 'open' AND sent_at IS NULL
        ORDER BY opened_seq, ask_id
    """).all()
    at = datetime.now(UTC).replace(tzinfo=None).isoformat(sep=" ", timespec="microseconds")
    for ask_id, opened_seq, owner, project_id, session_id, harness in offers:
        seq = db.exec_driver_sql("UPDATE factory_stream SET last_seq = last_seq + 1 RETURNING last_seq").scalar_one()
        db.exec_driver_sql("""
            INSERT INTO factory_events (
                seq, event_id, schema_version, kind, at, received_at, user_id, project_id, session_id, harness, source, data
            ) VALUES (?, ?, 1, 'ask.withdrawn', ?, ?, ?, ?, ?, ?, 'sidecar',
                      json_object('ask_id', ?, 'opened_seq', ?, 'reason', 'coordinator_timer_retired'))
        """, (seq, str(uuid4()), at, at, owner, project_id, session_id, harness, ask_id, opened_seq or None))
        db.exec_driver_sql("UPDATE asks SET state = 'withdrawn', closed_at = ? WHERE ask_id = ?", (at, ask_id))

    # Both the Inbox and answer history validate the stored proposal. Original opening events remain historical.
    op.execute("""
        UPDATE asks SET proposal = json_remove(proposal, '$.replace_reason')
        WHERE kind = 'coordinator_replace' AND json_extract(proposal, '$.replace_reason') = 'four_hours'
    """)
    op.drop_index("ix_factory_coordinator_reminders", table_name="factory_session_rows")
    op.drop_column("factory_session_rows", "coordinator_first_started_at")
    op.create_index(
        "ix_factory_stopped_coordinators", "factory_session_rows", ["session_id"],
        sqlite_where=sa.text("json_extract(projection, '$.flow_agent') = 'coordinator' AND "
                             "json_extract(projection, '$.state') = 'stopped'"),
    )


def downgrade() -> None:
    op.drop_index("ix_factory_stopped_coordinators", table_name="factory_session_rows")
    # Restore the old index and clock from the first retained start, or the retained launch after journal deletion.
    op.get_context().script.get_revision("4d72b9ea6f31").module.upgrade()
