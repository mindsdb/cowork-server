"""Record the agent that a sub-session was started from."""

import sqlalchemy as sa
from alembic import op

revision = "b7d2e19c4a06"
down_revision = "feac0d64feaf"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_session_records", sa.Column("parent_session_id", sa.String(), nullable=True))


def downgrade() -> None:
    # The older build knows no such flow agent, start, send box or event, and one row it can't read fails its whole list
    # of agents. Answer is the agent it knows that changes no code and holds no branch.
    for table in ("factory_session_records", "factory_hosted_tabs"):
        op.execute(f"UPDATE {table} SET flow_agent = 'answer' WHERE flow_agent = 'sub_session'")
    op.execute("UPDATE library_pages SET writer_flow_agent = 'answer' WHERE writer_flow_agent = 'sub_session'")
    op.execute("UPDATE factory_session_records SET started_by = 'flow_step' WHERE started_by = 'sub_session'")
    op.execute(
        "UPDATE factory_session_rows SET projection = json_remove(json_set(projection, '$.flow_agent', 'answer'),"
        " '$.sub_session', '$.sub_session_report', '$.report_ask', '$.asked_reports')"
        " WHERE json_extract(projection, '$.flow_agent') = 'sub_session'"
    )
    op.execute(
        "UPDATE asks SET proposal = json_remove(json_set(proposal, '$.flow_agent', 'answer'), '$.sub_session')"
        " WHERE json_extract(proposal, '$.flow_agent') = 'sub_session'"
    )
    op.execute(
        "UPDATE asks SET go_pick = json_set(go_pick, '$.flow_agent', 'answer')"
        " WHERE json_extract(go_pick, '$.flow_agent') = 'sub_session'"
    )
    op.execute(
        "UPDATE factory_events SET data = json_remove("
        "json_set(data, '$.flow_agent', 'answer', '$.started_by', 'flow_step'), '$.sub_session')"
        " WHERE kind = 'session.launching' AND json_extract(data, '$.flow_agent') = 'sub_session'"
    )
    op.execute(
        "UPDATE factory_events SET data = json_remove("
        "json_set(data, '$.proposal.flow_agent', 'answer'), '$.proposal.sub_session')"
        " WHERE kind = 'ask.opened' AND json_extract(data, '$.proposal.flow_agent') = 'sub_session'"
    )
    op.execute("DELETE FROM factory_events WHERE kind IN ('sub_session.report_asked', 'sub_session.report_line')")
    op.execute("DELETE FROM factory_send_records WHERE box = 'sub_session_report'")
    op.drop_column("factory_session_records", "parent_session_id")
