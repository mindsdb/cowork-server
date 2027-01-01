"""Keep one record per agent Factory starts, with its conversations and interventions."""

import sqlalchemy as sa
from alembic import op

revision = "57afeaea861c"
down_revision = "26c8220e4250"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_session_records",
        sa.Column("session_id", sa.String(), primary_key=True),
        *(sa.Column(name, sa.Integer(), nullable=False) for name in (
            "schema_version", "record_version", "attempt", "usd_unpriced_requests",
        )),
        *(sa.Column(name, sa.String(), nullable=False) for name in (
            "started_by", "user_id", "project_id", "flow_agent", "agent", "outcome", "outcome_source",
        )),
        *(sa.Column(name, sa.String()) for name in (
            "work_item_id", "work_kind", "flow_step", "agent_step", "repo", "branch", "redo_of", "continues",
            "harness_version",
        )),
        *(sa.Column(name, sa.JSON(), nullable=False) for name in ("prs", "launch", "models", "interventions")),
        sa.Column("source_ref", sa.JSON()),
        sa.Column("findings", sa.JSON()),
        sa.Column("working_seconds", sa.Float(), nullable=False),
        sa.Column("elapsed_seconds", sa.Float(), nullable=False),
        sa.Column("usd_list", sa.BigInteger()),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True)),
        sa.Column("last_activity_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_factory_session_records_work_item_id", "factory_session_records", ["work_item_id"])
    op.create_index(
        "ix_factory_session_records_user_activity", "factory_session_records", ["user_id", "last_activity_at"],
    )
    op.create_table(
        "factory_conversation_records",
        sa.Column(
            "session_id", sa.String(),
            sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), primary_key=True,
        ),
        sa.Column("index", sa.Integer(), primary_key=True),
        *(sa.Column(name, sa.Integer(), nullable=False) for name in (
            "schema_version", "record_version", "turns", "input_tokens",
        )),
        sa.Column("harness_session_id", sa.String()),
        sa.Column("opened_by", sa.String(), nullable=False),
        sa.Column("previous_index", sa.Integer()),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True)),
        sa.Column("usd_list", sa.BigInteger()),
    )
    op.create_table(
        "factory_intervention_records",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "session_id", sa.String(),
            sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), nullable=False,
        ),
        *(sa.Column(name, sa.Integer(), nullable=False) for name in ("schema_version", "record_version")),
        *(sa.Column(name, sa.Integer()) for name in ("conversation_index", "turn_index")),
        *(sa.Column(name, sa.String(), nullable=False) for name in ("kind", "actor", "source")),
        *(sa.Column(name, sa.String()) for name in ("harness_session_id", "ask_id")),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("waited_seconds", sa.Float()),
        sqlite_autoincrement=True,
    )
    op.create_index(
        "ix_factory_intervention_records_session_id", "factory_intervention_records", ["session_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_factory_intervention_records_session_id", table_name="factory_intervention_records")
    op.drop_table("factory_intervention_records")
    op.drop_table("factory_conversation_records")
    op.drop_index("ix_factory_session_records_user_activity", table_name="factory_session_records")
    op.drop_index("ix_factory_session_records_work_item_id", table_name="factory_session_records")
    op.drop_table("factory_session_records")
