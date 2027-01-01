"""Keep each agent's pending MindsHub total read, so a restart never loses one."""

import sqlalchemy as sa
from alembic import op

revision = "3f6c2a9d8e14"
down_revision = "825d18dd80a9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_mindshub_reads",
        sa.Column(
            "session_id", sa.String(),
            sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"), primary_key=True,
        ),
        sa.Column("due_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("mark_seq", sa.Integer(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("read_activity_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_factory_mindshub_reads_due", "factory_mindshub_reads", ["due_at"],
        sqlite_where=sa.text("due_at IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("ix_factory_mindshub_reads_due", table_name="factory_mindshub_reads")
    op.drop_table("factory_mindshub_reads")
