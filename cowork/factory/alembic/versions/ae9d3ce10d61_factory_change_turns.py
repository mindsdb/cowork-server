"""Hold the work item changes a coordinator proposes in one turn until the turn's end opens them as one card."""

import sqlalchemy as sa
from alembic import op

revision = "ae9d3ce10d61"
down_revision = "f64443ec0924"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_change_turns",
        sa.Column("turn_seq", sa.Integer(), sa.ForeignKey("factory_events.seq"), primary_key=True),
        sa.Column("ask_id", sa.String(), nullable=False, unique=True),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("launch_seq", sa.Integer(), nullable=False),
        sa.Column("changes", sa.JSON(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_change_turns")
