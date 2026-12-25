"""Track the Code log position committed to the Factory stream."""

import sqlalchemy as sa
from alembic import op

revision = "6d90470f318a"
down_revision = "6de80791c523"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "engine_adapter_windows",
        sa.Column("launch_seq", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("after_seq", sa.Integer(), nullable=False),
        sa.Column("through_seq", sa.Integer()),
    )
    op.create_index("ix_engine_adapter_windows_session_id", "engine_adapter_windows", ["session_id"])
    op.create_table(
        "engine_adapter_cursor",
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("last_seq", sa.Integer(), nullable=False),
        sa.Column("last_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("turn_open", sa.Boolean(), nullable=False),
        sa.Column("turn_id", sa.String()),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("engine_adapter_cursor")
    op.drop_index("ix_engine_adapter_windows_session_id", table_name="engine_adapter_windows")
    op.drop_table("engine_adapter_windows")
