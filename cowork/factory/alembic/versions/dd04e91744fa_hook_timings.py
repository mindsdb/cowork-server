"""Keep each handled hook's handling time across sidecar restarts."""

import sqlalchemy as sa
from alembic import op

revision = "dd04e91744fa"
down_revision = "db28220a71ff"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_hook_timings",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("handling_ms", sa.Float(), nullable=False),
        sa.CheckConstraint("handling_ms >= 0", name="ck_factory_hook_timings_handling_ms"),
    )
    op.create_index("ix_factory_hook_timings_received_at", "factory_hook_timings", ["received_at"])


def downgrade() -> None:
    op.drop_table("factory_hook_timings")
