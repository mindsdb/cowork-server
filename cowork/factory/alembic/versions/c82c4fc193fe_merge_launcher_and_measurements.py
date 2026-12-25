"""Record each launch's failure reason and each hosted agent's exit, and let a launch be cancelled."""

import sqlalchemy as sa
from alembic import op

revision = "c82c4fc193fe"
down_revision = "e149ee570c33"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("launch_failure_reason", sa.String()))
    op.add_column("factory_hosted_tabs", sa.Column("exit_code", sa.Integer()))
    op.create_table(
        "factory_hosted_exits",
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("pid", sa.Integer()),
        sa.Column("quitting", sa.Boolean(), nullable=False),
        sa.Column("exit_code", sa.Integer()),
        sa.Column("at", sa.DateTime(), nullable=False),
    )
    op.create_table(
        "factory_launch_cancellations",
        sa.Column("session_id", sa.String(), primary_key=True),
        sa.Column("ask_id", sa.String(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_hosted_exits")
    op.drop_table("factory_launch_cancellations")
    op.drop_column("factory_hosted_tabs", "exit_code")
    op.drop_column("asks", "launch_failure_reason")
