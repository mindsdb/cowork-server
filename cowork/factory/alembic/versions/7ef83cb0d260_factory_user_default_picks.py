"""Store the active user's default model, effort and Ultracode per harness."""

import sqlalchemy as sa
from alembic import op

revision = "7ef83cb0d260"
down_revision = "ac8d2a9f704b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_user_default_picks",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("harness", sa.String(), primary_key=True),
        sa.Column("model", sa.String(), nullable=True),
        sa.Column("effort", sa.String(), nullable=True),
        sa.Column("ultracode", sa.Boolean(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_user_default_picks")
