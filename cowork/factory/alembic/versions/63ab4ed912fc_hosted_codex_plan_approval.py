"""Remember the opening a hosted Codex writer received a window approval for."""

import sqlalchemy as sa
from alembic import op

revision = "63ab4ed912fc"
down_revision = "275d68f0a48c"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_hosted_tabs", sa.Column("approved_plan_seq", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_hosted_tabs", "approved_plan_seq")
