"""Keep the permission mode a hosted agent's first hook reported, which Approve plan reads for a writer that passed no
permission flag."""

import sqlalchemy as sa
from alembic import op

revision = "07f2d2869f47"
down_revision = "9f6704ea8d32"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_hosted_tabs", sa.Column("start_permission_mode", sa.String()))


def downgrade() -> None:
    op.drop_column("factory_hosted_tabs", "start_permission_mode")
