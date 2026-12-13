"""Keep the permission mode a hosted agent's first hook reported, which Approve plan reads for a writer that passed no
permission flag."""

import sqlalchemy as sa
from alembic import op

revision = "6f186cece6d6"
down_revision = "3c7a9e1d5b20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_hosted_tabs", sa.Column("start_permission_mode", sa.String()))


def downgrade() -> None:
    op.drop_column("factory_hosted_tabs", "start_permission_mode")
