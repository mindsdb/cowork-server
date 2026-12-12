"""Keep the permission mode a hosted agent's first hook reported, the mode Approve plan returns a writer to."""

import sqlalchemy as sa
from alembic import op

revision = "3c5e9a7d1f20"
down_revision = "b4e7d2a91c06"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_hosted_tabs", sa.Column("start_permission_mode", sa.String()))


def downgrade() -> None:
    op.drop_column("factory_hosted_tabs", "start_permission_mode")
