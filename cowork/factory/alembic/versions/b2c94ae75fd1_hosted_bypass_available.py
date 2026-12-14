"""Remember whether a hosted Claude Code process can enter bypass mode."""

import sqlalchemy as sa
from alembic import op

revision = "b2c94ae75fd1"
down_revision = "7e41c2a9d5f3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_hosted_tabs", sa.Column("bypass_available", sa.Boolean(), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_hosted_tabs", "bypass_available")
