"""Keep the Claude profile root supplied by this hosted launch."""

import sqlalchemy as sa
from alembic import op

revision = "94b07d8f1ce2"
down_revision = "b2c94ae75fd1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_hosted_tabs", sa.Column("claude_config_dir", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_hosted_tabs", "claude_config_dir")
