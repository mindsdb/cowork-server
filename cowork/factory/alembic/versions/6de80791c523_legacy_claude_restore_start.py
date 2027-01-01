"""Keep a legacy process restore and its first hook together in either arrival order."""

import sqlalchemy as sa
from alembic import op

revision = "6de80791c523"
down_revision = "ad83942dbe31"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_hosted_exits", sa.Column("pending_restore_start", sa.JSON()))
    op.add_column("factory_claude_hook_state", sa.Column("expected_restore_id", sa.String()))


def downgrade() -> None:
    op.drop_column("factory_claude_hook_state", "expected_restore_id")
    op.drop_column("factory_hosted_exits", "pending_restore_start")
