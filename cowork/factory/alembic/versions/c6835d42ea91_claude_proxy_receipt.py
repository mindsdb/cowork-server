"""Keep the billing identity of a hosted Claude session that reached the Messages proxy."""

import sqlalchemy as sa
from alembic import op

revision = "c6835d42ea91"
down_revision = "a6e9c78b1510"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_mindshub_reads", sa.Column("claude_proxy_launch_seq", sa.Integer(), nullable=True))
    for column in ("claude_proxy_account", "claude_proxy_org", "claude_proxy_origin", "claude_proxy_key_digest"):
        op.add_column("factory_mindshub_reads", sa.Column(column, sa.String(), nullable=True))


def downgrade() -> None:
    for column in ("claude_proxy_key_digest", "claude_proxy_origin", "claude_proxy_org", "claude_proxy_account"):
        op.drop_column("factory_mindshub_reads", column)
    op.drop_column("factory_mindshub_reads", "claude_proxy_launch_seq")
