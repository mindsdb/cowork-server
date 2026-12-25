"""Keep the current writer's estimate wording and the wording shown on each plan."""

import sqlalchemy as sa
from alembic import op

revision = "7d89e1c4f60b"
down_revision = "db28220a71ff"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_work_item_members", sa.Column("estimate_text", sa.String(), nullable=True))
    op.add_column("asks", sa.Column("estimate_text", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "estimate_text")
    op.drop_column("factory_work_item_members", "estimate_text")
