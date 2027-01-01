"""Remember which base branch a Factory worktree was prepared from."""

import sqlalchemy as sa
from alembic import op

revision = "e05cd261c9df"
down_revision = "6d90470f318a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_worktrees", sa.Column("base_branch", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_worktrees", "base_branch")
