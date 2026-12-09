"""Recheck terminal CI once on each closed or merged pull request."""

from alembic import op


revision = "1b4e92d78cf0"
down_revision = "ca6514f5cb7e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Older workers could keep a pre-closure CI timestamp after a failed final read.
    # Retain the displayed result and give each closed or merged PR one fresh read.
    op.execute("UPDATE factory_pull_requests SET ci_updated_at = NULL WHERE state IN ('closed', 'merged')")


def downgrade() -> None:
    pass
