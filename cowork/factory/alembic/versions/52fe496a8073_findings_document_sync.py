"""Remember the destination, consent and common Library version of a synced findings document."""

import sqlalchemy as sa
from alembic import op

revision = "52fe496a8073"
down_revision = "c31b48d256a9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_findings_sync",
        sa.Column("page_id", sa.String(), sa.ForeignKey("library_pages.page_id", ondelete="CASCADE"), nullable=False),
        sa.Column("issue_id", sa.String(), nullable=False),
        sa.Column("document_id", sa.String(), nullable=False),
        sa.Column("destination", sa.JSON(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("common_version", sa.Integer()),
        sa.Column("remote_digest", sa.String()),
        sa.Column("last_synced_at", sa.DateTime()),
        sa.Column("pending_version", sa.Integer()),
        sa.Column("conflict_base_version", sa.Integer()),
        sa.Column("conflict_version", sa.Integer()),
        sa.Column("document_url", sa.String()),
        sa.Column("last_error", sa.String()),
        sa.PrimaryKeyConstraint("page_id", "issue_id"),
    )


def downgrade() -> None:
    op.drop_table("factory_findings_sync")
