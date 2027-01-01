"""Remember each hand-off recorded in a work item's findings document."""

from alembic import op
import sqlalchemy as sa

revision = "14b7cf30182e"
down_revision = "52fe496a8073"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_findings_handoffs",
        sa.Column("page_id", sa.String(), sa.ForeignKey("library_pages.page_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("handoff_id", sa.String(), primary_key=True),
        sa.Column("signed_plan_version", sa.Integer()),
    )


def downgrade() -> None:
    op.drop_table("factory_findings_handoffs")
