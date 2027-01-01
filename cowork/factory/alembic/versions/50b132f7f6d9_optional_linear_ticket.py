"""Keep a person's choice to proceed without a Linear ticket on its work item."""

import sqlalchemy as sa
from alembic import op

revision = "50b132f7f6d9"
down_revision = ("b7d2e19c4a06", "ea6485dd20af")
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_work_items", sa.Column("no_ticket_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("factory_work_items", sa.Column("no_ticket_by", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_work_items", "no_ticket_by")
    op.drop_column("factory_work_items", "no_ticket_at")
