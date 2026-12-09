"""Record which fields a work item event could only preview."""

import sqlalchemy as sa
from alembic import op

revision = "5de9f63b8021"
down_revision = "3ac16ed1db24"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_events", sa.Column("partial_fields", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_events", "partial_fields")
