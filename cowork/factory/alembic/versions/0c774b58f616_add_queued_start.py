"""Keep the person's Start of a next agent whose folder another agent still works in on its open ask."""

import sqlalchemy as sa
from alembic import op

revision = "0c774b58f616"
down_revision = ("b7d2e19c4a06", "ea6485dd20af")
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("queued_start", sa.JSON(none_as_null=True)))


def downgrade() -> None:
    op.drop_column("asks", "queued_start")
