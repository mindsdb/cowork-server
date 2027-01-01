"""Persist the subject and purpose of each agent hand-off."""

import sqlalchemy as sa
from alembic import op


revision = "7a9e821c4f06"
down_revision = "9eb5813cef6f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("handoff", sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "handoff")
