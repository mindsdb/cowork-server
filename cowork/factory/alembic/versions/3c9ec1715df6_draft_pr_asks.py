"""Store a draft PR ask's push and PR on its ask."""

import sqlalchemy as sa
from alembic import op


revision = "3c9ec1715df6"
down_revision = "a6e9c78b1510"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("draft_pr", sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "draft_pr")
