"""Drop Review's GitHub write columns from asks, now that Review's GitHub writes are reverted."""

import sqlalchemy as sa
from alembic import op

revision = "bfcf3693f440"
down_revision = "c4a7e21d9b30"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_column("asks", "review_binding")
    op.drop_column("asks", "review_write")


def downgrade() -> None:
    op.add_column("asks", sa.Column("review_write", sa.JSON(none_as_null=True), nullable=True))
    op.add_column("asks", sa.Column("review_binding", sa.JSON(none_as_null=True), nullable=True))
