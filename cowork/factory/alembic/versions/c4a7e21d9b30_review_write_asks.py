"""Keep Review's GitHub write on its ask, with the private binding its approval is for."""

import sqlalchemy as sa
from alembic import op

revision = "c4a7e21d9b30"
down_revision = "b7e3c9a41d52"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("review_write", sa.JSON(none_as_null=True), nullable=True))
    op.add_column("asks", sa.Column("review_binding", sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "review_binding")
    op.drop_column("asks", "review_write")
