"""Keep what a coordinator's Replace click accepted, and why the start of its successor is held, on the ask."""

import sqlalchemy as sa
from alembic import op

revision = "c4d81e6a93b7"
down_revision = "feac0d64feaf"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("replace_start", sa.JSON(none_as_null=True)))


def downgrade() -> None:
    op.drop_column("asks", "replace_start")
