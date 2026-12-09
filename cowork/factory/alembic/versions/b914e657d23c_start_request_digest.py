"""Keep the original click identity on the Start box's proposal."""

import sqlalchemy as sa
from alembic import op


revision = "b914e657d23c"
down_revision = "f3231a553462"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("start_request_digest", sa.String(64), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "start_request_digest")
