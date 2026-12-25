"""Keep the Library page a Start lets its first agent update, on the Start's ask and that agent's record."""

import sqlalchemy as sa
from alembic import op

revision = "815a491c0012"
down_revision = "36799acc299a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("update_page_id", sa.String(), nullable=True))
    op.add_column("factory_session_records", sa.Column("update_page_id", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_session_records", "update_page_id")
    op.drop_column("asks", "update_page_id")
