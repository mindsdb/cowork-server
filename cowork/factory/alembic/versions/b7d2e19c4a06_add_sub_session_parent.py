"""Record the agent that a sub-session was started from."""

import sqlalchemy as sa
from alembic import op

revision = "b7d2e19c4a06"
down_revision = "feac0d64feaf"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_session_records", sa.Column("parent_session_id", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_session_records", "parent_session_id")
