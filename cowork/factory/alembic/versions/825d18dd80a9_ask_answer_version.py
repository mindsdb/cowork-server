"""Keep the Library page version that wrote a page question's Inbox answer, so a save that crossed it gets it back."""

import sqlalchemy as sa
from alembic import op

revision = "825d18dd80a9"
down_revision = "7d3e5a1c9b42"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("answer_version", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "answer_version")
