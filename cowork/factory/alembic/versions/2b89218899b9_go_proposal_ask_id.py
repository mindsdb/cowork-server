"""Name the coordinator proposal whose card's Start recorded a hand-off's go."""

import sqlalchemy as sa
from alembic import op


revision = "2b89218899b9"
down_revision = "c1a4785b6d20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("go_proposal_ask_id", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "go_proposal_ask_id")
