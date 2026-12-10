"""Reserve named development ports across Code tasks and Factory launches."""

import sqlalchemy as sa
from alembic import op

revision = "b3a911077a02"
down_revision = "b3a911077a01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_worktree_ports",
        sa.Column("key", sa.String(), primary_key=True),
        sa.Column("ask_id", sa.String(), nullable=True),
        sa.Column("opened_seq", sa.Integer(), nullable=True),
        sa.Column("session_id", sa.String(), unique=True),
        sa.Column("ports", sa.JSON(), nullable=False),
    )


def downgrade() -> None:
    # Ordinary Code also stores its assignment with its task. Factory openings
    # and writing agents keep their only durable assignment here.
    if op.get_bind().scalar(sa.text(
        "SELECT 1 FROM factory_worktree_ports WHERE ask_id IS NOT NULL OR session_id IS NOT NULL LIMIT 1"
    )):
        raise RuntimeError("Release Factory port reservations before downgrading")
    op.drop_table("factory_worktree_ports")
