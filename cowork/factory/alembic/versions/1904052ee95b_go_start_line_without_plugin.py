"""Keep the go's start line for an agent that runs without Cowork's skills beside its start line, so a Claude Code
relaunch that sends the go's line again can send that one when the agent runs without them."""

import sqlalchemy as sa
from alembic import op

revision = "1904052ee95b"
down_revision = "f9385735928f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("go_start_line_without_plugin", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "go_start_line_without_plugin")
