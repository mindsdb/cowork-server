"""Remember the folders a Claude Code process asks to trust when it starts, as its spawn receipt names them."""

import sqlalchemy as sa
from alembic import op

revision = "f9385735928f"
down_revision = "c41d7e2a9b6f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "factory_hosted_tabs", sa.Column("trust_folders", sa.JSON(), nullable=False, server_default=sa.text("'[]'")),
    )


def downgrade() -> None:
    op.drop_column("factory_hosted_tabs", "trust_folders")
