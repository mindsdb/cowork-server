"""Link a tray send made to an ended writer to the go that reopens that writer with its notes.

Revision ID: 7c3f82a8683d
Revises: 9bf248d8e84c
"""

import sqlalchemy as sa
from alembic import op

revision = "7c3f82a8683d"
down_revision = "9bf248d8e84c"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("library_tray_sends", sa.Column("reopen_ask_id", sa.String()))


def downgrade() -> None:
    op.drop_column("library_tray_sends", "reopen_ask_id")
