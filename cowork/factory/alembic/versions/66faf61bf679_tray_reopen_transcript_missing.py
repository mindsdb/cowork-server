"""Stamp a tray send waiting on its ended writer's reopen when desktop main's check found that writer's conversation
file gone, so that send's Reopen turns off until its next go.

Revision ID: 66faf61bf679
Revises: 977e2f33a454
"""

import sqlalchemy as sa
from alembic import op

revision = "66faf61bf679"
down_revision = "977e2f33a454"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "library_tray_sends", sa.Column("reopen_transcript_missing_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("library_tray_sends", "reopen_transcript_missing_at")
