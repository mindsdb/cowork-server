"""Keep the number of notes each Library tray send carried, so a note removed from the tray later still counts."""

import sqlalchemy as sa
from alembic import op

revision = "9983229dba77"
down_revision = "e3005ebe55c5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("library_tray_sends", sa.Column("note_count", sa.Integer(), nullable=False, server_default="0"))
    # A stored send counts the notes it still carries; one whose note the user already removed counts one less.
    op.execute(
        "UPDATE library_tray_sends SET note_count = (SELECT COUNT(*) FROM library_tray_send_notes"
        " WHERE library_tray_send_notes.send_id = library_tray_sends.send_id)"
    )


def downgrade() -> None:
    op.drop_column("library_tray_sends", "note_count")
