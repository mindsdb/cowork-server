"""Index a work item's events and its tray sends, which its page reads as its
history, and keep the words each send carried for each of its notes.

A link written before this revision takes its note's words as the tray holds
them now, the only words the store kept. It follows ``46665f173d78``, which
descends from the send checks' revision ``ef7e5a025404``. That revision also
adds a column to ``library_tray_send_notes`` and fills it, so every store
rewrites that table in one order. The join ``db28220a71ff`` names it beside
its siblings."""

import sqlalchemy as sa
from alembic import op

revision = "a80a39d2dbaf"
down_revision = "46665f173d78"
branch_labels = None
depends_on = None

_EVENTS_INDEX = "ix_factory_events_work_item_seq"
_SENDS_INDEX = "ix_library_tray_sends_work_item"


def upgrade() -> None:
    op.create_index(_EVENTS_INDEX, "factory_events", ["user_id", "work_item_id", "seq"])
    op.create_index(_SENDS_INDEX, "library_tray_sends", ["owner_user_id", "work_item_id", "created_at"])
    op.add_column("library_tray_send_notes", sa.Column("note", sa.String()))
    op.execute(
        "UPDATE library_tray_send_notes SET note = (SELECT note FROM library_tray_notes"
        " WHERE library_tray_notes.note_id = library_tray_send_notes.note_id)"
    )


def downgrade() -> None:
    op.drop_column("library_tray_send_notes", "note")
    op.drop_index(_SENDS_INDEX, table_name="library_tray_sends")
    op.drop_index(_EVENTS_INDEX, table_name="factory_events")
