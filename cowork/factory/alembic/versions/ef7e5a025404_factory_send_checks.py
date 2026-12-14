"""Follow each tray send and text send past its typing: when its next check is due, the tray's number of each
note it carries, and a text send's reading turn and answer."""

import sqlalchemy as sa
from alembic import op

revision = "ef7e5a025404"
down_revision = "a6e9c78b1510"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("library_tray_sends", sa.Column("check_due_at", sa.DateTime(timezone=True)))
    op.add_column("library_tray_send_notes", sa.Column("number", sa.Integer()))
    # A send made before the tray sent its numbers carried its notes in the tray's order.
    op.execute("UPDATE library_tray_send_notes SET number = position + 1")
    op.add_column("factory_send_records", sa.Column("check_due_at", sa.DateTime(timezone=True)))
    op.add_column("factory_send_records", sa.Column("reading_turn_index", sa.Integer()))
    op.add_column("factory_send_records", sa.Column("read_at", sa.DateTime(timezone=True)))
    op.add_column("factory_send_records", sa.Column("answered_at", sa.DateTime(timezone=True)))
    op.add_column("factory_send_records", sa.Column("resolved_at", sa.DateTime(timezone=True)))


def downgrade() -> None:
    for name in ("resolved_at", "answered_at", "read_at", "reading_turn_index", "check_due_at"):
        op.drop_column("factory_send_records", name)
    op.drop_column("library_tray_send_notes", "number")
    op.drop_column("library_tray_sends", "check_due_at")
