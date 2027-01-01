"""Keep a thread's matched position, opening message and explicit recipient choice."""

import json

import sqlalchemy as sa
from alembic import op

revision = "c81f69db204a"
down_revision = "5f6b3890b2ed"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("library_tray_sends", sa.Column("reply_at", sa.DateTime(timezone=True)))
    op.execute("UPDATE library_tray_sends SET reply_at = answered_at WHERE reply IS NOT NULL")
    op.add_column("library_threads", sa.Column("matched_version", sa.Integer()))
    op.add_column("library_threads", sa.Column("matched_line", sa.Integer()))
    op.add_column("library_threads", sa.Column("opening_text", sa.String()))
    op.add_column("library_thread_replies", sa.Column("to_explicit", sa.Boolean()))
    # Capture the original send while all surviving carried notes still exist. Later
    # deletion of a returned tray note must leave the materialized conversation intact.
    op.execute("""
        UPDATE library_threads SET opening_text = (
            SELECT coalesce(group_concat(part, char(10) || char(10)), '') FROM (
                SELECT s.summary AS part, -1 AS position FROM library_tray_sends s
                    WHERE s.send_id = library_threads.thread_id
                UNION ALL
                SELECT l.note AS part, l.position AS position FROM library_tray_send_notes l
                    WHERE l.send_id = library_threads.thread_id
                ORDER BY position
            ) WHERE part IS NOT NULL AND part != ''
        ) WHERE thread_id IN (SELECT send_id FROM library_tray_sends)
    """)
    # An older store may already have lost one of the links. Inline sends retain
    # the exact user-authored spans separately from page quotations and commands.
    connection = op.get_bind()
    incomplete = connection.execute(sa.text("""
        SELECT s.send_id, s.parts, s.spans FROM library_tray_sends s
        JOIN library_threads t ON t.thread_id = s.send_id
        WHERE s.inline AND s.note_count > (
            SELECT count(*) FROM library_tray_send_notes l WHERE l.send_id = s.send_id
        )
    """))
    for send_id, parts, spans in incomplete:
        message = "".join(part["text"] for part in json.loads(parts))
        words = [message[span["start"]:span["end"]] for span in json.loads(spans) if span["origin"] == "typed"]
        if words:
            connection.execute(sa.text("UPDATE library_threads SET opening_text = :text WHERE thread_id = :id"),
                               {"id": send_id, "text": "\n\n".join(words)})


def downgrade() -> None:
    op.drop_column("library_tray_sends", "reply_at")
    op.drop_column("library_thread_replies", "to_explicit")
    op.drop_column("library_threads", "opening_text")
    op.drop_column("library_threads", "matched_line")
    op.drop_column("library_threads", "matched_version")
