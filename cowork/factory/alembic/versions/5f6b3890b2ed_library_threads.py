"""Keep a Library thread independently of each send that carries its replies."""

import sqlalchemy as sa
from alembic import op

revision = "5f6b3890b2ed"
down_revision = "977e2f33a454"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A send with no thread row remains its own root. No old notes or deliveries need copying.
    op.create_table(
        "library_threads",
        sa.Column("thread_id", sa.String(), primary_key=True),
        sa.Column("page_id", sa.String(), sa.ForeignKey("library_pages.page_id", ondelete="CASCADE"), nullable=False),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("anchor", sa.JSON(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("resolved_at_reopen", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("comment", sa.String()),
        sa.Column("request_id", sa.String()),
        sa.Column("original_anchor", sa.JSON(none_as_null=True)),
        sa.UniqueConstraint("owner_user_id", "request_id", name="uq_library_thread_request"),
        sa.CheckConstraint("state IN ('open', 'orphaned', 'resolved')", name="ck_library_thread_state"),
    )
    op.create_index("ix_library_threads_page", "library_threads", ["page_id", "created_at"])
    op.create_table(
        "library_thread_replies",
        sa.Column("send_id", sa.String(), sa.ForeignKey("library_tray_sends.send_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("thread_id", sa.String(), sa.ForeignKey("library_threads.thread_id", ondelete="CASCADE"), nullable=False),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("request_id", sa.String(), nullable=False),
        sa.Column("text", sa.String(), nullable=False),
        sa.Column("recipient", sa.String(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.UniqueConstraint("owner_user_id", "request_id", name="uq_library_thread_reply_request"),
        sa.UniqueConstraint("thread_id", "revision", name="uq_library_thread_reply_revision"),
    )


def downgrade() -> None:
    # The previous sidecar treats an uncarried tray note as unsent. Complete open
    # replies first so a later return cannot expose the conversation's snapshot.
    connection = op.get_bind()
    open_replies = connection.execute(sa.text("""
        SELECT 1 FROM library_thread_replies r JOIN library_tray_sends s ON s.send_id = r.send_id
        WHERE s.state NOT IN ('returned', 'resolved') LIMIT 1
    """)).first()
    if open_replies:
        raise RuntimeError("Resolve or remove outstanding Library thread replies before downgrading")
    # Rollback connections disable FK cascades. Keep the delivered send and its
    # settled history and remove both links and note rows only for returned replies.
    returned_notes = """SELECT n.note_id FROM library_tray_notes n
        WHERE n.request_id LIKE 'reply:%' AND NOT EXISTS (
            SELECT 1 FROM library_tray_send_notes l JOIN library_tray_sends s ON s.send_id = l.send_id
            WHERE l.note_id = n.note_id AND s.state != 'returned'
        )"""
    op.execute(f"DELETE FROM library_tray_send_notes WHERE note_id IN ({returned_notes})")
    op.execute(f"DELETE FROM library_tray_notes WHERE note_id IN ({returned_notes})")
    op.drop_table("library_thread_replies")
    op.drop_table("library_threads")
