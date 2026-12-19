"""Keep each page's tray notes, the sends that carry them to the page's writer, and each send's notes."""

import sqlalchemy as sa
from alembic import op

revision = "e3005ebe55c5"
down_revision = "a8a2d513503f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "library_tray_notes",
        sa.Column("note_id", sa.String(), primary_key=True),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=False),
        sa.Column(
            "page_id", sa.String(), sa.ForeignKey("library_pages.page_id", ondelete="CASCADE"), nullable=False,
        ),
        sa.Column("request_id", sa.String(), nullable=False),
        sa.Column("anchor", sa.JSON(), nullable=False),
        sa.Column("note", sa.String()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_library_tray_notes_request", "library_tray_notes", ["owner_user_id", "request_id"])
    op.create_index("ix_library_tray_notes_page", "library_tray_notes", ["page_id", "created_at"])
    op.create_table(
        "library_tray_sends",
        sa.Column("send_id", sa.String(), primary_key=True),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=False),
        sa.Column(
            "page_id", sa.String(), sa.ForeignKey("library_pages.page_id", ondelete="CASCADE"), nullable=False,
        ),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("agent_name", sa.String(), nullable=False),
        sa.Column("harness", sa.String(), nullable=False),
        sa.Column("work_item_id", sa.String()),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("reason", sa.String()),
        sa.Column("writer_state", sa.String()),
        sa.Column("inline", sa.Boolean(), nullable=False),
        sa.Column("parts", sa.JSON(), nullable=False),
        sa.Column("spans", sa.JSON(), nullable=False),
        sa.Column("delivery_result", sa.String()),
        sa.Column("delivery_reason", sa.String()),
        sa.Column("read_at", sa.DateTime(timezone=True)),
        sa.Column("reading_turn_index", sa.Integer()),
        sa.Column("reading_prompt_id", sa.String()),
        sa.Column("answered_at", sa.DateTime(timezone=True)),
        sa.Column("reply", sa.String()),
        sa.Column("answered_version", sa.Integer()),
        sa.Column("resolved_at", sa.DateTime(timezone=True)),
        sa.Column("taken_back_at", sa.DateTime(timezone=True)),
        sa.Column("taken_back_evidence", sa.String()),
        sa.Column("entered_at", sa.DateTime(timezone=True)),
        sa.Column("relayed_at", sa.DateTime(timezone=True)),
        sa.Column("hooks_running_at", sa.DateTime(timezone=True)),
        sa.Column("hooks_done_at", sa.DateTime(timezone=True)),
        sa.Column("closed_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_library_tray_sends_page", "library_tray_sends", ["page_id", "created_at"])
    op.create_index("ix_library_tray_sends_recipient", "library_tray_sends", ["session_id", "state"])
    op.create_table(
        "library_tray_send_notes",
        sa.Column(
            "send_id", sa.String(), sa.ForeignKey("library_tray_sends.send_id", ondelete="CASCADE"), primary_key=True,
        ),
        sa.Column(
            "note_id", sa.String(), sa.ForeignKey("library_tray_notes.note_id", ondelete="CASCADE"), primary_key=True,
        ),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("resolved_version", sa.Integer(), nullable=False),
        sa.Column("line", sa.Integer(), nullable=False),
    )
    op.create_index("ix_library_tray_send_notes_note", "library_tray_send_notes", ["note_id"])


def downgrade() -> None:
    op.drop_table("library_tray_send_notes")
    op.drop_table("library_tray_sends")
    op.drop_table("library_tray_notes")
