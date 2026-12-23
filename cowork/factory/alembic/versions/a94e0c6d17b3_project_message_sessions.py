"""Store the Claude Code sessions each Project's agents may message, each allowed send, and each message's delivery."""

import sqlalchemy as sa
from alembic import op

revision = "a94e0c6d17b3"
down_revision = "c31b48d256a9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_project_message_sessions",
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("names", sa.JSON(), nullable=False),
    )
    op.create_table(
        "factory_session_send_decisions",
        sa.Column("session_id", sa.String(255), primary_key=True),
        sa.Column("tool_use_id", sa.String(255), primary_key=True),
        sa.Column("target_name", sa.String(255), nullable=False),
        sa.Column("target_socket", sa.String(255), nullable=False),
    )
    op.add_column("factory_mail", sa.Column("peer_msg_id", sa.String(255), nullable=True))
    op.add_column("factory_mail", sa.Column("delivery", sa.String(16), nullable=True))


def downgrade() -> None:
    # The older build's Agents row knows no such line, so it couldn't read the row.
    op.execute(
        "UPDATE factory_session_rows SET projection = json_set(projection, '$.line_code', 'working')"
        " WHERE json_extract(projection, '$.line_code') = 'stopped_then_peer_message'"
    )
    op.drop_column("factory_mail", "delivery")
    op.drop_column("factory_mail", "peer_msg_id")
    op.drop_table("factory_session_send_decisions")
    op.drop_table("factory_project_message_sessions")
