"""Keep each text send desktop main queues for a hosted tab, the user's text from Chat or the coordinator's panel,
and the attempt id of the release that moved a Library tray send to typing."""

import sqlalchemy as sa
from alembic import op

revision = "b4e7d2a91c06"
down_revision = "9983229dba77"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_send_records",
        sa.Column("record_id", sa.String(), primary_key=True),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("agent_name", sa.String(), nullable=False),
        sa.Column("harness", sa.String(), nullable=False),
        sa.Column("box", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("reason", sa.String()),
        sa.Column("text", sa.String()),
        sa.Column("text_sha256", sa.String()),
        sa.Column("text_length", sa.Integer()),
        sa.Column("writer_state", sa.String()),
        sa.Column("launch_seq", sa.Integer(), nullable=False),
        sa.Column("typed_at", sa.DateTime(timezone=True)),
        sa.Column("taken_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("written_at", sa.DateTime(timezone=True)),
        sa.Column("records_deleted_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_factory_send_records_owner", "factory_send_records", ["owner_user_id", "state", "created_at"])
    op.create_index("ix_factory_send_records_session", "factory_send_records", ["session_id", "state"])
    op.add_column("library_tray_sends", sa.Column("release_attempt_id", sa.String()))


def downgrade() -> None:
    op.drop_column("library_tray_sends", "release_attempt_id")
    op.drop_table("factory_send_records")
