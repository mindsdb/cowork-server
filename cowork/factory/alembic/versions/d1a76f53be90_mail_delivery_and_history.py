"""Bound each direction of peer mail history and remember the exact manually delivered batch."""

import sqlalchemy as sa
from alembic import op

revision = "d1a76f53be90"
down_revision = "94b07d8f1ce2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_send_records", sa.Column("mail_ids", sa.JSON(), nullable=True))
    op.add_column("factory_mail", sa.Column("manually_delivered_at", sa.DateTime(timezone=True), nullable=True))
    visible = sa.text("kind IN ('mail', 'peer_message') AND to_session <> 'user'")
    op.create_index("ix_factory_mail_history_incoming", "factory_mail",
                    ["user_id", "project_id", "to_session", "created_at", "id"], sqlite_where=visible)
    op.create_index("ix_factory_mail_history_outgoing", "factory_mail",
                    ["user_id", "project_id", "from_session", "created_at", "id"], sqlite_where=visible)


def downgrade() -> None:
    op.drop_index("ix_factory_mail_history_outgoing", table_name="factory_mail")
    op.drop_index("ix_factory_mail_history_incoming", table_name="factory_mail")
    op.drop_column("factory_mail", "manually_delivered_at")
    op.drop_column("factory_send_records", "mail_ids")
