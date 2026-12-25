"""Keep the messages between a user's agents, Cowork's notices to them, and held peer messages."""

import sqlalchemy as sa
from alembic import op

revision = "f3231a553462"
down_revision = "1b4e92d78cf0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_mail",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("project_id", sa.String(255), nullable=False),
        sa.Column("from_session", sa.String(255)),
        sa.Column("to_session", sa.String(255), nullable=False),
        sa.Column("subject", sa.String(), nullable=False),
        sa.Column("body", sa.String(), nullable=False),
        sa.Column("in_reply_to", sa.String(64)),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("chain_id", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("announced_at", sa.DateTime(timezone=True)),
        sa.Column("read_at", sa.DateTime(timezone=True)),
        sa.Column("done_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("kind IN ('mail', 'notice', 'peer_message')", name="ck_factory_mail_kind"),
    )
    op.create_index("ix_factory_mail_inbox", "factory_mail", ["to_session", "read_at", "created_at"])
    op.create_index("ix_factory_mail_sent", "factory_mail", ["from_session", "to_session", "created_at"])
    op.create_index("ix_factory_mail_chain", "factory_mail", ["chain_id", "to_session"])


def downgrade() -> None:
    op.drop_table("factory_mail")
