"""Keep an ask that a restart, a quit or the ten-minute limit cut off as a kept card: the card's copy and its
original's id on the ask, the card a send record's line answers, and when desktop main hung a quitting process up."""

import sqlalchemy as sa
from alembic import op

revision = "b7e3c9a41d52"
down_revision = "e7c4b1a95d32"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("kept", sa.JSON(none_as_null=True)))
    op.add_column("asks", sa.Column("kept_from", sa.String()))
    op.create_index("ux_asks_kept_from", "asks", ["kept_from"], unique=True,
                    sqlite_where=sa.text("kept_from IS NOT NULL"))
    op.add_column("factory_send_records", sa.Column("ask_id", sa.String()))
    op.add_column("factory_hosted_exits", sa.Column("hung_up_at", sa.DateTime(timezone=True)))


def downgrade() -> None:
    op.drop_column("factory_hosted_exits", "hung_up_at")
    op.drop_column("factory_send_records", "ask_id")
    op.drop_index("ux_asks_kept_from", table_name="asks")
    op.drop_column("asks", "kept_from")
    op.drop_column("asks", "kept")
