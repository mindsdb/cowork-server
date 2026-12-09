"""Keep the order in which Factory accepts Claude managed settings across launches."""

import sqlalchemy as sa
from alembic import op

revision = "1fe29c6f08ab"
down_revision = "0584b2e637c0"
branch_labels = None
depends_on = None

_TABLE = "factory_claude_managed_settings"
_INDEX = "ix_factory_claude_settings_receipt_order"


def upgrade() -> None:
    # Existing launch timestamps cannot reconstruct the order in which different clients reported.
    op.add_column(_TABLE, sa.Column("receipt_order", sa.Integer(), nullable=True))
    op.create_index(_INDEX, _TABLE, ["receipt_order"], unique=True)


def downgrade() -> None:
    op.drop_index(_INDEX, table_name=_TABLE)
    op.drop_column(_TABLE, "receipt_order")
