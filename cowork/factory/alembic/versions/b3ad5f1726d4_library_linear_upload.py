"""Keep the first approved page version and reusable Linear image receipts."""

import sqlalchemy as sa
from alembic import op

revision = "b3ad5f1726d4"
down_revision = "a41be6fc347a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_findings_sync", sa.Column("first_upload", sa.JSON(), nullable=True))
    op.add_column("factory_findings_sync", sa.Column("image_receipts", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("factory_findings_sync") as table:
        table.drop_column("image_receipts")
        table.drop_column("first_upload")
