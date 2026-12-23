"""Keep the first approved page version and reusable Linear image receipts."""

import sqlalchemy as sa
from alembic import op

revision = "b3ad5f1726d4"
down_revision = "14b7cf30182e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_findings_sync", sa.Column("first_upload", sa.JSON(), nullable=True))
    op.add_column("factory_findings_sync", sa.Column("image_receipts", sa.JSON(), nullable=True))


def downgrade() -> None:
    # The earlier sidecar reads every enabled row as a work item's, and a page's stops its whole pass.
    op.execute("UPDATE factory_findings_sync SET enabled = 0 WHERE json_extract(destination, '$.kind') IS NOT NULL")
    with op.batch_alter_table("factory_findings_sync") as table:
        table.drop_column("image_receipts")
        table.drop_column("first_upload")
