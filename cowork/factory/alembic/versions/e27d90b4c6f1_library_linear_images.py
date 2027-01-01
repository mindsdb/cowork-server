"""Keep the images Linear shows for a page, and the image a failed sync names."""

import sqlalchemy as sa
from alembic import op

revision = "e27d90b4c6f1"
down_revision = "b3ad5f1726d4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_findings_sync", sa.Column("sent_images", sa.JSON(), nullable=True))
    op.add_column("factory_findings_sync", sa.Column("error_image", sa.String(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("factory_findings_sync") as table:
        table.drop_column("error_image")
        table.drop_column("sent_images")
