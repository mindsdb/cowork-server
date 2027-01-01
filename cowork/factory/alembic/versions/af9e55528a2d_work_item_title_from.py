"""Record who a work item's title came from, so a source's title replaces only one Factory made."""

import sqlalchemy as sa
from alembic import op

revision = "af9e55528a2d"
down_revision = "348ce4e0906f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Every title from before this column stays, whoever wrote it.
    op.add_column("factory_work_items", sa.Column("title_from", sa.String(), nullable=False, server_default="person"))


def downgrade() -> None:
    op.drop_column("factory_work_items", "title_from")
