"""Keep the Project's extra folder that stopped a go beside the reopened ask's launch failure reason, so its card can
name the folder."""

import sqlalchemy as sa
from alembic import op

revision = "b452265957dc"
down_revision = "e6a6db0fb956"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("launch_failure_folder", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "launch_failure_folder")
