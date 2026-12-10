"""Save each work item's cost line on its rollup once its outcome is set."""

import sqlalchemy as sa
from alembic import op

revision = "2e27ac377fca"
down_revision = "91ce472d89ce"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_work_item_rollups", sa.Column("cost_line", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_work_item_rollups", "cost_line")
