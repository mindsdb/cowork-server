"""Keep the id the window gives a save from its editor, so the same save sent again lands once."""

import sqlalchemy as sa
from alembic import op

revision = "9a05bc126d3a"
down_revision = "e3005ebe55c5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("page_versions", sa.Column("save_id", sa.String()))
    op.create_index(
        "ux_page_versions_save_id", "page_versions", ["page_id", "save_id"], unique=True,
        sqlite_where=sa.text("save_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("ux_page_versions_save_id", table_name="page_versions")
    op.drop_column("page_versions", "save_id")
