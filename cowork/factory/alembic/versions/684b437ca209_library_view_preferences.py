"""Remember the user's Library view and each project's work-item selection."""

import sqlalchemy as sa
from alembic import op

revision = "684b437ca209"
down_revision = "57afeaea861c"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_library_views",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("unread_only", sa.Boolean(), nullable=False),
        sa.Column("kind_tab", sa.String(), nullable=False),
    )
    op.create_table(
        "factory_library_work_item_filters",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("project_id", sa.String(), primary_key=True),
        sa.Column("work_item_id", sa.String(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factory_library_work_item_filters")
    op.drop_table("factory_library_views")
