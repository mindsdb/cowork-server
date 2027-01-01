"""Remember Library submissions and the verified identity of each attached file."""

import sqlalchemy as sa
from alembic import op

revision = "05cefcba6201"
down_revision = "c82c4fc193fe"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "library_source_requests",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("request_id", sa.String(), primary_key=True),
        sa.Column("fingerprint", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("work_item_id", sa.String()),
        sa.Column("page_id", sa.String(), sa.ForeignKey("library_pages.page_id", ondelete="CASCADE"), unique=True),
        sa.Column("file_name", sa.String()),
        sa.Column("file_sha256", sa.String()),
        sa.Column("stage_name", sa.String()),
        sa.Column("directory_path", sa.String()),
        sa.Column("directory_device", sa.String()),
        sa.Column("directory_inode", sa.String()),
        sa.Column("attachment", sa.JSON(none_as_null=True)),
    )


def downgrade() -> None:
    op.drop_table("library_source_requests")
