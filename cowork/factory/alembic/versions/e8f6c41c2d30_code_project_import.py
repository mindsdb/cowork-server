"""Preserve legacy desktop Code Project IDs, import history and the first-launch notice.

Revision ID: e8f6c41c2d30
Revises: 34ce8cd63dfd
"""
import sqlalchemy as sa
from alembic import op

revision = "e8f6c41c2d30"
down_revision = "34ce8cd63dfd"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_code_project_import_state",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("imported_count", sa.Integer(), nullable=False),
        sa.Column("notice_claimed", sa.Boolean(), nullable=False),
    )
    op.create_table(
        "factory_code_project_import_files",
        sa.Column("filename", sa.String(), primary_key=True),
        sa.Column("imported", sa.Boolean(), nullable=False),
    )
    op.create_table(
        "factory_code_project_aliases",
        sa.Column("legacy_id", sa.String(), primary_key=True),
        sa.Column("legacy_uuid", sa.Uuid(), nullable=True),
        sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False),
        sa.Column("resource_ids", sa.JSON(), nullable=False),
        sa.Column("preferred", sa.Boolean(), nullable=False),
        sa.Column("collision", sa.Boolean(), nullable=False),
        sa.Column("imported_at", sa.DateTime(timezone=True), nullable=False),
    )
    for column in ("legacy_uuid", "project_id"):
        op.create_index(f"ix_factory_code_project_aliases_{column}", "factory_code_project_aliases", [column])


def downgrade() -> None:
    op.drop_table("factory_code_project_aliases")
    op.drop_table("factory_code_project_import_files")
    op.drop_table("factory_code_project_import_state")
