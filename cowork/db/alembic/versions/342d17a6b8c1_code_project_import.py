"""Preserve legacy Code project and resource IDs, import history and notice.

Revision ID: 342d17a6b8c1
Revises: 520cc442e726
"""
import sqlalchemy as sa
from alembic import op

revision = "342d17a6b8c1"
down_revision = "520cc442e726"
branch_labels = None
depends_on = None


_IDENTIFIER_COLUMNS = ("code_default_engine_id", "code_default_model")


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        for name in _IDENTIFIER_COLUMNS:
            op.alter_column("projects", name, type_=sa.String(), existing_nullable=True)
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("code_project_import_state"):
        op.create_table(
            "code_project_import_state",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("imported_count", sa.Integer(), nullable=False),
            sa.Column("notice_claimed", sa.Boolean(), nullable=False),
        )
    if not inspector.has_table("code_project_import_files"):
        op.create_table(
            "code_project_import_files",
            sa.Column("filename", sa.String(), primary_key=True),
            sa.Column("imported", sa.Boolean(), nullable=False),
        )
    if not inspector.has_table("code_project_aliases"):
        op.create_table(
            "code_project_aliases",
            sa.Column("legacy_id", sa.String(), primary_key=True),
            sa.Column("legacy_uuid", sa.Uuid(), nullable=True),
            sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False),
            sa.Column("resource_ids", sa.JSON(), nullable=False),
            sa.Column("preferred", sa.Boolean(), nullable=False),
            sa.Column("collision", sa.Boolean(), nullable=False),
            sa.Column("imported_at", sa.DateTime(timezone=True), nullable=False),
        )
    indexes = {item["name"] for item in inspector.get_indexes("code_project_aliases")}
    for column in ("legacy_uuid", "project_id"):
        index = f"ix_code_project_aliases_{column}"
        if index not in indexes:
            op.create_index(index, "code_project_aliases", [column])


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        # An explicit cast back to varchar(255) can silently truncate text.
        # Refuse the downgrade before any DDL if an imported setting needs
        # the wider column. An updater rollback restores its pre-import DB.
        connection = op.get_bind()
        too_long = connection.execute(sa.text(
            "SELECT 1 FROM projects WHERE length(code_default_engine_id) > 255 "
            "OR length(code_default_model) > 255 LIMIT 1"
        )).first()
        if too_long:
            raise RuntimeError("Cannot downgrade while imported Code engine or model IDs exceed 255 characters")
        for name in _IDENTIFIER_COLUMNS:
            op.alter_column("projects", name, type_=sa.String(255), existing_nullable=True)
    inspector = sa.inspect(op.get_bind())
    for table in ("code_project_aliases", "code_project_import_files", "code_project_import_state"):
        if inspector.has_table(table):
            op.drop_table(table)
