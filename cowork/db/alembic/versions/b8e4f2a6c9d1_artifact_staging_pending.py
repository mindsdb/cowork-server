"""artifact_staging_pending: conversations whose artifact staging still waits for a commit

Revision ID: b8e4f2a6c9d1
Revises: 27ad57520236
Create Date: 2026-12-03 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b8e4f2a6c9d1"
down_revision: Union[str, Sequence[str], None] = "27ad57520236"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _has_table(table_name: str) -> bool:
    inspector = sa.inspect(op.get_bind())
    return table_name in inspector.get_table_names()


def upgrade() -> None:
    """Upgrade schema."""
    if _has_table("artifact_staging_pending"):
        return
    op.create_table(
        "artifact_staging_pending",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("org_id", sa.String(length=36), nullable=True),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.String(length=255), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("claimed_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("claim_token", sa.String(length=32), nullable=True),
        sa.Column("correlation_id", sa.String(length=128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        sa.Column("modified_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_artifact_staging_pending_org_id", "artifact_staging_pending", ["org_id"])
    op.create_index(
        "ix_artifact_staging_pending_conversation_id", "artifact_staging_pending", ["conversation_id"], unique=True,
    )


def downgrade() -> None:
    """Downgrade schema."""
    # A downgrade that an older migration interrupted may run this again.
    if not _has_table("artifact_staging_pending"):
        return
    op.drop_index("ix_artifact_staging_pending_conversation_id", table_name="artifact_staging_pending")
    op.drop_index("ix_artifact_staging_pending_org_id", table_name="artifact_staging_pending")
    op.drop_table("artifact_staging_pending")
