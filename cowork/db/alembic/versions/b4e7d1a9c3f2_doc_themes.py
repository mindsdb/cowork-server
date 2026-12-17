"""doc_theme: a person's saved doc appearance themes

One row per saved theme: its name and the five values a doc's theme holds
(cowork.docs.theme). Rows are the person's own: user_id is their id, or the
desktop's one person (LOCAL_PERSON_ID, the nil UUID). org_id is the org or
partition where settings are partitioned, else NULL, so a partial unique
index keeps no-org names unique per person too (NULLs are distinct in the
org-keyed constraint). name_key is the trimmed, case-folded name, set by the
service.

Revision ID: b4e7d1a9c3f2
Revises: 3d7e9f1a2b4c
Create Date: 2026-12-14 12:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "b4e7d1a9c3f2"
down_revision: Union[str, Sequence[str], None] = "3d7e9f1a2b4c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_NO_ORG = sa.text("org_id IS NULL")


def _has_table(table_name: str) -> bool:
    return table_name in sa.inspect(op.get_bind()).get_table_names()


def upgrade() -> None:
    """Skipped where a database created from the models has the table."""
    if _has_table("doc_theme"):
        return
    op.create_table(
        "doc_theme",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        sa.Column("modified_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        sa.Column("org_id", sa.Uuid(), nullable=True),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=40), nullable=False),
        sa.Column("name_key", sa.String(length=120), nullable=False),
        sa.Column("font", sa.String(length=16), nullable=False),
        sa.Column("text", sa.String(length=7), nullable=True),
        sa.Column("background", sa.String(length=7), nullable=True),
        sa.Column("page_width", sa.Integer(), nullable=False),
        sa.Column("tabs", sa.String(length=16), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("org_id", "user_id", "name_key", name="uq_doc_theme_org_user_name"),
    )
    op.create_index("ix_doc_theme_org_id", "doc_theme", ["org_id"])
    op.create_index(
        "uq_doc_theme_user_name_no_org",
        "doc_theme",
        ["user_id", "name_key"],
        unique=True,
        postgresql_where=_NO_ORG,
        sqlite_where=_NO_ORG,
    )


def downgrade() -> None:
    """Forgets every saved theme. Docs keep the themes they carry."""
    if _has_table("doc_theme"):
        op.drop_table("doc_theme")
