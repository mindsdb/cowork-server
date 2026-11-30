"""project_repositories, and Code mode's settings as project columns

A project gains typed repository rows in a child table, keyed by project id,
and nine nullable columns for Code mode's settings. Purely additive: every
existing project keeps its id, name, display name and path, holds no
repository rows, and reads NULL settings as CodeProject's defaults.

Revision ID: 520cc442e726
Revises: c33e840ac409
Create Date: 2026-11-30 10:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "520cc442e726"
down_revision: Union[str, Sequence[str], None] = "c33e840ac409"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_SETTINGS_COLUMNS: tuple[tuple[str, sa.types.TypeEngine], ...] = (
    ("code_connections", sa.JSON()),
    ("code_environment", sa.JSON()),
    ("code_skill_sources", sa.JSON()),
    ("code_playbook", sa.JSON()),
    ("code_default_engine_id", sa.String(length=255)),
    ("code_default_model", sa.String(length=255)),
    ("code_default_reasoning_effort", sa.String(length=32)),
    ("code_permission_mode", sa.String(length=32)),
    ("code_default_workspace_mode", sa.String(length=32)),
)


def _has_table(table_name: str) -> bool:
    return table_name in sa.inspect(op.get_bind()).get_table_names()


def _has_index(table_name: str, index_name: str) -> bool:
    return index_name in {index["name"] for index in sa.inspect(op.get_bind()).get_indexes(table_name)}


def _project_columns() -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns("projects")}


def upgrade() -> None:
    # Each step is guarded: a database first built from the models already has it.
    if not _has_table("project_repositories"):
        op.create_table(
            "project_repositories",
            sa.Column("id", sa.Uuid(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
            sa.Column("modified_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
            sa.Column(
                "project_id",
                sa.Uuid(),
                sa.ForeignKey("projects.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("resource_id", sa.String(length=120), nullable=False),
            sa.Column("kind", sa.String(length=32), nullable=False),
            sa.Column("position", sa.Integer(), nullable=False),
            sa.Column("resource", sa.JSON(), nullable=False),
            sa.Column("location_key", sa.String(length=64), nullable=False),
            sa.Column("org_id", sa.String(length=36), nullable=True),
            sa.Column("created_by", sa.String(length=36), nullable=True),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("project_id", "resource_id", name="uq_project_repositories_resource_id"),
            sa.UniqueConstraint("project_id", "location_key", name="uq_project_repositories_location"),
        )
    # Guarded apart from the table: SQLite runs this DDL outside a transaction,
    # so a start killed between the two statements leaves the table without
    # its index, and the next start adds it.
    if not _has_index("project_repositories", "ix_project_repositories_org_id"):
        op.create_index("ix_project_repositories_org_id", "project_repositories", ["org_id"])

    # Plain add_column and drop_column, never batch_alter_table: batch mode
    # rebuilds the table on SQLite and loses `uq_projects_default_per_org`, an
    # expression index SQLAlchemy can't reflect (see e2b7d4f9a1c3).
    existing = _project_columns()
    for name, column_type in _SETTINGS_COLUMNS:
        if name not in existing:
            op.add_column("projects", sa.Column(name, column_type, nullable=True))


def downgrade() -> None:
    existing = _project_columns()
    for name, _ in reversed(_SETTINGS_COLUMNS):
        if name in existing:
            op.drop_column("projects", name)
    if _has_table("project_repositories"):
        if _has_index("project_repositories", "ix_project_repositories_org_id"):
            op.drop_index("ix_project_repositories_org_id", table_name="project_repositories")
        op.drop_table("project_repositories")
