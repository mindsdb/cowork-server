"""Give each Factory work item an increasing number and ordered session membership."""

import sqlalchemy as sa
from alembic import op

revision = "3ac16ed1db24"
down_revision = "b724e18a53c9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_work_items",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.UniqueConstraint("owner_user_id", "number"),
        *(sa.Column(name, sa.String(), nullable=False) for name in (
            "owner_user_id", "project_id", "title", "item_type", "state", "mode",
        )),
        *(sa.Column(name, sa.String()) for name in (
            "flow_step", "agent_step", "work_kind", "branch", "notes_page_id", "combined_into", "closed_reason",
            "first_session_id", "first_launch_id",
        )),
        sa.Column("priority", sa.Integer(), nullable=False),
        sa.Column("due", sa.Date()),
        sa.Column("parts_requested", sa.Integer()),
        sa.Column("snoozed_until", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("origin", sa.JSON()),
        *(sa.Column(name, sa.JSON(), nullable=False) for name in (
            "sources", "parts", "prs", "combined_from",
        )),
        sa.Column("work_kind_fixed", sa.Boolean(), nullable=False),
        sqlite_autoincrement=True,
    )
    op.create_table(
        "factory_work_item_counters",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("last_number", sa.Integer(), nullable=False),
    )
    op.create_index("ix_factory_work_items_project_id", "factory_work_items", ["project_id"])
    op.create_table(
        "factory_work_item_members",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("work_item_id", sa.Integer(), sa.ForeignKey("factory_work_items.id", ondelete="CASCADE"), nullable=False),
        sa.Column("session_id", sa.String(), unique=True, nullable=False),
    )
    op.create_index("ix_factory_work_item_members_work_item_id", "factory_work_item_members", ["work_item_id"])

    op.create_table(
        "factory_work_item_repositories",
        sa.Column("work_item_id", sa.Integer(), sa.ForeignKey("factory_work_items.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("position", sa.Integer(), primary_key=True),
        sa.Column("resource_id", sa.String(), nullable=False),
        sa.Column("repo", sa.String(), nullable=False),
        sa.Column("base_branch", sa.String(), nullable=False),
        sa.Column("branch_created_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("work_item_id", "resource_id"),
    )
    op.create_table(
        "factory_work_item_prompts",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("member_id", sa.Integer(), sa.ForeignKey("factory_work_item_members.id", ondelete="CASCADE"), nullable=False),
        sa.Column("launch_id", sa.String(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("saved_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("member_id", "launch_id"),
    )


def downgrade() -> None:
    op.drop_table("factory_work_item_prompts")
    op.drop_table("factory_work_item_repositories")
    op.drop_table("factory_work_item_members")
    op.drop_table("factory_work_item_counters")
    op.drop_table("factory_work_items")
