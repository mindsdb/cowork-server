"""Store each user's kind of work picks and the first-agent opening they saw."""

import sqlalchemy as sa
from alembic import op

revision = "625ba247c39e"
down_revision = "40e0b0680bfa"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("factory_kind_of_work_seeds", sa.Column("owner_user_id", sa.String(), primary_key=True))
    op.create_table(
        "factory_kind_of_work_picks",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=True),
        sa.Column("work_kind", sa.String(), nullable=False),
        sa.Column("harness", sa.String(), nullable=False),
        sa.Column("launch_mode", sa.String(), nullable=True),
        sa.Column("model", sa.String(), nullable=True),
        sa.Column("effort", sa.String(), nullable=True),
        sa.Column("ultracode", sa.Boolean(), nullable=False),
        sa.Column("mode", sa.String(), nullable=False),
        sa.UniqueConstraint("owner_user_id", "project_id", "work_kind", name="uq_factory_kind_project"),
    )
    op.create_index(
        "ux_factory_kind_user", "factory_kind_of_work_picks", ["owner_user_id", "work_kind"], unique=True,
        sqlite_where=sa.text("project_id IS NULL"),
    )
    op.add_column("asks", sa.Column("start_opening", sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "start_opening")
    op.drop_table("factory_kind_of_work_picks")
    op.drop_table("factory_kind_of_work_seeds")
