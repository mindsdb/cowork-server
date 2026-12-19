"""Remove kind overrides for Cowork projects deleted before cleanup was available."""

import sqlalchemy as sa
from alembic import op

revision = "4b02151b0a4c"
down_revision = "7ef83cb0d260"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # The public lineage owns projects and runs before Factory at desktop startup.
    # Standalone Factory databases do not have a project catalog to reconcile.
    if sa.inspect(op.get_bind()).has_table("projects"):
        op.execute("""
            DELETE FROM factory_kind_of_work_picks
            WHERE project_id IS NOT NULL AND NOT EXISTS (
                SELECT 1 FROM projects
                WHERE projects.id = replace(factory_kind_of_work_picks.project_id, '-', '')
            )
        """)


def downgrade() -> None:
    pass
