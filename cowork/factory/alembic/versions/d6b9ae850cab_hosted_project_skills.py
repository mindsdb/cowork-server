"""Remember when an authenticated hosted process started without its Factory skills."""

import sqlalchemy as sa
from alembic import op

revision = "d6b9ae850cab"
down_revision = "8e2d9c5a714b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_hosted_tabs", sa.Column("project_skills_off", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("factory_events", sa.Column("skill_bundle_digest", sa.String(64), nullable=True))


def downgrade() -> None:
    op.drop_column("factory_events", "skill_bundle_digest")
    op.drop_column("factory_hosted_tabs", "project_skills_off")
