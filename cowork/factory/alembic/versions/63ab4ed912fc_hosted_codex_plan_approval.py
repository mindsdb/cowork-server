"""Remember the opening a hosted Codex writer received a window approval for, when each hosted process
registered, the Codex home a Codex tab runs with, and whether its process runs Codex's trust step."""

import sqlalchemy as sa
from alembic import op

revision = "63ab4ed912fc"
down_revision = "af65798f277f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_hosted_tabs", sa.Column("approved_plan_seq", sa.Integer(), nullable=True))
    op.add_column("factory_hosted_tabs", sa.Column("codex_home", sa.String(), nullable=True))
    op.add_column("factory_hosted_tabs", sa.Column("spawned_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("factory_hosted_tabs", sa.Column("trust_step", sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade() -> None:
    op.drop_column("factory_hosted_tabs", "trust_step")
    op.drop_column("factory_hosted_tabs", "spawned_at")
    op.drop_column("factory_hosted_tabs", "codex_home")
    op.drop_column("factory_hosted_tabs", "approved_plan_seq")
