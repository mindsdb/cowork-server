"""Remember expired Library action IDs after pruning their Undo details."""

import sqlalchemy as sa
from alembic import op

revision = "ec0d2ab4a98f"
down_revision = "36a851e7bac0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "library_action_keys",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("request_id", sa.String(), primary_key=True),
        sa.Column("project_id", sa.String(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("library_action_keys")
