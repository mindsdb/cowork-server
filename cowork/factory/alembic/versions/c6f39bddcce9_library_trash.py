"""Keep the time a Library page moved to the Trash, so the purge finds it."""

import sqlalchemy as sa
from alembic import op

revision = "c6f39bddcce9"
down_revision = "56817de38c73"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("library_pages", sa.Column("trashed_at", sa.DateTime(timezone=True)))
    op.create_index("ix_library_trashed", "library_pages", ["trashed_at"])


def downgrade() -> None:
    op.drop_index("ix_library_trashed", table_name="library_pages")
    op.drop_column("library_pages", "trashed_at")
