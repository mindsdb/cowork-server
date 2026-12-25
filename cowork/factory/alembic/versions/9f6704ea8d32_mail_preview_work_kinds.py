"""Add the per-kind seed record to stores that previously ran a mail preview."""

import sqlalchemy as sa
from alembic import op

revision = "9f6704ea8d32"
down_revision = "c9df607abc41"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # A preview stamp can predate the published seed migration that now precedes mail.
    columns = sa.inspect(op.get_bind()).get_columns("factory_kind_of_work_seeds")
    if "kinds" not in {column["name"] for column in columns}:
        op.get_context().script.get_revision("7e41c2a9d5f3").module.upgrade()


def downgrade() -> None:
    """The canonical parent already records seeded kinds."""
