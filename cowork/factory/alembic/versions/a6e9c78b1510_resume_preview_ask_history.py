"""Add ask history to stores stamped by the resume preview before history merged."""

import sqlalchemy as sa
from alembic import op

revision = "a6e9c78b1510"
down_revision = "2c6ada978541"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = sa.inspect(op.get_bind()).get_columns("asks")
    if "closed_at" not in {column["name"] for column in columns}:
        op.get_context().script.get_revision("59b0e7267f2f").module.upgrade()


def downgrade() -> None:
    """The canonical parent already includes ask history."""
