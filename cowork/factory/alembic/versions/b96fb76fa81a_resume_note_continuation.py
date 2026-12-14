"""Remember the preceding launch for a new session started from its resume note."""

import sqlalchemy as sa
from alembic import op

revision = "b96fb76fa81a"
down_revision = "3c7a9e1d5b20"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("note_continuation", sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    # An older launcher cannot honor an outstanding continuation's identity.
    op.execute("UPDATE asks SET state = 'withdrawn' WHERE note_continuation IS NOT NULL AND go_used_at IS NULL")
    op.drop_column("asks", "note_continuation")
