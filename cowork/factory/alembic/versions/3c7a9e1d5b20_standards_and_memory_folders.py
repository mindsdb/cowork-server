"""Record where a standard's version came from, and keep Claude Code's memory folder per owner and project.

The downgrade first deletes the rows only this revision's code reads: every outside-edit card on a standard and
every standard's version. The code before it parses neither, and its state read fails on an open card whose scope
is ``standards``.
"""

import sqlalchemy as sa
from alembic import op

revision = "3c7a9e1d5b20"
down_revision = "38b1a02451e9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_memory_slot_versions", sa.Column("source_name", sa.String(), nullable=True))
    op.create_table(
        "factory_memory_folders",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("project_key", sa.String(), primary_key=True),
        sa.Column("path", sa.String(), nullable=False),
    )


def downgrade() -> None:
    op.execute(
        "DELETE FROM asks WHERE kind = 'memory_change' AND json_extract(memory_change, '$.scope') = 'standards'"
    )
    op.execute("DELETE FROM factory_memory_slot_versions WHERE project_key = 'standards'")
    op.drop_table("factory_memory_folders")
    op.drop_column("factory_memory_slot_versions", "source_name")
