"""Record which kinds of work each user's picks were seeded with, so a kind added later gets its row once.

An owner seeded before this revision received the twelve kinds Factory shipped then. A row the owner removed
since stays removed: the seed records the kind, not the row.
"""

import json

import sqlalchemy as sa
from alembic import op

revision = "7e41c2a9d5f3"
down_revision = "ca86e8fbff19"
branch_labels = None
depends_on = None

#: The kinds every seed before this revision installed.
_SEEDED_BEFORE = (
    "feature", "small_fix", "debug", "pr_review", "refactor", "tests", "docs",
    "dependency_update", "security", "ops", "architecture", "general",
)


def upgrade() -> None:
    with op.batch_alter_table("factory_kind_of_work_seeds") as batch:
        batch.add_column(sa.Column("kinds", sa.JSON(), nullable=False, server_default=sa.text("'[]'")))
    op.execute(
        sa.text("UPDATE factory_kind_of_work_seeds SET kinds = :kinds").bindparams(kinds=json.dumps(_SEEDED_BEFORE))
    )


def downgrade() -> None:
    with op.batch_alter_table("factory_kind_of_work_seeds") as batch:
        batch.drop_column("kinds")
