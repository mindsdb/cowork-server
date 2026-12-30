"""Name the kind of a work item's description page ``user_story``, and keep the notes of a coordinator's suggestion.

The pages' stored paths and files stay in ``note/``, which ``library_contracts.page_folder`` gives the kind."""

import sqlalchemy as sa
from alembic import op

revision = "492f85de4b33"
down_revision = "feac0d64feaf"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("UPDATE library_pages SET kind = 'user_story' WHERE kind = 'note'")
    op.add_column("factory_coordinator_suggestions", sa.Column("notes", sa.String(), nullable=True))


def downgrade() -> None:
    # The sidecar before this revision adds a signed plan to the page's other text again, so the next upgrade's start
    # looks at each work item once more (``cowork.factory.user_story_conversion``).
    op.execute("DELETE FROM factory_findings_handoffs WHERE handoff_id = 'user-story:converted'")
    op.drop_column("factory_coordinator_suggestions", "notes")
    op.execute("UPDATE library_pages SET kind = 'note' WHERE kind = 'user_story'")
