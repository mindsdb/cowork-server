"""Name the kind of a work item's description page ``user_story``, count the lines of State an agent wrote in each of
its versions, and keep the notes of a coordinator's suggestion.

The pages' stored paths and files stay in ``note/``, which ``library_contracts.page_folder`` gives the kind."""

import sqlalchemy as sa
from alembic import op

revision = "492f85de4b33"
down_revision = "feac0d64feaf"
branch_labels = None
depends_on = None

#: What the sidecar from this revision on writes into an ask's records: each column, and the field's path in it. The
#: sidecar before it forbids them, and one ask it can't read fails its whole snapshot.
ASK_FIELDS = (
    ("handoff", "$.then.replaces_edit"), ("linear_write", "$.story_version"), ("linear_write", "$.replaces_story"),
    ("linear_binding", "$.story_version"),
)


def upgrade() -> None:
    op.execute("UPDATE library_pages SET kind = 'user_story' WHERE kind = 'note'")
    op.add_column("factory_coordinator_suggestions", sa.Column("notes", sa.String(), nullable=True))
    op.add_column("page_versions", sa.Column("agent_state_lines", sa.Integer(), nullable=True))


def downgrade() -> None:
    for column, path in ASK_FIELDS:
        op.execute(f"UPDATE asks SET {column} = json_remove({column}, '{path}') "
                   f"WHERE json_type({column}, '{path}') IS NOT NULL")
    # The sidecar before this revision adds a signed plan to the page's other text again, so the next upgrade's start
    # looks at each work item once more (``cowork.factory.user_story_conversion``).
    op.execute("DELETE FROM factory_findings_handoffs WHERE handoff_id = 'user-story:converted'")
    op.drop_column("page_versions", "agent_state_lines")
    op.drop_column("factory_coordinator_suggestions", "notes")
    op.execute("UPDATE library_pages SET kind = 'note' WHERE kind = 'user_story'")
