"""Complete the lifecycle schema on stores that ran the earlier mail preview."""

import sqlalchemy as sa
from alembic import op

revision = "c9df607abc41"
down_revision = "d1a76f53be90"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # The first mail preview branched before these revisions were published.
    # Its unchanged version IDs can already be stamped on a developer's store.
    # Reuse the published operations, including their backfills, in their
    # original order. A store following factory-m0 already has each marker.
    schema = sa.inspect(op.get_bind())
    for source, table, marker in (
        ("6b35af0c1ed8", "factory_work_items", "merge_check_due"),
        ("9ab608e54f31", "factory_session_records", "verified_launch_item"),
        ("ca86e8fbff19", "factory_branch_worktrees", "branch_generation"),
    ):
        if marker not in {column["name"] for column in schema.get_columns(table)}:
            op.get_context().script.get_revision(source).module.upgrade()


def downgrade() -> None:
    """The canonical parent already includes these columns and their data."""
