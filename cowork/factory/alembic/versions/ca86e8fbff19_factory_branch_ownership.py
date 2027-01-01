"""Record Factory branch lifetimes independently of their names."""

from datetime import UTC, datetime
import json

import sqlalchemy as sa
from alembic import op

revision = "ca86e8fbff19"
down_revision = "9ab608e54f31"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_branch_worktrees", sa.Column("branch_generation", sa.String()))
    for name in ("branch_generation", "retired_tip", "retired_remote", "retired_remote_tip"):
        op.add_column("factory_work_item_repositories", sa.Column(name, sa.String()))
    op.add_column("factory_work_item_repositories", sa.Column("branch_ownership_intervals", sa.JSON(none_as_null=True)))

    # An installation may already have closed branches under the previous lifecycle schema.
    db = op.get_bind()
    retired = db.execute(sa.text("""
        SELECT r.work_item_id, r.resource_id, i.branch, r.branch_retired_at
          FROM factory_work_item_repositories r JOIN factory_work_items i ON i.id = r.work_item_id
         WHERE r.branch_retired_at IS NOT NULL AND i.branch IS NOT NULL
        UNION
        SELECT work_item_id, resource_id, branch, branch_retired_at
          FROM factory_branch_worktrees WHERE branch_retired_at IS NOT NULL
    """))
    by_repository = {}
    for item, resource, branch, end in retired:
        at = datetime.fromisoformat(str(end))
        if at.tzinfo is None:
            at = at.replace(tzinfo=UTC)
        by_repository.setdefault((item, resource), {})[branch] = [[None, at.isoformat()]]
    for (item, resource), history in by_repository.items():
        db.execute(sa.text("""UPDATE factory_work_item_repositories SET branch_ownership_intervals = :history
                              WHERE work_item_id = :item AND resource_id = :resource"""),
                   {"history": json.dumps(history), "item": item, "resource": resource})


def downgrade() -> None:
    for name in ("branch_ownership_intervals", "retired_remote_tip", "retired_remote", "retired_tip", "branch_generation"):
        op.drop_column("factory_work_item_repositories", name)
    op.drop_column("factory_branch_worktrees", "branch_generation")
