"""Mark a store whose Agents rows carry a records delete's keys, with no schema change.

A records delete writes ``records_deleted``, ``engine_files_pending``,
``kept_branch_owners``, ``reseeded_launch_seq``, ``deleted_turn_index`` and
``deleted_turn_at_own_level`` into an Agents row's projection
(``cowork.factory.session_state.SessionProjection``). An older build reads
that projection with its own model, which ignores keys it doesn't know, and
writes the whole row back at the agent's next event, so the keys would go: an
engine agent's Code task would then never be removed, a pull request no poll
saw yet would lose its agent, and a Stop of an agent still in the turn a
delete removed would stop its row and not the agent. This revision moves the
factory head, so an older build refuses this store at start with the
newer-build line instead of serving it.
"""

revision = "91ce472d89ce"
down_revision = "4288dc9d35bd"
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
