"""Keep the published Factory head after the Codex engine worktrees and Claude hook restore revisions.

A store stamped here holds every revision before it. This revision changes no schema.
"""

revision = "e76ffd10777c"
down_revision = "e05cd261c9df"
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
