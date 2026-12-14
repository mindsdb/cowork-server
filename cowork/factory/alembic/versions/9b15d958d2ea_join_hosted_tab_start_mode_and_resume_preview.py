"""Join the hosted tabs' start mode revision and the head of the answer history and resume note revisions, which
both follow the mail preview work kinds revision, so a start upgrades to one head again. It changes no table."""

revision = "9b15d958d2ea"
down_revision = ("07f2d2869f47", "a6e9c78b1510")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
