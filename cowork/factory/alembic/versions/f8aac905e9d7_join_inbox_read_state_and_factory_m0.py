"""Join the Inbox read state revision and factory-m0's head.

A store stamped here holds every revision before it. This revision changes no schema.
"""

revision = "f8aac905e9d7"
down_revision = ("b4e1d7c2a9f0", "e97b69664e07")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
