"""Join the work item history revision and factory-m0's head, the change turns revision.

A store stamped here holds every revision before it. This revision changes no schema.
"""

revision = "db28220a71ff"
down_revision = ("a80a39d2dbaf", "ae9d3ce10d61")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
