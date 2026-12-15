"""Join the work item history revision and factory-m0's head, the work item comments revision.

A store stamped here holds every revision before it. This revision changes no schema.
"""

revision = "db28220a71ff"
down_revision = ("a80a39d2dbaf", "f64443ec0924")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
