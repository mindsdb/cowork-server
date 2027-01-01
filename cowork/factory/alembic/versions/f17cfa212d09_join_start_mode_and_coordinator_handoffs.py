"""Join the hosted tabs' start mode join `3d8f61a0c2b7` and the coordinator hand-offs' join `186f95842523`, which
both descend from the repository facts' join `e97b69664e07`, so a start upgrades to one head again. It changes no
table."""

revision = "f17cfa212d09"
down_revision = ("3d8f61a0c2b7", "186f95842523")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
