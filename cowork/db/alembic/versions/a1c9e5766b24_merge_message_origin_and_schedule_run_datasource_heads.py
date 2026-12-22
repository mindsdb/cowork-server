"""merge the message origin and schedule-run datasource grants heads

``e5766c0a1b2d`` (messages.origin) and ``7b3c5e9a1d24`` (schedule_runs
datasource_grants and datasource_lost) both branched off ``e5283a1b2c3d``.
This is an empty merge revision that rejoins them into a single head. It
touches no schema, and it rewrites neither branch's down_revision, so a
database already stamped at either head, including one that applied
messages.origin before the other existed, still runs the branch it is
missing. The branches touch disjoint tables (messages vs schedule_runs), so
their apply order is irrelevant.

Revision ID: a1c9e5766b24
Revises: e5766c0a1b2d, 7b3c5e9a1d24
Create Date: 2026-12-18 00:00:00.000000

"""
from typing import Sequence, Union

# revision identifiers, used by Alembic.
revision: str = 'a1c9e5766b24'
down_revision: Union[str, Sequence[str], None] = ('e5766c0a1b2d', '7b3c5e9a1d24')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
