"""join 87a81208433b and factory-m0

Revision ID: 86bc235751a9
Revises: 87a81208433b, f9e99f7715f4
Create Date: 2026-12-14 19:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '86bc235751a9'
down_revision: Union[str, Sequence[str], None] = ('87a81208433b', 'f9e99f7715f4')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
