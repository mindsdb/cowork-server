"""join bd938e5909bb and factory-m0

Revision ID: d22d2fcd2368
Revises: bd938e5909bb, ae9d3ce10d61
Create Date: 2026-12-15 02:15:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd22d2fcd2368'
down_revision: Union[str, Sequence[str], None] = ('bd938e5909bb', 'ae9d3ce10d61')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
