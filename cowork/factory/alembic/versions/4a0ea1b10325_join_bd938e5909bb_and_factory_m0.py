"""join bd938e5909bb and factory-m0

Revision ID: 4a0ea1b10325
Revises: bd938e5909bb, 186f95842523
Create Date: 2026-12-14 14:53:38.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '4a0ea1b10325'
down_revision: Union[str, Sequence[str], None] = ('bd938e5909bb', '186f95842523')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
