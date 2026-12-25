"""join bd938e5909bb and factory-m0

Revision ID: 7a86acf07a58
Revises: bd938e5909bb, 56c8dfc6713b
Create Date: 2026-12-15 21:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7a86acf07a58'
down_revision: Union[str, Sequence[str], None] = ('bd938e5909bb', '56c8dfc6713b')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
