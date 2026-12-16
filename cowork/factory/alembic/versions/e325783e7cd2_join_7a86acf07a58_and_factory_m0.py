"""join 7a86acf07a58 and factory-m0

Revision ID: e325783e7cd2
Revises: 7a86acf07a58, 7c3f82a8683d
Create Date: 2026-12-15 23:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'e325783e7cd2'
down_revision: Union[str, Sequence[str], None] = ('7a86acf07a58', '7c3f82a8683d')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
