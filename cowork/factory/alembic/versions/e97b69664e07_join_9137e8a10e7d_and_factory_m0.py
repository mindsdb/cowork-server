"""join 9137e8a10e7d and factory-m0

Revision ID: e97b69664e07
Revises: 9137e8a10e7d, a6e9c78b1510
Create Date: 2026-12-14 03:22:46.901423

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'e97b69664e07'
down_revision: Union[str, Sequence[str], None] = ('9137e8a10e7d', 'a6e9c78b1510')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
