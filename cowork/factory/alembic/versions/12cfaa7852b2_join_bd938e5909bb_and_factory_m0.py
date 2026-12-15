"""join bd938e5909bb and factory-m0

Revision ID: 12cfaa7852b2
Revises: bd938e5909bb, 1eba17b9e5f5
Create Date: 2026-12-15 15:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '12cfaa7852b2'
down_revision: Union[str, Sequence[str], None] = ('bd938e5909bb', '1eba17b9e5f5')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
