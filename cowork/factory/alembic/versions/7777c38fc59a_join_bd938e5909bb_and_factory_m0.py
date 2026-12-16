"""join bd938e5909bb and factory-m0

Revision ID: 7777c38fc59a
Revises: bd938e5909bb, 9bf248d8e84c
Create Date: 2026-12-15 20:45:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7777c38fc59a'
down_revision: Union[str, Sequence[str], None] = ('bd938e5909bb', '9bf248d8e84c')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
