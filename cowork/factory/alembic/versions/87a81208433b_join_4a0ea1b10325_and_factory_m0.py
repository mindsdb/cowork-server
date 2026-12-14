"""join 4a0ea1b10325 and factory-m0

Revision ID: 87a81208433b
Revises: 4a0ea1b10325, f17cfa212d09
Create Date: 2026-12-14 16:32:42.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '87a81208433b'
down_revision: Union[str, Sequence[str], None] = ('4a0ea1b10325', 'f17cfa212d09')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
