"""join bd938e5909bb and factory-m0

Revision ID: 56c72897ef33
Revises: bd938e5909bb, f64443ec0924
Create Date: 2026-12-14 23:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '56c72897ef33'
down_revision: Union[str, Sequence[str], None] = ('bd938e5909bb', 'f64443ec0924')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
