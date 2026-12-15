"""join bd938e5909bb and factory-m0

Revision ID: f65d950ac046
Revises: bd938e5909bb, db28220a71ff
Create Date: 2026-12-15 10:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f65d950ac046'
down_revision: Union[str, Sequence[str], None] = ('bd938e5909bb', 'db28220a71ff')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
