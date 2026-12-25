"""join coordinator handoffs and send states

Revision ID: 186f95842523
Revises: 937ea2d4569c, a75b245539e9
Create Date: 2026-12-14 09:48:53.616287

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '186f95842523'
down_revision: Union[str, Sequence[str], None] = ('937ea2d4569c', 'a75b245539e9')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
