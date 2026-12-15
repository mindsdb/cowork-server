"""join 3c9ec1715df6 and factory-m0

Revision ID: bdc97d44705d
Revises: f9e99f7715f4, 3c9ec1715df6
Create Date: 2026-12-14 07:20:35.797809

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'bdc97d44705d'
down_revision: Union[str, Sequence[str], None] = ('f9e99f7715f4', '3c9ec1715df6')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
