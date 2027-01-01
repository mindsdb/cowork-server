"""join user story pages, sub-session parents and claude kind aliases

Revision ID: 09f61c61337d
Revises: 492f85de4b33, b7d2e19c4a06, ea6485dd20af
Create Date: 2026-12-30 20:22:19.703478

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '09f61c61337d'
down_revision: Union[str, Sequence[str], None] = ('492f85de4b33', 'b7d2e19c4a06', 'ea6485dd20af')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
