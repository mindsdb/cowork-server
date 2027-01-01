"""join ef7e5a025404 and factory-m0

Revision ID: a75b245539e9
Revises: ef7e5a025404, e97b69664e07
Create Date: 2026-12-14 12:15:22.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a75b245539e9'
down_revision: Union[str, Sequence[str], None] = ('ef7e5a025404', 'e97b69664e07')
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
