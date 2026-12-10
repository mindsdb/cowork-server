"""Keep each observed price and the current catalog for Factory request pricing.

Revision ID: 91bd1ee9a734
Revises: e8f6c41c2d30
"""

import sqlalchemy as sa
from alembic import op

revision = "91bd1ee9a734"
down_revision = "e8f6c41c2d30"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factory_price_entries",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("alias", sa.String(), nullable=False),
        sa.Column("effective_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.UniqueConstraint("alias", "effective_from", name="uq_factory_price_version"),
    )
    op.create_table(
        "factory_price_catalog",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("active_price_ids", sa.JSON(), nullable=False),
        sa.CheckConstraint("id = 1", name="ck_factory_price_catalog_one_row"),
    )


def downgrade() -> None:
    op.drop_table("factory_price_catalog")
    op.drop_table("factory_price_entries")
