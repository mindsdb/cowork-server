"""Keep Linear proposals, their approved text and receipts for provider writes."""

import sqlalchemy as sa
from alembic import op

revision = "4889ac24bf1e"
down_revision = "977e2f33a454"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("linear_write", sa.JSON(none_as_null=True), nullable=True))
    op.add_column("asks", sa.Column("linear_binding", sa.JSON(none_as_null=True), nullable=True))
    op.create_table(
        "factory_linear_writes",
        sa.Column("work_item_id", sa.String(), primary_key=True),
        sa.Column("target", sa.String(), primary_key=True),
        sa.Column("ask_id", sa.String(), nullable=False),
        sa.Column("provider_id", sa.String(), nullable=False),
        sa.Column("source", sa.JSON(none_as_null=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("factory_linear_writes")
    op.drop_column("asks", "linear_binding")
    op.drop_column("asks", "linear_write")
