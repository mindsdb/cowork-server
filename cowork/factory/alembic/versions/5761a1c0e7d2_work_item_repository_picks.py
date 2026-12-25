"""Keep the coordinator's pick of a work item's repositories beside its suggestion, and a running agent's ask to add
a repository on its ask row."""

import sqlalchemy as sa
from alembic import op

revision = "5761a1c0e7d2"
down_revision = "2692017a9f83"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_coordinator_suggestions", sa.Column("repositories", sa.JSON(none_as_null=True), nullable=True))
    op.add_column("factory_coordinator_suggestions", sa.Column("repositories_from", sa.String(), nullable=True))
    op.add_column("asks", sa.Column("repository_add", sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "repository_add")
    op.drop_column("factory_coordinator_suggestions", "repositories_from")
    op.drop_column("factory_coordinator_suggestions", "repositories")
