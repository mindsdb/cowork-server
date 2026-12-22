"""Keep a turn event's turn index in a column of its own, ``factory_events.turn_index``, so the turn-boundary index
and the turn queries read a real column on SQLite and PostgreSQL alike."""

import sqlalchemy as sa
from alembic import op

revision = "27b5c717906f"
down_revision = "b452265957dc"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_events", sa.Column("turn_index", sa.Integer(), nullable=True))
    op.execute(
        "UPDATE factory_events SET turn_index = json_extract(data, '$.turn_index') "
        "WHERE json_type(data, '$.turn_index') = 'integer'"
    )
    op.drop_index("ix_factory_event_turn_boundary", table_name="factory_events")
    op.create_index(
        "ix_factory_event_turn_boundary", "factory_events", ["session_id", "kind", "turn_index", "at", "seq"],
    )


def downgrade() -> None:
    op.drop_index("ix_factory_event_turn_boundary", table_name="factory_events")
    op.create_index(
        "ix_factory_event_turn_boundary", "factory_events",
        ["session_id", "kind", sa.text("json_extract(data, '$.turn_index')"), "at", "seq"],
    )
    op.drop_column("factory_events", "turn_index")
