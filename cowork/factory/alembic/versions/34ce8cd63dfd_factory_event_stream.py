"""factory event stream: factory_stream and factory_events

The store's ordered event stream. ``factory_stream`` holds its one row: the
epoch every frame id carries and the last ``seq`` given out. The epoch starts
at the clock's Unix milliseconds, so a database made again from nothing never
repeats an epoch an earlier one served. ``factory_events`` holds one row per
event, with the dedupe key and the two ``seq`` indexes the stream reads by.

Revision ID: 34ce8cd63dfd
Revises: f1f33d061ffb
Create Date: 2026-12-02 00:30:00.000000

"""
import time
from datetime import UTC, datetime
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "34ce8cd63dfd"
down_revision: Union[str, Sequence[str], None] = "f1f33d061ffb"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    stream = op.create_table(
        "factory_stream",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("epoch", sa.BigInteger(), nullable=False),
        sa.Column("last_seq", sa.Integer(), nullable=False),
        sa.Column("epoch_set_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint("id = 1", name="ck_factory_stream_one_row"),
    )
    op.bulk_insert(
        stream,
        [{"id": 1, "epoch": time.time_ns() // 1_000_000, "last_seq": 0, "epoch_set_at": datetime.now(UTC)}],
    )
    op.create_table(
        "factory_events",
        sa.Column("seq", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("event_id", sa.String(length=36), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("user_id", sa.String(length=255), nullable=False),
        sa.Column("project_id", sa.String(length=255), nullable=False),
        sa.Column("session_id", sa.String(length=255), nullable=True),
        sa.Column("harness_session_id", sa.String(length=255), nullable=True),
        sa.Column("work_item_id", sa.String(length=255), nullable=True),
        sa.Column("harness", sa.String(length=32), nullable=True),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("source_event_id", sa.String(length=512), nullable=True),
        sa.Column("prompt_id", sa.String(length=255), nullable=True),
        sa.Column("data", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("seq"),
    )
    op.create_index("ux_factory_events_user_seq", "factory_events", ["user_id", "seq"], unique=True)
    op.create_index(
        "ux_factory_events_dedupe", "factory_events", ["source", "session_id", "source_event_id"], unique=True
    )
    op.create_index("ix_factory_events_session_seq", "factory_events", ["session_id", "seq"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_factory_events_session_seq", table_name="factory_events")
    op.drop_index("ux_factory_events_dedupe", table_name="factory_events")
    op.drop_index("ux_factory_events_user_seq", table_name="factory_events")
    op.drop_table("factory_events")
    op.drop_table("factory_stream")
