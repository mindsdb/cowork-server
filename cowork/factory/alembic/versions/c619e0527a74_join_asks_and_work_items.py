"""Retain each ask's opening order from the published ask and work-item events."""

from collections import defaultdict, deque
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

revision = "c619e0527a74"
down_revision = "a3f69bc21480"
branch_labels = None
depends_on = None


def _backfill(connection: sa.Connection) -> None:
    from cowork.coding.redaction import sanitize
    from cowork.factory.ask_answers import prepare_opening
    from cowork.factory.ask_records import Ask

    schema = sa.MetaData()
    asks = sa.Table("asks", schema, autoload_with=connection)
    events = sa.Table("factory_events", schema, autoload_with=connection)
    # The old event only kept a bounded display ID. The broker inserted its row in the same
    # transaction. Match immutable envelope fields first, then use insertion order for ties
    # such as two long IDs whose first 8,192 characters and producer timestamps are identical.
    openings = defaultdict(deque)
    envelope = (
        events.c.user_id, events.c.project_id, events.c.session_id, events.c.harness,
        events.c.work_item_id, events.c.source, events.c.at,
    )
    preview_id = events.c.data["ask_id"].as_string()
    opening_events = sa.select(
        *envelope, events.c.data["kind"].as_string(), preview_id, events.c.seq,
        events.c.data["tool_name"].as_string(),
    ).where(events.c.kind == "ask.opened").order_by(events.c.seq)
    for *key, seq, tool in connection.execute(opening_events):
        openings[tuple(key)].append((seq, tool))

    for row in connection.execute(sa.select(asks).order_by(sa.literal_column("rowid"))).mappings():
        fields = {
            key: value.replace(tzinfo=UTC) if isinstance(value, datetime) and value.tzinfo is None else value
            for key, value in row.items()
        }
        original = Ask.model_validate(fields)
        stored_id = sanitize({"ask_id": row["ask_id"]})["ask_id"]
        key = (
            row["user_id"], row["project_id"], row["session_id"], row["harness"], row["work_item_id"],
            row["source"], row["opened_at"], row["kind"], stored_id,
        )
        matches = openings.get(key)
        seq, tool = matches.popleft() if matches else (0, None)
        prepared = prepare_opening(ask=original, tool_name=tool)
        # Keep historical decisions and wait measurements consistent with their immutable
        # closing events. Only new confirmations use time to submission for waited_seconds.
        before, after = original.model_dump(mode="json"), prepared.model_dump(mode="json")
        changes = {key: value for key, value in after.items() if value != before[key] and key in asks.c}
        if seq:
            changes["opened_seq"] = seq
        if changes:
            connection.execute(asks.update().where(asks.c.ask_id == row["ask_id"]).values(**changes))


def upgrade() -> None:
    op.add_column("asks", sa.Column("opened_seq", sa.Integer(), nullable=False, server_default="0"))
    _backfill(op.get_bind())
    op.drop_index("ix_asks_queue", table_name="asks")
    op.create_index("ix_asks_queue", "asks", ["state", "session_id", "opened_at", "opened_seq"])
    op.create_index("ix_asks_opened_seq", "asks", ["opened_seq"], unique=True, sqlite_where=sa.text("opened_seq > 0"))


def downgrade() -> None:
    op.drop_index("ix_asks_opened_seq", table_name="asks")
    op.drop_index("ix_asks_queue", table_name="asks")
    op.drop_column("asks", "opened_seq")
    op.create_index("ix_asks_queue", "asks", ["state", "session_id", "opened_at", "ask_id"])
