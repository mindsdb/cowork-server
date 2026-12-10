"""Create the Factory agent rows and replay earlier launches and signals."""

from itertools import groupby
from operator import attrgetter

import sqlalchemy as sa
from alembic import op

from cowork.factory.models import FactoryEventRow, UTCDateTime
from cowork.factory.session_state import reduce_session

revision = "863f40b5d671"
down_revision = "bf61e84a20d9"
branch_labels = None
depends_on = None


def upgrade() -> None:
    rows = op.create_table(
        "factory_session_rows",
        sa.Column("session_id", sa.String(255), primary_key=True),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column("project_id", sa.String(255), nullable=False),
        sa.Column("projection", sa.JSON(), nullable=False),
    )
    connection = op.get_bind()
    schema = sa.MetaData()
    events = sa.Table("factory_events", schema, autoload_with=connection)
    asks = sa.Table("asks", schema, autoload_with=connection)
    # Keep the shared reducer compatible with these v1 inputs. Selecting the
    # mapped entity would also request columns added by later revisions.
    fields = events.c
    history = sa.select(
        fields.seq, fields.kind, fields.source, fields.session_id, fields.harness, fields.harness_session_id,
        fields.user_id, fields.project_id, fields.work_item_id,
        sa.type_coerce(fields.at, UTCDateTime()).label("at"), fields.data,
    ).where(
        fields.session_id.is_not(None), fields.harness.in_(("claude_code", "codex_engine")),
    ).order_by(fields.session_id, fields.seq).execution_options(yield_per=128)
    # The reducer has no cross-session transitions. Keep one projection in
    # memory and insert its final value in the migration's own transaction.
    for session_id, history_rows in groupby(connection.execute(history), key=attrgetter("session_id")):
        projection = None
        owner_user_id = None
        for record in history_rows:
            event = FactoryEventRow(**record._mapping)
            launch = event.kind == "session.launching" and event.source == "launcher"
            if projection is not None:
                owner = (owner_user_id, projection.project_id, projection.harness)
                if (event.user_id, event.project_id, event.harness) != owner:
                    continue
                if (launch or event.work_item_id is not None) and event.work_item_id != projection.work_item_id:
                    continue
            if (event.kind == "ask.opened" and event.source == "sidecar"
                    and event.data.get("kind") == "question" and "page_id" not in event.data):
                # The old preview could exhaust its budget on question options.
                # Its displayed ID can also be truncated. The sequence uniquely
                # identifies the durable opening, even after it was answered.
                opening = connection.execute(sa.select(asks.c.page_id).where(
                    asks.c.opened_seq > 0, asks.c.opened_seq == event.seq,
                )).one_or_none()
                if opening is not None:
                    event.data = {**event.data, "page_id": opening.page_id}
            projection = reduce_session(projection, event)
            if owner_user_id is None and projection is not None:
                owner_user_id = event.user_id
        if projection is not None:
            connection.execute(rows.insert().values(
                session_id=session_id, user_id=owner_user_id, project_id=projection.project_id,
                projection=projection.model_dump(mode="json", exclude_computed_fields=True),
            ))


def downgrade() -> None:
    op.drop_table("factory_session_rows")
