"""The downgrade of the sub-session revision leaves a store that the build before it can read."""

import sqlalchemy as sa
from alembic import command

from cowork.factory import events
from cowork.factory.connection_rules import migration_engine
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.models import FACTORY_METADATA, FactoryWorkItemRow
from tests.factory import test_sub_sessions
from tests.factory.test_branch_worktrees import api, body  # noqa: F401
from tests.factory.test_sub_sessions import _event, _launch, _press, _start

build = test_sub_sessions.build

#: The parent of the revision that adds sub-sessions.
BEFORE_SUB_SESSIONS = "feac0d64feaf"


def _stored(connection: sa.Connection) -> dict[tuple[str, str], list[str]]:
    """Every column that names a sub-session, with its values."""
    schema = sa.MetaData()
    schema.reflect(bind=connection)
    found: dict[tuple[str, str], list[str]] = {}
    for name in sorted(set(schema.tables) & set(FACTORY_METADATA.tables)):
        for row in connection.execute(sa.text(f'SELECT * FROM "{name}"')).mappings():
            for column, value in row.items():
                if "sub_session" in str(value):
                    found.setdefault((name, column), []).append(str(value))
    return found


async def test_a_rollback_leaves_no_row_the_older_build_cannot_read(build):  # noqa: F811
    session_id, *_ = await _launch(build, (await _start(build, build.session_id)).json())
    await _press(build, session_id)
    _event(build, session_id, events.SubSessionReportLine, events.SubSessionReportLineData(state="given"), source="sidecar")
    _event(build, session_id, events.SessionEnded, events.ReasonData(reason="end_agent"), source="launcher")
    await _start(build, build.session_id)
    engine = migration_engine(db_uri=build.db_uri)
    try:
        with engine.begin() as connection:
            assert {table for table, _ in _stored(connection)} == {
                "asks", "factory_events", "factory_hosted_tabs", "factory_send_records", "factory_session_records",
                "factory_session_rows",
            }
            before = connection.execute(sa.text(
                "SELECT count(*) FROM factory_events WHERE kind NOT LIKE 'sub_session.%'")).scalar_one()
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, BEFORE_SUB_SESSIONS)
            assert _stored(connection) == {}
            # Its record stays, as an agent that build knows, and only the events of its report go.
            assert connection.execute(sa.text(
                "SELECT flow_agent, started_by FROM factory_session_records WHERE session_id = :id"
            ), {"id": session_id}).one() == ("answer", "flow_step")
            assert connection.execute(sa.text(
                "SELECT json_extract(projection, '$.flow_agent') FROM factory_session_rows WHERE session_id = :id"
            ), {"id": session_id}).scalar_one() == "answer"
            assert connection.execute(sa.text("SELECT count(*) FROM factory_events")).scalar_one() == before
            assert connection.execute(sa.select(sa.func.count()).select_from(FactoryWorkItemRow)).scalar_one() == 1
            # The upgrade runs again on what the rollback left.
            command.upgrade(config, "heads")
    finally:
        engine.dispose()
