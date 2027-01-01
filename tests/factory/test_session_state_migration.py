"""An existing store gets its agent rows from its own ordered event history."""

from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from alembic import command

from cowork.coding.redaction import sanitize
from cowork.factory.ask_records import Ask, AskOpenedData, AskOption, AskQuestion, ask_row
from cowork.factory.connection_rules import migration_engine
from cowork.factory.lineage import factory_alembic_config, run_factory_migrations
from cowork.factory.session_rows import read_session_rows, read_session_state
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction


# These tests upgrade a store from an older revision.
pytestmark = pytest.mark.usefixtures("empty_factory_database")


def _event(seq: int, kind: str, source: str, data: dict, **scope) -> dict:
    at = datetime(2026, 12, 1, tzinfo=UTC) + timedelta(seconds=seq)
    return {
        "seq": seq, "kind": kind, "event_id": f"event-{seq}", "schema_version": 1, "source": source,
        "user_id": "owner", "project_id": "project", "session_id": "agent", "work_item_id": "work",
        "harness": "claude_code", "at": at, "received_at": at, "data": data, **scope,
    }


def test_upgrade_projects_only_launched_agents_in_stream_order(factory_home):
    launch = {"name": "Build", "flow_agent": "build", "mode": "manual", "launch_mode": "own_login"}
    started = {"cwd": "/repo"}
    ended = {"reason": "stop", "turn_index": 1, "reply": "I am waiting for approval."}
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "bf61e84a20d9")
            table = sa.Table("factory_events", sa.MetaData(), autoload_with=connection)
            history = [
                _event(1, "session.launching", "launcher", launch),
                _event(2, "session.started", "engine", started, session_id="direct-code", harness="codex_engine"),
                _event(3, "session.launching", "hook", launch, session_id="not-launched"),
                _event(4, "session.launching", "launcher", {
                    "name": "", "flow_agent": "coordinator", "mode": "manual",
                }, session_id="coord", harness="codex_engine", work_item_id=None),
                _event(5, "session.started", "hook", started),
            ]
            # Cross the replay batch boundary with historical previews. A text
            # preview or a missing optional payload cannot assert a new state.
            history.extend(_event(seq, "tool.used", "hook", {"output": "[redacted]"}) for seq in range(6, 132))
            history.extend([
                _event(132, "turn.ended", "hook", ended, work_item_id=None),
                _event(133, "session.ended", "hook", {"reason": "exit"}, user_id="other"),
                _event(134, "session.ended", "hook", {"reason": "exit"}, project_id="other"),
                _event(135, "session.ended", "hook", {"reason": "exit"}, work_item_id="other"),
                _event(136, "session.ended", "engine", {"reason": "exit"}, harness="codex_engine"),
            ])
            connection.execute(sa.insert(table), history)
            connection.exec_driver_sql("UPDATE factory_stream SET last_seq = 136")
        events_before = factory_home.rows(sql="SELECT seq, data FROM factory_events ORDER BY seq")
        run_factory_migrations(db_uri=factory_home.db_uri)
        run_factory_migrations(db_uri=factory_home.db_uri)
        with read_transaction(db_uri=factory_home.db_uri) as session:
            rows = read_session_rows(session=session)
        assert [(row.session_id, row.state) for row in rows] == [("agent", "idle"), ("coord", "starting")]
        assert [row.name for row in rows] == ["Build", "coord"]
        assert rows[0].watch_level == "full"
        assert rows[1].work_item_id is None
        assert read_session_state(
            db_uri=factory_home.db_uri, user_id="owner", project_id="project", session_id="agent",
        ) == "idle"
        assert read_session_state(
            db_uri=factory_home.db_uri, user_id="other", project_id="project", session_id="agent",
        ) is None
        assert read_session_state(
            db_uri=factory_home.db_uri, user_id="owner", project_id="other", session_id="agent",
        ) is None
        assert factory_home.rows(sql="SELECT seq, data FROM factory_events ORDER BY seq") == events_before
        assert factory_home.rows(sql="SELECT last_seq FROM factory_stream") == [(136,)]
    finally:
        engine.dispose()


def test_upgrade_matches_truncated_sidecar_questions_to_their_own_opening(factory_home):
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "9a07d75e4f21")
            schema = sa.MetaData()
            events = sa.Table("factory_events", schema, autoload_with=connection)
            asks = sa.Table("asks", schema, autoload_with=connection)
            previews = []
            for seq, agent, page in [(1, "blocking", None), (4, "library", "page")]:
                launch = {"name": agent, "flow_agent": "build", "mode": "manual", "launch_mode": "own_login"}
                connection.execute(events.insert(), [
                    _event(seq, "session.launching", "launcher", launch, session_id=agent),
                    _event(seq + 1, "session.started", "hook", {"cwd": "/repo"}, session_id=agent),
                ])
                opening = _event(seq + 2, "ask.opened", "sidecar", {}, session_id=agent)
                # The two old previews have the same bounded ID. Only their
                # opening sequences distinguish the two original broker rows.
                ask = Ask(
                    ask_id="q" * 8200 + agent, kind="question", session_id=agent, work_item_id="work",
                    harness="claude_code", opened_at=opening["at"], answerable_in=["inbox"], summary="Choose",
                    questions=[AskQuestion(text="Which option?", options=[AskOption(label="x" * 8192)] * 18)],
                    page_id=page, item_key="item" if page else None,
                )
                stored = ask_row(ask=ask, user_id="owner", project_id="project", source="sidecar").model_dump()
                connection.execute(asks.insert(), {**stored, "opened_seq": opening["seq"]})
                data = AskOpenedData(**ask.model_dump()).model_dump(mode="json")
                # Field order on the published parent put the page after all options.
                leading = {key: data[key] for key in ("ask_id", "kind", "opened_at", "summary")}
                preview = sanitize({**leading, **data})
                assert "page_id" not in preview
                previews.append(preview["ask_id"])
                connection.execute(events.insert(), {**opening, "data": preview})
            assert previews[0] == previews[1]
            connection.exec_driver_sql("UPDATE factory_stream SET last_seq = 6")
        before = factory_home.rows(sql="SELECT data FROM factory_events ORDER BY seq")
        run_factory_migrations(db_uri=factory_home.db_uri)
        snapshot = read_factory_state(db_uri=factory_home.db_uri)
        assert {row.session_id: row.state for row in snapshot.sessions} == {"blocking": "needs_you", "library": "working"}
        assert {(ask.session_id, ask.page_id) for ask in snapshot.open_asks} == {("blocking", None), ("library", "page")}
        assert snapshot.as_of_seq == 6
        assert factory_home.rows(sql="SELECT data FROM factory_events ORDER BY seq") == before
    finally:
        engine.dispose()
