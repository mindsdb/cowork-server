"""Upgrade from the work-item revision or the asks revision while keeping the old records and stream usable."""

import json
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from alembic import command

from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, AskOpenedData, AskQuestion, Grant, ask_row
from cowork.factory.connection_rules import migration_engine
from cowork.factory.event_stream import bounded_data
from cowork.factory.events import AskOpened
from cowork.factory.lineage import factory_alembic_config, factory_script, run_factory_migrations
from cowork.factory.snapshot import read_factory_state


# These tests upgrade a store from an older revision.
pytestmark = pytest.mark.usefixtures("empty_factory_database")


ASK_PARENT = "a3f69bc21480"
WORK_ITEM_PARENT = "5de9f63b8021"
#: The parent of the revision that keys work items by UUID and drops their counters.
UUID_PARENT = "b4e7d2a91c06"
AT = datetime(2026, 12, 1, tzinfo=UTC)
SCOPE = {"user_id": "author", "project_id": "project"}


def _upgrade(connection, revision):
    config = factory_alembic_config()
    config.attributes["connection"] = connection
    command.upgrade(config, revision)


def _legacy_ask(connection, *, seq, ask_id, kind="permission", **fields):
    asks = sa.Table("asks", sa.MetaData(), autoload_with=connection)
    events = sa.Table("factory_events", sa.MetaData(), autoload_with=connection)
    ask = Ask(
        ask_id=ask_id, kind=kind, session_id="agent", harness="claude_code",
        opened_at=AT, answerable_in=["inbox", "tab"], **fields,
    )
    stored = ask_row(ask=ask, source="hook", **SCOPE).model_dump()
    stored.pop("opened_seq")
    if stored["grant"]:
        stored["grant"].pop("tool_name", None)  # The old nested grant did not store its tool name.
    connection.execute(sa.insert(asks), stored)
    data = AskOpenedData(**(ask.model_dump() | {"state": "open"}), tool_name="Bash" if kind == "permission" else None)
    event_data = bounded_data(event=AskOpened(
        **SCOPE, session_id="agent", harness="claude_code", source="hook", at=AT, data=data,
    ))
    if event_data.get("grant"):
        event_data["grant"].pop("tool_name", None)
    connection.execute(sa.insert(events), {
        "seq": seq, "event_id": f"event-{seq}", "schema_version": 1, "kind": "ask.opened", "at": AT, "received_at": AT,
        **SCOPE, "session_id": "agent", "harness": "claude_code", "source": "hook",
        "source_event_id": f"source-{seq}", "data": event_data,
    })
    connection.exec_driver_sql("UPDATE factory_stream SET last_seq = ?", (seq,))
    return event_data["ask_id"]


def test_work_item_parent_keeps_existing_records_and_installs_asks(factory_home):
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            _upgrade(connection, WORK_ITEM_PARENT)
            connection.exec_driver_sql("INSERT INTO factory_work_item_counters VALUES ('owner', 7)")
        with engine.begin() as connection:
            _upgrade(connection, UUID_PARENT)
        assert factory_home.rows(sql="SELECT * FROM factory_work_item_counters") == [("owner", 7)]
        run_factory_migrations(db_uri=factory_home.db_uri)
        run_factory_migrations(db_uri=factory_home.db_uri)
        assert sorted(factory_home.rows(sql="SELECT version_num FROM alembic_version_factory")) == [(head,) for head in sorted(factory_script().get_heads())]
        # Work items are keyed by UUID at head, so no counter numbers them.
        assert factory_home.rows(sql="SELECT name FROM sqlite_master WHERE name = 'factory_work_item_counters'") == []
        assert read_factory_state(db_uri=factory_home.db_uri).open_asks == []
        with engine.connect() as connection:
            assert "ix_asks_opened_seq" in {index["name"] for index in sa.inspect(connection).get_indexes("asks")}
    finally:
        engine.dispose()


def test_ask_parent_backfills_lossy_ids_in_order_and_scrubs_historical_displays(factory_home):
    engine = migration_engine(db_uri=factory_home.db_uri)
    first_id, second_id = "a" * 8200 + "/z", "a" * 8200 + "/a"
    redacted_id = "token=illustrative-id"
    try:
        with engine.begin() as connection:
            _upgrade(connection, ASK_PARENT)
            # Two questions of one agent, so the older one holds the newer one in the Inbox.
            first_preview = _legacy_ask(connection, seq=1, ask_id=first_id, kind="question", summary="Which check?",
                                        questions=[AskQuestion(text="Which check?")])
            second_preview = _legacy_ask(connection, seq=2, ask_id=second_id, kind="question",
                                         summary="Which other check?", questions=[AskQuestion(text="Which other check?")])
            assert first_preview == second_preview
            stored_id = _legacy_ask(connection, seq=3, ask_id=redacted_id, summary="Check token=illustrative-secret",
                grant=Grant(type="command", command="make test token=illustrative-secret"), state="answered",
                decision="allow_once", answered_in="inbox", sent_at=AT + timedelta(seconds=2),
                answered_at=AT + timedelta(seconds=5), waited_seconds=5)
            assert stored_id != redacted_id
            _legacy_ask(connection, seq=4, ask_id="tool", kind="permission", summary="Use a tool",
                        grant=Grant(type="other", command="check project"))
            _legacy_ask(connection, seq=5, ask_id="empty", kind="question", summary="")
            _legacy_ask(connection, seq=6, ask_id="question", kind="question", summary="Which suite?")
            _legacy_ask(connection, seq=7, ask_id="blank", kind="question", summary="Two questions",
                        questions=[AskQuestion(text="Which suite?"), AskQuestion(text=" ")])
            events = sa.Table("factory_events", sa.MetaData(), autoload_with=connection)
            closed_at = AT + timedelta(seconds=5)
            connection.execute(sa.insert(events), {
                "seq": 8, "event_id": "closed", "schema_version": 1, "kind": "ask.answered",
                "at": closed_at, "received_at": closed_at, **SCOPE, "session_id": "agent",
                "harness": "claude_code", "source": "window",
                "data": {"ask_id": stored_id, "decision": "allow_once", "answered_in": "inbox",
                         "waited_seconds": 5, "answer_chars": None},
            })
            connection.exec_driver_sql("UPDATE factory_stream SET last_seq = 8")
        before = factory_home.rows(sql="SELECT seq, data FROM factory_events ORDER BY seq")
        run_factory_migrations(db_uri=factory_home.db_uri)
        run_factory_migrations(db_uri=factory_home.db_uri)
        assert sorted(factory_home.rows(sql="SELECT version_num FROM alembic_version_factory")) == [(head,) for head in sorted(factory_script().get_heads())]
        assert factory_home.rows(sql="SELECT seq, data FROM factory_events ORDER BY seq") == before
        assert factory_home.rows(sql="SELECT ask_id, opened_seq FROM asks ORDER BY opened_seq") == [
            (first_id, 1), (second_id, 2), (redacted_id, 3), ("tool", 4), ("empty", 5), ("question", 6), ("blank", 7),
        ]
        state = read_factory_state(db_uri=factory_home.db_uri)
        first, second, restored_tool, empty, question, blank = state.open_asks
        assert first.ask_id == first_id and not first.queue_blocked
        assert second.ask_id == second_id and second.queue_blocked and second.queue_blocked_by == first_id
        assert [prompt.text for prompt in question.questions] == ["Which suite?"]
        # An older tool grant names none of its arguments, so its card can't show the whole call and its tab answers it.
        assert restored_tool.grant.tool_name == "Bash" and restored_tool.answerable_in == ["tab"]
        assert empty.answerable_in == blank.answerable_in == ["tab"]
        [(summary, raw_grant, state_name, waited_seconds)] = factory_home.rows(
            sql="SELECT summary, \"grant\", state, waited_seconds FROM asks WHERE ask_id = ?", parameters=(redacted_id,),
        )
        assert "[redacted]" in summary and "illustrative-secret" not in raw_grant
        assert state_name == "answered" and waited_seconds == 5
        broker = get_ask_broker(db_uri=factory_home.db_uri)
        for seq, expected_id, kind in [(1, first_id, "question"), (2, second_id, "question"), (3, redacted_id, "permission")]:
            replay = broker.open(ask=Ask(
                ask_id=f"fresh-{seq}", kind=kind, session_id="agent", harness="claude_code", summary="Replay",
                answerable_in=["tab"],
            ), **SCOPE, source="hook", source_event_id=f"source-{seq}", tool_name="Bash" if kind == "permission" else None)
            assert replay.ask_id == expected_id
        assert factory_home.rows(sql="SELECT last_seq FROM factory_stream") == [(8,)]
    finally:
        engine.dispose()


def test_stored_question_options_become_labels_and_go_back(factory_home):
    """An ask stored before option descriptions keeps its choices, each as a label with no description."""
    engine = migration_engine(db_uri=factory_home.db_uri)
    before = [{"text": "Which parser?", "options": ["fast", "strict"], "multi_select": False, "is_other": True},
              {"text": "Anything else?", "options": [], "multi_select": False, "is_other": True}]
    try:
        with engine.begin() as connection:
            _upgrade(connection, "2b89218899b9")
            ask_id = _legacy_ask(connection, seq=1, ask_id="which", kind="question", summary="Which parser?",
                                 questions=[AskQuestion(text="Which parser?")])
            connection.execute(sa.text("UPDATE asks SET questions = :questions WHERE ask_id = :ask_id"),
                               {"questions": json.dumps(before), "ask_id": ask_id})
        run_factory_migrations(db_uri=factory_home.db_uri)
        (stored,), = factory_home.rows(sql="SELECT questions FROM asks")
        assert [question["options"] for question in json.loads(stored)] == [
            [{"label": "fast", "description": None}, {"label": "strict", "description": None}], [],
        ]
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, "2b89218899b9")
        (stored,), = factory_home.rows(sql="SELECT questions FROM asks")
        assert json.loads(stored) == before
    finally:
        engine.dispose()


#: The parent of the revision that keeps each ask's close time.
CLOSE_PARENT = "9f6704ea8d32"


def test_the_close_revision_backfills_each_closed_asks_close_from_its_answer_or_latest_event(factory_home):
    """An answer closed at its answer; a withdrawal or expiry at its latest closing event, which a Library
    question that no harness holds writes with no session; a closed ask whose event is gone at its opening."""
    engine = migration_engine(db_uri=factory_home.db_uri)
    question = [AskQuestion(text="Which suite?")]
    asks = {
        "answered": dict(state="answered", decision=None, answered_in="inbox", answered_at=AT + timedelta(seconds=10)),
        "withdrawn": dict(state="withdrawn"),
        "page": dict(state="withdrawn", page_id="page-1", line=3, item_key="q1", harness=None),
        "expired": dict(state="expired"),
        "open": dict(state="open"),
    }
    closes = [
        ("withdrawn", "ask.withdrawn", "agent", 20), ("withdrawn", "ask.withdrawn", "agent", 30),
        ("page", "ask.withdrawn", None, 40), ("page", "ask.withdrawn", "agent", 99),
    ]
    try:
        with engine.begin() as connection:
            _upgrade(connection, CLOSE_PARENT)
            table = sa.Table("asks", sa.MetaData(), autoload_with=connection)
            events = sa.Table("factory_events", sa.MetaData(), autoload_with=connection)
            for seq, (ask_id, fields) in enumerate(asks.items(), start=1):
                ask = Ask(**{
                    "ask_id": ask_id, "kind": "question", "summary": "Which suite?", "session_id": "agent",
                    "harness": "claude_code", "opened_at": AT, "questions": question, "answerable_in": ["inbox"],
                    "opened_seq": seq, **fields,
                })
                stored = ask_row(ask=ask, source="mcp", **SCOPE).model_dump()
                stored.pop("closed_at")
                connection.execute(sa.insert(table), stored)
            for seq, (ask_id, kind, session_id, seconds) in enumerate(closes, start=10):
                at = AT + timedelta(seconds=seconds)
                connection.execute(sa.insert(events), {
                    "seq": seq, "event_id": f"event-{seq}", "schema_version": 1, "kind": kind, "at": at,
                    "received_at": at, **SCOPE, "session_id": session_id, "harness": None, "source": "sidecar",
                    "data": {"ask_id": ask_id, "reason": "Agent ended"},
                })
            connection.exec_driver_sql("UPDATE factory_stream SET last_seq = 13")
        run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            table = sa.Table("asks", sa.MetaData(), autoload_with=connection)
            closed = dict(connection.execute(sa.select(table.c.ask_id, table.c.closed_at)).all())
        # The page question's event with a session is another ask's, as _scope never writes one for it.
        assert closed == {
            "answered": (AT + timedelta(seconds=10)).replace(tzinfo=None),
            "withdrawn": (AT + timedelta(seconds=30)).replace(tzinfo=None),
            "page": (AT + timedelta(seconds=40)).replace(tzinfo=None),
            "expired": AT.replace(tzinfo=None),
            "open": None,
        }
        with engine.begin() as connection:
            config = factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, CLOSE_PARENT)
            assert "closed_at" not in {column["name"] for column in sa.inspect(connection).get_columns("asks")}
    finally:
        engine.dispose()
