"""Upgrade the two pending queues populated by the original Claude telemetry receiver."""

import hashlib
import json

import pytest
from alembic import command

from cowork.factory import events
from cowork.factory.connection_rules import migration_engine
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.otlp_observations import Observation, decode_logs
from cowork.factory.otlp_store import ingest_logs
from cowork.factory.write_path import dispose_engines
from tests.factory.test_measurement_timing import when
from tests.factory.test_otlp_observations import _group, _record
from tests.factory.test_otlp_store import boundary, launch, request, tab as telemetry_tab
from tests.factory.test_session_records import _turn_started

tab = telemetry_tab

# Each test downgrades the SQLite lineage to an older revision and upgrades it again, and the PostgreSQL lineage
# starts at one baseline with no earlier revisions.
pytestmark = pytest.mark.sqlite_only


def _upgrade(store, check_previous=None):
    dispose_engines()
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "d46ae7f16144")
            if check_previous:
                check_previous(db)
            command.upgrade(config, "heads")
    finally:
        engine.dispose()


def _hook(store, cap, child, name, conversation):
    append_event(db_uri=store.db_uri, event=events.SubagentStarted(
        user_id="owner", project_id=cap.scope.project_id, session_id=cap.session_id, harness="claude_code",
        harness_session_id=conversation, source="hook", at=when(2),
        data=events.SubagentStartedData(agent_id=child, agent_type=name),
    ))


def _open(store, cap, index, prompt, conversation):
    opener = _turn_started(project=cap.scope.project_id, session_id=cap.session_id, index=index,
                           at=when(1), harness_id=conversation)
    append_event(db_uri=store.db_uri, event=opener.model_copy(update={"prompt_id": prompt}))


def test_upgrade_scrubs_buffer_before_correlation_and_keeps_the_old_id_on_replay(tab):
    store, cap = tab
    attrs = {"model": "opus", "agent.name": "private-source", "agent_id": "worker", "query_source": "subagent"}
    old = Observation(kind="api_error", at=when(3), prompt_id="later", attributes=attrs)
    same_call = [request("duplicate", 4, "later", **{**attrs, "agent.name": name})
                 for name in ("private-first", "private-second")]
    ingest_logs(capability=cap, observations=[old, *same_call])
    identity = [cap.scope.launch_seq, "api_error", when(3).isoformat(), None, "later", attrs]
    expected = "otlp:" + hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    _upgrade(store)
    rows = store.rows(sql="SELECT digest, observation FROM factory_pending_claude_observations ORDER BY at")
    assert len(rows) == 2
    for digest, raw in rows:
        assert "private-" not in raw
        assert json.loads(raw)["attributes"]["agent.name"] == "custom"
        assert digest == hashlib.sha256(raw.encode()).hexdigest()
    first = Observation.model_validate_json(rows[0][1])
    assert first.fallback_request_id == expected

    def previous_reader(db):
        raw = db.exec_driver_sql("SELECT observation FROM factory_pending_claude_observations ORDER BY at LIMIT 1").scalar_one()
        pending = json.loads(raw)
        assert set(pending) == {"kind", "at", "prompt_id", "attributes"}
        assert pending["attributes"]["request_id"] == expected
        assert pending["attributes"]["agent.name"] == "custom"

    _upgrade(store, previous_reader)
    assert store.rows(sql="SELECT digest, observation FROM factory_pending_claude_observations ORDER BY at") == rows
    replay = _record("api_error", **{**attrs, "prompt.id": "later", "query_source": "private-source"})
    replay["timeUnixNano"] = str(int(when(3).timestamp()) * 1_000_000_000)
    reports = decode_logs(payload={"resourceLogs": [_group(replay)]}, launch_seq=cap.scope.launch_seq)
    assert reports == [first]
    ingest_logs(capability=cap, observations=reports)
    assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations") == [(2,)]
    _hook(store, cap, "worker", "Auditor", "matching")
    _open(store, cap, 1, "later", "matching")
    boundary(store, cap, 5, 1, open_turn=False, prompt="later")
    flush_due_requests(db_uri=store.db_uri, now=when(40))
    assert store.rows(sql="SELECT request_id,agent_type FROM factory_request_records ORDER BY request_id") == [
        ("duplicate", "Auditor"), (expected, "Auditor"),
    ]


def test_upgrade_recovers_only_scoped_correlated_types_and_preserves_settled_history(tab):
    store, old_cap = tab
    _open(store, old_cap, 0, "settled", "first")
    ingest_logs(capability=old_cap, observations=[request("settled", 2, "settled", **{"agent.name": "Historical"})])
    boundary(store, old_cap, 5, 0, open_turn=False, prompt="settled")
    flush_due_requests(db_uri=store.db_uri, now=when(40))
    records = "SELECT agent_type FROM factory_request_records WHERE request_id='settled'"
    events_sql = "SELECT data FROM factory_events WHERE kind='usage.request' AND source_event_id='settled'"
    historical_events = store.rows(sql=events_sql)
    assert len(historical_events) == 1
    _hook(store, old_cap, "reused", "PreviousLaunch", "conversation")
    cap = launch(store, old_cap.scope.project_id, second=10)
    _open(store, cap, 1, "active", "conversation")
    _hook(store, cap, "confirmed", "Reviewer", "conversation")
    _hook(store, cap, "reused", "AnotherConversation", "different")
    inputs = {"confirmed": "old-source", "reused": "private", "builtin": "Explore", "unknown": "private"}
    ingest_logs(capability=cap, observations=[
        request(child, 3, "active", **{"agent_id": child, "agent.name": name, "query_source": "subagent"})
        for child, name in inputs.items()
    ])
    ingest_logs(capability=cap, observations=[request("session", 3, "active")])

    def original_payloads(db):
        db.exec_driver_sql("""UPDATE factory_pending_requests SET payload=json_remove(payload,'$.provider','$.query_source')
                              WHERE request_id<>'builtin'""")
        db.exec_driver_sql("""UPDATE factory_pending_requests SET payload=json_set(payload,'$.route','mindshub')
                              WHERE request_id='unknown'""")

    _upgrade(store, original_payloads)
    assert store.rows(sql="""SELECT request_id,json_extract(payload,'$.agent_type'),
        json_extract(payload,'$.provider'),json_extract(payload,'$.query_source')
        FROM factory_pending_requests ORDER BY request_id""") == [
        ("builtin", "Explore", "anthropic", "subagent"), ("confirmed", "Reviewer", "anthropic", "subagent"),
        ("reused", "custom", "anthropic", "subagent"), ("session", None, "anthropic", "other"),
        ("unknown", "custom", None, "subagent"),
    ]
    assert store.rows(sql=records) == [("Historical",)]
    assert store.rows(sql=events_sql) == historical_events
