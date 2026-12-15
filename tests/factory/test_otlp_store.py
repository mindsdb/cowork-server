"""Correlate reports across delivery order, process restart, and launch replacement."""

import json

import pytest

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import events
from cowork.factory.event_stream import append_event
from cowork.factory import measurement_writer
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.otlp_observations import Observation
from cowork.factory.otlp_store import ingest_logs
from cowork.factory.records import launch_pick
from cowork.factory.write_path import dispose_engines
from tests.factory.test_measurement_timing import when
from tests.factory.test_session_records import _launch, _pick, _turn_ended, _turn_started


def launch(store, project, second=0, session_id="tab", launch_mode="own_login"):
    _launch(
        store=store, project=project, session_id=session_id, work_item_id=None,
        at=when(second), launch_mode=launch_mode, telemetry="cowork",
        launch=launch_pick(launched=_pick().model_copy(update={"launch_mode": launch_mode})),
    )
    ((seq,),) = store.rows(sql="SELECT max(seq) FROM factory_events WHERE kind='session.launching' AND session_id=?",
                         parameters=(session_id,))
    return CapabilityRecord("telemetry", session_id, SessionScope(
        db_uri=store.db_uri, user_id="owner", project_id=project, work_item_id=None, harness="claude_code",
        flow_agent="start_work", launch_mode=launch_mode, launch_seq=seq,
    ))


@pytest.fixture
def no_silence_checks(monkeypatch):
    """Leave the settle worker's silence checks out, for tests that read its next deadline as the request queue's
    and idle spans' only. A closed Claude Code turn would otherwise queue one, which only ``publish_silent_turns``
    pops; ``tests/factory/test_factory_coverage.py`` covers those checks."""
    monkeypatch.setattr(measurement_writer, "_check_silence_after", lambda **_: None)


@pytest.fixture
def tab(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home, launch(factory_home, factory_work_item_project)


def boundary(store, cap, second, index, *, open_turn, prompt, source="hook"):
    common = dict(project=cap.scope.project_id, session_id=cap.session_id, index=index, at=when(second), source=source)
    event = _turn_started(**common) if open_turn else _turn_ended(**common)
    append_event(db_uri=store.db_uri, event=event.model_copy(update={"prompt_id": prompt}))


def request(request_id, second, prompt, **attrs):
    return Observation(kind="api_request", at=when(second), prompt_id=prompt, attributes={
        "request_id": request_id, "model": "opus", "query_source": "main", "cost_usd": "0.000021",
        **attrs,
    })


def recorded(store):
    return store.rows(sql="SELECT request_id, turn_index, usd_list FROM factory_request_records ORDER BY request_id")


def test_early_request_replays_once_after_restart_and_stays_with_its_prompt(tab):
    store, cap = tab
    first = request("first", 3, "one")
    malformed = Observation(kind="api_request", at=when(3), prompt_id="one", attributes={})
    ingest_logs(capability=cap, observations=[malformed, first, first])
    assert store.rows(sql="SELECT COUNT(*) FROM factory_pending_claude_observations") == [(1,)]
    dispose_engines()
    boundary(store, cap, 1, 1, open_turn=True, prompt="one")
    boundary(store, cap, 7, 1, open_turn=False, prompt="one")
    boundary(store, cap, 8, 2, open_turn=True, prompt="two")
    ingest_logs(capability=cap, observations=[first, request("late", 5, "one"), request("other", 9, "unknown")])
    flush_due_requests(db_uri=store.db_uri, now=when(50))
    assert recorded(store) == [("first", 1, 21), ("late", 1, 21)]
    assert store.rows(sql="SELECT prompt_id FROM factory_pending_claude_observations") == [("unknown",)]


@pytest.mark.parametrize("idle_first", [False, True])
def test_agent_view_waits_for_both_original_event_boundaries(tab, idle_first):
    store, cap = tab
    call = request("call", 4, "no-hook")
    before = request("outside", 1, "different")
    ingest_logs(capability=cap, observations=[call, before])
    bounds = [(2, True), (8, False)]
    if idle_first:
        bounds.reverse()
    for second, opened in bounds:
        boundary(store, cap, second, 1, open_turn=opened, prompt=None, source="agent_view")
    ingest_logs(capability=cap, observations=[call])
    flush_due_requests(db_uri=store.db_uri, now=when(50))
    assert recorded(store) == [("call", 1, 21)]
    assert store.rows(sql="SELECT prompt_id FROM factory_pending_claude_observations") == [("different",)]


@pytest.mark.parametrize("idle_first", [False, True])
def test_busy_interval_counts_a_request_reported_before_the_agent_list_closes_it(tab, idle_first):
    store, cap = tab
    bounds = [(0, True), (1200, False)]
    if idle_first:
        bounds.reverse()
    second, opened = bounds[0]
    boundary(store, cap, second, 1, open_turn=opened, prompt=None, source="agent_view")
    ingest_logs(capability=cap, observations=[request("midpoint", 600, "no-hook")])
    second, opened = bounds[1]
    boundary(store, cap, second, 1, open_turn=opened, prompt=None, source="agent_view")
    flush_due_requests(db_uri=store.db_uri, now=when(1230))
    assert store.rows(sql="SELECT working_seconds FROM factory_request_records") == [(600,)]
    assert store.rows(sql="SELECT working_seconds, idle_gap_seconds FROM factory_turn_records") == [(1200, 0)]
    assert store.rows(sql="SELECT working_seconds FROM factory_turn_rollups") == [(1200,)]
    assert store.rows(sql="SELECT working_seconds FROM factory_run_rollups") == [(1200,)]


def test_a_relaunch_drops_unmatched_old_facts_and_rejects_the_old_capability(tab):
    store, old = tab
    call = request("prior", 6, "shared")
    ingest_logs(capability=old, observations=[call])
    new = launch(store, old.scope.project_id, 9)
    boundary(store, new, 10, 1, open_turn=True, prompt="shared")
    ingest_logs(capability=old, observations=[call])
    boundary(store, new, 12, 1, open_turn=False, prompt="shared")
    flush_due_requests(db_uri=store.db_uri, now=when(50))
    assert recorded(store) == []
    assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations") == [(0,)]


def test_custom_request_waits_for_subagent_type_then_uses_it(tab):
    store, cap = tab
    boundary(store, cap, 1, 1, open_turn=True, prompt="one")
    call = request("custom", 4, "one", **{"agent.name": "custom", "agent_id": "abc", "query_source": "subagent"})
    ingest_logs(capability=cap, observations=[call])
    assert store.rows(sql="SELECT json_extract(payload, '$.agent_type') FROM factory_pending_requests") == [("custom",)]
    append_event(db_uri=store.db_uri, event=events.SubagentStarted(
        session_id=cap.session_id, user_id="owner", project_id=cap.scope.project_id, harness="claude_code",
        source="hook", at=when(2), prompt_id="one", data=events.SubagentStartedData(agent_id="abc", agent_type="Analyst"),
    ))
    assert store.rows(sql="SELECT json_extract(payload, '$.agent_type') FROM factory_pending_requests") == [("Analyst",)]
    boundary(store, cap, 5, 1, open_turn=False, prompt="one")
    flush_due_requests(db_uri=store.db_uri, now=when(50))
    assert store.rows(sql="SELECT agent_id, agent_type FROM factory_request_records") == [("abc", "Analyst")]


@pytest.mark.parametrize("settled", [False, True])
def test_subagent_start_after_stop_identifies_only_unsettled_attempts(tab, settled):
    store, cap = tab
    boundary(store, cap, 1, 1, open_turn=True, prompt="one")
    call = request("custom", 4, "one", **{"agent.name": "custom", "agent_id": "abc", "query_source": "subagent"})
    ingest_logs(capability=cap, observations=[call])
    boundary(store, cap, 5, 1, open_turn=False, prompt="one")
    if settled:
        flush_due_requests(db_uri=store.db_uri, now=when(40))
        assert store.rows(sql="SELECT agent_type FROM factory_request_records") == [("custom",)]
    else:
        assert store.rows(sql="SELECT count(*) FROM factory_pending_requests") == [(1,)]
    report = events.SubagentStarted(
        session_id=cap.session_id, user_id="owner", project_id=cap.scope.project_id, harness="claude_code",
        source="hook", at=when(2), prompt_id="one", data=events.SubagentStartedData(agent_id="abc", agent_type="Analyst"),
    )
    # Another conversation used the same vendor agent ID.
    append_event(db_uri=store.db_uri, event=report.model_copy(update={
        "harness_session_id": "unrelated", "data": report.data.model_copy(update={"agent_type": "Other"}),
    }))
    dispose_engines()
    append_event(db_uri=store.db_uri, event=report)
    append_event(db_uri=store.db_uri, event=report)
    flush_due_requests(db_uri=store.db_uri, now=when(40))
    expected = "custom" if settled else "Analyst"
    assert store.rows(sql="SELECT agent_type, usd_list FROM factory_request_records") == [(expected, 21)]
    assert store.rows(sql="SELECT json_extract(data, '$.agent_type') FROM factory_events WHERE kind='usage.request'") == [(expected,)]
    assert store.rows(sql="SELECT agent_type, runs, requests, usd_list FROM factory_subagent_rollups") == [(expected, 1, 1, 21)]
    assert store.rows(sql="SELECT usd_list FROM factory_run_rollups") == [(21,)]


def test_old_managed_batch_cannot_overwrite_an_explicit_false_or_restore_an_absent_flag(tab):
    store, cap = tab
    old = Observation(kind="managed_settings_resolved", at=when(2), attributes={"allowManagedModsOnly": True})
    new = Observation(kind="managed_settings_resolved", at=when(8), attributes={"cowork-factory@inline": False})
    ingest_logs(capability=cap, observations=[old, new, old])
    ((settings,),) = store.rows(sql="SELECT settings FROM factory_claude_managed_settings")
    assert json.loads(settings) == {"cowork-factory@inline": False}
