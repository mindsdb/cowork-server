"""Delayed Claude observations retain their turn, type and replay state across restarts."""

from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from alembic import command
from sqlmodel import col

from cowork.factory import events, otlp_store
from cowork.factory.connection_rules import migration_engine
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.measurement_writer import _next_deadline, flush_due_requests
from cowork.factory.models import PendingClaudeObservation
from cowork.factory.write_path import dispose_engines, read_transaction
from tests.factory.test_measurement_timing import when
from tests.factory.test_otlp_store import boundary, launch, no_silence_checks, recorded, request, tab as telemetry_tab

pytestmark = pytest.mark.usefixtures(no_silence_checks.__name__)

tab = telemetry_tab


def _utc(value: datetime | str) -> datetime:
    """A stored moment as an aware UTC datetime: SQLite keeps it as ISO text with no zone, which reads as UTC,
    and PostgreSQL returns an aware datetime, which ``astimezone`` moves to UTC whatever the session's zone."""
    moment = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return moment.astimezone(UTC) if moment.tzinfo else moment.replace(tzinfo=UTC)


@pytest.mark.parametrize("prompt_id", ["native-id-without-receipt", None])
def test_mail_wake_requests_use_only_an_unambiguous_closed_interval(tab, prompt_id):
    store, cap = tab
    envelope = dict(user_id="owner", project_id=cap.scope.project_id, session_id=cap.session_id,
                    harness="claude_code", source="sidecar")

    def open_mail(second, index):
        append_event(db_uri=store.db_uri, event=events.TurnStarted(
            **envelope, at=when(second), data=events.TurnStartedData(turn_index=index, opened_by="mail"),
        ))

    open_mail(0, 1)
    otlp_store.ingest_logs(capability=cap, observations=[request("unique", 2, prompt_id)])
    assert recorded(store) == []
    boundary(store, cap, 4, 1, open_turn=False, prompt=None)
    open_mail(5, 2)
    boundary(store, cap, 6, 3, open_turn=True, prompt=None)
    otlp_store.ingest_logs(capability=cap, observations=[request("overlap", 7, prompt_id)])
    boundary(store, cap, 8, 3, open_turn=False, prompt=None)
    boundary(store, cap, 9, 2, open_turn=False, prompt=None)
    flush_due_requests(db_uri=store.db_uri, now=when(60))
    assert recorded(store) == [("unique", 1, 21)]
    assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations") == [(1,)]


def test_only_a_unique_closed_idless_hook_turn_matches_by_time(tab):
    store, cap = tab
    boundary(store, cap, 0, 1, open_turn=True, prompt=None)
    otlp_store.ingest_logs(capability=cap, observations=[request("legacy", 2, "older-cli")])
    assert recorded(store) == []
    boundary(store, cap, 5, 1, open_turn=False, prompt=None)
    boundary(store, cap, 6, 2, open_turn=True, prompt="known")
    otlp_store.ingest_logs(capability=cap, observations=[request("conflict", 7, "different")])
    boundary(store, cap, 8, 2, open_turn=False, prompt="known")
    boundary(store, cap, 9, 3, open_turn=True, prompt=None)
    boundary(store, cap, 10, 4, open_turn=True, prompt=None)
    otlp_store.ingest_logs(capability=cap, observations=[request("ambiguous", 11, None)])
    boundary(store, cap, 12, 3, open_turn=False, prompt=None)
    boundary(store, cap, 13, 4, open_turn=False, prompt=None)
    boundary(store, cap, 14, 5, open_turn=True, prompt="known-overlap")
    boundary(store, cap, 15, 6, open_turn=True, prompt=None)
    otlp_store.ingest_logs(capability=cap, observations=[request("overlapping-known", 16, None)])
    boundary(store, cap, 17, 6, open_turn=False, prompt=None)
    boundary(store, cap, 18, 5, open_turn=False, prompt="known-overlap")
    flush_due_requests(db_uri=store.db_uri, now=when(60))
    assert recorded(store) == [("legacy", 1, 21)]
    assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations") == [(3,)]


@pytest.mark.parametrize("identified", [False, True])
def test_custom_group_survives_until_its_type_or_deadline(tab, identified):
    store, cap = tab
    boundary(store, cap, 1, 1, open_turn=True, prompt="custom")
    reports = [request(f"call-{index}", index, "custom", **{
        "agent_id": "child", "agent.name": "custom", "query_source": "subagent",
    }) for index in (2, 4, 3)]
    otlp_store.ingest_logs(capability=cap, observations=[*reports, *reports])
    boundaries = store.rows(sql="SELECT request_id, claim_until FROM factory_pending_requests ORDER BY request_id")
    assert [(key, _utc(end) if end else None) for key, end in boundaries] == [
        ("call-2", when(3)), ("call-3", when(4)), ("call-4", None),
    ]
    boundary(store, cap, 5, 1, open_turn=False, prompt="custom")
    dispose_engines()
    flush_due_requests(db_uri=store.db_uri, now=when(33))
    assert recorded(store) == []
    if identified:
        append_event(db_uri=store.db_uri, event=events.SubagentStarted(
            user_id="owner", project_id=cap.scope.project_id, session_id=cap.session_id, harness="claude_code",
            source="hook", at=when(2), data=events.SubagentStartedData(agent_id="child", agent_type="Analyst"),
        ))
    flush_due_requests(db_uri=store.db_uri, now=when(36))
    expected = "Analyst" if identified else "custom"
    assert store.rows(sql="SELECT agent_type, working_seconds FROM factory_request_records ORDER BY began_at") == [
        (expected, 1), (expected, 1), (expected, 1),
    ]
    assert store.rows(sql="SELECT agent_type, runs, requests, usd_list FROM factory_subagent_rollups") == [(expected, 1, 3, 63)]


def test_identified_custom_requests_with_successors_can_settle_before_stop(tab):
    store, cap = tab
    boundary(store, cap, 1, 1, open_turn=True, prompt="custom")
    reports = [request(f"call-{index}", index, "custom", **{
        "agent_id": "child", "agent.name": "custom", "query_source": "subagent",
    }) for index in (2, 3, 4)]
    otlp_store.ingest_logs(capability=cap, observations=reports)
    append_event(db_uri=store.db_uri, event=events.SubagentStarted(
        user_id="owner", project_id=cap.scope.project_id, session_id=cap.session_id, harness="claude_code",
        source="hook", at=when(2), data=events.SubagentStartedData(agent_id="child", agent_type="Analyst"),
    ))
    dispose_engines()
    flush_due_requests(db_uri=store.db_uri)
    assert recorded(store) == [("call-2", 1, 21), ("call-3", 1, 21)]
    assert store.rows(sql="SELECT agent_type, runs, requests FROM factory_subagent_rollups") == [("Analyst", 1, 2)]


@pytest.mark.parametrize("exit_kind", ["session.ended", "interrupted", "stopped"])
def test_unmatched_rows_expire_after_terminal_grace_even_after_restart(tab, exit_kind):
    store, cap = tab
    boundary(store, cap, 1, 1, open_turn=True, prompt="known")
    otlp_store.ingest_logs(capability=cap, observations=[request("missing", 2, "other")])
    envelope = dict(user_id="owner", project_id=cap.scope.project_id, session_id=cap.session_id,
                    harness="claude_code", at=when(5))
    if exit_kind == "stopped":
        boundary(store, cap, 4, 1, open_turn=False, prompt="known")
        append_event(db_uri=store.db_uri, event=events.StopRequested(
            **envelope, source="window", data=events.StopRequestedData(attempt_id="stop"),
        ))
        append_event(db_uri=store.db_uri, event=events.Stopped(
            **envelope, source="sidecar", data=events.StoppedData(attempt_id="stop", how="now", turn_index=1),
        ))
    elif exit_kind == "session.ended":
        append_event(db_uri=store.db_uri, event=events.SessionEnded(
            **envelope, source="launcher", data=events.ReasonData(reason="process_exit"),
        ))
    else:
        append_event(db_uri=store.db_uri, event=events.Interrupted(
            **envelope, source="launcher", data=events.InterruptedData(exit_code=2),
        ))
    otlp_store.ingest_logs(capability=cap, observations=[request("late-missing", 3, "other")])
    dispose_engines()
    deadline = _next_deadline(db_uri=store.db_uri)
    assert deadline is not None
    flush_due_requests(db_uri=store.db_uri, now=deadline - timedelta(seconds=1))
    assert store.rows(sql="SELECT COUNT(*) FROM factory_pending_claude_observations") == [(2,)]
    # Each row's grace runs from the real clock: one from the agent's end, one from the late report's
    # arrival. A slow runner can put those seconds apart, so flush past the later row's deadline.
    with read_transaction(db_uri=store.db_uri) as session:
        last = session.scalar(sa.select(sa.func.max(col(PendingClaudeObservation.expires_at))))
    assert last is not None and last >= deadline
    flush_due_requests(db_uri=store.db_uri, now=last + timedelta(seconds=2))
    assert store.rows(sql="SELECT COUNT(*) FROM factory_pending_claude_observations") == [(0,)]
    assert recorded(store) == []


def test_pending_backlog_replays_across_bounded_transactions_and_restart(tab, monkeypatch):
    store, cap = tab
    monkeypatch.setattr(otlp_store, "BATCH_SIZE", 2)
    reports = [request(f"req-{index}", index, "batch") for index in range(1, 16)]
    otlp_store.ingest_logs(capability=cap, observations=reports)
    boundary(store, cap, 0, 1, open_turn=True, prompt="batch")
    assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations") == [(13,)]
    boundary(store, cap, 18, 1, open_turn=False, prompt="batch")
    other = launch(store, cap.scope.project_id, session_id="other")
    boundary(store, other, 0, 1, open_turn=True, prompt="independent")
    otlp_store.ingest_logs(capability=other, observations=[request("other-call", 1, "independent")])
    boundary(store, other, 2, 1, open_turn=False, prompt="independent")
    dispose_engines()
    flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC))
    assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations")[0][0] > 0
    assert store.rows(sql="SELECT count(*) FROM factory_request_records WHERE session_id='other'") == [(1,)]
    for _ in range(10):
        flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC))
    assert store.rows(sql="SELECT COUNT(*) FROM factory_pending_claude_observations") == [(0,)]
    assert store.rows(sql="SELECT count(*), sum(usd_list), sum(working_seconds) FROM factory_request_records WHERE session_id='tab'") == [(15, 315, 17)]
    otlp_store.ingest_logs(capability=cap, observations=reports)
    assert len(recorded(store)) == 16


def test_worker_recovers_a_whole_export_if_its_handler_stops_after_staging(tab, monkeypatch):
    store, cap = tab
    monkeypatch.setattr(otlp_store, "BATCH_SIZE", 2)
    boundary(store, cap, 1, 1, open_turn=True, prompt="batch")
    reports = [request(f"call-{second}", second, "batch") for second in (2, 3, 4, 5, 6)]
    with monkeypatch.context() as handler:
        handler.setattr(otlp_store, "_drain_export_batch", lambda *args: None)
        otlp_store.ingest_logs(capability=cap, observations=reports)
    assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations WHERE replay_at IS NOT NULL") == [(5,)]
    dispose_engines()
    for _ in range(3):
        flush_due_requests(db_uri=store.db_uri)
    boundary(store, cap, 7, 1, open_turn=False, prompt="batch")
    otlp_store.ingest_logs(capability=cap, observations=reports)
    flush_due_requests(db_uri=store.db_uri)
    assert store.rows(sql="SELECT count(*), sum(usd_list) FROM factory_request_records") == [(5, 105)]
    assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations") == [(0,)]


@pytest.mark.sqlite_only
def test_upgrade_schedules_existing_unmatched_rows_and_expires_only_inactive_tabs(tab):
    store, active = tab
    stopped = launch(store, active.scope.project_id, session_id="stopped")
    for cap in (stopped, active):
        otlp_store.ingest_logs(capability=cap, observations=[request("missing", 2, "unseen")])
    boundary(store, stopped, 1, 1, open_turn=True, prompt="known")
    boundary(store, stopped, 4, 1, open_turn=False, prompt="known")
    envelope = dict(user_id="owner", project_id=stopped.scope.project_id, session_id=stopped.session_id,
                    harness="claude_code", at=when(5))
    append_event(db_uri=store.db_uri, event=events.StopRequested(
        **envelope, source="window", data=events.StopRequestedData(attempt_id="stop"),
    ))
    append_event(db_uri=store.db_uri, event=events.Stopped(
        **envelope, source="sidecar", data=events.StoppedData(attempt_id="stop", how="now", turn_index=1),
    ))
    dispose_engines()
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "d46ae7f16144")
            command.upgrade(config, "heads")
    finally:
        engine.dispose()
    assert store.rows(sql="""SELECT session_id, replay_at IS NOT NULL, expires_at IS NOT NULL
        FROM factory_pending_claude_observations ORDER BY session_id""") == [("stopped", 1, 1), ("tab", 1, 0)]
    flush_due_requests(db_uri=store.db_uri, now=datetime.now(UTC) + timedelta(seconds=35))
    assert store.rows(sql="SELECT session_id FROM factory_pending_claude_observations") == [("tab",)]


def test_deadline_during_a_staged_export_preserves_all_admitted_work(tab, monkeypatch):
    from unittest.mock import Mock

    store, cap = tab
    monkeypatch.setattr(otlp_store, "BATCH_SIZE", 1)
    clock = Mock(wraps=datetime)
    monkeypatch.setattr(otlp_store, "datetime", clock)
    boundary(store, cap, 0, 1, open_turn=True, prompt="one")
    first = request("first", 0, "one")
    second = request("second", 20, "one")
    for report in (first, second):
        clock.now.return_value = report.at
        otlp_store.ingest_logs(capability=cap, observations=[report])
    boundary(store, cap, 1220, 1, open_turn=False, prompt="one")
    assert store.rows(sql="SELECT working_seconds, idle_gap_seconds FROM factory_turn_records") == [(20, 1200)]
    clock.now.return_value = when(1249)
    drain_batch = otlp_store._drain_export_batch
    ticked = False

    def tick_after_first_chunk(*args):
        nonlocal ticked
        drain_batch(*args)
        if not ticked:
            ticked = True
            flush_due_requests(db_uri=store.db_uri, now=when(1251))
            # The worker processed one duplicate. The middle-of-gap report is still
            # queued, so neither the second call nor its idle interval can be finalized.
            assert store.rows(sql="SELECT request_id FROM factory_request_records") == [("first",)]
            assert store.rows(sql="SELECT count(*) FROM factory_unclaimed_work WHERE idle") == [(1,)]

    monkeypatch.setattr(otlp_store, "_drain_export_batch", tick_after_first_chunk)
    otlp_store.ingest_logs(capability=cap, observations=[first, second, request("middle", 620, "one")])
    assert ticked
    flush_due_requests(db_uri=store.db_uri, now=when(1252))
    assert store.rows(sql="SELECT working_seconds, idle_gap_seconds FROM factory_turn_records") == [(1220, 0)]
    assert store.rows(sql="SELECT request_id, working_seconds FROM factory_request_records ORDER BY began_at") == [
        ("first", 20), ("second", 600), ("middle", 600),
    ]
