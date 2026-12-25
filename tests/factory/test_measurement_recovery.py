"""Turn coverage and event-time behavior when hooks and measurements arrive out of order."""

from contextlib import contextmanager

import pytest
from alembic import command

from cowork.factory import measurement_writer
from cowork.factory.connection_rules import migration_engine
from cowork.factory.lineage import factory_alembic_config
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.price_refresh import seed_prices
from tests.factory.test_measurement_timing import call, credited, emit, when
from tests.factory.test_session_records import _launch


def turn_times(measurement_store):
    return measurement_store.rows(sql="""
        SELECT working_seconds, waiting_on_person_seconds, idle_gap_seconds, complete
          FROM factory_turn_records ORDER BY turn_index
    """)


@contextmanager
def previous_measurement_schema(store, revision="aa09f73c815b"):
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as db:
            config = factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, revision)
            yield db
            command.upgrade(config, "heads")
    finally:
        engine.dispose()


@pytest.mark.sqlite_only
def test_anton_accounting_upgrade_keeps_older_settled_and_pending_data(measurement_store):
    store = measurement_store
    seed_prices(db_uri=store.db_uri)
    emit(store, "turn.started", 0, turn_index=0, opened_by="user")
    call(store, "settled", 0)
    call(store, "pending", 10)
    emit(store, "turn.ended", 20, turn_index=0, reason="stop")
    with previous_measurement_schema(store, revision="d6b9ae850cab") as db:
        assert db.exec_driver_sql("SELECT request_id, usd_list FROM factory_request_records").all() == [("settled", 5000)]
        assert db.exec_driver_sql("""
            SELECT count(*) FROM factory_price_entries WHERE json_type(details, '$.usd_per_mtok_image_input') IS NOT NULL
              OR json_type(details, '$.usd_per_mtok_image_output') IS NOT NULL
        """).scalar_one() == 0
        assert db.exec_driver_sql("""
            UPDATE factory_pending_requests SET payload = json_remove(payload, '$.gateway_session_id',
                '$.anton_role', '$.usage_known', '$.tokens.image_input', '$.tokens.image_output')
            WHERE request_id = 'pending'
        """).rowcount == 1
    assert flush_due_requests(db_uri=store.db_uri, now=when(50)) == 1
    assert store.rows(sql="SELECT request_id, usd_list, payer, usage_known FROM factory_request_records ORDER BY request_id") == [
        ("pending", 5000, None, 1), ("settled", 5000, None, 1),
    ]
    assert store.rows(sql="SELECT DISTINCT image_input, image_output FROM factory_measurement_slices") == [(0, 0)]
    assert store.rows(sql="SELECT anton_mindshub_used FROM factory_session_records") == [(0,)]
    for cycle in range(2):
        if cycle:
            with previous_measurement_schema(store, revision="d6b9ae850cab"):
                pass
        seed_prices(db_uri=store.db_uri)
        seed_prices(db_uri=store.db_uri)
        assert store.rows(sql="""
            SELECT count(*), count(json_extract(details, '$.usd_per_mtok_image_output')) FROM factory_price_entries
            WHERE alias = 'gpt-image-2.6-flare'
        """) == [(cycle + 2, 1)]


@pytest.mark.sqlite_only
def test_upgrade_restores_claimed_time_for_later_ask_correction(measurement_store):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    call(measurement_store, "settled", 0)
    call(measurement_store, "pending", 100)
    emit(measurement_store, "tool.used", 110, tool_name="Read", success=True)
    with previous_measurement_schema(measurement_store) as db:
        # aa09 kept only the unclaimed tail [100,110), after deleting [0,100).
        spans = db.exec_driver_sql("SELECT began_at,ended_at FROM factory_unclaimed_work").all()
        assert spans == [(when(100).strftime("%Y-%m-%d %H:%M:%S.%f"), when(110).strftime("%Y-%m-%d %H:%M:%S.%f"))]
    emit(measurement_store, "ask.opened", 20, ask_id="a", kind="permission", summary="Continue?", answerable_in=["inbox"])
    emit(measurement_store, "ask.answered", 80, ask_id="a", answered_in="inbox", decision="allow")
    emit(measurement_store, "turn.ended", 120, turn_index=0, reason="stop")
    flush_due_requests(db_uri=measurement_store.db_uri, now=when(150))
    assert turn_times(measurement_store) == [(60, 60, 0, 0)]
    assert credited(measurement_store) == [("pending", 20), ("settled", 100)]


@pytest.mark.sqlite_only
def test_upgrade_schedules_old_clockless_request_at_the_exact_stop_deadline(measurement_store):
    call(measurement_store, "orphan", 0)
    emit(measurement_store, "turn.ended", 10.999999, turn_index=0, reason="stop")
    with previous_measurement_schema(measurement_store) as db:
        assert db.exec_driver_sql("SELECT count(*) FROM factory_turn_clocks").scalar_one() == 0
        assert db.exec_driver_sql("UPDATE factory_pending_requests SET due_at=NULL").rowcount == 1
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(40.999998)) == 0
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(40.999999)) == 1
    assert credited(measurement_store) == [("orphan", 0)]


def test_lost_start_preserves_deadline_for_existing_and_later_usage(measurement_store):
    call(measurement_store, "before", 1)
    emit(measurement_store, "turn.ended", 10, turn_index=0, reason="stop")
    call(measurement_store, "after", 4, received=15, maker="subagent", agent_id="worker")
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(39)) == 0
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(40)) == 2
    assert credited(measurement_store) == [("after", 0), ("before", 0)]
    assert turn_times(measurement_store) == []


def test_delayed_start_recovers_the_already_observed_stop_and_request_times(measurement_store):
    call(measurement_store, "only", 600)
    emit(measurement_store, "turn.ended", 1200, turn_index=0, reason="stop")
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    assert turn_times(measurement_store) == [(1200, 0, 0, 1)]
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(1230)) == 1
    assert credited(measurement_store) == [("only", 600)]


def test_first_stop_after_upgrade_recovers_the_recorded_opening(measurement_store, monkeypatch):
    with monkeypatch.context() as patch:
        # The prior sidecar appended the events before the measurement projector existed.
        patch.setattr(measurement_writer, "observe_measurement_event", lambda **_: None)
        emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
        emit(measurement_store, "tool.used", 600, tool_name="Read", success=True)
        emit(measurement_store, "ask.opened", 700, ask_id="a", kind="permission", summary="Continue?", answerable_in=["inbox"])
        emit(measurement_store, "ask.answered", 800, ask_id="a", answered_in="inbox", decision="allow")
    emit(measurement_store, "turn.ended", 1200, turn_index=0, reason="stop")
    assert turn_times(measurement_store) == [(1100, 100, 0, 1)]


def test_request_received_before_its_turn_opens_breaks_later_silence(measurement_store):
    call(measurement_store, "only", 600)
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    emit(measurement_store, "turn.ended", 1200, turn_index=0, reason="stop")
    flush_due_requests(db_uri=measurement_store.db_uri, now=when(1230))
    assert turn_times(measurement_store) == [(1200, 0, 0, 1)]
    assert credited(measurement_store) == [("only", 600)]


@pytest.mark.parametrize(("opener", "source", "closer", "expected"), [
    ("mail", "sidecar", "hook", "hook"), ("user", "hook", "agent_view", "agent_view"),
])
def test_turn_boundary_provenance(measurement_store, opener, source, closer, expected):
    emit(measurement_store, "turn.started", 0, source=source, turn_index=0, opened_by=opener)
    call(measurement_store, "only", 0)
    emit(measurement_store, "turn.ended", 5, source=closer, turn_index=0, reason="stop")
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(35)) == 1
    assert credited(measurement_store) == [("only", 5)]
    assert measurement_store.rows(sql="SELECT opened_by, source FROM factory_turn_records") == [(opener, expected)]


def test_relaunch_ends_abandoned_turn_and_schedules_its_tail(measurement_store, factory_work_item_project):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    call(measurement_store, "abandoned", 0)
    _launch(store=measurement_store, project=factory_work_item_project, session_id="tab", work_item_id=None, at=when(100))
    emit(measurement_store, "turn.started", 120, turn_index=1, opened_by="user")
    emit(measurement_store, "turn.ended", 130, turn_index=1, reason="stop")
    emit(measurement_store, "session.ended", 140, reason="end_agent")
    assert turn_times(measurement_store) == [(100, 0, 0, 0), (10, 0, 0, 1)]
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(140)) == 1
    assert credited(measurement_store) == [("abandoned", 100)]
    assert measurement_store.rows(sql="SELECT working_seconds FROM factory_run_rollups") == [(110,)]


@pytest.mark.parametrize("late_kind", ["tool", "request"])
def test_late_observation_between_events_breaks_their_idle_gap(measurement_store, late_kind):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    call(measurement_store, "first", 0)
    emit(measurement_store, "tool.used", 1000, tool_name="Read", success=True)
    if late_kind == "request":
        call(measurement_store, "second", 500, received=1000)
    else:
        emit(measurement_store, "tool.used", 500, tool_name="Read", success=True)
    emit(measurement_store, "turn.ended", 1001, turn_index=0, reason="stop")
    flush_due_requests(db_uri=measurement_store.db_uri, now=when(1031))
    assert turn_times(measurement_store) == [(1001, 0, 0, 1)]
    assert sum(seconds for _, seconds in credited(measurement_store)) == 1001


def test_delayed_stop_shortens_the_last_silence_below_the_idle_threshold(measurement_store):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    call(measurement_store, "only", 0)
    emit(measurement_store, "tool.used", 1000, tool_name="Read", success=True)
    emit(measurement_store, "turn.ended", 10, turn_index=0, reason="stop")
    assert turn_times(measurement_store) == [(10, 0, 0, 1)]
    flush_due_requests(db_uri=measurement_store.db_uri, now=when(40))
    assert credited(measurement_store) == [("only", 10)]


def test_late_ask_reclassifies_settled_time_without_rewriting_the_request(measurement_store):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    call(measurement_store, "first", 0)
    call(measurement_store, "second", 100)
    emit(measurement_store, "ask.opened", 20, ask_id="a", kind="permission", summary="Continue?", answerable_in=["inbox"])
    emit(measurement_store, "ask.answered", 80, ask_id="a", answered_in="inbox", decision="allow")
    emit(measurement_store, "turn.ended", 120, turn_index=0, reason="stop")
    flush_due_requests(db_uri=measurement_store.db_uri, now=when(150))
    assert credited(measurement_store) == [("first", 100), ("second", 20)]
    assert turn_times(measurement_store) == [(60, 60, 0, 0)]
    assert measurement_store.rows(sql="SELECT working_seconds, waiting_on_person_seconds FROM factory_run_rollups") == [(60, 60)]


def test_late_opening_before_turn_start_changes_the_active_wait(measurement_store):
    emit(measurement_store, "turn.started", 100, turn_index=0, opened_by="user")
    emit(measurement_store, "ask.opened", 90, ask_id="a", kind="permission", summary="Continue?", answerable_in=["inbox"])
    emit(measurement_store, "ask.answered", 130, ask_id="a", answered_in="inbox", decision="allow")
    emit(measurement_store, "turn.ended", 140, turn_index=0, reason="stop")
    assert turn_times(measurement_store) == [(10, 30, 0, 1)]


def test_gap_report_after_stop_changes_effective_coverage_only(measurement_store):
    for index, start in enumerate([0, 20, 40]):
        emit(measurement_store, "turn.started", start, turn_index=index, opened_by="user")
        emit(measurement_store, "turn.ended", start + 10, turn_index=index, reason="stop")
    emit(measurement_store, "adapter.degraded", 60, reason="restart", gap=[when(22), when(25)])
    assert measurement_store.rows(sql="SELECT complete FROM factory_turn_record_facts ORDER BY turn_index") == [(1,), (1,), (1,)]
    assert measurement_store.rows(sql="SELECT complete FROM factory_turn_records ORDER BY turn_index") == [(1,), (0,), (1,)]
