"""Replay, conversation ownership and recovery through the public request writer."""

import asyncio

import pytest
from sqlalchemy.exc import IntegrityError

from cowork.factory.measurement_contracts import RequestInput
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.notifier import notifier_for
from cowork.factory.records import record_request
from tests.factory.test_measurement_timing import emit, when


def request(name, second, **overrides):
    return RequestInput(**{
        "session_id": "tab", "request_id": name, "turn_index": 0, "model": "opus",
        "source": "otel", "route": "claude_own_sign_in", "cost_usd": "0.001",
        "began_at": when(second), "tokens": {"input_uncached": 7},
        **overrides,
    })


def submit(measurement_store, observation, at):
    record_request(db_uri=measurement_store.db_uri, request=observation, now=when(at))


def fail_inserts(store, *, trigger, request_id, message):
    """Make each insert of ``request_id`` into factory_request_records fail with ``message``, through a trigger
    named ``trigger``. SQLite's RAISE(ABORT) and PostgreSQL's check_violation both reach the writer as an
    IntegrityError."""
    if store.database is not None:
        store.execute(sql=f"""
            CREATE TRIGGER {trigger} BEFORE INSERT ON factory_request_records WHEN NEW.request_id = '{request_id}'
            BEGIN SELECT RAISE(ABORT, '{message}'); END
        """)
        return
    store.execute(sql=f"""
        CREATE FUNCTION {trigger}() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF NEW.request_id = '{request_id}' THEN
                RAISE EXCEPTION '{message}' USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
    """)
    store.execute(sql=f"""
        CREATE TRIGGER {trigger} BEFORE INSERT ON factory_request_records
        FOR EACH ROW EXECUTE FUNCTION {trigger}()
    """)


def stop_failing_inserts(store, *, trigger):
    """Drop the trigger ``fail_inserts`` made, and on PostgreSQL its function."""
    if store.database is not None:
        store.execute(sql=f"DROP TRIGGER {trigger}")
        return
    store.execute(sql=f"DROP TRIGGER {trigger} ON factory_request_records")
    store.execute(sql=f"DROP FUNCTION {trigger}()")


@pytest.mark.parametrize("legacy", [False, True])
def test_retries_with_one_producer_id_and_changed_delivery_ids(measurement_store, legacy):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    first = request("api", 0, attempt=1, source_event_id="client")
    second = request("api", 3, attempt=2, source_event_id="client")
    submit(measurement_store, first, 0)
    if legacy:
        measurement_store.execute(sql="UPDATE factory_pending_requests SET source_event_id='client'")
    submit(measurement_store, first.model_copy(update={"request_id": "alias-1"}), 1)
    submit(measurement_store, second, 3)
    if legacy:
        measurement_store.execute(sql="UPDATE factory_events SET source_event_id='client' WHERE kind='usage.request'")
    submit(measurement_store, first.model_copy(update={"request_id": "alias-1-again"}), 4)
    submit(measurement_store, second.model_copy(update={"request_id": "alias-2"}), 4)
    emit(measurement_store, "turn.ended", 10, turn_index=0, reason="stop")
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(40)) == 1
    submit(measurement_store, second, 41)
    third = request("api", 5, attempt=3, source_event_id="client")
    submit(measurement_store, third, 42)
    submit(measurement_store, third, 43)
    assert measurement_store.rows(sql="SELECT attempt, usd_list FROM factory_request_records ORDER BY attempt") == [
        (1, 1000), (2, 1000), (3, 1000),
    ]
    assert measurement_store.rows(sql="SELECT count(DISTINCT source_event_id) FROM factory_events WHERE kind='usage.request'") == [(3,)]
    assert measurement_store.rows(sql="SELECT usd_priced FROM factory_run_rollups") == [(3000,)]


def test_measurements_use_their_turns_conversation_and_validate_explicit_ownership(measurement_store):
    # A provider can supply usage before the session-start hook.
    submit(measurement_store, request("before-start", 0), 0)
    assert measurement_store.rows(sql="SELECT \"index\" FROM factory_conversation_records") == [(1,)]
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    emit(measurement_store, "turn.ended", 2, turn_index=0, reason="stop")
    emit(measurement_store, "conversation.started", 3, opened_by="clear")
    emit(measurement_store, "turn.started", 4, turn_index=1, opened_by="user")
    second = request("after-clear", 5, turn_index=1)
    for index in (1, 99):
        with pytest.raises(ValueError, match="conversation"):
            submit(measurement_store, second.model_copy(update={"conversation_index": index}), 5)
    with pytest.raises(ValueError, match="conversation"):
        submit(measurement_store, request("missing-conversation", 6, turn_index=7, conversation_index=99), 6)
    submit(measurement_store, second, 5)
    emit(measurement_store, "turn.ended", 8, turn_index=1, reason="stop")
    flush_due_requests(db_uri=measurement_store.db_uri, now=when(50))
    submit(measurement_store, request("late", 1), 51)
    assert measurement_store.rows(sql="SELECT request_id, conversation_index FROM factory_request_records ORDER BY request_id") == [
        ("after-clear", 2), ("before-start", 1), ("late", 1),
    ]
    assert measurement_store.rows(sql='SELECT "index", input_tokens, usd_list FROM factory_conversation_records ORDER BY "index"') == [
        (1, 14, 2000), (2, 7, 1000),
    ]


def test_a_failed_settlement_leaves_healthy_rows_committed_and_can_retry(measurement_store):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    submit(measurement_store, request("fail", 0), 0)
    submit(measurement_store, request("healthy", 1, maker="subagent", agent_id="other"), 1)
    emit(measurement_store, "turn.ended", 5, turn_index=0, reason="stop")
    fail_inserts(measurement_store, trigger="fail_one", request_id="fail", message="invalid observation")
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(35)) == 1
    assert measurement_store.rows(sql="SELECT request_id FROM factory_request_records") == [("healthy",)]
    assert measurement_store.rows(sql="SELECT request_id, retry_at IS NOT NULL FROM factory_pending_requests") == [("fail", 1)]
    stop_failing_inserts(measurement_store, trigger="fail_one")
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(40)) == 1
    assert measurement_store.rows(sql="SELECT COUNT(*), SUM(working_seconds), SUM(usd_list) FROM factory_request_records") == [(2, 5, 2000)]


def test_late_calls_can_settle_around_an_earlier_failed_attempt(measurement_store):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    submit(measurement_store, request("first", 2), 2)
    emit(measurement_store, "turn.ended", 10, turn_index=0, reason="stop")
    fail_inserts(measurement_store, trigger="fail_first", request_id="first", message="hold this attempt")
    with pytest.raises(IntegrityError, match="hold this attempt"):
        flush_due_requests(db_uri=measurement_store.db_uri, now=when(40))
    submit(measurement_store, request("prefix", 0), 45)
    submit(measurement_store, request("overlap", 5), 46)
    assert measurement_store.rows(sql="SELECT request_id, working_seconds FROM factory_request_records ORDER BY request_id") == [
        ("overlap", 0), ("prefix", 2),
    ]
    assert measurement_store.rows(sql="SELECT request_id, reserved_seconds FROM factory_pending_requests") == [("first", 8)]
    stop_failing_inserts(measurement_store, trigger="fail_first")
    assert flush_due_requests(db_uri=measurement_store.db_uri, now=when(120)) == 1
    assert measurement_store.rows(sql="SELECT COUNT(*), SUM(working_seconds), SUM(usd_list) FROM factory_request_records") == [(3, 10, 3000)]


@pytest.mark.asyncio
async def test_pending_only_admission_wakes_only_the_worker_when_it_introduces_a_deadline(measurement_store):
    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    notifier = notifier_for(db_uri=measurement_store.db_uri)
    async with notifier.subscribe() as stream, notifier.subscribe(deadlines=True) as worker:
        observation = request("open", 1)
        await asyncio.to_thread(submit, measurement_store, observation, 1)
        assert not await stream.wait(timeout=0.01)
        assert not await worker.wait(timeout=0.01)
        emit(measurement_store, "turn.ended", 2, turn_index=0, reason="stop")
        assert await worker.wait(timeout=1)
        assert await asyncio.to_thread(flush_due_requests, db_uri=measurement_store.db_uri, now=when(33)) == 1
        emit(measurement_store, "turn.started", 35, turn_index=1, opened_by="user")
        emit(measurement_store, "turn.ended", 40, turn_index=1, reason="stop")
        await asyncio.sleep(0)
        stream.clear()
        worker.clear()
        # The worker has no scheduled events left. Another call inside the
        # grace window must install the deadline without waking stream readers.
        await asyncio.to_thread(submit, measurement_store, request("new", 38, turn_index=1), 41)
        assert await worker.wait(timeout=1)
        assert not await stream.wait(timeout=0.01)


@pytest.mark.parametrize("fields", [
    {"turn_index": 1 << 63},
    {"conversation_index": 0},
    {"attempt": 1 << 63},
    {"latency_ms": 1 << 63},
    {"status_code": -(1 << 63) - 1},
    {"search_calls": 1 << 63},
    {"cost_usd": "9223372036854.775808"},
    {"tokens": {"output": 1 << 63}},
    {"tokens": {"input_uncached": (1 << 63) - 1, "cache_read": 1}},
])
def test_request_rejects_unstorable_values_before_queueing(fields):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        request("invalid", 0, **fields)
