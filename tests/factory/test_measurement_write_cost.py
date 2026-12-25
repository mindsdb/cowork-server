"""The number of statements required to settle a request is independent of its session history."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta

import pytest
import sqlalchemy as sa

from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_contracts import RequestInput
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.records import record_request
from cowork.factory.write_path import write_transaction
from tests.factory.test_session_records import START, _append, _launch, _turn_ended, _turn_started


def _pending(store, index):
    at = START + timedelta(minutes=2 * index)
    _append(store=store, event=_turn_started(project="project", session_id="agent", index=index, at=at))
    request = RequestInput(
        session_id="agent", request_id=f"request-{index}", turn_index=index, model="model", source="otel",
        route="claude_own_sign_in", cost_usd="0.01", began_at=at, tokens={"output": 1},
    )
    record_request(db_uri=store.db_uri, request=request, now=at)
    _append(store=store, event=_turn_ended(project="project", session_id="agent", index=index, at=at+timedelta(seconds=5)))
    return request, at + timedelta(seconds=35)


@contextmanager
def _trace_writer(engine):
    # On PostgreSQL a session's engine is a copy that carries its organization, and a listener on a copy hears no
    # other session's statements. One on the engine it was copied from hears them all.
    engine = getattr(engine, "_proxied", engine)
    statements = []

    def trace(_connection, _cursor, sql, parameters, _context, _many):
        statements.append((sql, parameters))

    sa.event.listen(engine, "before_cursor_execute", trace)
    try:
        yield statements
    finally:
        sa.event.remove(engine, "before_cursor_execute", trace)


def _trace_request(*, store, engine, index, settlement):
    began = START + timedelta(minutes=2 * index)
    _append(store=store, event=_turn_started(project="project", session_id="agent", index=index, at=began))
    at = began + timedelta(seconds=10)
    request = RequestInput(
        session_id="agent", request_id=f"request-{index}", turn_index=index, model="model", source="otel",
        route="claude_own_sign_in", cost_usd="0.01", began_at=at, tokens={"output": 1},
    )
    with _trace_writer(engine) as admission:
        record_request(db_uri=store.db_uri, request=request, now=at)

    end = at + timedelta(seconds=5)
    if settlement == "successor":
        successor = request.model_copy(update={"request_id": f"next-{index}", "began_at": end})
        with _trace_writer(engine) as insertion:
            record_request(db_uri=store.db_uri, request=successor, now=end)
    _append(store=store, event=_turn_ended(project="project", session_id="agent", index=index, at=end))
    if settlement == "deadline":
        with _trace_writer(engine) as insertion:
            assert flush_due_requests(db_uri=store.db_uri, now=end + timedelta(seconds=30)) == 1
    return admission, insertion


def _grow_request_history(*, store):
    with store.connect() as db:
        existing = db.execute("SELECT COUNT(*) FROM factory_request_records").fetchone()[0]
        # Seed the turn of the next measured write, all before its event time. The two
        # measured writes go through the same public writer and the same settlement path.
        columns = [row[1] for row in db.execute("PRAGMA table_info(factory_request_records)")]
        replacements = {
            "request_id": "'history-' || n",
            "turn_index": "1",
            "began_at": "strftime('%Y-%m-%d %H:%M:%f', ?, '+' || (n / 1000.0) || ' seconds')",
        }
        projection = [replacements.get(column, column) for column in columns]
        db.execute(f"""
            WITH RECURSIVE ids(n) AS (VALUES (1) UNION ALL SELECT n+1 FROM ids WHERE n < ?)
            INSERT INTO factory_request_records ({', '.join(columns)})
            SELECT {', '.join(projection)} FROM factory_request_records CROSS JOIN ids
            WHERE request_id = 'request-0'
        """, (9_999 - existing, (START + timedelta(minutes=2)).isoformat()))
    assert store.rows(sql="SELECT COUNT(*) FROM factory_request_records") == [(9_999,)]


def _assert_history_reads_are_bounded(db, statements):
    plans = []
    for sql, params in statements:
        if sql.lstrip().upper().startswith("SELECT") and "factory_request_records" in sql:
            plans.extend(row[-1] for row in db.execute("EXPLAIN QUERY PLAN " + sql, params)
                         if "factory_request_records" in row[-1])
    assert plans
    for plan in plans:
        # A search by session alone can still visit every request the session holds.
        point_lookup = all(key in plan for key in ("session_id=?", "request_id=?", "attempt_key=?"))
        time_lookup = all(key in plan for key in ("session_id=?", "turn_index=?", "began_at>"))
        assert "SEARCH factory_request_records" in plan and (point_lookup or time_lookup), plan


@pytest.mark.sqlite_only
@pytest.mark.parametrize("settlement", ["deadline", "successor"])
def test_first_and_ten_thousandth_request_cost_the_same(factory_home, settlement):
    store = factory_home
    run_factory_migrations(db_uri=store.db_uri)
    _launch(store=store, project="project", session_id="agent", work_item_id=None)

    with write_transaction(db_uri=store.db_uri) as session:
        engine = session.get_bind()
    first = _trace_request(store=store, engine=engine, index=0, settlement=settlement)
    assert store.rows(sql="SELECT request_id FROM factory_request_records") == [("request-0",)]
    if settlement == "successor":
        # The successor that committed the first request must settle before the next turn.
        assert flush_due_requests(db_uri=store.db_uri, now=START + timedelta(minutes=1)) == 1
    _grow_request_history(store=store)
    last = _trace_request(store=store, engine=engine, index=1, settlement=settlement)
    assert store.rows(sql="SELECT COUNT(*) FROM factory_request_records") == [(10_000,)]
    assert store.rows(sql="SELECT usd_list FROM factory_request_records WHERE request_id = 'request-1'") == [(10_000,)]
    with store.connect() as db:
        for first_phase, last_phase in zip(first, last, strict=True):
            assert len(first_phase) == len(last_phase), ([sql for sql, _ in first_phase], [sql for sql, _ in last_phase])
            _assert_history_reads_are_bounded(db, last_phase)


def test_concurrent_delivery_and_deadline_claim_commit_one_price(factory_home):
    store = factory_home
    run_factory_migrations(db_uri=store.db_uri)
    _launch(store=store, project="project", session_id="agent", work_item_id=None)
    request, due = _pending(store, 0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        writes = [pool.submit(record_request, db_uri=store.db_uri, request=request, now=due) for _ in range(2)]
        drains = [pool.submit(flush_due_requests, db_uri=store.db_uri, now=due) for _ in range(2)]
        for future in writes + drains:
            future.result()
    assert store.rows(sql="SELECT request_id, usd_list FROM factory_request_records") == [("request-0", 10_000)]
    assert store.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind='usage.request'") == [(1,)]
    assert store.rows(sql="SELECT usd_priced FROM factory_run_rollups") == [(10_000,)]


def test_a_late_observation_does_bounded_work_and_preserves_the_deadline_order(factory_home):
    store = factory_home
    run_factory_migrations(db_uri=store.db_uri)
    with write_transaction(db_uri=store.db_uri) as session:
        engine = session.get_bind()
    counts = []
    for outstanding in (3, 40):
        session_id = f"agents-{outstanding}"
        scope = dict(project="project", session_id=session_id)
        _launch(store=store, **scope, work_item_id=None)
        _append(store=store, event=_turn_started(**scope, index=0, at=START))
        for index in range(outstanding):
            observation = RequestInput(
                session_id=session_id, turn_index=0, maker="subagent", agent_id=f"child-{index}",
                request_id=f"regular-{index}", began_at=START + timedelta(seconds=index),
                source="otel", model="model", route="claude_own_sign_in", cost_usd="0.001",
            )
            record_request(db_uri=store.db_uri, request=observation, now=observation.began_at)
        end = START + timedelta(seconds=outstanding)
        _append(store=store, event=_turn_ended(**scope, index=0, at=end))
        late = observation.model_copy(update={"request_id": "late", "began_at": START + timedelta(milliseconds=500)})
        now = end + timedelta(seconds=45)
        with _trace_writer(engine) as admission:
            record_request(db_uri=store.db_uri, request=late, now=now)
        counts.append(len(admission))
        assert store.rows(sql="SELECT COUNT(*) FROM factory_request_records WHERE session_id=?", parameters=(session_id,)) == [(1,)]
        assert flush_due_requests(db_uri=store.db_uri, now=now) == outstanding
        assert store.rows(sql="SELECT request_id, working_seconds FROM factory_request_records "
                          "WHERE session_id=? AND request_id IN ('late','regular-0') ORDER BY request_id",
                          parameters=(session_id,)) == [("late", 0), ("regular-0", 1)]
        assert store.rows(sql="SELECT COUNT(*), SUM(working_seconds), SUM(usd_list) FROM factory_request_records "
                          "WHERE session_id=?", parameters=(session_id,)) == [
            (outstanding + 1, outstanding, (outstanding + 1) * 1000),
        ]
    assert counts[0] == counts[1] > 0
