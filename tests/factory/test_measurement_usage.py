"""Request costs and router inputs through the durable Factory write path."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from cowork.factory import events as ev
from cowork.factory.anton_usage import measurement
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_contracts import SQLITE_MAX, RequestInput, RequestRecord, Tokens
from cowork.factory.measurement_rollups import get_run_rollup, get_turn_rollup, get_work_item_rollup
from cowork.factory.measurement_writer import flush_due_requests, record_request
from cowork.factory.models import FactoryRequestRecordRow, FactorySessionRecordRow, FactoryTurnRecordRow
from cowork.factory.price_catalog import SNAPSHOT_DATE, load_snapshot
from cowork.factory.price_store import import_prices
from cowork.factory.records import launch_pick, read_session_record
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_item_cost import build_cost_line
from cowork.factory.work_items import create_work_item, join_work_item, start_work_item
from cowork.factory.write_path import dispose_engines, read_transaction, write_transaction

START = datetime(2026, 11, 22, tzinfo=UTC)


def _at(seconds):
    return START + timedelta(seconds=seconds)


@pytest.fixture
def store(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        import_prices(session=session, entries=load_snapshot(), effective_from=SNAPSHOT_DATE)
    return factory_home


def _item(*, store, project, kind="small_fix"):
    return create_work_item(
        db_uri=store.db_uri, owner_user_id="owner", project_id=project,
        item=WorkItemCreate(title="Investigate the report", work_kind=kind),
    )


def _launch(*, store, item, session_id, agent, harness, first, launch_mode=None):
    scope = dict(db_uri=store.db_uri, owner_user_id="owner", work_item_id=item.id, session_id=session_id)
    if first:
        start_work_item(**scope, flow_step=agent, launch_id=f"launch-{session_id}", start_line="Begin")
    else:
        join_work_item(**scope)
    pick = ev.HarnessPick(harness=harness, launch_mode=launch_mode, mode="manual", effort="high")
    envelope = dict(
        user_id="owner", project_id=item.project_id, session_id=session_id,
        harness_session_id=session_id if harness == "anton" else f"h-{session_id}", work_item_id=item.id, harness=harness,
    )
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        **envelope, source="launcher", at=START,
        data=ev.SessionLaunchingData(
            name=session_id, mode="manual", started_by="user" if first else "flow_step",
            launch=launch_pick(launched=pick), flow_agent=agent, launch_mode=launch_mode,
        ),
    ))
    event_source = {"claude_code": "hook", "codex_tab": "hook", "codex_engine": "engine", "anton": "anton_stream"}[harness]
    turn = dict(**envelope, source=event_source)
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **turn, at=START, data=ev.TurnStartedData(turn_index=0, opened_by="start_line"),
    ))
    return turn


def _end(*, store, turn, seconds=20):
    append_event(db_uri=store.db_uri, event=ev.TurnEnded(
        **turn, at=_at(seconds), data=ev.TurnEndedData(turn_index=0, reason="stop"),
    ))


def _submit(*, store, turn, request_id, seconds, model, tokens, **fields):
    request = RequestInput(
        session_id=turn["session_id"], harness_session_id=turn["harness_session_id"],
        turn_index=0, request_id=request_id, began_at=_at(seconds), model=model, effort="high",
        source={"hook": "otel", "engine": "engine", "anton_stream": "anton"}[turn["source"]],
        tokens=tokens, **fields,
    )
    record_request(db_uri=store.db_uri, request=request, now=request.began_at)
    return request


def test_start_build_review_and_debug_verify_feed_the_router_group(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    planning = _launch(store=store, item=item, session_id="start", agent="start_work", harness="codex_engine", first=True)
    _submit(store=store, turn=planning, request_id="plan", seconds=0, model="gpt-6.1-sol",
            tokens=Tokens(input_uncached=10, output=1), route="mindshub")
    _end(store=store, turn=planning)

    build = _launch(store=store, item=item, session_id="build", agent="build",
                    harness="claude_code", launch_mode="mindshub", first=False)
    for request_id, seconds, model, tokens, fields in (
        ("first", 0, "claude-opus-5-5", Tokens(input_uncached=100, output=10), {}),
        ("child", 5, "gpt-6.1-sol", Tokens(input_uncached=100, output=10),
         {"maker": "subagent", "agent_id": "explore-1", "agent_type": "Explore"}),
        ("last", 10, "claude-opus-5-5", Tokens(input_uncached=200, output=20), {}),
    ):
        _submit(store=store, turn=build, request_id=request_id, seconds=seconds, model=model, tokens=tokens,
                route="mindshub", latency_ms=300, source_event_id=f"event-{request_id}", **fields)
    _end(store=store, turn=build)

    review = _launch(store=store, item=item, session_id="review", agent="review", harness="anton", first=False)
    _submit(store=store, turn=review, request_id="no-price", seconds=0, model="missing-price",
            tokens=Tokens(output=7), route="mindshub")
    _end(store=store, turn=review)
    debug_item = _item(store=store, project=factory_work_item_project, kind="debug")
    verify = _launch(store=store, item=debug_item, session_id="verify", agent="review",
                     harness="claude_code", launch_mode="own_login", first=True)
    # The step_done writer supplies the Verify findings. Exercise that input to the rollup.
    with write_transaction(db_uri=store.db_uri) as session:
        record = session.get(FactorySessionRecordRow, "verify")
        record.agent_step = "verify"
        record.findings = {"raised": 2, "confirmed": 1, "refuted": 1}
    _submit(store=store, turn=verify, request_id="verify", seconds=0, model="claude-opus-5-5",
            tokens=Tokens(output=2), route="claude_own_sign_in", cost_usd=Decimal("0.000021"))
    _end(store=store, turn=verify)

    dispose_engines()
    flush_due_requests(db_uri=store.db_uri, now=_at(50))
    with read_transaction(db_uri=store.db_uri) as session:
        requests = session.exec(select(FactoryRequestRecordRow).where(FactoryRequestRecordRow.session_id == "build")).all()
        assert {r.request_id: (r.usd_list, r.working_seconds) for r in requests} == {
            "first": (600, 5), "child": (300, 5), "last": (1_200, 10),
        }
        turn = session.get(FactoryTurnRecordRow, ("build", 0))
        assert turn.complete and turn.working_seconds == 20
        rollup = get_turn_rollup(session=session, session_id="build", turn_index=0)
        slices = {s.maker: (s.requests, s.tokens.input_total, s.tokens.output, s.usd_priced, s.working_seconds)
                  for s in rollup.slices}
        assert slices == {"session": (2, 300, 30, 1_800, 15), "subagent": (1, 100, 10, 300, 5)}
        run = get_run_rollup(session=session, session_id="build")
        assert (run.usd_list, run.turns, run.unpriced_requests) == (2_100, 1, 0)
        assert run.working_hours == pytest.approx(20 / 3_600)
        assert [(u.agent_type, u.runs, u.requests, u.usd_list) for u in run.subagents] == [
            ("Explore", 1, 1, 300),
        ]
        work = get_work_item_rollup(session=session, work_item_id=item.id)
        assert (work.usd_priced, work.unpriced_requests, work.usd_list) == (2_130, 1, None)
        assert work.working_hours == pytest.approx(60 / 3_600)
        assert set(work.session_ids) == {"start", "build", "review"}
        assert work.first_estimate is work.took_hours is work.outcome is None
        assert get_run_rollup(session=session, session_id="review").unpriced_requests == 1
        debug = get_work_item_rollup(session=session, work_item_id=debug_item.id)
        assert debug.usd_priced == 21
        assert debug.findings.model_dump() == {"raised": 2, "confirmed": 1, "refuted": 1}
    unpriced = read_session_record(db_uri=store.db_uri, session_id="review")
    assert (unpriced.usd_list, unpriced.usd_unpriced_requests) == (None, 1)
    measured = read_session_record(db_uri=store.db_uri, session_id="build")
    assert (measured.usd_list, measured.working_seconds) == (2_100, 20)
    assert [(pair.model, pair.effort) for pair in measured.models] == [
        ("claude-opus-5-5", "high"), ("gpt-6.1-sol", "high"),
    ]
    event_data = {
        row.data["request_id"]: RequestRecord.model_validate(row.data)
        for row in events_after(db_uri=store.db_uri, after=0) if row.kind == "usage.request"
    }
    assert len(event_data) == 6
    assert event_data["verify"].price_source == "vendor_estimate"
    assert event_data["no-price"].unpriced_reason == "no_row"
    assert event_data["child"].tokens == Tokens(input_uncached=100, output=10)
    verify_session = read_session_record(db_uri=store.db_uri, session_id="verify")
    assert (verify_session.work_kind, verify_session.agent_step, verify_session.findings.confirmed) == ("debug", "verify", 1)
    with write_transaction(db_uri=store.db_uri) as session:
        session.get(FactorySessionRecordRow, "verify").findings = None
    append_event(db_uri=store.db_uri, event=ev.TurnStarted(
        **verify, at=_at(60), data=ev.TurnStartedData(turn_index=1, opened_by="user"),
    ))
    append_event(db_uri=store.db_uri, event=ev.TurnEnded(
        **verify, at=_at(65), data=ev.TurnEndedData(turn_index=1, reason="stop"),
    ))
    with read_transaction(db_uri=store.db_uri) as session:
        assert get_work_item_rollup(session=session, work_item_id=debug_item.id).findings is None

    # The -> and ->> operators read the launch on both SQLite and PostgreSQL. ultracode is a JSON boolean, and ->> reads
    # it as 0 on SQLite but as 'false' on PostgreSQL, so the query compares the JSON value itself with false.
    group, = store.rows(sql="""
        SELECT COUNT(*), SUM(r.usd_priced), SUM(r.unpriced_requests), SUM(r.working_hours),
               COUNT(DISTINCT CASE WHEN w.outcome = 'merged' THEN w.work_item_id END)
          FROM factory_session_records s
          JOIN factory_run_rollups r ON r.session_id = s.session_id
          LEFT JOIN factory_work_item_rollups w ON w.work_item_id = s.work_item_id
         WHERE s.work_kind = 'small_fix' AND s.flow_agent = 'build'
           AND (s.launch -> 'launched') ->> 'harness' = 'claude_code'
           AND (s.launch -> 'launched') ->> 'launch_mode' = 'mindshub'
           AND (s.launch -> 'launched') ->> 'model' IS NULL
           AND (s.launch -> 'launched') ->> 'effort' = 'high'
           AND (s.launch -> 'launched') -> 'ultracode' = 'false'
    """)
    assert group == (1, 2_100, 0, pytest.approx(20 / 3_600), 0)


def test_anton_mixed_payers_and_an_unknown_attempt_settle_once(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="anton", agent="build", harness="anton", first=True)
    image = _submit(store=store, turn=turn, request_id="image", seconds=1, model="gpt-image-2.6-flare",
                    route="mindshub", gateway_session_id="anton", anton_role="scratchpad",
                    tokens=Tokens(input_uncached=3, image_input=2, image_output=4))
    record_request(db_uri=store.db_uri, request=image, now=_at(2))
    key = _submit(store=store, turn=turn, request_id="key", seconds=3, model="claude-opus-5-5",
                  route="provider_key", provider="anthropic", search_calls=2, tokens=Tokens(input_uncached=100, output=10))
    _submit(store=store, turn=turn, request_id="lost", seconds=4, model="gpt-6.1-sol", route="mindshub",
            gateway_session_id="anton", status="error", usage_known=False, tokens=Tokens())
    _end(store=store, turn=turn)
    flush_due_requests(db_uri=store.db_uri, now=_at(51))
    record_request(db_uri=store.db_uri, request=key, now=_at(52))
    with read_transaction(db_uri=store.db_uri) as session:
        rows = session.exec(select(FactoryRequestRecordRow).order_by(FactoryRequestRecordRow.began_at)).all()
        assert [(row.request_id, row.payer, row.provider, row.usage_known, row.gateway_session_id) for row in rows] == [
            ("image", "mindshub", "openai", True, "anton"),
            ("key", "provider_key", "anthropic", True, None),
            ("lost", "mindshub", None, False, "anton"),
        ]
        assert rows[0].anton_role == "scratchpad"
        assert [row.usd_list for row in rows] == [151, 20_600, None]
        assert (rows[2].status, rows[2].price_source, rows[2].unpriced_reason) == ("error", "unpriced", "usage_unknown")
        run = get_run_rollup(session=session, session_id="anton")
        image_slice, = [part for part in run.slices if part.model == "gpt-image-2.6-flare"]
        assert (image_slice.tokens.image_input, image_slice.tokens.image_output) == (2, 4)
        line = build_cost_line(session=session, work_item_id=item.id)
        assert line.usd_priced == 20_751 and line.unpriced_requests == 1
        assert not line.fully_priced


def test_anton_dispatch_replays_and_artifact_invocations_have_separate_identities(store, factory_work_item_project):
    from tests.factory.test_anton_events import provider_call

    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="anton", agent="build", harness="anton", first=True)
    requests = []
    for second, invocation, role in [(1, "first", "artifact_planning"), (2, "first", "artifact_coding"),
                                     (3, "second", "artifact_coding")]:
        # The endpoint returns the same reply ID on every call. The observer can replay any dispatch.
        receipt = provider_call("reused", served_model="claude-opus-5-5", timestamp=_at(second),
                                attempt_id=f"dispatch-{second}", role=role, agent_id=invocation)
        request = measurement(record=receipt, session_id="anton", turn_index=0, effort="high")
        requests.append(request)
        for _ in range(2):
            record_request(db_uri=store.db_uri, request=request, now=_at(second))
    _end(store=store, turn=turn)
    flush_due_requests(db_uri=store.db_uri, now=_at(52))
    for request in requests:
        record_request(db_uri=store.db_uri, request=request, now=_at(53))

    with read_transaction(db_uri=store.db_uri) as session:
        rows = session.exec(select(FactoryRequestRecordRow).order_by(FactoryRequestRecordRow.began_at)).all()
        assert [(r.request_id, r.attempt_key, r.agent_id) for r in rows] == [
            ("reused", 0, "first"), ("reused", 1, "first"), ("reused", 2, "second"),
        ]
        group, = get_run_rollup(session=session, session_id="anton").subagents
        assert (group.agent_type, group.runs, group.requests) == ("generate_artifact", 2, 3)


def test_anton_missing_served_model_and_out_of_range_price_settle_unpriced(store, factory_work_item_project):
    from tests.factory.test_anton_events import provider_call

    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="anton", agent="build", harness="anton", first=True)
    for second, served, output in [(1, None, 25), (2, "gpt-6-astra", SQLITE_MAX // 2)]:
        receipt = provider_call(str(second), provider="mindshub", model="gpt-6-astra", served_model=served,
                                timestamp=_at(second), input_tokens=1, output_tokens=output)
        request = measurement(record=receipt, session_id="anton", turn_index=0, effort=None)
        record_request(db_uri=store.db_uri, request=request, now=_at(second))
    _end(store=store, turn=turn)
    flush_due_requests(db_uri=store.db_uri, now=_at(52))

    with read_transaction(db_uri=store.db_uri) as session:
        missing, overflow = session.exec(select(FactoryRequestRecordRow).order_by(FactoryRequestRecordRow.began_at)).all()
        assert (missing.model, missing.requested_model, missing.served_model) == ("unknown", "gpt-6-astra", None)
        assert missing.usd_list is None
        assert (overflow.usd_list, overflow.unpriced_reason) == (None, "cost_out_of_range")
        rollup = get_run_rollup(session=session, session_id="anton")
        assert rollup.unpriced_requests == 2


def test_failed_settlement_rolls_back_then_replay_counts_each_genuine_attempt_once(store, factory_work_item_project):
    item = _item(store=store, project=factory_work_item_project)
    turn = _launch(store=store, item=item, session_id="retry", agent="build",
                   harness="codex_engine", first=True)
    first = _submit(store=store, turn=turn, request_id="shared", seconds=0, model="gpt-6.1-sol",
                    tokens=Tokens(output=4), route="mindshub", attempt=1, status="error")
    record_request(db_uri=store.db_uri, request=first, now=_at(1))
    _end(store=store, turn=turn)
    with write_transaction(db_uri=store.db_uri) as session:
        if store.database is not None:
            session.connection().exec_driver_sql("""
                CREATE TRIGGER fail_settlement BEFORE INSERT ON factory_request_records
                BEGIN SELECT RAISE(ABORT, 'fixture settlement failure'); END
            """)
        else:
            # PostgreSQL's trigger runs a function. The integrity_constraint_violation code makes the driver raise
            # IntegrityError, as SQLite's RAISE(ABORT) does.
            session.connection().exec_driver_sql("""
                CREATE FUNCTION fail_settlement() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN RAISE EXCEPTION 'fixture settlement failure' USING ERRCODE = 'integrity_constraint_violation'; END
                $$
            """)
            session.connection().exec_driver_sql("""
                CREATE TRIGGER fail_settlement BEFORE INSERT ON factory_request_records
                FOR EACH ROW EXECUTE FUNCTION fail_settlement()
            """)
    with pytest.raises(IntegrityError, match="fixture settlement failure"):
        flush_due_requests(db_uri=store.db_uri, now=_at(50))
    assert store.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind = 'usage.request'") == [(0,)]
    assert store.rows(sql="SELECT COUNT(*) FROM factory_request_records") == [(0,)]
    assert read_session_record(db_uri=store.db_uri, session_id="retry").usd_list == 0
    with write_transaction(db_uri=store.db_uri) as session:
        if store.database is not None:
            session.connection().exec_driver_sql("DROP TRIGGER fail_settlement")
        else:
            session.connection().exec_driver_sql("DROP TRIGGER fail_settlement ON factory_request_records")
            session.connection().exec_driver_sql("DROP FUNCTION fail_settlement()")

    dispose_engines()
    flush_due_requests(db_uri=store.db_uri, now=_at(51))
    second = first.model_copy(update={"attempt": 2, "status": "ok", "tokens": Tokens(output=6), "began_at": _at(10)})
    for request in (first, second, second, first):
        record_request(db_uri=store.db_uri, request=request, now=_at(65))
    flush_due_requests(db_uri=store.db_uri, now=_at(100))
    assert store.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind = 'usage.request'") == [(2,)]
    assert store.rows(sql="SELECT attempt, usd_list FROM factory_request_records ORDER BY attempt") == [(1, 40), (2, 60)]
    with read_transaction(db_uri=store.db_uri) as session:
        run = get_run_rollup(session=session, session_id="retry")
        assert (run.usd_priced, run.slices[0].requests, run.slices[0].errors) == (100, 2, 1)
        work = get_work_item_rollup(session=session, work_item_id=item.id)
        assert work.usd_priced == 100
