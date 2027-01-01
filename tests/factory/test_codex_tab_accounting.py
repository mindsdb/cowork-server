"""Codex usage can identify a conversation without bounding a user turn."""

import io
import json
import zipfile
from datetime import date, timedelta
from decimal import Decimal

import pytest

from cowork.factory.agent_costs import read_today
from cowork.factory.coverage import read_factory_coverage
from cowork.factory.event_stream import append_event
from cowork.factory.events import AdapterDegraded, AdapterDegradedData, TurnEnded, TurnEndedData
from cowork.factory.measurement_contracts import RequestInput, Tokens
from cowork.factory.measurement_rollups import get_run_rollup, get_turn_rollup, get_work_item_rollup, record_vendor_turn_cost
from cowork.factory.measurement_writer import enrich_codex_request, flush_due_requests, record_request
from cowork.factory.price_catalog import CODEX_PROVIDER_PRICES, SNAPSHOT_DATE, ProviderPagePrice, load_snapshot
from cowork.factory.price_store import import_prices
from cowork.factory.prices import PricingRequest, price_request
from cowork.factory.queries.__main__ import main
from cowork.factory.records import (
    codex_measurement_conversation, codex_observed_conversation, latest_conversation_empty_in_transaction, read_conversations,
)
from cowork.factory.usage_summary import UsageSummary
from cowork.factory.usage_summary_routes import factory_usage_summary
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import dispose_engines, read_transaction, write_transaction
from tests.factory.test_session_records import START, _launch, _turn_started


@pytest.fixture
def tab(factory_home, factory_work_item_project, monkeypatch):
    with write_transaction(db_uri=factory_home.db_uri) as db:
        import_prices(session=db, entries=load_snapshot(), effective_from=SNAPSHOT_DATE)
    fallback = ProviderPagePrice(alias="fixture", model="fixture", usd_per_mtok_input="0.5",
                                 source_url="https://example.com/model-price", effective_from=date(2026, 12, 1))
    monkeypatch.setitem(CODEX_PROVIDER_PRICES, fallback.model, fallback)
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Count attempts", work_kind="small_fix"))
    _launch(store=factory_home, project=factory_work_item_project, session_id="tab", work_item_id=item.id,
            harness="codex_tab")
    return factory_home, item


def _reserve(*, uri, native, seconds):
    with write_transaction(db_uri=uri) as db:
        return codex_measurement_conversation(session=db, session_id="tab", harness_session_id=native,
                                              at=START + timedelta(seconds=seconds))


def _request(*, uri, native, conversation, index, name, seconds, speed="normal", model="fixture", **extra):
    request = RequestInput(
        session_id="tab", harness_session_id=native, conversation_index=conversation, turn_index=index, request_id=name,
        route="codex_own_sign_in", provider="openai", source="hook", model=model, speed=speed, kind="sampling",
        tokens=Tokens(input_uncached=1), began_at=START + timedelta(seconds=seconds), **extra,
    )
    record_request(db_uri=uri, request=request, now=request.began_at)
    return request


def test_unknown_turn_preserves_mixed_spend_and_identity_after_relaunch(tab):
    store, item = tab
    first = _reserve(uri=store.db_uri, native="old", seconds=1)
    # An unresolved completion reserves its original conversation before another process starts.
    second = _reserve(uri=store.db_uri, native="new", seconds=4)
    dispose_engines()
    late = _request(uri=store.db_uri, native="old", conversation=first, index=None, name="late", seconds=2)
    record_request(db_uri=store.db_uri, request=late, now=START + timedelta(seconds=15))
    _request(uri=store.db_uri, native="old", conversation=first, index=None, name="unknown", seconds=3, speed=None)
    _request(uri=store.db_uri, native="new", conversation=second, index=None, name="fast", seconds=5, speed="fast")
    first_row, second_row = read_conversations(db_uri=store.db_uri, session_id="tab")
    assert (first_row.harness_session_id, first_row.turns, first_row.input_tokens) == ("old", 0, 2)
    assert (second_row.harness_session_id, second_row.turns, second_row.input_tokens) == ("new", 0, 1)
    assert (first_row.usd_list, first_row.usd_priced, first_row.unpriced_requests, first_row.unattributed_requests) == (None, 1, 1, 2)
    assert (second_row.usd_list, second_row.usd_priced, second_row.unpriced_requests, second_row.unattributed_requests) == (None, 0, 1, 1)
    assert store.rows(sql="SELECT turn_index, usd_list, unpriced_reason FROM factory_request_records ORDER BY began_at") == [
        (None, 1, None), (None, None, "tier_unknown"), (None, None, "fast_tier"),
    ]
    # price_effective_from is a DATE: PostgreSQL returns a date and SQLite its text, and str() reads both as ISO text.
    assert [
        (source, url, str(effective_from))
        for source, url, effective_from in store.rows(
            sql="SELECT price_source, price_source_url, price_effective_from FROM factory_request_records WHERE request_id='late'",
        )
    ] == [
        ("provider_page", "https://example.com/model-price", "2026-12-01"),
    ]
    assert store.rows(sql="SELECT COUNT(*) FROM factory_turn_rollups") == [(0,)]
    assert store.rows(sql="SELECT COUNT(*) FROM factory_turn_records") == [(0,)]
    with write_transaction(db_uri=store.db_uri) as db:
        assert not record_vendor_turn_cost(session=db, session_id="tab", turn_index=0, micro_usd=1)
        assert get_turn_rollup(session=db, session_id="tab", turn_index=0) is None
    with read_transaction(db_uri=store.db_uri) as db:
        assert latest_conversation_empty_in_transaction(session=db, session_id="tab")
        run = get_run_rollup(session=db, session_id="tab")
        work = get_work_item_rollup(session=db, work_item_id=item.id)
        today = read_today(session=db, owner_user_id="owner", since=START, unavailable=[])
        assert (run.turns, run.slices[0].requests, work.slices[0].requests) == (0, 3, 3)
        for total in (run, work, today):
            assert (total.usd_priced, total.unpriced_requests) == (1, 2)


@pytest.mark.parametrize(("isolated_first", "prompt_second"), [(True, 2), (False, 6)])
def test_foreground_turn_keeps_its_conversation_with_an_older_isolated_request(tab, isolated_first, prompt_second):
    store, item = tab
    if not isolated_first:
        _reserve(uri=store.db_uri, native="active", seconds=4)
    with write_transaction(db_uri=store.db_uri) as db:
        isolated = codex_observed_conversation(session=db, session_id="tab", native="historical",
                                               at=START + timedelta(seconds=1), create=True)
    _request(uri=store.db_uri, native="historical", conversation=isolated, index=None, name="old", seconds=1)
    active = _reserve(uri=store.db_uri, native="active", seconds=4)
    assert (isolated, active) == ((1, 2) if isolated_first else (2, 1))
    # Hook receipt time can precede the conversation start that was committed while the hook was in flight.
    append_event(db_uri=store.db_uri, event=_turn_started(
        project=item.project_id, session_id="tab", index=0, at=START + timedelta(seconds=prompt_second),
        harness="codex_tab", harness_id="active",
    ))
    _request(uri=store.db_uri, native="active", conversation=active, index=0, name="current", seconds=7)
    append_event(db_uri=store.db_uri, event=TurnEnded(
        user_id="owner", project_id=item.project_id, session_id="tab", harness="codex_tab", harness_session_id="active",
        source="hook", at=START + timedelta(seconds=9), data=TurnEndedData(turn_index=0, reason="stop"),
    ))
    flush_due_requests(db_uri=store.db_uri, now=START + timedelta(minutes=1))
    assert store.rows(sql="SELECT conversation_index FROM factory_turn_records") == [(active,)]
    assert store.rows(sql="SELECT request_id, conversation_index, turn_index, usd_list FROM factory_request_records "
                          "ORDER BY began_at") == [("old", isolated, None, 1), ("current", active, 0, 1)]


@pytest.mark.sqlite_only
@pytest.mark.parametrize(("vendor", "before_close", "late_gap", "passed"), [
    (2, True, False, True), (1, False, False, False), (None, False, False, None), (1, False, True, None),
])
def test_vendor_check_uses_settled_requests_and_effective_turn_coverage(tab, vendor, before_close, late_gap, passed, capsys):
    store, item = tab
    native = "conversation"
    conversation = _reserve(uri=store.db_uri, native=native, seconds=0)
    append_event(db_uri=store.db_uri, event=_turn_started(project=item.project_id, session_id="tab", index=0,
                                                           at=START, harness="codex_tab", harness_id=native))
    for number in range(1, 5):
        _request(uri=store.db_uri, native=native, conversation=conversation, index=0, name=f"request-{number}", seconds=number)
    if before_close:
        with write_transaction(db_uri=store.db_uri) as db:
            record_vendor_turn_cost(session=db, session_id="tab", turn_index=0, micro_usd=vendor)
            assert get_turn_rollup(session=db, session_id="tab", turn_index=0).vendor_comparison_passed is None
    append_event(db_uri=store.db_uri, event=TurnEnded(
        user_id="owner", project_id=item.project_id, session_id="tab", harness="codex_tab", harness_session_id=native,
        source="hook", at=START + timedelta(seconds=10), data=TurnEndedData(turn_index=0, reason="stop"),
    ))
    if not before_close and vendor is not None:
        with write_transaction(db_uri=store.db_uri) as db:
            record_vendor_turn_cost(session=db, session_id="tab", turn_index=0, micro_usd=vendor)
            assert get_turn_rollup(session=db, session_id="tab", turn_index=0).vendor_comparison_passed is None
    flush_due_requests(db_uri=store.db_uri, now=START + timedelta(seconds=45))
    if late_gap:
        append_event(db_uri=store.db_uri, event=AdapterDegraded(
            user_id="owner", project_id=item.project_id, session_id="tab", harness="codex_tab", source="sidecar",
            at=START + timedelta(seconds=46),
            data=AdapterDegradedData(reason="restart", gap=(START + timedelta(seconds=2), START + timedelta(seconds=3))),
        ))
    assert main(["codex-turn-costs", "--db", str(store.database)]) == int(passed is False)
    row, = json.loads(capsys.readouterr().out)
    assert row["usd_priced"] == 4
    assert row["vendor_turn_usd"] == vendor
    assert row["tolerance_micro_usd"] == (2 if passed is not None else None)
    assert row["gap_micro_usd"] == (vendor - 4 if passed is not None else None)
    assert row["passed"] is passed


def test_usage_summary_includes_conversation_only_spend_and_coverage_counts_the_known_turn(tab):
    store, item = tab
    native = "conversation"
    index = _reserve(uri=store.db_uri, native=native, seconds=0)
    _request(uri=store.db_uri, native=native, conversation=index, index=None, name="warmup", seconds=1)
    _request(uri=store.db_uri, native=native, conversation=index, index=None, name="priority", speed="fast", seconds=2)
    append_event(db_uri=store.db_uri, event=_turn_started(project=item.project_id, session_id="tab", index=0,
                                                          at=START + timedelta(seconds=3), harness="codex_tab", harness_id=native))
    _request(uri=store.db_uri, native=native, conversation=index, index=0, name="answer", seconds=4)
    append_event(db_uri=store.db_uri, event=TurnEnded(
        user_id="owner", project_id=item.project_id, session_id="tab", harness="codex_tab", harness_session_id=native,
        source="hook", at=START + timedelta(seconds=5), data=TurnEndedData(turn_index=0, reason="stop"),
    ))
    now = START + timedelta(minutes=1)
    flush_due_requests(db_uri=store.db_uri, now=now)

    with read_transaction(db_uri=store.db_uri) as db:
        run = get_run_rollup(session=db, session_id="tab")
        group, = read_factory_coverage(session=db, user_id="owner", now=now).groups
    assert (run.turns, run.usd_priced, run.unpriced_requests) == (1, 2, 1)
    assert (group.source, group.turns, group.turns_with_requests, group.requests_by_maker) == ("hook", 1, 1, {"session": 1})
    assert (group.priced_requests, group.unpriced_requests_by_reason) == (1, {})

    response = factory_usage_summary(owner="owner")
    with zipfile.ZipFile(io.BytesIO(response.body)) as archive:
        member, = archive.namelist()
        exported = UsageSummary.model_validate_json(archive.read(member))
    path, = [path for day in exported.days for path in day.paths if path.launch_path == "codex_tab"]
    assert (path.turns, path.turns_with_requests, path.requests_by_maker) == (1, 1, {"session": 3})
    assert (path.priced_requests, path.unpriced_requests_by_reason) == (2, {"fast_tier": 1})
    line, = exported.cost_lines.lines
    assert (line.work_item_id, line.usd_priced, line.unpriced_requests) == (item.id, 2, 1)


def test_price_uses_only_openai_and_fails_without_usage_at_zero(tab, monkeypatch):
    store, _ = tab
    with write_transaction(db_uri=store.db_uri) as db:
        entries = load_snapshot()
        openai = entries["gpt-sol-6-1"]
        impostor = openai.model_copy(update={"provider": "other", "alias": "other", "usd_per_mtok_input": Decimal(500)})
        entries.update(other=impostor)
        import_prices(session=db, entries=entries, effective_from=SNAPSHOT_DATE + timedelta(days=1), publication_time=1)
        request = PricingRequest(route="codex_own_sign_in", model=openai.model, speed="normal",
                                 tokens=Tokens(input_uncached=10, cache_read=20, output=4, reasoning_output=2))
        assert price_request(session=db, request=request).usd_list == 62  # 10 × 2 + 20 × 0.1 + 4 × 10
        missing = request.model_copy(update={"model": "fixture-without-a-price"})
        assert price_request(session=db, request=missing).unpriced_reason == "no_row"
        error = missing.model_copy(update={"status": "error", "tokens": Tokens(), "speed": None})
        assert price_request(session=db, request=error).usd_list == 0
        entries["other"] = impostor.model_copy(update={"provider": "openai"})
        import_prices(session=db, entries=entries, effective_from=SNAPSHOT_DATE + timedelta(days=2), publication_time=2)
        assert price_request(session=db, request=request).unpriced_reason == "price_ambiguous"
        verified = ProviderPagePrice(
            alias=openai.model, model=openai.model, usd_per_mtok_input=3, usd_per_mtok_cache_read=1,
            usd_per_mtok_output=4, source_url="https://example.com/prices", effective_from=date(2026, 11, 30),
        )
        monkeypatch.setitem(CODEX_PROVIDER_PRICES, openai.model, verified)
        priced = price_request(session=db, request=request)
        assert (priced.usd_list, priced.price_source_url) == (66, verified.source_url)


def test_pending_attempt_takes_completion_but_settled_attempt_is_immutable(tab):
    store, item = tab
    index = _reserve(uri=store.db_uri, native="one", seconds=0)
    append_event(db_uri=store.db_uri, event=_turn_started(project=item.project_id, session_id="tab", index=0,
                                                           at=START, harness="codex_tab", harness_id="one"))
    _request(uri=store.db_uri, native="one", conversation=index, index=0, name="attempt", seconds=1, speed=None, attempt=1)
    with write_transaction(db_uri=store.db_uri) as db:
        assert enrich_codex_request(session=db, session_id="tab", request_id="attempt", attempt=1, speed="normal", effort="high")
    _request(uri=store.db_uri, native="one", conversation=index, index=0, name="attempt", seconds=2, speed="fast", attempt=2)
    with write_transaction(db_uri=store.db_uri) as db:
        assert not enrich_codex_request(session=db, session_id="tab", request_id="attempt", attempt=1, speed="fast", effort="low")
        record_vendor_turn_cost(session=db, session_id="tab", turn_index=0, micro_usd=1)
    append_event(db_uri=store.db_uri, event=TurnEnded(
        user_id="owner", project_id=item.project_id, session_id="tab", harness="codex_tab", harness_session_id="one",
        source="hook", at=START + timedelta(seconds=3), data=TurnEndedData(turn_index=0, reason="stop"),
    ))
    flush_due_requests(db_uri=store.db_uri, now=START + timedelta(seconds=35))
    assert store.rows(sql="SELECT attempt, effort, usd_list, unpriced_reason FROM factory_request_records ORDER BY attempt") == [
        (1, "high", 1, None), (2, None, None, "fast_tier"),
    ]
    with read_transaction(db_uri=store.db_uri) as db:
        totals = get_turn_rollup(session=db, session_id="tab", turn_index=0)
        assert totals.vendor_turn_usd == 1 and totals.vendor_comparison_passed is None


def test_warmup_outside_the_user_turn_does_not_hide_its_vendor_check(tab):
    store, item = tab
    index = _reserve(uri=store.db_uri, native="one", seconds=0)
    _request(uri=store.db_uri, native="one", conversation=index, index=None, name="warmup", seconds=1)
    append_event(db_uri=store.db_uri, event=_turn_started(project=item.project_id, session_id="tab", index=0,
                                                           at=START + timedelta(seconds=5), harness="codex_tab", harness_id="one"))
    _request(uri=store.db_uri, native="one", conversation=index, index=0, name="known", seconds=6)
    append_event(db_uri=store.db_uri, event=TurnEnded(
        user_id="owner", project_id=item.project_id, session_id="tab", harness="codex_tab", harness_session_id="one",
        source="hook", at=START + timedelta(seconds=10), data=TurnEndedData(turn_index=0, reason="stop"),
    ))
    flush_due_requests(db_uri=store.db_uri, now=START + timedelta(seconds=45))
    with write_transaction(db_uri=store.db_uri) as db:
        record_vendor_turn_cost(session=db, session_id="tab", turn_index=0, micro_usd=1)
        assert get_turn_rollup(session=db, session_id="tab", turn_index=0).vendor_comparison_passed is True
    # An observed request began before the user turn, but was still running when the turn opened.
    _request(uri=store.db_uri, native="one", conversation=index, index=None, name="overlap", seconds=3, latency_ms=3000)
    with read_transaction(db_uri=store.db_uri) as db:
        assert get_turn_rollup(session=db, session_id="tab", turn_index=0).vendor_comparison_passed is None
