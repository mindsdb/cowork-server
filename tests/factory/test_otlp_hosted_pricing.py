"""Hosted Claude telemetry keeps the reply and price of each individual request."""

import json
from collections import OrderedDict
from pathlib import Path

import httpx
import pytest
from sqlmodel import delete

from cowork.coding import anthropic_proxy
from cowork.factory import otlp_store, prices
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.claude_proxy_usage import record_proxy_reach
from cowork.factory.otlp_observations import decode_logs
from cowork.factory.models import FactoryPriceCatalog
from cowork.factory.write_path import dispose_engines, write_transaction
from tests.factory.test_engine_mindshub_total import priced_store
from tests.factory.test_measurement_timing import when
from tests.factory.test_otlp_store import boundary, launch, request


@pytest.fixture
def hosted_tabs(priced_store, factory_work_item_project, monkeypatch):
    monkeypatch.setattr(anthropic_proxy, "_models", OrderedDict())

    def start(session_id, *, proxied=True):
        cap = launch(priced_store, factory_work_item_project, session_id=session_id, launch_mode="mindshub")
        if proxied:
            assert record_proxy_reach(
                db_uri=priced_store.db_uri, session_id=session_id, launch_seq=cap.scope.launch_seq,
                identity=("test-account", "test-org"),
                origin="https://example.test", key_digest=None,
            )
        return cap

    return start


def finish(*, store, cap):
    boundary(store, cap, 10, 1, open_turn=False, prompt="prompt")
    flush_due_requests(db_uri=store.db_uri, now=when(60))


def rows(store):
    return store.rows(sql="""
        SELECT session_id, request_id, model, requested_model, provider, maker, price_source, usd_list, unpriced_reason
        FROM factory_request_records ORDER BY session_id, request_id
    """)


def test_two_tabs_and_an_explore_subagent_keep_their_simultaneous_requests(priced_store, hosted_tabs):
    store = priced_store
    first, second = hosted_tabs("first"), hosted_tabs("second")
    for cap in (first, second):
        boundary(store, cap, 1, 1, open_turn=True, prompt="prompt")
    for cap, response_id, asked, served in (
        (first, "shared", "opus", "claude-opus-5-5"), (second, "shared", "mindshub_air", "mindshub_air"),
        (first, "child", "haiku", "claude-haiku-5-5"),
    ):
        anthropic_proxy._remember(cap.session_id, response_id, served, store=store.db_uri, requested_model=asked)
    # All three native calls report usage in the same second. The main requests even share an upstream id.
    otlp_store.ingest_logs(capability=second, observations=[
        request("shared", 3, "prompt", model="reported-release", input_tokens=1000),
    ])
    otlp_store.ingest_logs(capability=first, observations=[
        request("child", 3, "prompt", model="haiku", input_tokens=1000, agent_id="explore", **{"agent.name": "Explore"}),
        request("shared", 3, "prompt", model="opus", input_tokens=1000),
    ])
    finish(store=store, cap=first)
    finish(store=store, cap=second)
    assert rows(store) == [
        ("first", "child", "claude-haiku-5-5", "haiku", "anthropic", "subagent", "mindshub_catalog", 100, None),
        ("first", "shared", "claude-opus-5-5", "opus", "anthropic", "session", "mindshub_catalog", 4000, None),
        ("second", "shared", "mindshub_air", None, "mindshub", "session", "mindshub_catalog", 100, None),
    ]


@pytest.mark.parametrize("batch_size", [1, 16])
def test_buffered_export_keeps_its_first_proxy_evidence_across_restart_and_redelivery(
    priced_store, hosted_tabs, monkeypatch, batch_size,
):
    store = priced_store
    cap = hosted_tabs("tab")
    monkeypatch.setattr(otlp_store, "BATCH_SIZE", batch_size)
    calls = [request(f"call-{i}", 3, "prompt", model="opus", input_tokens=1000) for i in (1, 2)]
    for call in calls:
        anthropic_proxy._remember(
            cap.session_id, call.attributes["request_id"], "claude-opus-5-5", store=store.db_uri, requested_model="opus",
        )
    otlp_store.ingest_logs(capability=cap, observations=calls)
    dispose_engines()
    anthropic_proxy._models.clear()
    otlp_store.ingest_logs(capability=cap, observations=calls)
    assert store.rows(sql="SELECT COUNT(*) FROM factory_pending_claude_observations") == [(2,)]
    boundary(store, cap, 1, 1, open_turn=True, prompt="prompt")
    finish(store=store, cap=cap)
    otlp_store.ingest_logs(capability=cap, observations=calls)
    assert store.rows(sql="SELECT request_id, model, usd_list FROM factory_request_records ORDER BY request_id") == [
        ("call-1", "claude-opus-5-5", 4000), ("call-2", "claude-opus-5-5", 4000),
    ]


@pytest.mark.parametrize(("proxied", "reason"), [(True, "served_unknown"), (False, "not_proxied")])
def test_missing_reply_stays_unpriced_even_with_a_matching_client_id(priced_store, hosted_tabs, proxied, reason):
    store = priced_store
    cap = hosted_tabs("unmatched", proxied=proxied)
    boundary(store, cap, 1, 1, open_turn=True, prompt="prompt")
    if proxied:
        anthropic_proxy._remember(cap.session_id, "client-only", "claude-opus-5-5", store=store.db_uri, requested_model="opus")
    observation = request("missing", 3, "prompt", model="claude-opus-5-5", input_tokens=1000)
    without_response_id = {k: v for k, v in observation.attributes.items() if k != "request_id"}
    client_only = observation.model_copy(update={"attributes": {**without_response_id, "client_request_id": "client-only"}})
    otlp_store.ingest_logs(capability=cap, observations=[observation, client_only])
    finish(store=store, cap=cap)
    assert rows(store) == [
        ("unmatched", identifier, "claude-opus-5-5", None, None, "session", "unpriced", None, reason)
        for identifier in ("client-only", "missing")
    ]
    assert store.rows(sql="SELECT usd_list, unpriced_requests FROM factory_run_rollups") == [(None, 2)]


def test_recorded_hosted_error_reports_zero_without_catalog_or_reply(priced_store, hosted_tabs):
    store = priced_store
    cap = hosted_tabs("error", proxied=False)
    with write_transaction(db_uri=store.db_uri) as session:
        session.exec(delete(FactoryPriceCatalog))
        assert prices.current_prices(session=session) == {}
    fixture = json.loads(Path(__file__).with_name("claude_api_error.json").read_bytes())
    [error] = decode_logs(payload=fixture)
    error = error.model_copy(update={"at": when(3), "prompt_id": "prompt", "attributes": {
        **error.attributes, "model": "unlisted", "speed": "fast",
    }})
    boundary(store, cap, 1, 1, open_turn=True, prompt="prompt")
    otlp_store.ingest_logs(capability=cap, observations=[error, error])
    finish(store=store, cap=cap)
    assert store.rows(sql="""
        SELECT status, model, requested_model, price_source, usd_list, unpriced_reason FROM factory_request_records
    """) == [("error", "unlisted", None, "mindshub_catalog", 0, None)]
    [(tokens,)] = store.rows(sql="SELECT tokens FROM factory_request_records")
    assert set(store.stored_json(tokens).values()) == {0}
    assert store.rows(sql="SELECT usd_list, unpriced_requests FROM factory_run_rollups") == [(0, 0)]


def test_recorded_failover_prices_the_native_call_at_the_served_opus_rate(priced_store, hosted_tabs):
    store = priced_store
    cap = hosted_tabs("failover")
    capture = json.loads(Path(__file__).with_name("claude_mindshub_failover.json").read_bytes())
    reply = capture["response"]
    observer = anthropic_proxy._ModelObserver(
        httpx.Response(200, headers={"content-type": "text/event-stream"}), cap.session_id, reply["request_id"],
        store=store.db_uri, requested_model=anthropic_proxy.request_model(json.dumps({"model": capture["requested_model"]}).encode()),
    )
    observer.feed(reply["body"].encode())
    observer.finish()
    [call] = decode_logs(payload=capture["telemetry"])
    assert capture["requested_model"] == "gpt-sol-6-1"
    assert call.attributes["model"] == "claude-opus-5-5"
    assert call.attributes["request_id"] == reply["request_id"]
    prompt = call.prompt_id
    call = call.model_copy(update={"at": when(3)})
    boundary(store, cap, 1, 1, open_turn=True, prompt=prompt)
    otlp_store.ingest_logs(capability=cap, observations=[call, call])
    boundary(store, cap, 10, 1, open_turn=False, prompt=prompt)
    flush_due_requests(db_uri=store.db_uri, now=when(60))
    expected_micros = 4 * call.attributes["input_tokens"] + 20 * call.attributes["output_tokens"]
    assert rows(store) == [(
        "failover", reply["request_id"], "claude-opus-5-5", capture["requested_model"], "anthropic",
        "session", "mindshub_catalog", expected_micros, None,
    )]
    assert store.rows(sql="SELECT served_model FROM factory_request_records") == [("claude-opus-5-5",)]


@pytest.mark.parametrize(("wire", "served", "provider", "micros", "failover"), [
    ("claude-sonnet-5-5[1m]", "claude-sonnet-5-5", "anthropic", 20, None),
    ("claude-fable-5-2[1m]", "claude-fable-5-2", "anthropic", 80, None),
    ("claude-sonnet-4-6-20250929", "claude-sonnet-5-5", "anthropic", 20, None),
    ("anthropic-gpt[1m]", "gpt-6-astra", "openai", 100, None),
    ("anthropic-gpt:lite[1m]", "gpt-6-astra", "openai", 100, None),
    ("latest:sonnet:crush", "claude-sonnet-5-5", "anthropic", 20, None),
    ("gpt:unknown", "gpt-6-astra", None, None, None),
    ("claude-sonnet-5-5[1m]", "gpt-6-astra", "openai", 100, "gpt-6-astra"),
    ("claude-sonnet-5-5[1m]", "claude-haiku-5-5", None, None, "claude-haiku-5-5"),
    (None, "claude-sonnet-5-5", "anthropic", 20, None),
])
def test_wire_spelling_and_served_model_share_one_catalog_snapshot(
    priced_store, hosted_tabs, monkeypatch, wire, served, provider, micros, failover,
):
    store = priced_store
    cap = hosted_tabs("tab")
    load = prices.current_prices
    reads = []

    def catalog(**kwargs):
        reads.append(True)
        return load(**kwargs)

    monkeypatch.setattr(prices, "current_prices", catalog)
    boundary(store, cap, 1, 1, open_turn=True, prompt="prompt")
    anthropic_proxy._remember("tab", "call", served, store=store.db_uri, requested_model=wire)
    otlp_store.ingest_logs(capability=cap, observations=[
        request("call", 3, "prompt", model="telemetry-model", input_tokens=10),
    ])
    finish(store=store, cap=cap)
    assert store.rows(sql="SELECT requested_model, model, provider, usd_list, served_model FROM factory_request_records") == [
        (wire, served, provider, micros, failover),
    ]
    assert len(reads) == 1


@pytest.mark.parametrize("batch_size", [1, 16])
def test_a_relaunch_between_admission_and_drain_records_only_matches_from_the_old_turn(
    priced_store, hosted_tabs, monkeypatch, batch_size,
):
    store = priced_store
    cap = hosted_tabs("tab")
    boundary(store, cap, 1, 1, open_turn=True, prompt="old")
    boundary(store, cap, 10, 1, open_turn=False, prompt="old")
    monkeypatch.setattr(otlp_store, "BATCH_SIZE", batch_size)
    drain = otlp_store._drain_export_batch
    relaunched = False

    def relaunch_then_drain(*args):
        nonlocal relaunched
        if not relaunched:
            relaunched = True
            new = launch(store, cap.scope.project_id, 20, session_id="tab", launch_mode="mindshub")
            if batch_size == 1:
                assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations") == [(2,)]
            boundary(store, new, 21, 2, open_turn=True, prompt="new")
            boundary(store, new, 22, 2, open_turn=False, prompt="new")
        drain(*args)

    monkeypatch.setattr(otlp_store, "_drain_export_batch", relaunch_then_drain)
    otlp_store.ingest_logs(capability=cap, observations=[
        request("matched", 4, "old"), request("also-matched", 5, "old"), request("unmatched", 6, "new")
    ])
    flush_due_requests(db_uri=store.db_uri, now=when(60))
    assert relaunched
    assert store.rows(sql="SELECT request_id, turn_index FROM factory_request_records ORDER BY request_id") == [
        ("also-matched", 1), ("matched", 1),
    ]
    assert store.rows(sql="SELECT count(*) FROM factory_pending_claude_observations") == [(0,)]
