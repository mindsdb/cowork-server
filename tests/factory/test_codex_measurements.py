"""Replay a Codex tab's private hook socket and OTLP route against the migrated Factory store.

The telemetry fixture contains the allowlisted fields of the same 0.173.0 HTTP/fallback recording as
codex_0_173_subagent_and_compact.jsonl. Resource, account, credentials and content were removed before capture here.
"""

import json
import sys
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from cowork.factory import coverage_routes, snapshot
from cowork.factory.codex_health import expire_due
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.measurement_writer import flush_due_requests
from cowork.factory.notifier import notifier_for
from cowork.factory.price_refresh import seed_prices
from tests.factory.test_codex_hook_adapter import FIXTURES, NEXT, SESSION, capture, hook, launch, post, replay, sidecar  # noqa: F401
from tests.factory.test_engine_ask_replay import later_clock
from tests.factory.test_factory_hooks_transport import BEARER
from tests.factory.test_otlp_receiver import PRIVATE, _batch, _export, _log, _register

pytestmark = pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="Unix desktop hook socket")
HOOKS = capture("subagent_and_compact")
MAIN = HOOKS[0]["session_id"]
TURN = next(row["turn_id"] for row in HOOKS if row["hook_event_name"] == "UserPromptSubmit")
MODEL = "gpt-6-luna"
#: How far on ``settle`` runs the Codex timers, past their 30-second deadlines.
SETTLE_AFTER = timedelta(seconds=40)


@pytest.fixture(autouse=True)
def installed_prices(factory_home):
    seed_prices(db_uri=factory_home.db_uri)


def settle(home):
    now = datetime.now(UTC) + SETTLE_AFTER
    expire_due(db_uri=home.db_uri, now=now)
    flush_due_requests(db_uri=home.db_uri, now=now)


def saved(home, columns):
    return home.rows(sql=f"SELECT {columns} FROM factory_request_records ORDER BY began_at,attempt")


def json_path(home, value, *keys):
    """The value at ``keys`` in a JSON column's value, or None where a key is missing, as SQLite's json_extract
    answers. The test reads it in Python because SQLite and PostgreSQL type a nested JSON value differently in SQL."""
    found = home.stored_json(value)
    for key in keys:
        found = found.get(key) if isinstance(found, dict) else None
    return found


def all_rows_text(home):
    """Every row of every table in the store as one text, to search for a value that must never be kept."""
    if home.database is not None:
        with home.connect() as connection:
            return "\n".join(connection.iterdump())
    tables = home.rows(sql="SELECT table_name FROM information_schema.tables "
                       "WHERE table_schema = current_schema() AND table_type = 'BASE TABLE' ORDER BY table_name")
    return "\n".join(text for (name,) in tables for (text,) in home.rows(sql=f'SELECT t::text FROM "{name}" AS t'))


async def test_distinct_compact_after_failed_retries_starts_its_own_clock(sidecar, factory_home):
    compact = next(h for h in HOOKS if h["hook_event_name"] == "PreCompact" and h["trigger"] == "manual")
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await post(server, HOOKS[0])
        for turn, statuses in (("first", ("failed", "failed")), ("second", ("failed", "completed"))):
            await post(server, {**compact, "turn_id": turn})
            for attempt_number, status in enumerate(statuses, start=1):
                request = {"session_id": MAIN, "thread_id": MAIN, "turn_id": turn, "request_id": turn,
                           "attempt_number": attempt_number, "kind": "foreground_compaction", "model": MODEL}
                await post(server, {**request, "hook_event_name": "PreModelRequest"})
                await post(server, {**request, "hook_event_name": "PostModelRequest", "status": status})
    settle(factory_home)
    assert saved(factory_home, "turn_index,attempt,status") == [
        (1, 1, "error"), (1, 2, "error"), (2, 1, "error"), (2, 2, "ok")]
    assert [(turn_index, json_path(factory_home, compactions, "manual"), ended_at) for turn_index, compactions, ended_at
            in factory_home.rows(sql="SELECT turn_index, compactions, ended_at FROM factory_turn_records ORDER BY turn_index")
            ] == [
        (i, 1, at) for i, (at,) in enumerate(factory_home.rows(sql="""
            SELECT max(at) FROM factory_events WHERE kind = 'model_request.observed'
            AND prompt_id IN ('first', 'second') GROUP BY prompt_id ORDER BY prompt_id
        """), start=1)
    ]
    assert factory_home.rows(sql="SELECT turns FROM factory_conversation_records") == [(0,)]


def start():
    return _log(name="codex.conversation_starts", **{"conversation.id": MAIN, "reasoning_effort": "high"})


def completion(*, when=None, **overrides):
    return _log(name="codex.sse_event", at=when, **{
        "conversation.id": MAIN, "event.kind": "response.completed", "model": MODEL,
        "input_token_count": 100, "cached_token_count": 40, "cache_write_token_count": 60, "output_token_count": 10,
        "reasoning_token_count": 2, **overrides,
    })


async def attempt(server, *, request_id="native-attempt", native_turn=TURN, **overrides):
    common = {"request_id": request_id, "session_id": MAIN, "thread_id": MAIN, "model": MODEL, "turn_id": native_turn,
              "attempt_number": 1, "kind": "sampling"}
    await post(server, {**common, "hook_event_name": "PreModelRequest"})
    await post(server, {**common, "hook_event_name": "PostModelRequest", "status": "completed", "token_usage": {
        "input_tokens": 100, "cached_input_tokens": 40, "cache_write_input_tokens": 60, "output_tokens": 10,
        "reasoning_output_tokens": 2}, **overrides})


async def test_recorded_retries_compaction_and_child_requests(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    records = [json.loads(line) for line in (FIXTURES / "codex_0_173_request_telemetry.jsonl").read_text().splitlines()]
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await post(server, HOOKS[0])
        # Keep the recording's native completions within their corresponding turn in this wall-clock replay.
        completions = {}
        starts = {}
        for record in records:
            attrs = {a["key"]: next(iter(a["value"].values())) for a in record["attributes"]}
            if attrs["event.name"] == "codex.conversation_starts":
                starts[attrs["conversation.id"]] = record
            else:
                completions[attrs["conversation.id"], int(attrs["input_token_count"])] = record
        await _export(server=server, session=SESSION, batch=_batch(starts[MAIN]))
        for payload in HOOKS[1:]:
            if payload["hook_event_name"] == "SubagentStart":
                child = payload["agent_id"]
                warmup = completions.pop((child, 2))
                warmup["timeUnixNano"] = str(time.time_ns())
                await _export(server=server, session=SESSION, batch=_batch(starts[child], warmup))
            elif payload.get("token_usage"):
                wire = completions.pop((payload["thread_id"], payload["token_usage"]["input_tokens"]))
                wire["timeUnixNano"] = str(time.time_ns())
                await _export(server=server, session=SESSION, batch=_batch(wire))
            await post(server, payload)
        assert not completions
        await _export(server=server, session=SESSION, batch=_batch(*records))
    settle(factory_home)
    rows = saved(factory_home, "status,attempt,turn_index,kind,maker,agent_type,effort,usd_list,latency_ms,request_id")
    assert len(rows) == 20
    failed = [r for r in rows if r[0] == "error"]
    assert [r[1] for r in failed] == list(range(1, 13))
    assert {r[7] for r in failed} == {0}
    succeeded = [r for r in rows if r[0] == "ok"]
    assert all(r[6] == "low" and r[7] is not None for r in succeeded)
    assert sum(r[8] is not None for r in succeeded) == 7  # The eighth completion is the hookless warm-up.
    assert {r[9] for r in failed} == {next(r[9] for r in succeeded if r[1] == 13)}
    assert [(r[2], r[5]) for r in rows if r[4] == "subagent"] == [(2, "default")] * 3
    assert [(r[2], r[3]) for r in rows if r[3] == "foreground_compaction"] == [(3, "foreground_compaction")]
    assert factory_home.rows(sql="SELECT turns FROM factory_conversation_records") == [(2,)]
    assert [(opened_by, json_path(factory_home, compactions, "manual")) for opened_by, compactions in factory_home.rows(
        sql="SELECT opened_by,compactions FROM factory_turn_records WHERE turn_index=3")] == [("compaction", 1)]


async def test_native_rust_callsite_keeps_semantic_event_names(sidecar, factory_home):
    # Captured from the signed-in 0.177.4 CLI, with the thread pseudonymized and only receiver fields retained.
    records = [json.loads(line) for line in (FIXTURES / "codex_0_177_telemetry.jsonl").read_text().splitlines()]
    conflict = {**records[2], "eventName": "codex.tool_result", "observedTimeUnixNano": "1500000000"}
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_batch(*records, conflict))
    assert [
        (source, json_path(factory_home, payload, "observation", "usage", "input_tokens"),
         json_path(factory_home, payload, "observation", "speed"))
        for source, payload in factory_home.rows(sql="SELECT source,payload FROM factory_codex_observations ORDER BY at")
    ] == [
        ("start", None, None), ("completion", 2, "normal"), ("completion", 12966, "normal")]


async def test_hook_first_enrichment_and_wire_privacy(sidecar, factory_home, caplog):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="distinct hook journal content")
        await attempt(server)
        native = completion(**{"error.message": PRIVATE, "workspace.host_paths": PRIVATE, "user.email": PRIVATE})
        await _export(server=server, session=SESSION, batch=_batch(
            start(), _log(name="codex.tool_result", **{"conversation.id": MAIN, "output": PRIVATE}), native,
            _log(name="codex.sse_event", **{"conversation.id": MAIN, "event.kind": "response.completed"})))
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
    settle(factory_home)
    [row] = saved(factory_home, "provider,turn_index,effort,price_source,usd_list,tokens")
    # 40 cache reads at .01 + 60 writes at .125 + 10 outputs at .50 = 12.9 micro-USD, rounded once.
    assert row[:5] == ("openai", 1, "high", "mindshub_catalog", 13)
    assert factory_home.stored_json(row[5]) == {"input_uncached": 0, "cache_read": 40, "cache_write_unsplit": 60,
                                  "cache_write_5m": 0, "cache_write_1h": 0, "output": 10, "reasoning_output": 2}
    assert PRIVATE not in all_rows_text(factory_home)
    for name in ("factory_request_records", "factory_turn_records", "factory_codex_observations", "factory_pending_requests"):
        assert "distinct hook journal content" not in repr(factory_home.rows(sql=f"SELECT * FROM {name}"))
    assert PRIVATE not in caplog.text


async def test_telemetry_only_replay_keeps_identical_counts_without_fabricating_a_turn(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    # Each completion uses its original event time as a replay identity. Their order alone cannot name a turn.
    when = datetime.now(UTC)
    first = completion(when=when)
    second = completion(when=when + timedelta(microseconds=1), service_tier="priority")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_batch(start(), first, second))
        await _export(server=server, session=SESSION, batch=_batch(first, second))
    settle(factory_home)
    assert saved(factory_home, "turn_index,speed,usd_list,unpriced_reason") == [
        (None, "normal", 13, None), (None, "fast", None, "fast_tier")]
    assert factory_home.rows(sql='SELECT turns,unattributed_requests,usd_priced,unpriced_requests FROM factory_conversation_records') == [
        (0, 2, 13, 1)]
    # Trusting hooks on that running tab can deliver a late counterpart. A settled telemetry row keeps the charge.
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await attempt(server)
    settle(factory_home)
    assert len(saved(factory_home, "request_id")) == 2


async def test_late_completion_keeps_unknown_price_and_is_logged(sidecar, factory_home, caplog):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        await attempt(server)
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
        settle(factory_home)
        with caplog.at_level("INFO", logger="cowork.factory.codex_measurements"):
            await _export(server=server, session=SESSION, batch=_batch(completion(model_reasoning_effort="low")))
    assert saved(factory_home, "effort,usd_list,unpriced_reason") == [(None, None, "tier_unknown")]
    assert "after request settlement" in caplog.text


async def test_live_coverage_tracks_a_gap_while_settled_mixed_spend_remains_visible(sidecar, factory_home, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        await attempt(server, request_id="priced")
        await _export(server=server, session=SESSION, batch=_batch(start(), completion()))
        await attempt(server, request_id="awaiting-telemetry")
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
        settle(factory_home)
        # The routes read at the moment settle stood in for, after the gap's deadline.
        monkeypatch.setattr(coverage_routes, "datetime", later_clock(SETTLE_AFTER))
        monkeypatch.setattr(snapshot, "datetime", later_clock(SETTLE_AFTER))

        async def assert_live_coverage(*, missing):
            coverage = await server.api.get("/api/v1/factory/coverage", headers=BEARER)
            state = await server.api.get("/api/v1/factory/state", headers=BEARER)
            assert coverage.status_code == state.status_code == 200
            live = next(row for row in coverage.json()["sessions"] if row["session_id"] == SESSION)
            snapshot = state.json()
            agent = next(row for row in snapshot["sessions"] if row["session_id"] == SESSION)
            cost = next(row for row in snapshot["session_costs"] if row["session_id"] == SESSION)
            assert live["telemetry"] == ("codex_not_arriving" if missing else "on")
            assert agent["codex_telemetry_missing"] is missing
            # The pane warns, and the Agents row keeps the settled spend in view beside the warning.
            assert not cost["cost_unavailable"]
            assert (cost["usd_priced"], cost["unpriced_requests"], cost["usd_list"]) == (13, 1, None)

        await assert_live_coverage(missing=True)
        await _export(server=server, session=SESSION, batch=_batch(completion()))
        await assert_live_coverage(missing=False)


async def test_worker_restart_keeps_unattributed_attempt_and_late_match_immutable(sidecar, factory_home, caplog):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        # Neither the hook nor its fabricated test-only native turn ID proves a user turn.
        await attempt(server)
    notify = notifier_for(db_uri=factory_home.db_uri)
    with patch.object(notify, "publish", wraps=notify.publish) as published:
        settle(factory_home)
        # A timer-created usage event reaches idle listeners.
        published.assert_called_once()
    # The gap's timer fired, and the gap keeps the moment its warning began.
    assert factory_home.rows(sql="SELECT fired, due_at IS NOT NULL FROM factory_codex_telemetry_gaps") == [(1, 1)]
    async with sidecar() as restarted:
        await _register(server=restarted, session=SESSION)
        with caplog.at_level("INFO", logger="cowork.factory.codex_measurements"):
            wire = _batch(completion())
            await _export(server=restarted, session=SESSION, batch=wire)
            await _export(server=restarted, session=SESSION, batch=wire)
    assert saved(factory_home, "turn_index,effort,usd_list,unpriced_reason") == [(None, None, None, "tier_unknown")]
    assert caplog.text.count("after request settlement") == 1
    assert factory_home.rows(sql="SELECT due_at FROM factory_codex_telemetry_gaps") == []


async def test_tel_first_orders_equal_counts_by_thread_then_native_time(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        # Both attempts began while the prompt was open. Their completion batch beats both Post hooks.
        for request_id in ("first", "second"):
            await post(server, {"hook_event_name": "PreModelRequest", "session_id": MAIN, "thread_id": MAIN,
                                "turn_id": TURN, "model": MODEL, "request_id": request_id, "attempt_number": 1,
                                "kind": "sampling"})
        when = datetime.now(UTC)
        low = completion(when=when, model_reasoning_effort="low")
        high = completion(when=when + timedelta(microseconds=1), model_reasoning_effort="high")
        unrelated = completion(when=when - timedelta(microseconds=1), **{
            "conversation.id": "01a23654-889b-72f2-835a-3b267769964a", "model_reasoning_effort": "max"})
        await _export(server=server, session=SESSION, batch=_batch(unrelated, high, low))
        await attempt(server, request_id="first")
        await attempt(server, request_id="second")
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
    settle(factory_home)
    assert saved(factory_home, "turn_index,effort") == [(1, "low"), (1, "high"), (None, "max")]


async def test_failed_attempt_waits_for_proof_and_ends_at_the_failed_hook(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        await attempt(server, status="failed", token_usage=None)
        assert factory_home.rows(sql="SELECT turn_index FROM factory_turn_records") == []
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id="next-prompt", prompt="next")
    assert factory_home.rows(sql="""
        SELECT t.ended_at = e.at, t.complete FROM factory_turn_records t JOIN factory_events e
        ON e.session_id=t.session_id AND e.kind='model_request.observed' AND e.data ->> 'phase' = 'failed'
        WHERE t.turn_index=1""") == [(1, 1)]


async def test_relaunch_preserves_the_previous_conversations_pending_spend(sidecar, factory_home):
    next_conversation = "019a5555-5555-7555-a555-555555555555"
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_batch(start(), completion()))
    next_launch = launch(factory_home, model=MODEL)
    async with sidecar() as restarted:
        await _register(server=restarted, session=SESSION, launch_seq=next_launch)
        await _export(server=restarted, session=SESSION, launch_seq=next_launch, batch=_batch(
            _log(name="codex.conversation_starts", **{"conversation.id": next_conversation}),
            completion(**{"conversation.id": next_conversation, "service_tier": "priority"})))
    settle(factory_home)
    assert factory_home.rows(sql='SELECT harness_session_id,turns,usd_priced,unpriced_requests,unattributed_requests '
                             'FROM factory_conversation_records ORDER BY "index"') == [
        (MAIN, 0, 13, 0, 1), (next_conversation, 0, 0, 1, 1)]


async def test_users_own_exporter_keeps_hook_counts_without_tier_or_effort(sidecar, factory_home):
    launch(factory_home, model=MODEL, telemetry="user_exporter")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        await attempt(server)
        # Even an otherwise valid export cannot contribute evidence when the launch selected a different exporter.
        await _export(server=server, session=SESSION, batch=_batch(start(), completion()))
        await hook(server, "Interrupt", conversation=MAIN, turn_id=TURN)
    settle(factory_home)
    assert saved(factory_home, "source,turn_index,effort,speed,unpriced_reason") == [
        ("hook", 1, None, None, "tier_unknown")]
    assert factory_home.rows(sql="SELECT interrupted FROM factory_turn_records") == [(1,)]


async def test_completed_hook_with_missing_usage_still_counts_once(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        await attempt(server, token_usage=None)
        await attempt(server, token_usage=None)
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
    settle(factory_home)
    assert saved(factory_home, "status,usd_list,unpriced_reason") == [("ok", None, "tier_unknown")]


@pytest.mark.parametrize("cost_first", [True, False])
async def test_vendor_estimate_joins_a_proven_turn_in_either_order(sidecar, factory_home, cost_first):
    launch(factory_home, model=MODEL)
    cost = _log(name="codex.turn_cost", **{"conversation.id": MAIN, "turn.id": TURN,
                                           "usage.estimated_usd": "0.000013", "speed": "normal"})
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        if cost_first:
            await _export(server=server, session=SESSION, batch=_batch(cost))
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        await attempt(server)
        await _export(server=server, session=SESSION, batch=_batch(completion()))
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
        await _export(server=server, session=SESSION, batch=_batch(cost))
    settle(factory_home)
    from cowork.factory import measurement_rollup_tables

    assert factory_home.rows(sql=f"SELECT vendor_turn_usd FROM {measurement_rollup_tables.turns.name}") == [(13,)]


@pytest.mark.parametrize("settled_first", (False, True))
async def test_recovered_prompt_keeps_a_distinct_equal_count_completion(sidecar, factory_home, settled_first):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_batch(start(), completion()))
        if settled_first:
            settle(factory_home)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="new turn")
        await attempt(server, request_id="new-request")
        await _export(server=server, session=SESSION, batch=_batch(completion()))
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
    settle(factory_home)
    assert saved(factory_home, "turn_index,usd_list") == [(None, 13), (1, 13)]


async def test_hooks_first_orders_equal_counts_by_native_time(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await attempt(server, request_id="first")
        first = completion(model_reasoning_effort="low")
        await attempt(server, request_id="second")
        second = completion(model_reasoning_effort="high", service_tier="priority")
        await _export(server=server, session=SESSION, batch=_batch(second, first))
    settle(factory_home)
    assert saved(factory_home, "effort,usd_list") == [("low", 13), ("high", None)]


@pytest.mark.parametrize("usage", (None, {"input_tokens": 300, "output_tokens": 10}))
async def test_an_older_match_preserves_the_newer_hooks_deadline(sidecar, factory_home, usage):
    from tests.factory.test_codex_telemetry_health import _warning

    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await attempt(server, request_id="first")
        first = completion()
        await attempt(server, request_id="second", token_usage=usage)
        await _export(server=server, session=SESSION, batch=_batch(first))
    settle(factory_home)
    assert _warning(db_uri=factory_home.db_uri, now=datetime.now(UTC) + timedelta(seconds=50))


async def test_a_distinct_telemetry_thread_has_its_own_conversation(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_batch(start(), completion()))
        await _export(server=server, session=SESSION, batch=_batch(
            _log(name="codex.conversation_starts", **{"conversation.id": NEXT}), completion(**{"conversation.id": NEXT})))
    settle(factory_home)
    assert saved(factory_home, "harness_session_id,maker,usd_list") == [(MAIN, "session", 13), (NEXT, "session", 13)]


async def test_buffered_completion_uses_the_previous_native_conversation(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_batch(start()))
        old = completion()
        await hook(server, "SessionStart", conversation=NEXT, source="clear")
        await _export(server=server, session=SESSION, batch=_batch(old))
    settle(factory_home)
    assert saved(factory_home, "harness_session_id,maker,usd_list") == [(MAIN, "session", 13)]


async def test_previous_launch_without_a_start_preserves_the_live_conversation(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_batch(completion()))
    seq = launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION, launch_seq=seq)
        await _export(server=server, session=SESSION, launch_seq=seq, batch=_batch(
            _log(name="codex.conversation_starts", **{"conversation.id": NEXT}), completion(**{"conversation.id": NEXT})))
    settle(factory_home)
    assert saved(factory_home, "harness_session_id,maker,usd_list") == [(MAIN, "session", 13), (NEXT, "session", 13)]
    assert factory_home.rows(sql="SELECT harness_session_id FROM factory_conversation_records WHERE ended_at IS NULL") == [(NEXT,)]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_conversation_records WHERE ended_at < started_at") == [(0,)]


async def test_counted_completion_without_model_hook_belongs_to_its_open_turn(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        await _export(server=server, session=SESSION, batch=_batch(completion()))
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
    settle(factory_home)
    assert saved(factory_home, "turn_index,usd_list") == [(1, 13)]


@pytest.mark.sqlite_only
async def test_upgrade_recovers_only_unsettled_legacy_completions(sidecar, factory_home):
    from alembic import command

    from cowork.factory import lineage
    from cowork.factory.connection_rules import migration_engine

    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await _export(server=server, session=SESSION, batch=_batch(start(), completion()))
        settle(factory_home)
        await _export(server=server, session=SESSION, batch=_batch(completion(**{"conversation.id": NEXT})))
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        await attempt(server, request_id="pending-on-upgrade", token_usage={"input_tokens": 300, "output_tokens": 10})
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as db:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = db
            command.downgrade(config, "1eba17b9e5f5")
            # Once it had seen a hook, the previous receiver skipped the deadline and assumed the live writer was the parent.
            db.exec_driver_sql("""
                UPDATE factory_codex_observations SET due_at = NULL,
                    payload = json_set(payload, '$.main', ?, '$.conversation_index', 1, '$.telemetry_only', 0)
                WHERE source = 'completion' AND thread_id = ?
            """, (MAIN, NEXT))
            command.upgrade(config, "heads")
            assert db.exec_driver_sql("""
                SELECT thread_id FROM factory_codex_observations WHERE due_at IS NOT NULL
            """).all() == [(NEXT,)]
            assert db.exec_driver_sql("""
                SELECT h.match_from = pre.at FROM factory_codex_observations AS h
                JOIN factory_events AS pre ON pre.session_id = h.session_id
                  AND pre.kind = 'model_request.observed' AND json_extract(pre.data, '$.phase') = 'started'
                WHERE h.source = 'hook'
            """).one() == (1,)
    finally:
        engine.dispose()
    settle(factory_home)
    settle(factory_home)
    assert saved(factory_home, "harness_session_id,source,usd_list") == [
        (MAIN, "otel", 13), (NEXT, "otel", 13), (MAIN, "hook", None),
    ]


async def test_legacy_child_receipt_uses_its_own_launch_parent(sidecar, factory_home):
    launch(factory_home, model=MODEL)
    child = next(payload for payload in HOOKS if payload["hook_event_name"] == "SubagentStart")
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        await _export(server=server, session=SESSION, batch=_batch(completion(**{"conversation.id": child["agent_id"]})))
        await post(server, child)
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
    seq = launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION, launch_seq=seq)
        await _export(server=server, session=SESSION, launch_seq=seq, batch=_batch(
            _log(name="codex.conversation_starts", **{"conversation.id": NEXT})))
    # SQLite removes JSON keys with json_remove, and PostgreSQL's JSONB with the - operator.
    removed = ("json_remove(payload, '$.main', '$.agent_type')" if factory_home.database is not None
               else "payload - 'main' - 'agent_type'")
    factory_home.execute(sql=f"UPDATE factory_codex_observations SET payload = {removed} WHERE source = 'child'")
    settle(factory_home)
    assert saved(factory_home, "harness_session_id,turn_index,maker,agent_type") == [(MAIN, 1, "subagent", "default")]


@pytest.mark.parametrize("buffered_first", (False, True))
async def test_pre_model_boundary_keeps_an_earlier_equal_count_attempt_in_the_same_turn(sidecar, factory_home, buffered_first):
    launch(factory_home, model=MODEL)
    async with sidecar() as server:
        await _register(server=server, session=SESSION)
        await hook(server, "UserPromptSubmit", conversation=MAIN, turn_id=TURN, prompt="open")
        old = completion(model_reasoning_effort="low")
        if not buffered_first:
            await _export(server=server, session=SESSION, batch=_batch(old))
        await attempt(server, request_id="new-request")
        fast = completion(model_reasoning_effort="high", service_tier="priority")
        await _export(server=server, session=SESSION, batch=_batch(old, fast) if buffered_first else _batch(fast))
        await hook(server, "Stop", conversation=MAIN, turn_id=TURN)
    settle(factory_home)
    assert saved(factory_home, "source,turn_index,effort,usd_list") == [
        ("otel", 1, "low", 13), ("hook", 1, "high", None),
    ]
