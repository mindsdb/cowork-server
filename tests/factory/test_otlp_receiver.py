"""Export Claude Code's OTLP/HTTP shape to the desktop sidecar and inspect its durable records."""

import asyncio
import gzip
import hashlib
import json
import logging
import os
import sys
from contextlib import closing, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic

import pytest

from cowork import capability_tokens
from cowork.factory.contract import LAUNCH_SEQ_HEADER
from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER
from cowork.factory.event_stream import append_event
from cowork.factory.measurement_writer import flush_due_requests, settle_pending_requests
from cowork.factory.otlp_store import last_received_managed_settings, skill_switches
from cowork.factory.write_path import read_transaction
from tests.factory.test_claude_hook_integration import CONVERSATION, payload
from tests.factory.test_factory_hooks_transport import BEARER, SESSION, sidecar as desktop_sidecar
from tests.factory.test_session_records import _launch, _turn_ended, _turn_started

sidecar = desktop_sidecar
pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop hook socket")
LOGS = "/api/v1/factory/otlp/v1/logs"
METRICS = "/api/v1/factory/otlp/v1/metrics"
PROMPT = "dcdbf110-9e3d-4fd8-b0bd-a38e28d009bc"
NEXT_PROMPT = "d5af4a79-90db-48e0-945d-549a9b9647f9"
PRIVATE = "unretained-telemetry-marker"


def _token(*, session, purpose, launch_seq=None):
    suffix = "" if launch_seq is None else f"-{launch_seq}"
    return f"test-{session}-{purpose}{suffix}"


async def _register(*, server, session=SESSION, launch_seq=None):
    hashes = {
        purpose: hashlib.sha256(_token(session=session, purpose=purpose, launch_seq=launch_seq).encode()).hexdigest()
        for purpose in ("hooks", "telemetry")
    }
    headers = dict(BEARER)
    if launch_seq is not None:
        headers[LAUNCH_SEQ_HEADER] = str(launch_seq)
    response = await server.api.put(f"/api/v1/factory/sessions/{session}/tokens", headers=headers, json=hashes)
    assert response.status_code == 204, response.text


def _headers(*, session=SESSION, purpose="telemetry", launch_seq=None):
    return {"Authorization": f"Bearer {_token(session=session, purpose=purpose, launch_seq=launch_seq)}"}


async def _hook(*, server, kind, session=SESSION, prompt_id=PROMPT, **fields):
    response = await server.hooks.post(
        HOOKS_PATH, headers={HOOK_TOKEN_HEADER: _token(session=session, purpose="hooks")},
        json=payload(kind, prompt_id=prompt_id, **fields),
    )
    assert response.status_code == 200, response.text


def _attribute(*, key, value):
    if isinstance(value, bool):
        typed = {"boolValue": value}
    elif isinstance(value, int):
        typed = {"intValue": str(value)}
    elif isinstance(value, float):
        typed = {"doubleValue": value}
    else:
        typed = {"stringValue": value}
    return {"key": key, "value": typed}


def _log(*, name, at=None, prompt=PROMPT, **attrs):
    at = at or datetime.now(UTC)
    attributes = {
        "event.name": name, "event.timestamp": at.isoformat(),
        "session.id": CONVERSATION, "prompt.id": prompt, **attrs,
    }
    return {
        "timeUnixNano": str(int(at.timestamp() * 1_000_000) * 1000),
        "body": {"stringValue": f"{PRIVATE}-body"},
        "attributes": [_attribute(key=k, value=v) for k, v in attributes.items()],
    }


def _request(*, identifier, **overrides):
    fields = {
        "model": "claude-sonnet-4-6", "effort": "high", "speed": "normal", "duration_ms": 1,
        "cost_usd": 0.000021, "input_tokens": 9, "output_tokens": 6, "cache_read_tokens": 7,
        "cache_creation_tokens": 5, "cache_creation_5m_tokens": 3, "cache_creation_1h_tokens": 2,
        "query_source": "repl_main_thread", **overrides,
    }
    return _log(name="api_request", request_id=identifier, **fields)


def _batch(*records):
    return {"resourceLogs": [{
        "resource": {"attributes": [
            _attribute(key="service.name", value="claude-code"),
            _attribute(key="service.version", value="2.1.337"),
            _attribute(key="workspace.host_paths", value=f"{PRIVATE}-resource"),
        ]},
        "scopeLogs": [{"scope": {"name": "com.anthropic.claude_code"}, "logRecords": list(records)}],
    }]}


async def _export(*, server, batch, session=SESSION, launch_seq=None):
    response = await server.api.post(LOGS, headers=_headers(session=session, launch_seq=launch_seq), json=batch)
    assert response.status_code == 200, response.text


def _settle(*, home):
    # The transport fixture owns startup and does not run the background deadline worker.
    flush_due_requests(db_uri=home.db_uri, now=datetime.now(UTC) + timedelta(seconds=39))


def _assert_private_fields_absent_from_logs(caplog):
    assert PRIVATE not in caplog.text
    for record in caplog.records:
        assert PRIVATE not in repr(vars(record))


async def test_telemetry_routes_authenticate_before_parsing_and_keep_only_allowed_settings(sidecar, factory_home, caplog):
    caplog.set_level(logging.DEBUG, logger="cowork.factory")
    async with sidecar() as server:
        await _register(server=server)
        for path in (LOGS, METRICS):
            assert (await server.api.post(path, content=PRIVATE)).status_code == 401
            wrong = await server.api.post(path, headers=_headers(purpose="hooks"), content=PRIVATE)
            assert (wrong.status_code, wrong.headers["X-Cowork-Reason"]) == (403, "wrong_purpose")
        settings = {
            "allowManagedHooksOnly": True, "disableAllHooks": False,
            "enabledPlugins": {"cowork-factory@inline": False, f"{PRIVATE}-plugin": True},
        }
        await _export(server=server, batch=_batch(
            _log(name="managed_settings_resolved", **{"managed_settings.settings": json.dumps(settings)}),
            *[_log(name=name, **{name: f"{PRIVATE}-{name}"}) for name in
              ("user_prompt", "assistant_response", "api_request_body")],
        ))
        metrics = {"resourceMetrics": [{"scopeMetrics": [{"metrics": [{
            "name": f"{PRIVATE}-metric", "sum": {"dataPoints": [{"asInt": "12345"}]},
        }]}]}]}
        assert (await server.api.post(METRICS, headers=_headers(), json=metrics)).status_code == 200
    [(saved,)] = factory_home.rows(sql="SELECT settings FROM factory_claude_managed_settings WHERE session_id=?",
                                  parameters=(SESSION,))
    selected = json.loads(saved)
    assert selected == {"allowManagedHooksOnly": True, "disableAllHooks": False, "cowork-factory@inline": False}
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_request_records") == [(0,)]
    with closing(factory_home.connect()) as db:
        assert PRIVATE not in "\n".join(db.iterdump())
    _assert_private_fields_absent_from_logs(caplog)


#: What Claude Code 2.1.355 sent at the start of a session with no managed settings, recorded on 2026-12-23.
NO_MANAGED_SETTINGS = {
    "managed_settings.trigger": {"stringValue": "startup"}, "managed_settings.sources": {"arrayValue": {"values": []}},
    "managed_settings.source_behavior": {"stringValue": "first-wins"},
    "managed_settings.helper.state": {"stringValue": "none"}, "managed_settings.helper.applied": {"stringValue": "none"},
}


@pytest.mark.parametrize(("changed", "locked"), [
    ({}, False),
    ({"managed_settings.trigger": {"stringValue": "change"}}, False),
    # None of these says what the next launch runs under, so the last whole report stays.
    ({"managed_settings.trigger": {"stringValue": "refused"}}, True),
    ({"managed_settings.trigger": None}, True),
    ({"managed_settings.sources": {"arrayValue": {"values": [{"stringValue": "file"}]}}}, True),
    ({"managed_settings.sources": None}, True),
    ({"managed_settings.helper.state": {"stringValue": "timed_out"}}, True),
], ids=["startup", "change", "refused", "no trigger", "a source", "no sources", "failed helper"])
async def test_a_session_under_no_managed_settings_clears_the_last_reports_locks(sidecar, factory_home, changed, locked):
    when = datetime.now(UTC)
    lock = _log(name="managed_settings_resolved", at=when, **{
        "managed_settings.settings": json.dumps({"allowManagedHooksOnly": True, "disableSideloadFlags": True}),
        "event.sequence": 1,
    })
    none = _log(name="managed_settings_resolved", at=when + timedelta(seconds=1), **{"event.sequence": 2})
    none["attributes"] += [{"key": key, "value": value} for key, value in (NO_MANAGED_SETTINGS | changed).items() if value]
    async with sidecar() as server:
        await _register(server=server)
        await _export(server=server, batch=_batch(lock))
        await _export(server=server, batch=_batch(none))
        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert skill_switches(session=db, user_id="owner", launch_mode="own_login") == (locked, None, locked)


@pytest.mark.parametrize(("sources", "stored"), [
    ([{"stringValue": "remote"}, {"stringValue": "plist"}], ["remote", "plist"]),
    # A list Cowork can't read whole says nothing of where the settings come from.
    ([{"stringValue": "remote"}, {"intValue": "1"}], None),
    ([{"stringValue": "remote"}, "plist"], None),
    ("remote", None),
    ([], None),
], ids=["two sources", "a number", "no value object", "no list", "no source"])
async def test_a_managed_settings_report_keeps_the_sources_it_names(sidecar, factory_home, sources, stored):
    log = _log(name="managed_settings_resolved", at=datetime.now(UTC), **{
        "managed_settings.settings": json.dumps({"disableAllHooks": True}), "event.sequence": 1,
    })
    log["attributes"].append({"key": "managed_settings.sources", "value": {"arrayValue": {"values": sources}}})
    async with sidecar() as server:
        await _register(server=server)
        await _export(server=server, batch=_batch(log))
        with read_transaction(db_uri=factory_home.db_uri) as db:
            report = last_received_managed_settings(session=db, user_id="owner")
    assert report.settings == {"disableAllHooks": True, **({"managed_settings.sources": stored} if stored else {})}


@pytest.mark.parametrize("newer_first", [False, True])
async def test_managed_settings_replay_keeps_the_latest_sequence_and_marks_truncation(sidecar, factory_home, newer_first):
    when = datetime.now(UTC)
    old, new = [
        _log(name="managed_settings_resolved", at=when,
             **{"managed_settings.settings": json.dumps({"disableAllHooks": flag}), "event.sequence": sequence})
        for flag, sequence in ((True, 31), (False, 32))
    ]
    truncated = _log(name="managed_settings_resolved", at=when + timedelta(seconds=1), **{
        "managed_settings.settings": '{"disableAllHooks":true,"private":"' + PRIVATE,
        "managed_settings.settings_truncated": True, "event.sequence": 33,
    })
    query = "SELECT settings, event_sequence, settings_truncated, at FROM factory_claude_managed_settings"
    async with sidecar() as server:
        await _register(server=server)
        for record in ((new, old, new) if newer_first else (old, new, old)):
            await _export(server=server, batch=_batch(record))
        [(settings, sequence, incomplete, complete_at)] = factory_home.rows(sql=query)
        assert (json.loads(settings), sequence, incomplete) == ({"disableAllHooks": False}, 32, False)
        for record in (truncated, new):
            await _export(server=server, batch=_batch(record))
        [(settings, sequence, incomplete, unknown_at)] = factory_home.rows(sql=query)
        assert (json.loads(settings), sequence, incomplete) == ({}, 33, True)
        assert unknown_at > complete_at
        with closing(factory_home.connect()) as db:
            assert PRIVATE not in "\n".join(db.iterdump())


async def test_receiver_rejects_unreadable_and_oversized_exports_without_echoing_them(sidecar, monkeypatch):
    monkeypatch.setattr("cowork.factory.otlp.MAX_EXPORT_BYTES", 128)
    async with sidecar() as server:
        await _register(server=server)
        for content_type, encoding, body, status in (
            ("text/plain", "identity", b"{}", 415),
            ("application/json", "br", b"{}", 415),
            ("application/json", "gzip", PRIVATE.encode(), 400),
            ("application/json", "identity", PRIVATE.encode(), 400),
            ("application/json", "identity", b'{"resourceLogs":5}', 400),
            ("application/json", "identity", b" " * 129, 413),
            ("application/json", "gzip", gzip.compress(b" " * 129), 413),
        ):
            headers = {**_headers(), "Content-Type": content_type, "Content-Encoding": encoding}
            response = await server.api.post(LOGS, headers=headers, content=body)
            assert response.status_code == status
            assert PRIVATE not in response.text


async def test_concurrent_tabs_late_export_and_repeat_after_restart(sidecar, factory_home, monkeypatch):
    other = "second-telemetry-tab"
    _launch(store=factory_home, project="project", session_id=other, work_item_id=None,
            at=datetime.now(UTC), launch_mode="own_login")
    async with sidecar() as server:
        for tab in (SESSION, other):
            await _register(server=server, session=tab)
            await _hook(server=server, session=tab, kind="SessionStart", source="startup")
            await _hook(server=server, session=tab, kind="UserPromptSubmit", prompt="Count the files")
        moment = datetime.now(UTC)
        # Both processes may report identical request and prompt identifiers. The other tab's
        # session attribute cannot move either request away from the launch that authenticated it.
        first = _batch(_request(identifier="overlapping", at=moment, **{"session.id": other}))
        second = _batch(_request(identifier="overlapping", at=moment, cost_usd=0.000009, **{"session.id": SESSION}))
        for tab in (SESSION, other):
            await _hook(server=server, session=tab, kind="Stop")
        await _export(server=server, batch=second, session=other)
    monkeypatch.setattr(capability_tokens, "_records", {})
    async with sidecar() as server:
        assert (await server.api.post(LOGS, headers=_headers(), json=first)).status_code == 401
        await _register(server=server)
        await _hook(server=server, kind="UserPromptSubmit", prompt_id=NEXT_PROMPT, prompt="Start the next turn")
        await _export(server=server, batch=first)
        await _export(server=server, batch=first)
        await _hook(server=server, kind="Stop", prompt_id=NEXT_PROMPT)
        _settle(home=factory_home)
        await _export(server=server, batch=first)
        await _register(server=server, session=other)
        await _export(server=server, batch=second, session=other)
    _settle(home=factory_home)
    rows = factory_home.rows(sql="""
        SELECT session_id, turn_index, request_id, price_source, usd_list, source,
               json_extract(tokens, '$.input_uncached'), json_extract(tokens, '$.cache_read'),
               json_extract(tokens, '$.cache_write_5m'), json_extract(tokens, '$.cache_write_1h'),
               json_extract(tokens, '$.output'), effort, model, latency_ms
        FROM factory_request_records ORDER BY session_id
    """)
    assert rows == sorted([
        (tab, 1, "overlapping", "vendor_estimate", cost, "otel", 9, 7, 3, 2, 6, "high", "claude-sonnet-4-6", 1)
        for tab, cost in ((SESSION, 21), (other, 9))
    ])
    assert factory_home.rows(sql="""
        SELECT scope_id, usd_list FROM factory_measurement_slices
        WHERE scope='turn' AND turn_index=1 ORDER BY scope_id
    """) == sorted([(SESSION, 21), (other, 9)])
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind='usage.request'") == [(2,)]


async def test_subagents_compactions_and_tools_are_counted_once_even_when_telemetry_repeats(sidecar, factory_home, caplog):
    caplog.set_level(logging.DEBUG, logger="cowork.factory")
    async with sidecar() as server:
        await _register(server=server)
        await _hook(server=server, kind="SessionStart", source="startup")
        await _hook(server=server, kind="UserPromptSubmit", prompt="Read a file and check the result")
        for trigger in ("auto", "manual"):
            await _hook(server=server, kind="PreCompact", trigger=trigger)
        await _hook(server=server, kind="PostToolUse", tool_name="mcp__reader__search", tool_use_id="tool-1",
                    tool_input={}, tool_response="done")
        batch = _batch(
            _request(identifier="auto", query_source="compact"),
            _request(identifier="manual", query_source="compact"),
            _request(identifier="explore", query_source="agent", agent_id="explore-child", **{"agent.name": "Explore"}),
            _request(identifier="custom", query_source=f"{PRIVATE}-query", agent_id="custom-child",
                     **{"agent.name": f"{PRIVATE}-query"}),
            _request(identifier="teammate", query_source=f"{PRIVATE}-teammate"),
            _request(identifier="workflow", **{"workflow.run_id": "wf-123", "agent_id": "nested-agent"}),
            _log(name="tool_result", tool_name="mcp_tool", success="true", tool_use_id="tool-1",
                 tool_input=f"{PRIVATE}-tool-input", tool_result=f"{PRIVATE}-tool-result"),
        )
        await _export(server=server, batch=batch)
        [(pending,)] = factory_home.rows(sql="SELECT payload FROM factory_pending_requests WHERE request_id='custom'")
        assert json.loads(pending)["agent_type"] == "custom"
        assert PRIVATE not in pending
        await _hook(server=server, kind="SubagentStart", agent_id="custom-child", agent_type="code-reviewer")
        await _export(server=server, batch=batch)
        await _hook(server=server, kind="Stop")
        _settle(home=factory_home)
    requests = factory_home.rows(sql="""
        SELECT request_id, maker, query_source, agent_type, workflow_run_id
        FROM factory_request_records ORDER BY request_id
    """)
    assert [(key, maker, source) for key, maker, source, _, _ in requests] == [
        ("auto", "session", "compaction"), ("custom", "subagent", "subagent"),
        ("explore", "subagent", "subagent"), ("manual", "session", "compaction"),
        ("teammate", "session", "other"), ("workflow", "workflow", "main"),
    ]
    by_request = {key: (agent_type, workflow) for key, _, _, agent_type, workflow in requests}
    assert by_request["custom"][0] == "code-reviewer" and by_request["explore"][0] == "Explore"
    assert by_request["workflow"][1] == "wf-123"
    assert factory_home.rows(sql="""
        SELECT json_extract(compactions, '$.auto'), json_extract(compactions, '$.manual') FROM factory_turn_records
    """) == [(1, 1)]
    [(calls, failures)] = factory_home.rows(sql="SELECT tool_calls, tool_failures FROM factory_turn_rollups")
    assert (json.loads(calls), failures) == ({"mcp": 1}, 0)
    assert factory_home.rows(sql="SELECT usd_list FROM factory_run_rollups") == [(6 * 21,)]
    with closing(factory_home.connect()) as db:
        assert PRIVATE not in "\n".join(db.iterdump())
    _assert_private_fields_absent_from_logs(caplog)


async def test_error_attempts_arrive_before_the_prompt_and_survive_listener_restart(sidecar, factory_home, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG, logger="cowork.factory")
    async with sidecar() as server:
        await _register(server=server)
        await _hook(server=server, kind="SessionStart", source="startup")
        # Deliberately reuse a correlation ID across multiple synthetic attempts to stress replay.
        # Native Claude emits a single terminal api_error, exercised by the captured failure fixture.
        attempts = [
            _log(name="api_error", model="claude-sonnet-4-6", client_request_id="retry-call",
                 attempt=attempt, status_code=status, **{"error.message": f"{PRIVATE}-error"})
            for attempt, status in ((1, 429), (2, 503))
        ]
        batch = _batch(*attempts, _request(identifier="retry-call"))
        await _export(server=server, batch=batch)
        assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_request_records") == [(0,)]
        with closing(factory_home.connect()) as db:
            assert PRIVATE not in "\n".join(db.iterdump())
    monkeypatch.setattr(capability_tokens, "_records", {})
    async with sidecar() as server:
        await _register(server=server)
        await _hook(server=server, kind="UserPromptSubmit", prompt="Retry the request")
        await _hook(server=server, kind="Stop")
        _settle(home=factory_home)
        await _export(server=server, batch=batch)
        _settle(home=factory_home)
    assert factory_home.rows(sql="""
        SELECT request_id, turn_index, status, attempt, status_code FROM factory_request_records ORDER BY attempt_key
    """) == [
        ("retry-call", 1, "ok", None, None), ("retry-call", 1, "error", 1, 429),
        ("retry-call", 1, "error", 2, 503),
    ]
    _assert_private_fields_absent_from_logs(caplog)


@pytest.mark.parametrize("buffered", [False, True])
async def test_replaying_old_requests_without_provider_ids_or_sequence_keeps_the_original_ids(sidecar, factory_home, buffered):
    async with sidecar() as server:
        await _register(server=server)
        await _hook(server=server, kind="SessionStart", source="startup")
        [(launch_seq,)] = factory_home.rows(sql="SELECT seq FROM factory_events WHERE kind='session.launching'")
        at = datetime.now(UTC).replace(microsecond=0)
        old_base = {"model": "claude", "attempt": 2}
        cases = [
            ({}, old_base),
            ({"agent_id": "child", "query_source": PRIVATE, "agent.name": PRIVATE},
             {**old_base, "agent_id": "child", "query_source": "subagent", "agent.name": PRIVATE}),
        ]
        expected_ids = []
        for _, old_projection in cases:
            # These are the exact keys persisted by the first receiver's ID-less request algorithm.
            identity = [launch_seq, "api_error", at.isoformat(), None, PROMPT, old_projection]
            digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            expected_ids.append("otlp:" + digest)
        replay = _batch(*[
            _log(name="api_error", at=at, **old_base, **wire) for wire, _ in cases
        ])
        if buffered:
            await _export(server=server, batch=replay)
            payloads = factory_home.rows(sql="SELECT observation FROM factory_pending_claude_observations")
            assert sorted(json.loads(raw)["fallback_request_id"] for (raw,) in payloads) == sorted(expected_ids)
            assert all(PRIVATE not in raw for (raw,) in payloads)
        await _hook(server=server, kind="UserPromptSubmit", prompt="Check the build")
        if not buffered:
            for identifier in expected_ids:
                await _export(server=server, batch=_batch(_log(name="api_error", at=at, request_id=identifier, **old_base)))
        await _hook(server=server, kind="Stop")
        _settle(home=factory_home)
        await _export(server=server, batch=replay)
        _settle(home=factory_home)
    assert factory_home.rows(sql="SELECT request_id FROM factory_request_records ORDER BY request_id") == [
        (key,) for key in sorted(expected_ids)
    ]
    with closing(factory_home.connect()) as db:
        assert PRIVATE not in "\n".join(db.iterdump())


async def test_hookless_request_uses_the_agent_list_interval_at_event_time(sidecar, factory_home):
    async with sidecar() as server:
        await _register(server=server)
        start = datetime.now(UTC)
        first = _request(identifier="in-first", at=start + timedelta(seconds=2))
        second = _request(identifier="in-second", at=start + timedelta(seconds=7))
        tool = _log(name="tool_result", at=start + timedelta(seconds=7), tool_name="Read", success="true")
        for event in (
            _turn_started(project="project", session_id=SESSION, source="agent_view", index=1, at=start),
            _turn_ended(project="project", session_id=SESSION, source="agent_view", index=1,
                        at=start + timedelta(seconds=3), reason="unknown"),
            _turn_started(project="project", session_id=SESSION, source="agent_view", index=2,
                          at=start + timedelta(seconds=5)),
        ):
            append_event(db_uri=factory_home.db_uri, event=event)
        # The first interval has already closed. The second report arrives before its idle boundary.
        await _export(server=server, batch=_batch(second, first, tool))
        append_event(db_uri=factory_home.db_uri, event=_turn_ended(
            project="project", session_id=SESSION, source="agent_view", index=2,
            at=start + timedelta(seconds=8), reason="unknown",
        ))
        await _export(server=server, batch=_batch(tool))
        flush_due_requests(db_uri=factory_home.db_uri, now=start + timedelta(seconds=47))
    assert factory_home.rows(sql="SELECT request_id, turn_index FROM factory_request_records ORDER BY turn_index") == [
        ("in-first", 1), ("in-second", 2),
    ]
    assert factory_home.rows(sql="SELECT source FROM factory_turn_records ORDER BY turn_index") == [
        ("agent_view",), ("agent_view",),
    ]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_events WHERE kind='tool.used'") == [(1,)]
    assert factory_home.rows(sql="SELECT json_extract(tool_calls, '$.Read') FROM factory_turn_rollups WHERE turn_index=2") == [(1,)]


async def test_user_exporter_preserves_hook_measurements_without_model_requests(sidecar, factory_home):
    tab = "tab-with-own-exporter"
    _launch(store=factory_home, project="project", session_id=tab, work_item_id=None, at=datetime.now(UTC),
            launch_mode="own_login", telemetry="user_exporter")
    async with sidecar() as server:
        await _register(server=server, session=tab)
        await _hook(server=server, session=tab, kind="SessionStart", source="startup")
        await _hook(server=server, session=tab, kind="UserPromptSubmit", prompt="Find a file")
        await _export(server=server, session=tab, batch=_batch(
            _request(identifier="user-exporter-request"),
            _log(name="tool_result", tool_name="Write", tool_use_id="ignored-tool", success="true"),
            _log(name="managed_settings_resolved", **{"managed_settings.settings": '{"disableAllHooks":true}'}),
        ))
        await _hook(server=server, session=tab, kind="PostToolUseFailure", tool_name="Read", tool_use_id="tool-2",
                    tool_input={}, error="missing file")
        await _hook(server=server, session=tab, kind="Stop")
        _settle(home=factory_home)
    assert factory_home.rows(sql="SELECT session_id, source FROM factory_turn_records") == [(tab, "hook")]
    [(calls, failures)] = factory_home.rows(sql="SELECT tool_calls, tool_failures FROM factory_turn_rollups")
    assert (json.loads(calls), failures) == ({"Read": 1}, 1)
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_request_records") == [(0,)]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_events WHERE source='otel'") == [(0,)]
    assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_claude_managed_settings") == [(0,)]


async def test_agent_list_close_after_escape_keeps_the_hook_tool_count(sidecar, factory_home):
    async with sidecar() as server:
        await _register(server=server)
        await _hook(server=server, kind="SessionStart", source="startup")
        await _hook(server=server, kind="UserPromptSubmit", prompt="Read one file")
        await _hook(server=server, kind="PostToolUse", tool_name="Read", tool_use_id="hook-tool",
                    tool_input={}, tool_response="done")
        report = _log(name="tool_result", tool_name="Read", success="true")
        end = _turn_ended(project="project", session_id=SESSION, source="agent_view", index=1,
                          at=datetime.now(UTC), reason="interrupt")
        append_event(db_uri=factory_home.db_uri, event=end.model_copy(update={"harness_session_id": CONVERSATION}))
        await _export(server=server, batch=_batch(report))
    assert factory_home.rows(sql="SELECT source, interrupted FROM factory_turn_records") == [("agent_view", 1)]
    assert factory_home.rows(sql="SELECT source FROM factory_events WHERE kind='tool.used' ORDER BY seq") == [("hook",), ("otel",)]
    assert factory_home.rows(sql="SELECT json_extract(tool_calls, '$.Read') FROM factory_turn_rollups") == [(1,)]


async def test_tool_event_and_rollup_survive_export_replay_before_and_after_restart(sidecar, factory_home, monkeypatch):
    async with sidecar() as server:
        await _register(server=server)
        await _hook(server=server, kind="SessionStart", source="startup")
        await _hook(server=server, kind="UserPromptSubmit", prompt="Read one file")
        batch = _batch(
            _log(name="tool_result", tool_name="Read", tool_use_id="shared-id", success="true"),
            _request(identifier="shared-id"),
        )
        for _ in range(2):
            await _export(server=server, batch=batch)
        await _hook(server=server, kind="Stop")
    monkeypatch.setattr(capability_tokens, "_records", {})
    async with sidecar() as server:
        await _register(server=server)
        await _export(server=server, batch=batch)
        _settle(home=factory_home)
    assert factory_home.rows(sql="""
        SELECT kind, COUNT(*) FROM factory_events WHERE source='otel' GROUP BY kind ORDER BY kind
    """) == [("tool.used", 1), ("usage.request", 1)]
    [(calls,)] = factory_home.rows(sql="SELECT tool_calls FROM factory_turn_rollups")
    assert json.loads(calls) == {"Read": 1}


@pytest.mark.skipif(os.environ.get("FACTORY_OTLP_WALL_CLOCK") != "1", reason="waits for the real settlement deadline")
async def test_one_request_settles_within_forty_seconds_of_stop(sidecar, factory_home):
    """Measure externally visible latency using the real background writer, hook socket, TCP and SQLite."""
    fixture = json.loads(Path(__file__).with_name("claude_api_request.json").read_text())
    attrs = fixture["resourceLogs"][0]["scopeLogs"][0]["logRecords"][0]["attributes"]
    prompt_id = next(item["value"]["stringValue"] for item in attrs if item["key"] == "prompt.id")
    async with sidecar() as server:
        worker = asyncio.create_task(settle_pending_requests(db_uri=factory_home.db_uri))
        try:
            await _register(server=server)
            await _hook(server=server, kind="SessionStart", source="startup")
            await _hook(server=server, kind="UserPromptSubmit", prompt_id=prompt_id, prompt="Return OK")
            await _export(server=server, batch=fixture)
            query = "SELECT request_id, usd_list, price_source, turn_index FROM factory_request_records"
            assert factory_home.rows(sql=query) == []
            began = monotonic()
            async with asyncio.timeout(40):
                await _hook(server=server, kind="Stop", prompt_id=prompt_id)
                while not (rows := factory_home.rows(sql=query)):
                    await asyncio.sleep(0.05)
            elapsed = monotonic() - began
            assert rows == [("req_fixture_native", 27 * 3 + 3 * 15, "vendor_estimate", 1)]
            assert elapsed <= 40
            print(json.dumps({"stop_to_committed_request_seconds": round(elapsed, 3), "rows": len(rows),
                              "usd_list": rows[0][1], "price_source": rows[0][2]}))
        finally:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker


async def test_cache_writes_with_no_lifetime_and_pricing_follow_the_actual_launch(sidecar, factory_home):
    tab = "mindshub-tab"
    _launch(store=factory_home, project="project", session_id=tab, work_item_id=None,
            at=datetime.now(UTC), launch_mode="mindshub")
    async with sidecar() as server:
        await _register(server=server, session=tab)
        await _hook(server=server, session=tab, kind="SessionStart", source="startup")
        await _hook(server=server, session=tab, kind="UserPromptSubmit", prompt="Check the build")
        reported = _request(identifier="unsplit", cache_creation_tokens=19, **{"launch_mode": "own_login"})
        reported["attributes"] = [
            entry for entry in reported["attributes"] if entry["key"] not in ("cache_creation_5m_tokens", "cache_creation_1h_tokens")
        ]
        await _export(server=server, session=tab, batch=_batch(reported))
        await _hook(server=server, session=tab, kind="Stop")
        _settle(home=factory_home)
    [(price_source, provider, unsplit, short, long)] = factory_home.rows(sql="""
        SELECT price_source, provider, json_extract(tokens, '$.cache_write_unsplit'), json_extract(tokens, '$.cache_write_5m'),
               json_extract(tokens, '$.cache_write_1h') FROM factory_request_records WHERE request_id='unsplit'
    """)
    assert (unsplit, short, long) == (19, 0, 0)
    assert price_source != "vendor_estimate"
    assert provider is None


async def test_replay_reports_missed_extra_and_duplicate_requests(sidecar, factory_home):
    """Run with -s on the base and head. Both revisions expose the same preexisting measurement tables."""
    successes = [_request(identifier=f"call-{number}") for number in range(1, 5)]
    excluded = [
        _log(name=name, request_id=f"dropped-{name}", model="claude-sonnet-4-6")
        for name in ("user_prompt", "assistant_response", "api_request_body", "tool_decision")
    ]
    expected = {f"call-{number}" for number in range(1, 5)}
    async with sidecar() as server:
        await _register(server=server)
        await _hook(server=server, kind="SessionStart", source="startup")
        await _hook(server=server, kind="UserPromptSubmit", prompt="Inspect these files")
        responses = []
        for record in [*successes, *excluded, successes[0], successes[2]]:
            response = await server.api.post(LOGS, headers=_headers(), json=_batch(record))
            responses.append(response.status_code)
        await _hook(server=server, kind="Stop")
        _settle(home=factory_home)
    stored = [key for key, in factory_home.rows(sql="SELECT request_id FROM factory_request_records")]
    unique = set(stored)
    sequence = {
        "inputs": len(responses), "expected_unique_requests": len(expected), "rows": len(stored),
        "missed": sorted(expected - unique), "extra": sorted(unique - expected),
        "duplicate_rows": len(stored) - len(unique), "http_200": responses.count(200),
    }
    print(json.dumps(sequence, sort_keys=True))
    assert unique == expected and len(stored) == len(expected)
    assert responses == [200] * len(responses)
