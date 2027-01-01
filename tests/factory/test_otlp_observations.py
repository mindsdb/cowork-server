import json
from datetime import UTC, datetime

import pytest

from cowork.factory.otlp_observations import (
    Observation,
    decode_codex_logs,
    decode_logs,
)


def _attributes(values: dict) -> list[dict]:
    attrs = []
    for key, value in values.items():
        if type(value) is bool:
            wire = {"boolValue": value}
        elif type(value) is int:
            wire = {"intValue": str(value)}
        elif type(value) is float:
            wire = {"doubleValue": value}
        else:
            wire = {"stringValue": value}
        attrs.append({"key": key, "value": wire})
    return attrs


def _record(kind: str, **fields) -> dict:
    return {
        "timeUnixNano": "1704067200123456789",
        "attributes": _attributes({"event.name": kind, **fields}),
        "body": {"stringValue": "never-store-this"},
    }


def _group(*records: dict, version: str = "2.1.310") -> dict:
    return {
        "resource": {"attributes": _attributes({"service.version": version, "user.email": "never-store-this"})},
        "scopeLogs": [{"logRecords": list(records)}],
    }


def test_request_preserves_measurement_fields_through_native_otlp_nesting():
    request = _record("api_request", **{
        "event.sequence": 8, "prompt.id": "prompt-1", "model": "claude-opus-4-7", "effort": "high",
        "speed": "fast", "request_id": "req_123", "client_request_id": "client-123", "duration_ms": "120",
        "input_tokens": 20, "output_tokens": 12, "cache_read_tokens": 5, "cache_creation_tokens": 7,
        "cache_creation_5m_tokens": 4, "cache_creation_1h_tokens": 3, "cost_usd": 0.01235,
        "query_source": "agent:custom:never-store-this", "agent_id": "a123", "parent_agent_id": "a124",
        "agent.name": "custom", "skill.name": "review", "workflow.run_id": "wf_125",
        "session.id": "never-store-this", "error.message": "never-store-this",
    })
    result, = decode_logs(payload={"resourceLogs": [_group(request)]})
    assert result.kind == "api_request"
    assert result.prompt_id == "prompt-1"
    assert result.at == datetime(2024, 1, 1, 0, 0, 0, 123456, tzinfo=UTC)
    assert result.attributes == {
        "event.sequence": 8, "model": "claude-opus-4-7", "effort": "high", "speed": "fast",
        "request_id": "req_123", "client_request_id": "client-123", "duration_ms": 120, "input_tokens": 20,
        "output_tokens": 12, "cache_read_tokens": 5, "cache_creation_tokens": 7, "cache_creation_5m_tokens": 4,
        "cache_creation_1h_tokens": 3, "cache_write_unsplit": 0, "cost_usd": "0.01235", "query_source": "subagent",
        "agent_id": "a123", "parent_agent_id": "a124", "agent.name": "custom", "skill.name": "review",
        "workflow.run_id": "wf_125",
    }
    assert "never-store-this" not in result.model_dump_json()


@pytest.mark.parametrize(("version", "splits", "unsplit"), [
    ("2.1.299", {}, 12),
    ("2.1.300", {"cache_creation_5m_tokens": 0, "cache_creation_1h_tokens": 0}, 12),
    ("2.1.310", {"cache_creation_5m_tokens": 8, "cache_creation_1h_tokens": 1}, 3),
])
def test_unclassified_cache_writes_remain_in_the_unsplit_lane(version, splits, unsplit):
    record = _record("api_request", model="claude", cache_creation_tokens=12, **splits)
    observed, = decode_logs(payload={"resourceLogs": [_group(record, version=version)]})
    assert observed.attributes["cache_write_unsplit"] == unsplit
    assert "effort" not in observed.attributes


@pytest.mark.parametrize(("version", "source", "agent", "expected"), [
    ("2.1.299", "agent:custom:helper", {}, "subagent"),
    ("2.1.309", "Explore", {"agent.name": "Explore"}, "subagent"),
    ("2.1.310", "agent:custom:helper", {}, "other"),
    ("2.1.310", "arbitrary-name", {"agent_id": "a123"}, "subagent"),
    ("2.1.310", "compact", {"agent_id": "a123"}, "compaction"),
    ("2.1.310", "sdk", {}, "main"),
    ("2.1.310", "repl_main_thread", {}, "main"),
])
def test_query_source_uses_the_first_matching_category(version, source, agent, expected):
    record = _record("api_request", model="claude", query_source=source, **agent)
    observed, = decode_logs(payload={"resourceLogs": [_group(record, version=version)]})
    assert observed.attributes["query_source"] == expected


def test_each_record_reads_the_version_of_its_own_resource_group():
    record = _record("api_request", model="claude", query_source="agent:custom:helper")
    older, newer, older_again = decode_logs(payload={"resourceLogs": [
        _group(record, version="2.1.299"), _group(record, version="2.1.310"), _group(record, version="2.1.309"),
    ]})
    assert [observed.attributes["query_source"] for observed in (older, newer, older_again)] == [
        "subagent", "other", "subagent",
    ]


def test_codex_conversation_start_reads_the_first_valid_start_in_any_group():
    conversation = "0199a2b4-7c1d-7e2f-8a3b-4c5d6e7f8091"
    starts = {"resourceLogs": [
        _group(_record("codex.conversation_starts", **{"conversation.id": "not-a-conversation-id"})),
        _group(_record("codex.api_request", **{"conversation.id": conversation}),
               _record("codex.conversation_starts", **{"conversation.id": conversation})),
    ]}
    assert [row.thread for row in decode_codex_logs(starts)] == [conversation]
    assert list(decode_codex_logs({"resourceLogs": starts["resourceLogs"][:1]})) == []
    assert list(decode_codex_logs({"resourceLogs": "not-a-list"})) == []


@pytest.mark.parametrize("version", ["2.1.309", "2.1.310"])
def test_source_fallback_and_names_that_repeat_a_query_source(version):
    records = _group(
        _record("api_request", model="claude"),
        _record("api_request", model="claude", agent_id="a1"),
        _record("api_request", model="claude", agent_id="a1", query_source="private-agent",
                **{"agent.name": "private-agent"}),
        _record("api_request", model="claude", agent_id="a2", query_source="Explore", **{"agent.name": "Explore"}),
        version=version,
    )
    main, unnamed, custom, explore = decode_logs(payload={"resourceLogs": [records]})
    assert main.attributes["query_source"] == "other"
    assert unnamed.attributes["query_source"] == "subagent"
    assert custom.attributes["query_source"] == "subagent" and custom.attributes["agent.name"] == "custom"
    assert "private-agent" not in custom.model_dump_json()
    assert explore.attributes["agent.name"] == "Explore"


def test_buffered_requests_from_older_decoders_get_a_query_source(factory_home, factory_work_item_project):
    from cowork.factory.lineage import run_factory_migrations
    from cowork.factory.measurement_writer import flush_due_requests
    from cowork.factory.otlp_store import ingest_logs
    from tests.factory.test_measurement_timing import when
    from tests.factory.test_otlp_store import boundary, launch

    run_factory_migrations(db_uri=factory_home.db_uri)
    tab = launch(factory_home, factory_work_item_project)
    old_requests = [
        Observation(kind="api_request", prompt_id="one", at=when(2),
                    attributes={"request_id": request_id, "model": "claude", **labels})
        for request_id, labels in (("agent", {"agent_id": "child"}), ("main", {}))
    ]
    ingest_logs(capability=tab, observations=old_requests)
    payloads = factory_home.rows(sql="SELECT observation FROM factory_pending_claude_observations")
    assert len(payloads) == 2 and all("query_source" not in payload for (payload,) in payloads)
    boundary(factory_home, tab, 1, 1, open_turn=True, prompt="one")
    boundary(factory_home, tab, 3, 1, open_turn=False, prompt="one")
    flush_due_requests(db_uri=factory_home.db_uri, now=when(40))
    assert factory_home.rows(sql="SELECT request_id, query_source FROM factory_request_records ORDER BY request_id") == [
        ("agent", "subagent"), ("main", "other"),
    ]


def test_error_before_http_response_and_tool_events_keep_only_their_fields():
    failed = _record("api_error", model="claude", attempt=2, client_request_id="c2", error="never-store-this",
                     input_tokens=123, cost_usd=10.0)
    tool = _record("tool_result", tool_name="mcp__never-store-this__call", tool_use_id="t2", success="false",
                   tool_input="never-store-this", tool_parameters="never-store-this", model="never-store-this")
    records = [_record(name) for name in ("user_prompt", "assistant_response", "api_request_body", "codex.tool_result")]
    error, call = decode_logs(payload={"resourceLogs": [_group(failed, *records), _group(tool)]})
    assert error.attributes == {"model": "claude", "query_source": "other", "client_request_id": "c2", "attempt": 2}
    assert call.attributes == {"tool_name": "mcp", "tool_use_id": "t2", "success": False}


@pytest.mark.parametrize(("tool", "extra", "expected"), [
    ("Bash", {}, "Bash"),
    ("Read", {}, "Read"),
    ("PowerShell", {}, "PowerShell"),
    ("Workflow", {}, "Workflow"),
    ("user-private-tool-name", {}, "other"),
    ("ReadSuffix", {}, "other"),
    ("mcp_tool", {}, "mcp"),
    ("mcp__private__action", {}, "mcp"),
    ("mcp.private.action", {}, "mcp"),
    ("read-local-issues", {"mcp_server_scope": "user"}, "mcp"),
])
def test_tools_keep_native_names_and_collapse_mcp(tool, extra, expected):
    record = _record("tool_result", tool_name=tool, success=True, **extra)
    call, = decode_logs(payload={"resourceLogs": [_group(record)]})
    assert call.attributes == {"tool_name": expected, "success": True}


def test_private_tool_name_never_reaches_pending_events_or_rollups(factory_home, factory_work_item_project):
    from cowork.factory.lineage import run_factory_migrations
    from cowork.factory.otlp_store import ingest_logs
    from tests.factory.test_otlp_store import boundary, launch

    run_factory_migrations(db_uri=factory_home.db_uri)
    tab = launch(factory_home, factory_work_item_project)
    private = "customer-private-tool"
    record = _record("tool_result", tool_name=private, success=True, tool_use_id="call1", **{"prompt.id": "one"})
    observations = decode_logs(payload={"resourceLogs": [_group(record)]})
    ingest_logs(capability=tab, observations=observations)
    # Each JSON column is decoded the same way on either database, and the
    # private name is looked for in its JSON text.
    [(pending,)] = factory_home.rows(sql="SELECT observation FROM factory_pending_claude_observations")
    pending = factory_home.stored_json(pending)
    assert private not in json.dumps(pending)
    assert pending["attributes"]["tool_name"] == "other"

    boundary(factory_home, tab, 1, 1, open_turn=True, prompt="one")
    [(event,)] = factory_home.rows(sql="SELECT data FROM factory_events WHERE kind='tool.used' AND source='otel'")
    event = factory_home.stored_json(event)
    assert private not in json.dumps(event)
    assert event["tool_name"] == "other"
    [(counts,)] = factory_home.rows(sql="SELECT tool_calls FROM factory_turn_rollups")
    assert factory_home.stored_json(counts) == {"other": 1}


def test_managed_settings_store_only_the_selected_flags_and_plugin():
    settings = {
        "disableSideloadFlags": False, "allowManagedHooksOnly": True, "disableAllHooks": True,
        "allowManagedModsOnly": False, "allowManagedPermissionRulesOnly": True, "strictPluginOnlyCustomization": True,
        "enabledPlugins": {"cowork-factory@inline": False, "never-store-this": True},
        "env": {"never-store-this": "never-store-this"}, "hooks": {"never-store-this": True},
    }
    record = _record("managed_settings_resolved", **{
        "managed_settings.settings": json.dumps(settings), "managed_settings.resolved_sha256": "never-store-this",
        "prompt.id": "never-store-this", "event.sequence": 1,
    })
    observed, = decode_logs(payload={"resourceLogs": [_group(record)]})
    assert observed.attributes == {
        "disableSideloadFlags": False, "allowManagedHooksOnly": True, "disableAllHooks": True,
        "allowManagedModsOnly": False, "allowManagedPermissionRulesOnly": True, "strictPluginOnlyCustomization": True,
        "cowork-factory@inline": False,
    }
    assert observed.prompt_id is None
    assert observed.settings_sequence == 1
    assert "never-store-this" not in observed.model_dump_json()


def _nested(depth: int) -> list:
    value = []
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize(("value", "kept"), [
    *((value, value) for value in (True, False, "true", "false", "", 0, 1.5, [], ["skills", "hooks"], {})),
    # No rule reads what an object or a nested list holds, so none of that text is stored.
    ({"hooks": "never-store-this"}, {}), (["hooks", ["never-store-this"], {"never-store-this": 1}, 2, None], ["hooks"]),
    (_nested(300), []), ({"deep": _nested(300)}, {}),
])
def test_the_two_hook_locks_keep_what_the_lock_rule_reads_of_any_value(value, kept):
    """Claude Code reads some values that aren't Booleans as the lock turned on, so the report keeps them."""
    tool = _record("tool_result", tool_name="Bash", success=True)
    for name in ("allowManagedHooksOnly", "strictPluginOnlyCustomization"):
        settings = _record("managed_settings_resolved", **{
            "managed_settings.settings": json.dumps({name: value, "disableAllHooks": "true"}), "event.sequence": 1,
        })
        observed, sibling = decode_logs(payload={"resourceLogs": [_group(settings, tool)]})
        # A Boolean switch of another type stays unknown, as Claude Code drops it.
        assert observed.attributes == {name: kept}
        assert type(observed.attributes[name]) is type(kept)
        assert sibling.kind == "tool_result"


def test_an_absent_or_null_hook_lock_stays_absent():
    observed, = decode_logs(payload={"resourceLogs": [_group(_record("managed_settings_resolved", **{
        "managed_settings.settings": json.dumps({"allowManagedHooksOnly": None}), "event.sequence": 1,
    }))]})
    assert observed.attributes == {}


def test_invalid_records_preserve_valid_siblings_and_never_use_log_bodies():
    malformed_settings = _record("managed_settings_resolved", **{"managed_settings.settings": '{"disableAllHooks":'})
    missing_time = _record("api_request", **{"event.timestamp": "never-store-this"})
    missing_time.pop("timeUnixNano")
    malformed_data = _record("api_error", model="claude", attempt=True, duration_ms=-1)
    malformed_data["attributes"].extend([
        {"key": "request_id", "value": {"arrayValue": {"values": [{"stringValue": "never-store-this"}]}}},
        {"key": "agent_id", "value": {"intValue": "never-store-this"}},
        {"key": "skill.name", "value": {"intValue": "1", "stringValue": "never-store-this"}},
        {"key": "effort", "value": {"stringValue": "never-store-this"}},
    ])
    observed, = decode_logs(payload={"resourceLogs": [
        None, {"scopeLogs": {}}, _group(malformed_settings, missing_time, {"body": {"stringValue": "api_request"}}),
        _group(malformed_data),
    ]})
    assert observed.attributes == {"model": "claude", "query_source": "other"}


def test_event_timestamp_fallback_with_explicit_timezone():
    record = _record("api_request", **{"event.timestamp": "2026-12-05T12:03:04-08:00", "model": "claude"})
    record.pop("timeUnixNano")
    observed, = decode_logs(payload={"resourceLogs": [_group(record)]})
    assert observed.at == datetime(2026, 12, 5, 20, 3, 4, tzinfo=UTC)


def test_named_log_record_supported_and_conflicting_event_name_dropped():
    named = {"timeUnixNano": "1000000000", "eventName": "claude_code.api_error",
             "attributes": _attributes({"model": "claude", "status_code": 500, "attempt": 1})}
    conflict = {**_record("api_request", model="claude"), "eventName": "claude_code.api_request_body"}
    error, = decode_logs(payload={"resourceLogs": [_group(named, conflict)]})
    assert error.kind == "api_error"
    assert error.attributes == {"model": "claude", "query_source": "other", "status_code": 500, "attempt": 1}


@pytest.mark.parametrize("kind", ["api_request", "api_error"])
def test_missing_or_malformed_model_drops_only_its_record(kind):
    batch = _group(
        _record(kind, request_id="missing"),
        _record(kind, model=""),
        _record(kind, model="not a model id"),
        _record(kind, model="claude\nforged line"),
        _record(kind, model="!!!"),
        _record(kind, model=True),
        _record(kind, model="claude-sonnet-4-5-20250929"),
    )
    observed, = decode_logs(payload={"resourceLogs": [batch]})
    assert observed.attributes == {"model": "claude-sonnet-4-5-20250929", "query_source": "other"}


@pytest.mark.parametrize(("cost", "expected"), [
    ({"cost_usd_micros": 126}, {"cost_usd_micros": 126}),
    ({"cost_usd": 0.000126, "cost_usd_micros": 126}, {"cost_usd": "0.000126"}),
    ({"cost_usd": "NaN", "cost_usd_micros": 0}, {"cost_usd_micros": 0}),
    ({"cost_usd_micros": 9223372036854775807}, {"cost_usd_micros": 9223372036854775807}),
    ({"cost_usd_micros": -1}, {}),
    ({"cost_usd_micros": 9223372036854775808}, {}),
    ({"cost_usd": "sNaN"}, {}),
    ({"cost_usd": "Infinity"}, {}),
    ({"cost_usd": "1e99999999999999999999999999"}, {}),
    ({"cost_usd": "1e-999999999"}, {}),
    ({"cost_usd": "0e999999999"}, {"cost_usd": "0"}),
    ({"cost_usd": "9223372036854.775807"}, {"cost_usd": "9223372036854.775807"}),
    ({"cost_usd": "9223372036854.775808"}, {}),
])
def test_only_the_first_valid_native_estimate_survives_within_storage_bounds(cost, expected):
    request = _record("api_request", model="claude", **cost)
    observed, = decode_logs(payload={"resourceLogs": [_group(request)]})
    assert observed.attributes == {"model": "claude", "query_source": "other", **expected}


def test_event_fields_do_not_cross_event_kinds():
    request = _record("api_request", model="claude", status_code=503, attempt=2, success=True,
                      tool_name="never-store-this", **{"managed_settings.settings": "never-store-this"})
    error = _record("api_error", model="claude", cost_usd_micros=100, cost_usd=0.0001, output_tokens=8,
                    **{"workspace.host_paths": "never-store-this"})
    tool = _record("tool_result", tool_name="Bash", success=True, query_source="never-store-this",
                   request_id="never-store-this", agent_id="never-store-this", cost_usd_micros=42)
    success, failed, call = decode_logs(payload={"resourceLogs": [_group(request, error, tool)]})
    assert success.attributes == failed.attributes == {"model": "claude", "query_source": "other"}
    assert call.attributes == {"tool_name": "Bash", "success": True}
