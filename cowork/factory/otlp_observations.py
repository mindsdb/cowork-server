"""Project Claude Code and Codex OTLP log attributes before they reach storage or diagnostics."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Literal, get_args

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from cowork.common.claude_identifiers import identifier as _label, model_identifier
from cowork.factory.measurement_contracts import SQLITE_MAX, ProxyMiss
from cowork.factory.claude_tool_buckets import CLAUDE_BUILTIN_TOOLS
from cowork.factory.codex_hook_inputs import CodexUsage
from cowork.factory.contract import CODEX_CONVERSATION_ID_PATTERN, CodexEffort
from cowork.factory.measurement_rollups import tool_counter_name
from cowork.factory.starter_skills import FACTORY_PLUGIN_NAME

ObservationKind = Literal["api_request", "api_error", "tool_result", "managed_settings_resolved"]
#: Why managed settings stop the hooks that Cowork passes at launch (``hook_lock_cause``).
HookLockCause = Literal["all_hooks_off", "managed_hooks_only"]
Attribute = str | int | bool


class Observation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ObservationKind
    at: AwareDatetime
    prompt_id: str | None = None
    attributes: dict[str, JsonValue]
    # Separate ordering and completeness metadata from the settings visible to callers.
    settings_sequence: int | None = Field(default=None, exclude_if=lambda value: value is None)
    settings_truncated: bool = Field(default=False, exclude_if=lambda value: not value)
    fallback_request_id: str | None = Field(default=None, exclude_if=lambda value: value is None)

    # These are sidecar observations, outside the native telemetry and its replay identity.
    served_model: str | None = Field(default=None, exclude_if=lambda value: value is None)
    proxy_requested_model: str | None = Field(default=None, exclude_if=lambda value: value is None)
    proxy_miss: ProxyMiss | None = Field(default=None, exclude_if=lambda value: value is None)

    def replay_id(self, launch_seq: int) -> str:
        if self.fallback_request_id is not None:
            return self.fallback_request_id
        sequence = self.attributes.get("event.sequence")
        identity = [launch_seq, self.kind, self.at.isoformat(), sequence, self.prompt_id]
        if sequence is None:
            identity.append(self.attributes)
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), default=str).encode()
        return "otlp:" + hashlib.sha256(encoded).hexdigest()


_REQUEST_LABELS = ("request_id", "client_request_id", "agent_id", "parent_agent_id",
                   "workflow.run_id", "agent.name", "skill.name")
_TOKEN_COUNTS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens",
                 "cache_creation_5m_tokens", "cache_creation_1h_tokens")
_LOG_KEYS = frozenset({
    *_REQUEST_LABELS, *_TOKEN_COUNTS, "event.name", "event.timestamp", "prompt.id", "event.sequence",
    "model", "speed", "effort", "query_source", "duration_ms", "cost_usd", "cost_usd_micros", "status_code", "attempt",
    "managed_settings.settings", "managed_settings.settings_truncated", "managed_settings.trigger",
    "managed_settings.helper.state", "tool_name", "tool_use_id", "success", "mcp_server_scope",
})
#: The managed Claude Code setting under which Claude Code ignores the ask, allow and deny rules a launch passes with
#: ``--settings``, Cowork's ask before each ``git push`` included (``draft_pr_access.ask_rules_dropped``).
MANAGED_RULES_ONLY = "allowManagedPermissionRulesOnly"
MANAGED_HOOKS_ONLY = "allowManagedHooksOnly"
PLUGIN_ONLY_CUSTOMIZATION = "strictPluginOnlyCustomization"
_SETTINGS = ("disableSideloadFlags", "disableAllHooks", "allowManagedModsOnly", MANAGED_RULES_ONLY)
#: The settings kept whatever type Claude Code reported them with, since it reads some values that aren't Booleans as
#: the lock turned on (``hook_lock_cause``).
_HOOK_LOCKS = (MANAGED_HOOKS_ONLY, PLUGIN_ONLY_CUSTOMIZATION)
FACTORY_INLINE_PLUGIN = f"{FACTORY_PLUGIN_NAME}@inline"
#: The event's list of the managed sources its settings come from, kept beside them under this name.
MANAGED_SOURCES = "managed_settings.sources"
#: The source of the settings that an organization serves from claude.ai, which Claude Code takes only on the user's
#: own login. Every other source is on the computer and binds each launch there.
CLAUDE_AI_SOURCE = "remote"
_BUILTIN_AGENTS = frozenset({
    "Explore", "Plan", "general-purpose", "claude", "statusline-setup", "claude-code-guide", "web-fetch",
})
_VERSION = re.compile(r"(\d{1,5})\.(\d{1,5})\.(\d{1,5})(?:[-+].*)?", re.ASCII)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_USD = Decimal(SQLITE_MAX) / 1_000_000
_KINDS = frozenset(get_args(ObservationKind))


def _objects(value: object) -> Iterator[dict]:
    if isinstance(value, list):
        yield from (item for item in value if isinstance(item, dict))


def _values(container: dict, *, allowed: frozenset[str]) -> dict:
    values = {}
    for pair in _objects(container.get("attributes")):
        key, value = pair.get("key"), pair.get("value")
        if not isinstance(key, str) or key not in allowed or not isinstance(value, dict) or len(value) != 1:
            continue
        wire_type, scalar = next(iter(value.items()))
        if wire_type == "stringValue" and isinstance(scalar, str):
            values[key] = scalar
        elif wire_type == "intValue" and (number := _count(scalar)) is not None:
            values[key] = number
        elif wire_type == "boolValue" and type(scalar) is bool:
            values[key] = scalar
        elif wire_type == "doubleValue" and type(scalar) in (int, float):
            values[key] = scalar
    return values


def _count(value: object, *, maximum: int = SQLITE_MAX) -> int | None:
    # OTLP encodes int64 as a decimal string. Claude also uses string attributes.
    if isinstance(value, str) and len(value) <= 20 and value.isascii() and value.isdecimal():
        value = int(value)
    return value if type(value) is int and 0 <= value <= maximum else None


def _at(record: dict, values: dict) -> datetime | None:
    nanos = _count(record.get("timeUnixNano"), maximum=2**64 - 1)
    if nanos:
        return _EPOCH + timedelta(microseconds=nanos // 1000)
    stamp = values.get("event.timestamp")
    if isinstance(stamp, str) and len(stamp) <= 64:
        try:
            date = datetime.fromisoformat(stamp)
            if date.tzinfo is not None:
                return date.astimezone(UTC)
        except (OverflowError, ValueError):
            pass
    nanos = _count(record.get("observedTimeUnixNano"), maximum=2**64 - 1)
    return _EPOCH + timedelta(microseconds=nanos // 1000) if nanos else None


def _query_source(values: dict, *, legacy: bool) -> str:
    source = values.get("query_source")
    if source in ("repl_main_thread", "sdk"):
        return "main"
    if source == "compact":
        return "compaction"
    if _label(values.get("agent_id")) or (
        legacy and isinstance(source, str) and source
        and (source.startswith("agent:") or values.get("agent.name") == source)
    ):
        return "subagent"
    return "other"


def _money(value: object) -> str | None:
    if type(value) not in (str, float, int) or (isinstance(value, str) and len(value) > 64):
        return None
    try:
        cost = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not cost.is_finite():
        return None
    if cost.is_zero():
        return "0"
    # The native cost is a double. Keep its subnormal range, while excluding
    # arbitrary string exponents before price_request performs decimal arithmetic.
    if cost.adjusted() >= -324 and 0 < cost <= _MAX_USD:
        return str(cost)
    return None


def _request(kind: ObservationKind, values: dict, *, legacy: bool) -> dict[str, Attribute] | None:
    model = model_identifier(values.get("model"))
    if model is None:
        return None
    attrs: dict[str, Attribute] = {
        key: label for key in _REQUEST_LABELS if (label := _label(values.get(key))) is not None
    }
    attrs["model"] = model
    attrs["query_source"] = _query_source(values, legacy=legacy)
    agent_name = attrs.get("agent.name")
    if agent_name and agent_name == values.get("query_source") and agent_name not in _BUILTIN_AGENTS:
        # With tool details enabled the CLI can repeat a private query source as the agent name.
        # The SubagentStart hook supplies its actual type when the export has a matching agent ID.
        attrs["agent.name"] = "custom"
    if values.get("speed") in ("normal", "fast"):
        attrs["speed"] = values["speed"]
    if values.get("effort") in ("low", "medium", "high", "xhigh", "max"):
        attrs["effort"] = values["effort"]
    counts = _TOKEN_COUNTS if kind == "api_request" else ("status_code", "attempt")
    for key in ("duration_ms", *counts):
        count = _count(values.get(key))
        if count is not None and (key != "attempt" or count > 0):
            attrs[key] = count
    if kind == "api_request":
        if (cost := _money(values.get("cost_usd"))) is not None:
            attrs["cost_usd"] = cost
        elif (micros := _count(values.get("cost_usd_micros"))) is not None:
            attrs["cost_usd_micros"] = micros
        # An API response may report a total but neither cache lifetime, even on a new CLI.
        total = _count(values.get("cache_creation_tokens")) or 0
        split = sum(_count(values.get(key)) or 0 for key in ("cache_creation_5m_tokens", "cache_creation_1h_tokens"))
        if any(key in attrs for key in ("cache_creation_tokens", "cache_creation_5m_tokens", "cache_creation_1h_tokens")):
            attrs["cache_write_unsplit"] = max(0, total - split)
    return attrs


def _lock_value(*, value: JsonValue) -> JsonValue:
    """What a hook lock's rule reads of ``value``: a scalar as it is, the strings of a list, and only that an object is
    one. The rest is the organization's own text, which nothing reads, and a deep nesting fails the whole export."""
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return {} if isinstance(value, dict) else value


def hook_lock_cause(*, settings: dict[str, JsonValue]) -> HookLockCause | None:
    """Why managed ``settings`` keep Claude Code from running the hooks a launch passes with ``--settings``; None when
    they don't.

    Claude Code takes only ``true`` for ``disableAllHooks``. It reads a value of the wrong type on the other two keys
    as the lock turned on: any ``allowManagedHooksOnly`` but ``false`` and the string ``"false"``, and any
    ``strictPluginOnlyCustomization`` but ``false`` and a list, which locks only the kinds it names. Desktop main
    reads the managed settings it finds itself by the same rule."""
    if settings.get("disableAllHooks") is True:
        return "all_hooks_off"
    managed_only = settings.get(MANAGED_HOOKS_ONLY)
    plugin_only = settings.get(PLUGIN_ONLY_CUSTOMIZATION)
    locked = managed_only is not None and managed_only is not False and managed_only != "false"
    if isinstance(plugin_only, list):
        locked = locked or "hooks" in plugin_only
    else:
        locked = locked or (plugin_only is not None and plugin_only is not False)
    return "managed_hooks_only" if locked else None


def _managed_sources(*, record: dict) -> list[str] | None:
    """The managed sources the event lists, highest priority first; None when it has no list Cowork can read."""
    for pair in _objects(record.get("attributes")):
        if pair.get("key") != MANAGED_SOURCES:
            continue
        value = pair.get("value")
        array = value.get("arrayValue") if isinstance(value, dict) else None
        entries = array.get("values", []) if isinstance(array, dict) else None
        if not isinstance(entries, list):
            return None
        names = [name for entry in _objects(entries) if (name := _label(entry.get("stringValue"))) is not None]
        return names if len(names) == len(entries) else None
    return None


def _no_managed_settings(*, values: dict, sources: list[str] | None) -> bool:
    """Whether the event says that the session runs under no managed settings: Claude Code then lists no source and
    leaves the settings out. A refused start and a failed policy helper leave them out too, and say nothing of what
    the next launch runs under."""
    return (sources == [] and values.get("managed_settings.trigger") in ("startup", "change")
            and values.get("managed_settings.helper.state", "none") in ("none", "ok"))


def _managed_settings(*, record: dict, values: dict) -> dict[str, JsonValue] | None:
    raw = values.get("managed_settings.settings")
    sources = _managed_sources(record=record)
    if raw is None and _no_managed_settings(values=values, sources=sources):
        return {}
    if not isinstance(raw, str):
        return None
    try:
        settings = json.loads(raw)
    except (ValueError, RecursionError):
        # Claude truncates this attribute at 8 KB. Never return the undecoded string.
        return None
    if not isinstance(settings, dict):
        return None
    attrs: dict[str, JsonValue] = {key: settings[key] for key in _SETTINGS if type(settings.get(key)) is bool}
    attrs.update({key: _lock_value(value=settings[key]) for key in _HOOK_LOCKS if settings.get(key) is not None})
    plugins = settings.get("enabledPlugins")
    if isinstance(plugins, dict) and type(plugins.get(FACTORY_INLINE_PLUGIN)) is bool:
        attrs[FACTORY_INLINE_PLUGIN] = plugins[FACTORY_INLINE_PLUGIN]
    if sources:
        attrs[MANAGED_SOURCES] = sources
    return attrs


def _observation(record: dict, *, legacy: bool, launch_seq: int | None) -> Observation | None:
    values = _values(record, allowed=_LOG_KEYS)
    event_name = record.get("eventName")
    name = values.get("event.name", event_name)
    if not isinstance(name, str):
        return None
    kind = name.removeprefix("claude_code.")
    if kind not in _KINDS or event_name not in (None, "", kind, f"claude_code.{kind}"):
        return None
    if (at := _at(record, values)) is None:
        return None
    prompt_id = _label(values.get("prompt.id"))
    if kind == "managed_settings_resolved":
        truncated = values.get("managed_settings.settings_truncated") is True
        attrs = {} if truncated else _managed_settings(record=record, values=values)
        if attrs is None:
            return None
        return Observation(kind=kind, at=at, attributes=attrs, settings_truncated=truncated,
                           settings_sequence=_count(values.get("event.sequence")))
    if kind == "tool_result":
        tool = _label(values.get("tool_name"))
        success = values.get("success")
        if tool is None or (type(success) is not bool and success not in ("true", "false")):
            return None
        if tool == "mcp_tool" or _label(values.get("mcp_server_scope")) or tool_counter_name(tool) == "mcp":
            tool = "mcp"
        elif tool not in CLAUDE_BUILTIN_TOOLS:
            tool = "other"
        attrs = {"tool_name": tool, "success": success is True or success == "true"}
        if tool_id := _label(values.get("tool_use_id")):
            attrs["tool_use_id"] = tool_id
    else:
        attrs = _request(kind, values, legacy=legacy)
        if attrs is None:
            return None
    if (sequence := _count(values.get("event.sequence"))) is not None:
        attrs["event.sequence"] = sequence
    observation = Observation(kind=kind, at=at, prompt_id=prompt_id, attributes=attrs)
    if (launch_seq is not None and kind in {"api_request", "api_error"}
            and sequence is None and not attrs.get("request_id") and not attrs.get("client_request_id")):
        # The first receiver hashed its whole projection for these ID-less exports. Recreate
        # that digest in memory, before a replay can charge a new ID for the same request.
        original = attrs.copy()
        if not isinstance(values.get("query_source"), str) or not values["query_source"]:
            original.pop("query_source")
        if agent_name := _label(values.get("agent.name")):
            original["agent.name"] = agent_name
        if original != attrs:
            fallback = observation.model_copy(update={"attributes": original}).replay_id(launch_seq)
            observation = observation.model_copy(update={"fallback_request_id": fallback})
    return observation


def _log_records(payload: dict) -> Iterator[tuple[dict, dict]]:
    """Each OTLP log record of an export, with the resource group it came in."""
    for group in _objects(payload.get("resourceLogs")):
        for scope in _objects(group.get("scopeLogs")):
            for record in _objects(scope.get("logRecords")):
                yield group, record


def _legacy(group: dict) -> bool:
    """Whether the group's ``service.version`` names a Claude Code before 2.1.310."""
    resource = group.get("resource")
    resource_fields = _values(resource, allowed=frozenset({"service.version"})) if isinstance(resource, dict) else {}
    version = resource_fields.get("service.version")
    match = _VERSION.fullmatch(version) if isinstance(version, str) else None
    return match is not None and tuple(map(int, match.groups())) < (2, 1, 310)


def decode_logs(*, payload: dict, launch_seq: int | None = None) -> list[Observation]:
    observations = []
    # Read each group's version once, however many records it carries.
    versioned: dict | None = None
    legacy = False
    for group, record in _log_records(payload):
        if group is not versioned:
            versioned, legacy = group, _legacy(group)
        if observation := _observation(record, legacy=legacy, launch_seq=launch_seq):
            observations.append(observation)
    return observations


_CODEX_COUNTS = {
    "input_token_count": "input_tokens", "output_token_count": "output_tokens",
    "cached_token_count": "cached_input_tokens", "cache_write_token_count": "cache_write_input_tokens",
    "reasoning_token_count": "reasoning_output_tokens",
}
_CODEX_KEYS = frozenset({
    "event.name", "event.timestamp", "event.kind", "conversation.id", "reasoning_effort", "model_reasoning_effort",
    "model", "service_tier", "turn.id", "usage.estimated_usd", "speed", *_CODEX_COUNTS,
})


class CodexObservation(BaseModel):
    """Only these native fields may cross the Codex measurement receiver."""

    model_config = ConfigDict(frozen=True)
    source: Literal["start", "completion", "vendor"]
    thread: str
    at: AwareDatetime | None
    stamp: str
    turn_id: str | None = None
    model: str | None = None
    effort: CodexEffort | None = None
    speed: Literal["normal", "fast"] | None = None
    usage: CodexUsage | None = None
    micro_usd: int | None = None


def decode_codex_logs(payload: dict) -> Iterator[CodexObservation]:
    for _, record in _log_records(payload):
        fields = _values(record, allowed=_CODEX_KEYS)
        thread = fields.get("conversation.id")
        if not isinstance(thread, str) or not re.fullmatch(CODEX_CONVERSATION_ID_PATTERN, thread):
            continue
        at = _at(record, fields)
        # Native nanoseconds distinguish identical-count requests in one microsecond.
        ns = _count(record.get("timeUnixNano"), maximum=2**64 - 1)
        observed_ns = _count(record.get("observedTimeUnixNano"), maximum=2**64 - 1)
        stamp = str(ns or observed_ns or (at.isoformat() if at else ""))
        base = dict(thread=thread, at=at, stamp=stamp)
        outer_name = record.get("eventName")
        name = fields.get("event.name", outer_name)
        # Codex 0.177.4 puts its Rust tracing callsite in eventName and the semantic name in event.name.
        if outer_name not in (None, "", name) and not (
            isinstance(outer_name, str) and re.fullmatch(r"event [\w./-]+\.rs:[0-9]+", outer_name)
        ):
            continue
        if name == "codex.conversation_starts":
            effort = fields.get("reasoning_effort")
            yield CodexObservation(**base, source="start", effort=effort if effort in get_args(CodexEffort) else None)
        elif at is not None and name == "codex.sse_event" and fields.get("event.kind") == "response.completed":
            values = {field: _count(fields[key]) for key, field in _CODEX_COUNTS.items() if key in fields}
            if "input_tokens" not in values or "output_tokens" not in values or None in values.values():
                continue
            try:
                usage = CodexUsage(**values)
                usage.tokens()
            except ValueError:
                continue
            effort = fields.get("model_reasoning_effort")
            tier = fields.get("service_tier")
            speed = "normal" if tier in (None, "default", "standard") else "fast" if tier == "priority" else None
            yield CodexObservation(**base, source="completion", usage=usage, model=model_identifier(fields.get("model")),
                                   effort=effort if effort in get_args(CodexEffort) else None, speed=speed)
        elif at is not None and name == "codex.turn_cost":
            cost = _money(fields.get("usage.estimated_usd"))
            turn = _label(fields.get("turn.id"))
            if cost is not None and turn:
                micros = int((Decimal(cost) * 1_000_000).to_integral_value(rounding=ROUND_HALF_UP))
                speed = fields.get("speed")
                yield CodexObservation(**base, source="vendor", turn_id=turn, micro_usd=micros,
                                       speed=speed if speed in ("normal", "fast") else None)
