"""Map filtered Claude Code measurements to the existing Factory event and pricing writers."""

import json
from datetime import datetime, timedelta
from decimal import Decimal

from pydantic import ValidationError
from sqlmodel import Session, col, select

from cowork.capability_tokens import CapabilityRecord
from cowork.factory import measurement_timing as timing
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import ToolUsed, ToolUsedData
from cowork.factory.measurement_contracts import RequestInput
from cowork.factory.measurement_writer import record_request_in_transaction
from cowork.factory.models import ClaudeToolReceipt, FactoryEventRow
from cowork.factory.otlp_observations import Observation


def _agent_type(*, session: Session, capability: CapabilityRecord, observation: Observation,
                harness_session_id: str | None, through_seq: int) -> str | None:
    name = observation.attributes.get("agent.name")
    agent_id = observation.attributes.get("agent_id")
    if name != "custom" or not agent_id:
        return name
    # Resumes can reuse an agent ID. A hook from another launch or conversation
    # cannot identify this request's custom agent.
    return session.exec(select(col(FactoryEventRow.data)["agent_type"].as_string()).where(
        FactoryEventRow.session_id == capability.session_id,
        FactoryEventRow.harness_session_id == harness_session_id,
        col(FactoryEventRow.seq).between(capability.scope.launch_seq + 1, through_seq),
        FactoryEventRow.source == "hook", FactoryEventRow.kind == "subagent.started",
        col(FactoryEventRow.data)["agent_id"].as_string() == agent_id,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first() or name


def _tool(*, session: Session, capability: CapabilityRecord, observation: Observation,
          turn_index: int, harness_session_id: str | None, now: datetime) -> None:
    scope = capability.scope
    attrs = observation.attributes
    tool_id = attrs.get("tool_use_id")
    fallback = None if tool_id else observation.replay_id(scope.launch_seq)
    # Keep the original identity so exports received before an upgrade still deduplicate.
    key = "tool_result:" + json.dumps([scope.launch_seq, tool_id, fallback], separators=(",", ":"))
    if session.get(ClaudeToolReceipt, (capability.session_id, key)) is not None:
        return
    event = ToolUsed(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
        session_id=capability.session_id, harness=scope.harness, harness_session_id=harness_session_id,
        source="otel", prompt_id=observation.prompt_id, at=observation.at,
        data=ToolUsedData(tool_name=attrs["tool_name"], tool_use_id=tool_id, success=attrs["success"],
                          turn_index=turn_index),
    )
    stored = append_in_transaction(session=session, event=event)
    session.add(ClaudeToolReceipt(session_id=capability.session_id, receipt_key=key, event_seq=stored.row.seq))
    timing.observe_claude_tool(session, capability.session_id, turn_index, observation.at, now)


def write_observation(*, session: Session, capability: CapabilityRecord, observation: Observation,
                      turn_index: int, harness_session_id: str | None, now: datetime, through_seq: int) -> None:
    if observation.kind == "tool_result":
        _tool(session=session, capability=capability, observation=observation,
              turn_index=turn_index, harness_session_id=harness_session_id, now=now)
        return

    attrs = observation.attributes
    scope = capability.scope
    request_id = attrs.get("request_id") or attrs.get("client_request_id")
    five = attrs.get("cache_creation_5m_tokens", 0)
    hour = attrs.get("cache_creation_1h_tokens", 0)
    unsplit = attrs.get("cache_write_unsplit", 0)
    agent_id = attrs.get("agent_id")
    workflow_id = attrs.get("workflow.run_id")
    # Older pending observations omitted the normalized category when Claude gave no query source.
    query_source = attrs.get("query_source", "subagent" if agent_id else "other")
    maker = "session"
    if workflow_id:
        maker = "workflow"
    elif agent_id or query_source == "subagent":
        maker = "subagent"
    cost = attrs.get("cost_usd")
    if cost is None and "cost_usd_micros" in attrs:
        cost = Decimal(attrs["cost_usd_micros"]).scaleb(-6)
    reported_model = attrs["model"]
    model = reported_model
    requested_model = None
    proxy_outcome = None
    if scope.launch_mode == "mindshub":
        if observation.kind == "api_error":
            proxy_outcome = "error"
        elif observation.served_model is not None:
            proxy_outcome = "served"
            model = observation.served_model
            # The CLI can report the reply's model on failover. The proxy saw the actual request body.
            asked = observation.proxy_requested_model
            requested_model = asked if asked != model else None
        else:
            # An observation buffered by an older sidecar has no proxy snapshot.
            proxy_outcome = observation.proxy_miss or "served_unknown"
    try:
        request = RequestInput(
            session_id=capability.session_id, harness_session_id=harness_session_id,
            turn_index=turn_index, prompt_id=observation.prompt_id,
            request_id=request_id or observation.replay_id(scope.launch_seq),
            source_event_id=request_id, source="otel", model=model, requested_model=requested_model,
            claude_proxy=proxy_outcome,
            began_at=observation.at - timedelta(milliseconds=attrs.get("duration_ms", 0)),
            latency_ms=attrs.get("duration_ms"), effort=attrs.get("effort"), speed=attrs.get("speed"),
            status="error" if observation.kind == "api_error" else "ok",
            status_code=attrs.get("status_code"), attempt=attrs.get("attempt"),
            route="claude_own_sign_in" if scope.launch_mode == "own_login" else "mindshub",
            provider="anthropic" if scope.launch_mode == "own_login" else None,
            cost_usd=cost if scope.launch_mode == "own_login" else None,
            maker=maker, agent_id=agent_id, parent_agent_id=attrs.get("parent_agent_id"),
            agent_type=_agent_type(session=session, capability=capability, observation=observation,
                                   harness_session_id=harness_session_id, through_seq=through_seq),
            workflow_run_id=workflow_id, query_source=query_source, skill=attrs.get("skill.name"),
            tokens=dict(input_uncached=attrs.get("input_tokens", 0), cache_read=attrs.get("cache_read_tokens", 0),
                        cache_write_5m=five, cache_write_1h=hour, cache_write_unsplit=unsplit,
                        output=attrs.get("output_tokens", 0)),
        )
    except (ValidationError, OverflowError):
        # An unrepresentable observation must not block valid neighbors or echo
        # the rejected value into the server's validation diagnostics.
        return
    record_request_in_transaction(session=session, request=request, now=now, completed_at=observation.at)
