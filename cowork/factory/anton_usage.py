"""Translate a Factory Anton turn's provider observations into local measurement records."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from datetime import datetime
from typing import TYPE_CHECKING, TypeVar

from cowork.factory.measurement_contracts import SQLITE_MAX, RequestInput, Tokens

if TYPE_CHECKING:
    from anton.core.llm.provider import ProviderUsageRecord
    from cowork.factory.anton_events import AntonTurnObserver

_Event = TypeVar("_Event")


async def observed_events(*, events: AsyncGenerator[_Event, None], observer: AntonTurnObserver) -> AsyncIterator[_Event]:
    """Install the originating turn for each pull, including cleanup. A task spawned by Anton
    keeps that turn in its own context when its memory work outlives the foreground stream."""
    try:
        while True:
            with observer.usage_context():
                try:
                    event = await anext(events)
                except StopAsyncIteration:
                    return
            yield event
    finally:
        with observer.usage_context():
            await events.aclose()


def measurement(*, record: ProviderUsageRecord, session_id: str, turn_index: int, effort: str | None) -> RequestInput:
    served = record.served_model or "unknown"
    artifact = record.role in {"artifact_planning", "artifact_coding"}
    return RequestInput(
        session_id=session_id, harness_session_id=session_id, turn_index=turn_index,
        model=served, requested_model=record.model if record.served_model != record.model else None,
        request_id=record.request_id, anton_attempt_id=record.attempt_id,
        began_at=record.timestamp, latency_ms=record.latency_ms, effort=effort,
        provider=record.provider if record.provider != "mindshub" else None,
        route="mindshub" if record.provider == "mindshub" else "provider_key",
        maker="subagent" if artifact else "session", agent_type="generate_artifact" if artifact else None,
        agent_id=record.agent_id if artifact else None,
        source="anton", anton_role=record.role, gateway_session_id=record.gateway_session_id,
        status=record.status, usage_known=record.status != "error", search_calls=record.web_search_requests,
        tokens=Tokens(input_uncached=record.input_tokens, output=record.output_tokens,
                      cache_read=record.cache_read_tokens, cache_write_unsplit=record.cache_creation_tokens,
                      reasoning_output=record.reasoning_tokens,
                      image_input=record.image_input_tokens, image_output=record.image_output_tokens),
    )


def addon_usage(*, observer: AntonTurnObserver, body: dict, mindshub: bool, model: str,
                began_at: datetime, latency_ms: int) -> None:
    """The sidecar asks for add-on decisions outside Anton's provider and outside the turn's task."""
    from anton.core.llm.provider import ProviderUsageRecord

    usage = body.get("usage")
    counts = (usage.get("input_tokens"), usage.get("output_tokens")) if isinstance(usage, dict) else (None, None)
    known = all(type(count) is int and 0 <= count <= SQLITE_MAX for count in counts)
    observer.record_usage(ProviderUsageRecord(
        role="jev_addon", provider="mindshub" if mindshub else "openai-compatible",
        model="jev" if mindshub else model, served_model="jev" if mindshub else body.get("model"),
        request_id=body.get("id"), timestamp=began_at, latency_ms=latency_ms,
        status="ok" if known else "error", input_tokens=counts[0] if known else 0,
        output_tokens=counts[1] if known else 0,
    ))
