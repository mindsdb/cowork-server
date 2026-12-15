"""Match Codex's hook attempts and timestamped OTLP completions inside their authenticated launch."""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlmodel import Session, col, or_, select

from cowork.capability_tokens import CapabilityRecord
from cowork.common.claude_identifiers import identifier, model_identifier
from cowork.factory import codex_hook_inputs as hooks
from cowork.factory.codex_health import TELEMETRY_INTERVAL, observe_hook, observe_match
from cowork.factory.codex_hook_adapter import accept_conversation_start, tab_launch
from cowork.factory.measurement_contracts import RequestInput, Tokens
from cowork.factory.measurement_rollups import record_vendor_turn_cost
from cowork.factory.measurement_timing import open_compaction_clock
from cowork.factory.measurement_writer import close_compaction_clock, enrich_codex_request, record_request_in_transaction
from cowork.factory.models import (
    FactoryClaudeHookState, FactoryCodexObservation, FactoryEventRow, FactorySessionRecordRow, MeasurementClock,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.otlp_observations import CodexObservation
from cowork.factory.records import codex_measurement_conversation
from cowork.factory.write_path import write_transaction

logger = logging.getLogger(__name__)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _turn(session: Session, launch: FactoryEventRow, thread: str, native_turn: str | None) -> int | None:
    if not native_turn:
        return None
    return session.exec(select(col(FactoryEventRow.data)["turn_index"].as_integer()).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.seq > launch.seq,
        FactoryEventRow.harness_session_id == thread, FactoryEventRow.kind == "turn.started",
        FactoryEventRow.prompt_id == native_turn,
    ).order_by(FactoryEventRow.seq).limit(1)).first()


def _clock_at(session: Session, session_id: str, conversation: str, at: datetime) -> int | None:
    # Overlapping turns cannot identify one owner from time alone.
    clocks = session.exec(select(MeasurementClock.turn_index).where(
        MeasurementClock.session_id == session_id, MeasurementClock.harness_session_id == conversation,
        MeasurementClock.began_at <= at, or_(col(MeasurementClock.ended_at).is_(None), MeasurementClock.ended_at >= at),
    ).limit(2)).all()
    return clocks[0] if len(clocks) == 1 else None


def _counterpart(session: Session, observation: FactoryCodexObservation, source: str) -> FactoryCodexObservation | None:
    return session.exec(select(FactoryCodexObservation).where(
        FactoryCodexObservation.session_id == observation.session_id,
        FactoryCodexObservation.launch_seq == observation.launch_seq,
        FactoryCodexObservation.thread_id == observation.thread_id,
        FactoryCodexObservation.counts_key == observation.counts_key,
        FactoryCodexObservation.source == source, col(FactoryCodexObservation.matched).is_(False),
    ).order_by(FactoryCodexObservation.at,
               col(FactoryCodexObservation.payload)["observation"]["stamp"].as_string(),
               sa.literal_column("rowid")).limit(1)).first()


def _effort(session: Session, row: FactoryCodexObservation, completion: CodexObservation, main: str | None):
    if completion.effort:
        return completion.effort
    for thread in (completion.thread, main):
        start = session.get(FactoryCodexObservation, (row.session_id, row.launch_seq, f"start:{thread}"))
        if start is not None and start.payload.get("effort"):
            return start.payload["effort"]
    return None


def _submit(session: Session, request: RequestInput, now: datetime) -> None:
    record_request_in_transaction(session=session, request=request, now=now)


def _compaction(session: Session, launch: FactoryEventRow, hook: hooks.ModelRequest) -> FactoryCodexObservation | None:
    """The manual command established by a main-thread PreCompact and a matching foreground model request."""
    if hook.agent_id or not hook.turn_id or hook.kind != "foreground_compaction" or hook.thread_id != hook.session_id:
        return None
    key = f"compaction:{hook.session_id}:{hook.turn_id}"
    existing = session.get(FactoryCodexObservation, (launch.session_id, launch.seq, key))
    if existing is not None:
        return existing
    start = session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.seq > launch.seq,
        FactoryEventRow.harness_session_id == hook.session_id, FactoryEventRow.prompt_id == hook.turn_id,
        FactoryEventRow.kind == "compacted", FactoryEventRow.source == "hook",
    ).order_by(FactoryEventRow.seq).limit(1)).first()
    if start is None or start.data.get("trigger") != "manual":
        return None
    turn = _clock_at(session, launch.session_id, hook.session_id, start.at)
    separate = turn is None
    if separate:
        state = session.get(FactoryClaudeHookState, launch.session_id)
        state.turn_index += 1
        turn = state.turn_index
        index = codex_measurement_conversation(session=session, session_id=launch.session_id,
                                               harness_session_id=hook.session_id, at=start.at)
        open_compaction_clock(session, session_id=launch.session_id, conversation=hook.session_id,
                              conversation_index=index, turn_index=turn, at=start.at)
    row = FactoryCodexObservation(session_id=launch.session_id, launch_seq=launch.seq, observation_id=key,
                                 source="compaction", thread_id=hook.session_id, at=start.at,
                                 payload={"turn_index": turn, "separate": separate})
    session.add(row)
    vendor = session.get(FactoryCodexObservation, (launch.session_id, launch.seq, f"vendor:{hook.session_id}:{hook.turn_id}"))
    if vendor and not vendor.matched:
        _vendor(session, launch, vendor)
    return row


def _pair(session: Session, hook: FactoryCodexObservation, wire: FactoryCodexObservation, *, now: datetime,
          submitted: bool) -> None:
    request = RequestInput.model_validate(hook.payload)
    native = CodexObservation.model_validate(wire.payload["observation"])
    effort = _effort(session, wire, native, request.harness_session_id)
    if wire.payload.get("submitted"):
        # A hook can arrive after the telemetry-only window's same completion already contributed its spend.
        enriched = False
    elif submitted:
        enriched = enrich_codex_request(session=session, session_id=hook.session_id, request_id=request.request_id,
                                        attempt=request.attempt, effort=effort, speed=native.speed)
    else:
        _submit(session, request.model_copy(update={"effort": effort, "speed": native.speed}), now)
        enriched = True
    hook.matched = wire.matched = True
    hook.due_at = wire.due_at = None
    # A late pair proves telemetry is arriving again even when its settled charge must keep the old price.
    observe_match(session=session, session_id=hook.session_id, launch_seq=hook.launch_seq, at=now)
    if enriched:
        if native.effort is None:
            wire.payload = {**wire.payload, "hook_id": hook.observation_id}
    else:
        logger.info("Codex completion paired after request settlement; keeping the recorded price")


def _observe_request(session: Session, launch: FactoryEventRow, hook: hooks.AfterRequest, at: datetime) -> None:
    if hook.status not in {"completed", "failed", "cancelled"}:
        return
    start_key = hooks.hook_key(payload=hook, launch_seq=launch.seq, request_start=True)
    started = session.exec(select(FactoryEventRow.at).where(
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.source == "hook",
        FactoryEventRow.source_event_id == start_key,
    )).first()
    began = min(started, at) if started is not None else at
    turn = _turn(session, launch, hook.session_id, hook.turn_id)
    compact = _compaction(session, launch, hook)
    if compact is not None:
        turn = compact.payload["turn_index"]
    if hook.agent_id and turn is None:
        child = session.get(FactoryCodexObservation, (launch.session_id, launch.seq, f"child:{hook.thread_id}"))
        turn = child.payload["turn_index"] if child else None
    query = "compaction" if hook.kind == "foreground_compaction" else "subagent" if hook.agent_id else "main"
    index = codex_measurement_conversation(session=session, session_id=launch.session_id,
                                           harness_session_id=hook.session_id, at=began)
    # The id is Cowork's, scoped to a native request within a launch and thread. Retries share it and have their
    # own attempt number. A POST retry of either source cannot charge that attempt a second time.
    request_id = _digest(f"{launch.seq}:{hook.thread_id}:{hook.request_id}")
    key = f"hook:{request_id}:{hook.attempt_number}"
    if session.get(FactoryCodexObservation, (launch.session_id, launch.seq, key)) is not None:
        return
    request = RequestInput(
        session_id=launch.session_id, conversation_index=index, harness_session_id=hook.session_id,
        turn_index=turn, source="hook", source_event_id=f"codex-usage:{request_id}", request_id=request_id,
        attempt=hook.attempt_number or None, maker="subagent" if hook.agent_id else "session",
        agent_id=identifier(hook.agent_id), agent_type=identifier(hook.agent_type), query_source=query,
        kind=hook.kind if hook.kind in {"sampling", "foreground_compaction"} else None, prompt_id=identifier(hook.turn_id),
        model=model_identifier(hook.model) or "unknown", route="codex_own_sign_in", provider="openai",
        began_at=began, latency_ms=int((at - began).total_seconds() * 1000) if started is not None else None,
        status={"completed": "ok", "failed": "error", "cancelled": "canceled"}[hook.status],
        tokens=hook.token_usage.tokens() if hook.token_usage else Tokens(),
    )
    if hook.token_usage is None:
        if hook.status == "completed":
            # Missing or unreadable usage cannot be paired by token counts. The attempt still counts, unpriced.
            observe_hook(session=session, session_id=launch.session_id, launch_seq=launch.seq, at=at)
        _submit(session, request, at)
        return
    observation = FactoryCodexObservation(
        session_id=launch.session_id, launch_seq=launch.seq, observation_id=key, source="hook", thread_id=hook.thread_id,
        at=at, counts_key=hook.token_usage.matching_key(), payload=request.model_dump(mode="json"),
    )
    session.add(observation)
    wire = _counterpart(session, observation, "completion")
    if wire:
        _pair(session, observation, wire, now=at, submitted=False)
        return
    observe_hook(session=session, session_id=launch.session_id, launch_seq=launch.seq, at=at)
    if turn is None:
        observation.due_at = at + TELEMETRY_INTERVAL
    else:
        _submit(session, request, at)


def measure_hook(*, session: Session, launch: FactoryEventRow, payload: hooks.CodexHook, at: datetime) -> None:
    if session.get(FactorySessionRecordRow, launch.session_id) is None:
        return
    if isinstance(payload, hooks.AfterRequest):
        _observe_request(session, launch, payload, at)
        if payload.kind == "foreground_compaction" and payload.status == "completed":
            compact = _compaction(session, launch, payload)
            if compact and compact.payload["separate"] and not compact.matched:
                close_compaction_clock(session, launch=launch, conversation=payload.session_id,
                                       turn_index=compact.payload["turn_index"], at=at)
                compact.matched = True
    elif isinstance(payload, hooks.BeforeRequest):
        _compaction(session, launch, payload)
    elif isinstance(payload, hooks.Subagent):
        # Codex names the child's first native turn in SubagentStart. Pin the writer's open turn here, before
        # another user prompt can advance it. A detached child with no certain parent stays unattributed.
        key = f"child:{payload.agent_id}"
        if session.get(FactoryCodexObservation, (launch.session_id, launch.seq, key)) is None:
            turn = _clock_at(session, launch.session_id, payload.session_id, at)
            session.add(FactoryCodexObservation(session_id=launch.session_id, launch_seq=launch.seq,
                        observation_id=key, source="child", thread_id=payload.agent_id, at=at, payload={"turn_index": turn}))
    elif isinstance(payload, hooks.Prompt) and not payload.agent_id:
        vendor = session.get(FactoryCodexObservation, (launch.session_id, launch.seq, f"vendor:{payload.session_id}:{payload.turn_id}"))
        if vendor is not None and not vendor.matched:
            _vendor(session, launch, vendor)


def _vendor(session: Session, launch: FactoryEventRow, row: FactoryCodexObservation) -> None:
    native = CodexObservation.model_validate(row.payload)
    turn = _turn(session, launch, native.thread, native.turn_id)
    if turn is None:
        compact = session.get(FactoryCodexObservation, (launch.session_id, launch.seq, f"compaction:{native.thread}:{native.turn_id}"))
        turn = compact.payload["turn_index"] if compact else None
    if turn is not None:
        row.matched = record_vendor_turn_cost(session=session, session_id=launch.session_id, turn_index=turn,
                                              micro_usd=native.micro_usd)


def ingest_codex_logs(*, capability: CapabilityRecord, observations: list[CodexObservation]) -> None:
    if not observations or capability.scope is None or capability.purpose != "telemetry":
        return
    uri = capability.scope.db_uri
    now = datetime.now(UTC)
    with write_transaction(db_uri=uri) as session:
        launch = tab_launch(db=session, capability=capability)
        if launch is None or launch.data.get("telemetry") == "user_exporter":
            return
        measured = session.get(FactorySessionRecordRow, launch.session_id) is not None
        occurrences: Counter[str] = Counter()
        for obs in observations:
            if obs.source == "start":
                accept_conversation_start(db=session, launch=launch, conversation=obs.thread, now=now)
            if not measured:
                continue
            _ingest(session, launch, obs, occurrences, now)
    notifier_for(db_uri=uri).publish()


def _ingest(session: Session, launch: FactoryEventRow, obs: CodexObservation, occurrences: Counter[str], now: datetime) -> None:
    if obs.source == "completion":
        digest = _digest(obs.model_dump_json())
        # Same timestamp and five counts can occur twice in the same export; keep its multiplicity on replay.
        occurrences[digest] += 1
        key = f"completion:{digest}:{occurrences[digest]}"
    elif obs.source == "vendor":
        key = f"vendor:{obs.thread}:{obs.turn_id}"
    else:
        key = f"start:{obs.thread}"
    if session.get(FactoryCodexObservation, (launch.session_id, launch.seq, key)) is not None:
        return
    row = FactoryCodexObservation(session_id=launch.session_id, launch_seq=launch.seq, observation_id=key,
                                 source=obs.source, thread_id=obs.thread, at=obs.at or now,
                                 payload=obs.model_dump(mode="json"))
    session.add(row)
    if obs.source == "start":
        if obs.effort is not None:
            # The CLI can export a completion before the starting effort. Pending matched requests can still
            # take it; a settled one keeps the evidence available at settlement.
            waiting = session.exec(select(FactoryCodexObservation).where(
                FactoryCodexObservation.session_id == row.session_id, FactoryCodexObservation.launch_seq == row.launch_seq,
                FactoryCodexObservation.source == "completion",
                col(FactoryCodexObservation.payload)["hook_id"].as_string().is_not(None),
                or_(FactoryCodexObservation.thread_id == obs.thread,
                    col(FactoryCodexObservation.payload)["main"].as_string() == obs.thread),
            )).all()
            for wire in waiting:
                hook = session.get(FactoryCodexObservation, (row.session_id, row.launch_seq, wire.payload["hook_id"]))
                request = RequestInput.model_validate(hook.payload)
                completion = CodexObservation.model_validate(wire.payload["observation"])
                enrich_codex_request(session=session, session_id=row.session_id, request_id=request.request_id,
                                     attempt=request.attempt, speed=completion.speed,
                                     effort=_effort(session, wire, completion, request.harness_session_id))
        return
    if obs.source == "vendor":
        _vendor(session, launch, row)
        return
    state = session.get(FactoryClaudeHookState, launch.session_id)
    main = state.harness_session_id if state and state.launch_seq == launch.seq else None
    # The exporter sends batches. A completion from before hooks were trusted can arrive *after* the first
    # hook, so compare its native time with the journal's first hook, also after a sidecar restart.
    first_hook = _first_hook(session, row.session_id, row.launch_seq)
    telemetry_only = first_hook is None or row.at < first_hook
    row.counts_key = obs.usage.matching_key()
    row.payload = {"observation": row.payload, "main": main, "telemetry_only": telemetry_only}
    hook = _counterpart(session, row, "hook")
    if hook:
        # An unattributed hook still awaiting the exporter has not entered the shared writer yet.
        _pair(session, hook, row, now=now, submitted=hook.due_at is None)
    elif telemetry_only:
        if main is not None:
            index = codex_measurement_conversation(session=session, session_id=launch.session_id,
                                                   harness_session_id=main, at=now)
            row.payload = {**row.payload, "conversation_index": index}
        row.due_at = now + TELEMETRY_INTERVAL


def next_due(*, session: Session) -> datetime | None:
    return session.exec(select(FactoryCodexObservation.due_at).where(
        col(FactoryCodexObservation.due_at).is_not(None),
    ).order_by(FactoryCodexObservation.due_at).limit(1)).first()


def _first_hook(session: Session, session_id: str, launch_seq: int) -> datetime | None:
    # A later relaunch may already be writing hooks when this launch's worker processes its deadline.
    boundary = session.exec(select(FactoryEventRow.at, FactoryEventRow.source).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > launch_seq,
        or_(FactoryEventRow.source == "hook", FactoryEventRow.kind == "session.launching"),
    ).order_by(FactoryEventRow.seq).limit(1)).first()
    return boundary[0] if boundary and boundary[1] == "hook" else None


def drain_due(*, session: Session, now: datetime) -> None:
    """Submit unmatched, unattributed hooks or hookless completions after their first batch interval."""
    rows = session.exec(select(FactoryCodexObservation).where(
        FactoryCodexObservation.due_at <= now,
    ).order_by(FactoryCodexObservation.due_at, FactoryCodexObservation.at).limit(128)).all()
    for row in rows:
        row.due_at = None
        if row.source == "hook":
            _submit(session, RequestInput.model_validate(row.payload), now)
            continue
        native = CodexObservation.model_validate(row.payload["observation"])
        state = session.get(FactoryClaudeHookState, row.session_id)
        same_launch = state is not None and state.launch_seq == row.launch_seq
        first = _first_hook(session, row.session_id, row.launch_seq)
        if first is not None and first <= row.at:
            # Batched telemetry may follow hooks by seconds. Record only from the hooks during their coverage.
            continue
        main = row.payload.get("main") or (state.harness_session_id if same_launch else None) or native.thread
        index = row.payload.get("conversation_index")
        if index is None:
            index = codex_measurement_conversation(session=session, session_id=row.session_id, harness_session_id=main, at=row.at)
        request = RequestInput(
            session_id=row.session_id, conversation_index=index, harness_session_id=main,
            turn_index=_clock_at(session, row.session_id, main, row.at), source="otel",
            source_event_id=row.observation_id, request_id=row.observation_id, maker="session" if main == native.thread else "subagent",
            agent_id=native.thread if main != native.thread else None, query_source="main" if main == native.thread else "subagent",
            model=native.model or "unknown", route="codex_own_sign_in", provider="openai",
            began_at=row.at, effort=_effort(session, row, native, main), speed=native.speed, tokens=native.usage.tokens(),
        )
        _submit(session, request, now)
        row.payload = {**row.payload, "submitted": True}
