"""Correlate allowlisted Claude reports with turns inside their authenticated launch."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from itertools import batched, groupby
from typing import NamedTuple, get_args

import sqlalchemy as sa
from sqlalchemy.orm import aliased
from sqlmodel import Session, col, select

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory.claude_proxy_usage import observed_models
from cowork.factory.contract import LaunchMode
from cowork.factory.dialect import bound_db_uri, conflict_target, insert_for, on_postgresql
from cowork.factory.epoch import writable_stream
from cowork.factory.events import SessionLaunchingData
from cowork.factory.measurement_contracts import SQLITE_MAX
from cowork.factory.measurement_queue import next_due
from cowork.factory.measurement_timing import SETTLE_DELAY
from cowork.factory.models import (
    ClaudeManagedSettings, FactoryEventRow, FactorySessionRecordRow, FactorySessionRow, MeasurementClock, PendingClaudeObservation, PendingMeasurement,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.claude_hook_watch import remember_policy
from cowork.factory.otlp_observations import (
    CLAUDE_AI_SOURCE, FACTORY_INLINE_PLUGIN, MANAGED_SOURCES, Observation, hook_lock_cause,
)
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.write_path import write_transaction

# Yield the Factory writer between export batches so other tabs can commit their hooks.
BATCH_SIZE = 16
_INACTIVE = {"done", "failed", "interrupted", "stopped"}


def _turn(session: Session, session_id: str, launch_seq: int, observation: Observation,
          closing: tuple[int, datetime] | None, through_seq: int) -> MeasurementClock | None:
    # A turn number alone persists across launches. Its opener proves which launch owns it.
    clocks = select(MeasurementClock).join(
        FactoryEventRow,
        sa.and_(
            MeasurementClock.session_id == FactoryEventRow.session_id,
            MeasurementClock.turn_index == FactoryEventRow.turn_index,
        ),
    ).where(
        MeasurementClock.session_id == session_id, col(FactoryEventRow.seq).between(launch_seq + 1, through_seq),
        FactoryEventRow.harness == "claude_code",
    )
    if observation.prompt_id is not None:
        matches = session.exec(clocks.where(
            col(FactoryEventRow.kind).in_(("turn.started", "mail.wake_observed")),
            FactoryEventRow.source == "hook", FactoryEventRow.prompt_id == observation.prompt_id,
        ).distinct().limit(2)).all()
        if matches:
            return matches[0] if len(matches) == 1 else None
    clocks = clocks.where(FactoryEventRow.kind == "turn.started")
    # A sidecar mail opener gains a prompt ID only if a later native receipt proves it.
    # In its absence, a unique closed interval can identify a provider request.
    receipt = aliased(FactoryEventRow)
    mail_opener = sa.and_(FactoryEventRow.source == "sidecar", col(FactoryEventRow.data)["opened_by"].as_string() == "mail")
    known_mail_prompt = sa.exists(select(receipt.seq).where(
        receipt.session_id == session_id, receipt.seq.between(launch_seq + 1, through_seq), receipt.kind == "mail.wake_observed",
        receipt.source == "hook", col(receipt.prompt_id).is_not(None),
        receipt.turn_index == MeasurementClock.turn_index,
    ).correlate(MeasurementClock))
    eligible = sa.or_(FactoryEventRow.source == "agent_view", sa.and_(mail_opener, ~known_mail_prompt),
                      sa.and_(FactoryEventRow.source == "hook", col(FactoryEventRow.prompt_id).is_(None)))
    # A report without a prompt cannot rule out an overlapping opener with a known ID.
    candidate = sa.or_(mail_opener, col(FactoryEventRow.source).in_(("agent_view", "hook"))) if observation.prompt_id is None else eligible
    matches = session.execute(clocks.add_columns(sa.func.max(sa.case((eligible, 1), else_=0))).where(
        candidate, MeasurementClock.began_at <= observation.at,
        sa.or_(col(MeasurementClock.ended_at).is_(None), col(MeasurementClock.ended_at) >= observation.at),
    # Every column of the clock: the two that key it on SQLite aren't its whole key on PostgreSQL.
    ).group_by(*MeasurementClock.__table__.columns).limit(2)).all()
    if len(matches) != 1 or not matches[0][1]:
        return None
    turn = matches[0][0]
    if turn.ended_at is not None or (closing is not None and turn.turn_index == closing[0] and observation.at <= closing[1]):
        return turn
    return None


def _write_if_matched(session: Session, capability: CapabilityRecord, observation: Observation, now: datetime,
                      closing: tuple[int, datetime] | None = None, through_seq: int = SQLITE_MAX) -> bool:
    from cowork.factory.otlp_measurements import write_observation

    assert capability.scope is not None and capability.scope.launch_seq is not None
    turn = _turn(session, capability.session_id, capability.scope.launch_seq, observation, closing, through_seq)
    if turn is None:
        return False
    write_observation(
        session=session, capability=capability, observation=observation, now=now,
        turn_index=turn.turn_index, harness_session_id=turn.harness_session_id, through_seq=through_seq,
    )
    return True


def _pending_values(session_id: str, launch_seq: int, observation: Observation) -> dict:
    safe = observation.model_dump(mode="json", include={"kind", "at", "prompt_id", "attributes", "fallback_request_id"})
    encoded = json.dumps(safe, sort_keys=True, separators=(",", ":")).encode()
    return {
        "session_id": session_id, "launch_seq": launch_seq, "digest": hashlib.sha256(encoded).hexdigest(),
        "at": observation.at, "prompt_id": observation.prompt_id, "observation": safe,
    }


def _snapshot_proxy_models(*, session: Session, db_uri: str, session_id: str, staged: list[dict]) -> None:
    requests = [item["observation"] for item in staged if item["observation"]["kind"] == "api_request"]
    if not requests:
        return
    # Only the upstream request_id matches the proxy. The client id still identifies a replay.
    response_ids = [report["attributes"].get("request_id") for report in requests]
    evidence = observed_models(session=session, db_uri=db_uri, session_id=session_id, request_ids=set(response_ids))
    for report, response_id in zip(requests, response_ids, strict=True):
        served, requested, miss = evidence[response_id]
        # The digest was computed from the export alone. A duplicate cannot replace
        # evidence admitted before cache eviction or restart.
        report.update(served_model=served, proxy_requested_model=requested, proxy_miss=miss)


def last_received_managed_settings(
    *, session: Session, user_id: str, whole_only: bool = False, launch_mode: LaunchMode | None = None,
) -> ClaudeManagedSettings | None:
    """The last accepted snapshot in this user's store, including an explicitly truncated one. With
    ``whole_only``, the last one that carries its settings whole, and with ``launch_mode``, the last one from a launch
    in that mode."""
    query = select(ClaudeManagedSettings).join(FactorySessionRecordRow).where(
        FactorySessionRecordRow.user_id == user_id,
    )
    if launch_mode is not None:
        launched = sa.func.coalesce(col(FactoryEventRow.data)["launch_mode"].as_string(), "own_login")
        query = query.outerjoin(FactoryEventRow, col(FactoryEventRow.seq) == ClaudeManagedSettings.launch_seq).where(
            launched == launch_mode,
        )
    if whole_only:
        query = query.where(sa.not_(col(ClaudeManagedSettings.settings_truncated)))
    candidates = session.exec(query.order_by(col(ClaudeManagedSettings.receipt_order).desc().nulls_last()).limit(2)).all()
    # A single legacy snapshot is unambiguous. Claude timestamps cannot order two legacy launches.
    if candidates and (candidates[0].receipt_order is not None or len(candidates) == 1):
        return candidates[0]
    return None


def sideload_locked(*, session: Session, user_id: str) -> bool:
    """Whether the last managed settings the user received whole turn on ``disableSideloadFlags``, under which
    Claude Code exits on ``--plugin-dir`` and ``--mcp-config``. A truncated snapshot carries only part of the
    settings, so the read skips it, and a lock stays on through a later launch's truncated snapshot. With no whole
    snapshot the switch is unknown, and the answer is False, so the launch passes the flags as before."""
    row = last_received_managed_settings(session=session, user_id=user_id, whole_only=True)
    return row is not None and row.settings.get("disableSideloadFlags") is True


class LaunchSwitches(NamedTuple):
    """What the managed settings the user received whole say of the user's next Claude Code launch."""

    sideload_locked: bool
    #: None when the settings don't name Cowork's inline plugin.
    factory_plugin_enabled: bool | None
    #: Whether Claude Code drops the hooks a launch passes (``hook_lock_cause``).
    hooks_locked: bool


def _reports_for_launch(*, session: Session, user_id: str, launch_mode: LaunchMode) -> list[ClaudeManagedSettings]:
    """The whole reports that a launch in ``launch_mode`` goes by.

    A policy on the computer binds the launches of both modes, so the newest report counts, whichever mode it came
    from. The settings that claude.ai serves bind only the user's own login. A newer report of the other mode with
    no other source is passed over, and where either report may hold such settings, neither replaces the other."""
    own, other = (
        last_received_managed_settings(session=session, user_id=user_id, whole_only=True, launch_mode=mode)
        for mode in sorted(get_args(LaunchMode), key=lambda mode: mode != launch_mode)
    )
    if own is None or other is None:
        return [report for report in (own, other) if report is not None]
    own_sources, other_sources = (report.settings.get(MANAGED_SOURCES) or [] for report in (own, other))
    if (own.receipt_order or 0) >= (other.receipt_order or 0) or other_sources == [CLAUDE_AI_SOURCE]:
        return [own]
    # A report from before the sources were kept names none, so its settings may be claude.ai's.
    if not own_sources or CLAUDE_AI_SOURCE in (*own_sources, *other_sources):
        return [own, other]
    return [other]


def skill_switches(*, session: Session, user_id: str, launch_mode: LaunchMode) -> LaunchSwitches:
    """The switches of the user's next launch in ``launch_mode``. A lock counts when any report the launch goes by
    holds it (``_reports_for_launch``). With no such report, no lock is known."""
    reports = [report.settings for report in _reports_for_launch(session=session, user_id=user_id, launch_mode=launch_mode)]
    plugins = [plugin for settings in reports if isinstance(plugin := settings.get(FACTORY_INLINE_PLUGIN), bool)]
    return LaunchSwitches(
        sideload_locked=any(settings.get("disableSideloadFlags") is True for settings in reports),
        factory_plugin_enabled=all(plugins) if plugins else None,
        hooks_locked=any(hook_lock_cause(settings=settings) is not None for settings in reports),
    )


def _managed(*, session: Session, session_id: str, launch_seq: int, observation: Observation) -> None:
    # The SQLite write transaction serializes arrivals, even when two Claude clocks disagree.
    next_receipt = select(sa.func.coalesce(sa.func.max(ClaudeManagedSettings.receipt_order), 0) + 1).scalar_subquery()
    statement = insert_for(session, ClaudeManagedSettings).values(
        session_id=session_id, launch_seq=launch_seq, at=observation.at, settings=observation.attributes,
        event_sequence=observation.settings_sequence, settings_truncated=observation.settings_truncated,
        receipt_order=next_receipt,
    )
    # Claude's event timestamps can tie. Its sequence orders changes within the launch.
    newer_sequence = statement.excluded.event_sequence > sa.func.coalesce(ClaudeManagedSettings.event_sequence, -1)
    accepted = statement.on_conflict_do_update(
        index_elements=conflict_target(session, ClaudeManagedSettings.__table__, "session_id", "launch_seq"),
        set_={key: statement.excluded[key] for key in (
            "at", "settings", "event_sequence", "settings_truncated", "receipt_order",
        )},
        where=sa.or_(statement.excluded.at > ClaudeManagedSettings.at,
                     sa.and_(statement.excluded.at == ClaudeManagedSettings.at, newer_sequence)),
    )
    session.execute(accepted)


def ingest_logs(*, capability: CapabilityRecord, observations: list[Observation]) -> None:
    scope = capability.scope
    if scope is None or scope.launch_seq is None or scope.harness != "claude_code" or capability.purpose != "telemetry":
        return
    now = datetime.now(UTC)
    settings = [obs for obs in observations if obs.kind == "managed_settings_resolved"]
    # With tied timestamps and sequences, the first accepted observation owns both records.
    newest_settings = max(settings, key=lambda obs: (
        obs.at, obs.settings_sequence if obs.settings_sequence is not None else -1,
    ), default=None)
    reports = [obs for obs in observations if obs.kind != "managed_settings_resolved"
               and (obs.kind not in {"api_request", "api_error"} or obs.attributes.get("model"))]
    # A large export must be wholly visible to the settlement worker before releasing
    # the write lock. Project and hash outside it; defer the costly turn lookups and
    # journal/rollup writes to bounded transactions that other tabs can interleave.
    staged = []
    # Hosted reports stage even when small: the first receipt keeps its proxy evidence
    # if Claude re-exports a batch while it is still waiting for a turn.
    if len(reports) > BATCH_SIZE or scope.launch_mode == "mindshub":
        staged = [_pending_values(capability.session_id, scope.launch_seq, obs) for obs in reports]
    if not reports and not settings:
        return
    with write_transaction(db_uri=scope.db_uri) as session:
        # Rotation can race the HTTP capability lookup. Recheck under the same lock as admission.
        latest = last_launch_state_in_transaction(session=session, session_id=capability.session_id)
        if latest is None or latest[0].seq != scope.launch_seq:
            return
        launch = latest[0]
        if (launch.user_id, launch.project_id, launch.harness) != (scope.user_id, scope.project_id, scope.harness):
            return
        if launch.data.get("telemetry") == "user_exporter":
            return
        owner = session.exec(select(FactorySessionRecordRow.session_id).where(
            FactorySessionRecordRow.session_id == capability.session_id,
        )).first()
        if owner is None:
            return
        stream = writable_stream(session=session)
        before_seq = stream.last_seq
        before_deadline = min_deadline(next_due(session=session), next_observation_deadline(session))
        state = session.scalar(select(col(FactorySessionRow.projection)["state"].as_string()).where(
            FactorySessionRow.session_id == capability.session_id,
        ))
        expires_at = now + SETTLE_DELAY if not latest[1] or state in _INACTIVE else None
        changed = {
            observation.at for observation in settings
            if remember_policy(session=session, launch=launch, observation=observation)
        }
        if newest_settings is not None:
            _managed(session=session, session_id=capability.session_id, launch_seq=scope.launch_seq, observation=newest_settings)
        corrected = False
        if changed:
            from cowork.factory.claude_agent_view import reconcile_managed_hook_settings

            corrected = reconcile_managed_hook_settings(session=session, launch=launch, changed=changed, received_at=now)
        table = PendingClaudeObservation.__table__
        if staged:
            if scope.launch_mode == "mindshub":
                _snapshot_proxy_models(session=session, db_uri=scope.db_uri, session_id=capability.session_id, staged=staged)
            statement = insert_for(session, table).values(replay_at=now, expires_at=expires_at)
            # One row per digest: PostgreSQL refuses an upsert batch that names one key twice, and on
            # SQLite the repeat changes nothing.
            unique = list({item["digest"]: item for item in staged}.values())
            session.execute(statement.on_conflict_do_update(
                index_elements=conflict_target(session, table, "session_id", "launch_seq", "digest"),
                set_={"replay_at": now}, where=sa.or_(table.c.replay_at.is_(None), table.c.replay_at > now),
            ), unique)
        else:
            for observation in reports:
                if not _write_if_matched(session, capability, observation, now):
                    values = _pending_values(capability.session_id, scope.launch_seq, observation)
                    session.execute(insert_for(session, table).values(**values, expires_at=expires_at).on_conflict_do_nothing())
        new_event = stream.last_seq != before_seq
        after_deadline = min_deadline(next_due(session=session), next_observation_deadline(session))
    if corrected and not new_event:
        # An out-of-order unlock can correct a closed turn without changing the live Agents row.
        notifier_for(db_uri=scope.db_uri).publish_state_change()
    elif new_event:
        notifier_for(db_uri=scope.db_uri).publish()
    elif after_deadline is not None and (before_deadline is None or after_deadline < before_deadline):
        notifier_for(db_uri=scope.db_uri).publish_deadline()
    for digests in batched((item["digest"] for item in staged), BATCH_SIZE):
        _drain_export_batch(capability, scope, digests, now)


def _drain_export_batch(capability: CapabilityRecord, scope: SessionScope, digests: tuple[str, ...],
                        received_at: datetime) -> None:
    pending = PendingClaudeObservation
    with write_transaction(db_uri=scope.db_uri) as session:
        rows = session.exec(select(pending).where(
            pending.session_id == capability.session_id, pending.launch_seq == scope.launch_seq,
            col(pending.digest).in_(digests), col(pending.replay_at).is_not(None),
        ).order_by(pending.at, pending.digest)).all()
        if not rows:
            return
        stream = writable_stream(session=session)
        before = stream.last_seq
        _drain(session, capability.session_id, rows, now=received_at)
        changed = stream.last_seq != before
    if changed:
        notifier_for(db_uri=scope.db_uri).publish()


def reconcile_closing_turn(session: Session, clock: MeasurementClock, ended: datetime) -> None:
    """Count already received activity before the idle classifier freezes this turn's time."""
    _replay(session, clock.session_id, col(PendingClaudeObservation.at).between(clock.began_at, ended),
            now=min(datetime.now(UTC), ended), closing=(clock.turn_index, ended))


def _identify_pending_requests(session: Session, row: FactoryEventRow) -> None:
    agent_type = row.data.get("agent_type")
    if not agent_type or agent_type == "custom":
        return
    latest = last_launch_state_in_transaction(session=session, session_id=row.session_id)
    if latest is None:
        return
    # A new launch or another conversation may reuse the CLI's agent id.
    turns = select(FactoryEventRow.turn_index).where(
        FactoryEventRow.session_id == row.session_id, FactoryEventRow.kind == "turn.started",
        FactoryEventRow.seq > latest[0].seq,
    )
    agent_id = row.data["agent_id"]
    pending = PendingMeasurement.__table__
    # Calls with an observed successor already know their time boundary. Wake
    # the normal settlement worker for these and leave the group's newest call pending.
    schedule = sa.case(
        (sa.and_(pending.c.claim_until.is_not(None), pending.c.retry_at.is_(None),
                 sa.or_(pending.c.due_at.is_(None), pending.c.due_at > row.received_at)), row.received_at),
        else_=pending.c.due_at,
    )
    session.execute(sa.update(pending).where(
        pending.c.session_id == row.session_id, pending.c.source == "otel", pending.c.turn_index.in_(turns),
        pending.c.payload["agent_id"].as_string() == agent_id, pending.c.payload["agent_type"].as_string() == "custom",
        pending.c.payload["harness_session_id"].as_string().is_not_distinct_from(row.harness_session_id),
    ).values(payload=_with_agent_type(session, pending.c.payload, agent_type), due_at=schedule))


def _with_agent_type(session: Session, payload: sa.ColumnElement, agent_type: str) -> sa.ColumnElement:
    """``payload`` with its ``agent_type`` key set to ``agent_type``: ``json_set`` on
    SQLite, and on PostgreSQL a merge of a one-key ``jsonb`` object, which adds
    or replaces that key the same way."""
    if on_postgresql(session):
        return payload.op("||")(sa.func.jsonb_build_object("agent_type", agent_type))
    return sa.func.json_set(payload, "$.agent_type", agent_type)


def reconcile_turn(*, session: Session, row: FactoryEventRow) -> None:
    """Revisit just the reports this newly journaled boundary could identify."""
    terminal = row.kind in {"failed", "interrupted", "stopped", "session.ended"}
    if terminal:
        state = session.scalar(select(col(FactorySessionRow.projection)["state"].as_string()).where(
            FactorySessionRow.session_id == row.session_id,
        ))
        if state in _INACTIVE:
            session.execute(sa.update(PendingClaudeObservation).where(
                PendingClaudeObservation.session_id == row.session_id,
                col(PendingClaudeObservation.expires_at).is_(None),
            ).values(expires_at=row.received_at + SETTLE_DELAY))
    if row.kind == "session.launching" and row.source == "launcher":
        criterion = PendingClaudeObservation.launch_seq < row.seq
        # First launches and tabs with no backlog need only the original observation key.
        if session.scalar(select(PendingClaudeObservation.launch_seq).where(
            PendingClaudeObservation.session_id == row.session_id, criterion,
        ).limit(1)) is None:
            return
    elif row.kind in {"failed", "interrupted", "session.ended"}:
        # These terminal events close clocks without carrying a turn index.
        criterion = sa.true()
    elif row.kind == "subagent.started" and row.source == "hook":
        _identify_pending_requests(session, row)
        criterion = col(PendingClaudeObservation.observation)["attributes"]["agent_id"].as_string() == row.data["agent_id"]
    elif row.source == "hook" and row.kind in {"turn.started", "mail.wake_observed"} and row.prompt_id is not None:
        criterion = PendingClaudeObservation.prompt_id == row.prompt_id
    elif row.kind in {"turn.ended", "stopped"} or (row.kind == "turn.started" and row.source == "agent_view"):
        # A busy report delivered after its idle can create an already closed clock.
        turn_index = row.data.get("turn_index")
        if turn_index is None:
            return
        clock = session.get(MeasurementClock, (row.session_id, turn_index))
        if clock is None or clock.ended_at is None:
            return
        criterion = col(PendingClaudeObservation.at).between(clock.began_at, clock.ended_at)
        if row.prompt_id is not None:
            criterion = sa.or_(criterion, PendingClaudeObservation.prompt_id == row.prompt_id)
    else:
        return
    assert row.session_id is not None
    _replay(session, row.session_id, criterion, now=row.received_at)


def _replay(session: Session, session_id: str, criterion: sa.ColumnElement[bool], *, now: datetime,
            closing: tuple[int, datetime] | None = None) -> None:
    eligible = (PendingClaudeObservation.session_id == session_id, criterion)
    # Keep the earliest trigger: buffered work identified before close must retain
    # its original timing when the worker finishes a large backlog after close.
    waiting = col(PendingClaudeObservation.replay_at)
    session.execute(sa.update(PendingClaudeObservation).where(
        *eligible, sa.or_(waiting.is_(None), waiting > now),
    ).values(replay_at=now))
    pending = session.exec(select(PendingClaudeObservation).where(*eligible).order_by(
        PendingClaudeObservation.at, PendingClaudeObservation.digest,
    ).limit(BATCH_SIZE)).all()
    if pending:
        _drain(session, session_id, pending, now=now, closing=closing)


def _drain(session: Session, session_id: str, pending: Sequence[PendingClaudeObservation], *, now: datetime,
           closing: tuple[int, datetime] | None = None) -> None:
    ordered = sorted(pending, key=lambda item: item.launch_seq)
    for launch_seq, items in groupby(ordered, key=lambda item: item.launch_seq):
        launch = session.get(FactoryEventRow, launch_seq)
        next_launch = session.scalar(select(FactoryEventRow.seq).where(
            FactoryEventRow.session_id == session_id, FactoryEventRow.seq > launch_seq,
            FactoryEventRow.kind == "session.launching", FactoryEventRow.source == "launcher",
        ).order_by(FactoryEventRow.seq).limit(1))
        _drain_launch(session, session_id, items, launch=launch, now=now, closing=closing, next_launch=next_launch)


def _drain_launch(session: Session, session_id: str, pending: Iterable[PendingClaudeObservation], *,
                  launch: FactoryEventRow | None, now: datetime, closing: tuple[int, datetime] | None = None,
                  next_launch: int | None = None) -> None:
    if launch is None or launch.session_id != session_id or launch.kind != "session.launching" or launch.source != "launcher":
        # The launch was removed before recovery; these receipts cannot be attributed.
        for item in pending:
            session.delete(item)
        return
    data = SessionLaunchingData.model_validate(launch.data)
    scope = SessionScope(
        db_uri=bound_db_uri(session), user_id=launch.user_id, project_id=launch.project_id,
        work_item_id=launch.work_item_id, harness="claude_code", flow_agent=data.flow_agent,
        launch_mode=data.launch_mode, launch_seq=launch.seq,
    )
    # These facts were admitted under this launch's capability. No token is persisted or minted.
    capability = CapabilityRecord(purpose="telemetry", session_id=session_id, scope=scope)
    through_seq = next_launch - 1 if next_launch is not None else SQLITE_MAX
    for item in pending:
        matched = _write_if_matched(
            session, capability, Observation.model_validate(item.observation), item.replay_at or now, closing,
            through_seq=through_seq,
        )
        if matched or next_launch is not None or (item.expires_at is not None and item.expires_at <= now):
            session.delete(item)
        else:
            item.replay_at = None


def min_deadline(*deadlines: datetime | None) -> datetime | None:
    return min((at for at in deadlines if at is not None), default=None)


def next_observation_deadline(session: Session) -> datetime | None:
    pending = PendingClaudeObservation
    return min_deadline(*(session.scalar(select(column).where(column.is_not(None)).order_by(column).limit(1))
                          for column in (col(pending.replay_at), col(pending.expires_at))))


def drain_due_observations(session: Session, now: datetime) -> sa.Select | None:
    """Process one batch and identify sessions still waiting to reconcile their time claims."""
    pending = PendingClaudeObservation
    ready = sa.or_(col(pending.replay_at) <= now, col(pending.expires_at) <= now)
    # SQLite sorts a NULL replay_at first. PostgreSQL sorts it last unless told.
    replay_at = col(pending.replay_at).nulls_first() if on_postgresql(session) else pending.replay_at
    rows = session.exec(select(pending).where(ready).order_by(
        replay_at, pending.at, pending.digest,
    ).limit(BATCH_SIZE)).all()
    if not rows:
        return None
    by_session: dict[str, list[PendingClaudeObservation]] = {}
    for row in rows:
        by_session.setdefault(row.session_id, []).append(row)
    for session_id, items in by_session.items():
        _drain(session, session_id, items, now=now)
    return select(pending.session_id).where(ready) if len(rows) == BATCH_SIZE else None
