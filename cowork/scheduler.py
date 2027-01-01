from __future__ import annotations

import asyncio
import json
import random
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import TYPE_CHECKING, TypeVar
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError, InvalidRequestError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from cowork.agent_warmup import wait_for_agent_runtime
from cowork.common.datetime_utils import ensure_utc
from cowork.common.logger import get_logger, log_context
from cowork.db.scoped import (
    SYSTEM_SCOPE,
    MissingTenantScopeError,
    ScopedSession,
    scope_from_principal,
    unsafe_unscoped_session,
)
from cowork.db.units import FilesystemBusy, run_db, run_efs_unit
from cowork.handlers.turn_errors import MODEL_UNAVAILABLE_CODES, ZDR_RESTRICTED_CODE
from cowork.models.schedule import Schedule, ScheduleRun
from cowork.schedule_lifecycle import ACCOUNT_MISSING, ScheduleConflict, ScheduleEvent, account_missing, apply
from cowork.schedule_timing import missed_slots, next_future_occurrence
from cowork.schemas.schedules import AttemptOutcome, Cadence, RunStatus, RunTrigger, resolve_schedule_model
from cowork.services.schedules import (
    run_status,
    settle_answered_run,
    AbandonedTurn,
    ScheduleBusy,
    ScheduleGone,
    ScheduleRunService,
    ScheduleService,
    OrgRunsAtLimit,
    SlotAlreadyClaimed,
    count_settled_slot,
)
from cowork.streaming.liveness import MODEL_WAIT_PHASE
from cowork.streaming.backend import get_backend
from cowork.streaming.cancellation import request_cancel
from cowork.streaming.registry import ServerShuttingDown, registry
from cowork.streaming.turn_claim import TurnClaimUnavailable

if TYPE_CHECKING:
    from cowork.principal import Principal

logger = get_logger(__name__)

T = TypeVar("T")

_POLL_INTERVAL_SECONDS = 30
# A turn that runs in a pod is already bounded by scratchpad-controller's
# hard_turn_timeout_seconds, counted from when the controller takes the job
# and including the pod's start. On that backend the run's own bound sits above
# it by the time spent before the controller takes it: the gate, key mints and
# the queue wait. The two services share no config, so keep this in step with
# that setting by hand.
_REMOTE_TURN_BUDGET_SECONDS = 600
_REMOTE_SETUP_MARGIN_SECONDS = 300
# The width of Conversation.topic. A schedule's title has no limit, and a run's
# conversation is named after it.
_TOPIC_MAX_LENGTH = 255
# How long a run's last writes, its outcome and its finish, keep asking for a
# database connection while the pool is full. They must land: a run left at
# `running` stops its schedule firing until a restart, and an outcome never
# recorded leaves its slot due, so the slot would run a second time. Each try
# already waits POOL_TIMEOUT for a connection; the pause between tries only
# keeps a refusal that comes back at once from spinning. Its own value, not
# the run's time limit: how long a busy pool may hold the last writes has
# nothing to do with how long a turn may take.
_BOOKKEEPING_DEADLINE_SECONDS = 600
_BOOKKEEPING_RETRY_PAUSE_SECONDS = 1.0
# Slack, on top of a run's time limit and its last writes, before a booting
# replica may presume a run still at `running` dead (_orphaned_run_age_seconds).
_ORPHANED_RUN_SLACK_SECONDS = 10 * 60
# A run holds its claim this long unless its process renews it, which it does
# every _LEASE_RENEW_SECONDS for as long as the run lives. A run past its lease
# belongs to a process that died without recording how the run ended, so any
# replica's poll reaps it (_reap_lapsed_runs) within a lease and a poll.
_RUN_LEASE_SECONDS = 120
_LEASE_RENEW_SECONDS = 30
_LAPSED_RUN_ERROR = "Run was interrupted: the server running it stopped before it finished."
_scheduler_task: asyncio.Task | None = None
# Scheduled runs this process executes at once, cron and run-now alike
# (_Admission), when COWORK_SCHEDULED_RUNS_PER_PROCESS is unset. A due slot
# over the limit stays due for a later poll. On the desktop each run is an
# agent on the user's own machine, so the limit stays small. When turns run in
# sandbox pods the process only streams them; the controller runs 64 turns per
# replica, shared with interactive chat, and 2-4 server replicas each take 16.
_DESKTOP_RUNS_PER_PROCESS = 3
_HOSTED_RUNS_PER_PROCESS = 16
# The frames a turn writes before its agent can act, besides its failure: its
# start, and the learned memory it read while building the prompt. A failed
# turn whose stream holds nothing else failed before it acted. A progress
# frame counts only when it is the wait for the model's first answer.
_PRE_EXECUTION_EVENTS = frozenset({"response.created", "response.memory_read", "response.failed"})


def schedule_conversation_topic(title: str) -> str:
    """The topic of a run's conversation: the schedule's title, cut to fit."""
    return title[:_TOPIC_MAX_LENGTH]

# A run's error when its turn was refused because the server was shutting
# down. The run never started, so the schedule's own last_error is left alone.
_SHUTDOWN_RUN_ERROR = "Run did not start: the server was shutting down."
# A run's error when Redis could not say whether another run holds the turn's
# conversation (turn_claim.TurnClaimUnavailable), the 503 a client retries.
# The run never started either.
_CLAIM_UNAVAILABLE_RUN_ERROR = "Run did not start: Cowork was busy."
# A run's error when a shutdown cancelled it before it recorded its turn's
# outcome. Saved as failed, not success, so a cron slot it did not consume
# stays due.
_INTERRUPTED_RUN_ERROR = "Run was interrupted: the server shut down before it finished."
# The runs the poll loop started and nothing awaits. A shutdown waits for them
# (wait_for_scheduled_runs) so each run's last writes land before the process
# exits. A manual run belongs to its request instead. Uvicorn's request drain
# waits for that request only up to --timeout-graceful-shutdown, then cancels
# it, and the run is saved as interrupted (_INTERRUPTED_RUN_ERROR).
_scheduled_runs: set[asyncio.Task] = set()
_notice_retries: set[asyncio.Task] = set()

_RECURRING_CADENCES = {
    Cadence.every_15_minutes, Cadence.every_30_minutes, Cadence.hourly,
    Cadence.daily, Cadence.weekly, Cadence.weekdays, Cadence.monthly,
}

# A one-off may start up to this late on its own. At this lateness or more
# (the app was not running when its time came) it is marked missed, and runs
# only when the user presses Run now.
_ONCE_LATE_LIMIT = timedelta(hours=1)
# A recurring schedule that fell behind runs its latest missed slot once, when
# that slot is no older than this; every other missed slot is passed over.
_MISSED_RUN_LOOKBACK = timedelta(days=7)


def _advance_next_run_at(schedule: Schedule, session) -> None:
    if schedule.cadence == Cadence.once:
        apply(schedule, ScheduleEvent.one_off_ran)
        session.add(schedule)
        return

    if schedule.cadence not in _RECURRING_CADENCES:
        return

    schedule.next_run_at = next_future_occurrence(
        schedule.cadence,
        schedule.next_run_at,
        schedule.timezone,
        recurrence=schedule.recurrence,
    )
    session.add(schedule)


def _apply_success_write_back(
    schedule: Schedule,
    run_service: ScheduleRunService,
    conversation_id: UUID | None,
    session,
) -> None:
    """Stage the bookkeeping for a run that completed: last run time, the
    pointer to the conversation it produced, and a clean error slate.

    The user can delete this chat while the run is still going, so check
    before pointing the schedule back at it. Staged only — the caller owns
    the commit, and its IntegrityError retry re-runs this with no
    conversation when the delete wins the race anyway.
    """
    schedule.last_run_at = datetime.now(timezone.utc)
    schedule.last_result_conversation_id = run_service.still_exists(conversation_id)
    schedule.last_error = None
    session.add(schedule)


def _handle_missed_runs(session) -> None:
    """Bring every schedule that fell behind up to date (_catch_up).

    A schedule with a run in flight is left alone: its slot is not done until
    that run ends, and the next poll then sees every slot that passed
    meanwhile.
    """
    now = datetime.now(timezone.utc)
    run_service = ScheduleRunService(session)
    for schedule in ScheduleService(session).list_schedules():
        if not schedule.enabled:
            continue
        next_run = ensure_utc(schedule.next_run_at)
        if next_run > now:
            continue
        if run_service.has_active_run(schedule.id):
            continue
        _catch_up(session, schedule, now)
    session.commit()


def _catch_up(session: ScopedSession, schedule: Schedule, now: datetime) -> None:
    """Bring one schedule that fell behind up to date. Staged: the caller
    commits.

    A recurring schedule moves its slot to the latest missed one inside the
    lookback, which the due-check then runs once, or past now when there is
    none; the slots passed over are added to `missed_runs`. A one-off at or
    past the late limit is marked missed. The write is conditional on the slot
    this read, so another replica bringing the same schedule up to date counts
    nothing twice.
    """
    seen = schedule.next_run_at
    next_run = ensure_utc(seen)
    if schedule.cadence == Cadence.once:
        if now - next_run < _ONCE_LATE_LIMIT:
            return
        moved = dict(enabled=False, missed_at=now)
        count = 1
    elif schedule.cadence in _RECURRING_CADENCES:
        missed = missed_slots(
            schedule.cadence, next_run, schedule.timezone, now=now, lookback=_MISSED_RUN_LOOKBACK,
            recurrence=schedule.recurrence,
        )
        if not missed.skipped:
            # At most one slot is overdue, and it is recent: the due-check runs it.
            return
        moved = dict(next_run_at=missed.run or missed.future)
        count = missed.skipped
    else:
        return
    landed = unsafe_unscoped_session(session).execute(
        sa.update(Schedule)
        .where(Schedule.id == schedule.id, Schedule.next_run_at == seen, Schedule.enabled == sa.true())
        .values(missed_runs=Schedule.missed_runs + count, **moved)
        .execution_options(synchronize_session=False)
    ).rowcount
    if landed:
        logger.info("Passed over %s missed schedule slot(s)", count, extra=log_context(schedule_id=schedule.id))


def _principal_for_schedule(schedule: Schedule) -> Principal | None:
    """Service principal for a scheduled run, derived from the schedule row.

    Delegates to `service_principal_for` from the scoped module, which decides
    whether schedules are partitioned (org mode, or personal schedules on a
    trusted-identity deployment). The custom error message below wraps it with
    schedule-specific context.
    """
    from cowork.db.scoped import service_principal_for

    try:
        return service_principal_for(schedule.org_id, schedule.created_by)
    except MissingTenantScopeError:
        raise MissingTenantScopeError(
            f"schedule {schedule.id} is missing org_id/created_by; "
            "cannot resolve a service principal to run it as its creator"
        )


@dataclass(frozen=True)
class _ScheduledTurn:
    """What a run reads off its schedule before the turn starts."""

    principal: Principal | None
    title: str
    prompt: str
    model: str | None
    project_id: UUID | None
    disabled_connections: list[dict] | None = None
    timezone: str | None = None


@dataclass(frozen=True)
class DueSlot:
    """A schedule due to run, and the cron slot its run claims."""

    schedule_id: UUID
    slot_at: datetime


def _runs_per_process() -> int:
    """How many scheduled runs this process executes at once: the setting
    when one is given, otherwise by where turns run."""
    from cowork.common.settings.app_settings import get_app_settings

    configured = get_app_settings().scheduled_runs_per_process
    if configured is not None:
        return configured
    return _HOSTED_RUNS_PER_PROCESS if get_backend() == "redis" else _DESKTOP_RUNS_PER_PROCESS


def _org_run_limit() -> int | None:
    """How many scheduled runs one organization may have going at once,
    across every replica (ScheduleRunService.org_runs_in_flight).
    The process limit bounds one pod's load across all organizations; this
    keeps one organization's burst from taking every replica's places."""
    from cowork.common.settings.app_settings import get_app_settings

    return get_app_settings().scheduled_runs_per_org


class _Admission:
    """Scheduled runs this process executes at once, cron and run-now alike.

    Each process keeps its own count, so this bounds one process's load, not
    the fleet's. Run-now reserves its place from a request thread, so the
    count is guarded by a lock. ``limit`` is read at each reservation.
    """

    def __init__(self, limit: Callable[[], int]) -> None:
        self._limit = limit
        self._lock = threading.Lock()
        self._held = 0

    def reserve(self) -> bool:
        """Take a place, or False when every place is taken."""
        limit = self._limit()
        with self._lock:
            if self._held >= limit:
                return False
            self._held += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._held = max(self._held - 1, 0)

    @property
    def held(self) -> int:
        with self._lock:
            return self._held


_admission = _Admission(_runs_per_process)
_active_run_ids: set[UUID] = set()
_active_run_lock = threading.Lock()


async def run_admitted(schedule_id: UUID, *, agent_warmup: asyncio.Task | None = None, **kwargs) -> None:
    """execute_schedule for a run that already reserved its place, giving the
    place back when the run ends."""
    try:
        await wait_for_agent_runtime(agent_warmup)
        await execute_schedule(schedule_id, **kwargs)
    finally:
        _admission.release()


def reserve_run_place() -> bool:
    """Reserve a place for a run-now, or False when this process is already
    running as many scheduled runs as it allows. A True must be followed by
    run_admitted, or by release_run_place when the run is not started."""
    return _admission.reserve()


def release_run_place() -> None:
    _admission.release()


class RunClaimLost(Exception):
    """Another replica reaped this run before its turn started, so the slot
    may run there; this run must not start its turn."""


@dataclass(frozen=True)
class _RunOutcome:
    """How a finished turn is recorded on its run."""

    status: RunStatus | None = None
    error: str | None = None


@dataclass(frozen=True)
class _TurnFailure:
    """What a turn's failure frame told the user."""

    message: str | None = None
    # The failure frame's code, and the failed turn's saved answer, which
    # anchors deleting the turn.
    code: str | None = None
    assistant_message_id: str | None = None


@dataclass(frozen=True)
class _TurnEvidence:
    """How the turn that just ended went: its terminal reason, whether its
    stream shows anything the agent did, and what its last failure frame told
    the user."""

    reason: str | None
    acted: bool
    shutdown_interrupted: bool = False
    failure: _TurnFailure | None = None
    # Why a turn that ended on its own stopped early (anton's `ended_by`).
    stopped_by: str | None = None
    # What the turn handed the browser to a person for (its hand-over's
    # reason), when it did. A scheduled run has nobody to take it.
    handed_over: str | None = None
    # One entry per change the agent asked approval for that went unapproved:
    # the change in a line, or "" where the card gave none.
    refused_writes: tuple[str, ...] = ()
    blocked_connector: str | None = None
    # The database connections the producer granted the turn, as {id, name};
    # None when the turn never learned what it may use (RunHandle.datasource_grants).
    datasource_grants: list[dict] | None = None


@dataclass(frozen=True)
class _AttemptEnd:
    """How a run's turn ended, by what is known of its execution, and what to
    tell the user about it."""

    outcome: AttemptOutcome
    error: str | None = None
    failure: _TurnFailure | None = None


_INTERRUPTED_TURN_ERROR = (
    "Run was interrupted before it finished. Some of its actions may have completed — "
    "open the run to check before running it again."
)
_FAILED_DURING_ERROR = "Run did not complete — open the run's task for details."
_FAILED_BEFORE_ERROR = "Run failed before it started work — open the run's task for details."
_EVIDENCE_READ_TIMEOUT_SECONDS = 5

_UNCERTAIN_ERROR = (
    "Run ended without a record of how it finished. Open the run to check what it did "
    "before running it again."
)


# The limits a turn can stop at, by the setting that controls each. In chat
# the agent asks "Keep going?" there; a scheduled run has nobody to answer.
_LIMIT_ERRORS = {
    "round_cap": (
        "Run reached its step limit and stopped before it finished. "
        "Raise Max Steps per Task in Settings to let it do more."
    ),
    "spend_ceiling": (
        "Run reached its token limit and stopped before it finished. "
        "Raise Max Tokens per Task in Settings to let it do more."
    ),
    "handback_budget": (
        "Run used all its automatic continuations and stopped before it finished. "
        "Raise Max Auto-Continues in Settings to let it do more."
    ),
}


def _hand_over_error(reason: str) -> str:
    return (
        f"Run needed someone in the browser and stopped there: {reason} "
        "A scheduled run has nobody to do that. Check the task's connections and sign-ins, then run it again."
    )


_WRITES_REFUSED_ERROR = (
    "Run stopped short: a change needed approval, and nobody approved it while the run waited, "
    "so it wasn't made. Open the run to see the change, then run the task now and approve it there."
)
# Each change is already capped by anton to its first few paths; this bounds
# a run that refused several.
_REFUSED_WRITES_MAX_CHARS = 400


def _writes_refused_error(refused: tuple[str, ...]) -> str:
    """The refused-write error, naming each change whose card said what it was."""
    named = [change for change in refused if change]
    if not named:
        return _WRITES_REFUSED_ERROR
    changes = "; ".join(named)
    if len(changes) > _REFUSED_WRITES_MAX_CHARS:
        changes = changes[: _REFUSED_WRITES_MAX_CHARS - 1].rstrip() + "…"
    made = "it wasn't made" if len(refused) == 1 else "they weren't made"
    return (
        f"Run stopped short: it needed approval to {changes}, and nobody approved it while the run waited, "
        f"so {made}. Open the run to see the change, then run the task now and approve it there."
    )


def _classify(evidence: _TurnEvidence) -> _AttemptEnd:
    """What the turn's ending says about whether its agent acted, and what to
    tell the user: the turn's own failure text when it gave one. When in doubt
    it says the agent may have acted."""
    reason = evidence.reason
    if reason == "completed":
        if evidence.handed_over is not None:
            # The agent ends its turn once nobody takes the browser, so the
            # turn reads as finished though its work stopped at that step.
            return _AttemptEnd(outcome=AttemptOutcome.failed_during_execution, error=_hand_over_error(evidence.handed_over))
        if evidence.refused_writes:
            # Ranked above a limit: a lost write is the bigger surprise.
            return _AttemptEnd(
                outcome=AttemptOutcome.writes_refused, error=_writes_refused_error(evidence.refused_writes),
            )
        if evidence.blocked_connector is not None:
            return _AttemptEnd(
                outcome=AttemptOutcome.connector_blocked,
                error=f"This task needed an excluded connector: {evidence.blocked_connector}. "
                "Change the task's connector settings to allow it.",
            )
        limit_error = _LIMIT_ERRORS.get(evidence.stopped_by or "")
        if limit_error:
            return _AttemptEnd(outcome=AttemptOutcome.stopped_at_limit, error=limit_error)
        if evidence.stopped_by == "partial_refusal":
            return _AttemptEnd(outcome=AttemptOutcome.partial_refusal)
        if evidence.stopped_by == "task_refused":
            return _AttemptEnd(
                outcome=AttemptOutcome.task_refused,
                error="The assistant declined this task. Open the conversation for details.",
            )
        if evidence.stopped_by == "question_unanswered":
            return _AttemptEnd(
                outcome=AttemptOutcome.waiting_for_user,
                error="Open the run’s conversation to reply and continue the task.",
            )
        return _AttemptEnd(outcome=AttemptOutcome.completed)
    if reason == "cancelled":
        return _AttemptEnd(outcome=AttemptOutcome.cancelled)
    if reason in ("interrupted", "restart"):
        return _AttemptEnd(outcome=AttemptOutcome.interrupted, error=_INTERRUPTED_TURN_ERROR)
    if reason is None:
        return _AttemptEnd(outcome=AttemptOutcome.uncertain, error=_UNCERTAIN_ERROR)
    failure = evidence.failure
    told = ((failure or _TurnFailure()).message or "").strip() or None
    if not evidence.acted:
        return _AttemptEnd(
            outcome=AttemptOutcome.failed_before_execution, error=told or _FAILED_BEFORE_ERROR, failure=failure,
        )
    return _AttemptEnd(
        outcome=AttemptOutcome.failed_during_execution, error=told or _FAILED_DURING_ERROR, failure=failure,
    )


def _create_run(
    session: ScopedSession, *, schedule_id: UUID, is_manual: bool, slot_at: datetime | None,
    trial: bool = False,
) -> UUID | None:
    run_service = ScheduleRunService(session)
    org_limit = None if is_manual else _org_run_limit()
    # A poll only nominates a slot. Serialize the final check with pause
    # and edit until create_run commits the claim.
    if not is_manual and slot_at is not None:
        polled = session.get(Schedule, schedule_id)
        if org_limit is not None and polled is not None and polled.org_id is not None:
            # Before the schedule's row: Run now locks in this order too.
            run_service.lock_org_runs(polled.org_id)
        schedule = ScheduleService(session).lock_schedule(schedule_id)
        if schedule is None:
            raise ScheduleGone(f"schedule {schedule_id} was deleted before its run")
        if not schedule.enabled or ensure_utc(schedule.next_run_at) != ensure_utc(slot_at):
            return None
    # A cron run waits for its organization's place, counted in the insert's
    # transaction so replicas can't overshoot together. Run now is checked by
    # its request instead (org_runs_full), and refused with a reason.
    return run_service.create_run(
        schedule_id, is_manual=is_manual, slot_at=slot_at, lease_seconds=_RUN_LEASE_SECONDS,
        org_limit=org_limit, trial=trial,
    ).id


def claim_manual_run(session: ScopedSession, schedule_id: UUID, *, trial: bool = False) -> UUID:
    """Insert a Run now's run row, leased, before the request answers. Raises
    ScheduleBusy when the schedule already has a run going, so two presses,
    or a press racing a cron claim, start one run. The run is then executed
    with ``execute_schedule(run_id=...)``; if that never starts, the lease
    lapses and a poll reaps it. Raises OrgRunsAtLimit when the schedule's
    organization is at its limit, counted in the same transaction."""
    return ScheduleRunService(session).create_run(
        schedule_id, is_manual=True, lease_seconds=_RUN_LEASE_SECONDS,
        org_limit=_org_run_limit(), trial=trial,
    ).id


def abandon_manual_run(session: ScopedSession, run_id: UUID, error: str) -> None:
    """Finish a claimed Run now whose request failed before handing it off."""
    ScheduleRunService(session).finish_run(run_id, error=error, outcome=AttemptOutcome.failed_before_execution)


def org_runs_full(session: ScopedSession, schedule: Schedule) -> bool:
    """Whether the schedule's organization already has as many scheduled runs
    going as it may. Always False for a desktop schedule, which has none."""
    limit = _org_run_limit()
    if schedule.org_id is None or limit is None:
        return False
    return ScheduleRunService(session).org_runs_in_flight(schedule.org_id) >= limit


def _renew_run_lease(session: ScopedSession, *, run_id: UUID) -> bool | None:
    return ScheduleRunService(session).renew_lease(run_id, _RUN_LEASE_SECONDS)


async def _renew_lease(run_id: UUID, *, schedule_id: UUID, lost: asyncio.Event | None = None) -> None:
    """Renew the run's lease until cancelled, so no replica reaps it while it
    lives. A renewal the pool refuses is tried again at the next interval. A
    run that is no longer `running` was reaped by another replica, and a run
    that is gone was deleted with its task; renewing stops there and ``lost``
    is set."""
    while True:
        await asyncio.sleep(_LEASE_RENEW_SECONDS)
        try:
            renewed = await run_db(partial(_renew_run_lease, run_id=run_id), scope=SYSTEM_SCOPE)
        except Exception:
            logger.warning(
                "Could not renew a scheduled run's lease; trying again",
                exc_info=True,
                extra=log_context(schedule_id=schedule_id),
            )
            continue
        if not renewed:
            logger.warning(
                ("A scheduled task was deleted; stopping its active run" if renewed is None
                 else "A scheduled run was finalized by another replica; stopping its turn"),
                extra=log_context(schedule_id=schedule_id),
            )
            if lost is not None:
                lost.set()
            return


def _read_schedule(session: ScopedSession, *, schedule_id: UUID) -> _ScheduledTurn:
    schedule = ScheduleService(session).get_schedule(schedule_id)
    if account_missing(schedule):
        # It can never run. Switch it off, else the unadvanced next_run_at
        # keeps the slot due and every poll re-fires the same failure. The
        # raise records the run as failed, with the reason.
        schedule.enabled = False
        session.add(schedule)
        session.commit()
        raise ScheduleConflict(ACCOUNT_MISSING)
    return _ScheduledTurn(
        # A scheduled run has no request, so it derives its tenant identity
        # from the schedule row. None in local mode.
        principal=_principal_for_schedule(schedule),
        title=schedule.title,
        prompt=schedule.prompt,
        model=schedule.model,
        project_id=schedule.project_id,
        disabled_connections=schedule.disabled_connections or None,
        timezone=schedule.timezone,
    )


def _link_conversation(
    session: ScopedSession, *, run_id: UUID, scheduled: _ScheduledTurn, conversation_id: UUID | None,
) -> UUID:
    """The run's conversation, created first when the caller made none, and
    recorded on the run before the turn starts. Refuses with RunClaimLost when
    another replica has reaped the run, since that replica may run its slot.

    The check before the conversation exists saves making one for a run
    already reaped. The link itself is the claim check that counts: it
    records the conversation only on a run still `running`
    (ScheduleRunService.set_run_conversation), so a reap that lands in
    between still stops the turn."""
    if not ScheduleRunService(session).still_running(run_id):
        raise RunClaimLost(f"run {run_id} was reaped before its turn started")
    created = conversation_id is None
    if conversation_id is None:
        from cowork.services.conversations import ConversationService

        # Conversation not pre-created by the caller (e.g. cron tick). Create
        # it under the schedule's OWN scope so org mode stamps the owning
        # org_id: the scheduler's SYSTEM_SCOPE is deliberately unscoped (it
        # scans every org), so creating through `session` would write an
        # invisible NULL-org row.
        from cowork.services.project_access import acting_for_standing_work

        conv_session = ScopedSession(
            unsafe_unscoped_session(session), scope_from_principal(scheduled.principal)
        )
        with acting_for_standing_work(conv_session.scope, scheduled.project_id):
            conversation_id = ConversationService(conv_session).create_conversation(
                topic=schedule_conversation_topic(scheduled.title),
                project_id=scheduled.project_id,
            ).id
    if not ScheduleRunService(session).set_run_conversation(run_id, conversation_id):
        if created:
            _delete_unstarted_conversation(session, scheduled=scheduled, conversation_id=conversation_id)
        raise RunClaimLost(f"run {run_id} was reaped before its turn started")
    return conversation_id


def _delete_unstarted_conversation(
    session: ScopedSession, *, scheduled: _ScheduledTurn, conversation_id: UUID,
    cleanup_project_files: bool = False,
) -> None:
    """Delete the conversation _link_conversation made for a run whose turn
    never started, so it is not left empty in its owner's list. Under the
    schedule's own scope, as it was created.

    Rows only by default: create_conversation makes no folder for it and the
    run attached nothing, and this runs in a database unit, where a call to a
    stalled file store would hold its connection and unit slot with no time
    limit. ``cleanup_project_files`` removes the conversation's folders too,
    for a conversation whose turn ran and was deleted
    (_discard_unstarted_conversation's ``turn_ran``)."""
    from cowork.services.conversations import ConversationService

    conv_session = ScopedSession(
        unsafe_unscoped_session(session), scope_from_principal(scheduled.principal)
    )
    ConversationService(conv_session).delete_conversation(
        conversation_id, cleanup_project_files=cleanup_project_files,
    )


async def _discard_unstarted_conversation(
    *, scheduled: _ScheduledTurn, conversation_id: UUID, schedule_id: UUID, turn_ran: bool = False,
) -> bool:
    """Delete the conversation a run made for a turn that never started
    (_delete_unstarted_conversation) in a unit of its own. True when it went;
    a failed delete is logged, and the run keeps its link to the conversation.

    ``turn_ran`` is for a refused fallback whose pinned turn ran and was then
    deleted. That turn may have staged files into the conversation's folder
    in its project, a cloud turn's copy of the project's files among them
    (stage_remote_workspace in cowork.handlers.responses), so the delete
    removes the folders and the copy's record too, in a unit on the file
    store's threads (run_efs_unit)."""
    unit = run_efs_unit if turn_ran else run_db
    try:
        await unit(
            partial(
                _delete_unstarted_conversation, scheduled=scheduled, conversation_id=conversation_id,
                cleanup_project_files=turn_ran,
            ),
            scope=SYSTEM_SCOPE,
        )
    except Exception:
        logger.warning(
            "Could not delete the empty conversation of a run that did not start",
            exc_info=True,
            extra=log_context(schedule_id=schedule_id, conversation_id=conversation_id),
        )
        return False
    return True


def _matches_slot(run: ScheduleRun, schedule: Schedule) -> bool:
    # Direct executions without a polled slot keep their existing behavior.
    return run.slot_at is None or ensure_utc(run.slot_at) == ensure_utc(schedule.next_run_at)


def _record_turn_outcome(
    session: ScopedSession, *, schedule_id: UUID, end: _AttemptEnd, is_manual: bool, conversation_id: UUID,
    shutdown_interrupted: bool = False,
    trial: bool = False,
    run_id: UUID, unavailable_model: str | None = None,
    datasource_grants: list[dict] | None = None,
) -> _RunOutcome:
    schedule_service = ScheduleService(session)
    run_service = ScheduleRunService(session)
    run = run_service.lock_running_run(run_id)
    if run is None:
        raise _LeaseLost()
    # Read again: the schedule may have changed while the turn ran.
    schedule = schedule_service.lock_schedule(schedule_id)
    if schedule is None:
        raise _LeaseLost()
    outcome = _RunOutcome()
    if end.outcome == AttemptOutcome.cancelled:
        outcome = _RunOutcome(status=RunStatus.cancelled)
        logger.info("Schedule run cancelled", extra={"event": "schedule_cancelled", "schedule_id": schedule_id})
    elif run_status(end.outcome) != RunStatus.success:
        # Any other ending is a failure, an uncertain one included: a turn
        # with no record of how it ended is not a success anyone can vouch
        # for, so it does not end a failure streak. An unreadable record
        # also says nothing about the task, and auto-pause is for tasks that keep
        # failing. A run stopped at a limit is left out of the streak for the
        # same reason: it worked as far as its settings allowed.
        outcome = _RunOutcome(status=RunStatus.failed, error=end.error or _FAILED_DURING_ERROR)
        schedule.last_error = outcome.error
        session.add(schedule)
    else:
        _apply_success_write_back(schedule, run_service, conversation_id, session)

    def settle(schedule: Schedule) -> None:
        # Consume the claimed slot even on cancellation, but never advance
        # a replacement occurrence that the user saved during the turn.
        if not is_manual and _matches_slot(run, schedule):
            _advance_next_run_at(schedule, session)
            if (
                outcome.status == RunStatus.failed
                # A run waiting on its owner says nothing about whether the
                # task works: they are told each time and can answer.
                and end.outcome not in {AttemptOutcome.uncertain, AttemptOutcome.waiting_for_user}
                and not shutdown_interrupted
            ):
                count_settled_slot(session, schedule_id, failed=True)
        if trial:
            # A trial tries the task out: it leaves the streak and a one-off's
            # own time as they were.
            return
        if outcome.status is None:
            # A success of either kind ends the failure streak.
            count_settled_slot(session, schedule_id, failed=False)
        if (
            is_manual and schedule.cadence == Cadence.once
            and schedule.missed_at is not None and run_status(end.outcome) == RunStatus.success
        ):
            # Older rows can have both missed_at and paused_at. A successful
            # Run now consumes their missed occurrence too.
            apply(schedule, ScheduleEvent.one_off_ran)
            session.add(schedule)

    settle(schedule)
    run_service.finish_run(
        run_id, conversation_id=conversation_id, error=outcome.error,
        outcome=end.outcome, unavailable_model=unavailable_model, commit=False,
        datasource_grants=datasource_grants,
        teams_delivery=(
            None if trial or end.outcome == AttemptOutcome.cancelled
            else _teams_delivery_owed(bool(schedule.deliver_to_teams))
        ),
    )
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        if conversation_id is None:
            raise
        # Reacquire the run lock after rollback; a reaper may have won it.
        return _record_turn_outcome(
            session, schedule_id=schedule_id, end=end, is_manual=is_manual,
            conversation_id=None, trial=trial, shutdown_interrupted=shutdown_interrupted, run_id=run_id,
            unavailable_model=unavailable_model, datasource_grants=datasource_grants,
        )
    return outcome


def _record_schedule_error(
    session: ScopedSession, *, schedule_id: UUID, error: str, consume_slot: bool, counts_toward_streak: bool = True,
    run_id: UUID, outcome: AttemptOutcome | None = None, unavailable_model: str | None = None,
    teams_owed: bool = False,
) -> bool:
    """Record a run's error on its schedule. Returns whether it consumed the
    cron slot. ``counts_toward_streak`` False (an uncertain ending) uses the
    slot up without extending the failure streak. ``teams_owed``: its owner
    is told in Teams, when the schedule asks."""
    service = ScheduleRunService(session)
    run = service.lock_running_run(run_id)
    if run is None:
        raise _LeaseLost()
    schedule = ScheduleService(session).lock_schedule(schedule_id)
    if schedule is None:
        raise _LeaseLost()
    schedule.last_error = error
    session.add(schedule)
    # A run that disabled its schedule has already stopped the re-fire. So has
    # a pause during the run; the run then gives its slot back
    # (execute_schedule), so a resumed schedule can claim the slot it left due.
    consumed = consume_slot and schedule.enabled and _matches_slot(run, schedule)
    if consumed:
        _advance_next_run_at(schedule, session)
        # Only a cron run consumes its slot, so this is a cron slot settling
        # failed.
        if counts_toward_streak:
            count_settled_slot(session, schedule_id, failed=True)
    service.finish_run(
        run_id, error=error, outcome=outcome, release_slot=not consumed, unavailable_model=unavailable_model, commit=False,
        teams_delivery=_teams_delivery_owed(bool(schedule.deliver_to_teams)) if teams_owed else None,
    )
    return consumed


def _finish_run(
    session: ScopedSession, *, run_id: UUID, conversation_id: UUID | None, error: str | None,
    release_slot: bool = False, outcome: AttemptOutcome | None = None, unavailable_model: str | None = None,
    datasource_grants: list[dict] | None = None,
) -> None:
    ScheduleRunService(session).finish_run(
        run_id, conversation_id=conversation_id, error=error, release_slot=release_slot,
        outcome=outcome, unavailable_model=unavailable_model, datasource_grants=datasource_grants,
    )


async def _until_it_lands(unit: Callable[[ScopedSession], T], *, schedule_id: UUID) -> T:
    """Run one of a run's last bookkeeping units, trying again while no
    database connection frees, for up to _BOOKKEEPING_DEADLINE_SECONDS.

    A unit refused for a full pool never ran (cowork.db.units.run_db), so
    trying again cannot write anything twice.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _BOOKKEEPING_DEADLINE_SECONDS
    while True:
        try:
            return await run_db(unit, scope=SYSTEM_SCOPE)
        except PoolTimeoutError:
            if loop.time() >= deadline:
                raise
            logger.warning(
                "No database connection freed to record scheduled run; trying again",
                extra=log_context(schedule_id=schedule_id)
            )
            await asyncio.sleep(_BOOKKEEPING_RETRY_PAUSE_SECONDS)


async def execute_schedule(
    schedule_id: UUID, *, is_manual: bool = False, conversation_id: UUID | None = None,
    slot_at: datetime | None = None, run_id: UUID | None = None, trial: bool = False,
    trigger: RunTrigger | None = None,
) -> None:
    if trigger is None:
        if trial and not is_manual:
            raise ValueError("A cron run cannot be a trial")
        trigger = RunTrigger.trial if trial else (RunTrigger.manual if is_manual else RunTrigger.cron)
    else:
        trigger = RunTrigger(trigger)
        if (is_manual and trigger == RunTrigger.cron) or (trial and trigger != RunTrigger.trial):
            raise ValueError("Conflicting run trigger")
    await _execute_schedule(schedule_id, trigger=trigger, conversation_id=conversation_id,
                            slot_at=slot_at, run_id=run_id)


async def _execute_schedule(
    schedule_id: UUID, *, trigger: RunTrigger, conversation_id: UUID | None = None,
    slot_at: datetime | None = None, run_id: UUID | None = None,
) -> None:
    """Run one schedule's turn and record how it went.

    Each read and write is its own database unit, so the run holds no pooled
    connection across the permission check or while its turn runs, and a
    wait for a connection never stalls the event loop. A unit commits when
    it ends, so a failure in one leaves the earlier ones written. The last
    outcome write finalizes the run in the same locked transaction. The
    final cleanup write is idempotent. Both retry while the pool is full
    (_until_it_lands).

    A cron run names its slot (``slot_at``), and inserting its run row claims
    that slot: when another replica's poll already started it, this run
    returns without doing anything. A run that leaves its slot due, because
    its turn never started or a shutdown cut it, gives the slot back, so the
    next poll can claim it again.

    A Run now passes the ``run_id`` its request already claimed
    (claim_manual_run), so the press and its run are one claim.

    A ``trial`` run tries the task out and leaves the failure streak unchanged.
    """
    is_manual = trigger != RunTrigger.cron
    trial = trigger == RunTrigger.trial
    from cowork.handlers.responses import ResponsesHandler
    from cowork.schemas.responses import ResponsesRequest
    from cowork.services.model_list_refresh import refresh_saved_model_list_if_stale
    from cowork.services.product_permissions import (
        ProductPermissionUnavailable,
        report_permission_unavailable,
        require_product_permission,
    )

    try:
        run_id = run_id or await run_db(
            partial(
                _create_run, schedule_id=schedule_id, is_manual=is_manual, slot_at=slot_at,
                trial=trial,
            ),
            scope=SYSTEM_SCOPE,
        )
        if run_id is None:
            return  # Paused or retimed since the poll.
    except PoolTimeoutError:
        # Nothing was written, so nothing is left at `running`: a cron slot
        # stays due and the next poll starts it.
        logger.warning(
            "No database connection freed to start scheduled run",
            extra=log_context(schedule_id=schedule_id)
        )
        return
    except SlotAlreadyClaimed:
        logger.info(
            "Schedule slot already started by another replica",
            extra=log_context(schedule_id=schedule_id),
        )
        return
    except ScheduleBusy:
        # A Run now (or another replica's run) holds the schedule. Nothing
        # was written, so a cron slot stays due for a later poll.
        logger.info(
            "Schedule already has a run going; not starting another",
            extra=log_context(schedule_id=schedule_id),
        )
        return
    except OrgRunsAtLimit:
        # Nothing was written: the slot stays due, unclaimed, for a later poll.
        logger.info(
            "Organization at its scheduled-run limit; the slot waits for a later poll",
            extra=log_context(schedule_id=schedule_id),
        )
        return
    except ScheduleGone:
        # Deleted between the poll that found it due and this insert. Nothing
        # was written, and there is nothing left to run.
        logger.warning(
            "Schedule was deleted before its run started; no run is recorded",
            extra={"event": "schedule_run_dropped", **log_context(schedule_id=schedule_id)},
        )
        return

    with _active_run_lock:
        _active_run_ids.add(run_id)
    lease_lost = asyncio.Event()
    lease = asyncio.create_task(_renew_lease(run_id, schedule_id=schedule_id, lost=lease_lost))
    slot_consumed = False
    error: str | None = None
    outcome: AttemptOutcome | None = None
    # The task's pinned model, when it could not be served and the run used
    # the account default instead.
    unavailable_model: str | None = None
    # What the run's turn was granted; None until a turn learned it.
    datasource_grants: list[dict] | None = None
    created_conversation = conversation_id is None
    turn_started = False
    timed_out = False
    end: _AttemptEnd | None = None
    shutdown_interrupted = False
    shutdown_failed = False
    scheduled: _ScheduledTurn | None = None
    # Set once the run's ending is recorded: True finished, False didn't, and
    # None sends no push (_push_run_ending).
    push_succeeded: bool | None = None
    try:
        scheduled = await run_db(partial(_read_schedule, schedule_id=schedule_id), scope=SYSTEM_SCOPE)

        await require_product_permission(scope_from_principal(scheduled.principal), "product.execute")
        # Nobody picked this run's model: resolve it against a fresh model list (zero data retention, rules).
        await refresh_saved_model_list_if_stale(scope_from_principal(scheduled.principal))

        conversation_id = await run_db(
            partial(_link_conversation, run_id=run_id, scheduled=scheduled, conversation_id=conversation_id),
            scope=SYSTEM_SCOPE,
        )

        # Stamp the run's identity on the Langfuse trace (existing pass-through
        # seam) so incident forensics don't have to reconstruct which schedule/
        # trigger produced a turn from timestamps.
        request = ResponsesRequest(
            # `schedule.model` is the "default" sentinel for every task the UI
            # creates, not a servable id. Resolve it to None so the harness
            # applies the account's configured default models instead of
            # overriding every role with the literal string (ENG-2353).
            input=scheduled.prompt,
            model=resolve_schedule_model(scheduled.model),
            stream=True,
            disabled_connections=scheduled.disabled_connections,
            conversation=str(conversation_id),
            trace_tags=["scheduled_task", f"trigger:{trigger.value}"],
            trace_metadata={
                "schedule_id": str(schedule_id),
                "schedule_run_id": str(run_id),
                "trigger_type": trigger.value,
            },
        )
        async def _drain_run(turn_request: ResponsesRequest) -> None:
            nonlocal turn_started, unavailable_model, end
            # The schedule-derived principal is what lets the turn (and the
            # remote backend's per-tenant key mint) run in org mode with no
            # request in flight. The handler opens its own short sessions.
            stream = await ResponsesHandler(
                principal=scheduled.principal, interactive=False, schedule_id=str(schedule_id),
                schedule_timezone=scheduled.timezone,
            ).handle(turn_request)
            # handle() returns once it has started the turn's producer, which
            # saves the question first. A refusal before that, such as the
            # vault restore's or the turn start's read, leaves nothing done.
            turn_started = True
            if turn_request is not request:
                unavailable_model = request.model
                end = None
            async for _ in stream:
                pass

        limit = _run_duration_limit()
        # One time limit covers the run, a fallback turn included.
        deadline = asyncio.get_running_loop().time() + limit
        try:
            lease_lost_first = await asyncio.wait_for(
                _drain_unless_lost(_drain_run(request), lease_lost), timeout=limit,
            )
        except asyncio.TimeoutError as exc:
            # The timeout cancels only this drain. The turn runs detached in
            # the registry and would go on writing and publishing, so stop it.
            timed_out = True
            await _stop_timed_out_turn(str(conversation_id))
            raise RuntimeError(_duration_error(limit)) from exc
        except (ServerShuttingDown, TurnClaimUnavailable) as refused:
            # This replica is ending its turns for a shutdown, or Redis could
            # not answer the turn's claim, and the run's turn was refused
            # before it started: the 503 an HTTP client waits out and sends
            # again. Nothing ran, so the schedule keeps its last_error and its
            # failure streak, and _record_turn_outcome never consumes the cron
            # slot: it stays due for the next poll, on a replica still
            # serving. The finally below finishes the run row.
            outcome = AttemptOutcome.failed_before_execution
            if isinstance(refused, ServerShuttingDown):
                error = _SHUTDOWN_RUN_ERROR
                logger.info(
                    "Schedule run did not start; the server is shutting down",
                    extra=log_context(schedule_id=schedule_id, conversation_id=conversation_id),
                )
            else:
                error = _CLAIM_UNAVAILABLE_RUN_ERROR
                logger.warning(
                    "Schedule run did not start; Redis could not answer its turn's claim",
                    exc_info=refused,
                    extra={
                        "event": "schedule_run_claim_unavailable",
                        **log_context(schedule_id=schedule_id, conversation_id=conversation_id),
                    },
                )
            if created_conversation and await _discard_unstarted_conversation(
                scheduled=scheduled, conversation_id=conversation_id, schedule_id=schedule_id,
            ):
                conversation_id = None
            return

        if lease_lost_first:
            # Another replica reaped this run while its turn went on: it
            # presumed this process dead, failed the run and settled its slot.
            # Stop the turn, here and in its pod, and leave the run as the
            # reaper recorded it; recording it again would settle the slot a
            # second time.
            await _stop_reaped_turn(str(conversation_id))
            raise _LeaseLost()

        # A cancel or a producer failure closes the stream normally from the
        # consumer's side (the producer runs detached and even swallows its
        # own CancelledError, so handle.task.cancelled() stays False). The
        # buffer's records are the only truthful signal of how the turn ended
        # and whether its agent acted — without them every run is recorded as
        # success.
        evidence = await _run_evidence(str(conversation_id), scheduled)
        shutdown_interrupted = evidence.shutdown_interrupted
        datasource_grants = evidence.datasource_grants
        end = _classify(evidence)

        pinned = request.model
        if pinned is not None and _model_unavailable(end):
            # The pinned model can't be served, and the turn failed before it
            # acted. Run the prompt again on the account default in place of
            # the failed turn, within this same run, so a stale pin costs
            # the run its model rather than its work.
            logger.warning(
                "Scheduled run's model %s is unavailable; running it on the account default", pinned,
                extra=log_context(schedule_id=schedule_id, conversation_id=conversation_id),
            )
            failed_turn_deleted = await _drop_failed_turn_quietly(
                principal=scheduled.principal, conversation_id=conversation_id, failure=end.failure,
                schedule_id=schedule_id,
            )
            if end.failure.code == ZDR_RESTRICTED_CODE:
                # The default resolves from the saved list the refusal is refreshing; wait for it.
                from cowork.services import model_list_refresh

                refreshing = model_list_refresh.await_refresh_in_flight(scope_from_principal(scheduled.principal))
                if await _drain_unless_lost(refreshing, lease_lost):
                    # Reaped while waiting: no turn is running, and the reaper recorded the run.
                    raise _LeaseLost()
            remaining = max(deadline - asyncio.get_running_loop().time(), 0.0)
            fallback_ran = True
            try:
                lease_lost_first = await asyncio.wait_for(
                    _drain_unless_lost(_drain_run(request.model_copy(update={"model": None})), lease_lost),
                    timeout=remaining,
                )
            except asyncio.TimeoutError as exc:
                timed_out = True
                await _stop_timed_out_turn(str(conversation_id))
                raise RuntimeError(_duration_error(limit)) from exc
            except (ServerShuttingDown, TurnClaimUnavailable):
                # The fallback never started: retain the pinned failure, but
                # remove a new conversation if its only turn was deleted.
                fallback_ran = False
                lease_lost_first = False
                if created_conversation and failed_turn_deleted and await _discard_unstarted_conversation(
                    scheduled=scheduled, conversation_id=conversation_id, schedule_id=schedule_id,
                    turn_ran=True,
                ):
                    conversation_id = None
            if lease_lost_first:
                await _stop_reaped_turn(str(conversation_id))
                raise _LeaseLost()
            if fallback_ran:
                evidence = await _run_evidence(str(conversation_id), scheduled)
                shutdown_interrupted = evidence.shutdown_interrupted
                datasource_grants = evidence.datasource_grants
                end = _classify(evidence)

        outcome = end.outcome
        recorded = await _until_it_lands(
            partial(
                _record_turn_outcome, schedule_id=schedule_id, run_id=run_id, end=end,
                shutdown_interrupted=evidence.shutdown_interrupted,
                is_manual=is_manual, conversation_id=conversation_id, trial=trial,
                unavailable_model=unavailable_model, datasource_grants=datasource_grants,
            ),
            schedule_id=schedule_id,
        )
        error = recorded.error
        slot_consumed = not is_manual
        if run_status(end.outcome) == RunStatus.success:
            push_succeeded = True
        elif end.outcome != AttemptOutcome.cancelled:
            push_succeeded = False

    except _LeaseLost:
        # Recorded by the reaper; the finally leaves the run row alone.
        pass
    except RunClaimLost:
        # The lease ran out before the turn started, and another replica
        # reaped the run and gave its slot back. The slot belongs to whichever
        # poll claims it next, so this run records nothing on the schedule.
        error = _LAPSED_RUN_ERROR
        outcome = AttemptOutcome.failed_before_execution
        logger.warning(
            "Scheduled run lost its claim before its turn started",
            extra=log_context(schedule_id=schedule_id),
        )
    except asyncio.CancelledError:
        # A shutdown cut the run: Uvicorn's request drain cancels a manual
        # run's request at its bound, and the event loop's close cancels a
        # cron run still going. The finally saves it as failed.
        error = _INTERRUPTED_RUN_ERROR
        outcome = AttemptOutcome.interrupted if turn_started else AttemptOutcome.failed_before_execution
        # A run cut before its turn started did nothing, and its slot stays
        # due: nothing to tell its owner, as when a start is refused.
        shutdown_failed = turn_started
        raise
    except Exception as exc:
        # The ids travel as record attributes: a database error's sanitized
        # line keeps those and drops the message.
        logger.exception(
            "Schedule run failed: %s", str(exc),
            extra=log_context(schedule_id=schedule_id, conversation_id=conversation_id),
        )
        if isinstance(exc, ProductPermissionUnavailable):
            # The run's error is this answer; say why auth couldn't verify it.
            report_permission_unavailable(exc)
        if end is not None and run_status(end.outcome) == RunStatus.failed:
            # A bookkeeping failure must not erase an already observed failure.
            outcome = end.outcome
        elif timed_out:
            outcome = AttemptOutcome.interrupted
        elif not turn_started:
            outcome = AttemptOutcome.failed_before_execution
        else:
            # The turn was handed off and something failed around it: it may
            # have acted.
            outcome = AttemptOutcome.uncertain
        error = {
            AttemptOutcome.failed_before_execution: _FAILED_BEFORE_ERROR,
            AttemptOutcome.failed_during_execution: _FAILED_DURING_ERROR,
            AttemptOutcome.interrupted: _INTERRUPTED_TURN_ERROR,
        }.get(outcome, _UNCERTAIN_ERROR)
        if end is not None and end.error:
            error = end.error
        elif isinstance(exc, ScheduleConflict):
            error = str(exc)
        # A run that raised consumes its cron slot like one that failed inside
        # its turn. Left due, the next poll starts it again, and a failure that
        # repeats (a timeout, a revoked permission) re-fires every poll. A busy
        # pool, a busy file store or an auth outage before the turn starts is
        # the exception: it clears on its own, the agent has done nothing yet,
        # and skipping the slot would drop a daily or weekly occurrence over a
        # short blip. As on a shutdown, the empty conversation this run made
        # for its turn is deleted; the next poll makes its own.
        transient = not turn_started and isinstance(
            exc, (PoolTimeoutError, FilesystemBusy, ProductPermissionUnavailable)
        )
        if transient and created_conversation and conversation_id is not None:
            if await _discard_unstarted_conversation(
                scheduled=scheduled, conversation_id=conversation_id, schedule_id=schedule_id,
            ):
                conversation_id = None
        try:
            slot_consumed = await _until_it_lands(
                partial(
                    _record_schedule_error, schedule_id=schedule_id, run_id=run_id, outcome=outcome, error=error,
                    unavailable_model=unavailable_model,
                    # As push_succeeded below: a blip that leaves a cron slot due tells nobody yet.
                    teams_owed=trigger != RunTrigger.trial and not (transient and not is_manual),
                    consume_slot=not is_manual and not transient,
                    counts_toward_streak=(
                        outcome in {
                            AttemptOutcome.failed_before_execution,
                            AttemptOutcome.failed_during_execution,
                            AttemptOutcome.interrupted,
                            AttemptOutcome.stopped_at_limit,
                            AttemptOutcome.writes_refused,
                            AttemptOutcome.task_refused,
                            AttemptOutcome.connector_blocked,
                        }
                        and not shutdown_interrupted
                    ),
                ),
                schedule_id=schedule_id,
            )
            # A blip before the turn started leaves a cron slot due for the
            # next poll, which runs it again: nothing to tell anyone yet.
            if not (transient and not is_manual):
                push_succeeded = False
        except _LeaseLost:
            lease_lost.set()
        except Exception:
            logger.exception(
                "Failed to record the scheduled run's error",
                extra=log_context(schedule_id=schedule_id, conversation_id=conversation_id),
            )
    finally:
        lease.cancel()
        await asyncio.gather(lease, return_exceptions=True)
        try:
            # This write must always land or the run strands at `running` and
            # wedges the schedule. Its own unit starts clean, whatever failed
            # above. Skipped when another replica reaped the run: it recorded
            # how the run ended, and finishing it again could hand back a slot
            # the reaper settled.
            if not lease_lost.is_set():
                await _until_it_lands(
                    partial(
                        _finish_run, run_id=run_id, conversation_id=conversation_id,
                        error=error,
                        release_slot=slot_at is not None and not slot_consumed,
                        outcome=outcome, unavailable_model=unavailable_model,
                        datasource_grants=datasource_grants,
                    ),
                    schedule_id=schedule_id,
                )
        except Exception:
            logger.exception(
                "Failed to finish the run record",
                extra=log_context(schedule_id=schedule_id, conversation_id=conversation_id),
            )
        finally:
            with _active_run_lock:
                _active_run_ids.discard(run_id)
            if not lease_lost.is_set() and trigger != RunTrigger.trial:
                if push_succeeded is not None:
                    _push_run_ending(scheduled, conversation_id=conversation_id, succeeded=push_succeeded)
                    await _post_result_to_teams(
                        scheduled, run_id=run_id, conversation_id=conversation_id, succeeded=push_succeeded,
                    )
                if push_succeeded is not None or shutdown_failed:
                    await _post_run_notice(run_id, schedule_id=schedule_id)


def turn_ended(handle) -> None:
    """Called once when a turn's task is done (RunRegistry.start). A turn a
    person started may be their answer to a run that ended waiting on them."""
    lifecycle = handle.lifecycle
    if not lifecycle.interactive or lifecycle.discarded or lifecycle.shutting_down:
        return
    from cowork.services.push.dispatch import spawn

    spawn(_settle_answered_run(handle))


async def _settle_answered_run(handle) -> None:
    """Never raises: the reply's own turn is already saved."""
    try:
        from cowork.services.push.hooks import _terminal_reason

        if await _terminal_reason(handle) != "completed":
            return
        unit = partial(settle_answered_run, conversation_id=UUID(handle.conversation_id))
        await run_db(unit, scope=SYSTEM_SCOPE)
    except Exception:
        logger.warning(
            "Could not settle a scheduled run after its reply", exc_info=True,
            extra=log_context(conversation_id=handle.conversation_id),
        )


def _push_run_ending(
    scheduled: _ScheduledTurn | None, *, conversation_id: UUID | None, succeeded: bool,
) -> None:
    """Tell the schedule's owner on their phone how its run ended. Fire and
    forget: push never holds up or fails a run.

    Not for a trial: whoever tried the task out is watching it in the
    editor. Not for a run the user cancelled, one a shutdown cut (the process
    is going away; the run is reaped or retried elsewhere), one that lost its
    claim before its turn started (its slot runs again), or one another
    replica reaped (the reaper pushes, _reap_lapsed_runs). The callers leave
    ``succeeded`` None for those.
    """
    principal = scheduled.principal if scheduled is not None else None
    if principal is None:
        return
    try:
        from cowork.services.push.hooks import scheduled_run_ended

        scheduled_run_ended(
            org_id=principal.org_id, user_id=principal.user_id, schedule_name=scheduled.title,
            conversation_id=str(conversation_id) if conversation_id else None, succeeded=succeeded,
            zdr=_turn_zdr(conversation_id),
        )
    except Exception:
        logger.warning("Could not push a scheduled run's ending", exc_info=True, extra={"event": "push_schedule_failed"})


def _turn_zdr(conversation_id: UUID | None):
    """The ZDR state the run's turn read at its start (TurnLifecycle.zdr); None without one."""
    handle = registry.get(str(conversation_id)) if conversation_id else None
    return getattr(getattr(handle, "lifecycle", None), "zdr", None)


def _teams_delivery_owed(deliver_to_teams: bool) -> str | None:
    """``pending`` when a finished run's result is owed to Teams: the schedule asks and this install
    has a Teams bot."""
    if not deliver_to_teams:
        return None
    from cowork.services.connectors.teams.bot import running_bot
    from cowork.services.connectors.teams.delivery import PENDING

    return PENDING if running_bot() is not None else None


async def _post_result_to_teams(
    scheduled: _ScheduledTurn | None, *, run_id: UUID, conversation_id: UUID | None, succeeded: bool,
) -> None:
    """Post a finished run's result to its owner's Teams chat, or a short notice when it failed, when
    the run finished owing it. Fire and forget, like push: posting never holds up or fails a run; the
    run records how it went."""
    if scheduled is None:
        return
    from cowork.services.connectors.teams.bot import running_bot

    if running_bot() is None:
        # No Teams bot on this install (desktop, cloud): nothing to post with, nothing to record.
        return
    try:
        from cowork.services.connectors.teams.delivery import deliver_run_result, owed
        from cowork.services.push.dispatch import spawn

        # The write that finished the run read the schedule's current setting; the one this run
        # started with may have changed since.
        if not await asyncio.to_thread(owed, run_id):
            return
        spawn(deliver_run_result(
            run_id=run_id, user_id=scheduled.principal.user_id if scheduled.principal else None,
            conversation_id=conversation_id, title=scheduled.title, succeeded=succeeded,
        ))
    except Exception:
        logger.warning("Could not start posting a scheduled run's result to Teams", exc_info=True,
                       extra={"event": "teams_delivery_failed"})


def _push_reaped_run(push: ReapedRunPush) -> None:
    """Tell a reaped run's owner it didn't finish. Fire and forget."""
    try:
        from cowork.services.push.hooks import scheduled_run_ended

        scheduled_run_ended(
            org_id=push.org_id, user_id=push.user_id, schedule_name=push.schedule_name,
            conversation_id=push.conversation_id, succeeded=False,
        )
    except Exception:
        logger.warning("Could not push a reaped run's ending", exc_info=True, extra={"event": "push_schedule_failed"})


async def _post_run_notice(run_id: UUID, *, schedule_id: UUID) -> None:
    """Put the run's ending in its owner's inbox, if they asked to hear
    about it. Never holds up or fails a run.

    Same callers as _push_run_ending, and a run a shutdown cut mid-turn,
    which push skips. On every deployment: the inbox is how the desktop and
    self-hosted hear about a run, where there is no push.
    """
    try:
        from cowork.services.notices import post_scheduled_run_notice

        unit = partial(post_scheduled_run_notice, run_id=run_id)
        await run_db(unit, scope=SYSTEM_SCOPE)
    except PoolTimeoutError:
        # The run is already recorded. Let it release its scheduler slot
        # while the inbox write waits for a connection independently.
        retry = asyncio.create_task(_retry_run_notice(unit, schedule_id=schedule_id))
        _notice_retries.add(retry)
        retry.add_done_callback(_notice_retries.discard)
    except Exception:
        logger.warning("Could not post a scheduled run's notice", exc_info=True, extra={"event": "schedule_notice_failed"})


async def _retry_run_notice(unit: Callable[[ScopedSession], object], *, schedule_id: UUID) -> None:
    try:
        await _until_it_lands(unit, schedule_id=schedule_id)
    except Exception:
        logger.warning("Could not post a scheduled run's notice", exc_info=True, extra={"event": "schedule_notice_failed"})


async def wait_for_scheduled_notices(*, timeout_seconds: float) -> None:
    pending = [task for task in _notice_retries if not task.done()]
    if pending:
        await asyncio.wait(pending, timeout=timeout_seconds)


def post_reaped_run_notices(session: ScopedSession, run_ids: list[UUID]) -> None:
    """Post the notices for runs a reaper failed, inside its database unit.
    One run's failure to post never stops the others, or the reap."""
    from cowork.services.notices import post_scheduled_run_notice

    for run_id in run_ids:
        try:
            post_scheduled_run_notice(session, run_id=run_id)
        except Exception:
            session.rollback()
            logger.warning("Could not post a reaped run's notice", exc_info=True, extra={"event": "schedule_notice_failed"})


class _LeaseLost(Exception):
    """Another replica reaped this run while its turn was going."""


def _model_unavailable(end: _AttemptEnd) -> bool:
    """Whether the turn failed, before it acted, because its model can't be served."""
    return (
        end.outcome == AttemptOutcome.failed_before_execution
        and end.failure is not None
        and end.failure.code in MODEL_UNAVAILABLE_CODES
    )


def _drop_failed_turn(
    session: ScopedSession, *, principal: Principal | None, conversation_id: UUID, message_id: UUID,
) -> None:
    """Delete the failed turn, so the run's conversation holds its prompt once."""
    from cowork.services.conversations import ConversationService

    conv_session = ScopedSession(unsafe_unscoped_session(session), scope_from_principal(principal))
    ConversationService(conv_session).delete_turn(conversation_id, message_id)


async def _drop_failed_turn_quietly(
    *, principal: Principal | None, conversation_id: UUID, failure: _TurnFailure | None, schedule_id: UUID,
) -> bool:
    """Delete the failed turn before the fallback runs. The fallback matters
    more than a tidy transcript, so a failure here only logs and the fallback
    goes ahead after the failed turn instead of in its place. Return whether
    the turn was deleted, so a refused fallback can discard its empty chat."""
    answer = failure.assistant_message_id if failure else None
    if not answer:
        return False
    try:
        await run_db(
            partial(
                _drop_failed_turn, principal=principal, conversation_id=conversation_id,
                message_id=UUID(answer),
            ),
            scope=SYSTEM_SCOPE,
        )
    except Exception:
        logger.exception(
            "Could not delete the scheduled run's failed turn",
            extra=log_context(schedule_id=schedule_id, conversation_id=conversation_id),
        )
        return False
    return True


async def _drain_unless_lost(drain, lost: asyncio.Event) -> bool:
    """Follow the turn to its end, unless the run loses its lease first.
    Returns True when the lease went first; the turn is then still going and
    the caller stops it."""
    drain_task = asyncio.ensure_future(drain)
    lost_task = asyncio.ensure_future(lost.wait())
    try:
        done, _ = await asyncio.wait({drain_task, lost_task}, return_when=asyncio.FIRST_COMPLETED)
        if drain_task in done:
            drain_task.result()
            return False
        return True
    finally:
        for task in (drain_task, lost_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(drain_task, lost_task, return_exceptions=True)


async def _stop_scheduled_turn(conversation_id: str, *, why: str) -> None:
    """Stop a run's turn the way the Stop button does, saved as interrupted.

    A turn in a sandbox pod only stops when the controller sees its cancel
    flag; cancelling the local producer alone ends just our tail of it. The
    turn is marked timed out first, so it saves as interrupted, not as the
    user's own Stop. A failed flag write is logged, and the local cancel
    still runs; a pod turn then ends at the controller's own turn limit.
    """
    handle = registry.get(conversation_id)
    if handle is None or not handle.is_running:
        return
    handle.lifecycle.timed_out = True
    if get_backend() == "redis" or handle.lifecycle.identity.remote:
        try:
            await request_cancel(handle.lifecycle.identity.correlation_id)
        except Exception:
            logger.warning(
                "Could not flag a %s scheduled turn for cancellation", why,
                exc_info=True,
                extra=log_context(conversation_id=conversation_id),
            )
    await handle.cancel()


async def _stop_timed_out_turn(conversation_id: str) -> None:
    """Stop a turn its run gave up on at the run's time limit."""
    await _stop_scheduled_turn(conversation_id, why="timed-out")


async def _stop_reaped_turn(conversation_id: str) -> None:
    """Stop a turn whose run another replica reaped while it was going."""
    await _stop_scheduled_turn(conversation_id, why="reaped")


async def _cancel_abandoned_turn(abandoned: AbandonedTurn) -> None:
    """Ask the pod still running a reaped run's turn to stop, from any
    replica: the process that ran it died, so no local producer is left to
    cancel. A no-op on the in-process backend, where the turn died with its
    process.

    The turn index names a conversation's current turn, which is the run's
    only if it began while the run's process was alive. One that began before
    the run did is an older turn, already over. One that began after the
    process stopped renewing the run's lease, such as a person's own turn in
    the run's conversation, is not the run's. Both are left alone."""
    if get_backend() != "redis":
        return
    from cowork.streaming.turn_index import get_turn

    conversation_id = abandoned.conversation_id
    try:
        turn = await get_turn(conversation_id)
        if turn is None:
            return
        started = turn.started_at
        if started:
            if started < abandoned.run_started_at.timestamp() - _LEASE_RENEW_SECONDS:
                return
            # The process renewed the lease every _LEASE_RENEW_SECONDS while it
            # lived, so it was gone soon after its last renewal.
            last_renewed = abandoned.lease_expired_at.timestamp() - _RUN_LEASE_SECONDS
            if started > last_renewed + _LEASE_RENEW_SECONDS:
                return
        await request_cancel(turn.correlation_id)
        logger.warning(
            "Asked the pod running an abandoned scheduled turn to stop",
            extra=log_context(conversation_id=conversation_id),
        )
    except Exception:
        logger.warning(
            "Could not ask the pod running an abandoned scheduled turn to stop",
            exc_info=True,
            extra=log_context(conversation_id=conversation_id),
        )


async def _turn_terminal_reason(conversation_id: str) -> str | None:
    """Terminal reason ("completed" | "cancelled" | "error" | …) of the turn
    that just ended on this conversation, or None when unavailable.

    Only call after the turn's stream has been fully drained. The terminal
    record is authoritative; the local is_closed flag can lag its publication."""
    handle = registry.get(conversation_id)
    if handle is None:
        return None
    try:
        buffer = handle.buffer
        async with asyncio.timeout(_EVIDENCE_READ_TIMEOUT_SECONDS):
            async for rec in buffer.tail(max(buffer.latest_seq - 1, 0)):
                if rec.is_terminal:
                    return str(rec.data.get("reason") or "") or None
    except Exception:
        logger.exception(
            "Could not read conversation terminal state",
            extra=log_context(conversation_id=conversation_id)
        )
    return None


def _sse_frames(record) -> list[tuple[str, dict]]:
    """The event name and data of each frame in an SSE record."""
    sse = record.data.get("sse") if isinstance(record.data, dict) else None
    if not isinstance(sse, str):
        return []
    frames: list[tuple[str, dict]] = []
    for block in sse.split("\n\n"):
        event, data = None, {}
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                try:
                    parsed = json.loads(line[len("data:"):].strip())
                except ValueError:
                    parsed = None
                data = parsed if isinstance(parsed, dict) else {}
        if event:
            frames.append((event, data))
    return frames


def _frame_shows_action(event: str, data: dict) -> bool:
    if event in _PRE_EXECUTION_EVENTS:
        return False
    # The wait for the model's first answer, not anything the agent did.
    return not (event == "response.in_progress" and data.get("phase") == MODEL_WAIT_PHASE)


def _failure_from_frame(data: dict) -> _TurnFailure:
    """What a response.failed frame told the user."""
    message = data.get("error")
    code = data.get("code")
    message_id = data.get("assistant_message_id")
    return _TurnFailure(
        message=message if isinstance(message, str) and message.strip() else None,
        code=code if isinstance(code, str) else None,
        assistant_message_id=message_id if isinstance(message_id, str) else None,
    )


async def _turn_evidence(conversation_id: str) -> _TurnEvidence:
    """How the turn that just ended on this conversation went: its terminal
    reason (_turn_terminal_reason), and whether its agent acted."""
    reason = await _turn_terminal_reason(conversation_id)
    handle = registry.get(conversation_id)
    lifecycle = getattr(handle, "lifecycle", None)
    # Only an explicit shutdown marker excuses an interruption. A timeout
    # still counts even if shutdown began before we read the result.
    shutdown_interrupted = (
        reason in ("interrupted", "restart")
        and bool(getattr(lifecycle, "shutting_down", False))
        and not bool(getattr(lifecycle, "timed_out", False))
    )
    acted, failure = await _turn_activity(conversation_id)
    return _TurnEvidence(
        reason=reason,
        acted=acted,
        failure=failure,
        shutdown_interrupted=shutdown_interrupted,
        stopped_by=await _turn_stopped_by(conversation_id) if reason == "completed" else None,
        handed_over=await _turn_handed_over(conversation_id) if reason == "completed" else None,
        refused_writes=await _turn_refused_writes(conversation_id) if reason == "completed" else (),
    )


async def _run_evidence(conversation_id: str, scheduled: _ScheduledTurn) -> _TurnEvidence:
    """The turn's evidence, with the left-out connection a finished run
    reported it needed."""
    evidence = await _turn_evidence(conversation_id)
    grants = getattr(registry.get(conversation_id), "datasource_grants", None)
    if grants is not None:
        evidence = replace(evidence, datasource_grants=list(grants))
    if evidence.reason != "completed" or not scheduled.disabled_connections:
        return evidence
    blocked = await _turn_blocked_connector(conversation_id, scheduled.disabled_connections)
    return replace(evidence, blocked_connector=blocked)


async def _turn_blocked_connector(conversation_id: str, excluded: list[dict]) -> str | None:
    """The left-out connection the finished turn's agent last reported it
    needed, when it called no other tool afterwards.

    Read from the report call's own frames, as _turn_handed_over reads a
    hand-over: a tool's first frame names it and a later one holds its input.
    anton streams no result for this tool, so the call is checked against the
    task's exclusions here, as the tool checks it. A worker that does stream
    the result is read too."""
    from cowork.harnesses.anton_harness.schedule_connector_reporting import (
        REPORT_BLOCKED_CONNECTOR,
        reported_connector,
    )

    handle = registry.get(conversation_id)
    if handle is None:
        return None
    named: dict[str, str] = {}
    blocked_connector = None
    try:
        async with asyncio.timeout(_EVIDENCE_READ_TIMEOUT_SECONDS):
            async for record in handle.buffer.tail(0):
                if record.is_terminal:
                    break
                for event, data in _sse_frames(record):
                    call_id, content = data.get("tool_use_id"), data.get("content")
                    if event != "response.in_progress" or not isinstance(call_id, str) or not call_id:
                        continue
                    tool = data.get("tool_name")
                    if not tool and isinstance(content, str) and call_id not in named:
                        named[call_id] = tool = content
                        content = None
                    if tool and tool != REPORT_BLOCKED_CONNECTOR:
                        # The run continued using other tools after the report.
                        blocked_connector = None
                    if (tool or named.get(call_id)) != REPORT_BLOCKED_CONNECTOR:
                        continue
                    try:
                        report = json.loads(content or "")
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(report, dict):
                        continue
                    if tool:
                        name = report.get("blocked_connector")
                        if isinstance(name, str) and name:
                            blocked_connector = name
                    else:
                        blocked_connector = reported_connector(excluded, report) or blocked_connector
    except Exception:
        logger.exception("Could not read the scheduled turn's connector report", extra=log_context(conversation_id=conversation_id))
        return None
    return blocked_connector


async def _turn_stopped_by(conversation_id: str) -> str | None:
    """Why a turn that ended on its own stopped early, from its final
    response frame: a hand-back still ends `completed`, and only that frame's
    `incomplete` status says the work was not finished. None when the turn
    finished, or when the frame can't be read.

    Only call after the turn's stream has been fully drained."""
    handle = registry.get(conversation_id)
    if handle is None:
        return None
    stopped_by: str | None = None
    try:
        async with asyncio.timeout(_EVIDENCE_READ_TIMEOUT_SECONDS):
            async for rec in handle.buffer.tail(0):
                if rec.is_terminal:
                    break
                for event, data in _sse_frames(rec):
                    if event != "response.completed":
                        continue
                    response = data.get("response")
                    details = response.get("incomplete_details") if isinstance(response, dict) else None
                    reason = details.get("reason") if isinstance(details, dict) else None
                    stopped_by = reason if isinstance(reason, str) and reason else None
    except Exception:
        logger.exception(
            "Could not read how the turn's response ended",
            extra=log_context(conversation_id=conversation_id)
        )
        return None
    return stopped_by


# anton's browser tool, and its action that gives the browser to the person.
_BROWSER_TOOL = "browser"
_HAND_OVER_ACTION = "hand_to_user"
_HAND_OVER_DEFAULT_REASON = "This step needs you."


async def _turn_handed_over(conversation_id: str) -> str | None:
    """The reason of the last browser hand-over the turn's agent called, read
    from its tool frames: a tool's first frame names it and a later one holds
    its input. None when it called none, or when the frames can't be read.

    Only call after the turn's stream has been fully drained."""
    handle = registry.get(conversation_id)
    if handle is None:
        return None
    named: dict[str, str] = {}
    handed_over: str | None = None
    try:
        async with asyncio.timeout(_EVIDENCE_READ_TIMEOUT_SECONDS):
            async for rec in handle.buffer.tail(0):
                if rec.is_terminal:
                    break
                for event, data in _sse_frames(rec):
                    call_id, content = data.get("tool_use_id"), data.get("content")
                    if event != "response.in_progress" or not isinstance(call_id, str) or not isinstance(content, str):
                        continue
                    if call_id not in named:
                        named[call_id] = content
                        continue
                    if named[call_id] != _BROWSER_TOOL:
                        continue
                    try:
                        call = json.loads(content)
                    except ValueError:
                        continue
                    if isinstance(call, dict) and call.get("action") == _HAND_OVER_ACTION:
                        reason = call.get("reason")
                        handed_over = (
                            " ".join(reason.split()) if isinstance(reason, str) and reason.strip()
                            else _HAND_OVER_DEFAULT_REASON
                        )
    except Exception:
        logger.exception(
            "Could not read whether the turn handed over its browser",
            extra=log_context(conversation_id=conversation_id)
        )
        return None
    return handed_over


# anton's write-approval cards name their question with this prefix; other
# cards (a browser step, a plain question) aren't write approval.
_WRITE_APPROVAL_PREFIX = "write:"


async def _turn_refused_writes(conversation_id: str) -> tuple[str, ...]:
    """The write-approval cards the turn asked that went without Approve:
    declined, timed out, or never answered. Each is the change in a line, as
    the card's `summary` gives it, or "" where it gave none. After one goes
    unanswered, anton refuses the turn's later writes without a card, so one
    is enough. Empty when the frames can't be read.

    Only call after the turn's stream has been fully drained."""
    handle = registry.get(conversation_id)
    if handle is None:
        return ()
    asked: dict[str, str] = {}
    approved: set[str] = set()
    try:
        async with asyncio.timeout(_EVIDENCE_READ_TIMEOUT_SECONDS):
            async for rec in handle.buffer.tail(0):
                if rec.is_terminal:
                    break
                for event, data in _sse_frames(rec):
                    question = data.get("question_id")
                    if not isinstance(question, str) or not question.startswith(_WRITE_APPROVAL_PREFIX):
                        continue
                    if event == "response.ask_user":
                        summary = data.get("summary")
                        asked[question] = summary if isinstance(summary, str) else ""
                    elif (
                        event == "response.ask_user_answered"
                        and data.get("status") == "answered"
                        and data.get("values") == ["approve"]
                    ):
                        approved.add(question)
    except Exception:
        logger.exception(
            "Could not read whether the turn's writes were approved",
            extra=log_context(conversation_id=conversation_id)
        )
        return ()
    return tuple(summary for question, summary in asked.items() if question not in approved)


async def _turn_activity(conversation_id: str) -> tuple[bool, _TurnFailure | None]:
    """Whether the turn's buffer holds anything beyond its start, its memory
    read, a wait for the model and its failure, and the last failure frame it
    holds. Acted when the buffer is unavailable, and a record that is not a
    stream frame counts as action, so a doubt never reads as the agent having
    done nothing. The failure is read in the same pass, to the terminal
    record, whether or not the turn acted.

    Only call after the turn's stream has been fully drained. Read through the
    terminal record even if the local seal flag has not caught up yet."""
    handle = registry.get(conversation_id)
    if handle is None:
        return True, None
    acted = False
    failure: _TurnFailure | None = None
    try:
        async with asyncio.timeout(_EVIDENCE_READ_TIMEOUT_SECONDS):
            async for rec in handle.buffer.tail(0):
                if rec.is_terminal:
                    return acted, failure
                frames = _sse_frames(rec)
                if not frames:
                    acted = True
                for event, data in frames:
                    if event == "response.failed":
                        failure = _failure_from_frame(data)
                    elif _frame_shows_action(event, data):
                        acted = True
    except Exception:
        logger.exception(
            "Could not read the turn's records",
            extra=log_context(conversation_id=conversation_id)
        )
    return True, failure


def _due_schedules(session, now: datetime) -> list[Schedule]:
    run_service = ScheduleRunService(session)
    due: list[Schedule] = []
    for s in ScheduleService(session).list_schedules():
        # A manual run can still be in flight when the scheduled slot comes
        # due. Leave the slot pending until the active run finishes.
        if not s.enabled or ensure_utc(s.next_run_at) > now or run_service.has_active_run(s.id):
            continue
        # Read the row again: a run that ended after this poll read it has
        # already consumed its slot or disabled its one-off, and the poll's
        # session still holds the row as it was.
        try:
            session.refresh(s)
        except InvalidRequestError:
            continue  # deleted since this poll read it
        if not s.enabled or ensure_utc(s.next_run_at) > now:
            continue
        due.append(s)
    return due


def boot_reap_cutoff(now: datetime | None = None) -> datetime | None:
    """Which running runs a starting server may reap: all of them on the
    desktop, where it is the only process, or in org mode, where other
    replicas may still be running them, only runs old enough to be presumed
    dead."""
    from cowork.common.settings.app_settings import get_app_settings

    if get_app_settings().tenancy_mode != "org":
        return None
    return (now or datetime.now(timezone.utc)) - timedelta(seconds=_orphaned_run_age_seconds())


def _orphaned_run_age_seconds() -> int:
    """How old a run still at `running` must be before a booting replica may
    reap it: its turn is cut off at the run's time limit and its last writes
    (the outcome, then the finish) each give up after
    _BOOKKEEPING_DEADLINE_SECONDS, plus slack for the units before the turn
    starts. It follows the time limit, so a deployment that lets runs go
    longer doesn't have them reaped while they run. Age is only a heuristic,
    since a database unit that stalls holds a run past any deadline, so only
    boot uses it, not every poll."""
    return int(_run_duration_limit()) + 2 * _BOOKKEEPING_DEADLINE_SECONDS + _ORPHANED_RUN_SLACK_SECONDS


def _run_duration_limit() -> float:
    """How long a run may take before its turn is stopped, in seconds.

    A hung agent (stuck tool call, wedged stream) must not keep its run going
    forever: the step and token budgets bound how much work a turn does, and
    this catches one that keeps going without finishing. Set by
    COWORK_SCHEDULED_RUN_MAX_SECONDS. When turns run in pods, never shorter
    than the controller's own bound on a turn plus the setup before it, so a
    turn that used its whole budget ends on the controller's terms. With a
    turn time limit set, that bound is the turn key's window: a scheduled turn
    can't answer "Keep going", so anton hands back at the limit, after a last
    cell and the summary, all inside one window.
    """
    from cowork.common.settings.app_settings import TurnQueueSettings, get_app_settings

    limit = get_app_settings().scheduled_run_max_seconds
    if get_backend() == "redis":
        turnqueue = TurnQueueSettings()
        turn_bound = (
            turnqueue.turn_key_lifetime_seconds
            if turnqueue.time_limit_seconds > 0
            else _REMOTE_TURN_BUDGET_SECONDS
        )
        return max(limit, turn_bound + _REMOTE_SETUP_MARGIN_SECONDS)
    return limit


def _duration_error(limit: float) -> str:
    """A timed-out run's error, naming the limit it ran into."""
    minutes = int(limit // 60)
    if minutes >= 1:
        return f"Run exceeded the {minutes}-minute limit and was stopped."
    return f"Run exceeded the {int(limit)}-second limit and was stopped."


@dataclass(frozen=True)
class ReapedRunPush:
    """A reaped run's push to its schedule's owner, sent once the reap
    commits (_reap_lapsed_runs runs in a database unit's thread)."""

    org_id: str | None
    user_id: str | None
    schedule_name: str
    conversation_id: str | None


def _reap_lapsed_runs(
    session: ScopedSession, now: datetime, abandoned: list[AbandonedTurn] | None = None,
    pushes: list[ReapedRunPush] | None = None,
) -> None:
    """Fail the runs whose process stopped renewing their lease.

    A run that never started its turn gave its slot back, so the slot fires
    again (ScheduleRunService.reap_lapsed_runs). A run whose turn may have
    started consumes its slot here instead, so the work isn't done twice. A
    paused schedule moves on too, so it resumes at its next occurrence rather
    than on a slot this run still holds. Every reaped run whose turn may have
    started goes on ``abandoned``, so the poll can ask its pod to stop.

    Every reaped run that claimed execution, other than a trial, goes on
    ``pushes``: it ended without finishing, and its slot doesn't run again,
    so its schedule's owner hears it didn't finish. The replica that ran it
    stopped renewing it and pushes nothing (_push_run_ending).
    """
    with _active_run_lock:
        active = frozenset(_active_run_ids)
    committed_abandoned: list[AbandonedTurn] = []
    executed: list[ScheduleRun] = []
    for run in ScheduleRunService(session).reap_lapsed_runs(
        now=now, error=_LAPSED_RUN_ERROR, abandoned=committed_abandoned, exclude_run_ids=active,
        executed=executed,
    ):
        logger.warning(
            "Reaped a scheduled run whose server stopped renewing it",
            extra=log_context(schedule_id=run.schedule_id, conversation_id=run.conversation_id),
        )
        schedule = session.get(Schedule, run.schedule_id)
        if (
            schedule is not None
            and not run.is_manual
            and ensure_utc(schedule.next_run_at) == ensure_utc(run.slot_at)
        ):
            _advance_next_run_at(schedule, session)
            # The dead run's turn may have acted, so its slot settles failed.
            count_settled_slot(session, schedule.id, failed=True)
    committed_pushes: list[ReapedRunPush] = []
    for run in executed:
        schedule = session.get(Schedule, run.schedule_id)
        if schedule is not None and not run.trial:
            committed_pushes.append(ReapedRunPush(
                org_id=schedule.org_id, user_id=schedule.created_by, schedule_name=schedule.title,
                conversation_id=str(run.conversation_id) if run.conversation_id else None,
            ))
    session.commit()
    post_reaped_run_notices(session, [run.id for run in executed if not run.trial])
    if abandoned is not None:
        abandoned.extend(committed_abandoned)
    if pushes is not None:
        pushes.extend(committed_pushes)


def _poll(
    session: ScopedSession, abandoned: list[AbandonedTurn] | None = None,
    pushes: list[ReapedRunPush] | None = None,
) -> list[DueSlot]:
    """One poll's unit: reap runs whose server died, settle missed runs, then
    the schedules due now with the slot each one's run claims. Reaped runs
    whose turns may still be going in a pod go on ``abandoned``, and the
    pushes their endings send on ``pushes``."""
    _reap_lapsed_runs(session, datetime.now(timezone.utc), abandoned, pushes)
    _handle_missed_runs(session)
    due: list[DueSlot] = []
    limit = _org_run_limit()
    remaining: dict[str, int] = {}
    service = ScheduleRunService(session)
    for schedule in _due_schedules(session, datetime.now(timezone.utc)):
        if limit is not None and schedule.org_id is not None:
            org = schedule.org_id
            if org not in remaining:
                remaining[org] = max(0, limit - service.org_runs_in_flight(org))
            if remaining[org] == 0:
                continue
            remaining[org] -= 1
        due.append(DueSlot(schedule_id=schedule.id, slot_at=ensure_utc(schedule.next_run_at)))
    return due


async def _scheduler_loop(*, agent_warmup: asyncio.Task | None = None) -> None:
    from cowork.factory.branch_volume_tasks import start_volume_tasks
    from cowork.services.artifact_autopublish import start_due_self_heals
    from cowork.services.artifact_heal_sweep import start_heal_sweep

    logger.info("Scheduler loop started")
    # Replicas a rollout starts together would otherwise poll in step, and two
    # replicas polling together can both start one due schedule.
    await asyncio.sleep(random.uniform(0, _POLL_INTERVAL_SECONDS))
    while True:
        await asyncio.sleep(_POLL_INTERVAL_SECONDS)
        abandoned: list[AbandonedTurn] = []
        pushes: list[ReapedRunPush] = []
        try:
            # A unit in a worker thread: when the pool has no connection to
            # give, the poll is refused after POOL_TIMEOUT instead of stalling
            # the event loop, and the next poll tries again.
            due = await run_db(partial(_poll, abandoned=abandoned, pushes=pushes), scope=SYSTEM_SCOPE)
        except PoolTimeoutError:
            logger.warning("Scheduler poll found no free database connection; the next poll retries")
            due = []
        except Exception:
            logger.exception("Scheduler loop error during poll")
            due = []
        finally:
            for turn in {turn.conversation_id: turn for turn in abandoned}.values():
                asyncio.create_task(_cancel_abandoned_turn(turn))
            for push in pushes:
                _push_reaped_run(push)

        for index, slot in enumerate(due):
            if not _admission.reserve():
                # The rest stay due, unclaimed, for a later poll.
                logger.warning(
                    "Scheduled runs at this process's limit; due slots wait for the next poll",
                    extra={"event": "schedule_admission_full", "count": len(due) - index},
                )
                break
            run = asyncio.create_task(run_admitted(slot.schedule_id, is_manual=False, slot_at=slot.slot_at,
                                                  agent_warmup=agent_warmup))
            _scheduled_runs.add(run)
            run.add_done_callback(_scheduled_runs.discard)
        # The artifact self-heals remote turn ends asked for, each project at
        # its own slower cadence.
        start_due_self_heals()
        # The heal sweep of every project with a recent message, which needs
        # no request: one replica of the cluster claims it once per
        # self-heal interval, in a task of its own.
        start_heal_sweep()
        # The hand-offs of branch volumes whose server died, the pods that no
        # open work needs, and once a day the volumes whose time is over.
        start_volume_tasks()


def start_scheduler(*, agent_warmup: asyncio.Task | None = None) -> None:
    global _scheduler_task
    if _scheduler_task is not None and not _scheduler_task.done():
        return
    _scheduler_task = asyncio.create_task(_scheduler_loop(agent_warmup=agent_warmup))
    logger.info("Scheduler background task created")


def stop_scheduler() -> asyncio.Task | None:
    """Cancel the poll loop, so it starts no more runs, without waiting for it.

    A poll reading the database finishes that read first: run_db re-raises
    the cancel once the read ends, so the loop never reaches the line that
    starts a run. Returns the cancelled loop for the caller to wait on once
    it has done what must not wait behind that read, or None when no loop
    was running, as on a second call.
    """
    global _scheduler_task
    task, _scheduler_task = _scheduler_task, None
    if task is None or task.done():
        return None
    task.cancel()
    logger.info("Scheduler stopped")
    return task


async def wait_for_scheduled_runs(*, timeout_seconds: float) -> int:
    """Wait up to ``timeout_seconds`` for the runs the poll loop started.

    For a shutdown, after the server has ended their turns: each run then
    records the turn's outcome and finishes its run row. A row left at
    `running` stops its schedule firing until a boot reaps it
    (ScheduleRunService.reap_orphaned_runs). Returns how many runs were still
    going when the wait ended; they go on until the process exits.
    """
    runs = [run for run in _scheduled_runs if not run.done()]
    if not runs:
        return 0
    _, pending = await asyncio.wait(runs, timeout=timeout_seconds)
    return len(pending)
