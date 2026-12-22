from __future__ import annotations

from typing import NamedTuple
from datetime import datetime, timedelta, timezone
from datetime import timezone as timezone_
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.attributes import set_attribute

from cowork.common.logger import get_logger, log_context
from cowork.db.foreign_keys import refused_by_foreign_key
from cowork.db.scoped import ScopedSession, unsafe_unscoped_session
from cowork.models.conversation import Conversation
from cowork.services.project_access import (
    VIEWER_SCHEDULE_REFUSAL,
    require_project_editor,
    visible_project_or_none,
)
from cowork.models.schedule import Schedule, ScheduleRun
from cowork.schedule_lifecycle import (
    PASSED, ScheduleConflict, ScheduleEvent, ScheduleState, apply, state_of, time_left,
)
from cowork.schedule_timing import advance_occurrence, align_to_rule, normalize_next_run, resolve_timezone
from cowork.schemas.schedules import AttemptOutcome, Cadence, Recurrence, RunStatus, check_recurrence

logger = get_logger(__name__)

# Cron slots in a row that may settle failed before the schedule pauses
# itself.
MAX_FAILED_SLOTS = 3


class InvalidSchedule(Exception):
    """An edit that leaves the schedule's days not fitting its cadence."""


_RULE_CADENCES = {Cadence.weekly, Cadence.monthly}
_INFERRED_DAY = "_inferred_day"


def settled_timing(
    cadence: str, recurrence: dict | None, next_run_at: datetime, timezone_name: str,
) -> tuple[dict | None, datetime]:
    """The rule and first run a schedule is saved with.

    Only weekly and monthly tasks hold a rule. A monthly task saved without
    one runs on its first run's day of the month, which is stored so a short
    month can't move it for good. The first run moves to the first day the
    rule allows, at the same time of day. Raises InvalidSchedule when the rule
    doesn't fit the cadence.
    """
    if cadence == Cadence.monthly and not recurrence:
        local = _utc(next_run_at).astimezone(resolve_timezone(timezone_name))
        recurrence = {"month_day": local.day, _INFERRED_DAY: True}
    try:
        check_recurrence(cadence, Recurrence.model_validate(recurrence) if recurrence else None)
    except ValueError as exc:
        raise InvalidSchedule(str(exc)) from exc
    if cadence not in _RULE_CADENCES:
        return None, next_run_at
    return recurrence, align_to_rule(cadence, next_run_at, timezone_name, recurrence)


def edited_timing(
    *, cadence: str, recurrence: dict | None, next_run_at: datetime, timezone_name: str,
    changes: dict, now: datetime,
) -> tuple[dict | None, datetime]:
    """Use the same timing decision for edits and their confirmation cards."""
    new_cadence = changes.get("cadence", cadence)
    new_zone = changes.get("timezone", timezone_name)
    new_start = changes.get("next_run_at", next_run_at)
    new_rule = changes.get("recurrence", recurrence)
    if "recurrence" not in changes:
        if new_cadence != cadence:
            new_rule = None
        elif "next_run_at" in changes and recurrence and recurrence.get(_INFERRED_DAY):
            old_date = _utc(next_run_at).astimezone(resolve_timezone(timezone_name)).date()
            new_date = _utc(new_start).astimezone(resolve_timezone(new_zone)).date()
            if new_date != old_date:
                new_rule = None

    old_rule = {key: value for key, value in recurrence.items() if key != _INFERRED_DAY} if recurrence else None
    if "next_run_at" not in changes and changes.get("recurrence") and new_rule != old_rule:
        zone = resolve_timezone(new_zone)
        local_time = _utc(next_run_at).astimezone(resolve_timezone(timezone_name)).time()
        today = now.astimezone(zone).date()
        new_start = datetime.combine(today, local_time, tzinfo=zone)
        if _utc(new_start) <= now:
            new_start = datetime.combine(today + timedelta(days=1), local_time, tzinfo=zone)

    return settled_timing(new_cadence, new_rule, new_start, new_zone)


def _settle_rule(schedule: Schedule) -> None:
    schedule.recurrence, schedule.next_run_at = settled_timing(
        schedule.cadence, schedule.recurrence, schedule.next_run_at, schedule.timezone,
    )


class ScheduleService:
    def __init__(self, session: ScopedSession) -> None:
        self.session = session

    def _default_project_id(self) -> UUID | None:
        """The caller's default project. Imported lazily: projects imports this
        module's models, so a top-level import would cycle."""
        from cowork.services.projects import ProjectService
        return ProjectService(self.session).default_project_id()

    def _owned_select(self):
        """Schedules are personal. The scoped session enforces the org, but
        user_id has no automatic scoping (see PinService), so a member could
        otherwise list/read/pause/delete another member's schedules. The
        scheduler runs under LOCAL_SCOPE (org_mode False), so it is unaffected
        and still scans every org's schedules."""
        query = self.session.select(Schedule)
        if self.session.scope.org_mode:
            query = query.where(Schedule.created_by == self.session.scope.user_id)
        return query

    def _owned(self, schedule_id: UUID) -> "Schedule | None":
        return self.session.exec(
            self._owned_select().where(Schedule.id == schedule_id)
        ).first()

    def list_schedules(self, project_id: UUID | None = None) -> list[Schedule]:
        query = self._owned_select()
        if project_id is not None:
            query = query.where(Schedule.project_id == project_id)
        return list(self.session.exec(query).all())

    def get_schedule(self, schedule_id: UUID) -> Schedule:
        schedule = self._owned(schedule_id)
        if schedule is None:
            raise ValueError("Schedule not found")
        return schedule

    def lock_schedule(self, schedule_id: UUID) -> "Schedule | None":
        """The schedule as stored now, locked until the unit commits, so a
        check made on it still holds when the unit writes.

        SQLite ignores FOR UPDATE, so a write that changes nothing comes
        first: it takes SQLite's database write lock (and the row lock on
        Postgres), and the read after it sees whatever committed before.
        The write is `SET title = title`, done in the database, so a rename
        saved since `_owned` read the row is kept rather than written over.
        """
        schedule = self._owned(schedule_id)
        if schedule is None:
            return None
        # Through the ORM's instrumentation: SQLModel's own setattr would
        # validate the SQL expression as a string and refuse it.
        set_attribute(schedule, "title", Schedule.title)
        self.session.add(schedule)
        self.session.flush()
        return self.session.exec(
            self._owned_select()
            .where(Schedule.id == schedule_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).first()

    def create_schedule(
        self,
        title: str,
        prompt: str,
        cadence: str,
        next_run_at: datetime,
        model: str,
        timezone: str = "UTC",
        project_id: UUID | None = None,
        enabled: bool = True,
        deliver_to_teams: bool = False,
        recurrence: dict | None = None,
        disabled_connections: list[dict] | None = None,
    ) -> Schedule:
        # Anchor the parent (same as conversations): the target project must be
        # visible in scope, or a foreign org's project id could be attached.
        target_project_id = project_id or self._default_project_id()
        if visible_project_or_none(self.session, target_project_id) is None:
            raise ValueError("Project not found")
        # A schedule runs tasks there: its owner's and editors' (ENG-5283).
        require_project_editor(self.session, target_project_id, refusal=VIEWER_SCHEDULE_REFUSAL)
        schedule = Schedule(
            title=title,
            prompt=prompt,
            cadence=cadence,
            recurrence=recurrence,
            next_run_at=next_run_at,
            model=model,
            timezone=timezone,
            project_id=target_project_id,
            enabled=enabled,
            deliver_to_teams=deliver_to_teams,
            disabled_connections=disabled_connections or None,
            # `timezone` is this method's zone-name argument here.
            paused_at=None if enabled else datetime.now(timezone_.utc),
        )
        _settle_rule(schedule)
        self.session.add(schedule)
        self.session.commit()
        self.session.refresh(schedule)
        return schedule

    def update_schedule(self, schedule_id: UUID, *, now: datetime | None = None, **kwargs) -> Schedule:
        """Apply an edit. ``enabled`` pauses or resumes, as those actions do;
        the editor sends the current value with every save, which changes
        nothing. ``now`` is when the edit was shown for approval, so a card
        answered a little later saves the first run it showed. Any edit takes
        being the owner or an editor of the project the schedule runs in
        after it (ProjectRoleRefused, ENG-5283)."""
        schedule = self.get_schedule(schedule_id)
        if "project_id" in kwargs and kwargs["project_id"] is None:
            # No project: the caller's default, as at create.
            kwargs["project_id"] = self._default_project_id()
        new_project_id = kwargs.get("project_id")
        if new_project_id is not None and visible_project_or_none(self.session, new_project_id) is None:
            raise ValueError("Project not found")
        require_project_editor(
            self.session, new_project_id or schedule.project_id, refusal=VIEWER_SCHEDULE_REFUSAL
        )
        enabled = kwargs.pop("enabled", None)
        # Compared with the state before the edit: a new time below can turn a
        # missed or done one-off back on, and the `enabled` the editor sent
        # with the old state must not pause it again.
        was_on = state_of(schedule) == ScheduleState.active
        timing_changed = any(
            field in kwargs for field in ("cadence", "recurrence", "next_run_at", "timezone")
        )
        recurrence, next_run_at = schedule.recurrence, schedule.next_run_at
        if timing_changed:
            recurrence, next_run_at = edited_timing(
                cadence=schedule.cadence, recurrence=schedule.recurrence,
                next_run_at=schedule.next_run_at, timezone_name=schedule.timezone,
                changes=kwargs, now=now or datetime.now(timezone.utc),
            )
            # The editor may resend the stored time on an unrelated edit.
            # Check the old state before a cadence change alters how it reads.
            if (
                state_of(schedule) in (ScheduleState.missed, ScheduleState.done)
                and _utc(next_run_at) > datetime.now(timezone.utc)
                and (
                    _utc(next_run_at) != _utc(schedule.next_run_at)
                    or kwargs.get("cadence", schedule.cadence) != schedule.cadence
                )
            ):
                apply(schedule, ScheduleEvent.retime)
        for field, value in kwargs.items():
            if value is not None and hasattr(schedule, field):
                setattr(schedule, field, value)
        schedule.recurrence, schedule.next_run_at = recurrence, next_run_at
        self.session.add(schedule)
        if enabled is not None and enabled != was_on:
            return self._pause(schedule) if not enabled else self._resume(schedule)
        self.session.commit()
        self.session.refresh(schedule)
        return schedule

    def delete_schedule(self, schedule_id: UUID) -> bool:
        schedule = self._owned(schedule_id)
        if schedule is None:
            return False
        # Runs are removed by the Schedule.runs delete-orphan cascade. Deleting
        # them by hand here left the parent DELETE to be emitted first (no
        # relationship told the unit of work otherwise), which trips the
        # schedule_runs foreign key: a raw 500.
        self.session.delete(schedule)
        self.session.commit()
        return True

    def release_conversation(self, conversation_id: UUID) -> None:
        """Let go of a conversation that is being deleted, keeping the rows.

        Two columns point at a conversation: a run records the one it produced,
        and a schedule records the one its last run produced. Neither is the
        run's own data, and both are nullable, so tidying a chat releases the
        link and leaves the run history it is an audit trail of. Every reader
        tolerates the empty pointer: both response schemas declare the fields
        `UUID | None`, and the desktop already renders a run with no
        conversation.

        Staged into the caller's transaction, never committed here: whoever is
        deleting the conversation commits once, so a crash cannot leave a
        conversation whose contents are gone.

        Keyed on the conversation id alone, and run on the raw session on
        purpose. Both `select` helpers would narrow this: the scoped layer adds
        an org filter for `Schedule`, and `_owned_select` adds an owner filter
        on top. A conversation id is already the narrowest possible key, and a
        project delete cascades conversations belonging to several members, so
        either filter can only hide a row that still has to be released. Hiding
        one puts the foreign-key violation straight back. A core UPDATE also
        keeps the flush hook out of it, which would otherwise adopt a row whose
        org_id is NULL into whoever triggered the delete.
        """
        raw = unsafe_unscoped_session(self.session)
        raw.execute(
            sa.update(ScheduleRun)
            .where(ScheduleRun.conversation_id == conversation_id)
            .values(conversation_id=None)
        )
        raw.execute(
            sa.update(Schedule)
            .where(Schedule.last_result_conversation_id == conversation_id)
            .values(last_result_conversation_id=None)
        )

    def pause_schedule(self, schedule_id: UUID) -> Schedule:
        return self._pause(self.get_schedule(schedule_id))

    def _pause(self, schedule: Schedule) -> Schedule:
        """Stop future slots: nothing is due on a paused schedule. A run
        already going finishes; nothing follows it."""
        apply(schedule, ScheduleEvent.pause)
        self.session.add(schedule)
        self.session.commit()
        self.session.refresh(schedule)
        return schedule

    def resume_schedule(self, schedule_id: UUID) -> Schedule:
        """Turn the schedule back on: its project's owner's or an editor's
        (ProjectRoleRefused, ENG-5283). Pausing stays anyone's who owns the
        schedule."""
        schedule = self.get_schedule(schedule_id)
        require_project_editor(self.session, schedule.project_id, refusal=VIEWER_SCHEDULE_REFUSAL)
        # A stale tab may repeat Resume after another request resumed it.
        # Leave its due slot and failure history untouched.
        return schedule if state_of(schedule) == ScheduleState.active else self._resume(schedule)

    def _resume(self, schedule: Schedule) -> Schedule:
        """Turn the schedule back on, clearing a pause, an auto-pause and its
        failure streak. The run history stays.

        A recurring schedule waits for its next slot, with one exception: a
        slot left due before the pause, by a run whose agent did nothing,
        runs once more (see _slot_left_due). A one-off whose time has passed
        cannot wait for anything; run it now or give it a new time."""
        now = datetime.now(timezone.utc)
        if state_of(schedule) != ScheduleState.disabled and not time_left(schedule, now):
            raise ScheduleConflict(PASSED)
        apply(schedule, ScheduleEvent.resume, now=now)
        schedule.consecutive_failures = 0
        schedule.next_run_at, _ = self._resumed_next_run(schedule, now)
        self.session.add(schedule)
        self.session.commit()
        self.session.refresh(schedule)
        return schedule

    def resume_plan(self, schedule_id: UUID) -> tuple[datetime, bool]:
        """What resuming now would do, without doing it: the time the task
        will next run, and whether that is a slot left due running right away."""
        return self._resumed_next_run(self.get_schedule(schedule_id), datetime.now(timezone.utc))

    def _resumed_next_run(self, schedule: Schedule, now: datetime) -> tuple[datetime, bool]:
        if self._slot_left_due(schedule, now):
            return _utc(schedule.next_run_at), True
        return normalize_next_run(
            schedule.cadence, schedule.next_run_at, schedule.timezone, now=now, recurrence=schedule.recurrence,
        ), False

    def _slot_left_due(self, schedule: Schedule, now: datetime) -> bool:
        """Whether a resumed recurring schedule keeps its due slot: the last
        cron run at it gave it back before its agent acted (a pause or a
        passing outage during that run), and no later slot has come due.
        Slots that came due while paused never run, and a stale slot goes
        with them. A slot whose run may have acted is used up, as it would
        have been without the pause."""
        if schedule.cadence == Cadence.once:
            return False
        slot = _utc(schedule.next_run_at)
        if slot > now or advance_occurrence(schedule.cadence, slot, schedule.timezone, schedule.recurrence) <= now:
            return False
        # While the slot is still due, a cron run that started at or after it
        # was a run at it.
        last_outcome = self.session.exec(
            self.session.select(ScheduleRun.outcome)
            .where(ScheduleRun.schedule_id == schedule.id)
            .where(ScheduleRun.is_manual == sa.false())
            .where(ScheduleRun.started_at >= slot)
            .where(ScheduleRun.status != RunStatus.running)
            .order_by(ScheduleRun.started_at.desc())  # type: ignore[union-attr]
            .limit(1)
        ).first()
        return last_outcome == AttemptOutcome.failed_before_execution


def count_settled_slot(session: ScopedSession, schedule_id: UUID, *, failed: bool) -> None:
    """Stage the failure streak for a cron slot that just settled, and pause
    the schedule when the streak reaches MAX_FAILED_SLOTS.

    Called by the write that settles the slot: a failure extends the streak,
    and a success ends it. Atomic updates, so two replicas settling different slots never
    lose a count. The caller commits.
    """
    raw = unsafe_unscoped_session(session)
    if not failed:
        raw.execute(
            sa.update(Schedule).where(Schedule.id == schedule_id).values(consecutive_failures=0)
            .execution_options(synchronize_session=False)
        )
        return
    raw.execute(
        sa.update(Schedule).where(Schedule.id == schedule_id)
        .values(consecutive_failures=Schedule.consecutive_failures + 1)
        .execution_options(synchronize_session=False)
    )
    paused = raw.execute(
        sa.update(Schedule)
        .where(Schedule.id == schedule_id)
        .where(Schedule.consecutive_failures >= MAX_FAILED_SLOTS)
        .where(Schedule.auto_paused_at.is_(None))  # type: ignore[union-attr]
        .values(enabled=False, auto_paused_at=datetime.now(timezone.utc))
        .execution_options(synchronize_session=False)
    ).rowcount
    if paused:
        logger.warning(
            "Schedule paused after %s failed runs in a row", MAX_FAILED_SLOTS,
            extra=log_context(schedule_id=schedule_id),
        )


class ScheduleBusy(Exception):
    """The schedule already has a run going, manual or cron."""


class SlotAlreadyClaimed(Exception):
    """Another run already holds this schedule's cron slot."""


class OrgRunsAtLimit(Exception):
    """The schedule's organization already has as many scheduled runs going,
    across every replica, as it may."""


class ScheduleGone(Exception):
    """The schedule was deleted before its run was inserted: the run's
    foreign key to it refused the row."""


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def run_status(outcome: AttemptOutcome | None, error: str | None = None) -> RunStatus:
    """A finished run's status, which follows from its outcome. Only a caller
    with no attempt to classify passes None; then an error alone means failed."""
    if outcome is None:
        return RunStatus.failed if error else RunStatus.success
    return {
        AttemptOutcome.completed: RunStatus.success,
        AttemptOutcome.partial_refusal: RunStatus.success,
        AttemptOutcome.cancelled: RunStatus.cancelled,
    }.get(outcome, RunStatus.failed)


def settle_run(
    run: ScheduleRun, outcome: AttemptOutcome | None, *, error: str | None = None, release_slot: bool,
    now: datetime | None = None, unavailable_model: str | None = None,
) -> None:
    """Finish `run`, staged on the row: the one place a run's ending is
    written. `release_slot` gives its cron slot back so the next poll claims
    it again; otherwise the run keeps the slot, which its schedule has used
    up or will (the caller moves `next_run_at`)."""
    now = now or datetime.now(timezone.utc)
    run.finished_at = now
    run.duration_ms = int((now - _utc(run.started_at)).total_seconds() * 1000)
    run.outcome, run.status, run.error = outcome, run_status(outcome, error), error
    run.lease_expires_at = None
    run.unavailable_model = unavailable_model
    if release_slot:
        run.slot_at = None


def settle_answered_run(session: ScopedSession, *, conversation_id: UUID) -> bool:
    """Record that a run which ended waiting on its owner got its answer: a
    later turn in its conversation completed. The run reads as completed from
    then on, and its schedule drops the error if no newer run has ended since.
    A database unit: run it with SYSTEM_SCOPE."""
    raw = unsafe_unscoped_session(session)
    runs = raw.execute(
        sa.select(ScheduleRun)
        .where(ScheduleRun.conversation_id == conversation_id)
        .where(ScheduleRun.outcome == AttemptOutcome.waiting_for_user)
        .with_for_update()
    ).scalars().all()
    for run in runs:
        schedule = raw.get(Schedule, run.schedule_id)
        newer = raw.execute(
            sa.select(ScheduleRun.id)
            .where(ScheduleRun.schedule_id == run.schedule_id)
            .where(ScheduleRun.started_at > run.started_at)
            .where(ScheduleRun.finished_at.is_not(None))  # type: ignore[union-attr]
        ).first()
        if schedule is not None and newer is None:
            schedule.last_error = None
            schedule.last_result_conversation_id = conversation_id
            raw.add(schedule)
        run.outcome, run.status, run.error = AttemptOutcome.completed, RunStatus.success, None
        raw.add(run)
    if runs:
        raw.commit()
    return bool(runs)


def _lost_outcome(run: ScheduleRun) -> AttemptOutcome:
    """What is known of a run whose process died. One that never claimed
    execution never started its turn; one that did may have acted. The claim
    survives deletion of the conversation."""
    return AttemptOutcome.failed_before_execution if run.execution_claimed_at is None else AttemptOutcome.interrupted


class AbandonedTurn(NamedTuple):
    """A reaped run whose turn may still be going in a pod."""

    conversation_id: str
    run_started_at: datetime
    # When the run's lease ran out: its process stopped renewing it about one
    # lease earlier.
    lease_expired_at: datetime


class ScheduleRunService:
    def __init__(self, session: ScopedSession) -> None:
        self.session = session

    def create_run(
        self,
        schedule_id: UUID,
        is_manual: bool = False,
        *,
        slot_at: datetime | None = None,
        lease_seconds: float | None = None,
        org_limit: int | None = None,
        trial: bool = False,
    ) -> ScheduleRun:
        """Insert the run. With ``org_limit``, raises OrgRunsAtLimit instead when
        the schedule's organization already has that many runs going; counted
        in the insert's transaction (org_runs_in_flight). With ``slot_at``, the
        insert claims that cron slot:
        the unique index on (schedule_id, slot_at) refuses a second run for it,
        and that refusal raises SlotAlreadyClaimed. A schedule holds one
        `running` run at a time (uq_schedule_runs_one_running), so an insert
        while another run is going raises ScheduleBusy. A schedule deleted
        before the insert raises ScheduleGone, and no run is written. With
        ``lease_seconds``, the run counts as alive until then unless
        renew_lease extends it."""
        now = datetime.now(timezone.utc)
        if org_limit is not None:
            schedule = self.session.get(Schedule, schedule_id)
            org_id = schedule.org_id if schedule is not None else None
            if org_id is not None and self.org_runs_in_flight(org_id, lock=True) >= org_limit:
                # Ends the transaction, and with it the organization's lock.
                self.session.rollback()
                raise OrgRunsAtLimit(f"organization {org_id} is at its limit of {org_limit} scheduled runs")
        run = ScheduleRun(
            schedule_id=schedule_id,
            started_at=now,
            status=RunStatus.running,
            is_manual=is_manual,
            trial=trial,
            slot_at=slot_at,
            lease_expires_at=now + timedelta(seconds=lease_seconds) if lease_seconds is not None else None,
        )
        self.session.add(run)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            if refused_by_foreign_key(exc):
                raise ScheduleGone(f"schedule {schedule_id} was deleted before its run was inserted") from exc
            if slot_at is not None and self._slot_holder(schedule_id, slot_at) is not None:
                raise SlotAlreadyClaimed(f"schedule {schedule_id} slot {slot_at.isoformat()} already has a run")
            if self._running_run(schedule_id) is not None:
                raise ScheduleBusy(f"schedule {schedule_id} already has a run going")
            raise
        self.session.refresh(run)
        return run

    def _running_run(self, schedule_id: UUID) -> ScheduleRun | None:
        return self.session.exec(
            self.session.select(ScheduleRun)
            .where(ScheduleRun.schedule_id == schedule_id)
            .where(ScheduleRun.status == RunStatus.running)
            .limit(1)
        ).first()

    def _slot_holder(self, schedule_id: UUID, slot_at: datetime) -> ScheduleRun | None:
        return self.session.exec(
            self.session.select(ScheduleRun)
            .where(ScheduleRun.schedule_id == schedule_id)
            .where(ScheduleRun.slot_at == slot_at)
            .limit(1)
        ).first()

    def renew_lease(self, run_id: UUID, lease_seconds: float) -> bool | None:
        """Extend a running run's lease. False once the run has finished or
        another replica reaped it, and None once the run is gone because its
        schedule was deleted; either way its process no longer holds the claim.

        One conditional UPDATE renews, so a reap or a delete that commits
        while it runs makes it match no row instead of being overwritten or
        failing the flush. Only then is the row read, to tell the two apart.
        Core statements, for the reason still_exists gives."""
        raw = unsafe_unscoped_session(self.session)
        renewed = raw.execute(
            sa.update(ScheduleRun)
            .where(ScheduleRun.id == run_id)
            .where(ScheduleRun.status == RunStatus.running)
            .values(lease_expires_at=datetime.now(timezone.utc) + timedelta(seconds=lease_seconds))
            .execution_options(synchronize_session=False)
        ).rowcount
        if renewed:
            self.session.commit()
            return True
        status = raw.execute(sa.select(ScheduleRun.status).where(ScheduleRun.id == run_id)).scalar()
        return None if status is None else False

    def still_running(self, run_id: UUID) -> bool:
        """Whether the run is still `running`, i.e. no replica has reaped it.
        A core SELECT, for the reason still_exists gives."""
        raw = unsafe_unscoped_session(self.session)
        status = raw.execute(sa.select(ScheduleRun.status).where(ScheduleRun.id == run_id)).scalar()
        return status == RunStatus.running

    def has_active_run(self, schedule_id: UUID) -> bool:
        """Any in-flight run, manual or cron. Drives the UI "running" state,
        and the due-check, so a manual run in flight defers a cron slot."""
        # Anchor: ScheduleRun has no org column, so gate on the parent
        # schedule being visible in scope (request-reachable via _serialize).
        _stmt = self.session.select(Schedule).where(Schedule.id == schedule_id)
        if self.session.scope.org_mode:
            _stmt = _stmt.where(Schedule.created_by == self.session.scope.user_id)
        if self.session.exec(_stmt).first() is None:
            return False
        return self._running_run(schedule_id) is not None

    def still_exists(self, conversation_id: UUID | None) -> UUID | None:
        """The conversation id back, or None once the conversation is gone.

        A run holds its conversation id in a local for the whole run and writes
        it back at the end, so a user who deletes that chat mid-run leaves every
        later write pointing at a row that no longer exists. On Postgres each
        one raises, and the scheduler swallows the exception, which strands the
        run at `running`: `has_active_run` then reports the schedule busy and
        the due-check skips it on every poll until a restart reaps it. Writing
        NULL instead loses only the link to a conversation the user deleted on
        purpose.

        Read on the raw session so the org filter cannot answer "gone" for a
        conversation that is merely out of scope, which would drop a live link.

        A core SELECT, not `Session.get`: the session factory runs with
        `expire_on_commit=False`, so `get` answers from the identity map with
        no query at all, and the scheduler's session is the one that created
        this conversation. `get` would report it alive for the whole run,
        however long ago another session deleted it. Only a statement asks
        the database.
        """
        if conversation_id is None:
            return None
        raw = unsafe_unscoped_session(self.session)
        row = raw.execute(
            sa.select(Conversation.id).where(Conversation.id == conversation_id)
        ).first()
        return conversation_id if row is not None else None

    def set_run_conversation(self, run_id: UUID, conversation_id: UUID | None) -> bool:
        """Attach the run's conversation as soon as it is known — before the
        turn executes — so the UI can open a run that is still in flight.

        False when the run is gone or no longer `running`: another replica
        reaped it and may run its slot, so its turn must not start. The row is
        read FOR UPDATE, fresh from the database, and reap_lapsed_runs skips a
        row locked that way, so on PostgreSQL a reap and this link never both
        act on what the other has not yet committed."""
        run = self.session.exec(
            self.session.select(ScheduleRun)
            .where(ScheduleRun.id == run_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).first()
        if run is None or run.status != RunStatus.running:
            return False
        run.conversation_id = self.still_exists(conversation_id)
        # Persist before handing off: a crash after this point is ambiguous,
        # even when the user deletes the conversation. Never clear this claim.
        run.execution_claimed_at = run.execution_claimed_at or datetime.now(timezone.utc)
        self.session.add(run)
        try:
            self.session.commit()
        except IntegrityError:
            # The delete landed between still_exists' read and this commit,
            # and its release already nulled the column in the database. The
            # run simply has no conversation to point at. Retry the claim too:
            # rollback discarded it, and execution must not start without it.
            self.session.rollback()
            if conversation_id is None:
                raise
            return self.set_run_conversation(run_id, None)
        return True

    def lock_running_run(self, run_id: UUID) -> ScheduleRun | None:
        """Read the claim under lock; finalized or deleted runs cannot write again."""
        run = self.session.exec(
            self.session.select(ScheduleRun)
            .where(ScheduleRun.id == run_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).first()
        return run if run is not None and run.status == RunStatus.running else None

    def finish_run(
        self,
        run_id: UUID,
        conversation_id: UUID | None = None,
        error: str | None = None,
        release_slot: bool = False,
        outcome: AttemptOutcome | None = None,
        commit: bool = True,
        unavailable_model: str | None = None,
        teams_delivery: str | None = None,
        datasource_grants: list[dict] | None = None,
    ) -> ScheduleRun | None:
        """Record how a run still `running` ended (settle_run); None once it
        has finished or been reaped. ``teams_delivery`` records that its result
        is owed to Teams, in the same write, so a restart right after can't
        lose it. ``datasource_grants``, when the run's turn learned what it
        may use, is recorded with the connections it lost (``lost_datasources``)."""
        run = self.lock_running_run(run_id)
        if run is None:
            return None
        settle_run(run, outcome, error=error, release_slot=release_slot, unavailable_model=unavailable_model)
        if datasource_grants is not None:
            run.datasource_grants = datasource_grants
            run.datasource_lost = self.lost_datasources(run, datasource_grants)
        if teams_delivery is not None:
            run.teams_delivery = teams_delivery
        if conversation_id is not None:
            run.conversation_id = self.still_exists(conversation_id)
        self.session.add(run)
        if not commit:
            return run
        try:
            self.session.commit()
        except IntegrityError:
            # The delete landed between still_exists' read and this commit,
            # and its release already nulled the column in the database.
            # Rewrite without the pointer rather than stranding the run at
            # `running`, which would wedge the schedule until a restart.
            self.session.rollback()
            return self.finish_run(
                run_id, error=error, release_slot=release_slot, outcome=outcome,
                unavailable_model=unavailable_model, teams_delivery=teams_delivery,
                datasource_grants=datasource_grants,
            )
        self.session.refresh(run)
        return run

    def lost_datasources(self, run: ScheduleRun, granted: list[dict]) -> list[dict]:
        """The connections the schedule's last run with a known set had, that
        ``granted`` no longer holds and the task does not exclude, as
        ``{id, name}`` with the latest name known. Compared by id, so a rename
        is never reported as a loss. A run that never learned what it may use
        is skipped. An exclusion matches an id with its connector type, and a
        name only the person's own connection of that type. Unlike the
        producer, which sees the listing, an id exclusion whose connection was
        deleted does not fall back to its name here."""
        previous = self.session.exec(
            self.session.select(ScheduleRun)
            .where(
                ScheduleRun.schedule_id == run.schedule_id,
                ScheduleRun.id != run.id,
                ScheduleRun.datasource_grants.is_not(None),  # type: ignore[union-attr]
            )
            .order_by(ScheduleRun.started_at.desc())  # type: ignore[attr-defined]
            .limit(1)
        ).first()
        if previous is None:
            return []
        schedule = self.session.get(Schedule, run.schedule_id)
        excluded = (schedule.disabled_connections if schedule is not None else None) or []
        excluded_ids = {
            (entry.get("engine"), entry.get("datasource_id")) for entry in excluded
            if isinstance(entry, dict) and entry.get("datasource_id")
        }
        excluded_names = {
            (entry.get("engine"), entry.get("name")) for entry in excluded
            if isinstance(entry, dict) and not entry.get("datasource_id") and entry.get("shared") is not True
        }
        kept = {entry.get("id") for entry in granted if isinstance(entry, dict)}
        return [
            {"id": entry.get("id"), "name": entry.get("name")}
            for entry in previous.datasource_grants or []
            if isinstance(entry, dict)
            and entry.get("id") not in kept
            and (entry.get("connector_id"), entry.get("id")) not in excluded_ids
            and (entry.get("shared") is True or (entry.get("connector_id"), entry.get("name")) not in excluded_names)
        ]

    def reap_orphaned_runs(
        self,
        error: str = "Run orphaned by a server restart before it completed.",
        started_before: datetime | None = None,
        executed: list[ScheduleRun] | None = None,
    ) -> int:
        """Mark every run still in ``running`` as ``failed``.

        A crash/restart while a run is in flight leaves its ``ScheduleRun`` in
        ``running`` forever. Because the scheduler's due-check skips schedules
        with a running run, a single stale row wedges that schedule
        permanently. Returns the number of runs reaped.

        ``started_before`` limits it to runs that began before then. Where
        other processes share the database, a newer run may still be live on
        one of them, and reaping it would let the due-check fire its slot a
        second time.

        A reaped run gives its cron slot back, so the slot it left due fires
        again on the next poll, as it did before runs claimed slots.

        Each reaped run that had claimed execution, other than a trial, goes
        on ``executed``, so the caller can tell its owner it didn't finish.
        """
        query = self.session.select(ScheduleRun).where(ScheduleRun.status == RunStatus.running)
        if started_before is not None:
            query = query.where(ScheduleRun.started_at < started_before)
        runs = self.session.exec(query).all()
        now = datetime.now(timezone.utc)
        for run in runs:
            settle_run(run, _lost_outcome(run), error=error, release_slot=True, now=now)
            self.session.add(run)
            if executed is not None and run.execution_claimed_at is not None and not run.trial:
                executed.append(run)
        self.session.commit()
        return len(runs)

    def schedules_for_conversations(self, conversation_ids: list[UUID]) -> dict[UUID, UUID]:
        """The schedule each of these conversations is a run of, for the
        conversations that are runs: ``{conversation_id: schedule_id}``.

        One indexed lookup for the conversations a page returns, however long
        the schedules' history. Limited to schedules the caller owns, as the
        conversations themselves are.
        """
        if not conversation_ids:
            return {}
        stmt = (
            sa.select(ScheduleRun.conversation_id, ScheduleRun.schedule_id)
            .join(Schedule, Schedule.id == ScheduleRun.schedule_id)
            .where(ScheduleRun.conversation_id.in_(conversation_ids))  # type: ignore[union-attr]
        )
        scope = self.session.scope
        if scope.org_mode:
            stmt = stmt.where(Schedule.org_id == scope.org_id, Schedule.created_by == scope.user_id)
        return {row[0]: row[1] for row in unsafe_unscoped_session(self.session).execute(stmt)}

    def run_counts(self, schedule_ids: list[UUID]) -> dict[UUID, int]:
        """How many runs each schedule has had, over its whole history."""
        if not schedule_ids:
            return {}
        rows = unsafe_unscoped_session(self.session).execute(
            sa.select(ScheduleRun.schedule_id, sa.func.count())
            .where(ScheduleRun.schedule_id.in_(schedule_ids))  # type: ignore[attr-defined]
            .group_by(ScheduleRun.schedule_id)
        ).all()
        return {row[0]: row[1] for row in rows}

    def org_runs_in_flight(self, org_id: str, *, lock: bool = False) -> int:
        """How many of the organization's scheduled runs are going now, on any
        replica.

        With ``lock`` on PostgreSQL, first takes the organization's advisory
        lock for the rest of the transaction, so two replicas claiming runs
        for one organization at once count one after the other, and the later
        one sees the earlier one's run. SQLite needs no lock: it lets one
        writer in at a time, and it only backs a single server.
        """
        if lock:
            self.lock_org_runs(org_id)
        return unsafe_unscoped_session(self.session).execute(
            sa.select(sa.func.count())
            .select_from(ScheduleRun)
            .join(Schedule, Schedule.id == ScheduleRun.schedule_id)
            .where(Schedule.org_id == org_id)
            .where(ScheduleRun.status == RunStatus.running)
        ).scalar_one()

    def lock_org_runs(self, org_id: str) -> None:
        """Take the organization's run lock (org_runs_in_flight) for the rest
        of the transaction.

        A transaction that also locks the schedule row takes this lock first:
        Run now holds it while its insert waits for that row, so the opposite
        order deadlocks."""
        raw = unsafe_unscoped_session(self.session)
        if raw.get_bind().dialect.name != "postgresql":
            return
        from cowork.services.shared_resources import advisory_lock_key

        raw.execute(
            sa.text("SELECT pg_advisory_xact_lock(:key)"),
            {"key": advisory_lock_key(b"cowork\0schedule_org_runs\0" + org_id.encode())},
        )

    def reap_lapsed_runs(
        self, *, now: datetime, error: str, abandoned: list[AbandonedTurn] | None = None,
        exclude_run_ids: frozenset[UUID] = frozenset(),
        executed: list[ScheduleRun] | None = None,
    ) -> list[ScheduleRun]:
        """Fail every running run whose lease ran out: its process stopped
        renewing it, so it died without recording how the run ended.

        A run that never claimed execution never started its turn, so it
        gives its cron slot back and the slot fires again. A run that did may
        have done its work, so it keeps the slot, and the caller consumes it
        rather than run that work twice. Returns those runs. Staged only: the
        caller commits.

        Rows are locked as they are read, skipping any row already locked: a
        run linking its conversation (set_run_conversation) or another
        replica's reap holds it, and the next poll reads it as committed.

        Each reaped run that linked a conversation, manual runs included, goes
        on ``abandoned`` (AbandonedTurn): its turn may still be running in a
        pod that nobody is recording.

        Each reaped run that claimed execution, manual runs included, goes on
        ``executed``: its slot doesn't run again, so it ended for good.
        """
        runs = self.session.exec(
            self.session.select(ScheduleRun)
            .where(ScheduleRun.status == RunStatus.running)
            .where(ScheduleRun.lease_expires_at.is_not(None))  # type: ignore[union-attr]
            .where(ScheduleRun.lease_expires_at < now)  # type: ignore[operator]
            .where(ScheduleRun.id.not_in(exclude_run_ids))
            .with_for_update(skip_locked=True)
        ).all()
        kept: list[ScheduleRun] = []
        for run in runs:
            if run.conversation_id is not None and abandoned is not None:
                abandoned.append(AbandonedTurn(
                    conversation_id=str(run.conversation_id),
                    run_started_at=_utc(run.started_at),
                    lease_expired_at=_utc(run.lease_expires_at),
                ))
            settle_run(run, _lost_outcome(run), error=error, release_slot=run.execution_claimed_at is None, now=now)
            if run.execution_claimed_at is not None:
                if executed is not None:
                    executed.append(run)
                if run.slot_at is not None:
                    kept.append(run)
            self.session.add(run)
        return kept

    def last_finished_run(self, schedule_id: UUID) -> ScheduleRun | None:
        """Latest finished manual run or cron run that retained its occurrence."""
        parent = self.session.select(Schedule).where(Schedule.id == schedule_id)
        if self.session.scope.org_mode:
            parent = parent.where(Schedule.created_by == self.session.scope.user_id)
        if self.session.exec(parent).first() is None:
            return None
        return self.session.exec(
            self.session.select(ScheduleRun)
            .where(ScheduleRun.schedule_id == schedule_id)
            .where(ScheduleRun.status != RunStatus.running)
            .where(sa.or_(ScheduleRun.is_manual == sa.true(), ScheduleRun.slot_at.is_not(None)))
            .order_by(ScheduleRun.finished_at.desc(), ScheduleRun.started_at.desc())  # type: ignore[union-attr]
            .limit(1)
        ).first()

    def list_runs(self, schedule_id: UUID, limit: int = 100) -> list[ScheduleRun]:
        # Anchor on parent visibility (child table, request-reachable).
        _stmt = self.session.select(Schedule).where(Schedule.id == schedule_id)
        if self.session.scope.org_mode:
            _stmt = _stmt.where(Schedule.created_by == self.session.scope.user_id)
        if self.session.exec(_stmt).first() is None:
            return []
        return list(
            self.session.exec(
                self.session.select(ScheduleRun)
                .where(ScheduleRun.schedule_id == schedule_id)
                .order_by(ScheduleRun.started_at.desc())  # type: ignore[union-attr]
                .limit(limit)
            ).all()
        )
