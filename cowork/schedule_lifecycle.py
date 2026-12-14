"""A scheduled task's lifecycle. A task's state is read from its owner and
its `enabled`, `paused_at`, `auto_paused_at` and `missed_at` columns, and every change to it
goes through `apply`, so TRANSITIONS is the whole machine. The exceptions are
the scheduler's two race-safe UPDATEs (a one-off found too late, an auto-pause),
which write the same columns directly."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from cowork.common.datetime_utils import ensure_utc
from cowork.db.scoped import MissingTenantScopeError, service_principal_for


class ScheduleState(str, Enum):
    active = "active"
    paused = "paused"  # by the user
    auto_paused = "auto_paused"  # by repeated failed runs
    missed = "missed"  # a one-off found too late to run on its own; Run now still runs it
    done = "done"  # a one-off that has run
    disabled = "disabled"  # its account can't be found, so it can never run


class ScheduleEvent(str, Enum):
    pause = "pause"
    resume = "resume"
    retime = "retime"  # an edit gave a missed or done one-off a time still to come
    one_off_ran = "one_off_ran"  # a cron run, or a completed Run now of a missed one-off


class ScheduleConflict(Exception):
    """An action the schedule's state does not allow; the message says why."""


S, E = ScheduleState, ScheduleEvent

# event -> {from: to}. A state missing from an event's row refuses it. A row
# that keeps a state lists where the event can legitimately arrive, such as a
# pause pressed twice, or a one-off's run ending after its failures
# auto-paused it.
TRANSITIONS: dict[ScheduleEvent, dict[ScheduleState, ScheduleState]] = {
    E.pause: {S.active: S.paused, S.paused: S.paused, S.auto_paused: S.auto_paused},
    E.resume: {S.active: S.active, S.paused: S.active, S.auto_paused: S.active},
    E.retime: {S.missed: S.active, S.done: S.active},
    E.one_off_ran: {S.active: S.done, S.paused: S.done, S.missed: S.done, S.done: S.done,
                    S.auto_paused: S.auto_paused},
}

PASSED = "This one-time task's time has passed. Run it now, or edit it to give it a new time."
ACCOUNT_MISSING = "This task can't run: the account it belongs to can't be found."
_REFUSED = {E.pause: "This task has no upcoming run to pause.", E.resume: PASSED}


def account_missing(schedule) -> bool:
    """True where the deployment runs a task as its owner and the row names
    none, as on rows made before owners were recorded."""
    try:
        service_principal_for(schedule.org_id, schedule.created_by)
    except MissingTenantScopeError:
        return True
    return False


def state_of(schedule) -> ScheduleState:
    # Read from the row, not stored: no event leads out of it, and the
    # columns the scheduler leaves would otherwise read as paused or done.
    if account_missing(schedule):
        return S.disabled
    if schedule.auto_paused_at is not None:
        return S.auto_paused
    if schedule.paused_at is not None:
        return S.paused
    if schedule.missed_at is not None:
        return S.missed
    if not schedule.enabled:
        return S.done if schedule.cadence == "once" else S.paused
    return S.active


def apply(schedule, event: ScheduleEvent, *, now: datetime | None = None) -> bool:
    """Move `schedule` along `event`, staged on the row; True if its state
    changed. Raises ScheduleConflict for a pair the table refuses."""
    state = state_of(schedule)
    to = TRANSITIONS[event].get(state)
    if to is None:
        raise ScheduleConflict(
            ACCOUNT_MISSING if state == S.disabled
            else _REFUSED.get(event, f"Can't {event.value} a {state.value} task.")
        )
    if to == state:
        return False
    now = now or datetime.now(timezone.utc)
    schedule.enabled = to == S.active
    schedule.paused_at = now if to == S.paused else None
    schedule.auto_paused_at = now if to == S.auto_paused else None
    schedule.missed_at = now if to == S.missed else None
    return True


def time_left(schedule, now: datetime) -> bool:
    """False for a one-off whose time has passed, which can't be resumed."""
    return schedule.cadence != "once" or ensure_utc(schedule.next_run_at) > now


def allowed_actions(schedule, now: datetime | None = None) -> list[str]:
    """Which of pause and resume the task allows now."""
    state = state_of(schedule)
    if state == S.active:
        return ["pause"]
    resumable = state in (S.paused, S.auto_paused) and time_left(schedule, now or datetime.now(timezone.utc))
    return ["resume"] if resumable else []
