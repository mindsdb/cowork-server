"""A scheduled task's lifecycle. Every change to `Schedule.state` goes through
`apply`, or, where replicas could race, a conditional UPDATE on `sources`;
both read TRANSITIONS, so that table is the whole machine."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from cowork.common.datetime_utils import ensure_utc


class ScheduleState(str, Enum):
    active = "active"
    paused = "paused"  # by the user
    auto_paused = "auto_paused"  # by repeated failed runs
    missed = "missed"  # a one-off found too late to run on its own; Run now still runs it
    done = "done"  # a one-off that has run
    disabled = "disabled"  # its owner's account can't be found, so it can never run


class ScheduleEvent(str, Enum):
    pause = "pause"
    resume = "resume"
    retime = "retime"  # an edit gave a missed or done one-off a time still to come
    one_off_ran = "one_off_ran"  # a cron run, or a completed Run now of a missed one-off
    found_late = "found_late"
    failing = "failing"  # MAX_FAILED_SLOTS cron slots in a row failed
    cannot_run = "cannot_run"


class ScheduleConflict(Exception):
    """An action the schedule's state does not allow; the message says why."""


S, E = ScheduleState, ScheduleEvent

# event -> {from: to}. A state missing from an event's row refuses it. A row
# that keeps a state lists where the event can legitimately arrive, such as a
# pause pressed twice, or a slot that fails after the task was paused.
TRANSITIONS: dict[ScheduleEvent, dict[ScheduleState, ScheduleState]] = {
    E.pause: {S.active: S.paused, S.paused: S.paused, S.auto_paused: S.auto_paused},
    E.resume: {S.active: S.active, S.paused: S.active, S.auto_paused: S.active},
    E.retime: {S.missed: S.active, S.done: S.active},
    E.one_off_ran: {S.active: S.done, S.paused: S.done, S.missed: S.done, S.done: S.done,
                    S.auto_paused: S.auto_paused, S.disabled: S.disabled},
    E.found_late: {S.active: S.missed},
    E.failing: {**{s: S.auto_paused for s in S if s != S.disabled}, S.disabled: S.disabled},
    E.cannot_run: {s: S.disabled for s in S},
}

PASSED = "This one-time task's time has passed. Run it now, or edit it to give it a new time."
_REFUSED = {E.pause: "This task has no upcoming run to pause.", E.resume: PASSED}
_CANNOT_RUN = "This task can't run: the account it belongs to can't be found. Delete it and create it again."


def apply(schedule, event: ScheduleEvent, *, now: datetime | None = None) -> bool:
    """Move `schedule` along `event`, staged on the row; True if its state
    changed. Raises ScheduleConflict for a pair the table refuses."""
    state = ScheduleState(schedule.state)
    to = TRANSITIONS[event].get(state)
    if to is None:
        raise ScheduleConflict(_CANNOT_RUN if state == S.disabled else _REFUSED.get(event, f"Can't {event.value} a {state.value} task."))
    if to == state:
        return False
    schedule.state, schedule.state_changed_at = to, now or datetime.now(timezone.utc)
    return True


def sources(event: ScheduleEvent) -> list[str]:
    """The states `event` moves out of, for a conditional UPDATE."""
    return [state.value for state, to in TRANSITIONS[event].items() if to != state]


def time_left(schedule, now: datetime) -> bool:
    """False for a one-off whose time has passed, which can't be resumed."""
    return schedule.cadence != "once" or ensure_utc(schedule.next_run_at) > now


def allowed_actions(schedule, now: datetime | None = None) -> list[str]:
    """Which of pause and resume the task allows now."""
    state = ScheduleState(schedule.state)
    if state == S.active:
        return ["pause"]
    resumable = state in (S.paused, S.auto_paused) and time_left(schedule, now or datetime.now(timezone.utc))
    return ["resume"] if resumable else []
