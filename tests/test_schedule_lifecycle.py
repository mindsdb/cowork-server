"""The schedule lifecycle's transition table, checked pair by pair."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from cowork.schedule_lifecycle import (
    TRANSITIONS, ScheduleConflict, ScheduleEvent, ScheduleState, allowed_actions, apply, sources,
)

S, E = ScheduleState, ScheduleEvent
NOW = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)

# Every (state, event) pair, and where it leads. None is refused.
EXPECTED = {
    S.active: {E.pause: S.paused, E.resume: S.active, E.retime: None, E.one_off_ran: S.done,
               E.found_late: S.missed, E.failing: S.auto_paused, E.cannot_run: S.disabled},
    S.paused: {E.pause: S.paused, E.resume: S.active, E.retime: None, E.one_off_ran: S.done,
               E.found_late: None, E.failing: S.auto_paused, E.cannot_run: S.disabled},
    S.auto_paused: {E.pause: S.auto_paused, E.resume: S.active, E.retime: None, E.one_off_ran: S.auto_paused,
                    E.found_late: None, E.failing: S.auto_paused, E.cannot_run: S.disabled},
    S.missed: {E.pause: None, E.resume: None, E.retime: S.active, E.one_off_ran: S.done,
               E.found_late: None, E.failing: S.auto_paused, E.cannot_run: S.disabled},
    S.done: {E.pause: None, E.resume: None, E.retime: S.active, E.one_off_ran: S.done,
             E.found_late: None, E.failing: S.auto_paused, E.cannot_run: S.disabled},
    S.disabled: {E.pause: None, E.resume: None, E.retime: None, E.one_off_ran: S.disabled,
                 E.found_late: None, E.failing: S.disabled, E.cannot_run: S.disabled},
}


def _schedule(state, *, cadence="daily", next_run_at=NOW + timedelta(hours=1)):
    return SimpleNamespace(state=state, state_changed_at=None, cadence=cadence, next_run_at=next_run_at)


def test_the_expected_table_covers_every_pair():
    assert set(EXPECTED) == set(S)
    assert all(set(events) == set(E) for events in EXPECTED.values())


@pytest.mark.parametrize(("state", "event"), [(s, e) for s in S for e in E])
def test_each_pair_leads_where_the_table_says(state, event):
    expected = EXPECTED[state][event]
    assert TRANSITIONS[event].get(state) == expected
    schedule = _schedule(state)
    if expected is None:
        with pytest.raises(ScheduleConflict):
            apply(schedule, event, now=NOW)
        assert (schedule.state, schedule.state_changed_at) == (state, None)
        return
    changed = apply(schedule, event, now=NOW)
    assert schedule.state == expected
    assert changed is (expected != state)
    assert schedule.state_changed_at == (NOW if changed else None)


def test_a_disabled_task_says_why_it_cant_be_resumed():
    with pytest.raises(ScheduleConflict, match="can't run"):
        apply(_schedule(S.disabled), E.resume)


@pytest.mark.parametrize(("event", "expected"), [
    (E.found_late, {"active"}),
    (E.failing, {"active", "paused", "missed", "done"}),
])
def test_sources_are_the_states_an_event_moves_out_of(event, expected):
    assert set(sources(event)) == expected


@pytest.mark.parametrize(("state", "cadence", "next_run_at", "expected"), [
    (S.active, "daily", NOW - timedelta(days=1), ["pause"]),
    (S.paused, "daily", NOW - timedelta(days=1), ["resume"]),
    (S.auto_paused, "daily", NOW - timedelta(days=1), ["resume"]),
    (S.paused, "once", NOW + timedelta(hours=1), ["resume"]),
    (S.paused, "once", NOW - timedelta(hours=1), []),
    (S.auto_paused, "once", NOW - timedelta(hours=1), []),
    (S.missed, "once", NOW - timedelta(hours=1), []),
    (S.done, "once", NOW - timedelta(hours=1), []),
    (S.disabled, "daily", NOW + timedelta(hours=1), []),
])
def test_allowed_actions(state, cadence, next_run_at, expected):
    assert allowed_actions(_schedule(state, cadence=cadence, next_run_at=next_run_at), NOW) == expected
