"""The schedule lifecycle's transition table, checked pair by pair."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.schedule_lifecycle import (
    ACCOUNT_MISSING, TRANSITIONS, ScheduleConflict, ScheduleEvent, ScheduleState, allowed_actions, apply, state_of,
)

S, E = ScheduleState, ScheduleEvent
NOW = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)
EARLIER = NOW - timedelta(days=1)

# Every (state, event) pair, and where it leads. None is refused.
EXPECTED = {
    S.active: {E.pause: S.paused, E.resume: S.active, E.retime: None, E.one_off_ran: S.done},
    S.paused: {E.pause: S.paused, E.resume: S.active, E.retime: None, E.one_off_ran: S.done},
    S.auto_paused: {E.pause: S.auto_paused, E.resume: S.active, E.retime: None, E.one_off_ran: S.auto_paused},
    S.missed: {E.pause: None, E.resume: None, E.retime: S.active, E.one_off_ran: S.done},
    S.done: {E.pause: None, E.resume: None, E.retime: S.active, E.one_off_ran: S.done},
    S.disabled: {E.pause: None, E.resume: None, E.retime: None, E.one_off_ran: None},
}


@pytest.fixture(autouse=True)
def _org_mode(monkeypatch):
    # Where tasks run as their owner, so a row with none reads as disabled.
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def _schedule(state, *, cadence="once", next_run_at=NOW + timedelta(hours=1)):
    """A row whose columns spell `state`, as the scheduler and services write them."""
    return SimpleNamespace(
        enabled=state == S.active, paused_at=EARLIER if state == S.paused else None,
        auto_paused_at=EARLIER if state == S.auto_paused else None,
        missed_at=EARLIER if state == S.missed else None, cadence=cadence, next_run_at=next_run_at,
        org_id=None if state == S.disabled else "org", created_by=None if state == S.disabled else "user",
    )


def _columns(row):
    return (row.enabled, row.paused_at, row.auto_paused_at, row.missed_at)


def test_the_expected_table_covers_every_pair():
    assert set(EXPECTED) == set(S)
    assert all(set(events) == set(E) for events in EXPECTED.values())


@pytest.mark.parametrize("state", list(S))
def test_each_state_reads_back_from_its_columns(state):
    assert state_of(_schedule(state)) == state


def test_a_recurring_task_switched_off_without_a_pause_reads_as_paused():
    # Rows from before pauses were recorded.
    row = SimpleNamespace(
        enabled=False, paused_at=None, auto_paused_at=None, missed_at=None, cadence="daily",
        org_id="org", created_by="user",
    )
    assert state_of(row) == S.paused


@pytest.mark.parametrize("cadence", ["daily", "once"])
@pytest.mark.parametrize("enabled", [True, False])
def test_a_task_with_no_owner_reads_as_disabled_whatever_its_columns(cadence, enabled):
    # The scheduler switches it off after its run fails, which would otherwise
    # read as paused (recurring) or done (one-off) and offer Resume.
    row = SimpleNamespace(
        enabled=enabled, paused_at=None, auto_paused_at=None, missed_at=None, cadence=cadence,
        next_run_at=NOW + timedelta(hours=1), org_id="org", created_by=None,
    )
    assert state_of(row) == S.disabled
    assert allowed_actions(row, NOW) == []
    with pytest.raises(ScheduleConflict, match=ACCOUNT_MISSING):
        apply(row, E.resume, now=NOW)


def test_a_desktop_task_has_no_owner_and_still_runs(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    row = SimpleNamespace(
        enabled=True, paused_at=None, auto_paused_at=None, missed_at=None, cadence="daily",
        org_id=None, created_by=None,
    )
    assert state_of(row) == S.active


@pytest.mark.parametrize(("state", "event"), [(s, e) for s in S for e in E])
def test_each_pair_leads_where_the_table_says(state, event):
    expected = EXPECTED[state][event]
    assert TRANSITIONS[event].get(state) == expected
    schedule = _schedule(state)
    before = _columns(schedule)
    if expected is None:
        with pytest.raises(ScheduleConflict):
            apply(schedule, event, now=NOW)
        assert _columns(schedule) == before
        return
    changed = apply(schedule, event, now=NOW)
    assert state_of(schedule) == expected
    assert changed is (expected != state)
    if not changed:
        assert _columns(schedule) == before, "a kept state keeps when it began"
    else:
        stamped = [at for at in _columns(schedule)[1:] if at is not None]
        assert stamped == ([] if expected in (S.active, S.done) else [NOW])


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
