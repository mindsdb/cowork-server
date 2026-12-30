"""Every run records what is known of its execution (`outcome`), including
whether its agent acted before it failed. A schedule has one run going at a
time, and one process runs at most three scheduled runs at once.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import create_engine, inspect, text

from cowork import scheduler
from cowork.common.datetime_utils import ensure_utc
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.migrations import run_schema_migrations
from cowork.db.scoped import SYSTEM_SCOPE, ScopedSession
from cowork.db.session import get_open_session
from cowork.models.schedule import Schedule, ScheduleRun
from cowork.schemas.schedules import AttemptOutcome, RunStatus
from cowork.services.projects import GENERAL_PROJECT_ID
from cowork.services.schedules import ScheduleRunService, ScheduleService
from cowork.streaming.buffer import FileStreamBuffer

# A slot that came due a minute ago, so the poll's missed-run pass leaves it due.
SLOT = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(microsecond=0)


@pytest.fixture(autouse=True)
def _fresh_scheduler(monkeypatch):
    monkeypatch.setattr(scheduler, "_scheduler_task", None)
    monkeypatch.setattr(scheduler, "_scheduled_runs", set())
    monkeypatch.setattr(scheduler, "_admission", scheduler._Admission(scheduler._runs_per_process))


def _make_schedule(*, cadence: str = "daily", next_run_at: datetime = SLOT) -> UUID:
    session = get_open_session()
    try:
        return ScheduleService(ScopedSession(session, SYSTEM_SCOPE)).create_schedule(
            title=f"outcomes {uuid4()}", prompt="do the thing", cadence=cadence, next_run_at=next_run_at,
            model="default", timezone="UTC", project_id=GENERAL_PROJECT_ID, enabled=True,
        ).id
    finally:
        session.close()


def _delete_schedule(schedule_id: UUID) -> None:
    from sqlmodel import select

    from cowork.models.conversation import Conversation
    from cowork.services.conversations import ConversationService

    session = get_open_session()
    try:
        scoped = ScopedSession(session, SYSTEM_SCOPE)
        title = session.get(Schedule, schedule_id).title
        for conversation_id in session.exec(select(Conversation.id).where(Conversation.topic == title)).all():
            ConversationService(scoped).delete_conversation(conversation_id)
        ScheduleService(scoped).delete_schedule(schedule_id)
    finally:
        session.close()


@pytest.fixture
def schedule_id():
    created = _make_schedule()
    yield created
    _delete_schedule(created)


@pytest.fixture
def turns(monkeypatch):
    """A turn handler that counts the turns it starts and ends each at once,
    and a switch for what the finished turn's records show."""
    import cowork.handlers.responses as responses_mod

    started: list[str] = []
    ending = SimpleNamespace(reason="completed", acted=True, stopped_by=None, handed_over=None)

    class CountingHandler:
        def __init__(self, *, principal=None, interactive=True, schedule_id=None, schedule_timezone=None):
            pass

        async def handle(self, request):
            started.append(request.conversation)

            async def stream():
                if False:
                    yield

            return stream()

    async def evidence(_conversation_id):
        return scheduler._TurnEvidence(
            reason=ending.reason, acted=ending.acted, stopped_by=ending.stopped_by, handed_over=ending.handed_over,
        )

    monkeypatch.setattr(responses_mod, "ResponsesHandler", CountingHandler)
    monkeypatch.setattr(scheduler, "_turn_evidence", evidence)
    return SimpleNamespace(started=started, ending=ending)


def _runs(schedule_id: UUID) -> list[ScheduleRun]:
    """The schedule's runs, oldest first."""
    session = get_open_session()
    try:
        return list(reversed(ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).list_runs(schedule_id)))
    finally:
        session.close()


def _schedule(schedule_id: UUID) -> Schedule:
    session = get_open_session()
    try:
        return ScheduleService(ScopedSession(session, SYSTEM_SCOPE)).get_schedule(schedule_id)
    finally:
        session.close()


def _poll(schedule_id: UUID) -> list[scheduler.DueSlot]:
    """One poll's due slots for this schedule. Other tests share the database
    and may leave schedules of their own due."""
    session = get_open_session()
    try:
        return [slot for slot in scheduler._poll(ScopedSession(session, SYSTEM_SCOPE)) if slot.schedule_id == schedule_id]
    finally:
        session.close()


async def _run(slot: scheduler.DueSlot) -> None:
    await scheduler.execute_schedule(slot.schedule_id, slot_at=slot.slot_at)


@pytest.mark.parametrize(
    ("reason", "acted", "outcome"),
    [
        ("error", False, AttemptOutcome.failed_before_execution),
        ("error", True, AttemptOutcome.failed_during_execution),
        ("completed", True, AttemptOutcome.completed),
        ("cancelled", True, AttemptOutcome.cancelled),
        (None, True, AttemptOutcome.uncertain),
    ],
)
async def test_a_turn_records_its_outcome_and_consumes_its_slot(schedule_id, turns, reason, acted, outcome):
    turns.ending.reason, turns.ending.acted = reason, acted
    (first,) = _poll(schedule_id)
    await _run(first)

    (run,) = _runs(schedule_id)
    assert run.outcome == outcome
    assert ensure_utc(_schedule(schedule_id).next_run_at) > SLOT
    assert _poll(schedule_id) == []


@pytest.mark.parametrize(
    ("stopped_by", "setting"),
    [
        ("round_cap", "Max Steps per Task"),
        ("spend_ceiling", "Max Tokens per Task"),
        ("handback_budget", "Max Auto-Continues"),
    ],
)
async def test_a_turn_that_stops_at_a_limit_is_not_a_success(schedule_id, turns, stopped_by, setting):
    turns.ending.stopped_by = stopped_by
    (first,) = _poll(schedule_id)
    await _run(first)

    (run,) = _runs(schedule_id)
    assert (run.status, run.outcome) == (RunStatus.failed, AttemptOutcome.stopped_at_limit)
    assert setting in run.error
    schedule = _schedule(schedule_id)
    assert schedule.last_error == run.error
    # The slot is used up, and the run counts toward the failure streak: a
    # task that stops at its limit every time would keep spending otherwise.
    assert ensure_utc(schedule.next_run_at) > SLOT
    assert (schedule.consecutive_failures, schedule.auto_paused_at) == (1, None)


async def test_partial_refusal_counts_as_done_without_pausing(schedule_id, turns):
    turns.ending.stopped_by = "partial_refusal"
    # Repeat the three scheduled runs from ENG-5475, starting with a
    # failure streak that the first delivered result should clear.
    for index in range(3):
        with get_open_session() as session:
            schedule = session.get(Schedule, schedule_id)
            schedule.next_run_at = SLOT + timedelta(seconds=5 * index)
            if index == 0:
                schedule.consecutive_failures = 2
            session.add(schedule)
            session.commit()
        (slot,) = _poll(schedule_id)
        await _run(slot)
        schedule = _schedule(schedule_id)
        assert (schedule.consecutive_failures, schedule.auto_paused_at, schedule.last_error) == (0, None, None)
        assert ensure_utc(schedule.next_run_at) > slot.slot_at
        assert _poll(schedule_id) == []

    runs = _runs(schedule_id)
    assert len(runs) == 3
    assert [str(run.conversation_id) for run in runs] == turns.started
    assert all((run.status, run.outcome, run.error) == (RunStatus.success, AttemptOutcome.partial_refusal, None)
               for run in runs)


async def test_declined_task_is_neither_success_nor_waiting(schedule_id, turns):
    # The default fixture acted, but an action alone does not establish delivery.
    turns.ending.stopped_by = "task_refused"
    (slot,) = _poll(schedule_id)
    await _run(slot)
    (run,) = _runs(schedule_id)
    assert (run.status, run.outcome) == (RunStatus.failed, AttemptOutcome.task_refused)
    assert "declined" in run.error
    assert str(run.conversation_id) == turns.started[0]
    assert _schedule(schedule_id).consecutive_failures == 1
    assert _poll(schedule_id) == []


async def test_run_waiting_for_an_answer_keeps_its_conversation(schedule_id, turns):
    from cowork.models.notice import Notice
    from sqlmodel import select

    turns.ending.stopped_by = "question_unanswered"
    (slot,) = _poll(schedule_id)
    await _run(slot)
    (run,) = _runs(schedule_id)
    assert (run.status, run.outcome) == (RunStatus.failed, AttemptOutcome.waiting_for_user)
    assert str(run.conversation_id) == turns.started[0]
    with get_open_session() as session:
        notice = session.exec(select(Notice).where(Notice.source_id == str(run.id))).one()
        assert notice.target["outcome"] == "waiting_for_user"
        assert notice.target["conversationId"] == str(run.conversation_id)
    assert _poll(schedule_id) == []
    # Waiting on its owner is not the task failing: it never pauses the task.
    assert _schedule(schedule_id).consecutive_failures == 0


async def test_a_completed_reply_settles_the_run_it_answered(schedule_id, turns):
    from cowork.services.schedules import settle_answered_run

    turns.ending.stopped_by = "question_unanswered"
    (slot,) = _poll(schedule_id)
    await _run(slot)
    (run,) = _runs(schedule_id)

    def settle(conversation_id):
        with get_open_session() as session:
            return settle_answered_run(ScopedSession(session, SYSTEM_SCOPE), conversation_id=conversation_id)

    assert settle(uuid4()) is False
    assert settle(run.conversation_id) is True
    (run,) = _runs(schedule_id)
    assert (run.status, run.outcome, run.error) == (RunStatus.success, AttemptOutcome.completed, None)
    assert _schedule(schedule_id).last_error is None
    assert settle(run.conversation_id) is False


@pytest.mark.parametrize(("reason", "settled"), [("completed", True), ("cancelled", False), ("error", False)])
async def test_only_a_reply_that_completes_settles_the_run(schedule_id, turns, monkeypatch, reason, settled):
    from cowork.services.push import hooks

    turns.ending.stopped_by = "question_unanswered"
    (slot,) = _poll(schedule_id)
    await _run(slot)
    (run,) = _runs(schedule_id)

    async def terminal_reason(_handle):
        return reason

    monkeypatch.setattr(hooks, "_terminal_reason", terminal_reason)
    await scheduler._settle_answered_run(SimpleNamespace(conversation_id=str(run.conversation_id)))
    (run,) = _runs(schedule_id)
    assert (run.outcome == AttemptOutcome.completed) is settled


def test_a_scheduled_turn_never_settles_a_run(monkeypatch):
    spawned = []
    monkeypatch.setattr("cowork.services.push.dispatch.spawn", lambda coro: (spawned.append(coro), coro.close()))
    lifecycle = SimpleNamespace(interactive=False, discarded=False, shutting_down=False)
    scheduler.turn_ended(SimpleNamespace(lifecycle=lifecycle, conversation_id=str(uuid4())))
    assert spawned == []
    lifecycle.interactive = True
    scheduler.turn_ended(SimpleNamespace(lifecycle=lifecycle, conversation_id=str(uuid4())))
    assert len(spawned) == 1


async def test_a_reply_to_an_older_run_leaves_a_newer_error(schedule_id, turns):
    from cowork.services.schedules import settle_answered_run

    turns.ending.stopped_by = "question_unanswered"
    (slot,) = _poll(schedule_id)
    await _run(slot)
    (waiting,) = _runs(schedule_id)
    turns.ending.stopped_by = "round_cap"
    with get_open_session() as session:
        schedule = session.get(Schedule, schedule_id)
        schedule.next_run_at = SLOT + timedelta(seconds=30)
        session.add(schedule)
        session.commit()
    (slot,) = _poll(schedule_id)
    await _run(slot)
    newer_error = _schedule(schedule_id).last_error
    assert "Max Steps" in newer_error

    with get_open_session() as session:
        assert settle_answered_run(ScopedSession(session, SYSTEM_SCOPE), conversation_id=waiting.conversation_id)
    assert _runs(schedule_id)[0].outcome == AttemptOutcome.completed
    assert _schedule(schedule_id).last_error == newer_error


async def test_a_task_that_keeps_stopping_at_a_limit_pauses_itself(schedule_id, turns):
    session = get_open_session()
    try:
        schedule = ScheduleService(ScopedSession(session, SYSTEM_SCOPE)).get_schedule(schedule_id)
        schedule.consecutive_failures = 2
        session.add(schedule)
        session.commit()
    finally:
        session.close()
    turns.ending.stopped_by = "round_cap"
    (first,) = _poll(schedule_id)
    await _run(first)

    schedule = _schedule(schedule_id)
    assert schedule.consecutive_failures == 3
    assert schedule.auto_paused_at is not None


async def test_a_turn_that_handed_its_browser_over_is_not_a_success(schedule_id, turns):
    # ENG-4340: a disconnected Gmail sent the agent to Google's sign-in page.
    turns.ending.handed_over = "Sign in to Gmail to read the newest email."
    (first,) = _poll(schedule_id)
    await _run(first)

    (run,) = _runs(schedule_id)
    assert (run.status, run.outcome) == (RunStatus.failed, AttemptOutcome.failed_during_execution)
    assert "Sign in to Gmail to read the newest email." in run.error
    schedule = _schedule(schedule_id)
    assert schedule.last_error == run.error
    # A task that needs a sign-in every time fails every time: it counts
    # toward auto-pause.
    assert ensure_utc(schedule.next_run_at) > SLOT
    assert schedule.consecutive_failures == 1


async def test_a_hand_back_that_is_not_a_limit_stays_completed(schedule_id, turns):
    turns.ending.stopped_by = "handback_stuck"
    (first,) = _poll(schedule_id)
    await _run(first)

    (run,) = _runs(schedule_id)
    assert (run.status, run.outcome) == (RunStatus.success, AttemptOutcome.completed)


async def test_a_setup_failure_before_the_turn_consumes_its_slot(schedule_id, turns, monkeypatch):
    import cowork.services.product_permissions as permissions

    async def refused(*_args, **_kwargs):
        raise RuntimeError("could not read the task's settings")

    monkeypatch.setattr(permissions, "require_product_permission", refused)
    (first,) = _poll(schedule_id)
    await _run(first)

    (run,) = _runs(schedule_id)
    assert run.outcome == AttemptOutcome.failed_before_execution
    assert turns.started == []
    assert ensure_utc(_schedule(schedule_id).next_run_at) > SLOT


async def test_a_passing_outage_before_the_turn_leaves_its_slot_due(schedule_id, turns, monkeypatch):
    """A permission service that is down leaves the slot due for the very
    next poll."""
    import cowork.services.product_permissions as permissions

    async def unavailable(*_args, **_kwargs):
        raise permissions.ProductPermissionUnavailable()

    monkeypatch.setattr(permissions, "require_product_permission", unavailable)
    (first,) = _poll(schedule_id)
    await _run(first)

    (run,) = _runs(schedule_id)
    assert run.outcome == AttemptOutcome.failed_before_execution
    assert _poll(schedule_id) == [first]


@pytest.mark.parametrize("failure", ["permission", "pool"])
@pytest.mark.parametrize("after_handoff", [False, True])
async def test_handler_outage_preserves_slot_only_before_handoff(
    schedule_id, turns, monkeypatch, failure, after_handoff,
):
    import cowork.handlers.responses as responses_mod
    from cowork.services.product_permissions import ProductPermissionUnavailable

    error = ProductPermissionUnavailable() if failure == "permission" else scheduler.PoolTimeoutError()
    original_handle = responses_mod.ResponsesHandler.handle

    async def handle(self, request):
        if not after_handoff:
            raise error
        await original_handle(self, request)

        async def stream():
            raise error
            yield  # Make the failure occur while draining the returned stream.

        return stream()

    monkeypatch.setattr(responses_mod.ResponsesHandler, "handle", handle)
    (first,) = _poll(schedule_id)
    await _run(first)

    (run,) = _runs(schedule_id)
    assert run.status == RunStatus.failed
    if after_handoff:
        assert run.outcome == AttemptOutcome.uncertain
        assert len(turns.started) == 1
        assert ensure_utc(_schedule(schedule_id).next_run_at) > SLOT
        assert _poll(schedule_id) == []
    else:
        assert run.outcome == AttemptOutcome.failed_before_execution
        assert turns.started == []
        assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT
        assert _poll(schedule_id) == [first]


async def test_a_run_whose_process_died_before_its_turn_records_it_and_fires_again(schedule_id, turns):
    session = get_open_session()
    try:
        ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).create_run(
            schedule_id, slot_at=SLOT, lease_seconds=-60,
        )
    finally:
        session.close()

    assert _poll(schedule_id) == [scheduler.DueSlot(schedule_id=schedule_id, slot_at=SLOT)]
    (lost,) = _runs(schedule_id)
    assert lost.outcome == AttemptOutcome.failed_before_execution


@pytest.mark.parametrize("reaper", ["lease", "restart"])
async def test_deleted_chat_does_not_erase_execution_claim(schedule_id, reaper):
    from cowork.services.conversations import ConversationService

    with get_open_session() as session:
        scoped = ScopedSession(session, SYSTEM_SCOPE)
        runs = ScheduleRunService(scoped)
        run = runs.create_run(schedule_id, slot_at=SLOT, lease_seconds=-60)
        conversation = ConversationService(scoped).create_conversation(
            topic=_schedule(schedule_id).title, project_id=GENERAL_PROJECT_ID,
        )
        assert runs.set_run_conversation(run.id, conversation.id)
        ConversationService(scoped).delete_conversation(conversation.id)

    (before,) = _runs(schedule_id)
    assert before.conversation_id is None
    assert before.execution_claimed_at is not None
    if reaper == "lease":
        assert _poll(schedule_id) == []
        assert ensure_utc(_schedule(schedule_id).next_run_at) > SLOT
    else:
        with get_open_session() as session:
            ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).reap_orphaned_runs()
    (after,) = _runs(schedule_id)
    assert after.status == RunStatus.failed
    assert after.outcome == AttemptOutcome.interrupted
    assert after.execution_claimed_at == before.execution_claimed_at


async def test_admission_warning_counts_only_slots_left(monkeypatch, caplog):
    import logging

    slots = [scheduler.DueSlot(schedule_id=uuid4(), slot_at=SLOT) for _ in range(3)]
    started = []
    blocked = asyncio.Event()

    async def poll(_fn, *, scope):
        return slots

    async def execute(schedule_id, **_kwargs):
        started.append(schedule_id)
        await blocked.wait()

    monkeypatch.setattr(scheduler, "_POLL_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(scheduler, "run_db", poll)
    monkeypatch.setattr(scheduler, "execute_schedule", execute)
    monkeypatch.setattr(scheduler, "_admission", scheduler._Admission(lambda: 1))
    with caplog.at_level(logging.WARNING, logger="cowork.scheduler"):
        scheduler.start_scheduler()
        try:
            async with asyncio.timeout(2):
                while not started:
                    await asyncio.sleep(0)
            records = [r for r in caplog.records if getattr(r, "event", None) == "schedule_admission_full"]
            assert records[0].levelno == logging.WARNING
            assert records[0].count == 2
        finally:
            loop = scheduler.stop_scheduler()
            if loop is not None:
                await asyncio.gather(loop, return_exceptions=True)
            blocked.set()
            await asyncio.gather(*scheduler._scheduled_runs)


async def test_due_slots_over_the_process_limit_stay_due_for_a_later_poll(monkeypatch):
    """With every place taken, the poll loop claims nothing; the slot is still
    due on the next poll."""
    started: list[UUID] = []
    slot = scheduler.DueSlot(schedule_id=uuid4(), slot_at=SLOT)
    polls: list[int] = []

    async def poll(_fn, *, scope):
        polls.append(1)
        return [slot]

    async def execute_schedule(schedule_id, **_kwargs):
        started.append(schedule_id)

    monkeypatch.setattr(scheduler, "_POLL_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(scheduler, "run_db", poll)
    monkeypatch.setattr(scheduler, "execute_schedule", execute_schedule)
    for _ in range(scheduler._runs_per_process()):
        assert scheduler.reserve_run_place()

    scheduler.start_scheduler()
    try:
        async with asyncio.timeout(2):
            while len(polls) < 3:
                await asyncio.sleep(0)
        assert started == []

        scheduler.release_run_place()
        async with asyncio.timeout(2):
            while not started:
                await asyncio.sleep(0)
        assert started[0] == slot.schedule_id
    finally:
        scheduler.stop_scheduler()


def test_a_run_place_is_given_back_when_its_run_ends():
    admission = scheduler._Admission(lambda: 1)
    assert admission.reserve()
    assert not admission.reserve()
    admission.release()
    assert admission.reserve()


# --- Run now ---------------------------------------------------------------


def _client() -> httpx.AsyncClient:
    from cowork.server import create_app

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://testserver")


async def _run_now(schedule_id: UUID) -> httpx.Response:
    async with _client() as client:
        return await client.post(f"/api/v1/schedules/{schedule_id}/run-now")


async def test_failed_conversation_commit_releases_manual_run(schedule_id, monkeypatch):
    from sqlalchemy.exc import IntegrityError

    from cowork.services.conversations import ConversationService

    with get_open_session() as session:
        existing = ConversationService(ScopedSession(session, SYSTEM_SCOPE)).create_conversation(
            topic=_schedule(schedule_id).title, project_id=GENERAL_PROJECT_ID,
        ).id
    create = ConversationService.create_conversation

    def duplicate(self, **kwargs):
        return create(self, conversation_id=existing, **kwargs)

    monkeypatch.setattr(ConversationService, "create_conversation", duplicate)
    with pytest.raises(IntegrityError):
        await _run_now(schedule_id)

    (run,) = _runs(schedule_id)
    assert run.status == RunStatus.failed
    assert run.outcome == AttemptOutcome.failed_before_execution
    assert run.lease_expires_at is None
    assert scheduler._admission.held == 0
    with get_open_session() as session:
        assert not ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).has_active_run(schedule_id)


async def test_run_now_is_refused_while_the_task_is_running(schedule_id):
    session = get_open_session()
    try:
        ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).create_run(schedule_id, lease_seconds=60)
    finally:
        session.close()

    answer = await _run_now(schedule_id)
    assert answer.status_code == 409
    assert "already running" in answer.json()["detail"]


async def test_two_run_now_presses_that_both_pass_the_check_start_one_run(schedule_id, monkeypatch):
    """The check before the claim can pass for two presses at once; the run
    row is the claim, and the schedule allows one `running` run, so the press
    that loses the insert is refused."""
    session = get_open_session()
    try:
        held = scheduler.claim_manual_run(ScopedSession(session, SYSTEM_SCOPE), schedule_id)
    finally:
        session.close()
    monkeypatch.setattr(ScheduleRunService, "has_active_run", lambda self, schedule_id: False)

    answer = await _run_now(schedule_id)
    assert answer.status_code == 409
    assert "already running" in answer.json()["detail"]
    assert [run.id for run in _runs(schedule_id) if run.status == RunStatus.running] == [held]
    assert scheduler._admission.held == 0


def test_concurrent_claims_for_one_schedule_start_one_run(schedule_id):
    import threading

    barrier = threading.Barrier(2)
    outcomes: list[str] = []

    def claim() -> None:
        session = get_open_session()
        try:
            barrier.wait()
            scheduler.claim_manual_run(ScopedSession(session, SYSTEM_SCOPE), schedule_id)
            outcomes.append("claimed")
        except scheduler.ScheduleBusy:
            outcomes.append("refused")
        finally:
            session.close()

    threads = [threading.Thread(target=claim) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(outcomes) == ["claimed", "refused"]
    assert len([run for run in _runs(schedule_id) if run.status == RunStatus.running]) == 1


async def test_a_cron_claim_while_a_run_now_holds_the_schedule_leaves_its_slot_due(schedule_id, turns):
    session = get_open_session()
    try:
        scheduler.claim_manual_run(ScopedSession(session, SYSTEM_SCOPE), schedule_id)
    finally:
        session.close()

    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)

    assert turns.started == []
    (run,) = _runs(schedule_id)
    assert run.is_manual
    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT, "the slot stays due"


async def test_run_now_runs_the_run_its_request_claimed(schedule_id, turns):
    answer = await _run_now(schedule_id)
    assert answer.status_code == 202, answer.text
    (run,) = _runs(schedule_id)
    assert run.is_manual and run.status == RunStatus.success
    assert str(run.conversation_id) == answer.json()["conversation_id"]


async def test_run_now_is_refused_when_the_process_is_at_its_limit(schedule_id):
    for _ in range(scheduler._runs_per_process()):
        assert scheduler.reserve_run_place()

    answer = await _run_now(schedule_id)
    assert answer.status_code == 409
    assert "Too many" in answer.json()["detail"]
    assert _runs(schedule_id) == []


async def test_run_now_gives_its_place_back_when_the_run_ends(schedule_id, turns):
    answer = await _run_now(schedule_id)
    assert answer.status_code == 202, answer.text
    assert scheduler._admission.held == 0
    (run,) = _runs(schedule_id)
    assert run.is_manual and run.outcome == AttemptOutcome.completed
    async with _client() as client:
        (shown,) = (await client.get(f"/api/v1/schedules/{schedule_id}/runs")).json()["runs"]
    assert shown["outcome"] == "completed"


async def test_a_run_lists_the_slot_it_was_for(schedule_id, turns):
    # The run list sets it beside the start time, so a late run shows.
    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)

    async with _client() as client:
        (shown,) = (await client.get(f"/api/v1/schedules/{schedule_id}/runs")).json()["runs"]
    assert datetime.fromisoformat(shown["slotAt"]) == SLOT


# --- What counts as the agent acting ----------------------------------------


def _sse(event: str, data: dict | None = None) -> str:
    import json

    return f"event: {event}\ndata: {json.dumps(data or {})}\n\n"


@pytest.mark.parametrize(
    ("frames", "acted"),
    [
        ([_sse("response.created"), _sse("response.memory_read", {"read": True}), _sse("response.failed")], False),
        ([_sse("response.created"), _sse("response.in_progress", {"phase": "model_wait"}), _sse("response.failed")], False),
        ([_sse("response.created"), _sse("response.in_progress", {"thought_role": "thought.tool"})], True),
        ([_sse("response.created"), _sse("response.output_text.delta", {"delta": "Hi"})], True),
    ],
)
def test_a_turn_acted_when_its_stream_holds_more_than_its_start_and_failure(tmp_path, monkeypatch, frames, acted):
    buffer = FileStreamBuffer(tmp_path / "turn.jsonl")

    async def fill():
        for frame in frames:
            await buffer.append("sse", {"sse": frame})
        await buffer.close("error")

    asyncio.run(fill())
    monkeypatch.setattr(scheduler, "registry", SimpleNamespace(get=lambda _cid: SimpleNamespace(buffer=buffer)))
    assert asyncio.run(scheduler._turn_activity("c1"))[0] is acted


@pytest.mark.parametrize(
    ("response", "stopped_by"),
    [
        ({"status": "incomplete", "incomplete_details": {"reason": "round_cap"}}, "round_cap"),
        ({"status": "completed", "incomplete_details": None}, None),
    ],
)
def test_a_turn_says_why_it_stopped_early_in_its_final_response(tmp_path, monkeypatch, response, stopped_by):
    buffer = FileStreamBuffer(tmp_path / "turn.jsonl")

    async def fill():
        await buffer.append("sse", {"sse": _sse("response.created")})
        await buffer.append("sse", {"sse": _sse("response.completed", {"response": response})})
        await buffer.close("completed")

    asyncio.run(fill())
    monkeypatch.setattr(scheduler, "registry", SimpleNamespace(get=lambda _cid: SimpleNamespace(buffer=buffer)))
    assert asyncio.run(scheduler._turn_stopped_by("c1")) == stopped_by
    assert asyncio.run(scheduler._turn_evidence("c1")).stopped_by == stopped_by


def _tool_frames(call_id: str, name: str, call: dict | str) -> list[str]:
    """A tool call's frames as the stream formatter writes them: its name, its
    input, then its result."""
    import json

    content = call if isinstance(call, str) else json.dumps(call)
    return [
        _sse("response.in_progress", {"thought_role": "thought.progress", "content": name, "tool_use_id": call_id}),
        _sse("response.in_progress", {"thought_role": "thought.progress", "content": content, "tool_use_id": call_id}),
        _sse("response.in_progress", {"thought_role": "thought.scratchpad_result", "content": "ok", "tool_use_id": call_id}),
    ]


@pytest.mark.parametrize(
    ("frames", "handed_over"),
    [
        (_tool_frames("t1", "browser", {"action": "open", "url": "https://mail.google.com"}), None),
        (
            _tool_frames("t1", "browser", {"action": "open", "url": "https://mail.google.com"})
            + _tool_frames("t2", "browser", {"action": "hand_to_user", "reason": "Sign in  to\nGmail."}),
            "Sign in to Gmail.",
        ),
        (_tool_frames("t1", "browser", {"action": "hand_to_user"}), "This step needs you."),
        # Another tool's input that names the action is not a hand-over.
        (_tool_frames("t1", "scratchpad", {"action": "hand_to_user"}), None),
        (_tool_frames("t1", "browser", "not json"), None),
    ],
)
def test_a_turn_says_when_it_handed_its_browser_over(tmp_path, monkeypatch, frames, handed_over):
    buffer = FileStreamBuffer(tmp_path / "turn.jsonl")

    async def fill():
        await buffer.append("sse", {"sse": _sse("response.created")})
        for frame in frames:
            await buffer.append("sse", {"sse": frame})
        await buffer.append("sse", {"sse": _sse("response.completed", {"response": {"status": "completed"}})})
        await buffer.close("completed")

    asyncio.run(fill())
    monkeypatch.setattr(scheduler, "registry", SimpleNamespace(get=lambda _cid: SimpleNamespace(buffer=buffer)))
    assert asyncio.run(scheduler._turn_handed_over("c1")) == handed_over
    assert asyncio.run(scheduler._turn_evidence("c1")).handed_over == handed_over


def test_a_hand_over_outranks_a_finished_turn_but_not_a_failure():
    handed = scheduler._classify(scheduler._TurnEvidence(reason="completed", acted=True, handed_over="Sign in."))
    assert handed.outcome == AttemptOutcome.failed_during_execution
    failed = scheduler._classify(scheduler._TurnEvidence(reason="error", acted=True, handed_over="Sign in."))
    assert failed.outcome == AttemptOutcome.failed_during_execution


def _card(question_id, answer=None, summary=None):
    asked = {"question_id": question_id, "prompt": "**Approve this change?**"}
    if summary is not None:
        asked["summary"] = summary
    frames = [_sse("response.ask_user", asked)]
    if answer is not None:
        status, values = answer
        frames.append(_sse("response.ask_user_answered", {"question_id": question_id, "status": status, "values": values}))
    return frames


@pytest.mark.parametrize(
    ("frames", "refused"),
    [
        ([], ()),
        (_card("write:a", ("answered", ["approve"])), ()),
        (_card("write:a", ("timeout", [])), ("",)),
        (_card("write:a", ("answered", ["cancel"])), ("",)),
        # Asked, and the turn ended before anyone answered.
        (_card("write:held:p1:abc"), ("",)),
        # One approved card doesn't cover another that wasn't.
        (_card("write:a", ("answered", ["approve"]), "delete `a.txt`")
         + _card("write:b", ("timeout", []), "delete `b.txt`"), ("delete `b.txt`",)),
        # A browser step or a plain question isn't write approval.
        (_card("browser:approve:s1:p1", ("timeout", [])), ()),
        (_card("q1", ("timeout", [])), ()),
    ],
)
def test_a_turn_says_when_a_write_went_unapproved(tmp_path, monkeypatch, frames, refused):
    buffer = FileStreamBuffer(tmp_path / "turn.jsonl")

    async def fill():
        await buffer.append("sse", {"sse": _sse("response.created")})
        for frame in frames:
            await buffer.append("sse", {"sse": frame})
        await buffer.append("sse", {"sse": _sse("response.completed", {"response": {"status": "completed"}})})
        await buffer.close("completed")

    asyncio.run(fill())
    monkeypatch.setattr(scheduler, "registry", SimpleNamespace(get=lambda _cid: SimpleNamespace(buffer=buffer)))
    assert asyncio.run(scheduler._turn_refused_writes("c1")) == refused
    assert asyncio.run(scheduler._turn_evidence("c1")).refused_writes == refused


def test_a_refused_write_stops_a_finished_turn_short_and_outranks_a_limit():
    end = scheduler._classify(scheduler._TurnEvidence(
        reason="completed", acted=True, refused_writes=("",), stopped_by="round_cap",
    ))
    assert end.outcome == AttemptOutcome.writes_refused
    assert end.error == scheduler._WRITES_REFUSED_ERROR, "a card that names no change keeps the general text"
    failed = scheduler._classify(scheduler._TurnEvidence(reason="error", acted=True, refused_writes=("",)))
    assert failed.outcome == AttemptOutcome.failed_during_execution


def test_a_refused_write_error_names_the_change_its_card_named():
    end = scheduler._classify(scheduler._TurnEvidence(
        reason="completed", acted=True, refused_writes=("delete `report.pdf`",),
    ))
    assert end.error.startswith(
        "Run stopped short: it needed approval to delete `report.pdf`, and nobody approved it while the run "
        "waited, so it wasn't made."
    )
    both = scheduler._classify(scheduler._TurnEvidence(
        reason="completed", acted=True, refused_writes=("delete `a.txt`", "send the held POST request to x.io"),
    ))
    assert "to delete `a.txt`; send the held POST request to x.io," in both.error
    assert "so they weren't made." in both.error
    long = scheduler._classify(scheduler._TurnEvidence(
        reason="completed", acted=True, refused_writes=("delete `" + "x" * 2000 + "`",),
    ))
    assert len(long.error) < 700 and "…" in long.error


@pytest.mark.parametrize("continued", [False, True])
async def test_an_excluded_connector_is_a_blocked_outcome_when_the_run_stops(tmp_path, monkeypatch, continued):
    from cowork.harnesses.anton_harness.schedule_connector_reporting import REPORT_BLOCKED_CONNECTOR

    buffer = FileStreamBuffer(tmp_path / "turn.jsonl")
    report = _sse("response.in_progress", {
        "tool_use_id": "report", "tool_name": REPORT_BLOCKED_CONNECTOR,
        "content": '{"blocked_connector": "Gmail"}',
    })
    await buffer.append("sse", {"sse": report})
    if continued:
        await buffer.append("sse", {"sse": _sse("response.in_progress", {
            "tool_use_id": "alternate", "tool_name": "some_other_tool", "content": "Done",
        })})
    await buffer.close("completed")
    monkeypatch.setattr(scheduler, "registry", SimpleNamespace(get=lambda _cid: SimpleNamespace(buffer=buffer)))

    end = scheduler._classify(await scheduler._run_evidence("c1", _leaving_out_work_mail()))
    if continued:
        assert end.outcome == AttemptOutcome.completed
    else:
        assert end.outcome == AttemptOutcome.connector_blocked
        assert "Gmail" in end.error


_WORK_MAIL = {"engine": "gmail", "name": "Work mail"}


def _leaving_out_work_mail() -> scheduler._ScheduledTurn:
    return scheduler._ScheduledTurn(
        principal=None, title="t", prompt="p", model=None, project_id=None, disabled_connections=[_WORK_MAIL],
    )


@pytest.mark.parametrize(
    ("frames", "blocked"),
    [
        # anton streams the report call's name and input, and no result.
        (_tool_frames("t1", "report_blocked_connector", _WORK_MAIL)[:2], "Gmail"),
        (_tool_frames("t1", "report_blocked_connector", _WORK_MAIL), "Gmail"),
        # The tool refuses a connection the task does not leave out.
        (_tool_frames("t1", "report_blocked_connector", {"engine": "gmail", "name": "Personal"}), None),
        (_tool_frames("t1", "report_blocked_connector", "not json"), None),
        # The run went on with another tool after reporting.
        (
            _tool_frames("t1", "report_blocked_connector", _WORK_MAIL)
            + _tool_frames("t2", "scratchpad", {"action": "exec"}),
            None,
        ),
        (
            _tool_frames("t1", "scratchpad", {"action": "exec"})
            + _tool_frames("t2", "report_blocked_connector", _WORK_MAIL),
            "Gmail",
        ),
    ],
)
async def test_a_run_that_reports_a_left_out_connection_is_read_from_the_calls_own_frames(
    tmp_path, monkeypatch, frames, blocked,
):
    buffer = FileStreamBuffer(tmp_path / "turn.jsonl")
    for frame in frames:
        await buffer.append("sse", {"sse": frame})
    await buffer.close("completed")
    monkeypatch.setattr(scheduler, "registry", SimpleNamespace(get=lambda _cid: SimpleNamespace(buffer=buffer)))

    evidence = await scheduler._run_evidence("c1", _leaving_out_work_mail())
    assert evidence.blocked_connector == blocked
    expected = AttemptOutcome.connector_blocked if blocked else AttemptOutcome.completed
    assert scheduler._classify(evidence).outcome == expected


def test_a_turn_with_no_buffer_counts_as_having_acted(monkeypatch):
    monkeypatch.setattr(scheduler, "registry", SimpleNamespace(get=lambda _cid: None))
    assert asyncio.run(scheduler._turn_activity("c1")) == (True, None)


# --- Migration ---------------------------------------------------------------


def test_the_outcomes_migration_upgrades_and_downgrades(tmp_path, monkeypatch):
    from alembic import command

    from cowork.db.migrations import _alembic_config

    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    uri = f"sqlite:///{tmp_path / 'outcomes.db'}"
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)

    columns = lambda: {c["name"] for c in inspect(engine).get_columns("schedule_runs")}  # noqa: E731
    assert "outcome" in columns()
    assert "execution_claimed_at" in columns()
    assert "uq_schedule_runs_one_running" in {i["name"] for i in inspect(engine).get_indexes("schedule_runs")}

    config = _alembic_config(uri)
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "c69488788ac7")
    assert "outcome" not in columns()
    assert "execution_claimed_at" not in columns()

    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    with engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM schedule_runs")).scalar_one() == 0
    assert "outcome" in columns()
    assert "execution_claimed_at" in columns()


def test_the_migration_keeps_one_running_run_per_schedule(tmp_path, monkeypatch):
    """Older builds could leave two `running` runs for one schedule; the
    upgrade fails all but the newest, so the one-running index can be built."""
    from alembic import command

    from cowork.db.migrations import _alembic_config

    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    uri = f"sqlite:///{tmp_path / 'one-running.db'}"
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    config = _alembic_config(uri)
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "c69488788ac7")

    schedule_id = uuid4().hex
    older, newer = uuid4().hex, uuid4().hex
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO schedules (id, title, prompt, cadence, timezone, next_run_at, enabled, project_id, model) "
            "VALUES (:id, 't', 'p', 'daily', 'UTC', '2026-06-25 09:00:00', 1, :project, 'default')"
        ), {"id": schedule_id, "project": GENERAL_PROJECT_ID.hex})
        for run_id, started in ((older, "2026-06-25 09:00:00"), (newer, "2026-06-25 09:05:00")):
            connection.execute(text(
                "INSERT INTO schedule_runs (id, schedule_id, started_at, status, is_manual) "
                "VALUES (:id, :schedule, :started, 'running', 1)"
            ), {"id": run_id, "schedule": schedule_id, "started": started})

    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    with engine.connect() as connection:
        statuses = dict(connection.execute(text("SELECT id, status FROM schedule_runs")).all())
    assert statuses == {older: "failed", newer: "running"}
    with engine.connect() as connection:
        assert connection.execute(text(
            "SELECT count(*) FROM schedule_runs WHERE execution_claimed_at = started_at"
        )).scalar_one() == 2



def test_latest_run_index_migration_upgrades_and_downgrades(tmp_path, monkeypatch):
    from alembic import command
    from cowork.db.migrations import _alembic_config

    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    uri = f"sqlite:///{tmp_path / 'lookup.db'}"
    engine = create_engine(uri)
    run_schema_migrations(engine, uri)
    name = "ix_schedule_runs_schedule_finished"
    assert name in {i["name"] for i in inspect(engine).get_indexes("schedule_runs")}
    config = _alembic_config(uri)
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "8c3e1f6a2b47")
    assert name not in {i["name"] for i in inspect(engine).get_indexes("schedule_runs")}
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
        plan = connection.execute(text(
            "EXPLAIN QUERY PLAN SELECT * FROM schedule_runs WHERE schedule_id = 'example' "
            "AND status != 'running' AND (is_manual = 1 OR slot_at IS NOT NULL) "
            "ORDER BY finished_at DESC, started_at DESC LIMIT 1"
        )).all()
    assert name in str(plan)
