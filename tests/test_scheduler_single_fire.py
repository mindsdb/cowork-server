"""One cron slot starts one run, however many replicas poll it.

Every replica runs the poll loop against the same database. The run's insert
names its slot, and a unique index makes that insert the claim, so a second
replica's run for the slot does nothing. A live run renews its lease; a run
whose lease runs out belonged to a process that died, and any replica's poll
reaps it. Its slot fires again when its turn never started, and is consumed
when the turn may have run, so a restart neither skips nor repeats a fire.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import NamedTuple
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlmodel import Session, select

from cowork import scheduler
from cowork.common.datetime_utils import ensure_utc
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import SYSTEM_SCOPE, ScopedSession
from cowork.db.session import get_open_session
from cowork.models.project import Project
from cowork.models.schedule import Schedule, ScheduleRun
from cowork.schemas.schedules import RunStatus
from cowork.services.projects import GENERAL_PROJECT_ID
from cowork.services.schedules import (
    OrgRunsAtLimit,
    ScheduleBusy,
    ScheduleRunService,
    ScheduleService,
    SlotAlreadyClaimed,
)
from tests.integration.prereq import missing_prerequisite

# A slot that came due a minute ago: one missed occurrence stays due, where
# an older one would be fast-forwarded past by the poll's missed-run pass.
SLOT = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(microsecond=0)


@pytest.fixture(autouse=True)
def _no_scheduler_left(monkeypatch):
    monkeypatch.setattr(scheduler, "_scheduler_task", None)
    monkeypatch.setattr(scheduler, "_scheduled_runs", set())


@pytest.fixture
def schedule_id():
    """A daily schedule whose slot is due, removed afterwards with its runs."""
    title = f"single fire {uuid4()}"
    session = get_open_session()
    schedule = ScheduleService(ScopedSession(session, SYSTEM_SCOPE)).create_schedule(
        title=title, prompt="do the thing", cadence="daily", next_run_at=SLOT,
        model="default", timezone="UTC", project_id=GENERAL_PROJECT_ID, enabled=True,
    )
    created = schedule.id
    session.close()
    yield created
    from sqlmodel import select

    from cowork.models.conversation import Conversation
    from cowork.services.conversations import ConversationService

    cleanup = get_open_session()
    scoped = ScopedSession(cleanup, SYSTEM_SCOPE)
    for conversation_id in cleanup.exec(select(Conversation.id).where(Conversation.topic == title)).all():
        ConversationService(scoped).delete_conversation(conversation_id)
    ScheduleService(scoped).delete_schedule(created)
    cleanup.close()


@pytest.fixture
def turns(monkeypatch):
    """A turn handler that counts the turns it starts and holds each one until
    ``release`` is set."""
    import cowork.handlers.responses as responses_mod

    started: list[str] = []
    release = asyncio.Event()

    class CountingHandler:
        def __init__(self, *, principal=None, interactive=True, schedule_id=None, schedule_timezone=None):
            pass

        async def handle(self, request):
            started.append(request.conversation)

            async def stream():
                await release.wait()
                yield "event: response.completed\ndata: {}\n\n"

            return stream()

    monkeypatch.setattr(responses_mod, "ResponsesHandler", CountingHandler)
    # The stand-in streams through no registry buffer, so give its turn the
    # ending its stream says: completed, and the agent acted.
    async def _completed(conversation_id):
        return scheduler._TurnEvidence(reason="completed", acted=True)

    monkeypatch.setattr(scheduler, "_turn_evidence", _completed)
    return started, release


def _runs(schedule_id: UUID) -> list[ScheduleRun]:
    session = get_open_session()
    try:
        return ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).list_runs(schedule_id)
    finally:
        session.close()


def _schedule(schedule_id: UUID) -> Schedule:
    session = get_open_session()
    try:
        return ScheduleService(ScopedSession(session, SYSTEM_SCOPE)).get_schedule(schedule_id)
    finally:
        session.close()


def _poll() -> list[scheduler.DueSlot]:
    session = get_open_session()
    try:
        return scheduler._poll(ScopedSession(session, SYSTEM_SCOPE))
    finally:
        session.close()


def _left_running(schedule_id: UUID, *, linked_conversation: bool) -> UUID:
    """A run another replica started for SLOT and then died during, so its
    lease ran out a minute ago."""
    from cowork.services.conversations import ConversationService

    session = get_open_session()
    try:
        scoped = ScopedSession(session, SYSTEM_SCOPE)
        run = ScheduleRunService(scoped).create_run(schedule_id, slot_at=SLOT, lease_seconds=-60)
        if linked_conversation:
            conversation = ConversationService(scoped).create_conversation(
                topic=_schedule(schedule_id).title, project_id=GENERAL_PROJECT_ID,
            )
            ScheduleRunService(scoped).set_run_conversation(run.id, conversation.id)
        return run.id
    finally:
        session.close()


async def test_two_replicas_that_find_one_slot_due_start_one_run(schedule_id, turns):
    started, release = turns

    first = asyncio.create_task(scheduler.execute_schedule(schedule_id, slot_at=SLOT))
    second = asyncio.create_task(scheduler.execute_schedule(schedule_id, slot_at=SLOT))
    async with asyncio.timeout(10):
        while not started:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
    release.set()
    await asyncio.wait_for(asyncio.gather(first, second), timeout=10)

    assert len(started) == 1
    (run,) = _runs(schedule_id)
    assert run.status == RunStatus.success
    assert ensure_utc(run.slot_at) == SLOT
    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT + timedelta(days=1)


async def test_a_live_run_renews_its_lease_so_no_poll_reaps_it(schedule_id, turns, monkeypatch):
    started, release = turns
    monkeypatch.setattr(scheduler, "_RUN_LEASE_SECONDS", 0.5)
    monkeypatch.setattr(scheduler, "_LEASE_RENEW_SECONDS", 0.1)

    run = asyncio.create_task(scheduler.execute_schedule(schedule_id, slot_at=SLOT))
    async with asyncio.timeout(10):
        while not started:
            await asyncio.sleep(0.01)
    for _ in range(4):
        await asyncio.sleep(0.4)
        _poll()
    # Checked before the run ends: its own finish would overwrite a reap.
    (live,) = _runs(schedule_id)
    assert live.status == RunStatus.running
    release.set()
    await asyncio.wait_for(run, timeout=10)

    (finished,) = _runs(schedule_id)
    assert finished.status == RunStatus.success
    assert finished.error is None
    assert finished.lease_expires_at is None


async def test_a_dead_run_whose_turn_never_started_gives_its_slot_back(schedule_id, turns):
    started, release = turns
    release.set()
    dead = _left_running(schedule_id, linked_conversation=False)

    due = _poll()

    assert scheduler.DueSlot(schedule_id=schedule_id, slot_at=SLOT) in due
    (reaped,) = _runs(schedule_id)
    assert reaped.id == dead
    assert reaped.status == RunStatus.failed
    assert reaped.error == "Run was interrupted: the server running it stopped before it finished."
    assert reaped.slot_at is None
    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)
    assert len(started) == 1
    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT + timedelta(days=1)


async def test_a_dead_run_whose_turn_may_have_run_consumes_its_slot(schedule_id, turns):
    started, _ = turns
    _left_running(schedule_id, linked_conversation=True)

    due = _poll()

    assert schedule_id not in [slot.schedule_id for slot in due]
    (reaped,) = _runs(schedule_id)
    assert reaped.status == RunStatus.failed
    assert reaped.outcome == "interrupted"
    assert ensure_utc(reaped.slot_at) == SLOT
    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT + timedelta(days=1)
    assert started == []


async def test_a_run_reaped_before_its_turn_starts_never_starts_it(schedule_id, turns, monkeypatch):
    """The lease ran out while the run waited, say on a full pool, and another
    replica reaped it and may now run the slot. This run must not start its
    turn, and must leave the schedule for that replica."""
    import cowork.services.product_permissions as permissions

    started, release = turns
    release.set()

    async def reaped_meanwhile(scope, permission):
        session = get_open_session()
        try:
            scoped = ScopedSession(session, SYSTEM_SCOPE)
            ScheduleRunService(scoped).reap_lapsed_runs(
                now=datetime.now(timezone.utc) + timedelta(hours=1), error="reaped",
            )
            scoped.commit()
        finally:
            session.close()

    monkeypatch.setattr(permissions, "require_product_permission", reaped_meanwhile)

    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)

    assert started == []
    (run,) = _runs(schedule_id)
    assert run.status == RunStatus.failed
    assert run.slot_at is None
    schedule = _schedule(schedule_id)
    assert ensure_utc(schedule.next_run_at) == SLOT
    assert schedule.last_error is None


async def test_a_run_that_fails_before_its_turn_gives_its_slot_back_for_the_next_poll(
    schedule_id, turns, monkeypatch,
):
    """A permission service outage clears on its own and the agent did
    nothing, so the slot stays due, and the next poll can claim it."""
    import cowork.services.product_permissions as permissions

    started, release = turns
    release.set()
    outage = [True]
    real = permissions.require_product_permission

    async def unavailable_once(scope, permission):
        if outage.pop() if outage else False:
            raise permissions.ProductPermissionUnavailable()
        return await real(scope, permission)

    monkeypatch.setattr(permissions, "require_product_permission", unavailable_once)

    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)
    (refused,) = _runs(schedule_id)
    assert refused.slot_at is None
    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT

    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)
    assert len(started) == 1


def _pause(schedule_id: UUID) -> None:
    session = get_open_session()
    try:
        ScheduleService(ScopedSession(session, SYSTEM_SCOPE)).pause_schedule(schedule_id)
    finally:
        session.close()


def _resume(schedule_id: UUID) -> None:
    session = get_open_session()
    try:
        ScheduleService(ScopedSession(session, SYSTEM_SCOPE)).resume_schedule(schedule_id)
    finally:
        session.close()


async def test_a_paused_schedule_whose_run_failed_runs_the_slot_it_left_due_once_resumed(schedule_id, monkeypatch):
    """The user pauses the schedule while its turn runs, and the turn then
    fails. The pause keeps the slot due, so the run gives it back: a resumed
    schedule's next poll can claim it, instead of meeting the failed run's
    claim on every poll until the next occurrence is skipped."""
    import cowork.handlers.responses as responses_mod

    started: list[str] = []

    class PausedThenFailingHandler:
        def __init__(self, *, principal=None, interactive=True, schedule_id=None, schedule_timezone=None):
            pass

        async def handle(self, request):
            if not started:
                started.append("failed")
                _pause(schedule_id)
                raise RuntimeError("the agent failed")
            started.append(request.conversation)

            async def stream():
                yield "event: response.completed\ndata: {}\n\n"

            return stream()

    monkeypatch.setattr(responses_mod, "ResponsesHandler", PausedThenFailingHandler)

    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)
    (failed,) = _runs(schedule_id)
    assert failed.status == RunStatus.failed
    assert failed.slot_at is None
    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT

    _resume(schedule_id)
    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)

    assert len(started) == 2
    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT + timedelta(days=1)


async def test_a_resumed_schedule_uses_up_a_left_due_slot_whose_run_may_have_acted(schedule_id, monkeypatch):
    """The same pause-then-fail, driven by the poll. A turn that raises once
    handed off may have acted, so its slot is not run again: resuming uses it
    up and waits for the next occurrence, as the poll would have without the
    pause. (A run that failed before acting keeps its slot and runs it again
    once resumed: test_schedule_missed_and_pause.)"""
    import cowork.handlers.responses as responses_mod

    class PausedThenFailingHandler:
        def __init__(self, *, principal=None, interactive=True, schedule_id=None, schedule_timezone=None):
            pass

        async def handle(self, request):
            async def stream():
                _pause(schedule_id)
                raise RuntimeError("the agent failed")
                yield  # Fail while draining, after the turn was handed off.

            return stream()

    monkeypatch.setattr(responses_mod, "ResponsesHandler", PausedThenFailingHandler)

    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)
    (failed,) = _runs(schedule_id)
    assert failed.status == RunStatus.failed and failed.slot_at is None
    assert failed.outcome == "uncertain"
    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT, "the pause left the slot due"
    assert schedule_id not in [slot.schedule_id for slot in _poll()], "nothing runs while paused"

    _resume(schedule_id)

    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT + timedelta(days=1)
    assert schedule_id not in [slot.schedule_id for slot in _poll()]


async def test_a_paused_schedule_whose_server_died_mid_turn_resumes_at_its_next_occurrence(schedule_id, turns):
    """The reaper uses up the dead run's slot, since its turn may have run.
    It moves a paused schedule on too: left on that slot, a resumed
    schedule's every poll would meet the dead run's claim."""
    started, _ = turns
    _left_running(schedule_id, linked_conversation=True)
    _pause(schedule_id)

    _poll()

    assert ensure_utc(_schedule(schedule_id).next_run_at) == SLOT + timedelta(days=1)
    _resume(schedule_id)
    assert schedule_id not in [slot.schedule_id for slot in _poll()]
    assert started == []


async def test_a_run_reaped_after_its_check_never_links_or_starts_its_turn(schedule_id, turns, monkeypatch):
    """Another replica reaps the run after its claim check passed and before
    its conversation is linked. The link refuses a run that is no longer
    running, so the turn never starts, and the conversation made for it is
    deleted again."""
    from cowork.models.conversation import Conversation

    started, release = turns
    release.set()
    real_still_running = ScheduleRunService.still_running

    def reaped_right_after_the_check(self, run_id):
        alive = real_still_running(self, run_id)
        session = get_open_session()
        try:
            ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).reap_lapsed_runs(
                now=datetime.now(timezone.utc) + timedelta(hours=1), error="reaped",
            )
            session.commit()
        finally:
            session.close()
        return alive

    monkeypatch.setattr(ScheduleRunService, "still_running", reaped_right_after_the_check)

    await scheduler.execute_schedule(schedule_id, slot_at=SLOT)

    assert started == []
    (run,) = _runs(schedule_id)
    assert run.status == RunStatus.failed
    assert run.conversation_id is None
    session = get_open_session()
    try:
        title = _schedule(schedule_id).title
        assert session.exec(select(Conversation.id).where(Conversation.topic == title)).all() == []
    finally:
        session.close()


async def test_a_run_another_replica_reaped_stops_renewing_and_says_so_once(schedule_id, turns, monkeypatch, caplog):
    started, release = turns
    monkeypatch.setattr(scheduler, "_LEASE_RENEW_SECONDS", 0.05)
    caplog.set_level(logging.WARNING, logger=scheduler.logger.name)

    run = asyncio.create_task(scheduler.execute_schedule(schedule_id, slot_at=SLOT))
    async with asyncio.timeout(10):
        while not started:
            await asyncio.sleep(0.01)
    session = get_open_session()
    try:
        ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).reap_lapsed_runs(
            now=datetime.now(timezone.utc) + timedelta(hours=1), error="reaped",
        )
        session.commit()
    finally:
        session.close()
    await asyncio.sleep(0.4)
    release.set()
    await asyncio.wait_for(run, timeout=10)

    lost = [
        record for record in caplog.records
        if record.name == scheduler.logger.name
        and record.levelno == logging.WARNING
        and record.getMessage() == "A scheduled run was finalized by another replica; stopping its turn"
    ]
    assert len(lost) == 1


def test_a_boot_reap_gives_the_slot_back_so_a_restarted_desktop_runs_it():
    """The desktop reaps every run a quit left running when it starts again,
    and the slot those runs left due fires, as it did before runs claimed
    slots."""
    session = get_open_session()
    try:
        scoped = ScopedSession(session, SYSTEM_SCOPE)
        schedule = ScheduleService(scoped).create_schedule(
            title=f"boot reap {uuid4()}", prompt="p", cadence="daily", next_run_at=SLOT,
            model="default", timezone="UTC", project_id=GENERAL_PROJECT_ID, enabled=True,
        )
        runs = ScheduleRunService(scoped)
        runs.create_run(schedule.id, slot_at=SLOT, lease_seconds=60)

        runs.reap_orphaned_runs()

        runs.create_run(schedule.id, slot_at=SLOT, lease_seconds=60)
        assert [run.status for run in runs.list_runs(schedule.id)].count(RunStatus.running) == 1
        ScheduleService(scoped).delete_schedule(schedule.id)
    finally:
        session.close()


def test_a_second_insert_for_a_claimed_slot_raises_slot_already_claimed():
    session = get_open_session()
    try:
        scoped = ScopedSession(session, SYSTEM_SCOPE)
        schedule = ScheduleService(scoped).create_schedule(
            title=f"claim {uuid4()}", prompt="p", cadence="daily", next_run_at=SLOT,
            model="default", timezone="UTC", project_id=GENERAL_PROJECT_ID, enabled=True,
        )
        runs = ScheduleRunService(scoped)
        claimed = runs.create_run(schedule.id, slot_at=SLOT)

        with pytest.raises(SlotAlreadyClaimed):
            runs.create_run(schedule.id, slot_at=SLOT)
        # One running run per schedule: a run for another slot, or a manual
        # one, waits for the running one to end.
        with pytest.raises(ScheduleBusy):
            runs.create_run(schedule.id, is_manual=True)
        runs.finish_run(claimed.id)
        manual = runs.create_run(schedule.id, is_manual=True)
        runs.finish_run(manual.id)
        runs.create_run(schedule.id, slot_at=SLOT + timedelta(days=1))
        assert len(runs.list_runs(schedule.id)) == 3
        ScheduleService(scoped).delete_schedule(schedule.id)
    finally:
        session.close()


@dataclass(frozen=True)
class PostgresSchedule:
    engine: Engine
    schedule_id: UUID
    project_id: UUID


@pytest.fixture
def postgres(monkeypatch):
    """A disposable PostgreSQL at head with one daily schedule due at SLOT,
    for the claims only a second connection can contend for."""
    uri = os.environ.get("COWORK_TEST_POSTGRES_URI")
    if not uri:
        missing_prerequisite(
            "set COWORK_TEST_POSTGRES_URI to a disposable database", required_by="COWORK_REQUIRE_SERVICES",
        )
    monkeypatch.setenv("DATABASE_URI", uri)
    get_app_settings.cache_clear()
    cfg = Config("alembic.ini")
    engine = create_engine(uri)
    try:
        command.upgrade(cfg, "head")
        with Session(engine) as session:
            project = Project(name=f"p-{uuid4().hex[:6]}", path="/claim")
            session.add(project)
            session.commit()
            scoped = ScopedSession(session, SYSTEM_SCOPE)
            schedule_id = ScheduleService(scoped).create_schedule(
                title="claim", prompt="p", cadence="daily", next_run_at=SLOT,
                model="default", timezone="UTC", project_id=project.id, enabled=True,
            ).id
            project_id = project.id
        yield PostgresSchedule(engine=engine, schedule_id=schedule_id, project_id=project_id)
    finally:
        engine.dispose()
        command.downgrade(cfg, "base")
        get_app_settings.cache_clear()


class LapsedRun(NamedTuple):
    run_id: UUID
    conversation_id: UUID


def _lapsed_run_and_conversation(pg: PostgresSchedule) -> LapsedRun:
    """A run whose lease ran out before it linked its conversation, and the
    conversation it was about to link."""
    from cowork.services.conversations import ConversationService

    with Session(pg.engine) as session:
        scoped = ScopedSession(session, SYSTEM_SCOPE)
        run_id = ScheduleRunService(scoped).create_run(pg.schedule_id, slot_at=SLOT, lease_seconds=-60).id
        conversation_id = ConversationService(scoped).create_conversation(
            topic="claim", project_id=pg.project_id,
        ).id
    return LapsedRun(run_id=run_id, conversation_id=conversation_id)


def _reap(pg: PostgresSchedule) -> list[ScheduleRun]:
    with Session(pg.engine) as session:
        kept = ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).reap_lapsed_runs(
            now=datetime.now(timezone.utc), error="reaped",
        )
        session.commit()
        return kept


def _run_row(pg: PostgresSchedule, run_id: UUID) -> ScheduleRun:
    with Session(pg.engine) as session:
        return session.get(ScheduleRun, run_id)


@pytest.mark.postgres_service
def test_two_run_now_claims_at_once_on_postgres_start_one_run(postgres):
    """Two Run now presses that both pass the check claim the schedule at the
    same moment on the database hosted Cowork runs: one gets the run, the
    other is refused, and only one run is going."""
    barrier = threading.Barrier(2)
    outcomes: list[str] = []

    def claim() -> None:
        with Session(postgres.engine) as session:
            scoped = ScopedSession(session, SYSTEM_SCOPE)
            barrier.wait()
            try:
                scheduler.claim_manual_run(scoped, postgres.schedule_id)
                outcomes.append("claimed")
            except ScheduleBusy:
                outcomes.append("refused")

    threads = [threading.Thread(target=claim) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(outcomes) == ["claimed", "refused"]
    with Session(postgres.engine) as session:
        running = session.exec(
            select(ScheduleRun).where(
                ScheduleRun.schedule_id == postgres.schedule_id, ScheduleRun.status == RunStatus.running,
            )
        ).all()
    assert len(running) == 1


@pytest.mark.postgres_service
def test_a_run_now_and_a_cron_claim_at_once_on_postgres_do_not_deadlock(postgres, monkeypatch):
    """Run now holds its organization's lock, and has yet to insert its run,
    when the cron claim for the same schedule starts. The claim waits without
    holding the schedule's row, which the insert needs, so Run now gets the
    run and the claim finds the schedule busy."""
    monkeypatch.setattr(scheduler, "_org_run_limit", lambda: 5)
    with Session(postgres.engine) as session:
        schedule = session.get(Schedule, postgres.schedule_id)
        schedule.org_id = "org-a"
        session.add(schedule)
        session.commit()

    count_runs = ScheduleRunService.org_runs_in_flight
    run_now_holds_lock = threading.Event()
    cron_waits = threading.Event()
    outcomes: dict[str, str] = {}

    def count_then_pause(self, org_id, *, lock=False):
        count = count_runs(self, org_id, lock=lock)
        if threading.current_thread().name == "run-now":
            run_now_holds_lock.set()
            cron_waits.wait(timeout=10)
        return count

    monkeypatch.setattr(ScheduleRunService, "org_runs_in_flight", count_then_pause)

    def claim(name: str, start) -> None:
        with Session(postgres.engine) as session:
            try:
                start(ScopedSession(session, SYSTEM_SCOPE))
                outcomes[name] = "claimed"
            except Exception as exc:  # A deadlock surfaces as OperationalError.
                outcomes[name] = type(exc).__name__

    run_now = threading.Thread(
        name="run-now", args=("run-now", lambda scoped: scheduler.claim_manual_run(scoped, postgres.schedule_id)),
        target=claim,
    )
    cron = threading.Thread(
        name="cron", target=claim,
        args=("cron", lambda scoped: scheduler._create_run(
            scoped, schedule_id=postgres.schedule_id, is_manual=False, slot_at=SLOT,
        )),
    )
    run_now.start()
    assert run_now_holds_lock.wait(timeout=10)
    cron.start()
    waiting = False
    deadline = time.monotonic() + 10
    with postgres.engine.connect() as connection:
        while not waiting and time.monotonic() < deadline:
            waiting = connection.execute(
                text("SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND NOT granted)")
            ).scalar_one()
            time.sleep(0.02)
    cron_waits.set()
    run_now.join(timeout=30)
    cron.join(timeout=30)

    assert waiting
    assert outcomes == {"run-now": "claimed", "cron": "ScheduleBusy"}


@pytest.mark.postgres_service
def test_two_processes_inserting_one_slot_on_postgres_start_one_run(postgres):
    """The claim on the database hosted Cowork runs: two connections insert
    the same slot at the same moment, and exactly one of them gets the run."""
    barrier = threading.Barrier(2)
    outcomes: list[str] = []

    def claim() -> None:
        with Session(postgres.engine) as session:
            runs = ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE))
            barrier.wait()
            try:
                runs.create_run(postgres.schedule_id, slot_at=SLOT, lease_seconds=60)
                outcomes.append("claimed")
            except SlotAlreadyClaimed:
                outcomes.append("refused")

    threads = [threading.Thread(target=claim) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(outcomes) == ["claimed", "refused"]


@pytest.mark.postgres_service
def test_a_reap_on_postgres_leaves_a_run_whose_link_is_in_flight_and_keeps_its_slot_once_linked(postgres):
    """The reaper reads a lapsed run while that run is linking its
    conversation. Reading the link as not yet made would give the slot back
    while the turn starts, so the slot would run twice. The reaper skips the
    row instead, and a later poll reaps it with its link and keeps the slot."""
    run_id, conversation_id = _lapsed_run_and_conversation(postgres)
    with Session(postgres.engine) as linking:
        run = linking.exec(select(ScheduleRun).where(ScheduleRun.id == run_id).with_for_update()).one()
        run.conversation_id = conversation_id
        run.execution_claimed_at = datetime.now(timezone.utc)
        linking.add(run)
        linking.flush()
        reaped: list[list[ScheduleRun]] = []
        reaper = threading.Thread(target=lambda: reaped.append(_reap(postgres)))
        reaper.start()
        reaper.join(timeout=0.5)
        linking.commit()
    reaper.join(timeout=30)

    _reap(postgres)

    row = _run_row(postgres, run_id)
    assert row.status == RunStatus.failed
    assert row.conversation_id == conversation_id
    assert ensure_utc(row.slot_at) == SLOT


@pytest.mark.postgres_service
def test_a_link_on_postgres_that_waits_on_a_reap_refuses_the_run(postgres):
    """The reaper has failed the run and given its slot back, but not yet
    committed, when the run links its conversation. The link waits for the
    reap and then refuses, so the run's turn never starts beside the run
    the freed slot gets."""
    run_id, conversation_id = _lapsed_run_and_conversation(postgres)
    with Session(postgres.engine) as reaping:
        ScheduleRunService(ScopedSession(reaping, SYSTEM_SCOPE)).reap_lapsed_runs(
            now=datetime.now(timezone.utc), error="reaped",
        )
        reaping.flush()
        linked: list[bool] = []

        def link() -> None:
            with Session(postgres.engine) as session:
                linked.append(
                    ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).set_run_conversation(
                        run_id, conversation_id,
                    )
                )

        linker = threading.Thread(target=link)
        linker.start()
        linker.join(timeout=0.5)
        reaping.commit()
    linker.join(timeout=30)

    assert linked == [False]
    row = _run_row(postgres, run_id)
    assert row.status == RunStatus.failed
    assert row.conversation_id is None
    assert row.slot_at is None


@pytest.mark.postgres_service
def test_replicas_claiming_one_organizations_slots_at_once_stay_within_its_limit(postgres):
    """The per-organization cap on the database hosted Cowork runs: eight
    connections claim slots for eight schedules of one organization at the
    same moment, and only the limit's worth start. Without the organization's
    advisory lock each would count the others' runs as not there yet."""
    org_id = f"org-{uuid4().hex[:8]}"
    count, limit = 8, 3
    with Session(postgres.engine) as session:
        scoped = ScopedSession(session, SYSTEM_SCOPE)
        schedule_ids = [
            ScheduleService(scoped).create_schedule(
                title=f"org {i}", prompt="p", cadence="daily", next_run_at=SLOT,
                model="default", timezone="UTC", project_id=postgres.project_id, enabled=True,
            ).id
            for i in range(count)
        ]
        for schedule_id in schedule_ids:
            schedule = session.get(Schedule, schedule_id)
            schedule.org_id = org_id
            session.add(schedule)
        session.commit()

    barrier = threading.Barrier(count)
    outcomes: list[str] = []
    outcomes_lock = threading.Lock()

    def claim(schedule_id: UUID) -> None:
        with Session(postgres.engine) as session:
            runs = ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE))
            barrier.wait()
            try:
                runs.create_run(schedule_id, slot_at=SLOT, lease_seconds=60, org_limit=limit)
                session.commit()
                outcome = "claimed"
            except OrgRunsAtLimit:
                outcome = "refused"
            with outcomes_lock:
                outcomes.append(outcome)

    threads = [threading.Thread(target=claim, args=(schedule_id,)) for schedule_id in schedule_ids]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert sorted(outcomes) == ["claimed"] * limit + ["refused"] * (count - limit)
    with Session(postgres.engine) as session:
        running = session.exec(
            select(ScheduleRun).join(Schedule, Schedule.id == ScheduleRun.schedule_id)
            .where(Schedule.org_id == org_id, ScheduleRun.status == RunStatus.running)
        ).all()
    assert len(running) == limit


@pytest.mark.postgres_service
@pytest.mark.parametrize("ending", ["outcome", "exception"])
def test_postgres_reaper_cannot_split_settlement_from_finalization(postgres, monkeypatch, ending):
    """Hold the finalizer between its schedule update and run finish. The
    reaper must skip its lock, then see a terminal run after the commit."""
    from concurrent.futures import ThreadPoolExecutor
    from cowork.schemas.schedules import AttemptOutcome

    claim = _lapsed_run_and_conversation(postgres)
    with Session(postgres.engine) as session:
        assert ScheduleRunService(ScopedSession(session, SYSTEM_SCOPE)).set_run_conversation(
            claim.run_id, claim.conversation_id,
        )
    held, release = threading.Event(), threading.Event()
    original = ScheduleRunService.finish_run

    def pause_before_finish(self, *args, **kwargs):
        if kwargs.get("commit") is False:
            held.set()
            assert release.wait(5)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ScheduleRunService, "finish_run", pause_before_finish)

    def finalize():
        with Session(postgres.engine) as session:
            scoped = ScopedSession(session, SYSTEM_SCOPE)
            if ending == "outcome":
                scheduler._record_turn_outcome(
                    scoped, schedule_id=postgres.schedule_id, run_id=claim.run_id,
                    end=scheduler._AttemptEnd(AttemptOutcome.failed_during_execution, "task failed"),
                    is_manual=False, conversation_id=claim.conversation_id, unavailable_model="retired-model",
                )
            else:
                scheduler._record_schedule_error(
                    scoped, schedule_id=postgres.schedule_id, run_id=claim.run_id,
                    error="task failed", consume_slot=True, outcome=AttemptOutcome.failed_during_execution,
                    unavailable_model="retired-model",
                )
                session.commit()

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(finalize)
        try:
            assert held.wait(5)
            assert _reap(postgres) == []
            assert _run_row(postgres, claim.run_id).status == RunStatus.running
        finally:
            release.set()
        future.result(timeout=5)
    assert _reap(postgres) == []
    assert _run_row(postgres, claim.run_id).error == "task failed"
    assert _run_row(postgres, claim.run_id).status == RunStatus.failed
    assert _run_row(postgres, claim.run_id).unavailable_model == "retired-model"
    with Session(postgres.engine) as session:
        assert session.get(Schedule, postgres.schedule_id).consecutive_failures == 1
