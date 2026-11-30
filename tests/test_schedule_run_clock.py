"""A scheduled run is told the task's local date and time.

Messages are stamped in UTC. Without the task's own clock, a report on
"yesterday" run after 4 PM in Los Angeles, or before 9 AM in Tokyo, reports
the wrong day.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from cowork import scheduler
from cowork.db.scoped import SYSTEM_SCOPE, ScopedSession
from cowork.db.session import get_open_session
from cowork.handlers.responses import ResponsesHandler, _pod_input_text, _title_text, _typed_text
from cowork.models.schedule import Schedule
from cowork.schedule_timing import RUN_CLOCK_TAG, run_clock_block
from cowork.schemas.responses import ResponsesRequest
from cowork.services.projects import GENERAL_PROJECT_ID
from cowork.services.schedules import ScheduleService

# Mon 23 Nov 2026, 4:49 PM in Los Angeles: already Tuesday in UTC.
LA_EVENING = datetime(2026, 11, 24, 0, 49, tzinfo=timezone.utc)
# Tue 24 Nov 2026, 7:00 AM in Tokyo: still Monday in UTC.
TOKYO_MORNING = datetime(2026, 11, 23, 22, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("zone,now,local", [
    ("America/Los_Angeles", LA_EVENING, "Monday 23 November 2026, 16:49 there (UTC-08:00)"),
    ("Asia/Tokyo", TOKYO_MORNING, "Tuesday 24 November 2026, 07:00 there (UTC+09:00)"),
    ("UTC", LA_EVENING, "Tuesday 24 November 2026, 00:49 there (UTC+00:00)"),
])
def test_the_block_gives_the_tasks_local_date_not_the_utc_one(zone, now, local):
    block = run_clock_block(zone, now)
    assert block.startswith(f"<{RUN_CLOCK_TAG}>\n")
    assert block.endswith(f"</{RUN_CLOCK_TAG}>")
    assert f"set to {zone} time" in block
    assert local in block


@pytest.mark.parametrize("zone", ["Not/AZone", "America/Los_Angeles/"])
def test_an_invalid_stored_zone_falls_back_to_utc(zone):
    assert "set to UTC time" in run_clock_block(zone, LA_EVENING)


def _handler(schedule_timezone):
    handler = object.__new__(ResponsesHandler)
    handler.schedule_timezone = schedule_timezone
    return handler


def test_a_scheduled_turn_reads_the_clock_ahead_of_the_prompt():
    blocks = _handler("America/Los_Angeles")._build_harness_input(
        ResponsesRequest(input="Report yesterday's usage"), session=None,
    )
    assert [b["type"] for b in blocks] == ["text", "text"]
    assert blocks[0]["text"].startswith(f"<{RUN_CLOCK_TAG}>")
    assert "America/Los_Angeles" in blocks[0]["text"]
    assert blocks[1]["text"] == "Report yesterday's usage"
    # Saved and titled as what the task says, and the pod gets both paragraphs.
    assert _typed_text(blocks) == "Report yesterday's usage"
    assert _title_text(blocks) == "Report yesterday's usage"
    assert _pod_input_text(blocks) == f"{blocks[0]['text']}\n\nReport yesterday's usage"


def test_a_turn_that_is_not_a_scheduled_run_gets_no_clock():
    blocks = _handler(None)._build_harness_input(ResponsesRequest(input="hi"), session=None)
    assert blocks == [{"type": "text", "text": "hi"}]


@pytest.fixture(autouse=True)
def _fresh_scheduler(monkeypatch):
    monkeypatch.setattr(scheduler, "_scheduler_task", None)
    monkeypatch.setattr(scheduler, "_scheduled_runs", set())
    monkeypatch.setattr(scheduler, "_admission", scheduler._Admission(scheduler._runs_per_process))


async def test_the_scheduler_hands_the_schedules_zone_to_the_turn(monkeypatch):
    import cowork.handlers.responses as responses_mod

    slot = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(microsecond=0)
    zones: list = []

    class RecordingHandler:
        def __init__(self, *, principal=None, interactive=True, schedule_id=None, schedule_timezone=None):
            zones.append(schedule_timezone)

        async def handle(self, request):
            async def stream():
                if False:
                    yield

            return stream()

    async def evidence(_conversation_id):
        return scheduler._TurnEvidence(reason="completed", acted=True, failure=None)

    monkeypatch.setattr(responses_mod, "ResponsesHandler", RecordingHandler)
    monkeypatch.setattr(scheduler, "_turn_evidence", evidence)

    raw = get_open_session()
    try:
        schedule_id = ScheduleService(ScopedSession(raw, SYSTEM_SCOPE)).create_schedule(
            title=f"clock {uuid4()}", prompt="report yesterday", cadence="daily", next_run_at=slot, model="default",
            timezone="America/Los_Angeles", project_id=GENERAL_PROJECT_ID, enabled=True,
        ).id
    finally:
        raw.close()
    try:
        raw = get_open_session()
        try:
            (due,) = [s for s in scheduler._poll(ScopedSession(raw, SYSTEM_SCOPE)) if s.schedule_id == schedule_id]
        finally:
            raw.close()
        await scheduler.execute_schedule(due.schedule_id, slot_at=due.slot_at)
        assert zones == ["America/Los_Angeles"]
    finally:
        from sqlmodel import select

        from cowork.models.conversation import Conversation
        from cowork.services.conversations import ConversationService

        raw = get_open_session()
        try:
            scoped = ScopedSession(raw, SYSTEM_SCOPE)
            title = raw.get(Schedule, schedule_id).title
            for conversation_id in raw.exec(select(Conversation.id).where(Conversation.topic == title)).all():
                ConversationService(scoped).delete_conversation(conversation_id)
            ScheduleService(scoped).delete_schedule(schedule_id)
        finally:
            raw.close()
