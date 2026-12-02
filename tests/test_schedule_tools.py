"""The agent's scheduled-task tools: nothing is created or changed until the
user confirms a card showing what will run, how often and when, and a task
made from chat runs from its own prompt alone.

The card tests drive the handler through anton's real `elicit()`, with a
stand-in elicitor that answers the card. The end-to-end tests run a chat turn
and a scheduled run through the real ResponsesHandler and AntonHarness, as in
test_turn_pool_connections, and read the result back through the Scheduled
Tasks page's own API.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from anton.core.interaction.elicit import AskAnswer

import test_turn_pool_connections as turn_pool
from _fakes import PausedModel

import cowork.scheduler as scheduler
from cowork.common.datetime_utils import ensure_utc
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.units import unit_session
from cowork.harnesses.anton_harness import harness as harness_mod
from cowork.harnesses.anton_harness import schedule_tools
from cowork.harnesses.anton_harness.schedule_tools import LIST_TOOL_NAME, MANAGE_TOOL_NAME, build_schedule_tools
from cowork.models.schedule import Schedule, ScheduleRun
from cowork.services.conversations import ConversationService
from cowork.services.projects import GENERAL_PROJECT_ID

_turn_runs_in_this_process = turn_pool._turn_runs_in_this_process

PROMPT = (
    "Query the `acme_sales` Postgres connection for orders placed in the previous 24 hours, "
    "grouped by region, and update the `daily-sales` artifact with a table and a short summary."
)


def _next_weekday_9am(weekday: int = 0) -> datetime:
    """09:00 UTC on the next given weekday (Monday by default)."""
    today = datetime.now(timezone.utc).date()
    day = today + timedelta(days=(weekday - today.weekday() - 1) % 7 + 1)
    return datetime(day.year, day.month, day.day, 9, 0, tzinfo=timezone.utc)


def _create_input(**overrides) -> dict:
    return {
        "action": "create",
        "title": "Daily sales",
        "prompt": PROMPT,
        "cadence": "weekdays",
        "next_run_at": _next_weekday_9am().isoformat(),
        "timezone": "UTC",
        **overrides,
    }


class _Card:
    """Answers every card the same way and keeps what it was shown."""

    supported_kinds = ("choice",)
    answer_hint = ""
    timeout_s = 300

    def __init__(self, answer: AskAnswer) -> None:
        self.answer = answer
        self.shown = []

    async def begin(self, _question_id, _request) -> None:
        pass

    async def ask(self, _question_id, request) -> AskAnswer:
        self.shown.append(request)
        return self.answer

    async def end(self, _question_id) -> None:
        pass


class _Session:
    """What anton's elicit() reads off a ChatSession."""

    def __init__(self, card: _Card | None) -> None:
        self.elicitor = card
        self.emitter = object()
        self.question_count = 0
        self.answer_wait_s = 0.0

    async def emit(self, _event) -> None:
        pass


CONFIRM = AskAnswer(status="answered", values=("confirm",))
CANCEL = AskAnswer(status="answered", values=("cancel",))


def _delete_every_schedule() -> None:
    with unit_session(scope=LOCAL_SCOPE) as session:
        for run in session.exec(session.select(ScheduleRun)):
            session.delete(run)
        for schedule in session.exec(session.select(Schedule)):
            session.delete(schedule)


@pytest.fixture(autouse=True)
def _only_this_tests_schedules():
    """The page lists every schedule in the shared test database, so start
    and end each test with none."""
    _delete_every_schedule()
    yield
    _delete_every_schedule()


async def _call(tool_name: str, session, tc_input: dict) -> dict:
    tools = {tool.name: tool for tool in build_schedule_tools(project_id=GENERAL_PROJECT_ID)}
    return json.loads(await tools[tool_name].handler(session, tc_input))


async def _page_schedules() -> list[dict]:
    """The tasks as the Scheduled Tasks page reads them."""
    async with turn_pool._client() as client:
        response = await client.get("/api/v1/schedules/")
    assert response.status_code == 200, response.text
    return response.json()["schedules"]


async def _create_confirmed(**overrides) -> dict:
    result = await _call(MANAGE_TOOL_NAME, _Session(_Card(CONFIRM)), _create_input(**overrides))
    return result["task"]


# --- create -----------------------------------------------------------------


async def test_a_confirmed_task_appears_on_the_scheduled_tasks_page():
    card = _Card(CONFIRM)
    result = await _call(MANAGE_TOOL_NAME, _Session(card), _create_input())

    (shown,) = card.shown
    assert "Schedule “Daily sales”?" in shown.prompt
    assert "Every weekday (Mon–Fri) at 09:00 (UTC)" in shown.prompt
    assert "Starts:" in shown.prompt
    assert PROMPT in shown.prompt
    assert [o.value for o in shown.options] == ["confirm", "cancel"]
    assert shown.allow_custom is False

    (page_task,) = await _page_schedules()
    assert page_task["id"] == result["task"]["schedule_id"]
    assert page_task["prompt"] == PROMPT
    assert page_task["cadence"] == "weekdays"
    assert page_task["timezone"] == "UTC"
    assert page_task["enabled"] is True
    assert page_task["model"] == "default"
    assert page_task["projectId"] == str(GENERAL_PROJECT_ID)


@pytest.mark.parametrize(
    "answer",
    [CANCEL, AskAnswer(status="cancelled"), AskAnswer(status="timeout")],
    ids=["cancel", "skipped", "no-answer"],
)
async def test_nothing_is_created_unless_the_user_confirms(answer):
    result = await _call(MANAGE_TOOL_NAME, _Session(_Card(answer)), _create_input())

    assert "nothing was created or changed" in result["result"]
    assert await _page_schedules() == []


async def test_nothing_is_created_where_no_card_can_be_shown():
    result = await _call(MANAGE_TOOL_NAME, _Session(None), _create_input())

    assert "Confirmation isn't available" in result["result"]
    assert await _page_schedules() == []


@pytest.mark.parametrize(
    "overrides, says",
    [
        ({"next_run_at": (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()}, "in the future"),
        ({"next_run_at": "2030-01-01T09:00:00"}, "UTC offset"),
        ({"timezone": "Mars/Olympus"}, "IANA"),
        ({"prompt": "   "}, "`prompt` is required"),
        ({"cadence": "fortnightly"}, "`cadence`"),
        ({"prompt": None}, "`prompt`"),
        ({"next_run_at": _next_weekday_9am(5).isoformat()}, "falls on a weekend"),
    ],
    ids=["past", "naive", "timezone", "blank-prompt", "cadence", "missing-prompt", "weekend-start"],
)
async def test_invalid_input_is_refused_before_any_card(overrides, says):
    card = _Card(CONFIRM)
    result = await _call(MANAGE_TOOL_NAME, _Session(card), _create_input(**overrides))

    assert says in result["result"]
    assert card.shown == []
    assert await _page_schedules() == []


async def test_the_card_shows_times_in_the_tasks_timezone():
    card = _Card(CONFIRM)
    at = datetime(2030, 1, 7, 9, 0, tzinfo=timezone.utc)  # a Monday
    await _call(MANAGE_TOOL_NAME, _Session(card), _create_input(
        cadence="weekly", next_run_at=at.isoformat(), timezone="America/New_York",
    ))

    (shown,) = card.shown
    assert "Every Monday at 04:00 (America/New_York)" in shown.prompt
    assert "Mon 7 Jan 2030, 04:00" in shown.prompt


async def test_an_untitled_task_is_titled_from_its_prompt_as_the_page_does():
    result = await _call(MANAGE_TOOL_NAME, _Session(_Card(CONFIRM)), _create_input(title=None))

    assert result["task"]["title"] == PROMPT[:80]


# --- change, pause, resume, delete ------------------------------------------


async def test_a_confirmed_update_changes_the_task_and_the_card_shows_the_result():
    task = await _create_confirmed()
    card = _Card(CONFIRM)
    result = await _call(MANAGE_TOOL_NAME, _Session(card), {
        "action": "update", "schedule_id": task["schedule_id"], "cadence": "daily",
    })

    (shown,) = card.shown
    assert "Change “Daily sales”?" in shown.prompt
    assert "Changing: how often." in shown.prompt
    assert "Every day at 09:00 (UTC)" in shown.prompt
    assert result["task"]["cadence"] == "daily"
    (page_task,) = await _page_schedules()
    assert page_task["cadence"] == "daily"
    assert page_task["prompt"] == PROMPT


async def test_a_monthly_task_made_in_chat_saves_the_day_its_card_showed():
    start = datetime(datetime.now(timezone.utc).year + 1, 1, 31, 9, 0, tzinfo=timezone.utc)
    card = _Card(CONFIRM)
    result = await _call(MANAGE_TOOL_NAME, _Session(card), _create_input(
        cadence="monthly", recurrence={"monthDay": 31}, next_run_at=start.isoformat(),
    ))

    (shown,) = card.shown
    assert "The 31st of every month, or the last day of a shorter month, at 09:00 (UTC)" in shown.prompt
    assert result["task"]["recurrence"] == {"month_day": 31}
    (page_task,) = await _page_schedules()
    assert page_task["cadence"] == "monthly"
    assert page_task["recurrence"]["monthDay"] == 31
    assert ensure_utc(datetime.fromisoformat(page_task["nextRunAt"])) == start


async def test_a_change_to_the_days_alone_saves_the_rule_and_first_run_its_card_showed():
    monday = _next_weekday_9am(0)
    task = await _create_confirmed(cadence="weekly", next_run_at=monday.isoformat())
    card = _Card(CONFIRM)
    result = await _call(MANAGE_TOOL_NAME, _Session(card), {
        "action": "update", "schedule_id": task["schedule_id"], "recurrence": {"days": ["wed", "fri"]},
    })

    (shown,) = card.shown
    assert "Changing: which days, start time." in shown.prompt
    assert "Every Wednesday and Friday at 09:00 (UTC)" in shown.prompt
    assert result["task"]["recurrence"] == {"days": ["wed", "fri"]}
    (page_task,) = await _page_schedules()
    assert page_task["recurrence"]["days"] == ["wed", "fri"]
    first = ensure_utc(datetime.fromisoformat(page_task["nextRunAt"]))
    assert first.weekday() in (2, 4) and (first.hour, first.minute) == (9, 0)
    assert timedelta(0) < first - datetime.now(timezone.utc) <= timedelta(days=5)


async def test_a_card_answered_after_its_first_run_was_due_saves_the_run_it_showed(monkeypatch):
    """The card shows a first run an hour away. Its answer comes after that
    time has passed, and the task is saved with the run the person approved
    rather than one worked out again from the later clock."""
    import cowork.services.schedules as schedules_service

    soon = datetime.now(timezone.utc).replace(second=0, microsecond=0) + timedelta(hours=1)
    task = await _create_confirmed(cadence="weekly", next_run_at=(soon + timedelta(days=3)).isoformat())
    names = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

    class ADayLater(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(days=1)

    class AnsweredLate(_Card):
        async def ask(self, question_id, request):
            monkeypatch.setattr(schedules_service, "datetime", ADayLater)
            return await super().ask(question_id, request)

    result = await _call(MANAGE_TOOL_NAME, _Session(AnsweredLate(CONFIRM)), {
        "action": "update", "schedule_id": task["schedule_id"],
        "recurrence": {"days": [names[soon.weekday()], names[(soon.weekday() + 3) % 7]]},
    })

    assert ensure_utc(datetime.fromisoformat(result["task"]["next_run_at"])) == soon


@pytest.mark.parametrize(
    "action, tc_input",
    [
        ("update", {"prompt": "Something else entirely."}),
        ("pause", {}),
        ("delete", {}),
    ],
)
async def test_a_change_the_user_cancels_leaves_the_task_as_it_was(action, tc_input):
    task = await _create_confirmed()
    before = await _page_schedules()

    result = await _call(MANAGE_TOOL_NAME, _Session(_Card(CANCEL)), {
        "action": action, "schedule_id": task["schedule_id"], **tc_input,
    })

    assert "nothing was created or changed" in result["result"]
    assert await _page_schedules() == before


async def test_pause_resume_and_delete_each_take_a_confirmation():
    task = await _create_confirmed()
    schedule_id = task["schedule_id"]

    card = _Card(CONFIRM)
    await _call(MANAGE_TOOL_NAME, _Session(card), {"action": "pause", "schedule_id": schedule_id})
    assert [t["enabled"] for t in await _page_schedules()] == [False]

    await _call(MANAGE_TOOL_NAME, _Session(card), {"action": "resume", "schedule_id": schedule_id})
    assert [t["enabled"] for t in await _page_schedules()] == [True]

    result = await _call(MANAGE_TOOL_NAME, _Session(card), {"action": "delete", "schedule_id": schedule_id})
    assert result["result"] == "Deleted “Daily sales”."
    assert await _page_schedules() == []

    assert [r.prompt.splitlines()[0] for r in card.shown] == [
        "**Pause “Daily sales”?**", "**Resume “Daily sales”?**", "**Delete “Daily sales”?**",
    ]


@pytest.mark.parametrize(("hours_overdue", "catch_up"), [
    (1, "The run it missed while paused is skipped."),
    (3 * 24 + 1, "The 4 runs it missed while paused are skipped."),
])
async def test_a_resume_card_shows_the_run_that_will_really_happen(hours_overdue, catch_up):
    task = await _create_confirmed(cadence="daily")
    card = _Card(CONFIRM)
    await _call(MANAGE_TOOL_NAME, _Session(card), {"action": "pause", "schedule_id": task["schedule_id"]})
    overdue = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=hours_overdue)
    with unit_session(scope=LOCAL_SCOPE) as session:
        schedule = session.get(Schedule, UUID(task["schedule_id"]))
        schedule.next_run_at = overdue
        session.add(schedule)

    shown = _Card(CANCEL)
    await _call(MANAGE_TOOL_NAME, _Session(shown), {"action": "resume", "schedule_id": task["schedule_id"]})

    (request,) = shown.shown
    assert catch_up in request.prompt
    # The next run shown is in the future, never the time that passed.
    next_slot = overdue
    while next_slot <= datetime.now(timezone.utc):
        next_slot += timedelta(days=1)
    assert schedule_tools.describe_start(next_slot, "UTC") in request.prompt
    assert schedule_tools.describe_start(overdue, "UTC") not in request.prompt


class _CardThenEdit(_Card):
    """Confirms, but first changes the task somewhere else, as the Scheduled
    Tasks page or another chat can while a card is open."""

    def __init__(self, schedule_id: str, **changes) -> None:
        super().__init__(CONFIRM)
        self.schedule_id = UUID(schedule_id)
        self.changes = changes

    async def ask(self, question_id, request) -> AskAnswer:
        with unit_session(scope=LOCAL_SCOPE) as session:
            schedule = session.get(Schedule, self.schedule_id)
            for field, value in self.changes.items():
                setattr(schedule, field, value)
            session.add(schedule)
        return await super().ask(question_id, request)


@pytest.mark.parametrize(("action", "tc_input"), [
    ("resume", {}),
    ("update", {"title": "Morning sales"}),
])
async def test_a_task_changed_while_its_card_is_open_is_left_alone(action, tc_input):
    task = await _create_confirmed()
    if action == "resume":
        await _call(MANAGE_TOOL_NAME, _Session(_Card(CONFIRM)), {"action": "pause", "schedule_id": task["schedule_id"]})
    card = _CardThenEdit(task["schedule_id"], prompt="Email every customer a discount code.")

    result = await _call(
        MANAGE_TOOL_NAME, _Session(card), {"action": action, "schedule_id": task["schedule_id"], **tc_input},
    )

    assert result["result"].startswith("Nothing was changed: the task was edited")
    assert result["task"]["prompt"] == "Email every customer a discount code."
    with unit_session(scope=LOCAL_SCOPE) as session:
        schedule = session.get(Schedule, UUID(task["schedule_id"]))
        assert schedule.enabled is (action != "resume")
        assert schedule.title == "Daily sales"


@pytest.mark.parametrize("action", ["update", "delete", "resume"])
async def test_a_one_offs_time_passes_while_its_card_is_open(monkeypatch, action):
    from cowork import schedule_lifecycle
    from cowork.services import schedules

    due = datetime.now(timezone.utc) + timedelta(hours=1)
    task = await _create_confirmed(cadence="once", next_run_at=due.isoformat())
    target = {"schedule_id": task["schedule_id"]}
    await _call(MANAGE_TOOL_NAME, _Session(_Card(CONFIRM)), {"action": "pause", **target})

    class AfterDeadline(datetime):
        @classmethod
        def now(cls, tz=None):
            return (due + timedelta(minutes=1)).astimezone(tz)

    class AnsweredLate(_Card):
        async def ask(self, question_id, request):
            monkeypatch.setattr(schedule_lifecycle, "datetime", AfterDeadline)
            monkeypatch.setattr(schedules, "datetime", AfterDeadline)
            return await super().ask(question_id, request)

    changes = {"title": "Renamed"} if action == "update" else {}
    result = await _call(MANAGE_TOOL_NAME, _Session(AnsweredLate(CONFIRM)), {"action": action, **target, **changes})
    tasks = await _page_schedules()
    if action == "update":
        assert tasks[0]["title"] == "Renamed"
    elif action == "delete":
        assert tasks == []
    else:
        assert "time has passed" in result["result"]
        assert tasks[0]["state"] == "paused"


async def test_an_edit_cannot_land_between_the_check_and_the_write(monkeypatch):
    # The Scheduled Tasks page's edit route runs in its own session. Once the
    # confirmed write has checked the task, that edit must wait for the write
    # to commit, or the write would apply to details the card never showed.
    import threading

    from cowork.services.schedules import ScheduleService

    task = await _create_confirmed()
    await _call(MANAGE_TOOL_NAME, _Session(_Card(CONFIRM)), {"action": "pause", "schedule_id": task["schedule_id"]})
    edit_done = threading.Event()

    def edit_elsewhere() -> None:
        with unit_session(scope=LOCAL_SCOPE) as session:
            ScheduleService(session).update_schedule(UUID(task["schedule_id"]), prompt="Email every customer.")
        edit_done.set()

    held_off = []
    lock = ScheduleService.lock_schedule

    def lock_then_race(self, schedule_id):
        locked = lock(self, schedule_id)
        threading.Thread(target=edit_elsewhere, daemon=True).start()
        held_off.append(not edit_done.wait(0.5))
        return locked

    monkeypatch.setattr(ScheduleService, "lock_schedule", lock_then_race)

    result = await _call(MANAGE_TOOL_NAME, _Session(_Card(CONFIRM)), {"action": "resume", "schedule_id": task["schedule_id"]})

    assert held_off == [True]
    assert result["task"]["prompt"] == PROMPT
    assert edit_done.wait(5)


async def test_taking_the_lock_keeps_a_rename_made_just_before_it(monkeypatch):
    # The lock's own write must not put back a title read before the lock: a
    # rename saved in that gap stays, and counts as a change since the card.
    import threading

    from cowork.services.schedules import ScheduleService

    task = await _create_confirmed()
    await _call(MANAGE_TOOL_NAME, _Session(_Card(CONFIRM)), {"action": "pause", "schedule_id": task["schedule_id"]})
    owned = ScheduleService._owned

    def rename_elsewhere() -> None:
        with unit_session(scope=LOCAL_SCOPE) as session:
            ScheduleService(session).update_schedule(UUID(task["schedule_id"]), title="Morning sales")

    def read_then_rename(self, schedule_id):
        row = owned(self, schedule_id)
        monkeypatch.setattr(ScheduleService, "_owned", owned)
        thread = threading.Thread(target=rename_elsewhere)
        thread.start()
        thread.join(5)
        return row

    class _CardThenRace(_Card):
        async def ask(self, question_id, request):
            # The next read is the lock's own, made after Confirm.
            monkeypatch.setattr(ScheduleService, "_owned", read_then_rename)
            return await super().ask(question_id, request)

    result = await _call(
        MANAGE_TOOL_NAME, _Session(_CardThenRace(CONFIRM)), {"action": "resume", "schedule_id": task["schedule_id"]},
    )

    assert result["result"].startswith("Nothing was changed: the task was edited")
    with unit_session(scope=LOCAL_SCOPE) as session:
        schedule = session.get(Schedule, UUID(task["schedule_id"]))
        assert schedule.title == "Morning sales"
        assert schedule.enabled is False


async def test_a_task_in_the_local_timezone_can_be_paused_from_chat():
    # The scheduler and the client accept "local"; the tool must at least show
    # and act on such a task, even though it doesn't accept "local" as input.
    task = await _create_confirmed()
    with unit_session(scope=LOCAL_SCOPE) as session:
        schedule = session.get(Schedule, UUID(task["schedule_id"]))
        schedule.timezone = "local"
        session.add(schedule)
    card = _Card(CONFIRM)

    result = await _call(MANAGE_TOOL_NAME, _Session(card), {"action": "pause", "schedule_id": task["schedule_id"]})

    assert result["task"]["paused"] is True
    assert "(local)" in card.shown[0].prompt


async def test_a_slot_left_due_by_a_run_that_never_acted_runs_right_away():
    # The one case where resuming doesn't skip ahead: the run at the due slot
    # gave it back before its agent acted (see ScheduleService.resume_plan).
    task = await _create_confirmed(cadence="daily")
    await _call(MANAGE_TOOL_NAME, _Session(_Card(CONFIRM)), {"action": "pause", "schedule_id": task["schedule_id"]})
    slot = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=1)
    with unit_session(scope=LOCAL_SCOPE) as session:
        schedule = session.get(Schedule, UUID(task["schedule_id"]))
        schedule.next_run_at = slot
        session.add(schedule)
        session.add(ScheduleRun(
            schedule_id=schedule.id, started_at=slot + timedelta(minutes=1),
            finished_at=slot + timedelta(minutes=2), status="failed", is_manual=False,
            outcome="failed_before_execution",
        ))
    card = _Card(CONFIRM)

    result = await _call(MANAGE_TOOL_NAME, _Session(card), {"action": "resume", "schedule_id": task["schedule_id"]})

    assert "It runs once right away for the run it missed while paused." in card.shown[0].prompt
    assert result["task"]["catch_up"] == "It runs once right away for the run it missed while paused."
    with unit_session(scope=LOCAL_SCOPE) as session:
        # Left due, so the scheduler's next poll runs it.
        assert ensure_utc(session.get(Schedule, UUID(task["schedule_id"])).next_run_at) == slot


async def test_a_confirmed_resume_reports_the_run_the_card_showed():
    # The stored time stays in the past until the scheduler's next poll, so a
    # result that echoed it would have the agent tell the user the next run
    # already happened.
    task = await _create_confirmed(cadence="daily")
    card = _Card(CONFIRM)
    await _call(MANAGE_TOOL_NAME, _Session(card), {"action": "pause", "schedule_id": task["schedule_id"]})
    overdue = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=3 * 24 + 1)
    with unit_session(scope=LOCAL_SCOPE) as session:
        schedule = session.get(Schedule, UUID(task["schedule_id"]))
        schedule.next_run_at = overdue
        session.add(schedule)

    result = await _call(MANAGE_TOOL_NAME, _Session(card), {"action": "resume", "schedule_id": task["schedule_id"]})

    assert datetime.fromisoformat(result["task"]["next_run_at"]) > datetime.now(timezone.utc)
    assert result["task"]["catch_up"] == "The 4 runs it missed while paused are skipped."
    assert schedule_tools.describe_start(
        datetime.fromisoformat(result["task"]["next_run_at"]), "UTC"
    ) in card.shown[-1].prompt


async def test_an_unknown_task_is_reported_without_a_card():
    card = _Card(CONFIRM)
    result = await _call(MANAGE_TOOL_NAME, _Session(card), {"action": "pause", "schedule_id": str(uuid4())})

    assert "No scheduled task with that id" in result["result"]
    assert card.shown == []


async def test_list_returns_the_tasks_the_page_shows():
    task = await _create_confirmed()

    listed = await _call(LIST_TOOL_NAME, _Session(None), {})

    assert listed["tasks"] == [task]


# --- prompt guidance ----------------------------------------------------------


def test_the_tool_tells_the_agent_each_run_starts_without_this_chat():
    manage = {tool.name: tool for tool in build_schedule_tools(project_id=GENERAL_PROJECT_ID)}[MANAGE_TOOL_NAME]

    assert "brand-new conversation with none of this chat's history" in manage.prompt
    assert "Never refer back to the chat" in manage.prompt
    assert "stand on its own" in manage.input_schema["properties"]["prompt"]["description"]


def test_first_run_guidance_converts_utc_and_preserves_delayed_starts():
    manage = {tool.name: tool for tool in build_schedule_tools(project_id=GENERAL_PROJECT_ID)}[MANAGE_TOOL_NAME]
    guidance = " ".join(manage.prompt.split())

    assert "choose the next occurrence of the requested cadence" in guidance
    assert "hourly at 11:48 starts at 12:00 that day" in guidance
    assert "Convert the UTC message time to that timezone first" in guidance
    assert "For a daily, weekly or monthly request without a time of day, ask for the missing time." in guidance
    assert "Preserve explicit delayed starts" in guidance


# --- end to end ---------------------------------------------------------------


async def test_a_task_scheduled_in_chat_runs_from_its_prompt_alone(monkeypatch):
    """A chat turn has the tools and schedules a task. The scheduled run then
    starts a new conversation with no history, from the stored prompt, and
    has no schedule tools of its own."""
    chat_id = turn_pool._conversation(turns=[("Our sales database is acme_sales.", "Noted.")])
    created: list[dict] = []
    built: list = []

    async def approve(_session, _action, _prompt):
        return "confirmed"

    async def schedule_from_chat(session):
        tools = {tool.name: tool for tool in session.config.tools}
        if MANAGE_TOOL_NAME in tools:
            created.append(json.loads(await tools[MANAGE_TOOL_NAME].handler(session, _create_input())))

    model = PausedModel(before_answer=schedule_from_chat)
    model.release.set()

    def build(config):
        built.append(config)
        return model.build(config)

    monkeypatch.setattr(schedule_tools, "confirm", approve)
    monkeypatch.setattr(harness_mod, "build_chat_session", build)

    async with turn_pool._client() as client:
        answered = await turn_pool._ask(client, chat_id, "Every weekday at 9, refresh the daily sales artifact.")
    assert answered.status_code == 200, answered.text

    chat_config = built[0]
    assert {LIST_TOOL_NAME, MANAGE_TOOL_NAME} <= {tool.name for tool in chat_config.tools}
    assert chat_config.initial_history  # the chat had context
    (result,) = created
    schedule_id = UUID(result["task"]["schedule_id"])
    (page_task,) = await _page_schedules()
    assert page_task["id"] == str(schedule_id)

    await scheduler.execute_schedule(schedule_id, is_manual=True)

    run_config = built[1]
    assert {LIST_TOOL_NAME, MANAGE_TOOL_NAME}.isdisjoint(tool.name for tool in run_config.tools)
    assert not run_config.initial_history
    finished = turn_pool._finished_run(schedule_id)
    assert finished.conversation_id is not None and finished.conversation_id != chat_id
    with unit_session(scope=LOCAL_SCOPE) as session:
        messages = ConversationService(session).get_ordered_messages(finished.conversation_id)
        first_question = next(m.content for m in messages if str(getattr(m.role, "value", m.role)) == "user")
    assert first_question == PROMPT


@pytest.mark.parametrize("left_out", [[{"engine": "gmail", "name": "Work mail"}], None], ids=["one left out", "none"])
async def test_only_a_run_whose_task_leaves_a_connection_out_can_report_needing_one(monkeypatch, left_out):
    """The report tool reaches the agent through the scheduled turn's own
    session, and only when the task leaves something out."""
    from cowork.harnesses.anton_harness.schedule_connector_reporting import REPORT_BLOCKED_CONNECTOR

    schedule_id = UUID((await _create_confirmed())["schedule_id"])
    with unit_session(scope=LOCAL_SCOPE) as session:
        schedule = session.get(Schedule, schedule_id)
        schedule.disabled_connections = left_out
        session.add(schedule)
        session.commit()
    built: list = []
    model = PausedModel()
    model.release.set()

    def build(config):
        built.append(config)
        return model.build(config)

    monkeypatch.setattr(harness_mod, "build_chat_session", build)

    await scheduler.execute_schedule(schedule_id, is_manual=True)

    (run_config,) = built
    assert (REPORT_BLOCKED_CONNECTOR in {tool.name for tool in run_config.tools}) is bool(left_out)
