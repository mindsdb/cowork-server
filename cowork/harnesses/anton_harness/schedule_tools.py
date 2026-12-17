"""Agent tools for the user's scheduled tasks: list them, and create, change,
pause, resume or delete one from chat.

A task runs unattended, so no change is made until the user approves it on a
confirmation card that shows what will run, how often and when it starts.
The card is asked here, in the handler, not left to the model: whatever the
model says in chat, the write only happens after a picked Confirm.

Writes go through ScheduleService, so the tools get the same ownership and
project checks as the Scheduled Tasks page. The page's own form rules (a
prompt, a future start time) live in its client, so they are restated here.
Built only for a turn someone can answer a card in: never for a scheduled
run, a channel bot, or a turn without questions (see AntonHarness).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from functools import partial
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ValidationError

from cowork.common.datetime_utils import ensure_utc
from cowork.common.logger import get_logger
from cowork.common.settings.user_settings import current_settings_scope
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.units import run_db
from cowork.schemas.schedules import (
    DEFAULT_MODEL_SENTINEL,
    Cadence,
    ScheduleCreateRequest,
    ScheduleResponse,
    ScheduleState,
    ScheduleUpdateRequest,
)
from cowork.schedule_timing import WEEKDAY_NAMES
from cowork.services.project_access import ProjectRoleRefused
from cowork.services.schedules import (
    _INFERRED_DAY, InvalidSchedule, ScheduleConflict, ScheduleService, edited_timing, settled_timing,
)

logger = get_logger(__name__)

LIST_TOOL_NAME = "list_scheduled_tasks"
MANAGE_TOOL_NAME = "manage_scheduled_task"

# The page titles an untitled task with the start of its prompt.
_TITLE_FROM_PROMPT_CHARS = 80

_ACTIONS = ("create", "update", "pause", "resume", "delete")

_CADENCE_DESCRIPTION = (
    "'once' runs a single time at next_run_at. 'every_15_minutes' and 'every_30_minutes' "
    "repeat that often from next_run_at. 'hourly', 'daily', 'weekdays' (Mon-Fri) and "
    "'weekly' repeat from next_run_at: at that minute past each hour, at that time of day, "
    "or on that weekday at that time. 'weekly' with `recurrence.days` runs on each of those "
    "days instead. 'monthly' runs once a month at next_run_at's time, on `recurrence.monthDay` "
    "or on the `recurrence.week`-th `recurrence.weekday`, or on next_run_at's day of the "
    "month when `recurrence` is left out."
)

_RECURRENCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Weekly or monthly only, one rule: {days: [mon..sun]} for weekly; {monthDay: 1-31} "
        "(a shorter month runs on its last day) or {week: 1-4 or -1 for the last, weekday: "
        "mon..sun} for monthly. The first run moves to the first day the rule allows."
    ),
    "properties": {
        "days": {"type": "array", "items": {"type": "string", "enum": list(WEEKDAY_NAMES)}},
        "monthDay": {"type": "integer", "minimum": 1, "maximum": 31},
        "week": {"type": "integer", "enum": [1, 2, 3, 4, -1]},
        "weekday": {"type": "string", "enum": list(WEEKDAY_NAMES)},
    },
}

_MANAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(_ACTIONS)},
        "schedule_id": {
            "type": "string",
            "description": "The task to change, from list_scheduled_tasks. Required for every action but create.",
        },
        "title": {"type": "string", "description": "Short name shown on the Scheduled Tasks page."},
        "prompt": {
            "type": "string",
            "description": (
                "The full instructions each run starts from. Each run is a new conversation "
                "with none of this chat's context, so this must stand on its own."
            ),
        },
        "cadence": {"type": "string", "enum": [c.value for c in Cadence], "description": _CADENCE_DESCRIPTION},
        "recurrence": _RECURRENCE_SCHEMA,
        "next_run_at": {
            "type": "string",
            "description": "First (or next) run, ISO 8601 with a UTC offset, e.g. 2026-10-27T09:00:00+00:00. Must be in the future.",
        },
        "timezone": {
            "type": "string",
            "description": "IANA timezone the cadence follows, e.g. Europe/London.",
        },
    },
    "required": ["action"],
}

_LIST_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}

_PROMPT = """\
SCHEDULED TASKS:
- `{list_tool}` shows the user's scheduled tasks. `{manage_tool}` creates, changes, pauses, resumes or \
deletes one. Use the schedule_id `{list_tool}` returns; never guess one.
- The task list shows excluded connectors. To change them, direct the user to that task's settings \
on the Scheduled Tasks page. Changing the task's prompt does not change its connector exclusions.
- The user approves every change on a confirmation card the tool shows them, and nothing changes \
unless they confirm it there. So call the tool rather than asking "shall I?" in chat. Ask first only \
when you don't know what to run, how often, or when. If they cancel, nothing was changed: ask what \
they'd like instead, and don't make the change another way.
- Every run starts a brand-new conversation with none of this chat's history, files or decisions. \
Write the prompt as complete instructions for someone who has never seen this chat: name the exact \
connections, tables, files, artifact names or paths, filters, recipients, and what to produce and \
where to put it. Express dates relative to the run ("the previous 7 days"), not as today's dates. \
Never refer back to the chat ("as discussed", "the report above", "same as before").
- next_run_at is the first run, in the future, ISO 8601 with a UTC offset; recurring tasks repeat \
at that time. timezone is an IANA name. {timezone_rule}
- Unless the user specifies a later start, choose the next occurrence of the requested cadence \
in their timezone. For example, hourly at 11:48 starts at 12:00 that day. Convert the UTC message \
time to that timezone first; never reuse a UTC clock reading with a local offset. For a daily, \
weekly or monthly request without a time of day, ask for the missing time. Preserve explicit delayed starts.
- Tasks created here belong to this chat's project and run on the account's default model."""


def _device_timezone() -> str:
    """The IANA name of this machine's zone, which is the user's on the desktop."""
    from cowork.schedule_timing import resolve_timezone

    return resolve_timezone("local").key


def _units_scope():
    return current_settings_scope() or LOCAL_SCOPE


# ---------------------------------------------------------------------------
# Database units. Each returns plain data, so nothing crosses back to the
# event loop attached to a session.
# ---------------------------------------------------------------------------


def _summary(schedule) -> dict:
    recurrence = schedule.recurrence
    schedule = ScheduleResponse.model_validate(schedule)
    return {
        "schedule_id": str(schedule.id),
        "title": schedule.title,
        "prompt": schedule.prompt,
        "cadence": str(getattr(schedule.cadence, "value", schedule.cadence)),
        "recurrence": recurrence,
        "timezone": schedule.timezone,
        "next_run_at": ensure_utc(schedule.next_run_at).isoformat(),
        "disabled_connections": [entry.model_dump() for entry in schedule.disabled_connections or []],
        "state": schedule.state.value,
        "paused": schedule.state in {ScheduleState.paused, ScheduleState.auto_paused},
        "actions": schedule.actions,
    }


def _list_unit(session: ScopedSession) -> list[dict]:
    return [_summary(s) for s in ScheduleService(session).list_schedules()]


def _get_unit(session: ScopedSession, *, schedule_id: UUID) -> dict:
    return _summary(ScheduleService(session).get_schedule(schedule_id))


def _create_unit(session: ScopedSession, *, body: ScheduleCreateRequest, project_id: UUID | None) -> dict:
    return _summary(ScheduleService(session).create_schedule(
        title=body.title,
        prompt=body.prompt,
        cadence=body.cadence,
        recurrence=body.recurrence.stored() if body.recurrence else None,
        next_run_at=body.next_run_at,
        model=DEFAULT_MODEL_SENTINEL,
        timezone=body.timezone,
        project_id=project_id,
        enabled=True,
    ))


def _update_unit(session: ScopedSession, *, schedule_id: UUID, changes: dict, shown_at: datetime) -> dict:
    return _summary(ScheduleService(session).update_schedule(schedule_id, now=shown_at, **changes))


def _pause_unit(session: ScopedSession, *, schedule_id: UUID) -> dict:
    return _summary(ScheduleService(session).pause_schedule(schedule_id))


def _resume_plan_unit(session: ScopedSession, *, schedule_id: UUID) -> bool:
    """Whether resuming now runs a slot left due right away (see
    ScheduleService.resume_plan)."""
    _next_run_at, runs_now = ScheduleService(session).resume_plan(schedule_id)
    return runs_now


def _resume_unit(session: ScopedSession, *, schedule_id: UUID) -> dict:
    return _summary(ScheduleService(session).resume_schedule(schedule_id))


def _delete_unit(session: ScopedSession, *, schedule_id: UUID) -> bool:
    return ScheduleService(session).delete_schedule(schedule_id)


class _ChangedSinceCard(Exception):
    """The task was changed elsewhere after its card was shown."""

    def __init__(self, current: dict) -> None:
        self.current = current


def _if_unchanged(session: ScopedSession, *, schedule_id: UUID, shown: dict, apply):
    """Apply the confirmed action only to the task the card showed.

    The Scheduled Tasks page or another chat can change it while the card
    waits; confirming must not approve details the user never saw. A task
    that is gone is left to `apply`, which reports it.
    """
    current = ScheduleService(session).lock_schedule(schedule_id)
    if current is not None:
        summary = _summary(current)
        # Actions can expire while the card is open. The service checks
        # eligibility when it applies the confirmed action.
        if any(value != shown[key] for key, value in summary.items() if key != "actions"):
            raise _ChangedSinceCard(summary)
    return apply(session)


# ---------------------------------------------------------------------------
# Validation: the request schemas the HTTP routes parse with, plus the
# page's form rules.
# ---------------------------------------------------------------------------


class _Invalid(Exception):
    """Input the tool refuses, with a message the model can act on."""


def _schema_error(exc: ValidationError) -> _Invalid:
    first = exc.errors()[0]
    field = ".".join(str(part) for part in first.get("loc", ())) or "input"
    return _Invalid(f"`{field}`: {first.get('msg', 'invalid value')}.")


def _check_timezone(name: str) -> None:
    # resolve_timezone falls back to UTC for an unknown name, which would
    # quietly run the task at the wrong hour.
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        raise _Invalid(f"`timezone`: {name!r} isn't an IANA timezone name, such as Europe/London.")


def _check_next_run(at: datetime) -> None:
    if at.tzinfo is None:
        raise _Invalid("`next_run_at` needs a UTC offset, e.g. 2026-10-27T09:00:00+01:00.")
    if at <= datetime.now(timezone.utc):
        raise _Invalid("`next_run_at` must be in the future.")


def _check_weekday_start(cadence: str, at: datetime, tz_name: str) -> None:
    # The first run happens at next_run_at whatever its day, so a weekday
    # task started on a Saturday would run on a weekend once.
    if cadence == Cadence.weekdays.value and _local(at, tz_name).weekday() >= 5:
        raise _Invalid("`next_run_at` falls on a weekend; a weekdays task must start on a Monday to Friday.")


def _check_prompt(prompt: str) -> None:
    if not prompt.strip():
        raise _Invalid("`prompt` is required: the instructions each run starts from.")


def _fields(tc_input: dict, names: tuple[str, ...]) -> dict:
    return {name: tc_input[name] for name in names if tc_input.get(name) not in (None, "")}


def _create_request(tc_input: dict) -> ScheduleCreateRequest:
    fields = _fields(tc_input, ("title", "prompt", "cadence", "recurrence", "next_run_at", "timezone"))
    missing = [name for name in ("prompt", "cadence", "next_run_at", "timezone") if name not in fields]
    if missing:
        raise _Invalid(f"create needs {', '.join(f'`{m}`' for m in missing)}.")
    fields["title"] = str(fields.get("title") or "").strip() or str(fields["prompt"]).strip()[:_TITLE_FROM_PROMPT_CHARS]
    try:
        body = ScheduleCreateRequest.model_validate(fields)
    except ValidationError as exc:
        raise _schema_error(exc)
    _check_prompt(body.prompt)
    _check_timezone(body.timezone)
    _check_next_run(body.next_run_at)
    _check_weekday_start(body.cadence.value, body.next_run_at, body.timezone)
    return body


def _update_changes(tc_input: dict) -> dict:
    fields = _fields(tc_input, ("title", "prompt", "cadence", "recurrence", "next_run_at", "timezone"))
    if not fields:
        raise _Invalid(
            "update needs at least one of `title`, `prompt`, `cadence`, `recurrence`, `next_run_at`, `timezone`."
        )
    try:
        body = ScheduleUpdateRequest.model_validate(fields)
    except ValidationError as exc:
        raise _schema_error(exc)
    if body.prompt is not None:
        _check_prompt(body.prompt)
    if body.title is not None and not body.title.strip():
        raise _Invalid("`title` can't be blank.")
    if body.timezone is not None:
        _check_timezone(body.timezone)
    if body.next_run_at is not None:
        _check_next_run(body.next_run_at)
    return body.model_dump(exclude_none=True)


def _settle_preview(preview: dict) -> None:
    """Show the rule and first run as the save will store them."""
    try:
        preview["recurrence"], first = settled_timing(
            preview["cadence"], preview.get("recurrence"),
            datetime.fromisoformat(preview["next_run_at"]), preview["timezone"],
        )
    except InvalidSchedule as exc:
        raise _Invalid(f"`recurrence`: {exc}.")
    preview["next_run_at"] = ensure_utc(first).isoformat()


def _schedule_id(tc_input: dict) -> UUID:
    raw = str(tc_input.get("schedule_id") or "").strip()
    if not raw:
        raise _Invalid(f"`schedule_id` is required. Call `{LIST_TOOL_NAME}` to find it.")
    try:
        return UUID(raw)
    except ValueError:
        raise _Invalid(f"`schedule_id` {raw!r} isn't a task id. Call `{LIST_TOOL_NAME}` to find it.")


# ---------------------------------------------------------------------------
# The confirmation card.
# ---------------------------------------------------------------------------


def _local(at: datetime, tz_name: str) -> datetime:
    # A stored task may hold "local", which only the scheduler's resolver
    # understands. New input is still checked strictly by _check_timezone.
    from cowork.schedule_timing import resolve_timezone

    return ensure_utc(at).astimezone(resolve_timezone(tz_name)) if tz_name else ensure_utc(at)


def _clock(at: datetime) -> str:
    return at.strftime("%H:%M")


_DAY_NAMES = dict(zip(WEEKDAY_NAMES, ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")))
_WEEK_NAMES = {1: "first", 2: "second", 3: "third", 4: "fourth", -1: "last"}


def _ordinal(day: int) -> str:
    suffix = "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def _rule_text(cadence: str, recurrence: dict | None, local: datetime) -> str | None:
    rule = recurrence or {}
    if cadence == Cadence.weekly.value and rule.get("days"):
        names = [_DAY_NAMES[day] for day in rule["days"]]
        days = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
        return f"Every {days} at {_clock(local)}"
    if cadence == Cadence.monthly.value:
        if rule.get("week") is not None and rule.get("weekday"):
            return f"The {_WEEK_NAMES[rule['week']]} {_DAY_NAMES[rule['weekday']]} of every month at {_clock(local)}"
        day = rule.get("month_day") or local.day
        shorter_month = ", or the last day of a shorter month," if day > 28 else ""
        return f"The {_ordinal(day)} of every month{shorter_month} at {_clock(local)}"
    return None


def describe_cadence(cadence: str, at: datetime, tz_name: str, recurrence: dict | None = None) -> str:
    """How often, in words, at the task's local time."""
    local = _local(at, tz_name)
    ruled = _rule_text(cadence, recurrence, local)
    if ruled:
        return f"{ruled} ({tz_name})"
    text = {
        Cadence.once.value: "Once",
        Cadence.every_15_minutes.value: "Every 15 minutes",
        Cadence.every_30_minutes.value: "Every 30 minutes",
        Cadence.hourly.value: f"Every hour at :{local.strftime('%M')}",
        Cadence.daily.value: f"Every day at {_clock(local)}",
        Cadence.weekdays.value: f"Every weekday (Mon–Fri) at {_clock(local)}",
        Cadence.weekly.value: f"Every {local.strftime('%A')} at {_clock(local)}",
    }.get(cadence, cadence)
    return f"{text} ({tz_name})"


def describe_start(at: datetime, tz_name: str) -> str:
    local = _local(at, tz_name)
    # `day` rather than %-d, which Windows' strftime rejects.
    return f"{local.strftime('%a')} {local.day} {local.strftime('%b %Y, %H:%M')}"


def _quoted(text: str) -> str:
    return "\n".join(f"> {line}" if line else ">" for line in text.strip().splitlines())


def _task_lines(task: dict, *, starts_label: str) -> list[str]:
    at = datetime.fromisoformat(task["next_run_at"])
    return [
        f"- **How often:** {describe_cadence(task['cadence'], at, task['timezone'], task.get('recurrence'))}",
        f"- **{starts_label}:** {describe_start(at, task['timezone'])}",
        "",
        "**What runs** (in a new conversation each time, without this chat's context):",
        "",
        _quoted(task["prompt"]),
    ]


_CHANGE_LABELS = {
    "title": "title",
    "prompt": "what runs",
    "cadence": "how often",
    "recurrence": "which days",
    "timezone": "timezone",
    "next_run_at": "start time",
}


def _show_resume_catch_up(preview: dict, *, runs_now: bool) -> None:
    """Make a resume card show what resuming will really do.

    The task's next run time may have passed while it was paused. Resuming
    skips the slots missed while paused and waits for the next one, except a
    slot left due by a run whose agent never acted, which runs right away
    (ScheduleService.resume_plan). The card shows the next slot and says which
    of the two happens.
    """
    from cowork.schedule_timing import count_missed_occurrences

    missed, future = count_missed_occurrences(
        preview["cadence"], datetime.fromisoformat(preview["next_run_at"]), preview["timezone"],
        now=datetime.now(timezone.utc), recurrence=preview.get("recurrence"),
    )
    if missed == 0:
        return
    preview["next_run_at"] = ensure_utc(future).isoformat()
    if runs_now:
        preview["catch_up"] = "It runs once right away for the run it missed while paused."
    elif missed == 1:
        preview["catch_up"] = "The run it missed while paused is skipped."
    else:
        preview["catch_up"] = f"The {missed} runs it missed while paused are skipped."


def card_prompt(action: str, task: dict, *, before: dict | None = None) -> str:
    """The card's markdown: the task as it will be once the user confirms."""
    title = task["title"]
    if action == "create":
        lines = [f"**Schedule “{title}”?**", "", *_task_lines(task, starts_label="Starts")]
    elif action == "update":
        changed = [label for field, label in _CHANGE_LABELS.items() if before and before[field] != task[field]]
        heading = f"**Change “{before['title'] if before else title}”?**"
        lines = [heading, "", f"Changing: {', '.join(changed)}.", ""]
        if before and before["title"] != title:
            lines += [f"- **Title:** {title}"]
        lines += _task_lines(task, starts_label="Next run")
    elif action == "pause":
        lines = [
            f"**Pause “{title}”?**", "",
            "It won't run again until it's resumed. It stays on the Scheduled Tasks page.", "",
            f"- **How often:** {describe_cadence(task['cadence'], datetime.fromisoformat(task['next_run_at']), task['timezone'], task.get('recurrence'))}",
        ]
    elif action == "resume":
        lines = [f"**Resume “{title}”?**", ""]
        if task.get("catch_up"):
            lines += [task["catch_up"], ""]
        lines += _task_lines(task, starts_label="Next run")
    else:
        lines = [
            f"**Delete “{title}”?**", "",
            "This removes the task and its run history. Conversations from earlier runs are kept.",
        ]
    return "\n".join(lines)


_CONFIRM_LABELS = {
    "create": ("Schedule", "Create this scheduled task"),
    "update": ("Save changes", "Save these changes to the task"),
    "pause": ("Pause", "Stop this task from running"),
    "resume": ("Resume", "Start running this task again"),
    "delete": ("Delete", "Delete this task"),
}


async def confirm(session: Any, action: str, prompt: str) -> str:
    """Show the confirmation card. Returns "confirmed", "cancelled",
    "timeout", "unavailable" or "error"; only "confirmed" lets the change run.

    The same card as the write-approval gate's: two buttons, no typed answer,
    no default, and outside the model's question budget because the tool asks
    it, not the model.
    """
    from anton.core.interaction.elicit import AskOption, AskRequest, elicit

    request = AskRequest(
        prompt=prompt,
        options=tuple(AskOption(value=v, label=label, detail=detail) for v, label, detail in confirm_options(action)),
        allow_custom=False,
        timeout_s=getattr(getattr(session, "elicitor", None), "timeout_s", None),
    )
    try:
        answer = await elicit(session, f"schedule:{uuid.uuid4().hex}", request, counted=False)
    except Exception as exc:
        logger.warning("scheduled task confirmation failed (%s)", type(exc).__name__)
        return "error"
    if answer.status == "answered" and answer.values == ("confirm",):
        return "confirmed"
    if answer.status in ("answered", "cancelled"):
        return "cancelled"
    if answer.status in ("timeout", "unavailable"):
        return answer.status
    return "error"


#: Shows an action's card with this prompt and returns one of confirm()'s words.
AskCard = Callable[[str, str], Awaitable[str]]

_NOT_CONFIRMED = {
    "cancelled": (
        "The user didn't confirm it, so nothing was created or changed. Don't make this change "
        "another way. Ask what they'd like different."
    ),
    "timeout": "The user didn't answer the confirmation in time, so nothing was created or changed.",
    "unavailable": (
        "Confirmation isn't available in this conversation, so scheduled tasks can't be changed "
        "from here. Nothing was created or changed. Point the user to the Scheduled Tasks page."
    ),
    "error": "The confirmation card failed, so nothing was created or changed.",
}


# ---------------------------------------------------------------------------
# Handlers.
# ---------------------------------------------------------------------------


def _shown(task: dict) -> dict:
    """The task as the agent reads it. Whether a monthly day was chosen or
    taken from the first run is the service's bookkeeping, not part of the rule."""
    rule = task.get("recurrence")
    if not rule or _INFERRED_DAY not in rule:
        return task
    return {**task, "recurrence": {key: value for key, value in rule.items() if key != _INFERRED_DAY}}


def _result(message: str, task: dict | None = None) -> str:
    return json.dumps({"result": message, **({"task": _shown(task)} if task else {})})


async def _list_tasks(_session: Any, _tc_input: dict) -> str:
    tasks = await run_db(_list_unit, scope=_units_scope())
    if not tasks:
        return json.dumps({"tasks": [], "result": "The user has no scheduled tasks."})
    return json.dumps({"tasks": [_shown(task) for task in tasks]})


async def _manage_task(
    session: Any, tc_input: dict, *, project_id: UUID | None, ask: AskCard | None = None,
) -> str:
    """Check the change, ask its card through ``ask`` (the session's own
    card when None), and make it only on "confirmed"."""
    action = str(tc_input.get("action") or "").strip()
    if action not in _ACTIONS:
        return _result(f"`action` must be one of {', '.join(_ACTIONS)}.")
    scope = _units_scope()
    try:
        if action == "create":
            body = _create_request(tc_input)
            preview = {
                "title": body.title, "prompt": body.prompt, "cadence": body.cadence.value,
                "recurrence": body.recurrence.stored() if body.recurrence else None,
                "timezone": body.timezone, "next_run_at": ensure_utc(body.next_run_at).isoformat(),
            }
            _settle_preview(preview)
            apply = partial(_create_unit, body=body, project_id=project_id)
            before = None
        else:
            schedule_id = _schedule_id(tc_input)
            before = await run_db(partial(_get_unit, schedule_id=schedule_id), scope=scope)
            preview = dict(before)
            if action == "update":
                changes = _update_changes(tc_input)
                for field, value in changes.items():
                    preview[field] = (
                        ensure_utc(value).isoformat() if isinstance(value, datetime)
                        else getattr(value, "value", value)
                    )
                _check_weekday_start(
                    preview["cadence"], datetime.fromisoformat(preview["next_run_at"]), preview["timezone"],
                )
                # The save works the first run out from this same moment, so
                # a card answered after that run's time still saves it.
                shown_at = datetime.now(timezone.utc)
                if any(field in changes for field in ("cadence", "recurrence", "next_run_at", "timezone")):
                    try:
                        preview["recurrence"], first = edited_timing(
                            cadence=before["cadence"], recurrence=before.get("recurrence"),
                            next_run_at=datetime.fromisoformat(before["next_run_at"]),
                            timezone_name=before["timezone"], changes=changes, now=shown_at,
                        )
                    except InvalidSchedule as exc:
                        raise _Invalid(f"`recurrence`: {exc}.") from exc
                    preview["next_run_at"] = ensure_utc(first).isoformat()
                if preview == before:
                    return _result("Those values are what the task already has, so there's nothing to change.", before)
                apply = partial(_update_unit, schedule_id=schedule_id, changes=changes, shown_at=shown_at)
            elif action == "pause":
                if before["paused"]:
                    return _result("This task is already paused.", before)
                if "pause" not in before["actions"]:
                    return _result("This task has no upcoming run to pause.", before)
                apply = partial(_pause_unit, schedule_id=schedule_id)
            elif action == "resume":
                if not before["paused"]:
                    return _result("This task isn't paused.", before)
                if "resume" not in before["actions"]:
                    # A one-off whose time has passed can't be resumed.
                    return _result(
                        "This one-off task's run time has passed. Update `next_run_at` to a future "
                        "time first, then resume it.", before,
                    )
                runs_now = await run_db(partial(_resume_plan_unit, schedule_id=schedule_id), scope=scope)
                _show_resume_catch_up(preview, runs_now=runs_now)
                apply = partial(_resume_unit, schedule_id=schedule_id)
            else:
                apply = partial(_delete_unit, schedule_id=schedule_id)
            apply = partial(_if_unchanged, schedule_id=schedule_id, shown=before, apply=apply)
    except _Invalid as exc:
        return _result(f"Not sent for confirmation: {exc}")
    except ValueError:
        return _result(f"No scheduled task with that id. Call `{LIST_TOOL_NAME}` to find it.")

    prompt = card_prompt(action, preview, before=before)
    decision = await (ask(action, prompt) if ask is not None else confirm(session, action, prompt))
    if decision != "confirmed":
        return _result(_NOT_CONFIRMED[decision])

    try:
        outcome = await run_db(apply, scope=scope)
    except _ChangedSinceCard as changed:
        return _result(
            "Nothing was changed: the task was edited somewhere else while the card was open. "
            "Tell the user what it is now, and ask again if they still want the change.",
            changed.current,
        )
    except (ValueError, ScheduleConflict, ProjectRoleRefused) as exc:
        # The task was deleted, its project went away, its state stopped
        # allowing the change, or the user views its project only (ENG-5283).
        return _result(f"Nothing was changed: {exc}")
    if action == "delete":
        if not outcome:
            return _result("Nothing was deleted: the task was already gone.")
        return _result(f"Deleted “{preview['title']}”.")
    if action == "resume":
        # A slot left due keeps its past time until it runs; report the run
        # the card promised instead.
        outcome["next_run_at"] = preview["next_run_at"]
        if "catch_up" in preview:
            outcome["catch_up"] = preview["catch_up"]
    verb = {"create": "Scheduled", "update": "Updated", "pause": "Paused", "resume": "Resumed"}[action]
    return _result(f"{verb} “{outcome['title']}”. It's on the Scheduled Tasks page.", outcome)


_LIST_DESCRIPTION = (
    "List the user's scheduled tasks with their IDs, prompts, timing, state, and excluded connectors."
)
_MANAGE_DESCRIPTION = (
    "Create, change, pause, resume or delete one of the user's scheduled tasks. The user "
    "sees a confirmation card with what will run, how often and when it starts, and the "
    "change happens only if they confirm. Returns what happened."
)


def build_schedule_tools(*, project_id: UUID | None) -> list:
    """The two tools, with new tasks landing in `project_id` (the chat's own)."""
    from anton.core.tools.tool_defs import ToolDef

    async def manage(session: Any, tc_input: dict) -> str:
        return await _manage_task(session, tc_input, project_id=project_id)

    prompt = _PROMPT.format(
        list_tool=LIST_TOOL_NAME, manage_tool=MANAGE_TOOL_NAME,
        timezone_rule=f"This device's timezone is {_device_timezone()}: use it unless the user names another.",
    )
    return [
        ToolDef(name=LIST_TOOL_NAME, description=_LIST_DESCRIPTION, input_schema=_LIST_SCHEMA, handler=_list_tasks),
        ToolDef(name=MANAGE_TOOL_NAME, description=_MANAGE_DESCRIPTION, input_schema=_MANAGE_SCHEMA,
                handler=manage, prompt=prompt),
    ]


# ---------------------------------------------------------------------------
# A remote (pod) turn: the same two tools, run on this server for the pod.
# ---------------------------------------------------------------------------

#: The pod waits at most 120 s for a host tool (anton's MAX_HOST_TOOL_TIMEOUT_S).
REMOTE_TOOL_TIMEOUT_S = 120
#: The card's wait, short of the pod's so the check before it and the save
#: after it still answer in time.
REMOTE_CARD_TIMEOUT_S = 100

# This server's clock is not the user's, and a web turn carries no timezone.
_REMOTE_TIMEZONE_RULE = (
    "The user's timezone isn't known here. Use the one they name, or the one their existing "
    "tasks use; otherwise ask which timezone they mean before you call the tool."
)


def remote_schedule_tool_specs() -> list[dict[str, Any]]:
    """The two tools as a remote turn's ``host_tools`` entries."""
    prompt = _PROMPT.format(
        list_tool=LIST_TOOL_NAME, manage_tool=MANAGE_TOOL_NAME, timezone_rule=_REMOTE_TIMEZONE_RULE,
    )
    return [
        {"name": LIST_TOOL_NAME, "description": _LIST_DESCRIPTION, "input_schema": _LIST_SCHEMA,
         "timeout_s": REMOTE_TOOL_TIMEOUT_S},
        {"name": MANAGE_TOOL_NAME, "description": _MANAGE_DESCRIPTION, "input_schema": _MANAGE_SCHEMA,
         "timeout_s": REMOTE_TOOL_TIMEOUT_S, "prompt": prompt},
    ]


def confirm_options(action: str) -> list[tuple[str, str, str]]:
    """The card's two buttons as (value, label, detail)."""
    label, detail = _CONFIRM_LABELS[action]
    return [("confirm", label, detail), ("cancel", "Cancel", "Leave scheduled tasks as they are")]


async def run_remote_schedule_tool(tool: str, tc_input: dict, *, project_id: UUID | None, ask: AskCard) -> str:
    """One call from a pod. The caller has set the turn's settings scope, so
    the reads and writes are the turn's member's."""
    if tool == LIST_TOOL_NAME:
        return await _list_tasks(None, tc_input)
    return await _manage_task(None, tc_input, project_id=project_id, ask=ask)
