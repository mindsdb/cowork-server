"""Map Claude Code's typed observations to Factory events before persistence."""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING, Literal, NamedTuple, TypedDict

from pydantic import JsonValue

from cowork.coding.redaction import REDACTED, redact_text, sanitize_reporting_cuts
from cowork.factory import events, hook_inputs
from cowork.factory.claude_permission_grants import displayable_tool_command
from cowork.factory.contract import HostedHarness
from cowork.factory.inbox_view import in_view
from cowork.factory.measurement_contracts import TurnOpener
from cowork.factory.reply_waits import last_question
from cowork.factory.resume_effort import stop_effort_level

if TYPE_CHECKING:
    from cowork.factory.hooks import ReceivedHook

#: The most of a background task's command or description that an event keeps.
TASK_NAME_MAX_CHARS = 200


class HookEnvelope(TypedDict):
    """The envelope fields (``events._Envelope``) of every event that one observation of a hosted tab, Claude
    Code's or Codex's, maps to. Each adapter keys its events' ``source_event_id`` its own way."""

    session_id: str | None
    user_id: str
    project_id: str
    work_item_id: str | None
    harness: HostedHarness
    harness_session_id: str
    at: datetime
    source: Literal["hook", "otel"]
    prompt_id: str | None


class ClaudeHookEnvelope(HookEnvelope):
    """A Claude Code hook's envelope, with the dedupe key its payload gives (``hook_inputs.source_event_id``)."""

    source_event_id: str | None


class MappedToolUse(NamedTuple):
    """A hosted tab's tool observation as ``tool_used_data`` maps it, with the
    fields of its data the mapping already cut. Each adapter builds the
    ``tool.used`` around the data with its own envelope (``HookObservation``)."""

    data: events.ToolUsedData
    cut_fields: frozenset[str] = frozenset()


class HookObservation(NamedTuple):
    """An event a hosted tab's hook maps to, with the fields of its data the
    mapping already cut. The append can't see those cuts, so each adapter
    passes them on with the event (``event_stream.append_in_transaction``'s
    ``cut_fields``)."""

    event: events.FactoryEvent
    cut_fields: frozenset[str] = frozenset()


def hook_envelope(*, hook: ReceivedHook) -> ClaudeHookEnvelope:
    scope = hook.capability.scope
    if scope is None or scope.harness != "claude_code":
        raise ValueError("a Claude hook requires its hosted Claude launch")
    return ClaudeHookEnvelope(
        user_id=scope.user_id, project_id=scope.project_id, work_item_id=scope.work_item_id,
        session_id=hook.capability.session_id, harness=scope.harness,
        harness_session_id=hook.payload.session_id, prompt_id=hook.payload.prompt_id,
        at=hook.received_at, source="hook", source_event_id=hook_inputs.source_event_id(hook.payload),
    )


def _answer_lengths(*, data: dict[str, JsonValue]) -> list[int]:
    # AskUserQuestion keys its answers by question text, and Codex's request_user_input keys
    # each question's list of answers by question id. Cowork's ask_user returns one answer.
    answers = data.get("answers")
    if isinstance(answers, dict):
        lengths: list[int] = []
        for answer in answers.values():
            if isinstance(answer, str):
                lengths.append(len(answer))
            elif isinstance(answer, dict) and isinstance(listed := answer.get("answers"), list):
                lengths.extend(len(item) for item in listed if isinstance(item, str))
        return lengths
    answer = data.get("answer")
    return [len(answer)] if isinstance(answer, str) else []


def _json_object(*, text: str) -> dict[str, JsonValue]:
    # A result can be ordinary prose, or a text block containing the MCP tool's JSON result.
    if not text.lstrip().startswith("{"):
        return {}
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _response_lengths(*, response: JsonValue) -> list[int]:
    if isinstance(response, str):
        response = _json_object(text=response)
    if isinstance(response, dict):
        lengths = _answer_lengths(data=response)
        if lengths:
            return lengths
        structured = response.get("structuredContent")
        if isinstance(structured, dict):
            lengths = _answer_lengths(data=structured)
            if lengths:
                return lengths
        response = response.get("content")
    if not isinstance(response, list):
        return []
    lengths = []
    for block in response:
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(text := block.get("text"), str):
            lengths.extend(_answer_lengths(data=_json_object(text=text)))
    return lengths


def _tool_data(*, payload: hook_inputs.PostToolUse | hook_inputs.PostToolUseFailure) -> MappedToolUse:
    if isinstance(payload, hook_inputs.PostToolUse):
        response, success = payload.tool_response, True
    else:
        response, success = payload.error, False
    return tool_used_data(
        tool_name=payload.tool_name, tool_use_id=payload.tool_use_id, tool_input=payload.tool_input,
        response=response, success=success, from_agent=payload.agent_id is not None, cwd=payload.cwd,
        agent_type=payload.agent_type if payload.agent_id is not None else None,
    )


def tool_used_data(
    *, tool_name: str, tool_use_id: str, tool_input: dict[str, JsonValue], response: JsonValue, success: bool,
    from_agent: bool, cwd: str | None = None, agent_type: str | None = None,
) -> MappedToolUse:
    """Project a hosted tab's tool observation before either side of the call enters the journal. ``cwd`` is the
    folder the hook input names, which the evidence check compares runs by. ``agent_type`` is the subagent's or the
    teammate's type a hook of another agent than the writer names."""
    cut_fields: frozenset[str] = frozenset()
    # The background mark reads the arguments as the agent sent them, before any redaction below.
    background = tool_input.get("run_in_background") is True or (
        isinstance(response, dict) and bool(response.get("backgroundTaskId")))
    if tool_name in {"AskUserQuestion", "mcp__cowork__ask_user", "request_user_input"}:
        # Selected labels can occur in the options, annotations, and free-form error echoes.
        # Build both views from counts alone. No unrecognized result text enters the event.
        input_lengths = _answer_lengths(data=tool_input)
        output_lengths = _response_lengths(response=response) if success else []
        tool_input = {"answer_chars": input_lengths}
        output = json.dumps({"answer_chars": output_lengths or input_lengths})
    elif isinstance(command := tool_input.get("command"), str) and displayable_tool_command(command) is None:
        # A tool result or error can echo the same credential as its arguments.
        tool_input = {"command": REDACTED}
        output = REDACTED if response is not None else None
    else:
        # Keep field names available to the redactor until it has inspected their values.
        if response is None or isinstance(response, str):
            output = response
        else:
            sanitized = sanitize_reporting_cuts(value=response)
            output = json.dumps(sanitized.value, ensure_ascii=False)
            if sanitized.cut:
                # The append reads only this JSON of what the bounds kept, so it can't see this cut.
                cut_fields = frozenset({"output"})
    # The stored output keeps only its first 8 KiB, so the background, interrupted and exit marks and a teammate's
    # name are read from the whole response.
    interrupted = isinstance(response, dict) and response.get("interrupted") is True
    # Claude Code reads exit 1 of test, [, grep, diff and git diff as no error, and says so only in the response.
    nonzero_exit = isinstance(response, dict) and bool(response.get("returnCodeInterpretation"))
    given = response.get("name") if tool_name == "Agent" and isinstance(response, dict) else None
    return MappedToolUse(events.ToolUsedData(
        agent_name=given if isinstance(given, str) else None, tool_name=tool_name, tool_use_id=tool_use_id, success=success, input=tool_input, output=output,
        from_agent=from_agent, agent_type=agent_type, background=background, interrupted=interrupted,
        nonzero_exit=nonzero_exit, cwd=cwd,
    ), cut_fields)


def _task_name(tasks: list[dict[str, JsonValue]]) -> str | None:
    """One line that names the first of ``tasks`` which says what it runs, cut at ``TASK_NAME_MAX_CHARS``. Secrets are
    redacted before the cut, which could leave half of one that nothing recognizes."""
    for task in tasks:
        for field in ("command", "description"):
            words = task.get(field)
            if isinstance(words, str) and words.strip():
                line = redact_text(words.strip()).splitlines()[0]
                return line if len(line) <= TASK_NAME_MAX_CHARS else line[:TASK_NAME_MAX_CHARS - 1] + "…"
    return None


def map_observation(hook: ReceivedHook, *, turn_index: int, opened_by: TurnOpener = "user") -> HookObservation | None:
    """Map one observation, or None when it maps to no event. The caller resolves lifecycle boundaries and assigns
    the durable turn index."""
    payload = hook.payload
    envelope = hook_envelope(hook=hook)
    match payload:
        case hook_inputs.UserPromptSubmit():
            return HookObservation(events.TurnStarted(**envelope, data=events.TurnStartedData(
                turn_index=turn_index, opened_by=opened_by, prompt=payload.prompt,
            )))
        case hook_inputs.Stop():
            types = [kind for task in payload.background_tasks if isinstance(kind := task.get("type"), str)]
            recurring = any(cron.get("recurring") is True for cron in payload.session_crons)
            return HookObservation(events.TurnEnded(**envelope, data=events.TurnEndedData(
                turn_index=turn_index, reason="stop", reply=payload.last_assistant_message,
                question=last_question(payload.last_assistant_message),
                background_tasks=events.BackgroundTasks(count=len(payload.background_tasks), types=types,
                                                        name=_task_name(payload.background_tasks)),
                session_crons=events.SessionCrons(count=len(payload.session_crons), recurring=recurring),
                effort=stop_effort_level(payload=payload),
            )))
        case hook_inputs.Interrupt():
            # An aborted turn ended, which fires no Stop. A user stop is the
            # user's own key in the terminal on a running turn, as desktop
            # main's claimStopKey reads it: not a client's interrupt, and not
            # an Esc that rejected a dialog. Any abort Claude Code pins on the
            # user is the user's intervention, a client's stop included.
            user_stop = payload.source == "user" and payload.via != "client" and payload.reason == "stop"
            return HookObservation(events.TurnEnded(**envelope, data=events.TurnEndedData(
                turn_index=turn_index, reason="interrupt", user_stop=user_stop, by_user=payload.source == "user",
                hook_started_at=hook.relay_started_at(),
            )))
        case hook_inputs.PostToolUse() | hook_inputs.PostToolUseFailure():
            tool = _tool_data(payload=payload)
            return HookObservation(events.ToolUsed(**envelope, data=tool.data), tool.cut_fields)
        case hook_inputs.StopFailure():
            if payload.error == "rate_limit" and hook.capability.scope.launch_mode == "own_login":
                return HookObservation(events.LimitReached(**envelope, data=events.LimitReachedData()))
            return HookObservation(events.Failed(**envelope, data=events.FailedData(reason=payload.error)))
        case hook_inputs.Notification(notification_type="quota_auto_resume_fired"):
            return HookObservation(events.LimitResumed(**envelope))
        case hook_inputs.Notification(notification_type="quota_auto_resume_disabled" | "quota_auto_resume_stale"):
            return HookObservation(events.LimitResumeNeeded(
                **envelope, data=events.LimitResumeNeededData(notification_type=payload.notification_type),
            ))
        case hook_inputs.Notification(notification_type="idle_prompt"):
            # A wait marks the work item New only while the agent's page is out of view.
            return HookObservation(events.WaitingUser(
                **envelope, data=events.WaitingUserData(marked_new=not in_view(session_id=envelope["session_id"])),
            ))
        case hook_inputs.SubagentStart():
            return HookObservation(events.SubagentStarted(
                **envelope, data=events.SubagentStartedData(agent_id=payload.agent_id, agent_type=payload.agent_type),
            ))
        case hook_inputs.PreCompact():
            return HookObservation(events.Compacted(**envelope, data=events.CompactedData(trigger=payload.trigger)))
        case hook_inputs.PostModelSwitch(source="command" | "picker"):
            return HookObservation(events.ModelChanged(**envelope, data=events.ModelChangedData(
                from_model=payload.from_model, to_model=payload.to_model, by="tab",
            )))
        case _:
            return None
