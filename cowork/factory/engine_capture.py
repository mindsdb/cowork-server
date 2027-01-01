"""Keep unacknowledged state transitions when Code trims its visible timeline."""

import os
from collections.abc import Iterable, Iterator
from itertools import groupby
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from cowork.coding.contracts import (
    ANSWER_NEEDED,
    QUESTION_CANCELLED,
    STOPPING_TASK,
    YOUR_ANSWERS,
    ApprovalDecision,
    CodingEvent,
    EventType,
)
from cowork.factory.shell_commands import kept_command

_STATE_TITLES = {
    "Starting agent", "Agent started", "Task interrupted", "Task stopped", STOPPING_TASK,
    "Task did not start", "Task settings changed", ANSWER_NEEDED, QUESTION_CANCELLED, YOUR_ANSWERS, "You",
    "Coding agent failed", "Follow-up not delivered",
}
#: Where a finished command item keeps its shell text through compaction.
SHELL_COMMAND_FIELD = "factory_shell_command"

#: The fields of Code's observations that engine_event_map reads. "factory_wrap_up_attempt" marks the "Agent started" of
#: the turn Code ran on a Stop's wrap-up text, which the map opens with opened_by "wrap_up".
_ITEM_FIELDS = ("status", "type", "name", "tool", "exitCode", "trigger", "factory_terminal_status",
                "factory_initial_mode", "factory_initial_model", "factory_wrap_up_attempt", "willRetry",
                "factory_tray_send", "factory_tray_instruction", "factory_tray_reply")


def is_confirmed_steer(raw: CodingEvent) -> bool:
    return (raw.phase == "completed" and (raw.type, raw.title) in {
        (EventType.user_message, "Follow-up"), (EventType.command_result, "Follow-up delivered"),
    } and "factory_steer_turn_id" in raw.data)


#: The records the engine's ApprovalBroker writes when it closes an approval with no decision.
ENGINE_APPROVAL_CLOSES = frozenset({"Approval expired", "Approval withdrawn", "Approval failed"})


def is_stop_marker(raw: CodingEvent) -> bool:
    """Stop writes this before it cancels the turn's approval and question."""
    return raw.type == EventType.session and raw.title == STOPPING_TASK


def is_quit_marker(raw: CodingEvent) -> bool:
    """A quit writes this, with no engine status, before it cancels the turn's approval and question.

    The turn the engine itself ends as interrupted carries its status.
    """
    return raw.type == EventType.session and raw.title == "Task interrupted" and not raw.data.get("status")


class EngineAskData(BaseModel):
    """The fields of Code's approval and question records that open or close an engine ask.

    CodingService writes them through ``ApprovalRecordData`` and
    ``QuestionRecordData``, under the same aliases: strings, and an opening
    approval's ``commandOnly`` as a bool. The values stay open strings: a value this
    reader doesn't know still closes its ask, as ``approval_decision`` reads it.
    """

    approval_id: str | None = Field(default=None, alias="approvalId")
    question_id: str | None = Field(default=None, alias="questionId")
    kind: str | None = None
    status: str | None = None
    decision: str | None = None
    reviewer: str | None = None
    #: The folder the approval's command runs in.
    cwd: str | None = None
    #: Approving runs the card's command and nothing else (``runs_only_the_command``).
    command_only: bool = Field(default=False, alias="commandOnly")
    #: What Allow for this task keeps allowing: commands that start with these words (``PendingApproval``).
    session_rule: str | None = Field(default=None, alias="sessionRule")

    @property
    def approval_decision(self) -> ApprovalDecision | None:
        try:
            return None if self.decision is None else ApprovalDecision(self.decision)
        except ValueError:
            return None


_ASK_RECORD_TYPES = frozenset({EventType.approval, EventType.command_result, EventType.session, EventType.user_message})


def ask_data(raw: CodingEvent) -> EngineAskData | None:
    """The ask fields of an engine approval or question record, or of a marker that decides how one closes.

    None for any other record. The approval reviewer's own decisions open no
    ask, and neither does a record whose ask fields don't parse as ``EngineAskData``.
    """
    if raw.type not in _ASK_RECORD_TYPES or (
        raw.type == EventType.command_result and raw.title not in ENGINE_APPROVAL_CLOSES
    ):
        return None
    try:
        data = EngineAskData.model_validate(raw.data)
    except ValidationError:
        return None
    if data.reviewer == "auto_review":
        return None
    if raw.type in {EventType.approval, EventType.command_result}:
        return data if data.approval_id is not None else None
    return data if data.question_id is not None or is_stop_marker(raw) or is_quit_marker(raw) else None


def is_ask_opening(raw: CodingEvent) -> bool:
    """The record the engine writes when its approval or question starts to wait."""
    if ask_data(raw) is None or raw.phase != "pending":
        return False
    return raw.type == EventType.approval or (raw.type == EventType.session and raw.title == ANSWER_NEEDED)


def _compact(raw: CodingEvent) -> CodingEvent | None:
    title = raw.title if raw.title in _STATE_TITLES else ""
    if raw.title == "Queued instruction removed" and "factory_tray_instruction" in raw.data:
        title = raw.title
    if ask_data(raw) is not None:
        # The ask owner needs the original bounded, redacted Code event. It is
        # delivered in the cursor transaction and never copied into our events.
        return raw
    if is_confirmed_steer(raw):
        return raw.model_copy(update={"text": "", "data": {
            k: raw.data[k] for k in ("factory_steer_turn_id", "factory_steer_sent_at",
                                     "factory_tray_send", "factory_tray_instruction", "factory_tray_reply") if k in raw.data
        }})
    if raw.type == EventType.session and title == "Task settings changed":
        data = {k: raw.data[k] for k in ("before", "after") if k in raw.data}
    elif raw.type == EventType.child_work and raw.phase in {"started", "completed"}:
        data = {k: raw.data[k] for k in ("type", "tool", "status", "kind", "agentThreadId", "receiverThreadIds") if k in raw.data}
    elif (raw.seq == 1 or raw.type == EventType.error
          or (raw.type in {EventType.tool, EventType.command} and raw.phase in {"completed", "failed"})
          or (raw.type == EventType.session and (title or raw.turn_id or "status" in raw.data))
          or (raw.type == EventType.user_message and title == "You" and raw.phase == "completed")):
        data = {k: raw.data[k] for k in _ITEM_FIELDS if k in raw.data}
        # Code marks the "Agent started" of a /compact's turn. A command item's
        # own "command" is its shell text, so only a session event keeps it
        # there; a finished command keeps its text under its own key, hidden
        # before it reaches a trimmed log's segment when it carries a
        # credential, and the folder it ran in.
        if raw.type == EventType.session and raw.data.get("command") == "compact":
            data["command"] = "compact"
        elif raw.type == EventType.command:
            if isinstance(raw.data.get("command"), str):
                data[SHELL_COMMAND_FIELD] = kept_command(raw.data["command"])
            if isinstance(raw.data.get("cwd"), str):
                data["cwd"] = raw.data["cwd"]
    else:
        return None
    return raw.model_copy(update={"data": data, "text": "", "title": title})


def _watermark(raw: CodingEvent) -> CodingEvent:
    return CodingEvent.model_construct(seq=raw.seq, timestamp=raw.timestamp, type=EventType.usage)


def compact_ranges(raw_events: Iterable[CodingEvent]) -> Iterator[tuple[int, list[CodingEvent]]]:
    """A range certifies each sequence was seen, including its discarded text and telemetry."""
    # Consecutive observations share the same difference between their Code
    # sequence and their position. A missing line starts a new certified range.
    for _, contiguous in groupby(enumerate(raw_events), key=lambda item: item[1].seq - item[0]):
        observed = [event for _, event in contiguous]
        transitions = [saved for raw in observed if (saved := _compact(raw)) is not None]
        last = observed[-1]
        if not transitions or transitions[-1].seq != last.seq:
            transitions.append(_watermark(last))
        yield observed[0].seq, transitions


def retain_before_trim(directory: Path, removed: Iterable[CodingEvent]) -> None:
    # Publish before replacing events.jsonl. An interrupted compaction may leave
    # overlapping segments. The committed cursor makes their replay idempotent.
    for first, events in compact_ranges(removed):
        directory.mkdir(exist_ok=True)
        target = directory / f"{first:020d}-{events[-1].seq:020d}.jsonl"
        temp = target.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as output:
            for event in events:
                output.write(event.model_dump_json(exclude_defaults=True) + "\n")
        os.replace(temp, target)


def pending_segments(directory: Path) -> Iterator[tuple[int, int, Path]]:
    for path in sorted(directory.glob("*.jsonl")):
        first, last = path.stem.split("-")
        yield int(first), int(last), path
