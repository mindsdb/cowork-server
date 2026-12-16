"""A Claude Code dialog's own ask beside an older card of the same agent: the agent list's card for an earlier
wait, and the main thread's earlier plan, against a test-owned store and clock."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel, JsonValue

from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.claude_permission_asks import ClaudePermissions, HookWait
from cowork.factory.models import AskRow
from tests.factory.test_claude_agent_view import (  # noqa: F401
    CONVERSATION, START, asks, at, home, hook, launch, poll, stored,
)

PLAN = {"plan": "# Plan\n\n1. Split the parser."}
REVISED = {"plan": "# Plan\n\n1. Split the parser.\n2. Keep the cookie read."}
KEEP_PLANNING = {"decision": "send_back", "note": "Split it out."}


class PlanCall(BaseModel):
    """One ExitPlanMode call as Claude Code writes it in the transcript: the model's call and, once its dialog
    settled, the decision that won and the result."""

    tool_use_id: str
    #: The plan the transcript's call holds, which can still be an earlier plan's text after a revision.
    plan: str
    called: datetime
    settled: datetime | None = None
    #: Who settled the dialog: the hook's allow or deny, or the person's Yes or rejection in the Terminal.
    settled_by: Literal["hook_allow", "hook_deny", "user_accept", "user_reject"] | None = None


def _stamp(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


def _lines(call: PlanCall) -> list[dict[str, JsonValue]]:
    lines: list[dict[str, JsonValue]] = [
        {"type": "assistant", "timestamp": _stamp(call.called), "sessionId": CONVERSATION, "message": {
            "role": "assistant", "content": [
                {"type": "tool_use", "id": call.tool_use_id, "name": "ExitPlanMode", "input": {"plan": call.plan}},
            ],
        }},
    ]
    if call.settled is None:
        return lines
    if call.settled_by == "user_reject":
        decision = {"decision": "reject", "source": "user_reject"}
    elif call.settled_by == "user_accept":
        # The Terminal's Yes, as Claude Code 2.1.337 records it for a Bash prompt, with no hook decision beside it.
        decision = {"decision": "accept", "source": "user_temporary"}
    else:
        allowed = call.settled_by == "hook_allow"
        lines.append({"type": "attachment", "timestamp": _stamp(call.settled), "sessionId": CONVERSATION, "attachment": {
            "type": "hook_permission_decision", "decision": "allow" if allowed else "deny",
            "toolUseID": call.tool_use_id, "hookEvent": "PermissionRequest",
        }})
        decision = {"decision": "accept" if allowed else "reject", "source": "hook"}
    lines.append({"type": "user", "timestamp": _stamp(call.settled), "sessionId": CONVERSATION, "promptId": "p1",
                  "permissionDecision": decision, "message": {"role": "user", "content": [
                      {"type": "tool_result", "tool_use_id": call.tool_use_id, "content": "done",
                       "is_error": call.settled_by not in ("hook_allow", "user_accept")},
                  ]}})
    return lines


def _write_transcript(path: Path, calls: list[PlanCall]) -> None:
    path.write_text("".join(json.dumps(line) + "\n" for call in calls for line in _lines(call)), encoding="utf-8")


def _transcript_path(tmp_path: Path, conversation: str = CONVERSATION) -> Path:
    """Where Claude Code keeps the conversation: ``<config>/projects/<folder>/<session id>.jsonl``."""
    path = tmp_path / "claude" / "projects" / "-test-project" / f"{conversation}.jsonl"
    path.parent.mkdir(parents=True)
    return path


def _after(moment: datetime, seconds: float) -> float:
    """The test clock's reading ``seconds`` after ``moment``, such as an answer's real ``sent_at``."""
    return (moment - START).total_seconds() + seconds


class _Coordinator:
    """The coordinator's Bash prompt, which opens no ask of its own, so the agent list's card shows it. The
    Terminal answers it at 11, and the coordinator calls ExitPlanMode before the list's next poll."""

    def __init__(self, home, tmp_path: Path) -> None:
        self.home = home
        self.transcript = _transcript_path(tmp_path)
        self.permissions = ClaudePermissions(home.db_uri)
        self.seq = launch(home, flow_agent="coordinator")
        self.hook(1, "SessionStart", source="startup")
        self.hook(2, "UserPromptSubmit", prompt="Plan the next step", prompt_id="p1")
        assert self.hook(3, "PermissionRequest", prompt_id="p1", tool_name="Bash", tool_input={"command": "make test"}) is None
        assert asks(home) == []
        poll(home, self.seq, 5, "waiting", "permission prompt")
        poll(home, self.seq, 10, "waiting", "permission prompt")
        self.card, = asks(home)
        assert (self.card.source, self.card.kind, self.card.answerable_in) == ("agent_view", "permission", ["tab"])
        self.hook(12, "PostToolUse", prompt_id="p1", tool_name="Bash", tool_use_id="toolu_bash",
                  tool_input={"command": "make test"}, tool_response={"stdout": ""})
        # The plan's shim started at 12.9, after the list's card opened at 10.
        wait = self.hook(13, "PermissionRequest", prompt_id="p1", tool_name="ExitPlanMode", tool_input=PLAN,
                         started_at=at(12.9).isoformat())
        assert wait is not None
        self.wait = wait

    def hook(self, seconds: float, kind: str, **fields) -> HookWait | None:
        return hook(self.home, self.seq, seconds, kind, permissions=self.permissions, flow_agent="coordinator",
                    transcript_path=str(self.transcript), **fields)

    def plan(self) -> AskRow:
        plan, = [row for row in asks(self.home) if row.kind == "plan_review"]
        return plan


@pytest.fixture
def coordinator(home, tmp_path) -> _Coordinator:
    return _Coordinator(home, tmp_path)


def test_the_coordinators_plan_opens_its_own_ask_beside_the_lists_card_for_its_earlier_prompt(home, coordinator):
    stale, plan = asks(home)
    assert (stale.ask_id, stale.state, stale.answered_in, stale.answered_at, stale.waited_seconds) == (
        coordinator.card.ask_id, "answered_in_tab", "tab", at(12.9), 2.9,
    )
    assert (plan.source, plan.kind, plan.state, plan.opened_at, plan.answerable_in) == (
        "hook", "plan_review", "open", at(13), ["inbox", "tab"],
    )
    assert plan.ask_id != stale.ask_id
    assert get_ask_broker(db_uri=home.db_uri).holding(ask_id=plan.ask_id)
    closes = [(source, data["ask_id"]) for kind, source, data in stored(home) if kind == "ask.answered"]
    assert closes == [("hook", stale.ask_id)]


def test_keep_planning_from_the_inbox_settles_the_coordinators_plan_as_answered_there(home, coordinator):
    plan = coordinator.plan()
    sent = get_ask_broker(db_uri=home.db_uri).answer(ask_id=plan.ask_id, body=KEEP_PLANNING).sent_at
    decided = coordinator.wait.response.result(timeout=1)
    assert decided is not None
    assert decided.body()["hookSpecificOutput"]["decision"] == {"behavior": "deny", "message": "Split it out."}
    # Claude Code applies the hook's deny: the model's call came before the hook, and its result after the answer.
    _write_transcript(coordinator.transcript, [PlanCall(
        tool_use_id="toolu_plan", plan=PLAN["plan"], called=at(12.8), settled=sent + timedelta(seconds=1),
        settled_by="hook_deny",
    )])
    coordinator.hook(_after(sent, 2), "Stop", prompt_id="p1", last_assistant_message="Replanning")
    settled = coordinator.plan()
    assert (settled.state, settled.answered_in, settled.decision, settled.answered_at) == (
        "answered", "inbox", "send_back", sent,
    )
    # The wait counts from the plan's own opening, not the list's card's.
    assert settled.waited_seconds == (sent - at(13)).total_seconds()
    assert not [kind for kind, _, _ in stored(home) if kind == "ask.withdrawn"]


def test_a_poll_that_reads_another_wait_leaves_the_coordinators_plan_held(home, coordinator):
    plan = coordinator.plan()
    poll(home, coordinator.seq, 15, "waiting", "plan approval")
    poll(home, coordinator.seq, 20, "waiting", "plan approval")
    held = coordinator.plan()
    assert (held.ask_id, held.state, held.answerable_in, held.sent_at) == (plan.ask_id, "open", ["inbox", "tab"], None)
    assert get_ask_broker(db_uri=home.db_uri).holding(ask_id=plan.ask_id)
    assert not coordinator.wait.response.done()
    # The Inbox answer still reaches the waiting prompt.
    get_ask_broker(db_uri=home.db_uri).answer(ask_id=plan.ask_id, body={"decision": "plan_accepted"})
    decided = coordinator.wait.response.result(timeout=1)
    assert decided is not None and decided.hook_specific_output.decision.behavior == "allow"


def test_a_revised_plan_after_the_terminals_tell_claude_what_to_change_closes_the_earlier_plan(home, tmp_path):
    """Claude Code 2.1.337 (recording Q3): the person picks "Tell Claude what to change" in the Terminal's plan
    dialog and types what to change. No hook reports it, and the held hook stays open. The model writes its plan
    file and sends the revised plan's ExitPlanMode PermissionRequest in the same turn, 2.15 s after the Enter. The
    earlier plan closes as answered in the Terminal, and the Inbox answers the revised one."""
    transcript = _transcript_path(tmp_path)
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)

    def send(seconds: float, kind: str, **fields) -> HookWait | None:
        return hook(home, seq, seconds, kind, permissions=permissions, transcript_path=str(transcript), **fields)

    broker = get_ask_broker(db_uri=home.db_uri)
    send(0, "SessionStart", source="startup")
    send(0.094, "UserPromptSubmit", prompt="Plan the ticket", prompt_id="p1", permission_mode="plan")
    first = send(4.333, "PermissionRequest", prompt_id="p1", tool_name="ExitPlanMode", tool_input=PLAN,
                 permission_mode="plan", started_at=at(4.33).isoformat())
    assert first is not None
    # Claude Code's reminder of the dialog on screen changes nothing.
    send(10.322, "Notification", prompt_id="p1", notification_type="permission_prompt",
         message="Claude Code needs your approval for the plan")
    # The Enter at 17.775 sends no hook. Only the transcript records the rejection.
    rejected = PlanCall(tool_use_id="toolu_plan_1", plan=PLAN["plan"], called=at(4.269), settled=at(17.774),
                        settled_by="user_reject")
    _write_transcript(transcript, [rejected])
    send(19.839, "PostToolUse", prompt_id="p1", tool_name="Write", tool_use_id="toolu_plan_file",
         tool_input={"file_path": "/plans/plan.md", "content": REVISED["plan"]}, tool_response={"success": True},
         permission_mode="plan")
    earlier, = asks(home)
    assert (earlier.state, earlier.sent_at) == ("open", None)
    assert broker.holding(ask_id=earlier.ask_id) and not first.response.done()

    revised = send(19.925, "PermissionRequest", prompt_id="p1", tool_name="ExitPlanMode", tool_input=REVISED,
                   permission_mode="plan", started_at=at(19.92).isoformat())
    assert revised is not None
    earlier, latest = asks(home)
    assert (earlier.state, earlier.answered_in, earlier.answered_at, earlier.decision) == (
        "answered_in_tab", "tab", at(19.92), None,
    )
    assert (latest.state, latest.plan, latest.answerable_in) == ("open", REVISED["plan"], ["inbox", "tab"])
    # The earlier plan's hook gets no decision, and its hold is gone.
    assert first.response.result(timeout=1) is None
    assert not broker.holding(ask_id=earlier.ask_id)

    # No older ask holds the revised plan's answer.
    sent = broker.answer(ask_id=latest.ask_id, body={"decision": "plan_accepted"}).sent_at
    assert sent is not None
    decided = revised.response.result(timeout=1)
    assert decided is not None
    assert decided.body()["hookSpecificOutput"]["decision"] == {
        "behavior": "allow", "updatedInput": REVISED,
        "updatedPermissions": [{"type": "setMode", "mode": "default", "destination": "session"}],
    }
    # The transcript's second call can still hold the first plan's text, so only its order places it.
    _write_transcript(transcript, [rejected, PlanCall(
        tool_use_id="toolu_plan_2", plan=PLAN["plan"], called=at(19.876), settled=sent + timedelta(milliseconds=50),
        settled_by="hook_allow",
    )])
    send(_after(sent, 0.068), "PostToolUse", prompt_id="p1", tool_name="ExitPlanMode", tool_use_id="toolu_plan_2",
         tool_input=REVISED, tool_response={"plan": REVISED["plan"]}, permission_mode="default")
    send(_after(sent, 4.2), "Stop", prompt_id="p1", last_assistant_message="Done", permission_mode="default")
    earlier, latest = asks(home)
    assert (earlier.state, earlier.answered_in) == ("answered_in_tab", "tab")
    assert (latest.state, latest.answered_in, latest.decision, latest.answered_at) == (
        "answered", "inbox", "plan_accepted", sent,
    )
    closes = [(source, data["ask_id"], data["answered_in"]) for kind, source, data in stored(home)
              if kind == "ask.answered"]
    assert closes == [("hook", earlier.ask_id, "tab"), ("hook", latest.ask_id, "inbox")]
    assert not [kind for kind, _, _ in stored(home) if kind == "ask.withdrawn"]


def _held_plan(home) -> tuple[int, ClaudePermissions, HookWait]:
    """A writer in plan mode whose plan's PermissionRequest the sidecar holds."""
    seq = launch(home)
    permissions = ClaudePermissions(home.db_uri)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Plan the ticket", prompt_id="p1", permission_mode="plan")
    first = hook(home, seq, 3, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name="ExitPlanMode",
                 tool_input=PLAN, permission_mode="plan")
    assert first is not None
    return seq, permissions, first


@pytest.mark.parametrize("record", ["pending", "applied"])
def test_a_plan_whose_keep_planning_was_sent_settles_on_claude_codes_record_when_a_revised_plan_opens(
    home, tmp_path, record,
):
    """Claude Code's record of the earlier plan's deny decides how it closes: it stays open while the result isn't
    written, and closes as answered in the Inbox once it is, never as answered in the Terminal."""
    transcript = _transcript_path(tmp_path)
    seq, permissions, _ = _held_plan(home)
    earlier, = asks(home)
    sent_at = get_ask_broker(db_uri=home.db_uri).answer(ask_id=earlier.ask_id, body=KEEP_PLANNING).sent_at
    _write_transcript(transcript, [PlanCall(
        tool_use_id="toolu_plan", plan=PLAN["plan"], called=at(2.8),
        settled=sent_at + timedelta(seconds=1) if record == "applied" else None,
        settled_by="hook_deny" if record == "applied" else None,
    )])
    hook(home, seq, _after(sent_at, 2), "PermissionRequest", permissions=permissions, prompt_id="p1",
         tool_name="ExitPlanMode", tool_input=REVISED, permission_mode="plan", transcript_path=str(transcript))
    sent, latest = asks(home)
    assert (sent.ask_id, sent.decision, sent.sent_at) == (earlier.ask_id, "send_back", sent_at)
    if record == "pending":
        assert sent.state == "open"
    else:
        assert (sent.state, sent.answered_in, sent.answered_at) == ("answered", "inbox", sent_at)
    assert (latest.state, latest.answerable_in) == ("open", ["inbox", "tab"])
    assert not [data for kind, _, data in stored(home) if kind == "ask.answered" and data["answered_in"] == "tab"]


def test_a_subagents_plan_leaves_the_main_threads_plan_open(home):
    seq, permissions, first = _held_plan(home)
    hook(home, seq, 30, "PermissionRequest", permissions=permissions, prompt_id="p1", tool_name="ExitPlanMode",
         tool_input=REVISED, permission_mode="plan", agent_id="subagent-1", agent_type="Plan")
    main, subagent = asks(home)
    assert (main.state, main.answerable_in) == ("open", ["inbox", "tab"])
    assert (subagent.state, subagent.answerable_in) == ("open", ["tab"])
    broker = get_ask_broker(db_uri=home.db_uri)
    assert broker.holding(ask_id=main.ask_id) and not first.response.done()
    broker.answer(ask_id=main.ask_id, body={"decision": "plan_accepted"})
    decided = first.response.result(timeout=1)
    assert decided is not None and decided.hook_specific_output.decision.updated_input == PLAN
