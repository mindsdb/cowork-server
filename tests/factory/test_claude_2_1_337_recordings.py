"""Claude Code 2.1.337's own recorded hooks and transcripts, replayed through the hook adapter and the ask broker.

Each fixture in ``fixtures/claude_2_1_337`` is one interactive session whose PermissionRequest hook answered with
the decision the line records: ``<run>.jsonl`` holds each hook's input in order, with its time from the session's
start, and ``<run>_transcript.jsonl`` the transcript lines of its tool calls. The run's folder, home and scratch
folder are scrubbed to ``/probe/...``. The transcripts drop each line's per-request and per-session ids: API request
and message ids, the classifier's request id, and keys such as ``slug``.

The replay answers each held ask in the Inbox with the body that gives the recorded decision, then checks that the
sidecar's hook answer is exactly the decision Claude Code took, and that the transcript Claude Code then wrote
settles the ask as answered in the Inbox. An ask the sidecar leaves to the Terminal gets no answer, and neither does
a request the recording's hook held and never answered. A person answers a moment after the dialog opens, so every
hook and transcript line after an answer moves later by the time the answer took.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, JsonValue
from sqlmodel import select

from cowork import capability_tokens
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask
from cowork.factory.claude_permission_choices import DENY_NOTE
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryHostedTab, FactoryInterventionRecordRow
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.claude_hook_driver import hook_asks, launch, stored_ask_text

FIXTURES = Path(__file__).parent / "fixtures" / "claude_2_1_337"
SESSION = "recorded-session"
TYPED = "Thursday at 3pm, after standup."


class HookLife(BaseModel):
    """One step a holding hook process logged, at its time from the session's start."""

    model_config = ConfigDict(frozen=True, extra="allow")

    t: float
    phase: str


class RecordedHook(BaseModel):
    """One line of ``<run>.jsonl``: a hook's input, its time from the session's start, and what the probe's hook
    printed for a PermissionRequest or a PostToolUse."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event: str
    t: float
    body: dict[str, JsonValue]
    #: The PermissionRequest's printed decision, or None when the hook held it and printed nothing.
    decision: dict[str, JsonValue] | None = None
    #: The JSON a PostToolUse's hook printed to stop Claude Code, which the transcript's ``hook_stopped_continuation``
    #: attachment echoes.
    stop: dict[str, JsonValue] | None = None
    #: Set on a line whose body the probe's hook did not log whole: what the body was rebuilt from.
    rebuilt_from: str | None = None
    #: When a hook that held its answer printed it.
    t_decided: float | None = None
    hook_seen: list[HookLife] = []


@pytest.fixture
def home(factory_home, monkeypatch):
    monkeypatch.setattr(capability_tokens, "_records", {})
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


def _stamp(at: datetime) -> str:
    return at.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def _body(tool: str, decision: dict, tool_input: dict) -> dict:
    """The Inbox answer that gives the recorded decision."""
    if tool == "AskUserQuestion":
        answers = decision["updatedInput"]["answers"]
        items = []
        for index, question in enumerate(tool_input["questions"]):
            value = answers[question["question"]]
            labels = [option["label"] for option in question["options"]]
            picked = value.split(", ") if question.get("multiSelect") else [value]
            items.append({"index": index, "values": picked} if set(picked) <= set(labels) else {"index": index, "text": value})
        return {"answers": items}
    if tool == "ExitPlanMode":
        return {"decision": "plan_accepted"} if decision["behavior"] == "allow" else {
            "decision": "send_back", "note": decision["message"]}
    if decision["behavior"] == "deny" and str(decision.get("message", "")).startswith(DENY_NOTE):
        return {"decision": "deny", "note": str(decision["message"]).removeprefix(DENY_NOTE)}
    return {"decision": "allow_once" if decision["behavior"] == "allow" else "deny"}


def recorded(run: str, folder: Path = FIXTURES) -> list[RecordedHook]:
    return [RecordedHook.model_validate_json(line) for line in (folder / f"{run}.jsonl").read_text().splitlines()]


class Replay:
    def __init__(self, home, tmp_path: Path, run: str, *, flow_agent: FlowAgent = "build",
                 start_permission_mode: str | None = None, folder: Path = FIXTURES, version: str = "2.1.337"):
        self.home = home
        self.hooks = recorded(run, folder)
        self.lines = [json.loads(line) for line in (folder / f"{run}_transcript.jsonl").read_text().splitlines()]
        conversation = self.hooks[0].body["session_id"]
        self.transcript = tmp_path / "projects" / "-probe-work" / f"{conversation}.jsonl"
        self.transcript.parent.mkdir(parents=True)
        # The session's start on the transcript's clock: a kept tool call's line and its PreToolUse share a time.
        uses = {part["id"]: _parse(line["timestamp"]) for line in self.lines if line["type"] == "assistant"
                for part in line["message"]["content"] if part.get("type") == "tool_use"}
        first = next(hook for hook in self.hooks if hook.event == "PreToolUse" and hook.body["tool_use_id"] in uses)
        self.zero = uses[first.body["tool_use_id"]] - timedelta(seconds=first.t)
        self.start = datetime.now(UTC) - timedelta(minutes=10)
        self.delays: list[tuple[float, timedelta]] = [(0.0, timedelta())]
        self.agent = launch(db_uri=home.db_uri, session_id=SESSION, at=self.start, flow_agent=flow_agent,
                            work_item_id="item", harness_version=version, name=f"{flow_agent}-12")
        # The tab desktop main's spawn registers, with no permission flag, so the agent starts in the user's mode.
        self.agent.spawn(cwd="/probe/work")
        if start_permission_mode is not None:
            # The mode the tab's agent started in before the recorded session, which the session's first hook keeps.
            with write_transaction(db_uri=home.db_uri) as session:
                session.get(FactoryHostedTab, SESSION).start_permission_mode = start_permission_mode

    def _delay(self, seconds: float) -> timedelta:
        return max(delay for since, delay in self.delays if since <= seconds)

    def answered(self, *, at: float, sent_at: datetime) -> None:
        """The person answered at ``sent_at`` the hook the recording answered ``at`` seconds in, so what Claude Code
        did after the recorded answer comes after this one."""
        self.delays.append((at, sent_at - (self.start + timedelta(seconds=at)) + timedelta(milliseconds=5)))

    def _at(self, seconds: float) -> datetime:
        return self.start + timedelta(seconds=seconds) + self._delay(seconds)

    def _write_transcript(self, until: float) -> None:
        written = []
        seconds = 0.0
        for line in self.lines:
            # A metadata line such as ``permission-mode`` has no time, and Claude Code writes it in its place.
            if "timestamp" in line:
                seconds = (_parse(line["timestamp"]) - self.zero).total_seconds()
            if seconds > until:
                break
            written.append({**line, "timestamp": _stamp(self._at(seconds))} if "timestamp" in line else line)
        self.transcript.write_text("".join(json.dumps(line) + "\n" for line in written), encoding="utf-8")

    def run(self) -> list[tuple[dict, dict]]:
        """Each answered hook's recorded decision beside the sidecar's answer."""
        broker = get_ask_broker(db_uri=self.home.db_uri)
        pairs = []
        for hook in self.hooks:
            if hook.event == "PreToolUse":
                # Cowork's launch registers no PreToolUse hook, so the sidecar never receives one.
                continue
            self._write_transcript(hook.t)
            wait = self.agent.send(received_at=self._at(hook.t),
                                   fields={**hook.body, "transcript_path": str(self.transcript)})
            if hook.event != "PermissionRequest" or wait is None or hook.decision is None:
                continue
            sent = broker.answer(ask_id=wait.ask_id,
                                 body=_body(hook.body["tool_name"], hook.decision, hook.body["tool_input"]))
            self.answered(at=hook.t, sent_at=sent.sent_at)
            decided = wait.response.result(timeout=1)
            assert decided is not None
            pairs.append((hook.decision, decided.body()["hookSpecificOutput"]["decision"]))
        return pairs


def asks(home) -> list[Ask]:
    return hook_asks(db_uri=home.db_uri)


@pytest.mark.parametrize(("run", "closed"), [
    ("A", [("question", "Green", None)]),
    ("B", [("question", "Apple, Cherry", None)]),
    ("C3", [("question", None, len(TYPED))]),
    ("E", [("plan_review", "plan_accepted", None), ("permission", "allow_once", None)]),
    ("H", [("plan_review", "send_back", len("Keep planning: also add a README line")),
           ("plan_review", "plan_accepted", None), ("permission", "allow_once", None),
           ("permission", "allow_once", None)]),
    # A 60-step plan of 13,010 characters.
    ("O", [("plan_review", "plan_accepted", None)]),
    # Plan mode from the user's settings, with no flag: the first prompt's hook carries the mode.
    ("P", [("plan_review", "plan_accepted", None), ("permission", "allow_once", None)]),
])
def test_each_recorded_answer_is_the_one_claude_code_took_and_settles_as_answered(home, tmp_path, run, closed):
    pairs = Replay(home, tmp_path, run).run()
    assert [sent for sent, _ in pairs] == [answered for _, answered in pairs]
    settled = asks(home)
    assert [(ask.kind, ask.decision, ask.answer_chars) for ask in settled] == closed
    assert [(ask.state, ask.answered_in) for ask in settled] == [("answered", "inbox")] * len(closed)
    assert TYPED not in stored_ask_text(db_uri=home.db_uri)
    assert "also add a README line" not in stored_ask_text(db_uri=home.db_uri)
    with read_transaction(db_uri=home.db_uri) as session:
        # Every run started in plan mode but A, B and C3's, which started in default.
        assert session.get(FactoryHostedTab, SESSION).start_permission_mode == ("default" if run in ("A", "B", "C3") else "plan")


def test_an_inbox_answer_to_a_plan_writes_one_answer_intervention_with_its_wait(home, tmp_path):
    Replay(home, tmp_path, "E").run()
    plan, permission = asks(home)
    with read_transaction(db_uri=home.db_uri) as session:
        rows = session.exec(select(FactoryInterventionRecordRow).where(
            FactoryInterventionRecordRow.session_id == SESSION).order_by(FactoryInterventionRecordRow.id)).all()
    assert [(row.kind, row.actor, row.ask_id) for row in rows] == [
        ("answer", "user", plan.ask_id), ("approval", "user", permission.ask_id)]
    assert rows[0].waited_seconds is not None and rows[0].waited_seconds >= 0


def test_approve_plan_returns_a_writer_that_started_in_accept_edits_to_it_and_claude_code_takes_it(home, tmp_path):
    """F: Claude Code applies a hook's ``setMode acceptEdits`` before its next hook. Build started in acceptEdits and
    now plans, so Approve plan sends that mode, and the plan's Write then runs with no PermissionRequest."""
    replay = Replay(home, tmp_path, "F", start_permission_mode="acceptEdits")
    pairs = replay.run()
    assert [sent for sent, _ in pairs] == [answered for _, answered in pairs]
    (sent, _), = pairs
    assert sent["updatedPermissions"] == [{"type": "setMode", "mode": "acceptEdits", "destination": "session"}]
    # The plan's request is the run's only one, and every later hook but SessionEnd, which carries no mode, reports
    # acceptEdits.
    request, = [hook for hook in replay.hooks if hook.event == "PermissionRequest"]
    after = [hook for hook in replay.hooks if hook.t > request.t and hook.event != "SessionEnd"]
    assert {hook.body["permission_mode"] for hook in after} == {"acceptEdits"}
    plan, = asks(home)
    assert (plan.kind, plan.decision, plan.state, plan.answered_in) == (
        "plan_review", "plan_accepted", "answered", "inbox")
    with read_transaction(db_uri=home.db_uri) as session:
        assert session.get(FactoryHostedTab, SESSION).permission_mode == "acceptEdits"


@pytest.mark.parametrize(("run", "closed"), [
    # The plan sent back with words the agent reads as a go, so it calls library_write and step_done in plan mode.
    # The probe's ``text`` and ``summary`` are inputs the card can't show, so they go to the Terminal as any such
    # tool does.
    ("I1", [("ExitPlanMode", ["inbox", "tab"], "answered", "inbox", "send_back"),
            ("mcp__probe__library_write", ["inbox", "tab"], "answered", "inbox", "allow_once"),
            ("mcp__probe__step_done", ["inbox", "tab"], "answered", "inbox", "allow_once")]),
    # Approve plan sets default, where the allow rule covers both tools again and neither asks.
    ("I2", [("ExitPlanMode", ["inbox", "tab"], "answered", "inbox", "plan_accepted")]),
])
def test_start_works_own_tools_in_plan_mode_are_not_marked_for_the_terminal(home, tmp_path, run, closed):
    """I1 and I2, Start work in plan mode: Claude Code asks for Cowork's own MCP tools that write, such as
    ``library_write`` and ``step_done``, with no suggestion list at all. Only a tool its server marks
    ``requiresUserInteraction`` offers an empty list, so no ask says Claude Code still asks in its Terminal. Each card
    shows the tool's every argument, so the Inbox answers it."""
    replay = Replay(home, tmp_path, run, flow_agent="start_work")
    pairs = replay.run()
    assert [sent for sent, _ in pairs] == [answered for _, answered in pairs]
    requests = [hook for hook in replay.hooks if hook.event == "PermissionRequest"]
    assert [hook.body["tool_name"] for hook in requests] == [summary for summary, *_ in closed]
    assert all("permission_suggestions" not in hook.body for hook in requests)
    settled = asks(home)
    assert [(ask.summary, ask.answerable_in, ask.state, ask.answered_in, ask.decision) for ask in settled] == closed
    assert [ask.terminal_reason for ask in settled] == [None] * len(closed)
    assert "Save it with library_write" not in stored_ask_text(db_uri=home.db_uri)


def test_a_plan_rejected_in_the_terminal_with_words_closes_when_the_revised_plan_asks(home, tmp_path):
    """Q3: the hook holds the first ExitPlanMode while the person picks "Tell Claude what to change" in the Terminal
    and types the change. Claude Code fires no hook for it and leaves the held hook running. The model sends the
    revised plan's ExitPlanMode in the same turn, which the Inbox approves, and then a Write."""
    replay = Replay(home, tmp_path, "Q3")
    held, revised = [hook for hook in replay.hooks
                     if hook.event == "PermissionRequest" and hook.body["tool_name"] == "ExitPlanMode"]
    # The recording's hook held the first request and printed nothing, so the replay answers it nowhere.
    assert held.decision is None and "hold_start" in [life.phase for life in held.hook_seen]
    assert revised.decision is not None
    pairs = replay.run()
    assert [sent for sent, _ in pairs] == [answered for _, answered in pairs]
    assert [answered.get("updatedPermissions") for _, answered in pairs] == [
        [{"type": "setMode", "mode": "default", "destination": "session"}], None]
    first, second, write = asks(home)
    # The first plan's ask, which nobody answered from the Inbox, closes as answered in the tab with nothing sent once
    # the same conversation's main thread asks for its next plan.
    assert (first.kind, first.state, first.answered_in, first.sent_at, first.decision) == (
        "plan_review", "answered_in_tab", "tab", None, None)
    assert (second.kind, second.state, second.answered_in, second.decision) == (
        "plan_review", "answered", "inbox", "plan_accepted")
    assert (write.kind, write.state, write.answered_in, write.decision) == (
        "permission", "answered", "inbox", "allow_once")
    assert "Name the file greeting.txt instead." not in stored_ask_text(db_uri=home.db_uri)


def test_an_mcp_tool_marked_for_the_terminal_gets_no_inbox_answer(home, tmp_path):
    """M3: a fixture server's unmarked ``confirm_plain`` offers a rule, and its ``requiresUserInteraction`` sibling
    ``confirm_deploy`` offers none, whose prompt no hook allow closes. Its card says Claude Code still asks in its
    Terminal. The card shows ``confirm_plain``'s every argument, ``target`` included, so the Inbox answers it."""
    assert Replay(home, tmp_path, "M3").run() == [({"behavior": "allow"}, {"behavior": "allow"})]
    assert [(ask.summary, ask.answerable_in, ask.terminal_reason) for ask in asks(home)] == [
        ("mcp__fixture__confirm_plain", ["inbox", "tab"], None), ("mcp__fixture__confirm_deploy", ["tab"], "still_asks"),
    ]
