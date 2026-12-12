"""Claude Code 2.1.337's own recorded hooks and transcripts, replayed through the hook adapter and the ask broker.

Each fixture in ``fixtures/claude_2_1_337`` is one interactive session whose PermissionRequest hook answered with
the decision the line records: ``<run>.jsonl`` holds each hook's input in order, with its time from the session's
start, and ``<run>_transcript.jsonl`` the transcript lines of its tool calls. The run's folder, home and scratch
folder are scrubbed to ``/probe/...``, and API request ids are dropped.

The replay answers each held ask in the Inbox with the body that gives the recorded decision, then checks that the
sidecar's hook answer is exactly the decision Claude Code took, and that the transcript Claude Code then wrote
settles the ask as answered in the Inbox. An ask the sidecar leaves to the Terminal gets no answer. A person
answers a moment after the dialog opens, so every hook and transcript line after an answer moves later by the
time the answer took. The transcripts also drop each line's per-request and per-session ids, such as ``slug``.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlmodel import select

from cowork import capability_tokens
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import events
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, ask_from_row
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.event_stream import append_event
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab, FactoryInterventionRecordRow
from cowork.factory.records import launch_pick
from cowork.factory.write_path import read_transaction, write_transaction

FIXTURES = Path(__file__).parent / "fixtures" / "claude_2_1_337"
SESSION = "recorded-session"
TYPED = "Thursday at 3pm, after standup."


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
    return {"decision": "allow_once" if decision["behavior"] == "allow" else "deny"}


class Replay:
    def __init__(self, home, tmp_path: Path, run: str):
        self.home = home
        self.hooks = [json.loads(line) for line in (FIXTURES / f"{run}.jsonl").read_text().splitlines()]
        self.lines = [json.loads(line) for line in (FIXTURES / f"{run}_transcript.jsonl").read_text().splitlines()]
        conversation = self.hooks[0]["body"]["session_id"]
        self.transcript = tmp_path / "projects" / "-probe-work" / f"{conversation}.jsonl"
        self.transcript.parent.mkdir(parents=True)
        # The session's start on the transcript's clock: a kept tool call's line and its PreToolUse share a time.
        uses = {part["id"]: _parse(line["timestamp"]) for line in self.lines if line["type"] == "assistant"
                for part in line["message"]["content"] if part.get("type") == "tool_use"}
        first = next(hook for hook in self.hooks if hook["event"] == "PreToolUse" and hook["body"]["tool_use_id"] in uses)
        self.zero = uses[first["body"]["tool_use_id"]] - timedelta(seconds=first["t"])
        self.start = datetime.now(UTC) - timedelta(minutes=10)
        self.delays: list[tuple[float, timedelta]] = [(0.0, timedelta())]
        self.permissions = ClaudePermissions(home.db_uri)
        pick = events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
        self.seq = append_event(db_uri=home.db_uri, event=events.SessionLaunching(
            user_id="owner", project_id="project", session_id=SESSION, work_item_id="item", harness="claude_code",
            source="launcher", at=self.start, data=events.SessionLaunchingData(
                name="build-12", mode="manual", flow_agent="build", launch_mode="own_login",
                harness_version="2.1.337", launch=launch_pick(launched=pick), started_by="user",
            ),
        )).row.seq
        # The tab desktop main's spawn registers, with no permission flag, so the agent starts in the user's mode.
        with write_transaction(db_uri=home.db_uri) as session:
            session.add(FactoryHostedTab(
                tab_id=SESSION, launch_seq=self.seq, user_id="owner", project_id="project", harness="claude_code",
                name="build-12", flow_agent="build", work_item_id="item", cwd="/probe/work", extra_dirs=[],
                launch_mode="own_login", ultracode=False, state="running", opened_at=self.start, tab_open=True,
            ))

    def _delay(self, seconds: float) -> timedelta:
        return max(delay for since, delay in self.delays if since <= seconds)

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
        """Each held hook's recorded decision beside the sidecar's answer."""
        broker = get_ask_broker(db_uri=self.home.db_uri)
        capability = CapabilityRecord(purpose="hooks", session_id=SESSION, scope=SessionScope(
            db_uri=self.home.db_uri, user_id="owner", project_id="project", work_item_id="item",
            harness="claude_code", flow_agent="build", launch_mode="own_login", launch_seq=self.seq,
        ))
        pairs = []
        for hook in self.hooks:
            if hook["event"] == "PreToolUse":
                # Cowork's launch registers no PreToolUse hook, so the sidecar never receives one.
                continue
            body = {**hook["body"], "transcript_path": str(self.transcript)}
            self._write_transcript(hook["t"])
            _, wait = store_hook_with_permissions(ReceivedHook(
                capability=capability, received_at=self._at(hook["t"]), payload=HOOK_INPUT.validate_python(body),
            ), permissions=self.permissions)
            if hook["event"] != "PermissionRequest" or wait is None:
                continue
            ask, = [ask for ask in asks(self.home) if ask.state == "open"]
            sent = broker.answer(ask_id=ask.ask_id, body=_body(body["tool_name"], hook["decision"], body["tool_input"]))
            # The person answered now, so what Claude Code did next comes after the answer.
            self.delays.append((hook["t"], sent.sent_at - (self.start + timedelta(seconds=hook["t"])) + timedelta(milliseconds=5)))
            pairs.append((hook["decision"], wait.response.result(timeout=1)["hookSpecificOutput"]["decision"]))
        return pairs


def asks(home) -> list[Ask]:
    with read_transaction(db_uri=home.db_uri) as session:
        rows = session.exec(select(AskRow).where(AskRow.source == "hook").order_by(AskRow.opened_seq)).all()
        return [ask_from_row(row=row) for row in rows]


def stored_ask_text(home) -> str:
    with read_transaction(db_uri=home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow.data).where(FactoryEventRow.kind.startswith("ask."))).all()
        hooks = session.exec(select(AskRow.hook_match)).all()
    return json.dumps([rows, hooks])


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
    assert TYPED not in stored_ask_text(home)
    assert "also add a README line" not in stored_ask_text(home)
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


def test_an_mcp_tool_marked_for_the_terminal_gets_no_inbox_answer(home, tmp_path):
    """M3: a fixture server's unmarked ``confirm_plain`` offers a rule, and its ``requiresUserInteraction`` sibling
    ``confirm_deploy`` offers none, whose prompt no hook allow closes. Its card says Claude Code still asks in its
    Terminal. ``confirm_plain``'s ``target`` is an input the card can't show, so it goes to the Terminal too, as
    any such tool does."""
    assert Replay(home, tmp_path, "M3").run() == []
    assert [(ask.summary, ask.answerable_in, ask.terminal_reason) for ask in asks(home)] == [
        ("mcp__fixture__confirm_plain", ["tab"], None), ("mcp__fixture__confirm_deploy", ["tab"], "still_asks"),
    ]
