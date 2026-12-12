"""A Claude Code agent's AskUserQuestion and ExitPlanMode, as asks the Inbox answers, against a test-owned store."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import select

from cowork import capability_tokens
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import events
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, ask_from_row, ask_row
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_hook_decisions import KEEP_PLANNING
from cowork.factory.claude_permission_asks import ClaudePermissions, HookWait, go_mode
from cowork.factory.contract import ASK_PLAN_MAX_CHARS
from cowork.factory.event_stream import append_event
from cowork.factory.go_records import GoPick
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab
from cowork.factory.records import launch_pick
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction, write_transaction

START = datetime.now(UTC).replace(microsecond=0) - timedelta(days=1)
SESSION = "dialog-asks-session"
CONVERSATION = "5b0c1f1e-0a43-4f53-9a9d-5d1c4e0f2a77"
VERSION = "2.1.337"
TYPED = "use the batch API behind a flag"
QUESTIONS = {"questions": [
    {"question": "Which parser?", "header": "Parser", "multiSelect": False,
     "options": [{"label": "streaming", "description": "Reads as it goes"}, {"label": "batch", "description": "Reads all"}]},
    {"question": "Which parts?", "header": "Parts", "multiSelect": True,
     "options": [{"label": "parser"}, {"label": "cookie read"}, {"label": "fixture"}]},
]}
PLAN = {"plan": "# Plan\n\n1. Split the parser.\n2. Keep the cookie read."}


def at(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


@pytest.fixture
def home(factory_home, monkeypatch):
    monkeypatch.setattr(capability_tokens, "_records", {})
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


class Agent:
    """One launched Claude Code agent and its hooks, as the hook route stores them."""

    def __init__(self, home, *, flow_agent: FlowAgent = "build", work_item_id: str | None = "item",
                 harness_version: str | None = VERSION, session_id: str = SESSION):
        self.home = home
        self.flow_agent = flow_agent
        self.work_item_id = work_item_id
        self.session_id = session_id
        self.permissions = ClaudePermissions(home.db_uri)
        pick = events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
        self.seq = append_event(db_uri=home.db_uri, event=events.SessionLaunching(
            user_id="owner", project_id="project", session_id=session_id, work_item_id=work_item_id,
            harness="claude_code", source="launcher", at=START, data=events.SessionLaunchingData(
                name=f"{flow_agent}-12", mode="manual", flow_agent=flow_agent, launch_mode="own_login",
                harness_version=harness_version, launch=launch_pick(launched=pick), started_by="user",
            ),
        )).row.seq

    def hook(self, seconds: float, kind: str, **fields) -> HookWait | None:
        capability = CapabilityRecord(purpose="hooks", session_id=self.session_id, scope=SessionScope(
            db_uri=self.home.db_uri, user_id="owner", project_id="project", work_item_id=self.work_item_id,
            harness="claude_code", flow_agent=self.flow_agent, launch_mode="own_login", launch_seq=self.seq,
        ))
        _, wait = store_hook_with_permissions(ReceivedHook(
            capability=capability, received_at=at(seconds), payload=HOOK_INPUT.validate_python(
                {"session_id": CONVERSATION, "hook_event_name": kind, "cwd": "/test/project", **fields},
            ),
        ), permissions=self.permissions)
        return wait

    def spawn(self, *, permission_pick: str | None = None) -> None:
        """The hosted tab row desktop main's spawn registers, with the flag the go passed."""
        with write_transaction(db_uri=self.home.db_uri) as session:
            session.add(FactoryHostedTab(
                tab_id=self.session_id, launch_seq=self.seq, user_id="owner", project_id="project",
                harness="claude_code", name=f"{self.flow_agent}-12", flow_agent=self.flow_agent,
                work_item_id=self.work_item_id, cwd="/test/project", extra_dirs=[], launch_mode="own_login",
                ultracode=False, permission_pick=permission_pick, state="running", opened_at=START, tab_open=True,
            ))

    def start(self, *, permission_mode: str = "default") -> None:
        # Claude Code 2.1.337's SessionStart carries no mode, and the launch prompt's hook reports the start mode.
        self.hook(1, "SessionStart", source="startup")
        self.hook(2, "UserPromptSubmit", prompt="Plan the ticket", prompt_id="p1", permission_mode=permission_mode)

    def request(self, tool: str, tool_input: dict, **fields) -> HookWait | None:
        return self.hook(3, "PermissionRequest", prompt_id="p1", tool_name=tool, tool_input=tool_input, **fields)


def asks(home) -> list[Ask]:
    with read_transaction(db_uri=home.db_uri) as session:
        rows = session.exec(select(AskRow).where(AskRow.source == "hook").order_by(AskRow.opened_seq)).all()
        return [ask_from_row(row=row) for row in rows]


def answer(home, body: dict) -> Ask:
    ask, = [ask for ask in asks(home) if ask.state == "open"]
    return get_ask_broker(db_uri=home.db_uri).answer(ask_id=ask.ask_id, body=body)


def hook_answer(wait: HookWait) -> dict:
    return wait.response.result(timeout=1)["hookSpecificOutput"]["decision"]


def ask_event_text(home) -> str:
    with read_transaction(db_uri=home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow.data).where(col_kind_like("ask."))).all()
    return json.dumps(rows)


def col_kind_like(prefix: str):
    from sqlmodel import col

    return col(FactoryEventRow.kind).startswith(prefix)


def test_a_question_opens_in_the_inbox_and_its_picks_reach_the_agent(home):
    agent = Agent(home)
    agent.start()
    wait = agent.request("AskUserQuestion", QUESTIONS)
    ask, = asks(home)
    assert (ask.kind, ask.answerable_in, ask.state) == ("question", ["inbox", "tab"], "open")
    assert [(question.text, question.multi_select, [option.label for option in question.options]) for question in ask.questions] == [
        ("Which parser?", False, ["streaming", "batch"]), ("Which parts?", True, ["parser", "cookie read", "fixture"]),
    ]
    answer(home, {"answers": [{"index": 0, "values": ["streaming"]}, {"index": 1, "values": ["fixture", "parser"]}]})
    assert hook_answer(wait) == {"behavior": "allow", "updatedInput": {
        **QUESTIONS, "answers": {"Which parser?": "streaming", "Which parts?": "parser, fixture"},
    }}
    sent, = asks(home)
    assert sent.sent_at is not None and sent.answer_chars is None


def test_a_typed_answer_keeps_only_its_length(home):
    agent = Agent(home)
    agent.start()
    wait = agent.request("AskUserQuestion", {"questions": QUESTIONS["questions"][:1]})
    answer(home, {"answers": [{"index": 0, "text": TYPED}]})
    assert hook_answer(wait)["updatedInput"]["answers"] == {"Which parser?": TYPED}
    sent, = asks(home)
    assert (sent.answer_chars, sent.decision, sent.answer_text) == (31, None, None)
    assert "batch API" not in ask_event_text(home)


@pytest.mark.parametrize(("flow_agent", "started", "ask_first", "mode"), [
    ("build", "default", False, "default"),
    ("build", "acceptEdits", False, "acceptEdits"),
    ("build", "acceptEdits", True, "default"),
    ("build", "plan", False, "default"),
    ("build", "bypassPermissions", False, "default"),
    ("build", "dontAsk", False, "default"),
    ("debug", "acceptEdits", False, "acceptEdits"),
    ("review", "acceptEdits", False, "acceptEdits"),
    ("start_work", "acceptEdits", False, "default"),
    ("answer", "acceptEdits", False, "default"),
    ("pr_review", "acceptEdits", False, "default"),
])
def test_approve_plan_ends_plan_mode_in_the_mode_the_go_allows(home, flow_agent, started, ask_first, mode):
    agent = Agent(home, flow_agent=flow_agent)
    agent.spawn(permission_pick="default" if ask_first else None)
    if ask_first:
        _record_go(home, ask_first=True)
    agent.start(permission_mode=started)
    agent.hook(2.5, "UserPromptSubmit", prompt="Exit plan mode", prompt_id="p1", permission_mode="plan")
    wait = agent.request("ExitPlanMode", PLAN, permission_mode="plan")
    ask, = asks(home)
    assert (ask.kind, ask.plan, ask.answerable_in) == ("plan_review", PLAN["plan"], ["inbox", "tab"])
    answered = answer(home, {"decision": "plan_accepted", "note": "Keep the parser change small."})
    assert (answered.decision, answered.answer_chars) == ("plan_accepted", len("Keep the parser change small."))
    assert hook_answer(wait) == {
        "behavior": "allow", "updatedInput": PLAN,
        "updatedPermissions": [{"type": "setMode", "mode": mode, "destination": "session"}],
    }
    assert "parser change small" not in ask_event_text(home)


def test_a_long_plan_shows_whole_and_its_approval_echoes_it(home):
    """Claude Code 2.1.337 sent a 60-step plan of 13,010 characters, past the 8,192 any other display string keeps."""
    plan = {"plan": "".join(f"{step}. Change module {step} and test it with its own fixture first.\n"
                            for step in range(1, 221))}
    assert 13_000 < len(plan["plan"]) <= ASK_PLAN_MAX_CHARS
    agent = Agent(home)
    agent.start()
    wait = agent.request("ExitPlanMode", plan, permission_mode="plan")
    ask, = asks(home)
    assert (ask.plan, ask.answerable_in) == (plan["plan"], ["inbox", "tab"])
    answer(home, {"decision": "plan_accepted"})
    assert hook_answer(wait)["updatedInput"] == plan


@pytest.mark.parametrize(("suggestions", "answerable_in", "reason"), [
    # Claude Code 2.1.337 offers no suggestion for a tool whose server marks it requiresUserInteraction, and keeps
    # its prompt after a hook's allow.
    ([], ["tab"], "still_asks"),
    ([{"type": "addRules", "rules": [{"toolName": "mcp__fixture__confirm_deploy"}], "behavior": "allow",
       "destination": "localSettings"}], ["inbox", "tab"], None),
    # Plan mode's ask for an MCP tool with no readOnlyHint carries no suggestions at all.
    (None, ["inbox", "tab"], None),
])
def test_an_mcp_tool_that_needs_the_terminal_points_to_it(home, suggestions, answerable_in, reason):
    agent = Agent(home)
    agent.start()
    fields = {} if suggestions is None else {"permission_suggestions": suggestions}
    # A path is an input the card can show, so only the suggestions decide.
    agent.request("mcp__fixture__confirm_deploy", {"path": "/test/project/deploy.yaml"}, **fields)
    ask, = asks(home)
    assert (ask.answerable_in, ask.terminal_reason) == (answerable_in, reason)


def test_keep_planning_denies_with_the_persons_input(home):
    agent = Agent(home)
    agent.start()
    wait = agent.request("ExitPlanMode", PLAN)
    answered = answer(home, {"decision": "send_back", "note": "split the parser change out"})
    assert (answered.decision, answered.answer_chars) == ("send_back", 27)
    assert hook_answer(wait) == {"behavior": "deny", "message": "split the parser change out"}
    assert "parser change out" not in ask_event_text(home)


def test_keep_planning_without_input_sends_the_fixed_line(home):
    agent = Agent(home)
    agent.start()
    wait = agent.request("ExitPlanMode", PLAN)
    answer(home, {"decision": "send_back"})
    assert hook_answer(wait) == {"behavior": "deny", "message": KEEP_PLANNING}


@pytest.mark.parametrize(("tool", "tool_input", "body"), [
    ("AskUserQuestion", QUESTIONS, {"decision": "plan_accepted"}),
    ("ExitPlanMode", PLAN, {"answers": [{"index": 0, "values": ["streaming"]}]}),
    ("ExitPlanMode", PLAN, {"decision": "allow_once"}),
    ("ExitPlanMode", PLAN, {"decision": "approve_review_edits", "opened_seq": 3}),
    ("ExitPlanMode", PLAN, {"decision": "plan_accepted", "effort": "high"}),
    # Two picks on a single-choice question.
    ("AskUserQuestion", QUESTIONS, {"answers": [{"index": 0, "values": ["streaming", "batch"]},
                                                {"index": 1, "values": ["parser"]}]}),
    # A note with no words, a NUL, or past its bound.
    ("ExitPlanMode", PLAN, {"decision": "send_back", "note": "  \n "}),
    ("ExitPlanMode", PLAN, {"decision": "send_back", "note": "split\x00it"}),
    ("ExitPlanMode", PLAN, {"decision": "plan_accepted", "note": "x" * 4_001}),
])
def test_an_answer_for_another_kind_is_refused_before_it_is_sent(home, tool, tool_input, body):
    agent = Agent(home)
    agent.start()
    wait = agent.request(tool, tool_input)
    with pytest.raises(AskError) as refused:
        answer(home, body)
    assert refused.value.status_code == 422
    still, = asks(home)
    assert (still.state, still.sent_at) == ("open", None)
    assert not wait.response.done()


@pytest.mark.parametrize(("tool", "tool_input", "fields", "version"), [
    # A subagent's dialog: no report of the writer's own turn settles it.
    ("AskUserQuestion", QUESTIONS, {"agent_id": "subagent-1", "agent_type": "Explore"}, VERSION),
    ("ExitPlanMode", PLAN, {"agent_id": "subagent-1", "agent_type": "Plan"}, VERSION),
    # A release before Inbox answers.
    ("AskUserQuestion", QUESTIONS, {}, "2.1.336"),
    ("ExitPlanMode", PLAN, {}, "2.1.336"),
    ("ExitPlanMode", PLAN, {}, None),
    # Inputs the card can't show whole or answer by key.
    ("ExitPlanMode", {"plan": "x" * (ASK_PLAN_MAX_CHARS + 1)}, {}, VERSION),
    ("ExitPlanMode", {"plan": "Set password=hunter2hunter2 in the config."}, {}, VERSION),
    ("ExitPlanMode", {"plan": " "}, {}, VERSION),
    ("AskUserQuestion", {"questions": [QUESTIONS["questions"][0], QUESTIONS["questions"][0]]}, {}, VERSION),
    ("AskUserQuestion", {"questions": [{**QUESTIONS["questions"][0], "question": "Use token=abcd1234abcd1234abcd?"}]},
     {}, VERSION),
])
def test_a_dialog_the_inbox_cannot_answer_points_to_the_tab(home, tool, tool_input, fields, version):
    agent = Agent(home, harness_version=version)
    agent.start()
    assert agent.request(tool, tool_input, **fields) is None
    ask, = asks(home)
    assert ask.answerable_in == ["tab"]
    with pytest.raises(AskError):
        answer(home, {"decision": "plan_accepted"} if tool == "ExitPlanMode" else {"answers": [{"index": 0, "values": ["streaming"]}]})


def test_the_coordinator_asks_its_questions_and_plans_and_keeps_its_permissions(home):
    coordinator = Agent(home, flow_agent="coordinator", work_item_id=None)
    coordinator.start(permission_mode="acceptEdits")
    assert coordinator.request("Bash", {"command": "make test"}) is None
    assert asks(home) == []
    coordinator.hook(3.5, "PostToolUse", prompt_id="p1", tool_name="Bash", tool_input={"command": "make test"},
                     tool_use_id="bash-1", tool_response={"stdout": "ok"})
    coordinator.hook(3.6, "Notification", notification_type="permission_prompt", message="Claude needs your permission")
    assert asks(home) == []
    wait = coordinator.hook(4, "PermissionRequest", prompt_id="p1", tool_name="ExitPlanMode", tool_input=PLAN)
    plan, = asks(home)
    assert (plan.kind, plan.work_item_id, plan.session_id, plan.answerable_in) == ("plan_review", None, SESSION, ["inbox", "tab"])
    answer(home, {"decision": "plan_accepted"})
    assert hook_answer(wait)["updatedPermissions"] == [{"type": "setMode", "mode": "default", "destination": "session"}]


def test_a_restart_points_an_open_plan_to_the_tab(home):
    agent = Agent(home)
    agent.start()
    agent.request("ExitPlanMode", PLAN)
    broker = get_ask_broker(db_uri=home.db_uri)
    assert broker.holding(ask_id=asks(home)[0].ask_id)
    broker.recover()
    ask, = asks(home)
    assert (ask.state, ask.answerable_in) == ("open", ["tab"])
    with pytest.raises(AskError):
        answer(home, {"decision": "plan_accepted"})


def _record_go(home, *, ask_first: bool) -> None:
    """The next-agent ask whose go launched the session."""
    pick = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", model=None, effort=None,
                  ultracode=False, mode="manual", permission_mode="default" if ask_first else None, ask_first=ask_first)
    row = ask_row(ask=Ask(ask_id="go-ask", kind="next_agent", summary="Start Build", answerable_in=["inbox"],
                          opened_at=START, state="answered"), user_id="owner", project_id="project", source="sidecar")
    row.go_pick = pick.model_dump(mode="json")
    row.launch_session_id = SESSION
    with write_transaction(db_uri=home.db_uri) as session:
        session.add(row)


def test_go_mode_reads_the_go_and_the_mode_the_agent_started_in(home):
    agent = Agent(home)
    with read_transaction(db_uri=home.db_uri) as session:
        # No tab, and so no start mode: the go sets the mode that asks.
        assert go_mode(db=session, session_id=SESSION, flow_agent="build") == "default"
    agent.spawn()
    agent.start(permission_mode="acceptEdits")
    # A later prompt in plan mode, as after EnterPlanMode or a resume in plan, never replaces the start mode.
    agent.hook(2.5, "UserPromptSubmit", prompt="Plan it", prompt_id="p2", permission_mode="plan")
    with read_transaction(db_uri=home.db_uri) as session:
        tab = session.get(FactoryHostedTab, SESSION)
        assert (tab.start_permission_mode, tab.permission_mode) == ("acceptEdits", "plan")
        assert go_mode(db=session, session_id=SESSION, flow_agent="build") == "acceptEdits"
        assert go_mode(db=session, session_id=SESSION, flow_agent="start_work") == "default"
    _record_go(home, ask_first=True)
    with read_transaction(db_uri=home.db_uri) as session:
        assert go_mode(db=session, session_id=SESSION, flow_agent="build") == "default"


@pytest.mark.parametrize(("pick", "reported", "mode"), [
    ("acceptEdits", "default", "acceptEdits"), ("plan", "plan", "default"), ("default", "acceptEdits", "default"),
])
def test_the_flag_the_go_passed_is_the_start_mode(home, pick, reported, mode):
    agent = Agent(home)
    agent.spawn(permission_pick=pick)
    agent.start(permission_mode=reported)
    with read_transaction(db_uri=home.db_uri) as session:
        assert go_mode(db=session, session_id=SESSION, flow_agent="review") == mode
