"""A Claude Code agent's AskUserQuestion and ExitPlanMode, as asks the Inbox answers, against a test-owned store."""

from datetime import UTC, datetime, timedelta

import pytest

from cowork import capability_tokens
from cowork.coding.redaction import REDACTED
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask
from cowork.factory.claude_hook_decisions import KEEP_PLANNING
from cowork.factory.claude_permission_asks import HookWait, go_mode
from cowork.factory.contract import ASK_PLAN_MAX_CHARS
from cowork.factory.event_stream import events_after
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryHostedTab
from cowork.factory.work_item_contracts import FlowAgent, WorkItemCreate, WorkItemPatch
from cowork.factory.work_items import create_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.claude_hook_driver import hook_asks, launch, stored_ask_text
from tests.factory.test_launch_go import OWNER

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
#: A multi-select question whose label holds ", ", which a multi-select answer would read as two labels.
CHECKS = {"questions": [{"question": "Which checks run?", "header": "Checks", "multiSelect": True,
                         "options": [{"label": "Lint, format"}, {"label": "Tests"}]}]}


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
        self.launched = launch(db_uri=home.db_uri, session_id=session_id, at=START, flow_agent=flow_agent,
                               work_item_id=work_item_id, harness_version=harness_version, name=f"{flow_agent}-12")

    def hook(self, seconds: float, kind: str, **fields) -> HookWait | None:
        return self.launched.send(received_at=at(seconds), fields={
            "session_id": CONVERSATION, "hook_event_name": kind, "cwd": "/test/project", **fields,
        })

    def spawn(self, *, permission_pick: str | None = None) -> None:
        self.launched.spawn(cwd="/test/project", permission_pick=permission_pick)

    def start(self, *, permission_mode: str = "default") -> None:
        # Claude Code 2.1.337's SessionStart carries no mode, and the launch prompt's hook reports the start mode.
        self.hook(1, "SessionStart", source="startup")
        self.hook(2, "UserPromptSubmit", prompt="Plan the ticket", prompt_id="p1", permission_mode=permission_mode)

    def request(self, tool: str, tool_input: dict, **fields) -> HookWait | None:
        return self.hook(3, "PermissionRequest", prompt_id="p1", tool_name=tool, tool_input=tool_input, **fields)


def asks(home) -> list[Ask]:
    return hook_asks(db_uri=home.db_uri)


def answer(home, body: dict) -> Ask:
    ask, = [ask for ask in asks(home) if ask.state == "open"]
    return get_ask_broker(db_uri=home.db_uri).answer(ask_id=ask.ask_id, body=body)


def hook_answer(wait: HookWait) -> dict:
    decided = wait.response.result(timeout=1)
    assert decided is not None
    return decided.body()["hookSpecificOutput"]["decision"]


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


def opened_questions(home, ask_id: str) -> list[dict]:
    """The questions the ask's ``ask.opened`` event carries, which desktop main's banner reads."""
    opened, = [event.data for event in events_after(db_uri=home.db_uri, after=0)
               if event.kind == "ask.opened" and event.data["ask_id"] == ask_id]
    return opened["questions"]


@pytest.mark.parametrize(("tool_input", "answerable_in"), [
    (QUESTIONS, ["inbox", "tab"]),
    # Inputs no answer can key on: a multi-select label holding ", ", and a blank text.
    (CHECKS, ["tab"]),
    ({"questions": [{**QUESTIONS["questions"][0], "question": " "}]}, ["tab"]),
])
def test_a_question_keeps_its_questions_on_the_card_whoever_answers_it(home, tool_input, answerable_in):
    agent = Agent(home)
    agent.start()
    wait = agent.request("AskUserQuestion", tool_input)
    ask, = asks(home)
    assert (ask.kind, ask.summary, ask.answerable_in) == ("question", "AskUserQuestion", answerable_in)
    sent = [(question["question"], [option["label"] for option in question["options"]])
            for question in tool_input["questions"]]
    assert [(question.text, [option.label for option in question.options]) for question in ask.questions] == sent
    assert [(question["text"], [option["label"] for option in question["options"]])
            for question in opened_questions(home, ask.ask_id)] == sent
    # Only a question the Inbox answers holds the hook's request.
    assert (wait is not None) == get_ask_broker(db_uri=home.db_uri).holding(ask_id=ask.ask_id) == ("inbox" in answerable_in)
    if "inbox" not in answerable_in:
        with pytest.raises(AskError) as refused:
            answer(home, {"answers": [{"index": 0, "values": ["Tests"]}]})
        assert refused.value.status_code == 409
        still, = asks(home)
        assert (still.state, still.sent_at) == ("open", None)


def test_a_question_only_the_tab_answers_shows_its_questions_redacted(home):
    agent = Agent(home)
    agent.start()
    secret = "abcd1234abcd1234abcd"
    checks, = CHECKS["questions"]
    assert agent.request("AskUserQuestion", {"questions": [{**checks, "question": f"Use token={secret}?"}]}) is None
    ask, = asks(home)
    assert ask.answerable_in == ["tab"]
    assert REDACTED in ask.questions[0].text and [option.label for option in ask.questions[0].options] == [
        "Lint, format", "Tests",
    ]
    assert secret not in stored_ask_text(db_uri=home.db_uri)


def test_a_typed_answer_keeps_only_its_length(home):
    agent = Agent(home)
    agent.start()
    wait = agent.request("AskUserQuestion", {"questions": QUESTIONS["questions"][:1]})
    answer(home, {"answers": [{"index": 0, "text": TYPED}]})
    assert hook_answer(wait)["updatedInput"]["answers"] == {"Which parser?": TYPED}
    sent, = asks(home)
    assert (sent.answer_chars, sent.decision, sent.answer_text) == (31, None, None)
    assert "batch API" not in stored_ask_text(db_uri=home.db_uri)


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
    assert "parser change small" not in stored_ask_text(db_uri=home.db_uri)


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
    assert "parser change out" not in stored_ask_text(db_uri=home.db_uri)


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


@pytest.mark.parametrize("decision", ["allow_once", "deny"])
def test_the_coordinators_permission_holds_its_hook_for_the_inbox_with_its_command(home, decision):
    """The coordinator joins no work item, and its permission opens an ask as any agent's does."""
    coordinator = Agent(home, flow_agent="coordinator", work_item_id=None)
    coordinator.start(permission_mode="acceptEdits")
    wait = coordinator.request("Bash", {"command": "make test"})
    assert wait is not None
    ask, = asks(home)
    assert (ask.kind, ask.summary, ask.work_item_id, ask.session_id, ask.answerable_in) == (
        "permission", "Bash", None, SESSION, ["inbox", "tab"],
    )
    assert (ask.grant.type, ask.grant.command) == ("command", "make test")
    assert get_ask_broker(db_uri=home.db_uri).holding(ask_id=ask.ask_id)
    answer(home, {"decision": decision})
    assert hook_answer(wait)["behavior"] == ("allow" if decision == "allow_once" else "deny")
    with pytest.raises(AskError) as refused:
        get_ask_broker(db_uri=home.db_uri).answer(ask_id=ask.ask_id, body={"decision": "allow_once"})
    assert refused.value.status_code == 409


def test_the_coordinators_terminal_answer_late_reminder_and_plan_go_as_any_agents(home):
    coordinator = Agent(home, flow_agent="coordinator", work_item_id=None)
    coordinator.start(permission_mode="acceptEdits")
    coordinator.request("Bash", {"command": "make test"})
    # The Terminal's Yes ran the tool.
    coordinator.hook(3.5, "PostToolUse", prompt_id="p1", tool_name="Bash", tool_input={"command": "make test"},
                     tool_use_id="bash-1", tool_response={"stdout": "ok"})
    permission, = asks(home)
    assert (permission.state, permission.answered_in) == ("answered_in_tab", "tab")
    # A reminder that finds no open card opens one for the Terminal, as for any agent.
    coordinator.hook(3.6, "Notification", notification_type="permission_prompt", message="Claude needs your permission")
    _, notice = asks(home)
    assert (notice.state, notice.kind, notice.summary, notice.work_item_id, notice.answerable_in) == (
        "open", "permission", "Permission", None, ["tab"],
    )
    # The plan's request takes that card over, and the Inbox answers it.
    wait = coordinator.hook(4, "PermissionRequest", prompt_id="p1", tool_name="ExitPlanMode", tool_input=PLAN)
    _, plan = asks(home)
    assert (plan.ask_id, plan.kind, plan.work_item_id, plan.session_id, plan.answerable_in) == (
        notice.ask_id, "plan_review", None, SESSION, ["inbox", "tab"],
    )
    answer(home, {"decision": "plan_accepted"})
    assert hook_answer(wait)["updatedPermissions"] == [{"type": "setMode", "mode": "default", "destination": "session"}]


def test_the_coordinators_form_opens_one_terminal_question_that_names_its_server(home):
    coordinator = Agent(home, flow_agent="coordinator", work_item_id=None)
    coordinator.start()
    assert coordinator.hook(3, "Elicitation", prompt_id="p1", mcp_server_name="linear", message="Which team?",
                            elicitation_id="form-1") is None
    form, = asks(home)
    assert (form.kind, form.summary, form.work_item_id, form.answerable_in) == ("question", "linear", None, ["tab"])
    # Claude Code's reminder of the form on screen is that form's.
    coordinator.hook(9, "Notification", notification_type="elicitation_dialog", message="linear needs your input",
                     prompt_id="p1")
    assert [ask.ask_id for ask in asks(home)] == [form.ask_id]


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


def test_go_mode_reads_the_mode_the_agent_started_in(home):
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
        # A sub-session starts in acceptEdits only when it may change files, so it goes on in it.
        assert go_mode(db=session, session_id=SESSION, flow_agent="sub_session") == "acceptEdits"


def test_a_tab_that_already_holds_its_first_reported_mode_still_records_it_as_the_start(home):
    agent = Agent(home)
    agent.spawn()
    with write_transaction(db_uri=home.db_uri) as session:
        # A tab from before the start mode revision: its mode is stored, and its start mode is not.
        session.get(FactoryHostedTab, SESSION).permission_mode = "acceptEdits"
    agent.start(permission_mode="acceptEdits")
    agent.hook(2.5, "UserPromptSubmit", prompt="Plan it", prompt_id="p2", permission_mode="plan")
    with read_transaction(db_uri=home.db_uri) as session:
        tab = session.get(FactoryHostedTab, SESSION)
        assert (tab.start_permission_mode, tab.permission_mode) == ("acceptEdits", "plan")
        assert go_mode(db=session, session_id=SESSION, flow_agent="build") == "acceptEdits"


@pytest.mark.parametrize(("pick", "reported", "mode"), [
    ("acceptEdits", "default", "acceptEdits"), ("plan", "plan", "default"), ("default", "acceptEdits", "default"),
])
def test_the_flag_the_go_passed_is_the_start_mode(home, pick, reported, mode):
    agent = Agent(home)
    agent.spawn(permission_pick=pick)
    agent.start(permission_mode=reported)
    with read_transaction(db_uri=home.db_uri) as session:
        assert go_mode(db=session, session_id=SESSION, flow_agent="review") == mode


@pytest.mark.parametrize("flow_agent", ["build", "start_work"])
@pytest.mark.parametrize(("item_mode", "mode"), [(None, "auto"), ("auto", "auto"), ("manual", "default")])
def test_an_agent_that_started_in_auto_goes_back_to_auto_while_its_work_item_holds_auto(
    home, factory_work_item_project, flow_agent, item_mode, mode,
):
    """A work item in Auto starts its Claude Code agents with ``--permission-mode auto``, so Approve plan keeps a
    writer, or an agent that writes no code, in that mode. A switch of the work item to Manual before the approval
    sends the agent on in ``default``, as a Manual agent goes on. A tab on no work item keeps the mode it started in."""
    item_id = None
    if item_mode is not None:
        item_id = create_work_item(db_uri=home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                                   item=WorkItemCreate(title="Fix the flaky login test")).id
        patch_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id, patch=WorkItemPatch(mode=item_mode))
    agent = Agent(home, work_item_id=item_id)
    agent.spawn(permission_pick="auto")
    agent.start(permission_mode="auto")
    agent.hook(2.5, "UserPromptSubmit", prompt="Plan it", prompt_id="p2", permission_mode="plan")
    with read_transaction(db_uri=home.db_uri) as session:
        assert go_mode(db=session, session_id=SESSION, flow_agent=flow_agent) == mode


def test_an_agent_whose_settings_turned_auto_mode_off_goes_on_in_default(home):
    """The go picked ``auto``, and a settings file's ``disableAutoMode`` started the agent in ``default``, as its first
    hook reports, so Approve plan never sets a mode Claude Code won't run."""
    agent = Agent(home, work_item_id=None)
    agent.spawn(permission_pick="auto")
    agent.start(permission_mode="default")
    with read_transaction(db_uri=home.db_uri) as session:
        assert go_mode(db=session, session_id=SESSION, flow_agent="build") == "default"
