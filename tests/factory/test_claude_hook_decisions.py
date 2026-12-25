"""The PermissionRequest answers that complete Claude Code's AskUserQuestion and ExitPlanMode."""

import pytest
from pydantic import ValidationError

from cowork.factory.worktree_edit_rules import NO_EDIT_RULES, WorktreeEditRules
from cowork.factory.ask_answers import AskError, PlanAnswer, QuestionAnswer
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.claude_hook_decisions import (
    KEEP_PLANNING, HookAnswer, PermissionDecision, SetMode, ask_questions, plan_decision, plan_text,
    question_decision, question_display, question_fits,
)
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.models import AskRow
from cowork.factory.write_path import write_transaction
from tests.factory.test_claude_agent_view import asks, home, hook, launch  # noqa: F401

PARSER = {
    "question": "Which parser?", "header": "Parser", "multiSelect": False,
    "options": [{"label": "streaming", "description": "Reads as it goes"}, {"label": "batch", "description": "Reads all"}],
}
PARTS = {
    "question": "Which parts?", "header": "Parts", "multiSelect": True,
    "options": [{"label": "parser"}, {"label": "cookie read"}, {"label": "fixture"}],
}
QUESTIONS = {"questions": [PARSER, PARTS], "metadata": {"source": "kept as sent"}}
#: A multi-select question whose label holds ", ", which a multi-select answer would read as two labels.
CHECKS = {
    "question": "Which checks run?", "header": "Checks", "multiSelect": True,
    "options": [{"label": "Lint, format", "description": "Ruff"}, {"label": "Tests"}],
}
PLAN = {"plan": "# Plan\n\n1. Split the parser.", "planFilePath": "/plans/plan.md"}


def _decision(answer: HookAnswer) -> dict:
    body = answer.body()
    assert body["hookSpecificOutput"]["hookEventName"] == "PermissionRequest"
    return body["hookSpecificOutput"]["decision"]


def test_the_card_takes_each_question_with_its_options_and_a_typed_answer():
    first, second = ask_questions(QUESTIONS)
    assert (first.text, [option.label for option in first.options], first.multi_select, first.is_other) == (
        "Which parser?", ["streaming", "batch"], False, True)
    assert first.options[0].description == "Reads as it goes"
    assert (second.text, second.multi_select) == ("Which parts?", True)


@pytest.mark.parametrize("tool_input", [
    {},
    {"questions": []},
    {"questions": [PARSER, {**PARTS, "question": "Which parser?"}]},
    {"questions": [{**PARSER, "question": "  "}]},
    {"questions": [{**PARSER, "options": [{"label": "a"}, {"label": "a"}]}]},
    # A multi-select answer joins its labels with ", ", so a label that holds it would read as two.
    {"questions": [{**PARTS, "options": [{"label": "parser, lexer"}, {"label": "fixture"}]}]},
])
def test_a_question_the_answer_cannot_key_stays_in_the_tab(tool_input):
    assert ask_questions(tool_input) is None
    answer = QuestionAnswer(answers=[{"index": 0, "values": ["a"]}])
    assert question_fits(tool_input=tool_input, answer=answer) is False


@pytest.mark.parametrize(("tool_input", "shown"), [
    ({"questions": [CHECKS]}, [("Which checks run?", True, ["Lint, format", "Tests"])]),
    ({"questions": [{**PARSER, "question": "  "}]}, [("  ", False, ["streaming", "batch"])]),
    ({"questions": [PARSER, {**PARTS, "question": "Which parser?"}]}, [
        ("Which parser?", False, ["streaming", "batch"]), ("Which parser?", True, ["parser", "cookie read", "fixture"]),
    ]),
    ({"questions": [{**PARSER, "options": [{"label": "a"}, {"label": "a"}]}]}, [("Which parser?", False, ["a", "a"])]),
])
def test_the_card_shows_a_question_the_inbox_cannot_answer_as_claude_code_sent_it(tool_input, shown):
    assert ask_questions(tool_input) is None
    display = question_display(tool_input=tool_input)
    assert [(question.text, question.multi_select, [option.label for option in question.options])
            for question in display] == shown
    assert all(question.is_other for question in display)


def test_the_card_shows_a_label_holding_the_separator_with_its_description():
    checks, = question_display(tool_input={"questions": [CHECKS]})
    assert [(option.label, option.description) for option in checks.options] == [("Lint, format", "Ruff"), ("Tests", None)]


@pytest.mark.parametrize("tool_input", [
    {}, {"questions": []}, {"questions": "Which checks run?"}, {"questions": [{"header": "Checks"}]},
    {"questions": [{**CHECKS, "options": [{"description": "No label"}]}]},
])
def test_an_input_that_holds_no_question_shows_none(tool_input):
    assert ask_questions(tool_input) is None
    assert question_display(tool_input=tool_input) == []


def test_a_question_the_inbox_answers_shows_as_the_inbox_takes_it():
    assert question_display(tool_input=QUESTIONS) == ask_questions(QUESTIONS)


def test_an_answer_keys_each_question_by_its_text_and_echoes_the_input():
    answer = QuestionAnswer(answers=[{"index": 1, "values": ["fixture", "parser"]}, {"index": 0, "values": ["streaming"]}])
    assert question_fits(tool_input=QUESTIONS, answer=answer)
    decision = _decision(question_decision(tool_input=QUESTIONS, answer=answer))
    # Picked labels join in the options' order, whatever order the clicks took.
    assert decision == {"behavior": "allow", "updatedInput": {
        **QUESTIONS, "answers": {"Which parser?": "streaming", "Which parts?": "parser, fixture"},
    }}


def test_a_typed_answer_reaches_the_agent_as_typed():
    typed = "use the batch API behind a flag"
    assert len(typed) == 31
    answer = QuestionAnswer(answers=[{"index": 0, "text": typed}, {"index": 1, "values": ["parser"]}])
    assert question_fits(tool_input=QUESTIONS, answer=answer)
    decision = _decision(question_decision(tool_input=QUESTIONS, answer=answer))
    assert decision["updatedInput"]["answers"] == {"Which parser?": typed, "Which parts?": "parser"}


@pytest.mark.parametrize("answers", [
    [{"index": 0, "values": ["streaming"]}],
    [{"index": 0, "values": ["streaming"]}, {"index": 0, "values": ["batch"]}],
    [{"index": 0, "values": ["streaming"]}, {"index": 1, "values": ["parser"]}, {"index": 2, "values": ["x"]}],
    [{"index": 0, "values": ["streaming", "batch"]}, {"index": 1, "values": ["parser"]}],
    [{"index": 0, "values": ["neither"]}, {"index": 1, "values": ["parser"]}],
])
def test_an_answer_that_misses_repeats_or_adds_a_question_or_picks_what_it_cannot_does_not_fit(answers):
    assert question_fits(tool_input=QUESTIONS, answer=QuestionAnswer(answers=answers)) is False


def test_the_question_hold_refuses_an_answer_its_hook_cannot_send_before_the_broker_reserves_it(home):
    """The hold checks the answer against the questions the hook showed. A card that offers an option the hook
    never did gets 422, and the ask stays open, unsent and held for the next answer."""
    seq = launch(home)
    hook(home, seq, 1, "SessionStart", source="startup")
    hook(home, seq, 2, "UserPromptSubmit", prompt="Ask me", prompt_id="p1")
    wait = hook(home, seq, 3, "PermissionRequest", permissions=ClaudePermissions(home.db_uri), prompt_id="p1",
                tool_name="AskUserQuestion", tool_input=QUESTIONS)
    assert wait is not None
    ask, = asks(home)
    with write_transaction(db_uri=home.db_uri) as db:
        row = db.get(AskRow, ask.ask_id)
        parser, parts = row.questions
        row.questions = [{**parser, "options": [*parser["options"], {"label": "neither", "description": None}]}, parts]
        db.add(row)
    broker = get_ask_broker(db_uri=home.db_uri)
    with pytest.raises(AskError) as refused:
        broker.answer(ask_id=ask.ask_id, body={"answers": [
            {"index": 0, "values": ["neither"]}, {"index": 1, "values": ["parser"]},
        ]})
    assert refused.value.status_code == 422
    held, = asks(home)
    assert (held.state, held.sent_at, held.decision, held.answerable_in) == ("open", None, None, ["inbox", "tab"])
    assert broker.holding(ask_id=ask.ask_id) and not wait.response.done()
    broker.answer(ask_id=ask.ask_id, body={"answers": [
        {"index": 0, "values": ["streaming"]}, {"index": 1, "values": ["parser"]},
    ]})
    decided = wait.response.result(timeout=1)
    assert decided is not None
    assert _decision(decided)["updatedInput"]["answers"] == {"Which parser?": "streaming", "Which parts?": "parser"}


def test_the_plan_card_shows_the_plan_and_refuses_an_empty_one():
    assert plan_text(PLAN) == PLAN["plan"]
    assert plan_text({"plan": "  \n"}) is None
    assert plan_text({}) is None
    assert plan_text({"plan": 3}) is None


@pytest.mark.parametrize("mode", ["default", "acceptEdits", "auto"])
def test_approve_plan_ends_plan_mode_with_the_original_input(mode):
    for note in (None, "Also keep the cookie read."):
        decision = _decision(plan_decision(tool_input=PLAN, answer=PlanAnswer(decision="plan_accepted", note=note), go_mode=mode, edit_rules=NO_EDIT_RULES))
        # The note goes to the agent's Terminal after the allow, never in the hook's answer.
        assert decision == {
            "behavior": "allow", "updatedInput": PLAN,
            "updatedPermissions": [{"type": "setMode", "mode": mode, "destination": "session"}],
        }


RULES = WorktreeEditRules(allow=("//wt/a/**",), ask=("//wt/a/.git", "//wt/a/.codex/**"))


def test_the_users_approval_adds_the_writers_worktree_rules_after_the_mode():
    decision = _decision(plan_decision(
        tool_input=PLAN, answer=PlanAnswer(decision="plan_accepted"), go_mode="default", edit_rules=RULES,
    ))
    assert decision["updatedPermissions"] == [
        {"type": "setMode", "mode": "default", "destination": "session"},
        {"type": "addRules", "behavior": "allow", "destination": "session",
         "rules": [{"toolName": "Edit", "ruleContent": "//wt/a/**"}]},
        {"type": "addRules", "behavior": "ask", "destination": "session",
         "rules": [{"toolName": "Edit", "ruleContent": "//wt/a/.git"}, {"toolName": "Edit", "ruleContent": "//wt/a/.codex/**"}]},
    ]


def test_autos_approval_and_keep_planning_add_no_rule():
    auto = _decision(plan_decision(
        tool_input=PLAN, answer=PlanAnswer(decision="plan_accepted", by_auto=True), go_mode="default", edit_rules=RULES,
    ))
    assert auto["updatedPermissions"] == [{"type": "setMode", "mode": "default", "destination": "session"}]
    kept = _decision(plan_decision(
        tool_input=PLAN, answer=PlanAnswer(decision="send_back"), go_mode="default", edit_rules=RULES,
    ))
    assert "updatedPermissions" not in kept


@pytest.mark.parametrize(("go_mode", "mode"), [("default", "default"), ("acceptEdits", "default"), ("auto", "auto")])
def test_autos_approval_never_sets_accept_edits_and_keeps_auto_mode(go_mode, mode):
    """Auto's approval ends plan mode in ``default`` where the user's would set ``acceptEdits``, and sends an agent
    that started in auto mode back to it, as the user's approval does."""
    decision = _decision(plan_decision(
        tool_input=PLAN, answer=PlanAnswer(decision="plan_accepted", by_auto=True), go_mode=go_mode, edit_rules=RULES,
    ))
    assert decision["updatedPermissions"] == [{"type": "setMode", "mode": mode, "destination": "session"}]


def test_keep_planning_denies_with_the_persons_input_or_the_fixed_line():
    noted = _decision(plan_decision(tool_input=PLAN, answer=PlanAnswer(decision="send_back", note="Split it out."),
                                    go_mode="default", edit_rules=NO_EDIT_RULES))
    assert noted == {"behavior": "deny", "message": "Split it out."}
    bare = _decision(plan_decision(tool_input=PLAN, answer=PlanAnswer(decision="send_back"), go_mode="acceptEdits", edit_rules=NO_EDIT_RULES))
    assert bare == {"behavior": "deny", "message": KEEP_PLANNING}


@pytest.mark.parametrize("body", [
    {"decision": "approve_review_edits"},
    {"decision": "plan_accepted", "note": ""},
    {"decision": "plan_accepted", "note": "   "},
    {"decision": "send_back", "note": "a\x00b"},
    {"decision": "send_back", "note": "x" * 4_001},
    {"decision": "send_back", "effort": "high"},
    {"decision": "send_back", "note": "\ud83d"},
])
def test_the_plan_body_refuses_what_it_cannot_send(body):
    with pytest.raises((ValidationError, UnicodeEncodeError)):
        PlanAnswer.model_validate(body)
    assert PlanAnswer.model_validate({"decision": "send_back", "note": "x" * 4_000}).note == "x" * 4_000


def test_a_deny_changes_nothing_and_an_allow_carries_no_message():
    with pytest.raises(ValidationError):
        PermissionDecision(behavior="deny", updated_input={})
    with pytest.raises(ValidationError):
        PermissionDecision(behavior="deny", updated_permissions=[SetMode(mode="default")])
    with pytest.raises(ValidationError):
        PermissionDecision(behavior="allow", message="no")
    with pytest.raises(ValidationError):
        PermissionDecision(behavior="allow", interrupt=True)
    # Claude Code drops a stopping deny's message, so a deny either stops the agent or tells it what to do.
    with pytest.raises(ValidationError):
        PermissionDecision(behavior="deny", message="Use pnpm.", interrupt=True)
    assert PermissionDecision(behavior="deny", interrupt=True).interrupt
    assert PermissionDecision(behavior="deny", message="Use pnpm.").message == "Use pnpm."
    with pytest.raises(ValidationError):
        SetMode(mode="bypassPermissions")
    with pytest.raises(ValidationError):
        SetMode(mode="plan")
