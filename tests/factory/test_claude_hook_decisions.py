"""The PermissionRequest answers that complete Claude Code's AskUserQuestion and ExitPlanMode."""

import pytest
from pydantic import ValidationError

from cowork.factory.ask_answers import PlanAnswer, QuestionAnswer
from cowork.factory.claude_hook_decisions import (
    KEEP_PLANNING, HookAnswer, PermissionDecision, SetMode, ask_questions, plan_decision, plan_text,
    question_decision,
)

PARSER = {
    "question": "Which parser?", "header": "Parser", "multiSelect": False,
    "options": [{"label": "streaming", "description": "Reads as it goes"}, {"label": "batch", "description": "Reads all"}],
}
PARTS = {
    "question": "Which parts?", "header": "Parts", "multiSelect": True,
    "options": [{"label": "parser"}, {"label": "cookie read"}, {"label": "fixture"}],
}
QUESTIONS = {"questions": [PARSER, PARTS], "metadata": {"source": "kept as sent"}}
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
    assert question_decision(tool_input=tool_input, answer=answer) is None


def test_an_answer_keys_each_question_by_its_text_and_echoes_the_input():
    answer = QuestionAnswer(answers=[{"index": 1, "values": ["fixture", "parser"]}, {"index": 0, "values": ["streaming"]}])
    decision = _decision(question_decision(tool_input=QUESTIONS, answer=answer))
    # Picked labels join in the options' order, whatever order the clicks took.
    assert decision == {"behavior": "allow", "updatedInput": {
        **QUESTIONS, "answers": {"Which parser?": "streaming", "Which parts?": "parser, fixture"},
    }}


def test_a_typed_answer_reaches_the_agent_as_typed():
    typed = "use the batch API behind a flag"
    assert len(typed) == 31
    answer = QuestionAnswer(answers=[{"index": 0, "text": typed}, {"index": 1, "values": ["parser"]}])
    decision = _decision(question_decision(tool_input=QUESTIONS, answer=answer))
    assert decision["updatedInput"]["answers"] == {"Which parser?": typed, "Which parts?": "parser"}


@pytest.mark.parametrize("answers", [
    [{"index": 0, "values": ["streaming"]}],
    [{"index": 0, "values": ["streaming"]}, {"index": 1, "values": ["parser"]}, {"index": 2, "values": ["x"]}],
    [{"index": 0, "values": ["streaming", "batch"]}, {"index": 1, "values": ["parser"]}],
    [{"index": 0, "values": ["neither"]}, {"index": 1, "values": ["parser"]}],
])
def test_an_answer_that_does_not_fit_the_questions_sends_nothing(answers):
    assert question_decision(tool_input=QUESTIONS, answer=QuestionAnswer(answers=answers)) is None


def test_the_plan_card_shows_the_plan_and_refuses_an_empty_one():
    assert plan_text(PLAN) == PLAN["plan"]
    assert plan_text({"plan": "  \n"}) is None
    assert plan_text({}) is None
    assert plan_text({"plan": 3}) is None


@pytest.mark.parametrize("mode", ["default", "acceptEdits"])
def test_approve_plan_ends_plan_mode_with_the_original_input(mode):
    for note in (None, "Also keep the cookie read."):
        decision = _decision(plan_decision(tool_input=PLAN, answer=PlanAnswer(decision="plan_accepted", note=note), go_mode=mode))
        # The note goes to the agent's Terminal after the allow, never in the hook's answer.
        assert decision == {
            "behavior": "allow", "updatedInput": PLAN,
            "updatedPermissions": [{"type": "setMode", "mode": mode, "destination": "session"}],
        }


def test_keep_planning_denies_with_the_persons_input_or_the_fixed_line():
    noted = _decision(plan_decision(tool_input=PLAN, answer=PlanAnswer(decision="send_back", note="Split it out."),
                                    go_mode="default"))
    assert noted == {"behavior": "deny", "message": "Split it out."}
    bare = _decision(plan_decision(tool_input=PLAN, answer=PlanAnswer(decision="send_back"), go_mode="acceptEdits"))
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
        SetMode(mode="bypassPermissions")
    with pytest.raises(ValidationError):
        SetMode(mode="plan")
