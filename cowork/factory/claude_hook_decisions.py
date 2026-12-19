"""Claude Code's PermissionRequest hook answer, and the two dialogs whose answer completes the tool's input.

Claude Code applies an allow for AskUserQuestion or ExitPlanMode only when it carries ``updatedInput``: without
it, Claude Code keeps its own dialog on screen. So every allow here echoes the tool's original input, with the
answers added for a question.
"""

from __future__ import annotations

from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from cowork.factory.ask_answers import PlanAnswer, QuestionAnswer
from cowork.factory.ask_records import AskOption, AskQuestion, PlanRestart
from cowork.factory.contract import GoMode
from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS, FlowAgent
from cowork.factory.worktree_edit_rules import RULE_TOOL, WorktreeEditRules

#: What Keep planning tells the agent when the person added no input.
KEEP_PLANNING = "Keep planning: the user did not approve this plan."

#: The tool a Claude Code agent asks its questions with, and the summary its question's ask stores. cowork's
#: src/shared/factory-contract.ts mirrors it as ``CLAUDE_QUESTION_TOOL``.
QUESTION_TOOL: Final = "AskUserQuestion"

#: The two tools whose dialog an Inbox answer completes.
DIALOG_TOOLS = frozenset({QUESTION_TOOL, "ExitPlanMode"})


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, frozen=True)


class AllowedRule(_Output):
    tool_name: str = Field(alias="toolName")
    #: None for a whole tool, which is how Claude Code allows an MCP tool.
    rule_content: str | None = Field(default=None, alias="ruleContent")


class AddRules(_Output):
    type: Literal["addRules"] = "addRules"
    #: ``ask`` keeps a path inside an allowed folder asking, since Claude Code applies an ask rule first.
    behavior: Literal["allow", "ask"] = "allow"
    destination: Literal["session"] = "session"
    rules: list[AllowedRule] = Field(min_length=1)


class AddDirectories(_Output):
    type: Literal["addDirectories"] = "addDirectories"
    directories: list[str] = Field(min_length=1)
    destination: Literal["session"] = "session"


class SetMode(_Output):
    type: Literal["setMode"] = "setMode"
    mode: GoMode
    destination: Literal["session"] = "session"


#: What an allow changes in the agent. Every change ends with the agent's session: Claude Code writes the other
#: destinations to a settings file, which a card never does.
PermissionUpdate = AddRules | AddDirectories | SetMode


class PermissionDecision(_Output):
    behavior: Literal["allow", "deny"]
    updated_input: dict[str, JsonValue] | None = Field(default=None, alias="updatedInput")
    updated_permissions: list[PermissionUpdate] | None = Field(default=None, alias="updatedPermissions")
    message: str | None = None
    #: On a deny, stops the agent's turn, as No does in Claude Code's own prompt. Claude Code then drops a message.
    interrupt: Literal[True] | None = None

    @model_validator(mode="after")
    def _fits_the_behavior(self) -> Self:
        if self.behavior == "deny" and (self.updated_input is not None or self.updated_permissions is not None):
            raise ValueError("a deny changes neither the input nor the permissions")
        if self.behavior == "allow" and (self.message is not None or self.interrupt is not None):
            raise ValueError("only a deny tells the agent a message or stops it")
        if self.message is not None and self.interrupt is not None:
            raise ValueError("Claude Code drops the message of a deny that stops the agent")
        return self


class PermissionRequestOutput(_Output):
    hook_event_name: Literal["PermissionRequest"] = Field(default="PermissionRequest", alias="hookEventName")
    decision: PermissionDecision


class HookAnswer(_Output):
    """The JSON a PermissionRequest hook prints for Claude Code. Codex 0.173.0 reads the same shape
    (``cowork.factory.codex_permission_asks.codex_decision``)."""

    hook_specific_output: PermissionRequestOutput = Field(alias="hookSpecificOutput")

    @classmethod
    def of(cls, decision: PermissionDecision) -> HookAnswer:
        return cls(hookSpecificOutput=PermissionRequestOutput(decision=decision))

    def body(self) -> dict[str, JsonValue]:
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


class StopAnswer(_Output):
    """The JSON a PostToolUse hook prints to stop Claude Code once the tool ran. Claude Code 2.1.337 to 2.1.349 shows
    "PostToolUse:<tool> hook stopped Claude" with ``stopReason`` under it, ends the turn and does no more work."""

    continue_: Literal[False] = Field(default=False, alias="continue")
    stop_reason: str = Field(alias="stopReason")

    def body(self) -> dict[str, JsonValue]:
        return self.model_dump(mode="json", by_alias=True)


def restart_stop(*, flow_agent: FlowAgent, restart: PlanRestart) -> StopAnswer:
    """The stop that answers the PostToolUse of a plan whose approval changed its Effort or Ultracode row: the
    agent has the approval and goes idle, and the window starts its process again with ``restart``
    (``cowork.factory.plan_picks``)."""
    return StopAnswer(stopReason=(
        f"Restarting {FLOW_AGENT_LABELS[flow_agent]} on effort {restart.effort} with Ultracode "
        f"{'on' if restart.ultracode else 'off'}."
    ))


class _ToolInput(BaseModel):
    # Claude Code's own input: unknown fields stay, since an allow echoes the whole input back.
    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ClaudeOption(_ToolInput):
    label: str
    description: str | None = None


class ClaudeQuestion(_ToolInput):
    question: str
    header: str | None = None
    options: list[ClaudeOption] = Field(default_factory=list)
    multi_select: bool = Field(default=False, alias="multiSelect")


class AskUserQuestionInput(_ToolInput):
    questions: list[ClaudeQuestion] = Field(min_length=1)


class ExitPlanModeInput(_ToolInput):
    plan: str


def _question_input(tool_input: dict[str, JsonValue]) -> AskUserQuestionInput | None:
    """The questions, when an answer keyed by each question's text can reach every one of them."""
    try:
        parsed = AskUserQuestionInput.model_validate(tool_input)
    except ValidationError:
        return None
    texts = [question.question for question in parsed.questions]
    if len(set(texts)) != len(texts) or any(not text.strip() for text in texts):
        return None
    for question in parsed.questions:
        labels = [option.label for option in question.options]
        # A multi-select answer joins its labels with ", ", so a label holding that separator reads as two.
        if len(set(labels)) != len(labels) or (question.multi_select and any(", " in label for label in labels)):
            return None
    return parsed


def _card_questions(*, parsed: AskUserQuestionInput) -> list[AskQuestion]:
    """Each question as the card shows it. Claude Code's own dialog always offers a typed answer beside the options."""
    return [
        AskQuestion(
            text=question.question, multi_select=question.multi_select, is_other=True,
            options=[AskOption(label=option.label, description=option.description) for option in question.options],
        )
        for question in parsed.questions
    ]


def ask_questions(tool_input: dict[str, JsonValue]) -> list[AskQuestion] | None:
    """The card's questions for an AskUserQuestion input, or None when the Inbox can't answer it."""
    parsed = _question_input(tool_input)
    if parsed is None:
        return None
    return _card_questions(parsed=parsed)


def question_display(*, tool_input: dict[str, JsonValue]) -> list[AskQuestion]:
    """Every question of an AskUserQuestion input as Claude Code sent it, for the card to show when only the tab can
    answer it: a blank or repeated text, a repeated label and a multi-select label holding ", " included. An empty
    list when the input isn't an AskUserQuestion's. Only ``ask_questions`` decides whether the Inbox answers it."""
    try:
        parsed = AskUserQuestionInput.model_validate(tool_input)
    except ValidationError:
        return []
    return _card_questions(parsed=parsed)


def plan_text(tool_input: dict[str, JsonValue]) -> str | None:
    """The plan an ExitPlanMode input shows, or None when it carries none."""
    try:
        plan = ExitPlanModeInput.model_validate(tool_input).plan
    except ValidationError:
        return None
    return plan if plan.strip() else None


def question_fits(*, tool_input: dict[str, JsonValue], answer: QuestionAnswer) -> bool:
    """Whether ``answer`` answers each question once: with one of its labels, any of them for a multi-select
    question, or typed text, which Claude Code's own dialog takes for every question."""
    parsed = _question_input(tool_input)
    if parsed is None or sorted(item.index for item in answer.answers) != list(range(len(parsed.questions))):
        return False
    for item in answer.answers:
        question = parsed.questions[item.index]
        labels = {option.label for option in question.options}
        if any(value not in labels for value in item.values) or (len(item.values) > 1 and not question.multi_select):
            return False
    return True


def question_decision(*, tool_input: dict[str, JsonValue], answer: QuestionAnswer) -> HookAnswer:
    """The allow that answers every question: one label, the picked labels joined with ", " in the
    options' order, or the typed text, keyed by each question's text. ``answer`` fits the questions
    (``question_fits``)."""
    questions = AskUserQuestionInput.model_validate(tool_input).questions
    answers: dict[str, JsonValue] = {}
    for item in sorted(answer.answers, key=lambda item: item.index):
        question = questions[item.index]
        answers[question.question] = item.text if item.text is not None else ", ".join(
            option.label for option in question.options if option.label in item.values
        )
    return HookAnswer.of(PermissionDecision(behavior="allow", updated_input={**tool_input, "answers": answers}))


def plan_decision(
    *, tool_input: dict[str, JsonValue], answer: PlanAnswer, go_mode: GoMode, edit_rules: WorktreeEditRules,
) -> HookAnswer:
    """Approve plan: an allow that ends plan mode in ``go_mode``, or for Auto's approval in ``default`` where
    ``go_mode`` is ``acceptEdits``, which Auto never sets. An agent that started in auto mode goes back to it on
    either approval, since it ran in that mode before its plan. The user's own approval also adds ``edit_rules``, the writer's worktree rules under
    Ask in the Inbox (``worktree_edit_rules``), which are empty for any other agent. Auto's adds none: Auto never
    grants a permission. An approval that changed the Effort or Ultracode row gets the same allow, and the call's
    PostToolUse then stops the agent (``restart_stop``) so the window can start its process again with them. Keep
    planning: a deny with the person's input."""
    if answer.decision == "plan_accepted":
        mode: GoMode = "default" if answer.by_auto and go_mode == "acceptEdits" else go_mode
        updates: list[PermissionUpdate] = [SetMode(mode=mode)]
        if edit_rules.allow and not answer.by_auto:
            updates += [
                AddRules(behavior="allow", rules=[AllowedRule(toolName=RULE_TOOL, ruleContent=rule) for rule in edit_rules.allow]),
                AddRules(behavior="ask", rules=[AllowedRule(toolName=RULE_TOOL, ruleContent=rule) for rule in edit_rules.ask]),
            ]
        return HookAnswer.of(PermissionDecision(
            behavior="allow", updated_input=dict(tool_input), updated_permissions=updates,
        ))
    return HookAnswer.of(PermissionDecision(behavior="deny", message=answer.note or KEEP_PLANNING))
