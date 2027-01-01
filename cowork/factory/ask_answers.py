"""Validate a window answer against the question or permission it will resolve."""

from __future__ import annotations

import posixpath
import re
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, model_validator

from cowork.coding.redaction import REDACTED, redact_text, sanitize
from cowork.factory.ask_records import Ask, AskKind, AskQuestion, Grant, PlanRestart, Withheld, ask_from_row
from cowork.factory.contract import ASK_PLAN_MAX_CHARS, START_DRAFT_MAX_CHARS, AskNoteText
from cowork.factory.models import AskRow
from cowork.factory.permission_choices import PermissionDecisionName


class AskError(Exception):
    def __init__(self, *, status_code: int, body: dict) -> None:
        self.status_code = status_code
        self.body = body
        super().__init__(str(body))


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class PermissionAnswer(_Body):
    """A person's answer to a permission ask. ``decision`` is Allow once, Deny or one of the ask's own choices.

    ``note`` is what the agent should do instead. It reaches the agent with the deny, and the ask stores only its
    length."""

    decision: PermissionDecisionName
    note: AskNoteText | None = None

    @model_validator(mode="after")
    def _only_a_deny_explains(self) -> PermissionAnswer:
        if self.note is not None and self.decision != "deny":
            raise ValueError("only a deny tells the agent what to do instead")
        return self


class AnswerItem(_Body):
    index: int = Field(ge=0)
    values: list[str] = Field(default_factory=list)
    text: str | None = None

    @model_validator(mode="after")
    def _one_answer(self) -> AnswerItem:
        if bool(self.values) == (self.text is not None) or (self.text is not None and not self.text.strip()):
            raise ValueError("Choose options or give an answer")
        if len(set(self.values)) != len(self.values):
            raise ValueError("Each option may be selected once")
        return self


class QuestionAnswer(_Body):
    answers: list[AnswerItem] = Field(min_length=1)
    #: The window sends Auto's answer, not a click's (``cowork.factory.auto_mode``).
    by_auto: StrictBool = Field(default=False, exclude_if=lambda value: not value)


class ReachesPeopleAnswer(_Body):
    """The go on a write that other people see. ``allow_once`` is the card's go; a draft PR ask takes
    ``allow_once`` or ``deny`` only, with no note, and so does a ``repository_add`` ask, whose go adds the
    repository to the work item."""

    decision: Literal["allow_once", "deny", "send_back"]
    note: str | None = None


class LinearTicketAnswer(ReachesPeopleAnswer):
    """The go on a Linear ticket's card: the whole text the person read, with their edits. The limits are on
    ``linear_contracts.LinearDraft``, so a text past them gets its own refusal (``linear_writes.answer_linear``).

    ``story_version`` is the version of the User story that the card showed (``LinearTicketCard.story_version``). An
    answer that names another one, or none, is refused with ``linear_changed``, since the person's text may be an
    edit of a text the User story no longer holds."""

    title: str
    description: str
    story_version: int | None = None


class PlanAnswer(_Body):
    """A person's answer to a Claude Code agent's plan (its ExitPlanMode): Approve plan, or Keep planning.

    ``note`` is the input the person added. Keep planning sends it to the agent with the deny. After an approval,
    the desktop types it as the user's next prompt, which is journaled as any prompt is. The ask stores the
    note's length, and the note itself only on an approval that holds the agent, in the ask's private mark
    (``HookMatch.held_note``), for the start again to carry.

    ``restart`` is the Effort and Ultracode the build runs at, which the window sends with a click's approval only
    when one of them differs from what the agent's process runs at. An approval that carries it holds the agent:
    the plan's PostToolUse stops it, and the window starts its process again with them once the agent has the
    approval. Rows equal to what the process runs at restart nothing. Auto approves a plan as shown and never
    restarts the agent, so a body marked ``by_auto`` carries no ``restart``."""

    decision: Literal["plan_accepted", "send_back"]
    note: AskNoteText | None = None
    restart: PlanRestart | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The window sends Auto's approval, not a click's (``cowork.factory.auto_mode``).
    by_auto: StrictBool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _only_an_approval_restarts(self) -> "PlanAnswer":
        if self.decision != "plan_accepted" and (self.restart is not None or self.by_auto):
            raise ValueError("only an approval restarts the agent, and Auto only approves")
        if self.by_auto and self.restart is not None:
            raise ValueError("Auto approves a plan as shown and never restarts the agent")
        return self


class KeptDismiss(_Body):
    """Dismiss on a kept card (``kept_ask``). Its Ask again and Answer go through a ``kept_ask`` send record
    (``cowork.factory.kept_asks``), or, for a Codex engine agent, through the answer route as
    ``send_record_contracts.KeptLine`` (``cowork.factory.engine_kept_line``)."""

    decision: Literal["dismiss"]


WindowAnswer = PermissionAnswer | QuestionAnswer | ReachesPeopleAnswer | PlanAnswer


class ValidAnswer(NamedTuple):
    body: WindowAnswer
    decision: str | None
    answer_chars: int | None
    page_text: str | None


#: The longest answer to a Library page's question, in code points. It goes onto the page as one line.
PAGE_ANSWER_MAX_CHARS = 10_000


def invalid_answer() -> AskError:
    # Pydantic's errors can contain the text a user typed.
    return AskError(status_code=422, body={"detail": "Invalid answer for this ask"})


def _usable_details(values: list[str]) -> bool:
    return bool(values) and all(value.strip() and REDACTED not in value and "[truncated]" not in value for value in values)


def actionable_grant(grant: Grant | None) -> bool:
    """Whether the card shows everything an Allow lets run."""
    if grant is None or grant.withheld is not None:
        return False
    if grant.type == "file_write":
        return _usable_details(grant.paths)
    if grant.type == "network":
        return _usable_details(grant.hosts)
    if grant.type == "command":
        return _usable_details([grant.command or ""])
    # A tool's grant names at least one argument or path, so one that left them out never reads as the whole call.
    return _usable_details([grant.tool_name or ""]) and (bool(grant.arguments) or _usable_details(grant.paths))


#: The most text one grant puts on a card, in code points: a command, a patch and every argument together. The same
#: bound as an agent's own plan, which a person also reads whole before the go.
GRANT_MAX_CHARS = ASK_PLAN_MAX_CHARS
_PROGRAM = re.compile(r"[\w.+-]{1,64}")


def _program(command: str | None) -> str | None:
    """The name of the program a command starts with, or None when its first words don't name one plainly."""
    for word in (command or "").split():
        if re.match(r"\w+=", word):
            # An assignment before the program, which can hold a credential.
            continue
        name = posixpath.basename(word)
        return name if _PROGRAM.fullmatch(name) else None
    return None


def withheld_grant(*, grant: Grant, why: Withheld) -> Grant:
    """The grant without the request's own text: what kind of request it is, the program or tool, and why it is hidden."""
    return Grant(type=grant.type, tool_name=grant.tool_name, withheld=why, program=_program(grant.command))


def _holds_credential(grant: Grant) -> bool:
    # A sensitive name makes any value a credential, as ``sanitize`` reads the key of a payload.
    if any(sanitize({item.name: "value"}) != {item.name: "value"} for item in grant.arguments):
        return True
    texts = [grant.tool_name, grant.command, grant.patch, *grant.paths, *grant.hosts,
             *(item.value for item in grant.arguments)]
    return any(text is not None and redact_text(text) != text for text in texts)


def _shown_grant(grant: Grant) -> Grant:
    """The grant as the card keeps it.

    A request that may hold a credential, or is longer than a card keeps, loses its text, so only the agent's own
    prompt answers it. A choice whose own text may hold one is left out, and Allow once and Deny stay."""
    if grant.withheld is None:
        texts = [grant.command, grant.patch, *grant.paths, *grant.hosts, *(item.value for item in grant.arguments)]
        if _holds_credential(grant):
            grant = withheld_grant(grant=grant, why="credential")
        elif sum(len(text) for text in texts if text is not None) > GRANT_MAX_CHARS:
            grant = withheld_grant(grant=grant, why="too_long")
    choices = [choice for choice in grant.choices
               if all(redact_text(text) == text for text in choice.keeps)]
    return grant.model_copy(update={"choices": choices})


_DISPLAY_FIELDS = {
    "summary", "grant", "questions", "plan", "parts", "draft_message", "rules", "memory_change",
    "proposal", "changes", "files", "draft_pr", "linear_write", "estimate_text", "repository_add",
}


#: The dialogs a Claude Code agent's hook raises as asks: a permission prompt, an AskUserQuestion or an MCP
#: server's form, and an ExitPlanMode.
CLAUDE_DIALOG_KINDS: frozenset[AskKind] = frozenset({"permission", "question", "plan_review"})


def claude_dialog(*, row: AskRow) -> bool:
    """Whether a Claude Code agent's hook raised the stored ask for one of its own dialogs, which the agent's
    Terminal shows and answers too (``CLAUDE_DIALOG_KINDS``). Cowork's own asks carry a hand-off or another
    source."""
    return (row.harness == "claude_code" and row.source == "hook" and row.handoff is None
            and row.kind in CLAUDE_DIALOG_KINDS)


def hook_question_texts(*, row: AskRow) -> list[str] | None:
    """The question texts of a Claude Code agent's own question, its AskUserQuestion, for a close confirm to name it
    as its card does, or None for every other ask. An MCP server's form is a Claude Code question that holds no
    questions, so it keeps its summary."""
    if not (claude_dialog(row=row) and row.kind == "question" and row.questions):
        return None
    return [AskQuestion.model_validate(question).text for question in row.questions]


def hook_plan(*, row: AskRow) -> bool:
    """Whether the stored ask is a Claude Code agent's own plan, its ExitPlanMode. Cowork's own plan asks carry a
    hand-off and take their answer on the hand-off route (``cowork.factory.handoff_answers``)."""
    return claude_dialog(row=row) and row.kind == "plan_review"


def _plan_opening(*, ask: Ask) -> bool:
    """Whether the opening ``ask`` is a Claude Code agent's own plan. An opening has no source until the broker
    stores it. Only the agent's hook opens a Claude Code plan with no hand-off, so its row is a ``hook_plan``."""
    return ask.kind == "plan_review" and ask.harness == "claude_code" and ask.handoff is None


#: The hand-offs of Start work whose ask shows its draft as the summary: the sign-off the draft is submitted for,
#: and the next agent's ask Cowork opens with that draft once the person answers the sign-off.
_START_DRAFT_HANDOFFS = frozenset({"sign_off", "next"})


def shows_start_draft(*, ask: Ask) -> bool:
    """Whether the opening ``ask``'s summary is Start work's draft: the summary of Start work's sign-off, of the
    next agent's ask a Sign off opens with the signed draft, of the fresh Start work a Send back offers with the
    sent-back draft, and of each of those when the window opened or reopened it. Start work's ended card shows
    Cowork's own line, and every other agent's hand-off shows a summary."""
    return (ask.handoff is not None and ask.handoff.flow_agent == "start_work"
            and ask.handoff.kind in _START_DRAFT_HANDOFFS)


def prepare_opening(*, ask: Ask, tool_name: str | None = None) -> Ask:
    """Bound and redact the durable display, preserving identity and the separately owned answer fields."""
    grant = ask.grant
    if grant is not None and tool_name and grant.type in ("mcp_tool", "other"):
        grant = grant.model_copy(update={"tool_name": tool_name})
        ask = ask.model_copy(update={"grant": grant})
    # A Claude Code agent's own plan is one text the person reads whole before the go, so it takes its own bound
    # and none of the other fields' budget. Cowork's own plan asks keep the bound their step_done summary states.
    own_plan = _plan_opening(ask=ask)
    # Start work's draft is likewise one text the person reads whole before the sign-off, with its own bound.
    start_draft = shows_start_draft(ask=ask)
    whole = ({"plan"} if own_plan else set()) | ({"summary"} if start_draft else set())
    if ask.linear_write is not None:
        whole.add("linear_write")
    if grant is not None:
        # A command or a patch is likewise read whole before the go, within the grant's own bound.
        whole.add("grant")
    original = ask.model_dump(mode="json", include=_DISPLAY_FIELDS - whole)
    display = sanitize(original)
    if start_draft:
        display["summary"] = redact_text(ask.summary)[:START_DRAFT_MAX_CHARS]
    if ask.linear_write is not None:
        # Each field has its own model bound. A whole ticket often exceeds the generic log-string limit.
        card = ask.linear_write.model_dump(mode="json")
        def redacted(value):
            if isinstance(value, str):
                return redact_text(value)
            if isinstance(value, dict):
                return {key: redacted(part) for key, part in value.items()}
            if isinstance(value, list):
                return [redacted(part) for part in value]
            return value
        display["linear_write"] = redacted(card)
    if grant is not None:
        display["grant"] = _shown_grant(grant).model_dump(mode="json")
    identity = ask.model_dump(exclude=_DISPLAY_FIELDS)
    try:
        safe = Ask.model_validate({**identity, **display})
    except ValidationError:
        # A truncated nested model can lack required fields. Keep its identity and a safe native fallback.
        return Ask.model_validate({**identity, "summary": display.get("summary", ""), "answerable_in": ["tab"]})
    if own_plan and ask.plan is not None:
        safe.plan = redact_text(ask.plan)[:ASK_PLAN_MAX_CHARS]
    if safe.secret or (
        safe.kind == "permission" and not actionable_grant(safe.grant)
    ) or (safe.kind == "question" and original["questions"] != display.get("questions")) or (
        # A draft PR ask's card shows in full what its Allow once may publish: the push, and the title and the body
        # with its tail for a PR the allow opens. A PR already open on the branch keeps its own title and body.
        safe.kind == "reaches_people" and (
            safe.linear_write != ask.linear_write if ask.linear_write is not None else
            safe.draft_pr is None or original["draft_pr"] != display.get("draft_pr")
        )
    ) or (
        # A repository ask's card shows in full what its Allow once adds and why.
        safe.kind == "repository_add" and (
            safe.repository_add is None or original["repository_add"] != display.get("repository_add")
        )
    ) or (
        # A Claude Code agent's own plan is answered only when it shows whole: redaction or the length cut
        # changed none of it.
        own_plan and (not safe.plan or safe.plan != ask.plan)
    ):
        safe.answerable_in = ["tab"]
        if safe.grant is not None:
            safe.grant.choices = []
    if safe.kind == "question" and "inbox" in safe.answerable_in:
        if not safe.questions and safe.summary.strip() and safe.summary == ask.summary:
            safe.questions = [AskQuestion(text=safe.summary)]
        if not safe.questions or any(not prompt.text.strip() for prompt in safe.questions):
            safe.answerable_in = ["tab"]
    return safe


def validate_answer(*, row: AskRow, body: object) -> ValidAnswer:
    ask = ask_from_row(row=row)
    try:
        if ask.kind == "permission":
            if not actionable_grant(ask.grant):
                raise invalid_answer()
            permission = PermissionAnswer.model_validate(body)
            offered = {choice.decision for choice in ask.grant.choices} if ask.grant is not None else set()
            if permission.decision not in {"allow_once", "deny", *offered}:
                raise invalid_answer()
            return ValidAnswer(permission, permission.decision,
                               len(permission.note) if permission.note is not None else None, None)
        if ask.kind == "reaches_people":
            # A draft PR ask takes Allow once or Deny. A Linear ask has its own answers (linear_writes.answer_linear).
            go = ReachesPeopleAnswer.model_validate(body)
            if ask.draft_pr is None or ask.secret or go.decision == "send_back" or go.note is not None:
                raise invalid_answer()
            return ValidAnswer(go, go.decision, None, None)
        if ask.kind == "repository_add":
            # Allow once adds the repository to the work item, and Deny adds nothing. Neither tells the agent more.
            go = ReachesPeopleAnswer.model_validate(body)
            if ask.repository_add is None or ask.secret or go.decision == "send_back" or go.note is not None:
                raise invalid_answer()
            return ValidAnswer(go, go.decision, None, None)
        if hook_plan(row=row) and not ask.secret:
            plan = PlanAnswer.model_validate(body)
            return ValidAnswer(plan, plan.decision, len(plan.note) if plan.note is not None else None, None)
        if ask.kind != "question" or ask.secret:
            raise invalid_answer()
        question = QuestionAnswer.model_validate(body)
        # JSON decoders can return lone surrogates that a local adapter or SQLite
        # cannot encode. Reject them before the broker reserves the answer.
        for item in question.answers:
            if item.text is not None:
                item.text.encode("utf-8")
    except (ValidationError, UnicodeEncodeError):
        raise invalid_answer() from None

    by_index = {item.index: item for item in question.answers}
    if sorted(by_index) != list(range(len(ask.questions))) or len(by_index) != len(question.answers):
        raise invalid_answer()
    choices = []
    texts = []
    for index, prompt in enumerate(ask.questions):
        item = by_index[index]
        if not prompt.multi_select and len(item.values) > 1:
            raise invalid_answer()
        if any(value not in {option.label for option in prompt.options} for value in item.values):
            raise invalid_answer()
        if item.text is not None and prompt.options and not prompt.is_other:
            raise invalid_answer()
        choices.extend(item.values)
        if item.text is not None:
            texts.append(item.text)
    page_text = None
    if ask.page_id is not None:
        # The answer goes under the page's item as one line, so it needs words and a bounded length.
        page_text = "\n".join(texts)
        if not page_text.split() or len(page_text) > PAGE_ANSWER_MAX_CHARS:
            raise invalid_answer()
    return ValidAnswer(
        question,
        ", ".join(choices) if choices else None,
        sum(map(len, texts)) if texts else None,
        page_text,
    )
