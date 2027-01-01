"""The durable ask record shared by Factory's adapters, broker and views."""

from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self, get_args

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, TypeAdapter, ValidationError, model_validator

from cowork.coding.contracts import ReasoningEffort
from cowork.factory.linear_contracts import LinearCard, LinearWriteKind
from cowork.factory.contract import (
    ASK_ID_MAX_CHARS, ClaudeStartEffort, CodexEffort, EngineWithdrawal, KeptAction, KeptCut, ModelId, SendRecordReason,
    StartHarness, WorkItemChangeOutcome, WorkItemChangeRefusal,
)
from cowork.factory.measurement_contracts import EventSource
from cowork.factory.models import AskRow
from cowork.factory.permission_choices import PermissionChoice
from cowork.factory.permission_contracts import AgentFolder, AntonWriteApproval, EnginePermission
from cowork.factory.work_item_contracts import FlowAgent, SubSessionStart, WorkItemMode, WorkItemRepository, WorkKind
from cowork.harnesses.memory.registry import StandardSlot

Harness = Literal["claude_code", "codex_tab", "codex_engine", "anton"]
#: The two Codex harnesses: Codex · MindsHub on Code's engine, and a Codex tab in the user's terminal.
CODEX_HARNESSES: frozenset[Harness] = frozenset({"codex_engine", "codex_tab"})
#: The efforts each harness offers. A Codex engine's entry is None: it takes
#: the levels its model advertises in MindsHub's model listing, such as
#: ``none`` on some GPT models, so any effort of the ``ReasoningEffort`` shape
#: fits it here, and the engine task's creation checks the level against that
#: listing (``cowork.coding.reasoning.resolve_reasoning_effort``). Anton also uses the chosen model's
#: effort levels. Mirrored in cowork's
#: harnessOffers (src/shared/factory-contract.ts), which parseAskProposal
#: uses to refuse the same pairs.
_HARNESS_EFFORTS: dict[Harness, frozenset[str] | None] = {
    "claude_code": frozenset(get_args(ClaudeStartEffort)),
    "codex_tab": frozenset(get_args(CodexEffort)),
    "codex_engine": None,
    "anton": None,
}
_REASONING_EFFORT: TypeAdapter[str] = TypeAdapter(ReasoningEffort)


def harness_offers(*, harness: Harness, effort: str | None) -> bool:
    """Whether ``harness`` offers ``effort``. No effort, the harness's own default, fits every harness."""
    if effort is None:
        return True
    offered = _HARNESS_EFFORTS[harness]
    if offered is not None:
        return effort in offered
    try:
        _REASONING_EFFORT.validate_python(effort)
    except ValidationError:
        return False
    return True


AskKind = Literal[
    "permission", "question", "plan_review", "next_agent", "sign_off", "skill_stop", "reaches_people",
    "rule_proposal", "work_item_change", "memory_change", "session_close",
    "coordinator_replace", "coordinator_restart", "writer_reopen", "kept_ask", "repository_add",
]
#: Kinds that never hold their agent: it keeps working while they wait. A
#: ``session_close`` is an agent's own request to end, which the user confirms
#: or cancels in the Inbox (``cowork.factory.session_end``). A
#: ``writer_reopen`` is the tray's go to reopen an ended writer with a send's
#: notes, which only that send's Sent row shows (``cowork.factory.tray_reopen``).
#: A ``kept_ask`` copies an ask that a restart, a quit or the ten-minute limit
#: cut off, and its agent no longer waits on it (``cowork.factory.kept_asks``).
NONBLOCKING_ASK_KINDS = frozenset({"rule_proposal", "work_item_change", "memory_change", "session_close",
                                    "coordinator_replace", "coordinator_restart", "writer_reopen", "kept_ask"})


def opened_ahead(*, kind: str | None, source: str | None) -> bool:
    """Whether Cowork itself opened this ask of other people before its agent waits on it: the sub-issues' card,
    which opens when the user approves Build's split. Build keeps working while it waits, and only its call for one
    of the parts holds it later. A card that a tool call or a hook opened holds its agent, as its kind says."""
    return kind == "reaches_people" and source == "sidecar"


MemorySlot = Literal["profile", "rules", "lessons"]
#: A repository item is a fact an agent learned about one of its work item's
#: repositories; it lives in that repository's ``lessons`` slot.
MemoryScope = Literal["global", "project", "repository"]

#: The tray's reopen go shows on its Sent row alone. No Inbox, History or work item count lists it.
NOT_IN_INBOX = AskRow.kind != "writer_reopen"


Withheld = Literal["credential", "too_long", "unprintable"]


class GrantArgument(BaseModel):
    """One argument of a tool call, as the card shows it."""

    name: str
    value: str


class Grant(BaseModel):
    """What an Allow lets run, as the card shows it, and the lasting choices beside Allow once.

    Mirrored in cowork's src/renderer/cowork/factory/asks/types.ts."""

    type: Literal["command", "file_write", "network", "mcp_tool", "other"]
    tool_name: str | None = None
    command: str | None = None
    paths: list[str] = Field(default_factory=list)
    hosts: list[str] = Field(default_factory=list)
    #: Every argument of a tool call that the fields above don't name.
    arguments: list[GrantArgument] = Field(default_factory=list)
    #: The whole patch of a Codex file change.
    patch: str | None = None
    #: Why the card can't show the whole request, which only the agent's own prompt then answers: it may hold a
    #: credential, it is longer than a card keeps, or it holds characters the card can't show.
    withheld: Withheld | None = None
    #: The program a withheld command runs, so the card never names the tool alone.
    program: str | None = None
    choices: list[PermissionChoice] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_choice_for_each_decision(self) -> Self:
        if len({choice.decision for choice in self.choices}) != len(self.choices):
            raise ValueError("an answer names one choice")
        return self


class AskOption(BaseModel):
    """One choice of a question: the label an answer names, and what the agent said picking it does."""

    label: str
    description: str | None = None
    #: What the answer sends the agent for this choice, when it differs from the
    #: label: an Anton option's ``value``, which its chat's answer route takes.
    value: str | None = Field(default=None, exclude_if=lambda value: value is None)


class AskQuestion(BaseModel):
    text: str
    options: list[AskOption] = Field(default_factory=list)
    multi_select: bool = False
    #: Whether a typed answer is allowed beside the options. A question with
    #: options and ``is_other`` false takes one of its options only.
    is_other: bool = True
    #: The option the agent would pick, by its label, which ``ask_user`` alone carries. The card marks it, and
    #: Auto answers with it (``cowork.factory.auto_mode``).
    suggested: str | None = Field(default=None, exclude_if=lambda value: value is None)


class ProposedPart(BaseModel):
    label: str
    behavior: str
    low_hours: float = Field(ge=0)
    high_hours: float = Field(ge=0)
    repository_ids: list[str]
    effort: str | None = None


class StartOwnPicks(BaseModel):
    """Which of a Start's picks the user made in the Start box. The picks themselves also hold the defaults the box
    filled in, so their values can't say. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The harness, with Claude Code's sign-in.
    harness: StrictBool
    #: The model, which comes from its harness's menu, so it goes with ``harness``.
    model: StrictBool
    #: The effort, with Ultracode.
    effort: StrictBool

    @model_validator(mode="after")
    def _a_model_names_its_harness(self) -> Self:
        if self.model and not self.harness:
            raise ValueError("a picked model goes with its harness")
        if not (self.harness or self.effort):
            raise ValueError("own_picks names at least one pick; leave it out when the user made none")
        return self


class OwnEffort(BaseModel):
    """The effort and Ultracode the user picked in the Start box. Each change of kind lays them over the new row where
    it can take them, so a row that can't doesn't lose them for the next kind (``first_start._proposal_on_row``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effort: ReasoningEffort | None
    ultracode: StrictBool


#: Why Cowork offers to replace the coordinator. Mirrored by cowork's REPLACE_REASONS.
ReplaceReason = Literal["compacted", "second_start", "proposed"]


class Proposal(BaseModel):
    #: The predecessor's immutable session ID on a coordinator replacement.
    replaces: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Why a coordinator replacement's card opened. An open card keeps the reason it opened with, and every other
    #: proposal has none. Mirrored in cowork's parseAskProposal (src/renderer/cowork/factory/asks/types.ts).
    replace_reason: ReplaceReason | None = Field(default=None, exclude_if=lambda value: value is None)
    flow_agent: FlowAgent
    work_item_id: str | None = None
    work_kind: WorkKind | None = None
    # A resolved family follows the active sign-in until the user chooses a model.
    model_alias: ModelId | None = Field(default=None, exclude_if=lambda alias: alias is None)
    # The signed preview can no longer start as shown. Wait for the person to confirm the new pick.
    unavailable_suggested_model: bool = Field(default=False, exclude_if=lambda value: not value)
    start_line: str
    harness: Harness
    launch_mode: Literal["own_login", "mindshub"] | None = None
    model: ModelId | None = None
    #: An effort ``harness`` offers (``harness_offers``): a Codex engine's
    #: proposal holds any level its model advertises, and every other
    #: harness's holds one of its own set.
    effort: ReasoningEffort | None = None
    ultracode: bool = False
    repositories: list[WorkItemRepository] = Field(default_factory=list)
    branch: str | None = None
    working_folder: str
    recommendation: str | None = None
    checks: list[str] = Field(default_factory=list)
    #: The proposer's suggested picks, stored with the proposal. An agent's
    #: hand-off stores its suggestion in ``recommended_harness`` through
    #: ``recommended_ultracode``, with ``suggested_by``: the card shows it, the
    #: proposal opens on it, and the launch records it as its recommendation
    #: (``launches._recommended``). On the Start box's own proposal they are the
    #: coordinator's suggestion that the box or Plan's card opened on, kept at
    #: the click for the launch's record (``start_box._record_suggestion``). A
    #: coordinator's ``session_propose`` stores these with no ``suggested_by``,
    #: so no card shows them and no launch records them.
    recommended_harness: Harness | None = None
    recommended_model: ModelId | None = None
    #: An engine hand-off can inherit "none" or "minimal" even though agents cannot request those levels.
    recommended_effort: ReasoningEffort | None = None
    recommended_ultracode: bool | None = None
    recommended_mode: WorkItemMode | None = None
    parts_requested: int | None = Field(default=None, ge=1)
    part_label: str | None = None
    #: The coordinator session whose ``session_propose`` opened the ask, and
    #: its launch name, which the card shows as the proposer; None for every
    #: other proposal. The ask never waits on that session.
    proposed_by_session_id: str | None = None
    proposed_by_name: str | None = None
    #: The sidecar's own opening words of ``start_line`` on each harness the
    #: card can pick, which name the agent's skills only where they reach. A
    #: first agent's line is all the sidecar's words. When the user picks
    #: another harness, the card puts that harness's words in place of the
    #: shown harness's, so Start sends the line the agent gets. None for a
    #: proposal whose line no pick changes, such as a coordinator's. Mirrored
    #: in cowork's parseAskProposal (src/renderer/cowork/factory/asks/types.ts).
    start_line_heads: dict[StartHarness, str] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The agent whose hand-off suggested the picks this proposal opens on, which the card names beside its
    #: title. Its ``recommended_*`` fields then hold those picks in full, and ``harness``, ``model``, ``effort``
    #: and ``ultracode`` equal them. None for every other proposal. Mirrored in cowork's parseAskProposal.
    suggested_by: FlowAgent | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Which of this proposal's picks the user made in the Start box, on a Draft's first start while the coordinator
    #: prepares the work item: Plan's card, or PR review's once the kind changes to it. The card keeps those over the
    #: kind's row and the coordinator's suggestion, and so does a change of kind (``first_start.reopen_for_kind``).
    #: None where none of this proposal's picks is the user's, and on every other proposal. Mirrored in cowork's
    #: parseAskProposal.
    own_picks: StartOwnPicks | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The effort and Ultracode the user picked in the Start box, on the same proposals as ``own_picks``. They stay
    #: where the kind's row can't take them, so a later kind may take them again. The sidecar's own: the window reads
    #: ``own_picks``.
    own_effort: OwnEffort | None = Field(default=None, exclude_if=lambda value: value is None)
    #: What a sub-session's start fixed; None on every other agent's proposal.
    sub_session: SubSessionStart | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _only_a_sub_session_has_a_parent(self) -> Self:
        if (self.sub_session is not None) != (self.flow_agent == "sub_session"):
            raise ValueError("a sub-session's proposal, and no other, names its parent")
        return self

    @model_validator(mode="after")
    def _effort_fits_the_harness(self) -> Self:
        # The card reads the two together, so a pair it would refuse is refused when it is stored.
        if not harness_offers(harness=self.harness, effort=self.effort):
            raise ValueError("the proposal's harness offers no such effort")
        return self


class SuggestedPicks(BaseModel):
    """The picks an agent suggests for the next agent, as ``step_done``'s ``recommended_*`` fields hold them
    (``cowork.factory.suggested_picks``). A field left out keeps the pick the card opens on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    harness: StartHarness | None = None
    model: ModelId | None = None
    effort: ClaudeStartEffort | CodexEffort | None = None
    ultracode: bool | None = None

    @model_validator(mode="after")
    def _fits_a_named_harness(self) -> Self:
        if self.harness is not None:
            if not harness_offers(harness=self.harness, effort=self.effort):
                raise ValueError("the suggested harness offers no such effort")
            if self.ultracode and self.harness != "claude_code":
                raise ValueError("only Claude Code takes Ultracode")
        return self

    @property
    def empty(self) -> bool:
        return all(value is None for value in (self.harness, self.model, self.effort, self.ultracode))


#: What a Send back's next-agent ask does with the person's go (``Handoff.sent_back``).
SentBack = Literal["starts", "waits"]

#: The agent's own work that a Sign off leads to when it opens no next agent (``SignOffThen.goes_on``): its draft PR
#: requests, Plan's Linear ticket, or the agent's own next step, such as PR review's Post or Review's closing note. Mirrored in
#: cowork's ``src/renderer/cowork/factory/asks/types.ts``.
SignOffGoesOn = Literal["draft_pr", "linear_ticket", "own_work"]


class NextStagePick(BaseModel):
    """The picks the ask a Sign off opens would propose for the next agent, as the sign-off opened: the kind's
    opening with the signed-off agent's suggestion laid over it (``handoffs._suggestion``). The window's picks pill
    opens on them, and its one-click Start sends the pick the pill shows. Mode stays the work item's. Mirrored in
    cowork's ``src/renderer/cowork/factory/asks/types.ts``."""

    model_config = ConfigDict(extra="forbid")

    harness: Harness
    launch_mode: Literal["own_login", "mindshub"] | None = None
    model: ModelId | None = None
    effort: ReasoningEffort | None = None
    ultracode: bool = False
    model_alias: ModelId | None = Field(default=None, exclude_if=lambda alias: alias is None)


class SignOffThen(BaseModel):
    """What a sign-off's two answers lead to, as the sign-off opened (``handoffs.sign_off_then``), so the window names
    its buttons for them: Sign off opens ``next_agent``'s ask, or the agent's own work goes on (``goes_on``), and Send
    back runs ``send_back_to`` again, or is not offered when that is None. Sign off and Stop here compute it again from
    the work item as it stands, and a change opens the sign-off again with the new one and refuses the click
    (``handoff_answers``), so a click does what the button it lands on named. Mirrored in cowork's
    ``src/renderer/cowork/factory/asks/types.ts``."""

    model_config = ConfigDict(extra="forbid")

    next_agent: FlowAgent | None = None
    goes_on: SignOffGoesOn | None = None
    send_back_to: FlowAgent | None = None
    #: Set with ``next_agent``, and only with it (``handoffs.sign_off_then``).
    next_pick: NextStagePick | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The start line the ask a Sign off opens would propose, on each harness its picks can land on: the sidecar's
    #: opening words for ``next_agent``, as that ask's ``Proposal.start_line_heads`` holds them. A Sign off carries no
    #: note, so the ask's start line is the head for the harness it opens on. The window's picks menu shows the head
    #: for the harness its pill shows. Set with ``next_agent``, and only with it (``handoffs.sign_off_then``).
    next_start_line_heads: dict[StartHarness, str] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _one_way_on(self) -> Self:
        if (self.next_agent is None) == (self.goes_on is None):
            raise ValueError("a Sign off opens a next agent or lets the agent's own work go on: exactly one of the two")
        if self.next_pick is not None and self.next_agent is None:
            raise ValueError("only a Sign off that opens a next agent has picks for it")
        if self.next_start_line_heads is not None and self.next_agent is None:
            raise ValueError("only a Sign off that opens a next agent has a start line for it")
        return self


class Handoff(BaseModel):
    kind: Literal["next", "sign_off", "ended", "final", "plan"]
    flow_agent: FlowAgent
    report_written: bool
    redo_of: str | None = None
    report_digest: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: How many high findings Review reported open with its sign-off (``handoffs.StepDoneInput.open_high_findings``).
    #: Auto signs off Review only at zero (``auto_mode._sign_off``).
    open_high_findings: int | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The picks the agent suggested for the next agent with this sign-off, kept until the person's Sign off opens
    #: that agent's ask on them (``cowork.factory.handoffs``). None with no suggestion, and while "Suggest each
    #: agent's picks" is off.
    suggested: SuggestedPicks | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Set on a sign-off the person signed off when the sign-off opened no next agent, so the agent's own work goes on
    #: after it, on a harness Cowork has a sender for: Cowork sends the agent ``SIGN_OFF_LINE`` as the person's input
    #: (``cowork.factory.sign_off_line``). Also set on a Codex tab writer's plan the person approved or sent back with
    #: Keep planning, whose answer's line the window types into the tab (``cowork.factory.plan_line``).
    continue_line: bool = Field(default=False, exclude_if=lambda value: not value)
    #: The signed local draft still needs its own approved Linear issue before Plan can hand off.
    linear_ticket_due: bool = Field(default=False, exclude_if=lambda value: not value)
    #: The note the user typed with Send back, which Send back stores when it answers a sign-off, so the answered
    #: sign-off shows what the agent was asked to redo, or with Keep planning on a Codex tab writer's plan, which the
    #: agent reads with ``work_item_get``. It is never part of an opening.
    note: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Set on the next-agent ask a Send back opens for the agent's new attempt. ``starts`` while the Send back is the
    #: person's go: the ask opened on the sent-back attempt's own picks, so the window starts it at once with
    #: ``HandoffStart.by_send_back``. ``waits`` when the ask waits on the person's Start: the attempt's picks can't
    #: start again, or the ask opened again after its go (``ask_broker.reopen_launch_ask``).
    sent_back: SentBack | None = Field(default=None, exclude_if=lambda value: value is None)
    #: When the person's Send back opened this ask, set with ``sent_back``. The ask's ``opened_at`` moves at each
    #: reopen (``ask_broker.reopen_launch_ask``), so the window reads the Send back's time from here.
    sent_back_at: AwareDatetime | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Set on a sign-off ask when it opens, and again when the agent's report fills one the window opened or its answer
    #: finds it changed: what its Sign off and its Send back lead to (``SignOffThen``). None while the work item has no
    #: kind, and where the agent's own work would go on with no line from Cowork (``handoffs.sign_off_then``).
    then: SignOffThen | None = Field(default=None, exclude_if=lambda value: value is None)


class RuleItem(BaseModel):
    slot: MemorySlot
    text: str
    rule_kind: Literal["always", "never", "when"] | None = None
    decision: Literal["save", "edit", "drop"] | None = None
    quote: str | None = None
    quote_turn_id: str | None = None
    quote_at: AwareDatetime | None = Field(default=None, exclude_if=lambda value: value is None)
    scope: MemoryScope
    replaces: str | None = None
    replaces_kind: Literal["always", "never", "when"] | None = Field(default=None, exclude_if=lambda value: value is None)
    learned_by_anton: bool = False
    #: A repository fact's tier: the host and repository path, such as ``github.com/mindsdb/cowork-server``.
    repo: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The repository path's last segment, such as ``cowork-server``.
    repo_name: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The command the fact's evidence ran, as Cowork displays it.
    command: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The sequence of the ``tool.used`` event the fact cites; a Save copies that event beside the fact.
    evidence_seq: int | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _repository(self) -> Self:
        if (self.scope == "repository") != (self.repo is not None) or (self.repo is None) != (self.repo_name is None):
            raise ValueError("Only a repository fact names its repository")
        if self.scope == "repository" and self.slot != "lessons":
            raise ValueError("A repository fact is a lesson")
        return self


#: Where the changed file sits: a memory tier, a repository's facts, or the user's standards in Cowork's home.
#: Mirrored in cowork's parseAskProposal (src/renderer/cowork/factory/asks/types.ts).
MemoryChangeScope = Literal["global", "project", "managed", "repository", "standards"]


class MemoryChange(BaseModel):
    #: A ``StandardSlot`` exactly when ``scope`` is ``standards``.
    slot: MemorySlot | StandardSlot
    scope: MemoryChangeScope
    #: The repository tier's host and path, for the repository scope only.
    repo: str | None = Field(default=None, exclude_if=lambda value: value is None)
    external_version_id: str
    diff: str
    initial_snapshot: bool = False
    suspected_writer: str | None = None
    changed_at: AwareDatetime | None = None
    # The file is gone. Revert writes the comparison version back; Keep leaves it removed.
    removed: bool = Field(default=False, exclude_if=lambda value: not value)
    revert_pending: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="before")
    @classmethod
    def _journal_state(cls, data):
        if isinstance(data, dict) and data.get("pending_revert_at"):
            return {**data, "revert_pending": True}
        return data

    @model_validator(mode="after")
    def _standards_name_a_standard(self) -> Self:
        if (self.scope == "standards") != isinstance(self.slot, StandardSlot):
            raise ValueError("a standard changes only in the standards scope, and a memory slot only in a memory tier")
        return self


WorkItemChangeAction = Literal["set_kind", "set_priority", "combine", "split"]


class WorkItemChange(BaseModel):
    """One row of a coordinator's change card (``cowork.factory.change_proposals``). The answer fills ``outcome``,
    ``refusal``, ``before`` and ``undo`` (``cowork.factory.change_decisions``); an open card's rows hold none."""

    action: WorkItemChangeAction
    work_item_id: str
    target_id: str | None = None
    value: int | WorkKind | None = None
    reason: str
    selected: bool
    #: The work item's title, and the combine target's, when the coordinator proposed the row.
    title: str | None = None
    target_title: str | None = None
    outcome: WorkItemChangeOutcome | None = None
    #: Set on a ``refused`` row only.
    refusal: WorkItemChangeRefusal | None = None
    #: The field's value before the apply, which Undo sends back through the work item PATCH: a priority, or a
    #: kind of work, None for a work item that had no kind. None on a row that didn't apply.
    before: int | WorkKind | None = None
    #: Whether the applied row offers Undo: a priority row, and a kind row whose apply left the kind unfixed.
    undo: bool = False


#: The agents that call ``pr_create_draft``, as a draft PR ask names its asker. ``cowork.factory.draft_prs``'s
#: ``DRAFT_PR_AGENTS`` holds the same set, and a test checks that the two agree. Mirrored in cowork's
#: src/shared/factory-contract.ts (``DRAFT_PR_AGENTS`` and ``DraftPrAgent``).
DraftPrAgent = Literal["build", "debug", "review"]


#: What a draft PR's push or PR lacks on GitHub, which the user fixes: the Project's GitHub connection for the
#: repository, a working sign-in, the token's Contents, Workflows or Pull requests write permission, or the
#: organization's approval. ``cowork.factory.draft_pr_access`` words each one for the agent. Mirrored as
#: DRAFT_PR_MISSING in cowork's src/shared/factory-contract.ts, which words each one for the window.
DraftPrMissing = Literal["connection", "sign_in", "contents", "workflow", "pull_requests", "organization"]


class DraftPrFailure(BaseModel):
    """Why the user's Allow once didn't end with a PR on the work item: no push, no PR, or a PR Cowork couldn't link.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    #: What the user can fix on GitHub or in Project settings; None for any other failure.
    missing: DraftPrMissing | None = None
    #: Whole sentences for the user that stand alone and never speak to the agent, with any credential removed, such
    #: as one that quotes a failed push's first line from the remote. The window shows them as they are when
    #: ``missing`` is None, and its own words for ``missing`` otherwise.
    reason: str


class DraftPrTestsWithoutFailures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["passed", "not_run"]


class DraftPrFailedTests(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["failed"]
    #: The window reads the count as a JavaScript safe integer.
    failed_count: int = Field(gt=0, le=2**53 - 1)


#: The requesting agent's test report for this repository. Mirrored as DraftPrTestResult in cowork's
#: src/shared/factory-contract.ts.
DraftPrTestResult = Annotated[DraftPrTestsWithoutFailures | DraftPrFailedTests, Field(discriminator="status")]


class DraftPr(BaseModel):
    """What a draft PR ask's Allow once pushes and opens: ``head`` pushed to ``repo``, and a draft PR into ``base``
    whose title is ``title`` and whose body is ``body`` followed by ``published_body_tail``. When the branch already
    has an open or draft PR, the allow pushes ``head`` and returns that PR, whose title and body stay as they were.
    ``merge_after`` names the work item's PRs that merge first, as ``owner/name#number``. ``agent`` is the work item's
    agent that asks. Mirrored in cowork's src/shared/factory-contract.ts (``DraftPr``, read by ``readDraftPr``)."""

    repo: str
    head: str
    base: str
    title: str
    body: str
    merge_after: list[str] = Field(default_factory=list)
    agent: DraftPrAgent
    #: An omitted report leaves the outcome unknown, including on asks saved before agents could report tests.
    test_result: DraftPrTestResult | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The ``Depends-On:`` lines Cowork writes after the caller's body, with a blank line before them when the body
    #: isn't empty, exactly as GitHub gets them. ``pr_create_draft`` computes them before its ask opens, so a tab's
    #: hook, which opens its ask before the call, never holds any. Left off when empty.
    published_body_tail: str = Field(default="", exclude_if=lambda value: not value)
    #: Set on the answered ask when its Allow once didn't end with a PR on the work item. Left off until then.
    failure: DraftPrFailure | None = Field(default=None, exclude_if=lambda value: value is None)


class RepositoryAddRequest(BaseModel):
    """What a ``repository_add`` ask's Allow once adds to the work item: one of the Project's repositories, by its
    resource id, its name in Project settings and owner/name, and the agent's one-line reason
    (``cowork.factory.repository_asks``). Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid")

    resource_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    repo: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class KeptPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    shows: Literal["plan"] = "plan"
    #: The plan as the original stored it, already redacted and bounded by its opening (``prepare_opening``).
    plan: str
    #: True when the original's stored plan reached the bound its opening cut at: ``ASK_PLAN_MAX_CHARS`` for a
    #: Claude Code writer's own plan, ``MAX_SANITIZED_STRING_CHARS`` for any other. The opening's shared budget can
    #: cut a plan shorter than that, so a False reads "may be whole", and nothing gates on it.
    plan_truncated: bool


class KeptQuestions(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    shows: Literal["questions"] = "questions"
    #: The original's questions, in the shape every question card already reads.
    questions: list[AskQuestion] = Field(min_length=1)


class KeptDraftPrHead(BaseModel):
    """What a cut-off draft PR request named. No body, no tail and no commit: nothing here can be allowed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo: str
    head: str
    base: str
    title: str


class KeptDraftPr(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    shows: Literal["draft_pr"] = "draft_pr"
    draft_pr: KeptDraftPrHead


class KeptLinear(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    shows: Literal["linear_write"] = "linear_write"
    linear_kind: LinearWriteKind
    #: The original card's own summary line.
    summary: str


KeptShown = Annotated[KeptPlan | KeptQuestions | KeptDraftPr | KeptLinear, Field(discriminator="shows")]


class KeptAsk(BaseModel):
    """What a ``kept_ask`` card copies of the ask a cut closed, and what it offers (``cowork.factory.kept_asks``).
    Mirrored in cowork's src/renderer/cowork/factory/asks/types.ts (KeptAsk)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The original ask's id; the same value as ``AskRow.kept_from``.
    kept_from: str = Field(min_length=1, max_length=ASK_ID_MAX_CHARS)
    original_kind: Literal["plan_review", "question", "reaches_people"]
    #: When the original opened, which the card and the typed line name.
    original_opened_at: AwareDatetime
    cut: KeptCut
    shown: KeptShown
    #: Always holds ``dismiss``, and ``answer`` only on a question card the user's answer can't have reached.
    actions: list[KeptAction] = Field(min_length=1)
    #: With ``answer`` only: the most code points the typed text of all answers together may hold.
    answer_max_chars: int | None = Field(default=None, ge=1)
    #: The user sent the original an Inbox answer that its agent never confirmed. Such a card offers no ``answer``.
    answer_may_have_reached: bool = False
    #: Snapshot only, never in ``ask.opened``: the hold reason of the card's queued ``kept_ask`` send record while
    #: ``sent_at`` is set and the record is ``queued``. None otherwise.
    send_hold: SendRecordReason | None = Field(default=None, exclude_if=lambda value: value is None)


class AskOpening(BaseModel):
    """Fields known at open. The event never carries the user's eventual answer."""

    ask_id: str = Field(min_length=1)
    kind: AskKind
    skill_step_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    session_id: str | None = None
    work_item_id: str | None = None
    harness: Harness | None = None
    summary: str
    grant: Grant | None = None
    questions: list[AskQuestion] = Field(default_factory=list)
    plan: str | None = None
    estimate_text: str | None = Field(default=None, exclude_if=lambda value: value is None)
    parts: list[ProposedPart] = Field(default_factory=list)
    draft_message: str | None = None
    secret: bool = False
    rules: list[RuleItem] = Field(default_factory=list)
    messages_unchecked: bool = False
    memory_change: MemoryChange | None = None
    proposal: Proposal | None = None
    handoff: Handoff | None = Field(default=None, exclude_if=lambda value: value is None)
    changes: list[WorkItemChange] = Field(default_factory=list)
    files: list[str] = Field(default_factory=list)
    #: The ticket, sub-issues or update a Linear ask shows, on a ``reaches_people`` ask; None on every other ask.
    linear_write: LinearCard | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A draft PR ask's push and PR, on a ``reaches_people`` ask; None on every other ask.
    draft_pr: DraftPr | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The repository a ``repository_add`` ask adds to its work item; None on every other ask.
    repository_add: RepositoryAddRequest | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A ``kept_ask`` card's copy and offer; None on every other ask. ``AskOpenedData`` carries it, so the card's
    #: ``ask.opened`` names ``kept.kept_from``.
    kept: KeptAsk | None = Field(default=None, exclude_if=lambda value: value is None)
    answerable_in: list[Literal["inbox", "tab"]]
    opened_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    expires_at: AwareDatetime | None = None
    expiry_effect: Literal["model_told", "deny", "tab_dialog", "no_answer"] | None = None
    page_id: str | None = None
    line: int | None = Field(default=None, ge=1)
    item_key: str | None = None
    #: Anton's chat id on an Anton ask, and the Codex conversation a Codex tab writer's Plan ask opened in
    #: (``AskRow.conversation_id``).
    conversation_id: str | None = None
    question_id: str | None = None

    @model_validator(mode="after")
    def _library_item_has_a_location(self) -> Self:
        if any(value is not None for value in (self.page_id, self.line, self.item_key)):
            if self.kind != "question" or not self.page_id or not self.item_key:
                raise ValueError("a Library question identifies its page and item key")
        return self

    @model_validator(mode="after")
    def _kept_only_on_a_kept_card(self) -> Self:
        if (self.kind == "kept_ask") != (self.kept is not None):
            raise ValueError("a kept_ask card carries kept, and no other ask does")
        return self


class AskOpenedData(AskOpening):
    model_config = ConfigDict(frozen=True)
    state: Literal["open"] = "open"
    tool_name: str | None = None
    tool_use_id: str | None = None
    launch_failure_reason: str | None = None
    launch_failure_folder: str | None = None


#: Why an ask went back to its Terminal: ``still_asks`` while Claude Code
#: still shows the permission prompt the window's allow answered
#: (``cowork.factory.claude_agent_view``), until the prompt is gone, or when it
#: would keep showing it, as for an MCP tool whose server marks it
#: ``requiresUserInteraction``. Mirrored in cowork's
#: src/renderer/cowork/factory/asks/types.ts (``ASK_TERMINAL_REASONS``).
TerminalReason = Literal["still_asks"]


class PlanRestart(BaseModel):
    """The effort and Ultracode an approved plan's build runs at, where they differ from what the agent's
    process runs at (``cowork.factory.plan_picks``)."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    effort: ClaudeStartEffort
    ultracode: bool


class HookMatch(BaseModel):
    """The private mark that binds a hook-owned ask to its Claude Code dialog,
    stored as JSON in ``AskRow.hook_match``. Digests stand in for Claude Code's
    own ids, and the public ``Ask`` carries none of it but ``terminal_reason``."""

    model_config = ConfigDict(extra="allow")

    #: The seq of the launch whose hooks reported the dialog.
    launch: int
    conversation: str | None = None
    prompt: str | None = None
    form: str | None = None
    #: The digest of the requested tool and its input, for a permission request.
    input: str | None = None
    #: The hook or notification that reported the dialog.
    origin: str | None = None
    tool: str | None = None
    terminal_reason: TerminalReason | None = None
    #: When Claude Code's reminder of the prompt on screen reached the sidecar after the window's allow was sent, while
    #: this ask was the conversation's only open one. Claude Code sends that reminder only while a prompt still shows,
    #: so the agent list reads the prompt as this one's despite the reminder's hook (``claude_agent_view``).
    reminded_at: AwareDatetime | None = None
    #: When the shim of the Claude Code ``permission_prompt`` reminder that opened this card, or took over the agent
    #: list's card, started. Claude Code sends one such reminder per dialog, so a later one is of a new dialog
    #: (``cowork.factory.claude_permission_asks._of_new_dialog``).
    reminder_began: AwareDatetime | None = None
    #: A generic permission notification opened this card before a detailed
    #: report took it over (``cowork.factory.claude_permission_asks``).
    permission_notice: bool = False
    #: A detailed report replaced the card's first, generic label.
    enriched: bool = False
    #: The plan's approval changed its Effort or Ultracode row, so the call's PostToolUse stops the agent and the
    #: window starts its process again (``cowork.factory.plan_picks``).
    held: bool = False
    #: While ``held``: the note the user wrote on that approval, which the start again carries to the agent
    #: (``contract.HeldPlanGo.note``). A discarded hold clears it with ``held``.
    held_note: str | None = None
    #: While ``held``: the rows that approval asked for. They become the agent's picks in the write that
    #: finishes the ask as answered, so a hold that is discarded first changes no pick. A discarded hold
    #: clears them with ``held``.
    held_restart: PlanRestart | None = None
    reported_tool_id: str | None = None
    #: A subagent's or an in-process teammate's hook reported the dialog,
    #: not the writer's own turn.
    agent: bool = False
    #: The digest of that agent's id.
    agent_id: str | None = None
    #: The user's Esc or Ctrl+C rejected the dialog or stopped its turn (an
    #: Interrupt hook), so no key in the tab answered it.
    interrupted: bool = False
    #: The digest of the Codex thread whose call waits on the card's
    #: ``permission_request`` call, when the call named its thread
    #: (``cowork.factory.codex_permission_asks``). That thread's next sampling
    #: request closes a card the tab answers.
    thread: str | None = None
    #: A Codex tab's hook showed that the agent moved past the card while its
    #: sent answer waited on the bridge's receipt: the call's PostToolUse, its
    #: turn's Stop or Interrupt, or the writer's prompt of a new turn. A lost
    #: receipt then closes the card rather than returning it to the tab
    #: (``ask_broker._lose_hold``).
    moved_past: bool = False
    #: Its thread's next sampling request closed this Codex shell card before
    #: the PostToolUse of the command's run came. A command that outlasts its
    #: call reports its run in the PostToolUse of a later ``write_stdin``
    #: poll, which pairs with this card rather than with a newer card for the
    #: same command (``cowork.factory.codex_hook_adapter``).
    run_unreported: bool = False


class Ask(AskOpening):
    model_config = ConfigDict(from_attributes=True)
    state: Literal["open", "answered", "answered_in_tab", "withdrawn", "expired"] = "open"
    sent_at: AwareDatetime | None = None
    answered_at: AwareDatetime | None = None
    #: Where the answer came from. ``auto`` is Auto's answer (``cowork.factory.auto_mode``), which an open ask
    #: already carries while its sent answer waits on the agent's harness. None on every other open ask.
    answered_in: Literal["inbox", "tab", "auto"] | None = None
    decision: str | None = None
    memory_level: Literal["normal", "warning", "critical"] | None = None
    answer_chars: int | None = Field(default=None, ge=0)
    answer_text: str | None = None
    waited_seconds: float | None = Field(default=None, ge=0)
    refused_at: AwareDatetime | None = None
    launch_failure_reason: str | None = None
    #: The Project's extra folder that stopped the last go, with ``launch_failure_reason`` ``extra_folder_unavailable``
    #: (``LaunchFailedRequest.folder``). None with every other reason, and when desktop main couldn't name it.
    launch_failure_folder: str | None = None
    #: Read from the row's private hook mark (``terminal_reason``), never stored as its own column.
    terminal_reason: TerminalReason | None = None

    @model_validator(mode="after")
    def _answer_text_belongs_to_a_library_item(self) -> Self:
        if self.answer_text is not None and (
            self.kind != "question" or not self.page_id or not self.item_key or self.secret
        ):
            raise ValueError("only a Library open item keeps its answer text")
        return self


class PlanPicks(BaseModel):
    """What a Claude Code writer's own plan ask shows in its Effort and Ultracode rows
    (``cowork.factory.plan_picks``). Mirrored in cowork's src/renderer/cowork/factory/asks/types.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The level the agent's process runs at; None when its launch passed none and no turn has reported one.
    running_effort: ClaudeStartEffort | None
    running_ultracode: bool
    #: The plan's own suggestion. Both are None when its last line names none, and while "Suggest each
    #: agent's picks" is off.
    suggested_effort: ClaudeStartEffort | None = None
    suggested_ultracode: bool | None = None


class AutoAnswer(BaseModel):
    """The answer Auto gives one open ask (``cowork.factory.auto_mode``). Mirrored in cowork's
    src/renderer/cowork/factory/asks/types.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: ``start`` starts the next agent on the pick and start line the ask's proposal opened on. ``plan_accepted``
    #: approves the plan for the process as it runs: Auto never restarts an agent.
    decision: Literal["start", "sign_off", "plan_accepted", "approve_review_edits", "answer"]
    #: ``answer`` only: the option the agent suggested.
    option: str | None = Field(default=None, exclude_if=lambda value: value is None)


#: The most a stored launch check may hold once encoded, its detail included.
LAUNCH_CHECK_MAX_BYTES = 4096
#: The most launch checks one accepted Replace or one hold keeps.
LAUNCH_CHECKS_MAX = 32


class LaunchCheck(BaseModel):
    """One of desktop main's launch checks as the window showed it. Mirrors cowork's ``LaunchCheck`` in
    src/shared/factory-launch-checks.ts, whose every variant carries a code, a level and, for some, a detail.
    Desktop main compares an accepted warning with a fresh one field by field, so the detail comes back as sent."""

    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    level: Literal["refusal", "wait", "warning"]
    detail: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _fits(self) -> "LaunchCheck":
        # Encoding also refuses a value the store's own write couldn't encode.
        if len(self.model_dump_json().encode()) > LAUNCH_CHECK_MAX_BYTES:
            raise ValueError("launch_check_too_large")
        return self


#: The most repository checkouts one accepted Replace keeps, and the longest path. Mirrors cowork's
#: ``CODEX_CHECKOUTS_MAX`` and ``CHECKOUT_PATH_MAX_CHARS`` in src/shared/factory-launch.ts.
CODEX_CHECKOUTS_MAX = 64
CHECKOUT_PATH_MAX_CHARS = 4096


class CodexCheckout(BaseModel):
    """A repository checkout a Codex tab's checks read, as the Replace click checked it. Mirrors cowork's
    ``CodexCheckout`` in src/shared/factory-launch.ts, whose ``isCheckoutPath`` this path passes too."""

    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=CHECKOUT_PATH_MAX_CHARS)
    base_ref: str | None = Field(default=None, min_length=1, max_length=1024)
    include_copy: bool = False

    @model_validator(mode="after")
    def _checkout_path(self) -> "CodexCheckout":
        path = self.path
        if "\0" in path or not (path.startswith("/") or path == "~" or path.startswith("~/")) or ".." in path.split("/"):
            raise ValueError("invalid_checkout_path")
        return self


class AcceptedChecks(BaseModel):
    """What a Replace click accepted: the warnings it showed, the skill graph's warning revision, and on a Codex
    tab the checkouts its checks read. Desktop main launches the successor with exactly these (cowork's
    ``LaunchOptions.acknowledgedWarnings``, ``skillWarningRevision`` and ``codexCheckouts``), so a warning the click
    never showed holds the start."""

    model_config = ConfigDict(extra="forbid")
    acknowledged_warnings: list[LaunchCheck] = Field(default_factory=list, max_length=LAUNCH_CHECKS_MAX)
    skill_warning_revision: str | None = Field(default=None, min_length=1, max_length=128)
    codex_checkouts: list[CodexCheckout] = Field(default_factory=list, max_length=CODEX_CHECKOUTS_MAX)

    @model_validator(mode="after")
    def _warnings_only(self) -> "AcceptedChecks":
        if any(check.level != "warning" for check in self.acknowledged_warnings):
            raise ValueError("only_warnings_are_accepted")
        return self


class ReplaceHold(BaseModel):
    """Why desktop main started no successor for an accepted Replace. ``checks`` when a launch check refused,
    waited, or warned with a warning the click didn't accept, with those checks; otherwise the launcher's own
    refusal code, such as ``go_refused`` with its ``go``, or ``launch_failed`` with its ``reason``."""

    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    go: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    reason: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    checks: list[LaunchCheck] = Field(default_factory=list, max_length=LAUNCH_CHECKS_MAX)


class ReplaceStart(BaseModel):
    """``AskRow.replace_start`` on an accepted Replace."""

    accepted: AcceptedChecks
    #: The owner's newest event seq when the Replace was sent. A note counts as written for this Replace only when
    #: its ``resume_card.written`` event comes after it, so no clock decides "written after the click".
    sent_seq: int = Field(ge=0)
    hold: ReplaceHold | None = None
    held_at: AwareDatetime | None = None


# Mirrored by AutoStartHold in Cowork's factory/asks/types.ts.
AutoStartHold = Literal["kind_own_login", "kind_anton_outside_mindshub"]


class OpenAsk(Ask):
    #: A replacement waiting for the incumbent's handoff has no action for the user yet.
    coordinator_writing: bool = Field(default=False, exclude_if=lambda value: not value)
    #: An accepted Replace whose note is written and whose successor desktop main starts: no action for the user.
    coordinator_starting: bool = Field(default=False, exclude_if=lambda value: not value)
    #: An accepted Replace whose successor's start desktop main held, and why, for the Inbox row.
    replace_hold: ReplaceHold | None = Field(default=None, exclude_if=lambda value: value is None)
    rule_publication_pending: bool = Field(default=False, exclude_if=lambda value: not value)
    opened_seq: int = 0
    project_id: str
    #: In org mode, the person whose agent or window opened the ask; left out on the desktop.
    author_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The ask is another person's, and the words that person typed were left out of it
    #: (``hidden_prompts``). An ask that held none says nothing.
    prompt_hidden: bool = Field(default=False, exclude_if=lambda value: not value)
    #: Who opened the ask: ``engine`` for a Codex engine's own approval or
    #: question, ``mcp`` for an agent's ``ask_user`` call, and so on.
    source: EventSource
    agent_name: str | None
    #: A Library page question's page title, for its card's "From the finding <title>" line; None for every other ask.
    page_title: str | None = Field(default=None, exclude_if=lambda value: value is None)
    repeatedly_asking: bool
    repeatedly_asking_until: AwareDatetime | None
    #: Whether an older open ask of the same agent holds this one in the Inbox: ``queue_blocked_by`` names one.
    queue_blocked: bool
    #: The ``ask_id`` of the older open ask of the same agent that holds this one in the Inbox, its holder
    #: (``ask_broker.ask_holders``), or None when nothing holds it. The same snapshot lists the holder. The answer
    #: route refuses an answer to a held ask with ``older_ask_open`` (``AskBroker.require_oldest``), but a
    #: next-agent card, whose agent keeps working, takes its answer. Mirrored in cowork's
    #: src/renderer/cowork/factory/asks/types.ts.
    queue_blocked_by: str | None = None
    #: When an ask in ``recent_expired_asks`` expired, one in ``recent_restarted_asks`` was withdrawn, or one in
    #: the answer history closed (``cowork.factory.schemas.AnswerHistory``); an open ask sends none.
    closed_at: AwareDatetime | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The reason an ask in ``recent_restarted_asks`` was withdrawn, from its closing event.
    #: The answers route also names page answers in ``schemas.AnsweredAsk``.
    withdrawal_reason: EngineWithdrawal | None = Field(default=None, exclude_if=lambda value: value is None)
    # A next-agent ask with a work item carries both of these, whatever its proposal's harness, since its card
    # lets the user switch harness; ``cowork.factory.snapshot`` says when either is None.
    #: The agent's setting on the Codex engine, from its Code Project's mode as the snapshot reads it. It holds for a
    #: Codex engine run only, so Auto keys on the harness that will run, not on this field being present. None for
    #: every other ask, and when the Project can't be read.
    permission: EnginePermission | None = None
    #: The folder the agent would work in first on Claude Code, for the desktop to read the Claude settings
    #: there. None for every other ask, and when the sidecar can't name the folder: preparing it would refuse,
    #: the repository has no checkout on this computer, or the Project can't be read.
    agent_folder: AgentFolder | None = None
    #: Whether the project's hosted Claude settings skip asks. None if unreadable or unrelated to this ask.
    claude_mindshub_skips_asks: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A next-agent ask only: how Anton's write approval holds an Anton agent's writes for the person
    #: (``anton_harness.settings.anton_write_approval``). Auto starts any Anton agent only while it holds every
    #: write. None if unreadable or unrelated to this ask.
    anton_write_approval: AntonWriteApproval | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A Claude Code writer's own open plan ask only: its Effort and Ultracode rows.
    plan_picks: PlanPicks | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The answer Auto gives this open ask, which the window sends marked ``by_auto``. None for an ask that
    #: waits on the user.
    auto: AutoAnswer | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A kind row selected a personal sign-in, or Anton whose current provider is outside MindsHub.
    auto_start_hold: AutoStartHold | None = Field(default=None, exclude_if=lambda value: value is None)
    #: This hand-off used the personal row after skipping a project override.
    auto_start_hold_personal_row: bool = Field(default=False, exclude_if=lambda value: not value)


def ask_row(*, ask: Ask, user_id: str, project_id: str, source: str) -> AskRow:
    # JSON columns can hold nested dates (a proposal's repository). The
    # actual timestamp columns must reach SQLAlchemy as aware datetimes.
    dates = {"opened_at", "expires_at", "sent_at", "answered_at", "refused_at"}
    return AskRow(
        **ask.model_dump(mode="json", exclude=dates | {"terminal_reason"}),
        **ask.model_dump(include=dates),
        user_id=user_id, project_id=project_id, source=source,
        # The column carries the unique index and the snapshot's check for a kept original.
        kept_from=ask.kept.kept_from if ask.kept is not None else None,
    )


def terminal_reason(*, row: AskRow) -> TerminalReason | None:
    """The reason the row's private hook mark gives for sending the ask back to its Terminal."""
    return HookMatch.model_validate(row.hook_match).terminal_reason if row.hook_match is not None else None


def ask_from_row(*, row: AskRow) -> Ask:
    return Ask.model_validate(row).model_copy(update={"terminal_reason": terminal_reason(row=row)})


def proposal_of(*, row: AskRow) -> Proposal | None:
    """The stored proposal of a next-agent ask, read as its model; None for an ask that carries none."""
    return None if row.proposal is None else Proposal.model_validate(row.proposal)


def draft_pr_of(*, row: AskRow) -> DraftPr | None:
    """The stored push and PR of a draft PR ask, read as its model; None for an ask that carries none."""
    return None if row.draft_pr is None else DraftPr.model_validate(row.draft_pr)


def linear_kind_of(*, row: AskRow) -> LinearWriteKind | None:
    """What a Linear ask writes: the ticket, the sub-issues or an update; None for every other ask."""
    return None if row.linear_write is None else row.linear_write["kind"]
