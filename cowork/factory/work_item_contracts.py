"""Factory work-item records and the fields callers can set."""

import uuid
from datetime import date
from typing import Annotated, Literal, Self, get_args
from urllib.parse import urlsplit

from pydantic import AfterValidator, AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from cowork.factory.library_links import is_storable
from cowork.factory.source_text import strip_hidden_characters


FlowAgent = Literal["start_work", "build", "review", "debug", "answer", "pr_review", "coordinator", "sub_session"]
#: Each flow agent's label, as the Inbox shows it. Mirrored in cowork's
#: factoryInbox ``agents.<flow_agent>`` strings.
FLOW_AGENT_LABELS: dict[FlowAgent, str] = {
    "start_work": "Plan", "build": "Build", "review": "Review", "debug": "Debug", "answer": "Answer",
    "pr_review": "PR review", "coordinator": "Coordinator", "sub_session": "Session",
}
#: The agents that write no code: each starts in a detached worktree, so its session has no branch.
#: Mirrored as NO_CODE_FLOW_AGENTS in cowork's src/shared/factory-contract.ts.
NO_CODE_AGENTS: frozenset[FlowAgent] = frozenset({"start_work", "answer", "pr_review", "coordinator"})
#: The agents that write code on the work item's branch. Each plans before it builds. cowork's writesCode
#: (src/shared/factory-worktree.ts) takes the same three.
WRITERS: frozenset[FlowAgent] = frozenset({"build", "debug", "review"})
#: The agents that work in a detached worktree of their own and never hold the branch's folder. A sub-session is
#: one, though it may commit there for its parent to cherry-pick, so it is in neither NO_CODE_AGENTS nor WRITERS.
#: Mirrored as DETACHED_FLOW_AGENTS in cowork's src/shared/factory-contract.ts.
DETACHED_AGENTS: frozenset[FlowAgent] = NO_CODE_AGENTS | {"sub_session"}
#: The agents that can run a stage of a work item. The coordinator works on none, and a sub-session works beside
#: the agent the user started it from.
STAGE_AGENTS: frozenset[FlowAgent] = frozenset(get_args(FlowAgent)) - {"coordinator", "sub_session"}
#: The agents whose first start makes the work item's branch. cowork's
#: CODE_FIRST_FLOW_AGENTS (src/shared/factory-contract.ts) holds the same two.
CODE_FIRST_AGENTS: frozenset[FlowAgent] = frozenset({"build", "debug"})
WorkKind = Literal[
    "feature", "small_fix", "debug", "pr_review", "pr_fix", "refactor", "tests", "docs",
    "dependency_update", "security", "ops", "architecture", "general",
]
#: The kind whose one agent, Review, works on the head branch of a PR the user opened. Its Review
#: takes that branch at its first start, as Build and Debug make theirs.
PR_FIX: WorkKind = "pr_fix"


def flow_agents(work_kind: WorkKind | None) -> tuple[FlowAgent, ...]:
    """The agents a kind of work runs, in order."""
    if work_kind is None:
        # Until its kind arrives, a work item's flow is Start work alone, which picks the kind.
        return ("start_work",)
    if work_kind == "pr_review":
        return ("pr_review",)
    if work_kind == PR_FIX:
        return ("review",)
    if work_kind == "general":
        return ("start_work", "answer")
    return ("start_work", "debug" if work_kind == "debug" else "build", "review")


def makes_branch(*, flow_agent: FlowAgent, work_kind: WorkKind | None) -> bool:
    """Whether this agent's first start takes the work item's branch: Build's and Debug's new one, or the PR's
    head for a Fix my PR Review. cowork's makesBranch (src/shared/factory-branch.ts) answers the same."""
    return flow_agent in CODE_FIRST_AGENTS or (flow_agent == "review" and work_kind == PR_FIX)


WorkItemState = Literal["draft", "in_progress", "done", "dropped", "combined"]
#: The states a finished work item ends in: every state but the two open ones.
CLOSED_WORK_ITEM_STATES: frozenset[WorkItemState] = frozenset(get_args(WorkItemState)) - {"draft", "in_progress"}
Priority = Annotated[int, Field(strict=True, ge=0, le=4)]
NonemptyText = Annotated[str, Field(min_length=1)]


def _calendar_date(value: object) -> date:
    """A due date is a calendar date in the window, including across time zones."""
    if type(value) is date:
        return value
    if isinstance(value, str):
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    raise ValueError("use a calendar date in YYYY-MM-DD form")


CalendarDate = Annotated[date, BeforeValidator(_calendar_date)]


class WorkItemFields(BaseModel):
    model_config = ConfigDict(extra="forbid")


#: How many levels of sub-sessions nest under an agent. Mirrored in cowork's src/shared/factory-contract.ts.
SUB_SESSION_MAX_DEPTH = 10


class SubSessionLink(WorkItemFields):
    """Where a sub-session came from, fixed at its start. People see it as "Session 1". It names the agent at the top
    of its tree and the numbers down to it, so its names read the same once a parent is hidden or its records are deleted. Mirrored in cowork's
    src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    parent_session_id: NonemptyText
    #: The agent at the top, however deep this one is: ``build`` for a session under a session of Build's.
    root_agent: FlowAgent
    #: The numbers from the top down to it: ``[1, 3]`` for Session 3, started from Session 1. A work item numbers its
    #: sessions once, in start order, so no two share a number.
    numbers: Annotated[tuple[Annotated[int, Field(ge=1)], ...], Field(min_length=1, max_length=SUB_SESSION_MAX_DEPTH)]
    #: Claude Code only: the parent's conversation this one starts as a copy of. None starts a new conversation.
    fork_of: str | None = None
    #: Whether it may change files in its own folder: only when its parent may write the work item's branch.
    may_write: bool

    @model_validator(mode="after")
    def _starts_under_a_stage(self) -> Self:
        if self.root_agent not in STAGE_AGENTS:
            raise ValueError("a sub-session starts under a stage's agent")
        return self

    @property
    def session_titles(self) -> tuple[str, ...]:
        """The English names of the sessions from the top of its tree down to it, its own last."""
        return tuple(f"Session {number}" for number in self.numbers)

    @property
    def title(self) -> str:
        """Its English name, as the findings page's heading and the agents' own text use it. The window translates."""
        return self.session_titles[-1]

    @property
    def parent_title(self) -> str:
        """The parent's English name, from the link alone, since the parent may be gone."""
        return self.session_titles[-2] if len(self.numbers) > 1 else FLOW_AGENT_LABELS[self.root_agent]


class SubSessionStart(WorkItemFields):
    """What the start of a sub-session fixed, stored on its next-agent ask's proposal (``cowork.factory.sub_sessions``).
    The sidecar's own: the window reads ``link``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    link: SubSessionLink
    #: The commit its folder of each repository is made at, by the repository's resource id. Empty when the work item
    #: selects no repository.
    commits: dict[str, NonemptyText]
    #: Where the quoted passage starts and ends in the first prompt, both counted back from the prompt's end.
    passage_from_end: tuple[int, int] | None = None
    #: The length of the user's note, which ends the first prompt.
    note_chars: int = Field(default=0, ge=0)
    #: The digest of the window's request, so a second send of the same request answers this start.
    request_digest: NonemptyText
    #: The parent's private folder, which a sub-session with an empty one of its own reads. Empty in every other case.
    read_folders: list[NonemptyText] = Field(default_factory=list)


class CloseHandoff(WorkItemFields):
    """The signed hand-off the window offers to close. The page's fallback after Not now has no open ask."""

    session_id: NonemptyText
    sign_off_seq: int = Field(strict=True, gt=0)
    next_agent: FlowAgent
    handoff_seq: int | None = Field(strict=True, gt=0)


class SourceLink(WorkItemFields):
    provider: Literal["linear", "github"]
    ref: NonemptyText
    url: NonemptyText
    #: GitHub numbers issues and pull requests from one sequence, so ``ref`` alone can't tell them apart. Left out
    #: when it is ``issue``, so a source stores and sends as it did before pull requests counted.
    #: Mirrored in cowork's SourceLink (src/shared/factory-contract.ts).
    kind: Literal["issue", "pull_request"] = Field(default="issue", exclude_if=lambda value: value == "issue")


class Origin(WorkItemFields):
    page_id: str | None = None
    session_id: str | None = None
    url: str | None = None
    line: int | None = None
    #: ``coordinator`` when the project's coordinator added the work item with ``work_item_create``
    #: (``cowork.factory.start_box.add_coordinator_work_item``), whose ``session_id`` the origin names. Only that tool writes
    #: it: the window's capture refuses it (``TodoCapture``). Left out when empty, so an origin stores and sends as
    #: it did before. Mirrored as added_by in cowork's src/renderer/cowork/factory/workItems.ts.
    added_by: Literal["coordinator"] | None = Field(default=None, exclude_if=lambda value: value is None)


class RepositorySelection(WorkItemFields):
    resource_id: NonemptyText
    base_branch: str | None = None


class WorkItemRepository(WorkItemFields):
    resource_id: str
    repo: str
    base_branch: str
    branch_created_at: AwareDatetime | None = None
    #: The repository's facts tier as ``host/owner/path``, lowercased, such as ``github.com/mindsdb/cowork-server``:
    #: the name an outside edit's ``memory_change.repo`` and Memories' list give it. The sidecar stores the tier the
    #: Project's repository named when the work item selected it, and answers it while the Project's repository still
    #: names that tier. None when the Project no longer holds the repository, or its remote names no tier or another
    #: one, on another host or at another path. Mirrored as tier_key in cowork's src/renderer/cowork/factory/workItems.ts.
    tier_key: str | None = None


class ConfirmedWorktree(WorkItemFields):
    """The repository and branch this session took, and when checkout or handover succeeded."""

    repo: NonemptyText
    branch: NonemptyText
    confirmed_at: AwareDatetime


class Part(WorkItemFields):
    label: str
    behavior: str
    repository_ids: list[str]
    low_hours: float
    high_hours: float
    session_id: str | None = None
    branch: str | None = None
    ticket_ref: str | None = None
    state: Literal["proposed", "running", "done", "failed", "merged", "dropped"]
    agent_step: str | None = None
    #: Why a failed part stopped, in one line such as "2 tests fail on a 503"; None on every other part.
    failure: str | None = None


PullRequestState = Literal["draft", "open", "merged", "closed"]
PullRequestCI = Literal["pending", "passing", "failing", "none"]
PullRequestLink = Literal["branch", "user"]


class PullRequestRef(WorkItemFields):
    repo: str
    number: int
    branch: str
    session_id: str
    linked_by: PullRequestLink
    merge_after: list[str]
    state: PullRequestState
    ci: PullRequestCI


class SavedPrompt(WorkItemFields):
    text: str
    session_id: str
    saved_at: AwareDatetime


#: A to-do is the person's own note of work: a Draft no agent works on until Start makes it a work item.
ItemType = Literal["work_item", "todo"]
#: A work item's mode: Manual waits on the person for every ask, and Auto answers what it may
#: (``cowork.factory.auto_mode``). It also sets the permission mode each Claude Code agent of the work item starts
#: in: Manual starts it in Claude Code's ``default`` mode, and Auto in its ``auto`` mode on a model that runs it
#: (``first_start.claude_permission``).
WorkItemMode = Literal["manual", "auto"]

#: Who a work item's title came from, which only the sidecar reads. ``person``: someone typed it, so nothing replaces
#: it. ``text``: Factory made it from the Start's text or an agent wrote it, so the first source's title or the ticket
#: Plan creates may replace it. ``source``: it is a source's own title, or the source has none to give, so only the
#: ticket Plan creates may replace it.
TitleFrom = Literal["person", "text", "source"]


class WorkItem(WorkItemFields):
    id: str
    item_type: ItemType = "work_item"
    title: NonemptyText
    state: WorkItemState = "draft"
    flow_step: FlowAgent | None = "start_work"
    agent_step: str | None = None
    project_id: NonemptyText
    sources: list[SourceLink] = Field(default_factory=list)
    origin: Origin | None = None
    repositories: list[WorkItemRepository] = Field(default_factory=list)
    work_kind: WorkKind | None = None
    #: Whether the kind is fixed: a kind the user picked, in the Start box once Start work started or with Change
    #: on a started work item, or an agent's pick once the agent after Start work started. An agent's pick that
    #: isn't fixed yet takes the user's Change.
    work_kind_fixed: bool = False
    owner_user_id: NonemptyText
    session_ids: list[str] = Field(default_factory=list)
    parts_requested: int | None = None
    parts: list[Part] = Field(default_factory=list)
    branch: str | None = None
    prs: list[PullRequestRef] = Field(default_factory=list)
    priority: Priority = 0
    due: CalendarDate | None = None
    notes_page_id: str | None = None
    #: The shared findings record. Older stored events and to-dos can omit it.
    findings_page_id: str | None = None
    mode: WorkItemMode = "manual"
    prompts: list[SavedPrompt] = Field(default_factory=list)
    combined_into: str | None = None
    combined_from: list[str] = Field(default_factory=list)
    snoozed_until: AwareDatetime | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    closed_reason: Literal["done", "dropped"] | None = None
    #: The open state a dropped work item left, which its Reopen gives back. None unless the work item is dropped.
    dropped_from: Literal["draft", "in_progress"] | None = None
    pending_close: Literal["merge", "cleanup"] | None = None
    outcome: Literal["open", "accepted", "abandoned", "merged", "combined"] = "open"
    finished_at: AwareDatetime | None = None
    #: The Done row's measured time and first upper bound appear together at Close and clear on Reopen.
    took_hours: float | None = Field(default=None, ge=0)
    first_estimate_high_hours: float | None = Field(default=None, ge=0)


#: How much Plan runs for: ``lean`` at the lowest effort the model takes from ``low`` up with Ultracode off,
#: ``thorough`` at the kind's row's effort, or the highest the model takes below it, with the row's Ultracode.
#: Mirrored in cowork's src/shared/factory-contract.ts.
Depth = Literal["lean", "thorough"]
#: The most characters a suggestion's reason keeps, one sentence.
SUGGESTION_REASON_MAX_CHARS = 300
#: The most characters ``work_item_suggest``'s notes keep. Plan's start line quotes them, and one part of ``work_item_get``
#: holds them beside the work item's other fields.
SUGGESTION_NOTES_MAX_CHARS = 4_000
#: What the coordinator read to pick a work item's repositories: the ticket, the user's Start text or the project's
#: Context. Mirrored in cowork's src/shared/factory-contract.ts as REPOSITORIES_FROM.
RepositoriesFrom = Literal["ticket", "start_text", "context"]
#: What became of the repositories a coordinator's suggestion names: they are the work item's, or its list stays because
#: the user changed it, because the user's Start stands on it, or because its branch or its PR fixes it.
RepositoriesOutcome = Literal["applied", "user_changed", "started", "fixed"]


class CoordinatorSuggestion(WorkItemFields):
    """A work item's or a to-do's suggestion, as the window reads it and ``work_item_get`` answers it. Mirrored in
    cowork's src/shared/factory-contract.ts."""

    #: None where the coordinator suggests no kind, as on a work item that has one.
    work_kind: WorkKind | None
    #: A model id the default harness's model menu listed when it was stored; None where it equals the kind's row.
    model: str | None
    #: None where its effort and Ultracode equal the kind's row's.
    depth: Depth | None
    #: One plain sentence on what the work changes, which the card shows as what Plan will do.
    reason: str
    #: The coordinator's name, as Agents shows it, such as ``coord-auth``.
    coordinator_name: str
    #: The resource ids of the repositories the coordinator picked, in its order; None where it picked none. The
    #: sidecar sets them as the work item's repositories while the user hasn't changed them
    #: (``coordinator_suggestions.store_suggestion``).
    repositories: list[str] | None = None
    #: What the pick came from; None with no pick.
    repositories_from: RepositoriesFrom | None = None
    stored_at: AwareDatetime


class WorkItemSummary(WorkItemFields):
    """One line of a coordinator's work-item list."""

    id: str
    #: ``todo`` for a to-do, which runs no agent until the person's Start makes it a work item.
    item_type: ItemType
    title: str
    state: WorkItemState
    flow_step: FlowAgent | None
    #: The step the work item's agent last reported, such as ``code``, which
    #: the UI reads with ``flow_step`` as "Build · Code".
    agent_step: str | None
    work_kind: WorkKind | None
    priority: Priority
    #: The work item's asks still waiting on the user.
    open_asks: int
    #: Whether the coordinator stored a suggestion for it (``work_item_suggest``), which ``work_item_get`` reads.
    suggested: bool


class WorkItemCreate(WorkItemFields):
    """A draft with no explicit repository selection inherits its Project's repositories."""

    title: NonemptyText
    text: str | None = None
    work_kind: WorkKind | None = None
    sources: list[SourceLink] = Field(default_factory=list)
    repositories: list[RepositorySelection] | None = None
    priority: Priority = 0
    due: CalendarDate | None = None


#: The most characters a to-do's typed note or quoted selection may hold.
TODO_TEXT_MAX_CHARS = 20_000
#: The most characters a to-do's title may hold as sent, the Library's title limit (``LIBRARY_MAX_TITLE_CHARS``),
#: since the title also names the to-do's note page. Mirrored as TODO_TITLE_MAX in cowork's
#: src/shared/factory-contract.ts.
TODO_TITLE_MAX_CHARS = 512
#: A Linear identifier the capture may look up, such as ``NW-128``.
TICKET_REF_PATTERN = r"^[A-Z][A-Z0-9]{0,9}-[1-9][0-9]{0,8}$"
#: The most ticket-like words a capture sends for its Linear lookup.
TICKET_REFS_MAX = 3
#: The most characters an origin's page or session id may hold.
ORIGIN_ID_MAX_CHARS = 128
#: The most characters an origin's web address may hold.
ORIGIN_URL_MAX_CHARS = 2048
#: Each refusal the to-do routes and a to-do's Start answer for the to-do itself. Mirrored as TODO_REFUSALS in
#: cowork's src/shared/factory-contract.ts.
TODO_REFUSALS: tuple[str, ...] = ("not_removable", "not_a_draft_todo", "not_a_todo", "origin_page_unknown")
#: Each ``LibraryError`` code a to-do's Start can meet while it saves the Start text as the to-do's note, which
#: the Start answers as 409 ``{"reason": code}``: a note file replaced by a link, unreadable, not text or over the
#: size limit (``library._keep_outside_edit_before_save``), and a base version the note doesn't have
#: (``library._save_as_user``). Mirrored as TODO_NOTE_REFUSALS in cowork's src/shared/factory-contract.ts.
TODO_NOTE_REFUSALS: tuple[str, ...] = (
    "page_file_link", "page_file_unreadable", "page_file_not_text", "page_file_too_large", "invalid_argument",
)


def _todo_title(title: str) -> str:
    """A to-do's title on one line with no hidden characters, as ``normalize_source_title``
    (``cowork.factory.source_page_body``) makes a source page's title: every control, bidi and Unicode tag character
    dropped, and every run of whitespace, line ends included, one space."""
    normalized = " ".join(strip_hidden_characters(text=title).split())
    if not normalized:
        raise ValueError("a to-do's title needs visible text")
    return normalized


TodoTitle = Annotated[str, Field(min_length=1, max_length=TODO_TITLE_MAX_CHARS), AfterValidator(_todo_title)]
TicketRef = Annotated[str, Field(pattern=TICKET_REF_PATTERN)]


class TodoCapture(WorkItemFields):
    """The window's capture of a to-do: a Draft with no agent, its note and where it came from."""

    title: TodoTitle
    project_id: str
    note: Annotated[str, Field(max_length=TODO_TEXT_MAX_CHARS)] | None = None
    quote: Annotated[str, Field(max_length=TODO_TEXT_MAX_CHARS)] | None = None
    #: One source: a Library page and its line, an agent's session, or a web address.
    origin: Origin | None = None
    priority: Priority = 0
    due: CalendarDate | None = None
    #: The ticket-like words of the title, in order. The capture links the first one the Project's Linear team
    #: names (``cowork.factory.todos.ticket_source``).
    ticket_refs: Annotated[list[TicketRef], Field(max_length=TICKET_REFS_MAX)] | None = None

    @field_validator("origin")
    @classmethod
    def _one_source(cls, origin: Origin | None) -> Origin | None:
        """A capture's origin names exactly one source, within its bounds. The rules hold here, where a capture
        writes an origin, so a work item's read never fails on an origin stored before them."""
        if origin is None:
            return None
        if origin.added_by is not None:
            raise ValueError("only the coordinator's work_item_create marks a work item as the coordinator's")
        if sum(value is not None for value in (origin.page_id, origin.session_id, origin.url)) != 1:
            raise ValueError("an origin names one source: a page, a session or a web address")
        if any(len(value) > ORIGIN_ID_MAX_CHARS for value in (origin.page_id, origin.session_id) if value is not None):
            raise ValueError(f"an origin's page or session id holds at most {ORIGIN_ID_MAX_CHARS} characters")
        if not all(is_storable(text=value) for value in (origin.page_id, origin.session_id, origin.url) if value):
            # Stored, it would fail the answer to the capture that had already made the to-do.
            raise ValueError("an origin holds text UTF-8 can't encode")
        if origin.line is not None and (origin.page_id is None or origin.line < 1):
            raise ValueError("a line needs its page and counts from 1")
        if origin.url is not None:
            _origin_url(url=origin.url)
        return origin


def _origin_url(*, url: str) -> None:
    """Refuse a web address that isn't a plain http or https link, or that carries a user name or password, as
    ``start_box._source`` refuses one."""
    if len(url) > ORIGIN_URL_MAX_CHARS:
        raise ValueError(f"an origin's web address holds at most {ORIGIN_URL_MAX_CHARS} characters")
    try:
        parsed = urlsplit(url)
        # A port urlsplit can't read refuses here.
        parsed.port
    except ValueError:
        raise ValueError("an origin's web address is an http or https link") from None
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname or "\\" in url:
        raise ValueError("an origin's web address is an http or https link")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("an origin's web address carries no user name or password")


#: The most characters one comment on a to-do may hold.
COMMENT_BODY_MAX_CHARS = 10_000
#: A comment holds at least one character that isn't whitespace.
CommentBody = Annotated[str, Field(min_length=1, max_length=COMMENT_BODY_MAX_CHARS, pattern=r"\S")]


class WorkItemCommentCreate(WorkItemFields):
    body: CommentBody


class WorkItemComment(WorkItemFields):
    id: str
    work_item_id: str
    body: CommentBody
    created_at: AwareDatetime


class WorkItemComments(WorkItemFields):
    """A work item's comments, oldest first."""

    comments: list[WorkItemComment]


class WorkItemPatch(WorkItemFields):
    """The fields a PATCH sets; an absent field stays as it is. ``"due": null`` clears the due date, and
    ``"work_kind": null`` clears the kind of a work item no agent has started (``work_items.patch_work_item``)."""

    title: Annotated[NonemptyText, Field(pattern=r"\S")] | None = None
    work_kind: WorkKind | None = None
    repositories: list[RepositorySelection] | None = None
    priority: Priority | None = None
    due: CalendarDate | None = None
    #: The switch on the work item's page: Manual or Auto from the agent's next ask on. Auto answers only an ask
    #: that opens after the switch (``cowork.factory.auto_mode``). Each later Claude Code agent starts in the
    #: permission mode the new mode sets at its go (``first_start.claude_permission``). A running one that started in
    #: auto mode goes on in ``default`` at its plan's approval once the work item is in Manual
    #: (``claude_permission_asks.go_mode``).
    mode: WorkItemMode | None = None

    @field_validator("title", "repositories", "priority", "mode", mode="before")
    @classmethod
    def require_value_when_present(cls, value: object) -> object:
        if value is None:
            raise ValueError("only the due date and the kind of work can be cleared with null")
        return value


def new_work_item_id() -> str:
    """A fresh work item ID: a random UUID version 4 in canonical lowercase form."""
    return str(uuid.uuid4())


# Mirrored as WORK_ITEM_ID_PATTERN in cowork's src/shared/factory-worktree.ts.
def canonical_work_item_id(*, work_item_id: str) -> str | None:
    """``work_item_id`` when it is exactly a canonical lowercase UUID version 4,
    or None for any other text. Uppercase, braced and ``urn:`` spellings return
    None rather than being normalized, so every exact comparison and lock key
    sees one form."""
    try:
        parsed = uuid.UUID(work_item_id)
    except ValueError:
        return None
    if str(parsed) != work_item_id or parsed.version != 4:
        return None
    return work_item_id


#: A work item's ID as ``new_work_item_id`` mints it and ``canonical_work_item_id`` accepts it, for a field
#: that holds one.
WORK_ITEM_ID_TEXT_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
#: A GitHub repository's ``owner/name``, the only repository a Project's GitHub reads name
#: (``connector_reads.project_github_repository``).
GITHUB_REPOSITORY_PATTERN = r"^[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+$"


#: The characters of a work item's ID that people read. Mirrored as SHORT_WORK_ITEM_ID_CHARS, which
#: shortWorkItemId slices by, in cowork's src/shared/factory-worktree.ts.
SHORT_WORK_ITEM_ID_CHARS = 8


def short_work_item_id(work_item_id: str) -> str:
    """The short ID people read: the first 8 hex characters of the UUID."""
    return work_item_id[:SHORT_WORK_ITEM_ID_CHARS]
