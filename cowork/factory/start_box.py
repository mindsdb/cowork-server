"""Record the window's Start clicks on sidecar proposals, and open those proposals.

Create makes a work item and opens its first agent's proposal in one write, and the proposal waits for the user's
Start on its card (``FactoryStartRequest.coordinator_prepares``). A request that leaves that field out, as an older
window's Start does, records its click as the go in the same write. The coordinator's start card opens and starts the
project's coordinator the same way. A coordinator's ``session_propose`` opens a proposal the user answers with Start or
Not now on its card.
"""

import hashlib
import re
from typing import Annotated, Literal, Self, get_args
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator
from sqlalchemy import func
from sqlmodel import Session, col, select

from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import (
    open_proposal_from, record_opening_in_transaction, settle_in_transaction, withdraw_in_transaction,
)
from cowork.factory.ask_records import (
    Ask, Harness, OwnEffort, Proposal, StartOwnPicks, ask_from_row, harness_offers, proposal_of,
)
from cowork.factory.contract import (
    COORDINATOR_RUNNING,
    FIRST_AGENTS,
    HOSTED_HARNESSES,
    LIBRARY_MAX_BODY_BYTES,
    REPOSITORY_NOT_CLONED,
    SHOWN_TICKET_REFS_MAX,
    START_MODE_CHANGED,
    TICKETS_UNLINKED,
    ClaudeStartEffort,
    CodexEffort,
    ModelId,
    StartHarness,
    supports_launch_mode,
)
from cowork.factory.coordinator import coordinator_project, coordinator_start_line, project_coordinator_launch
from cowork.factory.coordinator_suggestions import coordinator_notes, suggested_recommendation
from cowork.factory.events import MemoryLevel
from cowork.factory.first_start import (
    FactoryFirstStart, FactoryLaunchOpening, FactoryStartPick, displayed_pick, first_agent, first_proposal,
    first_start_row, first_start_waits, is_original_opening,
)
from cowork.factory.go_records import (
    GoAskClosed, GoPick, GoPickInvalid, claude_command_line, record_go_in_transaction, valid_start_line,
)
from cowork.factory.kind_of_work import resolve_start_prefill, starting_mode
from cowork.factory.kind_pick_contract import StartPrefill
from cowork.factory.library import (
    LibraryError, note_image_files, publish_pending_page, save_note_text_in_transaction,
)
from cowork.factory.library_contracts import PageId
from cowork.factory.library_update import check_update_page
from cowork.factory.mail import write_notice_in_transaction
from cowork.factory.models import AskRow, FactoryEventRow, FactoryLaunchCancellation
from cowork.factory.notifier import notifier_for
from cowork.factory.pr_fix_start import PrFixRefused, PrFixTarget, check_own_pr
from cowork.factory.project_modes import remember_mode
from cowork.factory.schemas import FactoryStartedRows
from cowork.factory.session_launches import active_agent_launch_in_transaction
from cowork.factory.short_title import short_title
from cowork.factory.source_titles import StartSources, clean_title, read_source_title, read_start_sources
from cowork.factory.ticket_ids import WEB_ADDRESS
from cowork.factory.work_item_contracts import (
    CLOSED_WORK_ITEM_STATES, FLOW_AGENT_LABELS, PR_FIX, FlowAgent, Origin, RepositorySelection, SourceLink, WorkItem,
    WorkItemCreate, WorkItemMode, WorkItemPatch, WorkKind,
)
from cowork.factory.work_item_repositories import (
    CLONE_REPOSITORY, NoRepositorySelected, check_coordinator_repositories, resolve_work_item_repositories,
    uncloned_repositories,
)
from cowork.factory.work_items import (
    NoRepositoryLeft,
    NotADraftTodo,
    WorkItemNotFound,
    create_work_item_in_transaction,
    first_launch_id_in_transaction,
    get_work_item_in_transaction,
    leave_out_departed_repositories_in_transaction,
    patch_work_item_in_transaction,
    start_todo_in_transaction,
)
from cowork.factory.work_settings import new_work_item_mode_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

#: The agents a window's Start launches from a sidecar proposal: the first
#: agent on a work item, and the project's coordinator.
_STARTABLE_AGENTS: frozenset[FlowAgent] = FIRST_AGENTS | {"coordinator"}


class FactoryProposalStart(BaseModel):
    """Start a proposal no hand-off opened, using its displayed start line and the window's memory reading."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["start"]
    opened_seq: Annotated[int, Field(strict=True, gt=0)]
    pick: FactoryStartPick
    memory_level: MemoryLevel | None


class FactoryProposalNotNow(BaseModel):
    """Close the proposal with no go, so no agent starts from it."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["not_now"]
    opened_seq: Annotated[int, Field(strict=True, gt=0)]
    #: The memory pressure the card showed at the click, as Start's ``memory_level`` is.
    memory_level: MemoryLevel | None = None


FactoryProposalAnswer = Annotated[FactoryProposalStart | FactoryProposalNotNow, Field(discriminator="decision")]


class FactoryStartRequest(BaseModel):
    """The Start box's POST body. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    project_id: UUID
    text: str
    #: None starts the work item with no kind of work, and its Start work picks one at its sign-off.
    work_kind: WorkKind | None
    pick: FactoryStartPick
    memory_level: MemoryLevel | None
    # Omit the absent field so retries from older windows still hash to the stored digest.
    opening: StartPrefill | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The Library page the first agent may update. The text must still hold
    #: its ``library:`` address (``cowork.factory.library_update.text_names_page``).
    update_page_id: PageId | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The Draft to-do this Start makes a work item, in place, rather than creating one.
    work_item_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The version of the to-do's note the Start box read its text at. The Start saves the text on that base, so a
    #: note edited since keeps that edit among its versions, as a window save with an old base does. Only a Start
    #: that names ``work_item_id`` sends it.
    note_base_version: Annotated[int, Field(strict=True, ge=1)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    #: The mode the Start box's Mode pill picked. The project keeps it for its next work items and coordinator only
    #: while the person's mode for new work items is Manual (``project_modes.remember_mode``). None starts the work
    #: item in the mode ``kind_of_work.starting_mode`` reads, in this order: Auto when the person's mode for new work
    #: items is Auto, the project's last pick, its kind's row's mode, then Manual. Only the window sends it: the route
    #: takes the window proof, so an agent's call can't turn Auto on. A to-do that waits on its card starts in its own
    #: mode instead (``_unpicked_mode``).
    mode: WorkItemMode | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The mode the Mode pill showed, sent when the person picked none. When the work item would start in another
    #: mode (``_unpicked_mode``), as after a pick in another Start box of the project or a change of the person's mode
    #: for new work items, the Start answers 409 ``START_MODE_CHANGED`` with that mode and writes nothing, so the box
    #: shows it before a Start. A request that sends ``mode`` starts in ``mode`` and ignores this, and the project
    #: never keeps this one. Left out when None, so a retry from an older window still hashes to its stored digest.
    shown_mode: WorkItemMode | None = Field(default=None, exclude_if=lambda value: value is None)
    #: True creates the work item with its first agent's card open and no go, for every kind of work and whether or
    #: not the project has a coordinator: no agent starts until the user's Start on that card. False records the
    #: click as the go and starts the agent at once, as an older window's Start asks. Left out at its default, so a
    #: retry from an older window still hashes to its stored digest.
    coordinator_prepares: StrictBool = Field(default=False, exclude_if=lambda value: not value)
    #: Which of ``pick``'s picks the user made in the box: the waiting card opens on them and keeps them over the
    #: coordinator's suggestion. None where the user made none. Only a request with ``coordinator_prepares`` sends
    #: it, since any other Start launches ``pick`` itself.
    own_picks: StartOwnPicks | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The bare ticket ids of the text that the Start box already said it can't link, an empty list at the first
    #: click. With an empty list, an id that links nothing answers 409 ``TICKETS_UNLINKED`` and writes nothing. With
    #: ids, the person saw them and clicked again, so the Start goes on without the ones that still link nothing. Each
    #: click reads every id again, so one that can be read by now links. A request that leaves the
    #: field out, as an older window's or a to-do's does, is never stopped. Left out when None, so a retry from an
    #: older window still hashes to its stored digest.
    shown_ticket_refs: Annotated[list[str], Field(max_length=SHOWN_TICKET_REFS_MAX)] | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )

    @field_validator("opening")
    @classmethod
    def _launchable_opening(cls, value: StartPrefill | None) -> StartPrefill | None:
        # The opening's mode is the one the prefill reported for the work item. The work item's own mode comes
        # from ``_unpicked_mode`` in the Start's write, or from the request's ``mode``, never from the opening.
        if value is not None:
            pick = value.prefill
            if (pick.harness not in get_args(StartHarness)
                    or not supports_launch_mode(harness=pick.harness, mode=pick.launch_mode)):
                raise ValueError("the opening must be a supported first Start pick")
            displayed_pick(pick.model_dump())
        return value

    @field_validator("text")
    @classmethod
    def _note_text(cls, value: str) -> str:
        if not value.strip() or len(value.encode("utf-8")) > LIBRARY_MAX_BODY_BYTES:
            raise ValueError("expected a nonempty work-item note within the Library size limit")
        return value

    @model_validator(mode="after")
    def _note_base_names_a_todo(self) -> Self:
        if self.note_base_version is not None and self.work_item_id is None:
            raise ValueError("note_base_version goes with the work_item_id of the to-do whose note it names")
        return self

    @model_validator(mode="after")
    def _own_picks_wait_on_a_card(self) -> Self:
        if self.own_picks is not None and not self.coordinator_prepares:
            raise ValueError("own_picks goes with coordinator_prepares, whose card waits for the user's Start")
        return self


class FactoryStartReceipt(BaseModel):
    """Mirrored in cowork's src/shared/factory-contract.ts."""

    id: str
    proposal_ask_id: str
    #: The seq of the create's last event, through which the window writes the open.
    last_seq: int


class FactoryStartAnswer(FactoryStartReceipt):
    """The Start box's receipt with the new work item's row (``FactoryStartedRows``). Mirrored in cowork's
    src/shared/factory-contract.ts."""

    #: The rows read after the Start committed, or None when that read failed. The Start stands either way, and the
    #: window then draws the row at its next read of the state.
    started: FactoryStartedRows | None = None


class FactoryCoordinatorStartRequest(BaseModel):
    """The coordinator's start card's POST body. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    project_id: UUID
    pick: FactoryStartPick
    #: The memory pressure the panel showed at the click, as on the Start box's request.
    memory_level: MemoryLevel | None

    @model_validator(mode="after")
    def _the_coordinator_runs_in_a_hosted_tab(self) -> Self:
        if self.pick.harness not in HOSTED_HARNESSES:
            raise ValueError("the coordinator runs on Claude Code or Codex in a hosted tab")
        return self


class FactoryCoordinatorStartReceipt(BaseModel):
    """Mirrored in cowork's src/shared/factory-contract.ts."""

    proposal_ask_id: str
    #: The coordinator's launch name, such as ``coord-my-project``.
    name: str


#: The most parts a proposal may ask for. Build's plan settles the count.
PROPOSAL_PARTS_MAX = 20
PROPOSAL_PART_LABEL_MAX_CHARS = 200


class AgentProposal(BaseModel):
    """An agent a coordinator proposes on a work item, or its own replacement.

    Its card starts the agent on Claude Code only, and the sidecar refuses a
    Start that picks another harness with ``unsupported_start_proposal``
    (``_record_click``). The card opens on Claude Code's defaults with no kind
    of work (``kind_of_work.resolve_start_prefill``). Cowork stores the
    ``recommended_*`` fields with the proposal and doesn't apply them."""

    model_config = ConfigDict(extra="forbid", strict=True)

    flow_agent: FlowAgent
    replaces: str | None = Field(
        default=None, min_length=1, description="For a replacement coordinator, your own name or session ID.",
    )
    work_item_id: str | None = Field(
        default=None, min_length=1,
        description="The work item's ID, such as 3f9a1c2e-7b4d-4c1a-9e2f-5a6b7c8d9e0f. Omit for a replacement coordinator.",
    )
    start_line: str | None = Field(
        default=None, min_length=1, max_length=MAX_SANITIZED_STRING_CHARS,
        description="The first prompt the user reviews. Required for work-item proposals. Omit for self-replacement.",
    )
    recommended_harness: Harness | None = Field(
        default=None,
        description=(
            "Your suggested harness. The card opens on Claude Code, and when you omit this, the effort and"
            " Ultracode rules below follow Claude Code."
        ),
    )
    recommended_model: ModelId | None = None
    recommended_effort: ClaudeStartEffort | CodexEffort | None = Field(
        default=None,
        description=(
            "An effort the suggested harness offers: low, medium, high, xhigh or max on Claude Code, those or"
            " ultra on Codex (codex_tab, codex_engine), and none on Anton. Any other is refused."
        ),
    )
    recommended_ultracode: bool | None = Field(
        default=None, description="Claude Code only: whether to suggest Ultracode. True is refused on Codex and Anton.",
    )
    recommended_mode: WorkItemMode | None = None
    work_kind: WorkKind | None = Field(
        default=None,
        description=(
            "Only for a work item with no kind of work: your classification, stored with the proposal. Cowork"
            " doesn't apply it, and no card shows it yet. A kind other than the work item's own is refused."
        ),
    )
    parts_requested: int | None = Field(default=None, ge=1, le=PROPOSAL_PARTS_MAX)
    part_label: str | None = Field(
        default=None, min_length=1, max_length=PROPOSAL_PART_LABEL_MAX_CHARS,
        description="Build only: the part of the split this agent builds. Refused for any other agent.",
    )

    @field_validator("start_line")
    @classmethod
    def _start_line(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # The checks Start applies when it records and launches the go, on the line the card stores.
        line = valid_start_line(start_line=value).strip()
        if claude_command_line(start_line=line):
            raise ValueError("Claude Code reads the start line as its own command")
        return line

    @model_validator(mode="after")
    def _check_proposal(self) -> Self:
        if self.flow_agent == "sub_session":
            raise ValueError("Only the person starts a sub-session, from an agent's own page")
        if self.flow_agent == "coordinator":
            if self.work_item_id is not None or self.replaces is None:
                raise ValueError("A coordinator replacement names its predecessor and takes no work item")
        elif self.work_item_id is None or self.replaces is not None:
            raise ValueError("A work-item proposal needs its work item and cannot replace a coordinator")
        elif self.start_line is None:
            raise ValueError("A work-item proposal needs its start line")
        harness = self.recommended_harness or "claude_code"
        if not harness_offers(harness=harness, effort=self.recommended_effort):
            raise ValueError("the suggested harness offers no such effort")
        if self.recommended_ultracode and harness != "claude_code":
            raise ValueError("only Claude Code takes Ultracode")
        return self


class ProposedAgent(BaseModel):
    """The card a coordinator's proposal has now. ``waiting_agent`` is the agent of a card that waited before the
    proposal, which changed nothing on it, or None for a card the proposal opened."""

    model_config = ConfigDict(frozen=True)

    ask_id: str
    waiting_agent: FlowAgent | None = None

    @property
    def already_open(self) -> bool:
        return self.waiting_agent is not None


class ProposalRefused(ValueError):
    """The work item or current coordinator cannot take this proposal: a work item that is neither a Draft nor In
    progress, a to-do, or a kind of work other than the item's own, or a replacement the current coordinator can't
    make."""


_LINEAR_ISSUE = re.compile(r"/[A-Za-z0-9_-]+/issue/([A-Za-z][A-Za-z0-9]*-[0-9]+)(?:/[^/]+)?/?")
_GITHUB_ITEM = re.compile(r"/([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)/(issues|pull)/([1-9][0-9]*)(?:/([a-z]+))?/?")
#: A PR's tabs, which a link copied from one of them names after the PR's number.
_PR_TABS = frozenset({"files", "commits", "checks", "changes"})


def source_link(*, url: str) -> SourceLink | None:
    """The source an https link to a Linear issue, or to a GitHub issue or pull request, names; None for any other
    link. The Start box reads each link of its text with it, and so does the coordinator's ``work_item_create``."""
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return None
    if (parsed.scheme != "https" or "\\" in url or parsed.username is not None or parsed.password is not None
            or port not in (443, None)):
        return None
    if parsed.hostname == "linear.app" and (match := _LINEAR_ISSUE.fullmatch(parsed.path)):
        return SourceLink(provider="linear", ref=match[1].upper(), url=url)
    if parsed.hostname == "github.com" and (match := _GITHUB_ITEM.fullmatch(parsed.path)):
        if match[2] not in {".", ".."} and (match[5] is None or (match[3] == "pull" and match[5] in _PR_TABS)):
            return SourceLink(
                provider="github", ref=f"{match[1]}/{match[2]}#{match[4]}", url=url,
                kind="pull_request" if match[3] == "pull" else "issue",
            )
    return None


def _image_link_alts(line: str) -> list[str] | None:
    """The alt texts of ``line`` when it holds only Markdown image links, as a pasted or dropped image's link reads
    (``![alt](path)``), and whitespace; else None. The alt text runs to the first ``]``, which ``(`` must follow, and
    the path to the next ``)``; neither holds a newline. A scan by index rather than a regular expression, so a long
    line costs one pass, however its ``![`` repeat."""
    alts: list[str] = []
    at, end = 0, len(line)
    while True:
        while at < end and line[at].isspace():
            at += 1
        if at == end:
            return alts or None
        if not line.startswith("![", at):
            return None
        close = line.find("]", at + 2)
        if close < 0 or not line.startswith("(", close + 1):
            return None
        path_end = line.find(")", close + 2)
        if path_end < 0 or "\n" in line[at + 2:close] or "\n" in line[close + 2:path_end]:
            return None
        alts.append(line[at + 2:close])
        at = path_end + 1


def _draft(
    *, text: str, kind: WorkKind | None, pr: PrFixTarget | None = None, read: StartSources = StartSources(),
) -> WorkItemCreate:
    """The work item the Start box's ``text`` describes. Its description keeps the whole text. Its title leaves out
    each line that holds only one provider link and each line that holds only image links. When nothing is left,
    the title is the one provider item's reference, else the first image's alt text, else "Image". The title is then
    shortened to its first sentence (``short_title``).

    ``read`` holds what the providers answered for the text (``read_start_sources``). The tickets its bare ids name
    follow the pasted links, and the first source's own title replaces the one made from the text."""
    sources = {}
    kept_lines = []
    removed_link = False
    image_alts: list[str] = []
    for line in text.splitlines(keepends=True):
        if (alts := _image_link_alts(line)) is not None:
            image_alts.extend(alts)
            removed_link = True
            continue
        only_link = False
        for match in WEB_ADDRESS.finditer(line):
            url = match[0].rstrip(".,;:!?)]}")
            source = source_link(url=url)
            if source is not None:
                sources.setdefault((source.provider, source.ref.casefold()), source)
                only_link = line.strip() in (url, f"<{url}>")
        if only_link:
            removed_link = True
        else:
            kept_lines.append(line)
    title = text
    if removed_link:
        sentence = "".join(kept_lines).strip("\r\n")
        if sentence.strip():
            title = sentence
        elif len(sources) == 1:
            title = next(iter(sources.values())).ref
        elif image_alts:
            title = image_alts[0].strip() or "Image"
    title = read.title or short_title(title)
    for ticket in read.tickets:
        sources.setdefault((ticket.provider, ticket.ref.casefold()), ticket)
    # Fix my PR works in the PR's repository alone, from the PR's own base.
    repositories = [RepositorySelection(resource_id=pr.resource_id, base_branch=pr.base)] if pr else None
    return WorkItemCreate(
        title=title, text=text, work_kind=kind, sources=list(sources.values()), repositories=repositories,
    )


def _open_proposal(*, session: Session, ask_id: str, owner: str, project_id: str, proposal: Proposal) -> AskRow:
    """Open a sidecar next-agent ask that no session holds, so it never blocks one."""
    ask = Ask(
        ask_id=ask_id, work_item_id=proposal.work_item_id, kind="next_agent",
        summary=proposal.sub_session.link.title if proposal.sub_session is not None else FLOW_AGENT_LABELS[proposal.flow_agent],
        proposal=proposal, answerable_in=["inbox"],
    )
    record_opening_in_transaction(db=session, ask=ask, user_id=owner, project_id=project_id, source="sidecar")
    row = session.get(AskRow, ask_id)
    assert row is not None
    return row


def _open_start(
    *, session: Session, item: WorkItem, ask_id: str, request: FactoryStartRequest, digest: str,
) -> tuple[AskRow, Proposal]:
    """Open the Start box's proposal on the opening the box displayed, or on the click's pick when the request
    carries none or the card waits on picks the user made, and keep that opening and the Library page it may update on
    the row."""
    opening = request.opening
    own_picks = request.own_picks
    proposal_pick = request.pick if opening is None or own_picks is not None else displayed_pick(
        opening.prefill.model_dump())
    own_effort = OwnEffort(effort=request.pick.effort, ultracode=request.pick.ultracode) if (
        own_picks is not None and own_picks.effort) else None
    proposal = first_proposal(
        item=item, pick=proposal_pick, images=note_image_files(session=session, page_id=item.notes_page_id),
        update_page_id=request.update_page_id, own_picks=own_picks, own_effort=own_effort,
        model_alias=opening.model_alias if opening and not (own_picks and own_picks.model) else None,
    )
    row = _open_proposal(
        session=session, ask_id=ask_id, owner=item.owner_user_id, project_id=item.project_id, proposal=proposal,
    )
    row.start_request_digest = digest
    row.start_opening = opening.model_dump(mode="json") if opening else None
    row.update_page_id = request.update_page_id
    return row, proposal


def _started_the_item(*, session: Session, ask_id: str, item: WorkItem) -> bool:
    """Whether the go of proposal ``ask_id`` started ``item``. A failed launch keeps the item In progress under
    that launch, and the proposal's reopened card then retries it."""
    return item.state == "in_progress" and first_launch_id_in_transaction(
        session=session, owner_user_id=item.owner_user_id, work_item_id=item.id,
    ) == ask_id


def first_agent_may_start(*, session: Session, ask_id: str, item: WorkItem) -> bool:
    """Whether the go of first-agent proposal ``ask_id``, the Start box's or a coordinator's, may start ``item``:
    a Draft, or the item that proposal's own go started, whose launch failed. An item that another first agent
    started, or that closed, takes no such go."""
    return item.state == "draft" or _started_the_item(session=session, ask_id=ask_id, item=item)


def coordinator_proposal_starts(*, session: Session, ask_id: str, flow_agent: FlowAgent, item: WorkItem) -> bool:
    """Whether a coordinator's proposal ``ask_id`` may start ``flow_agent`` on ``item``: the first agent of a
    Draft's kind of work, or the same proposal again after its launch failed. A Draft with no kind, a second
    first agent and every later agent wait."""
    if item.work_kind is None or first_agent(item.work_kind) != flow_agent:
        return False
    return first_agent_may_start(session=session, ask_id=ask_id, item=item)


def _proposal_item(*, session: Session, row: AskRow) -> WorkItem | None:
    """The work item a proposal names, or None when it names none or the item is gone."""
    if row.work_item_id is None:
        return None
    try:
        return get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)
    except WorkItemNotFound:
        return None


def _proposal_started_its_item(*, session: Session, row: AskRow) -> bool:
    item = _proposal_item(session=session, row=row)
    return item is not None and _started_the_item(session=session, ask_id=row.ask_id, item=item)


def _coordinator_proposal_refused(*, session: Session, row: AskRow, proposal: Proposal) -> bool:
    if proposal.proposed_by_session_id is None:
        return False
    item = _proposal_item(session=session, row=row)
    return item is None or not coordinator_proposal_starts(
        session=session, ask_id=row.ask_id, flow_agent=proposal.flow_agent, item=item,
    )


def _record_click(
    *, session: Session, db_uri: str, row: AskRow, proposal: Proposal, pick: FactoryStartPick,
    memory_level: MemoryLevel | None,
) -> Ask:
    # The proposal fixes which agent runs and its first prompt: the Start box's
    # or the start card's own text, or the line a coordinator's
    # ``session_propose`` wrote, which its card shows before Start. Only the
    # model controls are editable in this window. ``go_pick`` sets the agent's
    # permission, whatever the window sent as Ask in the Inbox.
    # The Start box's first agent runs on Claude Code or Codex in a hosted tab,
    # or as a Codex engine session. The coordinator runs in a hosted tab on the
    # harness its start card picked, and a coordinator's proposals run on
    # Claude Code. Only Fix my PR's Review writes code, on the branch its first
    # start takes (work_item_branch.create_branch). On the Codex engine its go
    # binds the Code Project mode, as every writer's does
    # (go_records.binds_project_mode).
    coordinator = proposal.flow_agent == "coordinator"
    by_coordinator = proposal.proposed_by_session_id is not None
    if (proposal.flow_agent not in _STARTABLE_AGENTS or proposal.harness not in get_args(StartHarness)
            or not supports_launch_mode(harness=proposal.harness, mode=proposal.launch_mode)
            or (coordinator and (proposal.harness not in HOSTED_HARNESSES or pick.harness != proposal.harness))
            or (by_coordinator and (proposal.harness, pick.harness) != ("claude_code", "claude_code"))
            or _coordinator_proposal_refused(session=session, row=row, proposal=proposal)):
        raise AskError(status_code=422, body={"detail": "unsupported_start_proposal"})
    if proposal.flow_agent == "coordinator" and project_coordinator_launch(
        session=session, owner=row.user_id, project_id=row.project_id,
    ) is not None:
        raise AskError(status_code=409, body={"reason": COORDINATOR_RUNNING})
    # The first work item's creation is in this transaction too.
    check_click_skills(session=session, project_id=row.project_id, work_kind=proposal.work_kind,
                       flow_agent=proposal.flow_agent, harness=pick.harness)
    start_line = proposal.start_line
    item = _proposal_item(session=session, row=row)
    if item is not None:
        try:
            remaining = leave_out_departed_repositories_in_transaction(session=session, item=item)
        except NoRepositoryLeft as error:
            raise AskError(status_code=422, body={"detail": str(error)}) from None
        _check_clones(session=session, item=remaining)
        if remaining.repositories != item.repositories:
            proposal = proposal.model_copy(update={"repositories": remaining.repositories})
            row.proposal = proposal.model_dump(mode="json")
        item = remaining
    if not coordinator and not by_coordinator and item is not None:
        # The user never edits this line, and the User story and the coordinator's suggestion can change while the card
        # waits. So the go's line names the images the User story links now, the first agent's skills for the harness
        # the click picked, and the coordinator's newest notes for Plan.
        start_line = first_proposal(
            item=item, pick=pick, images=note_image_files(session=session, page_id=item.notes_page_id),
            update_page_id=row.update_page_id, notes=coordinator_notes(session=session, work_item_ids=[item.id]).get(item.id),
        ).start_line
        _record_suggestion(session=session, db_uri=db_uri, row=row, proposal=proposal, item=item)
    try:
        # A coordinator runs on no work item, so its start has no mode to keep.
        return record_go_in_transaction(
            db=session, ask_id=row.ask_id,
            pick=pick.go_pick(flow_agent=proposal.flow_agent, mode=item.mode if item is not None else None),
            start_line=start_line, memory_level=memory_level, go_by="click",
        )
    except GoAskClosed:
        raise AskError(status_code=409, body={"reason": "ask_closed"}) from None
    except GoPickInvalid:
        # A stored start line Start can't record, such as a blank one.
        raise AskError(status_code=422, body={"detail": "invalid_start_proposal"}) from None


def check_click_skills(
    *, session: Session, project_id: str, work_kind: WorkKind | None, flow_agent: FlowAgent, harness: StartHarness,
) -> None:
    """Check the current library inside the same transaction as the click. The launch checks it again before pinning,
    to cover intervening edits. Raises ``AskError`` with the skill's refusal."""
    from cowork.coding.skill_layers import SkillUnavailable
    from cowork.factory.launches import GoRefused, TeamSourcesUnreadable, checked_skill_graph, dependency_layers

    try:
        checked_skill_graph(
            work_kind=work_kind, flow_agent=flow_agent, harness=harness,
            layers=dependency_layers(session=session, project_id=project_id),
        )
    except GoRefused as error:
        raise AskError(status_code=error.status_code, body={"reason": error.detail}) from error
    except SkillUnavailable as error:
        raise AskError(status_code=409, body={"reason": "skill_unavailable", "skill": error.name}) from error
    except TeamSourcesUnreadable as error:
        raise AskError(status_code=409, body={"reason": "team_sources_unreadable"}) from error


def _check_clones(*, session: Session, item: WorkItem) -> None:
    """Refuse a Start while a repository the work item holds has no checkout on this computer, since the agent's
    worktrees come from it. A repository of the project that the work item doesn't hold refuses nothing."""
    uncloned = uncloned_repositories(session=session, project_id=item.project_id, repositories=item.repositories)
    if uncloned:
        raise AskError(status_code=422, body={
            "detail": CLONE_REPOSITORY, "reason": REPOSITORY_NOT_CLONED, "repositories": uncloned,
        })


def _record_suggestion(*, session: Session, db_uri: str, row: AskRow, proposal: Proposal, item: WorkItem) -> None:
    """Keep the coordinator's suggestion on the Start box's proposal as its ``recommended_*`` picks, read at the
    click, so the launch records them as the proposer's (``launches._recommended``) beside the opening the box or the
    card showed as ``prefill``. ``recommended_harness`` is the row's own, so a start on another harness never reads as
    the suggestion taken. The opening was read for the proposal's kind, the kind the Start or the card's kind
    change opened it on (``first_start.reopen_for_kind``). Each click sets them again, so a proposal with no
    suggestion, or with "Suggest each agent's picks" off, records none."""
    recommendation = suggested_recommendation(
        session=session, db_uri=db_uri, item=item, opening_kind=proposal.work_kind,
        opening=StartPrefill.model_validate(row.start_opening).prefill if row.start_opening is not None else None,
    )
    row.proposal = proposal.model_copy(update={
        "recommended_harness": recommendation.harness if recommendation else None,
        "recommended_model": recommendation.model if recommendation else None,
        "recommended_effort": recommendation.effort if recommendation else None,
        "recommended_ultracode": recommendation.ultracode if recommendation else None,
    }).model_dump(mode="json")


def _unpicked_mode(*, session: Session, owner: str, request: FactoryStartRequest) -> WorkItemMode:
    """The mode the request's work item starts in when the request picks none: ``kind_of_work.starting_mode``, which
    the Start box's pill shows, or the to-do's own mode where the to-do's card waits for the user's Start, since its
    page shows that one. Raises ``AskError`` 404 ``work_item_not_found`` for a to-do that is gone."""
    if request.work_item_id is None or not request.coordinator_prepares:
        return starting_mode(
            session=session, owner=owner, project_id=str(request.project_id), work_kind=request.work_kind,
        )
    try:
        return get_work_item_in_transaction(
            session=session, owner_user_id=owner, work_item_id=request.work_item_id,
        ).mode
    except WorkItemNotFound:
        raise AskError(status_code=404, body={"detail": "work_item_not_found"}) from None


def _start_todo(
    *, session: Session, owner: str, request: FactoryStartRequest, draft: WorkItemCreate, pr: PrFixTarget | None,
    mode: WorkItemMode,
) -> WorkItem:
    """Make the request's Draft to-do a work item in place, keeping its title and its repositories, and save
    the Start's text as the note's new version by the user, on the note version the Start box read, when the person
    changed it, or record their word on the text the box showed when it holds an outside edit
    (``save_note_text_in_transaction``).

    Raises ``AskError``: 404 ``work_item_not_found``, 409 ``not_a_draft_todo``, 422 ``no_repository_selected`` when
    the person must select a repository first, and 409 with a code from ``work_item_contracts.TODO_NOTE_REFUSALS`` when
    the note can't be saved. Raises ``WorkItemRepositoryError`` when they must fix one first. Each rolls the whole Start
    back."""
    assert request.work_item_id is not None
    try:
        item = start_todo_in_transaction(
            session=session, owner_user_id=owner, work_item_id=request.work_item_id,
            project_id=str(request.project_id), item=draft, branch=pr.head if pr else None, mode=mode,
        )
    except WorkItemNotFound:
        raise AskError(status_code=404, body={"detail": "work_item_not_found"}) from None
    except NotADraftTodo:
        raise AskError(status_code=409, body={"reason": "not_a_draft_todo"}) from None
    except NoRepositorySelected:
        raise AskError(status_code=422, body={
            "detail": "This to-do has no repository, and its project has several. Select one, then start it.",
            "reason": "no_repository_selected",
        }) from None
    assert item.notes_page_id is not None
    try:
        save_note_text_in_transaction(
            session=session, owner_user_id=owner, page_id=item.notes_page_id, markdown=request.text,
            base_version=request.note_base_version, save_id=str(request.request_id),
        )
    except LibraryError as error:
        raise AskError(status_code=409, body={"reason": error.code}) from None
    return item


def _check_start(*, session: Session, owner: str, request: FactoryStartRequest) -> WorkItemMode:
    """Refuse a new Start that Cowork's own records already rule out, and answer the mode its work item starts in."""
    check_update_page(
        session=session, owner_user_id=owner, project_id=str(request.project_id),
        page_id=request.update_page_id, text=request.text,
    )
    mode = _unpicked_mode(session=session, owner=owner, request=request)
    if request.mode is None and request.shown_mode is not None and request.shown_mode != mode:
        # The pill read the project's mode before a pick in another Start box landed, so this Start would
        # make a work item in a mode the person never saw.
        raise AskError(status_code=409, body={"reason": START_MODE_CHANGED, "mode": mode})
    return mode


def _read_sources(
    *, db_uri: str, request: FactoryStartRequest, sources: list[SourceLink], pr: PrFixTarget | None,
) -> StartSources:
    """What Linear and GitHub answer for the request's text. A to-do keeps the title its person typed, and its card has
    no Start box to name an id in, so its Start reads nothing."""
    if request.work_item_id is not None:
        return StartSources()
    # Fix my PR's check read the PR. Its title is the first source's only when no other link comes before it.
    checked = pr is not None and sources[0].kind == "pull_request"
    return read_start_sources(
        db_uri=db_uri, project_id=str(request.project_id), text=request.text, sources=sources,
        known_title=clean_title(pr.title) if checked else None,
    )


def start_work_item(*, db_uri: str, owner: str, request: FactoryStartRequest) -> FactoryStartReceipt:
    # The request UUID belongs to the owner across all their projects. Comparing
    # the original payload keeps a retried click from silently changing the work.
    ask_id = f"start-{uuid5(NAMESPACE_URL, f'cowork:factory:{owner}:{request.request_id}')}"
    # Keep an original Claude request's digest stable across the harness addition.
    omit_default = {"pick": {"harness"}} if request.pick.harness == "claude_code" else None
    digest = hashlib.sha256(request.model_dump_json(exclude=omit_default).encode()).hexdigest()
    pr = None
    read = StartSources()
    with read_transaction(db_uri=db_uri) as session:
        replay = session.get(AskRow, ask_id) is not None
        if not replay:
            # The write checks the same again. A Start it will refuse never calls Linear or GitHub.
            _check_start(session=session, owner=owner, request=request)
            # Fix my PR works in the PR's repository alone, which its own check reads.
            if request.work_item_id is None and request.work_kind != PR_FIX:
                resolve_work_item_repositories(session=session, project_id=str(request.project_id), selection=None)
    if not replay:
        # Linear and GitHub answer outside the write transaction; a refusal creates nothing.
        sources = _draft(text=request.text, kind=request.work_kind).sources
        if request.work_kind == PR_FIX:
            try:
                pr = check_own_pr(db_uri=db_uri, project_id=str(request.project_id), sources=sources)
            except PrFixRefused as refused:
                raise AskError(status_code=409, body={"reason": refused.reason}) from None
        read = _read_sources(db_uri=db_uri, request=request, sources=sources, pr=pr)
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
        if row is None:
            if request.work_kind == PR_FIX and pr is None:
                # A replay found a row that has gone again: check the PR as a first click does.
                raise AskError(status_code=409, body={"reason": "start_request_conflict"})
            mode = _check_start(session=session, owner=owner, request=request)
            # Only here, where no earlier click of this request made the work item, does the refusal say so truly.
            if request.shown_ticket_refs == [] and read.unlinked:
                raise AskError(status_code=409, body={
                    "reason": TICKETS_UNLINKED, "tickets": [ticket.model_dump() for ticket in read.unlinked],
                })
            draft = _draft(text=request.text, kind=request.work_kind, pr=pr, read=read)
            if request.work_item_id is None:
                item = create_work_item_in_transaction(
                    session=session, owner_user_id=owner, project_id=str(request.project_id), item=draft,
                    branch=pr.head if pr else None, mode=mode,
                    title_from="source" if read.title else "text",
                )
            else:
                item = _start_todo(session=session, owner=owner, request=request, draft=draft, pr=pr, mode=mode)
            if request.mode is not None:
                # The same change as the work item page's switch, so Auto reads the mode as set from it on. The
                # go below reads the item again and runs in this mode. A pick equal to the mode records nothing.
                item = patch_work_item_in_transaction(
                    session=session, owner_user_id=owner, work_item_id=item.id, patch=WorkItemPatch(mode=request.mode),
                )
                # The project's next work item starts in this pick, unless the person's mode for new work items is
                # Auto: a pick is then for its own work item, so the project keeps the one it had.
                if new_work_item_mode_in_transaction(session=session) != "auto":
                    remember_mode(session=session, project_id=request.project_id, mode=request.mode)
            row, proposal = _open_start(session=session, item=item, ask_id=ask_id, request=request, digest=digest)
            if not request.coordinator_prepares:
                _record_click(
                    session=session, db_uri=db_uri, row=row, proposal=proposal, pick=request.pick,
                    memory_level=request.memory_level,
                )
        else:
            if row.user_id != owner or row.start_request_digest != digest or row.work_item_id is None:
                raise AskError(status_code=409, body={"reason": "start_request_conflict"})
            item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=row.work_item_id)
        # The create's last event is the click's first answer to the proposal, or the proposal's first opening when
        # its card waits for the user's Start. A replay answers that same seq, whatever the card's Start, a kind change
        # or a failed launch reopened, answered or stored after it.
        last_seq = session.exec(select(func.min(FactoryEventRow.seq)).where(
            FactoryEventRow.kind == ("ask.opened" if request.coordinator_prepares else "ask.answered"),
            col(FactoryEventRow.data)["ask_id"].as_string() == ask_id,
        )).one() or row.opened_seq
    notifier_for(db_uri=db_uri).publish()
    # A crash after commit can leave the note pending. Replays finish publication too.
    assert item.notes_page_id is not None
    publish_pending_page(db_uri=db_uri, page_id=item.notes_page_id)
    if item.findings_page_id is not None:
        publish_pending_page(db_uri=db_uri, page_id=item.findings_page_id)
    return FactoryStartReceipt(id=item.id, proposal_ask_id=ask_id, last_seq=last_seq)


class CoordinatorWorkItemRefused(Exception):
    """``wrong_agent``: the caller isn't the project's current coordinator, so ``add_coordinator_work_item`` adds
    nothing."""


def _check_current_coordinator(*, session: Session, owner: str, project_id: str, session_id: str) -> None:
    current = active_agent_launch_in_transaction(
        session=session, user_id=owner, project_id=project_id, flow_agent="coordinator",
    )
    if current is None or current.session_id != session_id:
        # A coordinator that a replacement took over from keeps running until it ends, and adds nothing.
        raise CoordinatorWorkItemRefused("wrong_agent")


def add_coordinator_work_item(
    *, db_uri: str, owner: str, project_id: str, session_id: str, title: str, description: str,
    source: SourceLink | None,
) -> WorkItem:
    """Add the work item the person asked the coordinator ``session_id`` for, as Create makes one
    (``start_work_item`` with ``coordinator_prepares``): a Draft in ``project_id`` with the project's
    repositories, the mode a new work item starts in, no kind of work, ``description`` as its note and ``source`` as
    its one source, whose own title it takes once that can be read, and Plan's card open with no go, on the picks a
    Start box opens on for no kind. The user's Start
    on the card starts Plan, so no agent starts here. Its origin names the coordinator's session and marks it
    ``added_by="coordinator"``, which the window shows on the work item's rows and page.

    Raises ``CoordinatorWorkItemRefused`` for a session that isn't the project's current coordinator, the session of
    its newest open coordinator launch, as ``work_item_suggest`` refuses one
    (``coordinator_suggestions.store_suggestion``). The write reads the current coordinator, so the work item is
    added beside the fact it checked. Also raises ``WorkItemProjectNotFound`` and ``WorkItemRepositoryError``, with
    nothing written."""
    request_id = uuid4()
    ask_id = f"start-{uuid5(NAMESPACE_URL, f'cowork:factory:{owner}:{request_id}')}"
    source_title = None
    if source is not None:
        with read_transaction(db_uri=db_uri) as session:
            # The write checks the same again. A call it will refuse never reads the source.
            _check_current_coordinator(session=session, owner=owner, project_id=project_id, session_id=session_id)
            resolve_work_item_repositories(session=session, project_id=project_id, selection=None)
        source_title = read_source_title(db_uri=db_uri, project_id=project_id, source=source).title
    with write_transaction(db_uri=db_uri) as session:
        _check_current_coordinator(session=session, owner=owner, project_id=project_id, session_id=session_id)
        mode = starting_mode(session=session, owner=owner, project_id=project_id, work_kind=None)
        item = create_work_item_in_transaction(
            session=session, owner_user_id=owner, project_id=project_id,
            item=WorkItemCreate(
                title=source_title or title, text=description, sources=[source] if source is not None else [],
            ),
            mode=mode, origin=Origin(session_id=session_id, added_by="coordinator"),
            title_from="source" if source_title else "text",
        )
        opening = resolve_start_prefill(session=session, owner=owner, project_id=project_id, work_kind=None, mode=mode)
        # The request a window's Create sends for the same work, so Plan's card is the card that Create opens.
        request = FactoryStartRequest(
            request_id=request_id, project_id=UUID(project_id), text=description, work_kind=None,
            pick=displayed_pick(opening.prefill.model_dump()), memory_level=None, opening=opening,
            coordinator_prepares=True,
        )
        _open_start(
            session=session, item=item, ask_id=ask_id, request=request,
            digest=hashlib.sha256(request.model_dump_json().encode()).hexdigest(),
        )
    notifier_for(db_uri=db_uri).publish()
    assert item.notes_page_id is not None
    publish_pending_page(db_uri=db_uri, page_id=item.notes_page_id)
    if item.findings_page_id is not None:
        publish_pending_page(db_uri=db_uri, page_id=item.findings_page_id)
    return item


def answer_first_proposal(
    *, session: Session, db_uri: str, row: AskRow, answer: FactoryProposalStart | FactoryProposalNotNow,
) -> Ask:
    """Answer a sidecar proposal no hand-off opened: the Start box's, or a coordinator's ``session_propose``.

    A hand-off's next-agent ask takes its answers in
    ``cowork.factory.handoff_answers`` and is refused here."""
    proposal = proposal_of(row=row)
    # Only the coordinator starts on no work item. Not now answers only a
    # coordinator's proposal, so the Start box's own card keeps its Start.
    # A proposal whose go already started its work item keeps its Start
    # too, as the card reopened after its launch failed.
    if (row.source != "sidecar" or row.kind != "next_agent" or proposal is None or row.handoff is not None
            or (proposal.flow_agent == "coordinator") != (not row.work_item_id)
            or row.secret or "inbox" not in row.answerable_in
            or (isinstance(answer, FactoryProposalNotNow) and proposal.proposed_by_session_id is None)):
        raise AskError(status_code=422, body={"detail": "invalid_start_proposal"})
    if row.opened_seq != answer.opened_seq:
        raise AskError(status_code=409, body={"reason": "ask_reopened"})
    if isinstance(answer, FactoryProposalStart):
        return _record_click(
            session=session, db_uri=db_uri, row=row, proposal=proposal, pick=answer.pick,
            memory_level=answer.memory_level,
        )
    if row.state != "open" or row.sent_at is not None:
        raise AskError(status_code=409, body={"reason": "ask_closed"})
    if _proposal_started_its_item(session=session, row=row):
        raise AskError(status_code=422, body={"detail": "invalid_start_proposal"})
    row.memory_level = answer.memory_level
    settle_in_transaction(session=session, row=row, decision="not_now", source="window", answered_in="inbox")
    notify_proposer_in_transaction(session=session, row=row, started=None, not_started="not_now")
    return ask_from_row(row=row)


def _anton_go(row: AskRow) -> bool:
    return row.go_pick is not None and GoPick.model_validate(row.go_pick).harness == "anton"


def _cancelled_anton_launch(*, session: Session, row: AskRow) -> bool:
    """Whether the go started an Anton launch that failed or ended before its chat started. Its ask stays answered
    when it can't reopen, as when another agent took the work item's step. A Claude Code or Codex launch's opening
    reads as it always has."""
    return (_anton_go(row) and row.launch_session_id is not None
            and session.get(FactoryLaunchCancellation, row.launch_session_id) is not None)


def go_item_closed(*, session: Session, row: AskRow) -> bool:
    """Whether the go names a work item that is gone or closed, so no go on it can start. ``launches.fail_launch``,
    whatever the harness, and End before an Anton agent's first question (``anton_launch.end_pending_anton_start``)
    then leave the go's ask answered rather than reopening it."""
    if row.work_item_id is None:
        return False
    item = _proposal_item(session=session, row=row)
    return item is None or item.state in CLOSED_WORK_ITEM_STATES


def _closed_anton_item(*, session: Session, row: AskRow) -> bool:
    """Whether an Anton go's work item is gone or closed (``go_item_closed``). The opening then reads as missing, so
    desktop main never offers a Start on it. A fence for a lost go answer that arrives before or after that read
    leaves the closed item's ask alone either way."""
    return _anton_go(row) and go_item_closed(session=session, row=row)


def _visible_launch(*, session: Session, row: AskRow) -> str | None:
    # A Factory Anton first turn may still fail before persistence. A lost go-check
    # response cannot open its chat until the first question is committed.
    if _anton_go(row) and row.go_used_at is None:
        return None
    return None if _cancelled_anton_launch(session=session, row=row) else row.launch_session_id


def get_first_start(*, db_uri: str, owner: str, work_item_id: str) -> FactoryFirstStart:
    with read_transaction(db_uri=db_uri) as session:
        row = first_start_row(session=session, owner=owner, work_item_id=work_item_id)
        if row is None or row.state not in ("open", "answered") or row.proposal is None:
            raise AskError(status_code=404, body={"detail": "first_start_not_found"})
        proposal = Proposal.model_validate(row.proposal)
        if row.state == "open":
            state = "open"
            fields = row.proposal
        else:
            if row.go_recorded_at is None or row.go_pick is None:
                raise AskError(status_code=404, body={"detail": "first_start_not_found"})
            state = "used" if row.go_used_at is not None else "approved"
            fields = row.go_pick
        return FactoryFirstStart(
            work_item_id=work_item_id, ask_id=row.ask_id, opened_seq=row.opened_seq,
            original_opening=is_original_opening(session=session, row=row),
            work_kind=proposal.work_kind, flow_agent=fields["flow_agent"],
            state=state, pick=displayed_pick(fields), opening=row.start_opening,
            session_id=_visible_launch(session=session, row=row),
            launch_failure_reason=row.launch_failure_reason,
        )


#: Why nothing started from a coordinator's proposal: the user's Not now, a
#: work item that changed between the user's Start and the go check, such as
#: one another first agent started first, or one that closed in between.
NotStarted = Literal["not_now", "work_item_changed", "work_item_closed"]


def notify_proposer_in_transaction(
    *, session: Session, row: AskRow, started: str | None, not_started: NotStarted = "not_now",
) -> None:
    """Leave the coordinator whose ``session_propose`` opened ``row`` Cowork's notice of what came of it: the
    launch name ``started`` once the agent's tab first registers its process, or None, with ``not_started``
    saying why nothing started. A proposal no coordinator made leaves none.

    The words are Cowork's fixed text with Cowork's own fields: the role, the
    work item's ID, the ask's ID and the launch name. They never carry the
    start line, a harness or anything a person or an agent wrote."""
    proposal = proposal_of(row=row)
    if proposal is None or proposal.proposed_by_session_id is None:
        return
    what = f"{proposal.flow_agent} on {proposal.work_item_id}"
    if started is None:
        subject = f"{what} not started"
        if not_started == "not_now":
            body = f"The user chose Not now on your proposal {row.ask_id}, {what}. Nothing started."
        elif not_started == "work_item_closed":
            body = (f"The user clicked Start on your proposal {row.ask_id}, {what}, but {proposal.work_item_id}"
                    " closed before the launch: it is done, dropped or combined. Nothing started.")
        else:
            body = (f"The user clicked Start on your proposal {row.ask_id}, {what}, but {proposal.work_item_id}"
                    " changed before the launch: another agent started it, or its kind of work changed."
                    " Nothing started.")
    else:
        subject = f"{started} started"
        body = f"The user started {started}, {what}, from your proposal {row.ask_id}."
    write_notice_in_transaction(
        session=session, user_id=row.user_id, project_id=row.project_id,
        to_session=proposal.proposed_by_session_id, subject=subject, body=body,
    )


def start_coordinator(
    *, db_uri: str, owner: str, request: FactoryCoordinatorStartRequest,
) -> FactoryCoordinatorStartReceipt:
    """Open the project's coordinator proposal and record the user's go on it, in one write.

    The user's go is a click on Start or on the panel's start card, or the
    desktop's start when the user enters Factory or picks a project, which it
    sends with no click only on a MindsHub pick. Each one records the go with
    ``go_by`` "click".

    A failed launch withdraws the proposal (``launches.fail_launch``), so each
    start opens a fresh one. A retry answers from the stored row before it
    reads the project, so a changed body or another owner gets 409 even once
    the project is gone. Its ``name`` is the project's current coordinator
    name, which the go check also gives the launch.

    The coordinator gets a worktree of each of the project's repositories with
    a remote at its default branch, so a new start refuses a repository every
    launch would fail on, with no checkout or no valid default branch, before
    anything is written. A checkout with no remote is a plain folder the
    coordinator reads in place, so it needs no default branch.

    Raises ``WorkItemProjectNotFound``, ``WorkItemRepositoryError`` naming the
    repository, or ``AskError`` with ``coordinator_running`` while the owner's
    coordinator for the project is open.
    """
    ask_id = f"coordinator-{uuid5(NAMESPACE_URL, f'cowork:factory:{owner}:{request.request_id}')}"
    digest = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
        if row is not None and (row.user_id != owner or row.start_request_digest != digest):
            raise AskError(status_code=409, body={"reason": "start_request_conflict"})
        if row is not None and row.launch_failure_reason == COORDINATOR_RUNNING:
            raise AskError(status_code=409, body={"reason": COORDINATOR_RUNNING})
        project = coordinator_project(session=session, project_id=str(request.project_id))
        running = False
        if row is None:
            from cowork.factory.coordinator_lifecycle import stale_start

            running = stale_start(session=session, owner=owner, project_id=project.project_id)
            if not running:
                check_coordinator_repositories(session=session, project_id=project.project_id)
            # Older sidecars reopened a metering-held coordinator ask. This click replaces it.
            for previous in session.exec(select(AskRow).where(
                AskRow.user_id == owner, AskRow.project_id == project.project_id, AskRow.state == "open",
                col(AskRow.work_item_id).is_(None), col(AskRow.proposal)["flow_agent"].as_string() == "coordinator",
                AskRow.launch_failure_reason == "mindshub_cost_records_pending",
            )).all():
                withdraw_in_transaction(session=session, row=previous, reason="mindshub_cost_records_pending")
            proposal = Proposal(
                flow_agent="coordinator", start_line=coordinator_start_line(label=project.label),
                launch_mode=request.pick.launch_mode, working_folder="", **request.pick.model_dump(exclude={"launch_mode"}),
            )
            row = _open_proposal(
                session=session, ask_id=ask_id, owner=owner, project_id=project.project_id, proposal=proposal,
            )
            row.start_request_digest = digest
            if running:
                # Bind the refusal to this request. A network replay after Cancel cannot raise another
                # offer or, after the old coordinator ends, turn this stale Start into a real launch.
                row.launch_failure_reason = COORDINATOR_RUNNING
                withdraw_in_transaction(session=session, row=row, reason=COORDINATOR_RUNNING)
            else:
                _record_click(
                    session=session, db_uri=db_uri, row=row, proposal=proposal, pick=request.pick,
                    memory_level=request.memory_level,
                )
    notifier_for(db_uri=db_uri).publish()
    if running:
        raise AskError(status_code=409, body={"reason": COORDINATOR_RUNNING})
    return FactoryCoordinatorStartReceipt(proposal_ask_id=ask_id, name=project.name)


def propose_agent(
    *, db_uri: str, owner: str, project_id: str, proposed_by_session_id: str, proposed_by_name: str,
    proposal: AgentProposal,
) -> ProposedAgent:
    """Open a next-agent proposal on a work item, or the current coordinator's replacement card, and answer the card.

    The ask names no session, so the coordinator keeps working while it waits.
    The proposal stores the coordinator's session id and its launch name,
    which the card shows as the proposer.
    While the work item's own first agent's card can still start it, because it
    waits for the user's Start or no launch has used that Start yet, or this
    coordinator's proposal of the same agent on the same work item is open, it
    answers that card with its ``waiting_agent`` and opens nothing, so the work
    item has one Start.
    Raises ``WorkItemNotFound`` for a work item outside the project, and
    ``ProposalRefused`` for a work item that is neither a Draft nor In
    progress, a to-do, a ``work_kind`` other than the work item's own, or a
    ``part_label`` on an agent other than Build.
    """
    if proposal.part_label is not None and proposal.flow_agent != "build":
        raise ProposalRefused("only Build runs in parts")
    if proposal.replaces is not None:
        from cowork.factory.coordinator_lifecycle import CoordinatorChanged, propose_replacement

        if proposal.replaces not in (proposed_by_session_id, proposed_by_name):
            raise ProposalRefused("a coordinator may replace only itself")
        try:
            return ProposedAgent(ask_id=propose_replacement(
                db_uri=db_uri, owner=owner, project_id=project_id, session_id=proposed_by_session_id,
            ))
        except CoordinatorChanged as exc:
            raise ProposalRefused("the coordinator changed") from exc
    assert proposal.work_item_id is not None
    with write_transaction(db_uri=db_uri) as session:
        item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=proposal.work_item_id)
        if item.project_id != project_id:
            raise WorkItemNotFound
        if item.state not in ("draft", "in_progress"):
            raise ProposalRefused("the work item is closed")
        if item.item_type == "todo":
            # Only the person's Start makes a to-do a work item an agent can take.
            raise ProposalRefused("the work item is a to-do")
        if item.work_kind is not None and proposal.work_kind not in (None, item.work_kind):
            raise ProposalRefused("the work item has another kind of work")
        if proposal.work_kind == PR_FIX and item.work_kind != PR_FIX:
            # Only the Start box makes Fix my PR, after it checks the PR.
            raise ProposalRefused("Fix my PR starts from the Start box")
        own = first_start_row(session=session, owner=owner, work_item_id=item.id)
        if own is not None and first_start_waits(row=own) and first_agent_may_start(
                session=session, ask_id=own.ask_id, item=item):
            return ProposedAgent(ask_id=own.ask_id, waiting_agent=first_agent(item.work_kind))
        already = open_proposal_from(
            session=session, owner=owner, project_id=project_id, work_item_id=item.id,
            proposed_by_session_id=proposed_by_session_id, flow_agent=proposal.flow_agent,
        )
        if already is not None:
            return ProposedAgent(ask_id=already, waiting_agent=proposal.flow_agent)
        # The card starts Claude Code only and follows no kind's row, so it opens on Claude Code's defaults with
        # no kind of work: the user's default pick, or else the recommendation.
        opening = resolve_start_prefill(
            session=session, owner=owner, project_id=project_id, work_kind=None, mode=item.mode,
            harness="claude_code", supported_harnesses=("claude_code",),
        )
        opened = Proposal(
            **proposal.model_dump(exclude={"work_item_id", "work_kind"}),
            work_item_id=item.id, work_kind=item.work_kind or proposal.work_kind,
            **opening.prefill.model_dump(exclude={"mode"}), repositories=item.repositories, working_folder="",
            proposed_by_session_id=proposed_by_session_id, proposed_by_name=proposed_by_name,
        )
        ask_id = f"propose-{uuid4()}"
        row = _open_proposal(session=session, ask_id=ask_id, owner=owner, project_id=project_id, proposal=opened)
        row.start_opening = opening.model_dump(mode="json")
    notifier_for(db_uri=db_uri).publish()
    return ProposedAgent(ask_id=ask_id)


def get_launch_opening(*, db_uri: str, owner: str, work_item_id: str, ask_id: str | None) -> FactoryLaunchOpening:
    """Recover a specific Start, or the latest later Start after navigation."""
    with read_transaction(db_uri=db_uri) as session:
        query = select(AskRow).where(
            AskRow.user_id == owner, AskRow.work_item_id == work_item_id, AskRow.kind == "next_agent",
            AskRow.state == "answered", col(AskRow.go_recorded_at).is_not(None),
        )
        if ask_id is None:
            query = query.where(col(AskRow.handoff).is_not(None))
        else:
            query = query.where(AskRow.ask_id == ask_id)
        row = session.exec(query.order_by(col(AskRow.go_recorded_at).desc(), col(AskRow.opened_seq).desc()).limit(1)).first()
        if (row is None or row.go_pick is None or not row.proposal or row.go_start_line is None
                or _cancelled_anton_launch(session=session, row=row) or _closed_anton_item(session=session, row=row)):
            raise AskError(status_code=404, body={"detail": "launch_opening_not_found"})
        proposal = Proposal.model_validate(row.proposal)
        return FactoryLaunchOpening(
            work_item_id=work_item_id, ask_id=row.ask_id, opened_seq=row.opened_seq,
            original_opening=row.start_request_digest is not None and is_original_opening(session=session, row=row),
            work_kind=proposal.work_kind, flow_agent=row.go_pick["flow_agent"],
            state="used" if row.go_used_at is not None else "approved", pick=displayed_pick(row.go_pick),
            opening=row.start_opening, session_id=_visible_launch(session=session, row=row), start_line=row.go_start_line,
        )
