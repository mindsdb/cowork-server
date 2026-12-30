"""Bodies the factory's routes answer with."""

import functools
import hashlib
import re
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, Self, get_args

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NonNegativeInt, StrictBool, model_validator

from cowork.factory.ask_records import Harness, OpenAsk, PlanRestart
from cowork.factory.contract import AnswerHistoryWithdrawal, ClaudeStartEffort, ModelId
from cowork.factory.event_stream import FactoryEventFrame
from cowork.factory.go_records import GoPick
from cowork.factory.inbox_new import UnreadEntry
from cowork.factory.library_contracts import PageId
from cowork.factory.measurement_contracts import CoverageUnpricedReason, Effort, Maker, TurnSource
from cowork.factory.session_state import SessionRow
from cowork.factory.work_item_contracts import CloseHandoff, CoordinatorSuggestion, WorkItem, WorkItemRepository

#: The folder of contract markers, one ``<marker>.md`` file for each change to
#: the factory API. It ships in the wheel with the rest of the ``cowork`` package.
FACTORY_API_MARKERS_DIR = Path(__file__).parent / "api_markers"

#: A contract marker's name: lowercase letters and digits in words joined by
#: single hyphens. cowork's src/renderer/cowork/factory/factoryVersion.js
#: mirrors this pattern and ``FACTORY_API_MARKER_MAX_CHARS``, and cowork's
#: src/shared/factory-contract.test.ts checks the mirror against the files in
#: ``FACTORY_API_MARKERS_DIR``. Change both sides together.
FACTORY_API_MARKER_PATTERN = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"

#: The longest contract marker name, in characters.
FACTORY_API_MARKER_MAX_CHARS = 64


def read_api_markers(*, folder: Path) -> tuple[str, ...]:
    """The sorted contract markers that ``folder`` holds.

    Each change to the factory API adds its own ``<marker>.md`` file, whose one
    or two sentences say what the change adds, so two changes never edit the
    same line. A caller reads the set from ``GET /api/v1/factory/version``
    before it relies on any other factory route, and checks for the markers it
    needs. Files without the ``.md`` suffix are not markers.

    Raises ``ValueError`` for a name that fails ``FACTORY_API_MARKER_PATTERN``
    or is longer than ``FACTORY_API_MARKER_MAX_CHARS``, and for a folder with
    no marker, which is how a build that dropped the files would show.
    """
    markers = sorted(path.stem for path in folder.glob("*.md"))
    if not markers:
        raise ValueError(f"no factory API marker in {folder}")
    for marker in markers:
        if len(marker) > FACTORY_API_MARKER_MAX_CHARS or not re.fullmatch(FACTORY_API_MARKER_PATTERN, marker):
            raise ValueError(f"factory API marker {marker!r} in {folder} is not a valid marker name")
    return tuple(markers)


@functools.cache
def factory_api_markers() -> tuple[str, ...]:
    """The contract markers this server speaks, read once from ``FACTORY_API_MARKERS_DIR``."""
    return read_api_markers(folder=FACTORY_API_MARKERS_DIR)


def factory_api_digest(*, markers: Iterable[str]) -> str:
    """The first 12 hex characters of the SHA-256 of the sorted markers joined
    by newlines, in UTF-8. The order the markers come in doesn't change it.

    cowork's src/renderer/cowork/factory/factoryVersion.js mirrors this digest,
    and cowork's src/shared/factory-contract.test.ts checks the mirror against
    the files in ``FACTORY_API_MARKERS_DIR``.
    """
    return hashlib.sha256("\n".join(sorted(markers)).encode("utf-8")).hexdigest()[:12]


#: The longest branch name ``FactoryVersion`` carries, in code points as
#: Python's ``len()`` counts them; ``cowork.factory.checkout`` answers no branch
#: for a longer one. cowork's src/renderer/cowork/factory/factoryVersion.js
#: mirrors this bound and ``FACTORY_COMMIT_PATTERN``. Change both sides together.
FACTORY_BRANCH_MAX_CHARS = 255

#: A full commit SHA as ``FactoryVersion`` carries it: 40 lowercase hex digits.
FACTORY_COMMIT_PATTERN = r"^[0-9a-f]{40}$"


class FactoryVersion(BaseModel):
    """Which factory API contract markers this server speaks, and the source it runs.

    cowork's src/renderer/cowork/factory/factoryVersion.js mirrors every
    field, and reads a body without ``branch`` and ``commit`` as an older
    sidecar's.
    """

    #: ``factory_api_digest`` of ``factory_api_markers``, which tells a caller
    #: in one comparison whether the set changed.
    factory_api_version: str = Field(default_factory=lambda: factory_api_digest(markers=factory_api_markers()))
    #: The sorted contract markers, ``factory_api_markers()``.
    factory_api_markers: list[str] = Field(default_factory=lambda: list(factory_api_markers()))
    # The desktop checks this before enabling the memory modes on older factory sidecars.
    rule_cards: Literal[True] = True
    # The desktop checks this before it says that Autopilot saves lessons and repository facts with no card.
    autopilot_saves: Literal[True] = True
    #: The sidecar checkout's branch, such as ``factory-m0``; ``None`` when HEAD
    #: is detached or the sidecar doesn't run from a git checkout
    #: (``cowork.factory.checkout``).
    branch: str | None = Field(default=None, max_length=FACTORY_BRANCH_MAX_CHARS)
    #: The sidecar checkout's full commit SHA, or ``None`` outside a checkout.
    commit: str | None = Field(default=None, pattern=FACTORY_COMMIT_PATTERN)


#: The event kinds that order an Inbox entry without marking it New: the
#: user's answer to an ask, the user's last action on the item, and the end of
#: an agent's wait. The New rule (``inbox_new``) decides which events mark New,
#: and its marks order the entry too; cowork's
#: src/renderer/cowork/factory/inbox/inboxModel.ts orders the In progress and
#: Idle groups by the ``changed_seq`` both give.
INBOX_ORDER_ONLY_KINDS = frozenset({"ask.answered", "waiting.cleared"})

#: Fields whose changes update an Inbox entry. The pending reason also advances the
#: generation used to distinguish a new Close prompt from one another window resolved.
INBOX_USER_FIELDS = ("title", "priority", "due", "work_kind", "repositories", "state", "mode", "pending_close")


class DeniedDraftPr(BaseModel):
    """A current writer's settled Deny. The next-agent request echoes its ask ID and opening sequence."""

    session_id: str
    ask_id: str
    opened_seq: int = Field(gt=0)


class StartSignOff(BaseModel):
    """The Sign off that counts for a work item's current Plan, as the next-agent route reads it: the Plan's own, or
    the one an earlier Plan's draft left it (``handoffs.approved_start_draft``). cowork mirrors it as
    ``StartSignOff`` in ``src/shared/factory-contract.ts``; change both sides together."""

    #: The current Plan's session (``handoffs.current_flow_session``), which the Sign off counts for.
    session_id: str
    #: Whether Build waits for the signed draft's Linear ticket (``handoffs.linear_ticket_pending``): the Sign off
    #: left the ticket due, and the work item can still take it. The route refuses Build as ``linear_ticket_due``
    #: while this is True.
    linear_ticket_due: bool


#: What ``GET /api/v1/factory/state`` leaves out unless its ``?include=`` names it. ``repositories`` sends each work
#: item's repositories. ``dropped`` sends each work item whose ``closed_reason`` is ``dropped``, whose
#: ``pending_close`` is null and none of whose agents still runs. A dropped item is sent either way while its
#: ``pending_close`` is set, since the window finishes that close from the snapshot. It is also sent while one of its
#: agents still runs, as the close's checks count them, since the Inbox keeps it In progress until the close ends that
#: agent (``work_items.read_listed_work_items``). The parameter repeats, so ``?include=repositories&include=dropped``
#: sends both. cowork's ``src/shared/factory-contract.ts`` mirrors them as ``FACTORY_STATE_INCLUDES`` and
#: ``FactoryStateInclude``; change both sides together.
FactoryStateInclude = Literal["repositories", "dropped"]
FACTORY_STATE_INCLUDES: tuple[FactoryStateInclude, ...] = get_args(FactoryStateInclude)


class SnapshotWorkItem(WorkItem):
    """A work item as the snapshot carries it, with where its Inbox entry last changed."""

    #: The work item's repositories, or None when the read left them out: ``GET /api/v1/factory/state`` sends them
    #: only with ``?include=repositories``. An empty list means the work item has no repository.
    repositories: list[WorkItemRepository] | None

    #: The seq of the item's newest New mark (``inbox_new``), or of its last
    #: event of a kind in ``INBOX_ORDER_ONLY_KINDS``, its own or one of its
    #: agents', or of its creation or the user's last change to a field in
    #: ``INBOX_USER_FIELDS``, whichever is newest; 0 when none is left.
    changed_seq: NonNegativeInt
    #: The project coordinator's newest suggestion for the work item or to-do (``coordinator_suggestions``), or
    #: None, as always while "Suggest each agent's picks" is off.
    suggestion: CoordinatorSuggestion | None = None
    #: What the project coordinator noted for Plan, in Markdown, or None where it noted nothing: an agent's reading of
    #: the work, never the user's words. Plan's start line quotes them. They are no pick, so "Suggest each agent's
    #: picks" hides none of them (``coordinator_suggestions.coordinator_notes``).
    coordinator_notes: str | None = None
    #: Whether the Linear ticket that a signed Plan waits for can still be created (``handoffs.takes_linear_ticket``).
    #: It says so only while the item is in progress at Plan, where that wait happens, and is False on every other item.
    takes_linear_ticket: bool
    #: The Sign off that counts for the item's current Plan (``StartSignOff``), or None while the item is in progress
    #: at Plan and its Plan isn't signed off, and on every other item.
    start_sign_off: StartSignOff | None
    #: Present only while the person can choose Review without a PR or Send back with a note.
    denied_draft_pr: DeniedDraftPr | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Whether a hand-off on the open item is on its way to an agent: a Start whose launch hasn't used its go yet
    #: (``handoffs.starts_on_their_way``), or a Sign off whose line hasn't started the agent's next turn yet
    #: (``sign_off_line.lines_on_their_way``). The Inbox keeps such an item In progress through the hand-off, when no
    #: agent of it runs and no ask of it is open. cowork mirrors it as ``InboxWorkItem.handoff_under_way``.
    handoff_under_way: bool = False
    #: The agent whose stage, the one the item is at, the person has accepted (``handoffs.done_stage_session``), so
    #: the window reads that stage Done before the next one starts; None while it isn't done, and on a closed item.
    #: cowork mirrors it as ``InboxWorkItem.done_stage_session``.
    done_stage_session: str | None = None
    #: The hand-off the person can close instead of starting its successor, echoed to the Done route.
    close_handoff: CloseHandoff | None = None
    #: The version of the item's User story that holds the plan the person signed off last
    #: (``user_story.signed_story_versions``), or None before a sign-off.
    signed_story_version: int | None = None
    #: The work item is another person's, and the ``prompts`` that person typed were left out of it.
    prompt_hidden: bool = Field(default=False, exclude_if=lambda value: not value)


class LatestPage(BaseModel):
    """The Library page an agent most recently saved. cowork mirrors it as
    ``AgentLatestPage`` in ``src/shared/factory-contract.ts``; change both sides together."""

    page_id: PageId
    title: str


class SnapshotSessionRow(SessionRow):
    """An Agents row as the snapshot carries it, with whether its newest launch still owes the agent its go's
    start line, and the Library page the agent most recently saved."""

    #: The newest launch, the one ``launch_seq`` names, owes the agent its go's
    #: start line (``session_launches.owes_start_line``): it opened a Codex
    #: tab's trust step, or it is a Start again that no process registered on,
    #: or whose process ran the trust step in its place. The trust step's own
    #: exit leaves such a row Stopped, and a Start again whose start failed
    #: leaves it Failed; in both the group is ``stopped``, and the relaunch
    #: accepts intent ``start_again`` on ``launch_seq``. End agent leaves the
    #: flag as it was and moves the row to Done (group ``ended``), and the
    #: relaunch then refuses Start again.
    #:
    #: A Claude Code launch owes it while no process since the go's first
    #: launch or the newest Start again reached Claude Code, through the
    #: restores and Resumes that brought such a process back, and no
    #: ``session.ended`` follows it, as when desktop main stopped one at its
    #: folder-trust prompt. Such a row reads a start state, as
    #: ``waiting_on_trust``, and the snapshot reads a Claude Code row's
    #: launch only in a start state or Stopped. The
    #: relaunch accepts intent ``start_again`` on ``launch_seq`` while no live
    #: process may still reach Claude Code: none registered, the process left
    #: its exit receipt, or the row reads ``waiting_on_trust``. A
    #: process that exited at the prompt on its own leaves the row Failed and
    #: owes none, and End agent leaves it Done; the Failed row's Resume sends
    #: the go's line instead. False on every other row.
    #:
    #: A trust step desktop main opened in place of a restore's, Resume's or
    #: Reopen's ``codex resume`` owes none, though ``trust_step`` is true on its
    #: row too. Its own exit leaves a ``codex_tab`` row Stopped with
    #: ``action_code`` ``resume``, ``trust_step`` true and this false, and the
    #: relaunch accepts intent ``resume`` on ``launch_seq`` whether or not
    #: desktop main still holds the tab. A quit during that trust step stores
    #: no end, so the row keeps its state and the next start's restore
    #: relaunches it.
    owes_start_line: bool
    #: True once the current Codex tab launch has waited 30 seconds for request telemetry.
    codex_telemetry_missing: bool = False
    #: The listed page of an analysis kind (``library_contracts.ANALYSIS_KINDS``)
    #: the agent most recently saved with ``library_write`` in its project: its
    #: own page or a page it saves through an update grant, whichever it saved
    #: last (``session_launches.latest_page_ids_in_transaction``). A later save
    #: of one of its pages by the user or another agent doesn't change it. An
    #: archived page doesn't count, so the agent's save before it names the
    #: page. A resume card is no such page. None when the agent saved none, and
    #: on every row of a snapshot read with no owner. cowork shows it on an
    #: Anton agent's row.
    latest_page: LatestPage | None
    #: The Effort and Ultracode an approval of the agent's own plan restarts the
    #: process of the launch ``launch_seq`` names with (``plan_picks.launch_restart``):
    #: the newest plan ask the agent opened since that launch closed as answered
    #: with a held approval, whose PostToolUse stopped the agent. The window ends
    #: that process and starts the agent again when it reads a value here, and
    #: the relaunch answers ``held_plan_go``. None once a later launch is on
    #: record, so no process that carries the go is ended for it, when the hold
    #: was discarded or the terminal's answer won, and on every other row. None
    #: too once that launch closed, as after End agent or its process's own exit;
    #: a quit leaves it open. A start again that failed leaves the row None while
    #: the agent's next relaunch still answers ``held_plan_go``
    #: (``contract.ClaudeRelaunchAnswer``).
    #: Mirrored in cowork's src/shared/factory-contract.ts.
    plan_restart: PlanRestart | None = None
    #: The label of the part this agent builds, such as ``b``, from the proposal of the go that launched it
    #: (``launch_frame.launch_part_labels``); None for every agent that builds no part, Build's own included. A
    #: part's agent carries it from its launch, before the work item's ``parts`` name its session. cowork nests
    #: such an agent under Build in the Agents list.
    part_label: str | None = None
    #: The ids of the stops the agent's skill declares that a person approved in this attempt of its stage
    #: (``skill_stops.approved``), in the stage's order, the answers given to an agent that it continues included. The
    #: window's lists read no history, so this tells them which stops are behind the agent. Left out when empty.
    #: Mirrored in cowork's ``InboxAgent`` (src/renderer/cowork/factory/inbox/inboxModel.ts).
    approved_stops: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: Text of Cowork's still starts the Idle agent's next turn (``agent_rest.texts_on_their_way``), as a close counts
    #: it, so the window reads the agent Working. False on an agent that isn't Idle.
    text_on_its_way: bool = False
    #: In org mode, the person whose agent it is; left out on the desktop.
    author_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The window may start this agent again now for the picks it saved, which ``runs_on`` says the agent's process
    #: doesn't run on yet: nothing the end of that process would cut is left (``agent_rest.picks_restart_due``). The
    #: window then asks desktop main, which checks the Terminal for unsent text first. Left out when false.
    #: Mirrored in cowork's ``InboxAgent`` (src/renderer/cowork/factory/inbox/inboxModel.ts).
    picks_restart_due: bool = Field(default=False, exclude_if=lambda value: not value)


class SessionCost(BaseModel):
    """One recorded agent's cost and working time over all its conversations.
    The money, in micro-USD, and the time come from its run rollup
    (``factory_run_rollups``). cowork's Agents list reads these fields;
    change both sides together."""

    session_id: str
    #: The list price of the agent's priced requests.
    usd_priced: NonNegativeInt
    #: The agent's requests with no price.
    unpriced_requests: NonNegativeInt
    #: ``usd_priced`` when every request has a price, else ``None``.
    usd_list: NonNegativeInt | None
    working_seconds: float
    #: The models that answered a MindsHub request in place of the model its
    #: requested alias named in the price catalog when the request settled (a
    #: failover), each once, in the order they first answered; empty when every
    #: request got that model. A request on the user's own Claude sign-in never
    #: names one.
    served_by: list[str] = Field(default_factory=list)
    #: True when the agent's telemetry reading
    #: (``cowork.factory.coverage.TelemetryReading``) says so: its newest launch
    #: left Cowork's telemetry out (``telemetry`` ``user_exporter``), or no
    #: request record reached its newest turn that ended over 30 seconds
    #: earlier. Also true when its row's ``watch_codes`` hold
    #: ``cost_unavailable``. Either way requests can be missing from the totals.
    #: A Codex tab whose telemetry stopped arriving keeps its settled spend in
    #: view, beside its row's ``codex_telemetry_missing``.
    cost_unavailable: bool


class TodayTotals(BaseModel):
    """The signed-in owner's agents' cost and working time since the
    sidecar's local midnight; zeros when no owner is signed in. cowork's
    Agents list reads these fields (src/renderer/cowork/factory/inbox/inboxModel.ts);
    change both sides together."""

    #: The sidecar's local midnight, in UTC.
    since: AwareDatetime
    #: The list price of the owner's priced requests that began at or after ``since``.
    usd_priced: NonNegativeInt = 0
    #: The owner's requests with no price that began at or after ``since``.
    unpriced_requests: NonNegativeInt = 0
    #: The working time of the owner's turns that began at or after ``since``.
    working_seconds: float = 0
    #: The owner's agents whose cost is unavailable (``SessionCost.cost_unavailable``), a deleted project's
    #: coordinator included though ``session_costs`` leaves it out, and that were
    #: active from ``since`` on: a first launch then, a turn that ended then or is still running, or a request
    #: that began then. The total leaves their spend out; an agent that ended before ``since`` spent nothing since.
    agents_without_cost: NonNegativeInt = 0


#: The most answered change cards ``FactoryState.recent_change_cards`` lists.
RECENT_CHANGE_CARDS_LIMIT = 20


class ChangeCard(OpenAsk):
    """An answered change card, with each row's result in ``changes``."""

    #: The indexes of the applied rows whose Undo the window offers: each row's field still holds the value the
    #: apply set. A field changed since, or a kind the apply fixed, offers none.
    undo_available: list[int]


class FactoryStartedRows(BaseModel):
    """A new work item as the lean snapshot carries it, with its open asks, read just after the Start box's create
    in its own transaction, so the window that started it draws its row before its next read of the state. The
    window keeps these rows until it reads a snapshot at or past ``as_of_seq``. Mirrored in cowork's
    src/shared/factory-contract.ts."""

    epoch: int
    as_of_seq: int
    #: The new work item, or none when the owner no longer holds it.
    work_items: list[SnapshotWorkItem]
    open_asks: list[OpenAsk]


class FactoryState(BaseModel):
    """The snapshot a consumer loads before it subscribes to the stream."""

    #: The last ``seq`` the snapshot includes; subscribe after it.
    as_of_seq: int
    #: The stream's epoch, so a consumer can subscribe with
    #: ``?after=<epoch>:<as_of_seq>``, which an ``EventSource`` can send, or
    #: ``Last-Event-ID: <epoch>:<as_of_seq>``, and get **409** if a restore
    #: moved the epoch between the two calls.
    epoch: int
    #: The parts beyond the lean answer this read sent (``FactoryStateInclude``), sorted and each once, so a consumer
    #: can tell a snapshot with no dropped work item from one that left them out. Empty when the read named none.
    included: list[FactoryStateInclude] = Field(default_factory=list)
    open_asks: list[OpenAsk] = Field(default_factory=list)
    #: Today’s saved rule cards whose effective slot versions can still be undone.
    recent_rule_saves: list[OpenAsk] = Field(default_factory=list)
    #: The signed-in owner's answered change cards with an applied or refused row, newest answer first, at most
    #: ``RECENT_CHANGE_CARDS_LIMIT``: each card answered in the last 24 hours, and each older one with an Undo
    #: still available.
    recent_change_cards: list[ChangeCard] = Field(default_factory=list)
    #: The signed-in owner's last 50 expired asks whose card closes to one row,
    #: newest first: MCP questions, a Codex engine's approvals and questions,
    #: and an Anton agent's questions and approval cards.
    recent_expired_asks: list[OpenAsk] = Field(default_factory=list)
    #: The signed-in owner's last 50 Anton and Codex engine asks that a quit or restart withdrew
    #: as "Cowork restarted", newest close first, each with its ``closed_at``
    #: and ``withdrawal_reason``. A window that loads after the relaunch never
    #: saw the close's event, so this list is how it shows the card closed.
    recent_restarted_asks: list[OpenAsk] = Field(default_factory=list)
    sessions: list[SnapshotSessionRow] = Field(default_factory=list)
    #: The signed-in owner's work items, open and closed, oldest first by
    #: creation time and then by ID; empty when no owner is signed in. The
    #: dropped ones whose ``pending_close`` is set or whose agent still runs,
    #: and every other dropped one only when the read includes ``dropped``
    #: (``FactoryStateInclude``), while other lists can still name them.
    work_items: list[SnapshotWorkItem] = Field(default_factory=list)
    #: The signed-in owner's New Inbox entries at ``as_of_seq``, each with its
    #: line's code and values; empty when no owner is signed in.
    unread: list[UnreadEntry] = Field(default_factory=list)
    #: The cost of each of the signed-in owner's agents in ``sessions`` that
    #: has a session record; empty when no owner is signed in.
    session_costs: list[SessionCost] = Field(default_factory=list)
    today: TodayTotals


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)
_MAX_SEQ = 2**63 - 1


class AnswerCursor(BaseModel):
    """Where a page of the answer history ends: its last ask's close and opening. The next page holds the asks
    that closed before it, or at the same time and opened before it.

    On the wire it is one opaque string, the close in microseconds since the epoch and the opening's seq,
    such as ``1797159389123456_4211``.
    """

    model_config = ConfigDict(frozen=True)

    closed_at: AwareDatetime
    #: At most SQLite's largest integer, so a cursor never fails the read.
    opened_seq: int = Field(gt=0, le=_MAX_SEQ)

    def encode(self) -> str:
        return f"{(self.closed_at - _EPOCH) // _MICROSECOND}_{self.opened_seq}"

    @classmethod
    def decode(cls, value: str) -> Self:
        """The cursor ``encode`` wrote. Anything else raises ``ValueError``, which the route answers with 422."""
        micros, _, seq = value.partition("_")
        if not (micros.isascii() and micros.isdigit() and seq.isascii() and seq.isdigit()):
            raise ValueError("an answer cursor is the next_before a page gave")
        try:
            closed_at = _EPOCH + int(micros) * _MICROSECOND
        except OverflowError as error:
            raise ValueError("an answer cursor is the next_before a page gave") from error
        if not 0 < int(seq) <= _MAX_SEQ:
            raise ValueError("an answer cursor is the next_before a page gave")
        return cls(closed_at=closed_at, opened_seq=int(seq))


class AnswerHistoryQuery(BaseModel):
    """Which closed asks ``GET /api/v1/factory/answers`` lists: one work item's, or one agent's."""

    work_item_id: str | None = None
    #: The agent, as ``AskRow.session_id`` names it.
    session_id: str | None = None
    #: A page's ``next_before``, to read the page after it; None reads the newest.
    before: str | None = Field(default=None, max_length=40)
    limit: int = Field(default=100, ge=1, le=200)

    @model_validator(mode="after")
    def _one_subject(self) -> Self:
        if (self.work_item_id is None) == (self.session_id is None):
            raise ValueError("name exactly one of work_item_id and session_id")
        if self.before is not None:
            AnswerCursor.decode(self.before)
        return self

    @property
    def cursor(self) -> AnswerCursor | None:
        return None if self.before is None else AnswerCursor.decode(self.before)


class AnsweredAsk(OpenAsk):
    """A closed ask as the answer history carries it."""

    #: History includes the reason a finding question closed when an answer appeared on the page.
    withdrawal_reason: AnswerHistoryWithdrawal | None = Field(default=None, exclude_if=lambda value: value is None)

    #: The picks the user clicked Start on, for a next-agent ask whose go is recorded; None for every other
    #: ask, such as one closed with Not now.
    go_pick: GoPick | None = None


class AnswerHistory(BaseModel):
    """One page of the signed-in owner's closed asks of a work item or an agent, newest close first.

    Each ask is answered, answered in its tab, withdrawn or expired, and carries ``closed_at``. A withdrawn ask
    carries ``withdrawal_reason`` when its reason is one ``AnswerHistoryWithdrawal`` names. An answered sign-off that Send back
    answered carries the user's note as ``handoff.note``. A typed answer to a question keeps only its length,
    ``answer_chars``, never its words, a Library page question's included. The page is empty when no owner is
    signed in.
    """

    asks: list[AnsweredAsk]
    #: The page's ``AnswerCursor`` when the page is full, to pass as ``before`` for the next page; None on the last
    #: page.
    next_before: str | None


class StreamRefusal(BaseModel):
    """Why ``GET /api/v1/factory/stream`` refused a cursor.

    ``cursor_stale`` (409): the cursor is from another epoch or past the
    newest event, so the consumer loads the snapshot again. ``cursor_invalid``
    (400): ``Last-Event-ID`` isn't ``<epoch>:<seq>``, or ``?after=`` is
    neither that nor a bare ``<seq>``.
    """

    error: Literal["cursor_stale", "cursor_invalid"]


class SessionPicksWrite(BaseModel):
    """A hosted Claude Code agent's composer picks for its next resume, which
    ``PUT /api/v1/factory/sessions/{session_id}/picks``
    (``cowork.factory.contract.SESSION_PICKS_PATH``) takes. The composer sends
    its whole pick. cowork's src/shared/factory-contract.ts mirrors its
    fields; change both sides together."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: None keeps the agent's model.
    model: ModelId | None
    #: None picks Default effort: the resume passes no ``--effort``.
    effort: ClaudeStartEffort | None
    ultracode: StrictBool


class SessionPicks(BaseModel):
    """The agent's pick after a ``SESSION_PICKS_PATH`` save, as its Agents row
    holds it. cowork's src/shared/factory-contract.ts mirrors its fields;
    change both sides together."""

    model_config = ConfigDict(frozen=True)

    model: str | None
    effort: Effort | None
    ultracode: bool


class WorkItemEventsPage(BaseModel):
    """One page of a work item's stored events, which
    ``GET /api/v1/factory/work-items/{work_item_id}/events``
    (``cowork.factory.contract.WORK_ITEM_EVENTS_PATH``) answers. cowork's
    src/shared/factory-contract.ts mirrors its fields; change both sides
    together.

    A consumer reads pages with ``?after=`` set to the last item's ``seq``
    and ``?epoch=`` set to the first page's ``epoch`` while ``more`` is true,
    then follows the stream from ``<epoch>:<as_of_seq>`` of the last page.
    """

    #: The work item's events with ``seq`` above ``?after=`` and at or below
    #: ``as_of_seq``, in ``seq`` order, as ``cowork.factory.work_item_events``
    #: selects them. Each is the body the stream's frame carries for the
    #: owner's own event (``cowork.factory.event_stream.frame_body``). A page
    #: holds up to ``?limit=`` of them, and stops sooner past about
    #: ``SESSION_EVENTS_PAGE_BYTES`` of JSON.
    items: list[FactoryEventFrame]
    #: The stream's last ``seq`` when the page was read, which may name
    #: another work item's event; not the last item's ``seq``.
    as_of_seq: int
    #: The stream's epoch from the same read.
    epoch: int
    #: Whether more of the work item's events with ``seq`` at or below
    #: ``as_of_seq`` follow this page.
    more: bool


#: The coverage route's path, relative to the factory router, which serves
#: under ``/api/v1/factory``. ``cowork.factory.coverage_routes`` serves the
#: body, which ``cowork.factory.coverage.read_factory_coverage`` reads. cowork's
#: src/renderer/cowork/factory/health/coverage.ts mirrors the path, the
#: literals and the models below. Change both sides together.
FACTORY_COVERAGE_PATH = "/coverage"

#: The usage summary route's path, relative to the factory router.
#: ``cowork.factory.usage_summary_routes`` serves the .zip, which
#: ``cowork.factory.usage_summary.read_usage_summary`` reads. cowork's
#: src/renderer/cowork/factory/health/usageSummary.ts mirrors it as
#: ``/factory/usage-summary``. Change both sides together.
FACTORY_USAGE_SUMMARY_PATH = "/usage-summary"

#: Reasons supported by the desktop Health breakdown, plus its fallback for older
#: missing or unrecognized reasons. The usage summary exports every recorded reason.
#: cowork's src/renderer/cowork/factory/health/coverage.ts mirrors these values.
CountedUnpricedReason = CoverageUnpricedReason | Literal["unknown"]

#: Whether a session's telemetry reaches Cowork, read from its newest launch.
#: ``off_user_exporter``: a Claude Code launch recorded ``telemetry``
#: ``user_exporter``. ``off_nothing_arriving``: Cowork's telemetry block was
#: set but no request record, settled or waiting, arrived for that launch's
#: newest turn that ended over 30 seconds earlier. ``codex_not_arriving``: a
#: Codex tab's launch recorded ``telemetry`` ``user_exporter``, or a request
#: its hooks saw on that launch still had no telemetry 30 seconds later
#: (``codex_health``).
#: ``not_used``: the session's requests reach the records another way (Code
#: mode's proxy, Anton's sink).
TelemetryState = Literal["on", "off_user_exporter", "off_nothing_arriving", "codex_not_arriving", "not_used"]

#: The five launch paths: Claude Code on the user's sign-in or on MindsHub, a
#: Codex tab, Code mode's Codex engine, and Anton.
LaunchPath = Literal["claude_own_login", "claude_mindshub", "codex_tab", "codex_engine", "anton"]

#: The harnesses engineers are counted by, with Codex's tab and engine counted
#: as one harness.
EngineerHarness = Literal["claude_code", "codex", "anton"]

#: The shipping Health client displays only the MindsHub payer bucket.
AntonPayer = Literal["mindshub"]


class CoverageGroup(BaseModel):
    """One group of the coverage query: turns of one harness, launch path,
    harness version, user and turn source.

    ``agent`` takes ``Harness`` from ``cowork.factory.ask_records``, which asks
    use too.
    """

    agent: Harness
    launch_path: LaunchPath
    harness_version: str | None = None
    #: The user whose sessions took these turns.
    user_id: str = Field(min_length=1)
    source: TurnSource
    #: Turns with ``complete`` true.
    turns: NonNegativeInt
    #: Of ``turns``, those with at least one request record.
    turns_with_requests: NonNegativeInt
    #: Turns with ``complete`` false, counted apart, since some of their
    #: requests may be missing.
    incomplete_turns: NonNegativeInt
    #: The requests of the group's turns, complete or not, by who made them.
    #: The counts below cover the same requests.
    requests_by_maker: dict[Maker, NonNegativeInt] = Field(default_factory=dict)
    #: Requests with a list price.
    priced_requests: NonNegativeInt = 0
    #: Unpriced requests with a reason in the desktop Health vocabulary.
    unpriced_requests_by_reason: dict[CountedUnpricedReason, NonNegativeInt] = Field(default_factory=dict)
    #: An Anton group's requests by payer; empty for every other harness.
    anton_requests_by_payer: dict[AntonPayer, NonNegativeInt] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _turns_with_requests_fit_in_turns(self) -> Self:
        if self.turns_with_requests > self.turns:
            raise ValueError("turns_with_requests counts some of turns, so it can't exceed turns")
        return self


class EngineerCount(BaseModel):
    """Engineers per harness, with Codex counted as one harness and split by
    launch path, such as "Codex: 1 engineer (1 engine, 0 tab)"."""

    harness: EngineerHarness
    engineers: NonNegativeInt
    per_path: dict[LaunchPath, NonNegativeInt] = Field(default_factory=dict)


class SessionCoverage(BaseModel):
    """What the window shows for one open session."""

    session_id: str = Field(min_length=1)
    #: The share of the session's turns with at least one hook event, from 0
    #: to 1; ``None`` while it has no turn.
    hook_turn_share: float | None = Field(default=None, ge=0, le=1)
    telemetry: TelemetryState


class FactoryCoverage(BaseModel):
    """The coverage route's body."""

    groups: list[CoverageGroup] = Field(default_factory=list)
    engineers: list[EngineerCount] = Field(default_factory=list)
    sessions: list[SessionCoverage] = Field(default_factory=list)
