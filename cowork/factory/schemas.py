"""Bodies the factory's routes answer with."""

from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, Field, NonNegativeInt, PositiveInt, model_validator

from cowork.factory.ask_records import Harness, OpenAsk
from cowork.factory.go_records import GoPick
from cowork.factory.measurement_contracts import Maker, TurnSource
from cowork.factory.session_state import SessionRow
from cowork.factory.work_item_contracts import WorkItem

#: The version of the factory API this server speaks. A caller reads it before
#: it relies on any other factory route. cowork's
#: src/renderer/cowork/factory/factoryVersion.js mirrors the route's path and
#: the ``factory_api_version`` field.
FACTORY_API_VERSION = 91

#: The longest branch name ``FactoryVersion`` carries, in code points as
#: Python's ``len()`` counts them; ``cowork.factory.checkout`` answers no branch
#: for a longer one. cowork's src/renderer/cowork/factory/factoryVersion.js
#: mirrors this bound and ``FACTORY_COMMIT_PATTERN``. Change both sides together.
FACTORY_BRANCH_MAX_CHARS = 255

#: A full commit SHA as ``FactoryVersion`` carries it: 40 lowercase hex digits.
FACTORY_COMMIT_PATTERN = r"^[0-9a-f]{40}$"


class FactoryVersion(BaseModel):
    """Which factory API version this server speaks, and the source it runs.

    cowork's src/renderer/cowork/factory/factoryVersion.js mirrors
    ``branch`` and ``commit``, and reads a body without them as an older
    sidecar's.
    """

    factory_api_version: int = FACTORY_API_VERSION
    # The desktop checks this before enabling the memory modes on older factory sidecars.
    rule_cards: Literal[True] = True
    #: The sidecar checkout's branch, such as ``factory-m0``; ``None`` when HEAD
    #: is detached or the sidecar doesn't run from a git checkout
    #: (``cowork.factory.checkout``).
    branch: str | None = Field(default=None, max_length=FACTORY_BRANCH_MAX_CHARS)
    #: The sidecar checkout's full commit SHA, or ``None`` outside a checkout.
    commit: str | None = Field(default=None, pattern=FACTORY_COMMIT_PATTERN)


#: The event kinds that mark an Inbox entry New, plus ``ask.answered``, the
#: user's answer to an ask, which is the user's last action on the item.
#: ``ci.state`` is left out: only some of its changes are New. cowork's
#: src/renderer/cowork/factory/inbox/inboxModel.ts orders the In progress and
#: Idle groups by the ``changed_seq`` these give.
INBOX_CHANGE_KINDS = frozenset({
    "ask.opened", "session.trust_pending", "waiting.user", "waiting.cleared", "report.written",
    "limit.resume_needed", "failed", "interrupted", "pr.state", "ask.answered",
})

#: The work item fields only the user changes: a ``work_item.changed`` event
#: that names one of them is the user's last action on the item.
INBOX_USER_FIELDS = ("title", "priority", "due", "work_kind", "repositories", "state", "mode")


class SnapshotWorkItem(WorkItem):
    """A work item as the snapshot carries it, with where its Inbox entry last changed."""

    #: The seq of the item's last event of a kind in ``INBOX_CHANGE_KINDS``
    #: (a New kind or the user's answer to an ask), its own or one of its
    #: agents', or of its creation or the user's last change to a field in
    #: ``INBOX_USER_FIELDS``; 0 when no such event is left.
    changed_seq: NonNegativeInt


class SnapshotSessionRow(SessionRow):
    """An Agents row as the snapshot carries it, with whether its newest launch still owes the agent its go's
    start line."""

    #: The newest launch, the one ``launch_seq`` names, owes the agent its go's
    #: start line (``session_launches.owes_start_line``): it opened a Codex
    #: tab's trust step, or it is a Start again that no process registered on,
    #: or whose process ran the trust step in its place. The trust step's own
    #: exit leaves such a row Stopped, and a Start again whose start failed
    #: leaves it Failed; in both the group is ``stopped``, and the relaunch
    #: accepts intent ``start_again`` on ``launch_seq``. End agent leaves the
    #: flag as it was and moves the row to Done (group ``ended``), and the
    #: relaunch then refuses Start again. False on every other row.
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
    #: True when a launch of the agent left Cowork's telemetry out
    #: (``telemetry`` ``user_exporter``), or its row's ``watch_codes`` hold
    #: ``cost_unavailable``: either way requests can be missing from the totals.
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


class FactoryState(BaseModel):
    """The snapshot a consumer loads before it subscribes to the stream."""

    #: The last ``seq`` the snapshot includes; subscribe after it.
    as_of_seq: int
    #: The stream's epoch, so a consumer can subscribe with
    #: ``?after=<epoch>:<as_of_seq>``, which an ``EventSource`` can send, or
    #: ``Last-Event-ID: <epoch>:<as_of_seq>``, and get **409** if a restore
    #: moved the epoch between the two calls.
    epoch: int
    open_asks: list[OpenAsk] = Field(default_factory=list)
    #: Today’s saved rule cards whose effective slot versions can still be undone.
    recent_rule_saves: list[OpenAsk] = Field(default_factory=list)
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
    #: creation time and then by ID; empty when no owner is signed in.
    work_items: list[SnapshotWorkItem] = Field(default_factory=list)
    #: The cost of each of the signed-in owner's agents in ``sessions`` that
    #: has a session record; empty when no owner is signed in.
    session_costs: list[SessionCost] = Field(default_factory=list)
    today: TodayTotals


class AnswerHistoryQuery(BaseModel):
    """Which closed asks ``GET /api/v1/factory/answers`` lists: one work item's, or one agent's."""

    work_item_id: str | None = None
    #: The agent, as ``AskRow.session_id`` names it.
    session_id: str | None = None
    #: The ``opened_seq`` cursor: only asks opened before it. A page's ``next_before`` gives the next one.
    before: PositiveInt | None = None
    limit: int = Field(default=100, ge=1, le=200)

    @model_validator(mode="after")
    def _one_subject(self) -> Self:
        if (self.work_item_id is None) == (self.session_id is None):
            raise ValueError("name exactly one of work_item_id and session_id")
        return self


class AnsweredAsk(OpenAsk):
    """A closed ask as the answer history carries it."""

    #: The picks the user clicked Start on, for a next-agent ask whose go is recorded; None for every other
    #: ask, such as one closed with Not now.
    go_pick: GoPick | None = None


class AnswerHistory(BaseModel):
    """One page of the signed-in owner's closed asks of a work item or an agent, newest opening first.

    Each ask is answered, answered in its tab, withdrawn or expired, and carries ``closed_at``. A withdrawn ask
    carries ``withdrawal_reason`` when its reason is one ``OpenAsk`` names. An answered sign-off that Send back
    answered carries the user's note as ``handoff.note``. A typed answer to a question keeps only its length,
    ``answer_chars``. The page is empty when no owner is signed in.
    """

    asks: list[AnsweredAsk]
    #: The last ask's ``opened_seq`` when the page is full, to pass as ``before`` for the next page; None on the
    #: last page.
    next_before: PositiveInt | None


class StreamRefusal(BaseModel):
    """Why ``GET /api/v1/factory/stream`` refused a cursor.

    ``cursor_stale`` (409): the cursor is from another epoch or past the
    newest event, so the consumer loads the snapshot again. ``cursor_invalid``
    (400): ``Last-Event-ID`` isn't ``<epoch>:<seq>``, or ``?after=`` is
    neither that nor a bare ``<seq>``.
    """

    error: Literal["cursor_stale", "cursor_invalid"]


#: The coverage route's path, relative to the factory router, which serves
#: under ``/api/v1/factory``. No route serves this body yet. cowork's
#: src/renderer/cowork/factory/health/coverage.ts mirrors the path, the
#: literals and the models below. Change both sides together.
FACTORY_COVERAGE_PATH = "/coverage"

#: Whether an open session's telemetry reaches Cowork. ``off_user_exporter``:
#: its launch recorded ``telemetry`` ``user_exporter``. ``off_nothing_arriving``:
#: Cowork's telemetry block was set but no request record arrived for a turn
#: that ended over 30 seconds earlier. ``not_used``: the session's requests
#: reach the records another way (Code mode's proxy, Anton's sink).
TelemetryState = Literal["on", "off_user_exporter", "off_nothing_arriving", "codex_not_arriving", "not_used"]

#: The five launch paths: Claude Code on the user's sign-in or on MindsHub, a
#: Codex tab, Code mode's Codex engine, and Anton.
LaunchPath = Literal["claude_own_login", "claude_mindshub", "codex_tab", "codex_engine", "anton"]

#: The harnesses engineers are counted by, with Codex's tab and engine counted
#: as one harness.
EngineerHarness = Literal["claude_code", "codex", "anton"]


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
    requests_by_maker: dict[Maker, NonNegativeInt] = Field(default_factory=dict)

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
