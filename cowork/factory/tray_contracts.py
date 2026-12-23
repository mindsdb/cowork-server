"""The Library tray's records and route bodies.

A note holds one anchored passage on a page and the user's words about it. A
send carries a page's notes to the page's writer, which desktop main types
into the writer's terminal as the user's own input. cowork's
``src/shared/factory-contract.ts`` mirrors every literal and body here under
the same names, and a test on each side pins them.
"""

from typing import Literal, Self, get_args
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from cowork.factory.ask_records import Harness
from cowork.factory.contract import (
    TRAY_LINE_MAX,
    TRAY_NOTE_MAX_CHARS,
    TRAY_RECENT_PROMPTS,
    TRAY_SEND_MAX_NOTES,
    ClaudeStartEffort,
    HarnessVersionText,
    RelaunchAnswer,
    SessionState,
    TelemetryChoice,
)
from cowork.factory.library_contracts import ANCHOR_QUOTE_PART, Anchor

#: Where a send stands. ``queued`` is a send that waits in desktop main's
#: queue for the writer's tab, untyped: the sidecar keeps its message parts,
#: and ``reason`` holds its ``TrayHoldReason``. Its notes stay out of the tray
#: while it waits, and a release moves it to ``sending``. ``read`` is recorded
#: when the writer's UserPromptSubmit
#: holds the send's whole message, and the tray shows the writer working on the notes for
#: it, with no line of its own. ``next_step`` is a send typed while the writer
#: worked, which Claude Code passes on at its next step: a send whose whole
#: message arrived in a queued prompt stays ``next_step`` until that prompt's
#: queue drains. ``returned`` is a send desktop main didn't type, or one the
#: user took back: its notes are back in the tray, and ``reason`` says why.
#: ``needs_attention`` is a send that stalled after it left the tray, with a
#: ``TrayAttentionReason``: its notes stay out of the tray, and only the
#: user's Retry types it again. ``finished_unanswered`` is a send whose
#: reading turn ended with a Stop and no answer, which the user's Ask again
#: types again. Neither has an end of its own: Resolve or Back to tray ends
#: it, and a late prompt that reads a ``typed_not_sent`` send moves it to
#: ``read``.
TraySendState = Literal[
    "proposed", "sending", "queued", "typed", "next_step", "read", "answered", "returned", "resolved",
    "needs_attention", "finished_unanswered",
]

#: The states the tray's Sent tab counts and lists as open, with Resolve and
#: Back to tray, and that desktop main's limit of open sends for one tab
#: counts. A ``proposed`` send went to an ended writer: its notes wait, out of
#: the tray, for the user's go to reopen that writer (``tray_reopen``).
TRAY_OPEN_STATES: frozenset[TraySendState] = frozenset({
    "proposed", "sending", "queued", "typed", "next_step", "read", "answered", "needs_attention",
    "finished_unanswered",
})

#: The states the user's Retry (``needs_attention``) and Ask again
#: (``finished_unanswered``) type again, under the same send id.
TRAY_RETRY_STATES: frozenset[TraySendState] = frozenset({"needs_attention", "finished_unanswered"})

#: Why a send typed nothing, or waits in desktop main's queue. The window
#: turns each code into its own words. ``stale_passage``, ``no_writer`` and
#: ``harness_not_supported`` are 422 refusals of the send. A
#: ``TrayHoldReason`` holds the send ``queued`` in desktop main's queue with
#: its notes out of the tray, unless Cowork's typing stopped after its first
#: key (``TrayDelivery.after_keys``), which returns it. Every other reason
#: returns the notes to the tray.
TrayReason = Literal[
    # The writer waits on the user.
    "needs_you",
    # The writer's state takes no typed input yet, or its hooks don't reach
    # the sidecar, so its state can't be trusted.
    "no_input_state",
    # The writer exited in a way Resume can continue, Interrupted or Failed,
    # and waits for the user's Resume.
    "stopped",
    # The user pressed a printable key in the writer's tab since its last
    # prompt, or while the send typed.
    "unsent_text",
    # The writer's terminal is gone.
    "tab_gone",
    "stale_passage",
    "no_writer",
    "harness_not_supported",
    "queue_full",
    "engine_unavailable",
    "message_too_long",
    "no_coordinator",
    # The writer's input holds what Cowork must not type after: a shell or
    # slash command line, a recalled or taken-back line, an open menu, or
    # words a stopped send left. Send anyway is not offered.
    "input_not_clear",
    # Cowork lost track of the send: desktop main typed nothing after the
    # answer, no delivery report came in time, the writer's launch ended
    # or relaunched before a prompt read the typed message or its queue
    # drained, or a records delete of the writer removed the prompts and
    # turns an unanswered send waited on.
    "not_delivered",
    # The user's Up or Ctrl+P took the queued message back into the
    # writer's input before its queue drained, or less than
    # TRAY_DRAIN_MARGIN_SECONDS after the drain the sidecar saw, or the
    # writer's input box held Cowork's message again (``restored``).
    "taken_back",
    # Factory paused the writer: Factory froze its tab, or a code writer's
    # worktree authority is not authorized or did not answer. Desktop main
    # types nothing. Keys of the user's that still wait to reach the tab hold
    # the send as ``input_not_clear`` instead.
    "writer_paused",
    # The user took the send back with Back to tray. The sidecar closed it
    # for good, so the writer may get the notes twice if it already read the
    # message.
    "taken_back_by_user",
    # A UserPromptSubmit hook of the user's own answered ``{"continue":
    # false}`` for Cowork's message, and Claude Code drew "Operation stopped
    # by hook" instead of running it (``TrayTakeBackEvidence`` ``stopped``).
    # Claude Code keeps the stopped prompt in the writer's conversation, so
    # the writer still has the message and may act on these notes, and
    # sending them again may give it them twice. The sidecar closes the send
    # for good, as Back to tray does.
    "stopped_by_hook",
    # The writer's tab already has as many open sends, the ones the Sent tab
    # lists with Resolve and Back to tray, as desktop main allows for one tab;
    # Resolve or Back to tray on one of them in the Sent tab frees one.
    "open_sends_limit",
    # The user's Remove took a queued send out of desktop main's queue. It
    # typed nothing, and the sidecar closes it for good.
    "removed_by_user",
    # Cowork quit or restarted while the send was queued. It typed nothing,
    # and the sidecar closes it for good.
    "restarted",
    # Cowork signed out or switched accounts while the send was queued. It
    # typed nothing, and the sidecar closes it for good.
    "switched_accounts",
    # The reasons of a ``needs_attention`` send (``TrayAttentionReason``),
    # with ``tab_gone``. No prompt held the typed message within
    # TRAY_SUBMIT_CHECK_SECONDS of its typing, or of the end of the turn it
    # was typed under. A send to a writer whose hooks can't confirm a prompt
    # never carries it.
    "typed_not_sent",
    # The send waited in desktop main's queue TRAY_QUEUED_CHECK_SECONDS past
    # the later of its queuing and the writer's last turn end.
    "queued_too_long",
    # The turn that read the notes ended with Cowork's Stop.
    "writer_stopped",
    # The turn that read the notes ended with an Interrupt the user's
    # take-back didn't cause, or Cowork quit while it ran.
    "writer_interrupted",
    # The turn that read the notes ended with a failure.
    "writer_failed",
    # The turn that read the notes ended at the account's usage limit.
    "writer_limited",
    # The turn that read the notes ended with an error the writer reported.
    "turn_error",
    # The writer's launch ended while the send waited or was read.
    "writer_ended",
    # The reopened hosted writer has not reported a prompt with the notes.
    "reopen_unconfirmed",
    # An explicit Reopen check found the writer's saved checkout unavailable.
    "checkout_unavailable",
]

#: Why a send is ``needs_attention``. ``tab_gone`` here is a send whose
#: terminal went away while desktop main was typing it.
TrayAttentionReason = Literal[
    "typed_not_sent", "queued_too_long", "tab_gone", "writer_stopped", "writer_interrupted", "writer_failed",
    "writer_limited", "turn_error", "writer_ended", "reopen_unconfirmed",
]

#: The reasons a queued send carries: the sidecar's own answer of the
#: writer's state (``needs_you``, ``no_input_state``, ``stopped``), or what
#: desktop main's own checks held it for just before Cowork would type.
TrayHoldReason = Literal["needs_you", "no_input_state", "stopped", "unsent_text", "input_not_clear", "writer_paused"]

#: Why desktop main took a queued send out of its queue unsent, which
#: returns its notes to the tray and closes it for good.
TrayRemovedReason = Literal["removed_by_user", "restarted", "switched_accounts"]

#: The returned sends a resubmit of Cowork's message may still read
#: (``TraySendRow.closed`` is false for them while the writer's launch that
#: returned them runs): the user's key or a restore put the message back in
#: the input, and the user can submit it again. Such a send closes for good
#: once a newer send to the same writer carries any of its notes, or when the
#: writer holds more than ``TRAY_REOPENABLE_KEPT`` of them, oldest first.
#: Every other return closes the send for good.
TRAY_REOPENABLE_REASONS: frozenset[TrayReason] = frozenset({"taken_back"})

#: The most returned sends that may still read (``TRAY_REOPENABLE_REASONS``)
#: one writer's launch keeps open; the oldest closes for good first.
TRAY_REOPENABLE_KEPT = 10

#: The reasons desktop main reports with a ``queued`` delivery. ``needs_you``
#: and ``no_input_state`` come from the agent list's fresh read just before
#: Cowork types, and only while the screen shows something over the input box:
#: the writer waits on the user, or the list reads it busy while the
#: sidecar's answer said idle. A box with nothing over it takes the message
#: whatever the list says, and a send typed into a turn the list reads then
#: carries ``TrayDelivery.writer_state``. ``no_input_state`` comes over such a
#: box only from a Claude Code tab whose hooks don't reach Cowork, while a
#: turn runs that the sidecar's answer missed. ``writer_paused`` comes from
#: the tab's own state: Factory froze it, or a code writer's worktree
#: authority is not authorized or did not answer. ``stopped`` comes with a
#: new send that joins desktop main's queue behind a send the sidecar holds
#: as ``stopped``.
#: ``open_sends_limit`` holds a send that would take the tab past the open
#: sends desktop main allows for one tab, counting only the sends in
#: ``TRAY_OPEN_STATES``, which the Sent tab lists with Resolve and Back to
#: tray. A returned send that may still read never counts: at most
#: ``TRAY_REOPENABLE_KEPT`` of them stay open per writer. A reason that is
#: also a ``TrayHoldReason`` (every one but ``not_delivered`` and
#: ``open_sends_limit``) holds a ``sending`` send as ``queued`` in desktop
#: main's queue, or changes the reason of a send that is already ``queued``;
#: ``not_delivered`` and ``open_sends_limit`` return it.
TrayQueuedReason = Literal[
    "unsent_text", "input_not_clear", "not_delivered", "needs_you", "no_input_state", "writer_paused",
    "open_sends_limit", "stopped",
]

#: What the writer's screen showed of its turn just before desktop main asked
#: for a send. ``idle`` only on a positive idle sign, such as "? for
#: shortcuts" in a normal-mode footer under an empty input, or the finished
#: turn's row right above the input box. ``working`` only on a positive
#: running sign. A screen read carries no turn (``TrayScreenRead.turn`` is
#: None) when the screen can't tell, as during a streamed reply in a vim
#: launch, with a draft in the input, or under auto mode's footer.
TrayScreenTurn = Literal["idle", "working"]

#: What the writer's input box showed with nothing over it: ``clear`` while
#: it was empty, or ``text`` while it held text (``TrayScreenRead.box``).
TrayScreenBox = Literal["clear", "text"]

#: What the screen showed at the user's take-back key (``TrayDelivery.evidence``).
#: ``queued``: Cowork's message still showed queued under the running turn,
#: as its queued rows or "Press up to edit queued messages". ``fresh``: the
#: screen showed nothing of the turn after Cowork's prompt, no text row and
#: no tool row, so the key put the prompt back in the input. Desktop main
#: reads both with Cowork's known message text marking where its prompt
#: entry starts and ends. ``restored``: the writer's input box newly holds
#: Cowork's message, outside a "History n/m" label: its first line, a note's
#: line, its last line, or a placeholder of one of its pasted parts. Desktop
#: main watches the box from the send's ``written`` report until the send
#: leaves the open states and reports each such restore, key or no key, at
#: the time its mirror first drew it, as when the user's UserPromptSubmit
#: hook blocks the prompt. ``stopped``: Claude Code drew its "Operation
#: stopped by hook" row for Cowork's message after its Enter, because a
#: UserPromptSubmit hook of the user's answered ``{"continue": false}``; the
#: box stays empty, and the prompt stays in the writer's conversation.
#: Desktop main reports it at the time its mirror first drew the row, and the
#: send it stops closes for good. Desktop main keeps reporting each of these
#: for a send the sidecar closed, until its prompt is read or has left the
#: box and the queue: such a report changes no send, and the sidecar uses it
#: only to end the prompt's turn.
TrayTakeBackEvidence = Literal["queued", "fresh", "restored", "stopped"]

#: The ``detail`` codes of the tray routes' 404, 409 and 422 refusals, beside
#: the 422 reasons above. ``delivery_pending`` refuses a Resolve while desktop
#: main may still be typing, and ``page_check_failed`` a send whose page file
#: couldn't be checked for an outside edit. ``send_queued`` refuses a Resolve
#: or Back to tray on a ``queued`` send, which desktop main may be typing, and
#: ``send_not_queued`` a release or a notes edit of a send that isn't queued.
#: ``work_item_not_found`` refuses a read of a work item's sends when the work
#: item isn't the signed-in account's.
TrayRefusal = Literal[
    "not_found",
    "request_conflict",
    "note_not_in_tray",
    "delivery_conflict",
    "send_not_open",
    "delivery_pending",
    "page_check_failed",
    "invalid_argument",
    "send_queued",
    "send_not_queued",
    # Retry or Ask again on a send outside ``TRAY_RETRY_STATES``.
    "send_not_retryable",
    "work_item_not_found",
    # The user's Send from the Chat composer that holds a Proposed send's notes (``tray.retry_send`` with ``reopen``):
    # the send no longer waits on its ended Codex · MindsHub or Anton writer's reopen, no go is recorded for it, or
    # its Reopen turned off after the go was recorded (``tray_reopen.reopen_off_refusal``), as when its work item
    # closed, the writer's Code task or Anton chat was deleted, or a later coordinator took over from the writer;
    # an earlier Send used that go; or the writer's branch folders can't come back.
    "reopen_unavailable",
    "go_used",
    "branch_not_held",
    # A composer reopen could not pin its skills. The go stays unused.
    "skill_unavailable",
    "team_sources_unreadable",
    "checkout_unavailable",
]

#: The harnesses a page's writer can run, as its launch names them
#: (``ask_records.Harness``).
TrayWriterHarness = Harness

#: A release's attempt id as desktop main makes it (``TrayRelease.attempt_id``).
#: Mirrored in cowork's src/shared/factory-contract.ts.
TRAY_RELEASE_ATTEMPT_ID_PATTERN = r"^ra_[0-9a-f]{32}$"

#: What desktop main reports after a send's answer said ``to_type``.
#: ``taken_back`` follows ``written``, at a key in the tab after the send's
#: Enter that may take the message back into the input: the user's Up or
#: Ctrl+P, which take a queued prompt back, or an Esc, Ctrl+C or Cowork's
#: stop key that stops the turn the message started before it shows
#: anything. An Esc or Ctrl+C with a prompt queued submits the queue
#: instead (``tray._take_back``). ``hooks_running`` follows ``written`` when
#: the writer's screen draws Claude Code's "running UserPromptSubmit hooks"
#: row after the send's Enter, and ``hooks_done`` when that row clears or a
#: stop or restore row resolves it. Claude Code 2.1.337 folds a queued
#: message into the running turn only after its UserPromptSubmit hooks end,
#: so the sidecar folds no prompt that holds the send while the row shows
#: (``tray_turns``). Neither changes the send. ``queued`` holds the send in
#: desktop main's queue for a ``TrayHoldReason``, or returns it for any other
#: ``TrayQueuedReason``. ``tab_gone`` and ``removed`` also take a ``queued``
#: send out of the queue: ``removed`` only a queued one, with its
#: ``TrayRemovedReason``.
TrayDeliveryResult = Literal["written", "queued", "tab_gone", "taken_back", "hooks_running", "hooks_done", "removed"]

#: The delivery results that report something desktop main's mirror saw
#: after the send's Enter, at the time ``TrayDelivery.at`` says.
_TIMED_RESULTS: frozenset[TrayDeliveryResult] = frozenset({"taken_back", "hooks_running", "hooks_done"})

#: A hosted message goes to the terminal or waits in its queue. An engine
#: instruction can start a turn immediately. A repeated transfer or native
#: retry returns already_dispatched with no message for a second dispatch. A
#: send to an ended writer is ``proposed``: nothing types until the user's go
#: reopens the writer (``TrayReopen``).
TrayDelivered = Literal["to_type", "queued", "held", "started", "already_dispatched", "proposed"]
#: Where a Proposed send's go stands: ``open`` until the user's Reopen
#: records it, ``recorded`` until the reopen's launch uses it, then ``used``.
TrayReopenGo = Literal["open", "recorded", "used"]
#: Why a Proposed send's Reopen is off, in the order ``tray_reopen.reopen_of``
#: tests them: the first that applies names it.
TrayReopenOff = Literal[
    # The writer's work item was dropped or combined, or its Done item forbids this writer's reopen.
    "work_item_closed",
    # The ended Codex · MindsHub writer's Code task was deleted, at any go state.
    "task_deleted",
    # The ended Anton writer's chat was deleted, at any go state.
    "chat_deleted",
    # The writer is a coordinator, and a later coordinator of the project took over from it, at any go state.
    "coordinator_replaced",
    # The ended Codex tab writer never recorded its conversation, so ``codex resume`` has none to open.
    "conversation_unknown",
    # Desktop main's check at a Reopen found the ended writer's conversation file gone, a Claude Code transcript or
    # a Codex rollout, while this send waited on its reopen. It applies to this send alone while its go is not used,
    # and the send's next go clears it. The window keeps Reopen clickable for this off alone, as a check again.
    "transcript_missing",
    # A branch folder the ended writer released was removed, so it can't take the branch back.
    "branch_folder_removed",
    # Another agent holds the branch the ended writer released (``TrayReopen.held_by``).
    "branch_held",
    "checkout_unavailable",
]


class TrayReopen(BaseModel):
    """A Proposed send's reopen of its ended writer: the go the user's Reopen
    answers at ``opened_seq`` (``TrayReopenGoAnswer``), its state, and why
    Reopen is off. ``off`` is always sent, null while Reopen is on.
    ``held_by`` names the agent or agents that hold the writer's branch, set
    only with ``off`` ``branch_held``, and is null otherwise."""

    ask_id: str
    opened_seq: int
    go: TrayReopenGo
    off: TrayReopenOff | None = None
    held_by: str | None = None

TrayRecipient = Literal["writer", "coordinator"]
TrayIntent = Literal["discuss", "start_line"]
TrayWriterContext = Literal["same", "restarted", "ended", "unknown"]

#: A part of the typed message: the user's words, typed as keys, or a fenced
#: passage of the page's text, typed as one bracketed paste.
TrayPartKind = Literal["typed", "pasted"]


class TrayNoteCreate(BaseModel):
    """The window's body for a new note. A highlight has no ``note``.

    The anchor's passage holds some text once the tray drops the characters
    it never hands the writer (``tray_message.tray_text``). A passage with an
    ``end_quote`` is a selection over ``ANCHOR_QUOTE_MAX``, which keeps only
    its first and last ``ANCHOR_QUOTE_PART`` code points, so its ``quote`` is
    no longer than that part."""

    model_config = ConfigDict(extra="forbid")

    page_id: str = Field(min_length=1)
    anchor: Anchor
    note: str | None = Field(default=None, max_length=TRAY_NOTE_MAX_CHARS)
    #: Repeating a create with the same id answers the note it made while
    #: that note is still in the tray, and makes a new note once it isn't.
    request_id: UUID

    @model_validator(mode="after")
    def _passage_holds_text_in_its_parts(self) -> Self:
        # tray_message imports this module, so its cleaning is imported here.
        from cowork.factory.tray_message import tray_text

        if self.anchor.end_quote is not None and len(self.anchor.quote) > ANCHOR_QUOTE_PART:
            raise ValueError("a passage with an end_quote keeps only the first part of its start in quote")
        if not tray_text(text=self.anchor.quote):
            raise ValueError("a passage holds some text the tray hands the writer")
        return self


class TrayNote(BaseModel):
    """One note in a page's tray."""

    model_config = ConfigDict(from_attributes=True)

    note_id: str
    page_id: str
    project_id: str
    anchor: Anchor
    note: str | None
    created_at: AwareDatetime


class TrayWriter(BaseModel):
    """The page's writer, from the page record and its launch."""

    session_id: str
    agent_name: str
    harness: TrayWriterHarness
    state: SessionState | None = None
    #: The original writer of a Done work item routes through the Library Reopen proposal.
    closed_item_reopen: bool = False


class TrayReturned(BaseModel):
    """The page's latest return that gave back a note still in the tray, by
    when it returned."""

    send_id: str
    agent_name: str
    reason: TrayReason
    returned_at: AwareDatetime
    #: The notes the returned send carried when it was made.
    note_count: int = Field(ge=1)


class TrayNoteList(BaseModel):
    notes: list[TrayNote]
    writer: TrayWriter | None = None
    coordinator: TrayWriter | None = None
    returned: TrayReturned | None = None


class TraySendNote(BaseModel):
    """One note as the reader resolved it on the page's head just before Send."""

    model_config = ConfigDict(extra="forbid")

    note_id: str = Field(min_length=1)
    resolved_version: int = Field(ge=1)
    #: The source line of the passage's block on ``resolved_version``.
    line: int = Field(ge=1, le=TRAY_LINE_MAX)
    #: The note's number in the tray, as the user saw it at Send. The
    #: message names the passage by it, so the writer's answer can too.
    number: int = Field(ge=1, le=TRAY_LINE_MAX)


class TrayScreenRead(BaseModel):
    """What desktop main's mirror of one hosted tab read of its turn and its
    input box. A writer whose own tab reads a box, clear or holding text,
    takes a send whatever its ask state or watch level says, unless it is
    stopped, stopping, ended, waiting on trust, approval or setup, at a
    usage limit with no reset time or one still ahead, or a Claude Code
    writer in a running turn whose hooks aren't known to reach the sidecar
    (``tray.writer_answer``).

    Mirrored by TrayScreenRead in cowork's src/shared/factory-contract.ts.
    """

    model_config = ConfigDict(extra="forbid")

    #: The Cowork session whose tab the mirror read. The sidecar ignores a
    #: read of any session other than the writer it resolves for the page.
    session_id: str = Field(min_length=1)
    #: The tab's turn, or None when the screen can't tell, so a read can
    #: carry a box under a turn it can't read.
    turn: TrayScreenTurn | None = None
    #: ``clear`` when the input box shows, holds nothing and nothing covers
    #: it. ``text`` when it shows and holds text and nothing covers it:
    #: desktop main's own check of the box then holds the send
    #: (``unsent_text``), or types it after the text for the user's Send
    #: anyway. None when the screen can't tell or shows anything else.
    box: TrayScreenBox | None = None


class TrayThreadReply(BaseModel):
    """Reply to a thread on the displayed revision and page version.

    The reader resolves the line. The sidecar supplies the stored passage.
    Mirrored by TrayThreadReply in cowork's src/shared/factory-contract.ts.
    """

    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(min_length=1)
    revision: int = Field(strict=True, ge=1)
    version: int = Field(strict=True, ge=1)
    line: int = Field(strict=True, ge=1, le=TRAY_LINE_MAX)
    text: str = Field(min_length=1, max_length=TRAY_NOTE_MAX_CHARS)
    to: TrayRecipient
    to_explicit: bool | None = Field(default=None, strict=True)
    request_id: UUID
    # Desktop main repeats this only while it has not received the hosted handoff.
    handoff_attempt: str | None = Field(default=None, pattern=TRAY_RELEASE_ATTEMPT_ID_PATTERN)


class TraySendRequest(BaseModel):
    """Desktop main's body for a send. The sidecar resolves the recipient from
    the page record, never from a session the caller names."""

    model_config = ConfigDict(extra="forbid")

    page_id: str = Field(min_length=1)
    to: TrayRecipient = "writer"
    summary: str | None = None
    intent: TrayIntent = "discuss"

    notes: list[TraySendNote] = Field(max_length=TRAY_SEND_MAX_NOTES)
    thread_reply: TrayThreadReply | None = None
    #: The writer's screen just before the send; None when it reads neither a
    #: turn nor an input box, as with no mirror or an unrecognized screen.
    screen: TrayScreenRead | None = None

    @model_validator(mode="before")
    @classmethod
    def _discard_caller_session(cls, value: object) -> object:
        """Only the server resolves a session. Leave all other unknown fields to extra=forbid."""
        if isinstance(value, dict) and "session" in value:
            return {key: item for key, item in value.items() if key != "session"}
        return value

    @model_validator(mode="after")
    def _one_source(self) -> Self:
        reply = self.thread_reply
        if reply is None:
            if not self.notes:
                raise ValueError("a tray send needs notes")
        elif self.notes or self.to != reply.to or self.intent != "discuss" or self.summary is not None:
            raise ValueError("a thread reply carries only its passage to the selected recipient")
        return self


class TrayPreview(BaseModel):
    length: int
    limit: int | None


class TrayPart(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: TrayPartKind
    text: str


class TrayPrompt(BaseModel):
    """One of the writer's prompts, from its ``turn.started``."""

    #: When the prompt's hook reached the sidecar, on the same machine clock
    #: as desktop main, so it never falls before the Enter that submitted it.
    at: AwareDatetime
    #: ``prompt_digest`` of the whole prompt, which the hook stored when the
    #: stream cut the prompt at 8,192 characters, or else of the prompt as
    #: stored. A prompt the stream stored redacted matches no line desktop
    #: main saw.
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    #: The prompt's ``turn.started`` came while an earlier turn of the same
    #: launch ran, a drained turn included, or it carries a ``prompt_id``
    #: that an earlier prompt or turn end of the launch carried, as under a
    #: lead turn a teammate's message started. Only the writer's own hooks and
    #: Cowork's Stop place a turn (``tray_turns``). Claude Code runs
    #: UserPromptSubmit at Enter even for a prompt it queues under a running
    #: turn, and Up or Ctrl+P can take such a prompt back into the input
    #: until its queue drains.
    queued: bool
    #: The time of the turn end the queued prompt left the queue at: one
    #: that drained it into a turn of its own, or one that ended the turn a
    #: main-agent tool step folded it into. That is a Stop's or an
    #: Interrupt's ``turn.ended``, a StopFailure's ``failed`` or
    #: ``limit.reached``, a ``stopped`` that Cowork's Stop records, or the
    #: sidecar's own end of a drained turn that never ran. A Stop's time is
    #: when the sidecar answers its hook, and every other end's is when the
    #: sidecar received it. Claude Code drains its queue only after its Stop
    #: hooks return, the user's own included, so a take-back key less than
    #: TRAY_DRAIN_MARGIN_SECONDS after this still counts as before the
    #: drain. None while none has come, and for a prompt that is not queued.
    drained_at: AwareDatetime | None

    @model_validator(mode="after")
    def _drains_only_when_queued(self) -> Self:
        if self.drained_at is not None and not self.queued:
            raise ValueError("a prompt that is not queued has no drained_at")
        return self


class TraySendAnswer(BaseModel):
    """The send's answer to desktop main."""

    send_id: str
    #: The writer's Cowork session id, which is its hosted tab's id.
    session_id: str
    agent_name: str
    #: The writer's harness, which sets the typing rules for Codex.
    harness: Harness
    anton_attempt_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    conversation_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    project_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    delivered: TrayDelivered
    #: Set when ``delivered`` is ``queued``, a ``TrayHoldReason``, or ``held``.
    reason: TrayReason | None = None
    #: The writer's state when the sidecar answered ``to_type``: ``working``
    #: makes a typed send ``next_step``. None with any other answer.
    writer_state: Literal["idle", "working"] | None = None
    #: The message, for ``to_type`` and for ``queued``; empty when
    #: ``delivered`` is ``held``.
    parts: list[TrayPart] = Field(default_factory=list)
    #: False when the message carries only the send id, and the writer reads
    #: the notes with ``tray_read``.
    inline: bool = True
    #: A dialog in the writer's tab opened an ask since its latest prompt, and
    #: the user answered it there, so a lone digit in its input may be that
    #: dialog's answer, not a draft. Read only for ``to_type``.
    asked_since_prompt: bool = False
    #: The writer's latest prompts in its launch, newest first, at most
    #: ``TRAY_RECENT_PROMPTS``. Empty unless ``delivered`` is ``to_type``.
    recent_prompts: list[TrayPrompt] = Field(default_factory=list, max_length=TRAY_RECENT_PROMPTS)
    #: Set only when ``delivered`` is ``proposed``.
    reopen: TrayReopen | None = Field(default=None, exclude_if=lambda value: value is None)


class TrayReopenGoAnswer(BaseModel):
    """The window's Reopen on a Proposed send: the go the send's ``writer_reopen`` ask records, at the opening the
    Sent row showed."""

    model_config = ConfigDict(extra="forbid", strict=True)

    decision: Literal["reopen"]
    opened_seq: int = Field(gt=0)


class TrayRetryNote(BaseModel):
    """One note a send carries, as the reader resolved it again on the page's
    head just before the user's Retry or Ask again."""

    model_config = ConfigDict(extra="forbid")

    note_id: str = Field(min_length=1)
    resolved_version: int = Field(ge=1)
    #: The source line of the passage's block on ``resolved_version``.
    line: int = Field(ge=1, le=TRAY_LINE_MAX)


class TrayReopenRequest(BaseModel):
    """Desktop main's reopen of an ended hosted writer with a Proposed send's notes, after the user's go. The
    relaunch fields are the relaunch's own (``RelaunchRequest``), whose intent is ``reopen``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    send_id: str = Field(pattern=r'^snd_[0-9a-f]{32}$')
    harness_version: HarnessVersionText | None
    telemetry: TelemetryChoice
    shell_effort_override: ClaudeStartEffort | None = None
    #: As ``RelaunchRequest.first_run_setup``.
    first_run_setup: bool = Field(default=False, strict=True)
    notes: list[TrayRetryNote] = Field(default_factory=list, max_length=TRAY_SEND_MAX_NOTES)


class TrayReopenAnswer(BaseModel):
    """How to start the reopened writer's process, and its send, ``delivered`` ``proposed``: Claude Code takes the
    send's message as the prompt after ``--``, and a Codex tab as ``codex resume``'s prompt."""

    launch: RelaunchAnswer
    send: TraySendAnswer


class TrayStaleNotes(BaseModel):
    """The body of the 422 ``stale_passage`` refusal: the notes resolved on a
    version older than the page's head."""

    notes: list[str]


class TrayDelivery(BaseModel):
    """Desktop main's report after it typed the message or held it. Each
    field below comes with the results it names and with no other, so a
    report that mixes two results up is refused as ``invalid_argument``."""

    model_config = ConfigDict(extra="forbid")

    result: TrayDeliveryResult
    anton_attempt_id: str | None = Field(default=None, pattern=TRAY_RELEASE_ATTEMPT_ID_PATTERN)
    #: The session this report observed. Required after the recipient changes.
    recipient_session_id: str | None = None
    #: Required when ``result`` is ``queued``, a ``TrayQueuedReason``, and
    #: when it is ``removed``, a ``TrayRemovedReason``; refused with any other
    #: result.
    reason: TrayQueuedReason | TrayRemovedReason | None = None
    #: When the user's take-back key reached desktop main, or, with
    #: ``restored`` or ``stopped`` evidence, when its mirror first drew the
    #: restore or the stop row; for ``hooks_running`` and ``hooks_done``, when
    #: its mirror first drew the hooks row or saw it resolved. Required when
    #: ``result`` is ``taken_back``, ``hooks_running`` or ``hooks_done``, and
    #: refused with any other result.
    at: AwareDatetime | None = None
    #: When desktop main pressed Cowork's Enter on the message. Required when
    #: ``result`` is ``written``, and refused with any other result. A
    #: take-back key at or after it counts against the prompt that Enter
    #: submitted, even before that prompt's hook reaches the sidecar.
    entered_at: AwareDatetime | None = None
    #: What the writer's screen showed at the take-back key; None when it
    #: couldn't tell. Allowed only when ``result`` is ``taken_back``. With
    #: evidence the sidecar returns the send whatever its time rules say,
    #: unless the key came before the hook of the prompt that now reads the
    #: send started: the user submitted the message again after it.
    #: ``restored`` and ``stopped`` return a send from every open state,
    #: ``answered`` included, ``stopped`` with the reason ``stopped_by_hook``,
    #: which closes it for good; ``queued`` and ``fresh`` leave an
    #: ``answered`` send as it stands. A ``restored`` or ``stopped`` report on
    #: a returned send that is not closed moves its ``taken_back_at`` to the
    #: later draw, so a prompt whose hook started before the draw never reads
    #: it. A report on a closed send (``TraySendRow.closed``) answers the send
    #: as it stands, and only ends the turn of the prompt that holds its
    #: message when the evidence says Claude Code runs nothing of it.
    evidence: TrayTakeBackEvidence | None = None
    #: The user's Send now typed the send, which counts one ``redirect`` on
    #: the send's first move to ``typed`` or ``next_step``, whatever the
    #: writer's turn. Allowed only when ``result`` is ``written``.
    send_now: bool = False
    #: ``working`` when desktop main typed the message into a turn that its
    #: agent list or its screen read runs, while the sidecar's answer said
    #: idle: the send then reads ``next_step``. Left out otherwise. Allowed
    #: only when ``result`` is ``written``.
    writer_state: Literal["working"] | None = None
    #: Cowork's typing stopped after its first key, so the writer's input may
    #: hold part of the message: the send returns with ``reason`` and its
    #: notes go back to the tray, whatever the reason, rather than wait in
    #: desktop main's queue. Allowed only when ``result`` is ``queued``.
    after_keys: bool = False

    @model_validator(mode="after")
    def _fields_match_the_result(self) -> Self:
        if (self.result in ("queued", "removed")) != (self.reason is not None):
            raise ValueError("a reason comes with a queued or removed report, and only with it")
        if self.result == "queued" and self.reason not in get_args(TrayQueuedReason):
            raise ValueError("a queued report gives one of desktop main's queued reasons")
        if self.result == "removed" and self.reason not in get_args(TrayRemovedReason):
            raise ValueError("a removed report gives the reason desktop main took the send out of its queue")
        if self.send_now and self.result != "written":
            raise ValueError("send_now comes only with a written report")
        if self.writer_state is not None and self.result != "written":
            raise ValueError("a writer state comes only with a written report")
        if self.after_keys and self.result != "queued":
            raise ValueError("after_keys comes only with a queued report")
        if (self.result in _TIMED_RESULTS) != (self.at is not None):
            raise ValueError("a time comes with a take-back or hooks report, and only with it")
        if self.evidence is not None and self.result != "taken_back":
            raise ValueError("evidence comes only with a take-back report")
        if (self.result == "written") != (self.entered_at is not None):
            raise ValueError("Cowork's Enter comes with a written report, and only with it")
        return self


class TraySendRowNote(BaseModel):
    """One note a send carries: its passage, the user's words and the line
    the reader resolved it on. A queued send's notes serve Edit and Copy as
    Markdown."""

    note_id: str
    anchor: Anchor
    note: str | None
    line: int


class TraySentPassage(TraySendNote):
    """The original selection plus its position on the version used for the send."""

    anchor: Anchor


class TraySendRow(BaseModel):
    """One send in a page's Sent tab, or in a work item's sends."""

    send_id: str
    thread_id: str | None = None
    page_id: str
    project_id: str
    #: The work item of the send's page when the send was made; None for a
    #: page of no work item.
    work_item_id: str | None
    session_id: str
    agent_name: str
    harness: TrayWriterHarness | None = None
    state: TraySendState
    reason: TrayReason | None
    to: TrayRecipient = "writer"
    intent: TrayIntent = "discuss"
    #: The notes the send carried when it was made. A note the user later
    #: removes from the tray still counts.
    note_count: int
    created_at: AwareDatetime
    updated_at: AwareDatetime
    read_at: AwareDatetime | None
    answered_at: AwareDatetime | None
    resolved_at: AwareDatetime | None
    #: The reading turn's last reply, redacted and cut as the event stream
    #: stores a reply. Back to tray keeps an answered send's reply, with
    #: ``answered_at`` and ``answered_version``, since that send never reads
    #: again and the writer's answer still stands. Every other return clears
    #: them, so a send that reads again takes a reply with the same text as a
    #: new answer.
    reply: str | None
    #: A version of the page the writer saved in the reading turn.
    answered_version: int | None
    #: The sidecar closed the send for good: it is ``resolved``, or
    #: ``returned`` for a reason outside ``TRAY_REOPENABLE_REASONS`` (Back to
    #: tray, ``stopped_by_hook``, ``not_delivered``, ``tab_gone`` or a hold
    #: before any typing), or ``returned`` in a launch of the writer's that
    #: has since ended, or a newer send to the writer carried one of its
    #: notes, or the writer held more than ``TRAY_REOPENABLE_KEPT`` returned
    #: sends that may still read, or a records delete of the writer closed
    #: it. No later prompt, restore, key report or
    #: Stop changes a closed send. Desktop main watches a send from its
    #: ``written`` report until this is true, and keeps reporting its prompt
    #: for the turns alone until that prompt is read or has left the box and
    #: the queue (``TrayDelivery.evidence``).
    closed: bool
    #: The send's notes, in its note order, only while it is ``queued``;
    #: empty otherwise.
    notes: list[TraySendRowNote] = Field(default_factory=list)
    #: The notes the send carried, in its note order, in every state. Each
    #: holds the words this send carried (``LibraryTraySendNoteRow.note``),
    #: which only this send's own Edit changes while it is ``queued``. A
    #: note the user removes from the tray after the send came back takes
    #: its link to the send with it, so this can hold fewer notes than
    #: ``note_count``, and ``sent_message`` then holds the text.
    sent_notes: list[TraySendRowNote]
    #: The text the send typed, its stored message parts joined, while
    #: ``sent_notes`` holds fewer notes than ``note_count``; None while it
    #: holds them all, and for a send that typed no message. The text of a
    #: message too long to type is its pointer to the ``tray_read`` tool.
    sent_message: str | None
    #: The Sent tab gets the carried passages in send order. Returned notes are back
    #: in the tray. Delivery, resolve and desktop main's watch omit this field.
    passages: list[TraySentPassage] | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Set only while the send is ``proposed``.
    reopen: TrayReopen | None = Field(default=None, exclude_if=lambda value: value is None)
    # The exact message the Chat composer will send with the notes it still carries.
    reopen_message: str | None = Field(default=None, exclude_if=lambda value: value is None)


class TraySendList(BaseModel):
    sends: list[TraySendRow]


class TrayRelease(BaseModel):
    """Desktop main's check of a queued send just before it would type it."""

    model_config = ConfigDict(extra="forbid")

    #: The writer's screen just before the check; None when it reads neither
    #: a turn nor an input box.
    #: The sidecar ignores a read of any session other than the send's own.
    screen: TrayScreenRead | None = None
    #: Reject an earlier recipient's report after a transfer.
    recipient_session_id: str | None = None
    #: The user's Send now, or Send anyway: type whatever the writer's state, except while
    #: the sidecar answers that it waits on the user (``needs_you``), which a
    #: box with nothing over it in ``screen`` overrules for an ask, waits
    #: for Resume (``stopped``) or its terminal is gone.
    send_now: bool = False
    #: Desktop main's id for this try at releasing the send, which it keeps
    #: and sends again while it doesn't know the try's outcome, as after a
    #: timeout. A release that names the attempt id that moved the send to
    #: ``sending``, while no typing of it was reported and no prompt read it,
    #: answers ``to_type`` again with the stored parts rather than refuse
    #: with ``send_not_queued``.
    attempt_id: str | None = Field(default=None, pattern=TRAY_RELEASE_ATTEMPT_ID_PATTERN)


class TrayRetry(BaseModel):
    """Desktop main's body for the user's Retry or Ask again, which types a
    ``needs_attention`` or ``finished_unanswered`` send's notes again under
    the same send id, as a new typing. The sidecar checks every note against
    the page's head, as Send does, and answers as it answers a send."""

    model_config = ConfigDict(extra="forbid")

    #: The send's notes the reader found again on the version it shows, so a
    #: version saved since the send, such as the writer's own answer, leaves
    #: a passage the reader still finds sendable. A note left out keeps the
    #: version the send carried it from.
    notes: list[TrayRetryNote] = Field(default_factory=list, max_length=TRAY_SEND_MAX_NOTES)

    #: The writer's screen just before the try; None when it reads neither a
    #: turn nor an input box.
    screen: TrayScreenRead | None = None
    #: Desktop main's id for this try, which it sends again while it doesn't
    #: know the try's outcome. A retry that names the attempt id that moved
    #: the send to ``sending``, while no typing of it was reported, answers
    #: ``to_type`` again with the stored parts.
    attempt_id: str = Field(pattern=TRAY_RELEASE_ATTEMPT_ID_PATTERN)


class TrayNoteEdit(BaseModel):
    """The user's new words for one note of a queued send. Its passage stays."""

    model_config = ConfigDict(extra="forbid")

    note_id: str = Field(min_length=1)
    #: None, or words that are only white space, make the note a highlight.
    note: str | None = Field(default=None, max_length=TRAY_NOTE_MAX_CHARS)


class TrayNotesEdit(BaseModel):
    """Desktop main's Edit of a queued send's notes. Each note named must be
    one the send carries, named once; a note not named keeps its words."""

    model_config = ConfigDict(extra="forbid")

    notes: list[TrayNoteEdit] = Field(max_length=TRAY_SEND_MAX_NOTES)
