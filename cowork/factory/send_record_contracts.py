"""The records of text sends and their route bodies.

A text send is the user's text from Chat (box ``chat_view``) or the
coordinator's panel (box ``dock``), which desktop main keeps in a hosted
tab's queue and types into that tab as the user's own input. Desktop main
makes each record's id and writes its state; the sidecar answers each write
with the writer's state, keeps the text while the record is queued and, once
it closed unsent, until a box takes the words back, and labels the prompt
that carried the written text as typed
(``send_records.typed_record_labels``). cowork's
``src/shared/factory-contract.ts`` mirrors every literal and body here under
the same names, and a test on each side pins them.
"""

from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from cowork.factory.ask_answers import AnswerItem
from cowork.factory.contract import ASK_ID_MAX_CHARS, TRAY_RECENT_PROMPTS, TRAY_TYPED_MAX_CHARS, SendRecordReason
from cowork.factory.tray_contracts import TrayPrompt, TrayScreenRead, TraySendRow
from cowork.factory.work_item_contracts import canonical_work_item_id, short_work_item_id

#: The box a text send came from: Chat or the coordinator's panel, a Deliver now or Continue click on held mail, a
#: Sign off whose agent's own work goes on after it (``cowork.factory.sign_off_line``), the answer to a Codex tab
#: writer's plan (``cowork.factory.plan_line``), the Start box's Start and Capture's Add or Start work, which ask the
#: project's coordinator to prepare a new work item or to suggest picks for a new to-do
#: (``cowork.factory.coordinator_suggestions``), a kept card's Ask again or Answer, whose line the sidecar builds
#: (``cowork.factory.kept_asks``), or "Report to {agent}" on a sub-session, whose line the sidecar builds too
#: (``cowork.factory.sub_session_reports``).
SendBox = Literal[
    "chat_view", "dock", "mail_delivery", "sign_off_delivery", "plan_delivery", "coordinator_prepare",
    "coordinator_suggest", "kept_ask", "sub_session_report",
]
#: The boxes whose line the sidecar builds, so their writes carry no text.
SIDECAR_LINE_BOXES = ("kept_ask", "sub_session_report")
#: The boxes whose fixed line names a work item or a to-do by its short id (``coordinator_line``).
COORDINATOR_LINE_BOXES = ("coordinator_prepare", "coordinator_suggest")
#: Mirrors the fixed manual delivery text in the desktop send queue.
FACTORY_MAIL_DELIVERY_TEXT = "Read your new messages with mail_read."
#: These same-stage continuation lines are mirrored in cowork's src/shared/factory-send-queue.ts.
SKILL_STEP_LINE = "The person approved this skill step. Read skill_stop with work_item_get and continue the same stage."
SIGN_OFF_LINE = "Sign off is recorded. Read sign_off with work_item_get and go on."
#: The fixed line an approval of a Codex tab writer's plan types into its tab, box ``plan_delivery``
#: (``cowork.factory.plan_line``). Mirrored in cowork's src/shared/factory-send-queue.ts.
PLAN_APPROVED_LINE = "Your plan is approved. Read plan_review with work_item_get and go on."
#: The fixed line Keep planning on a Codex tab writer's plan types into its tab, box ``plan_delivery``. The person's
#: note stays in ``plan_review``, so no word of it is ever typed as a command. Mirrored in cowork's
#: src/shared/factory-send-queue.ts.
KEEP_PLANNING_LINE = "Keep planning. Read the note in plan_review with work_item_get, then report your revised plan."
#: The fixed lines of box ``plan_delivery``, by the plan's answer.
PLAN_LINES: dict[str, str] = {"approve_review_edits": PLAN_APPROVED_LINE, "send_back": KEEP_PLANNING_LINE}
#: The boxes whose fixed line carries the answer to an ask or a kept card's click, which their record names
#: (``SendRecordWrite.ask_id``).
_ASK_LINE_BOXES = ("sign_off_delivery", "plan_delivery", "kept_ask")
#: The lines a kept card's Ask again and Answer type into its agent (``cowork.factory.kept_asks.kept_line``). The
#: sidecar builds them, and desktop main types the record's text, so cowork mirrors none of them. ``{time}`` is when
#: the original opened, in the machine's local zone, and ``{tool}`` is the Linear tool the request called.
KEPT_LINE_PREFIX = "Cowork: "
KEPT_PLAN_ASK_AGAIN_LINE = (
    "Cowork: the approval of your plan was cut off, and the user asked to see it again."
    " Show your current plan for approval again."
)
KEPT_QUESTION_ASK_AGAIN_LINE = (
    "Cowork: your question from {time} was cut off before the user answered, and the user asked to see it again."
    " Ask it again."
)
KEPT_QUESTION_ANSWER_LINE = "Cowork: your question from {time} was cut off. The user's answer: {answer}"
KEPT_DRAFT_PR_ASK_AGAIN_LINE = (
    "Cowork: your draft PR request from {time} was cut off before the user allowed it. If its branch and commit"
    " are still the ones to publish, call pr_create_draft again so the user can allow it."
)
KEPT_LINEAR_ASK_AGAIN_LINE = (
    "Cowork: your Linear request from {time} was cut off before the user allowed it. If it is still the one to"
    " send, call {tool} again so the user can allow it."
)
#: The fixed line the Start box's Start types into the project's coordinator, box ``coordinator_prepare``, with the
#: work item's short id (``work_item_contracts.short_work_item_id``). Mirrored in cowork's
#: src/shared/factory-send-queue.ts.
COORDINATOR_PREPARE_LINE = "Prepare work item {short_id} for Plan"
#: The fixed line Capture's Add and Start work type into the project's coordinator, box ``coordinator_suggest``, with
#: the to-do's short id. Mirrored in cowork's src/shared/factory-send-queue.ts.
COORDINATOR_SUGGEST_LINE = "Suggest a kind of work, a model and a depth for to-do {short_id}"


def coordinator_line(*, box: str, work_item_id: str) -> str:
    """The fixed line of a ``COORDINATOR_LINE_BOXES`` box for a work item or a to-do: its template with the id's short
    form, the first eight characters."""
    template = COORDINATOR_PREPARE_LINE if box == "coordinator_prepare" else COORDINATOR_SUGGEST_LINE
    return template.format(short_id=short_work_item_id(work_item_id))

#: The states desktop main writes. ``queued`` waits in desktop main's queue
#: and keeps its text; ``written`` is typed and entered; ``tab_gone`` and
#: ``removed`` closed unsent, and keep the text until a box takes it back.
SendRecordWriteState = Literal["queued", "written", "tab_gone", "removed"]

#: Where a text send stands: the states desktop main writes, and the ones
#: the sidecar moves a ``written`` record to after its typing. ``read`` is a
#: record whose text a prompt of the writer's held, and ``answered`` one
#: whose reading turn answered: the turn's reply, which Chat and the
#: coordinator's panel both show, or for the panel also a message to the user
#: (``mail_send`` to ``user``), since nothing on this
#: branch makes a work item change card yet. ``needs_attention``
#: stalled, with a ``SendRecordAttentionReason``, and ``finished_unanswered``
#: is a record whose reading turn ended with a Stop and no answer. A record
#: keeps its text from ``queued`` until it is ``answered`` or ``resolved``, so
#: the user's Retry or Ask again, a ``queued`` write of the same text, can
#: type it again. ``tab_gone``, ``removed``, ``answered`` and ``resolved``
#: are final.
SendRecordState = Literal[
    "queued", "written", "tab_gone", "removed", "read", "answered", "needs_attention", "finished_unanswered",
    "resolved",
]

#: The states Retry or Ask again, a ``queued`` write, and Resolve take a
#: record from.
SEND_RECORD_RETRY_STATES: frozenset[SendRecordState] = frozenset({"needs_attention", "finished_unanswered"})

#: The states the list of a session's records after their typing returns
#: (``GET FACTORY_SEND_RECORDS_PATH``), which the box that sent them shows.
SEND_RECORD_AFTER_STATES: frozenset[SendRecordState] = frozenset(
    {"written", "read", "needs_attention", "finished_unanswered"},
)

#: The states whose record keeps its text for a later Retry or Ask again.
SEND_RECORD_TEXT_STATES: frozenset[SendRecordState] = frozenset(
    {"queued", "written", "read", "needs_attention", "finished_unanswered"},
)

#: Why a record is ``needs_attention``, as ``TrayAttentionReason`` names
#: them for a tray send; a record whose terminal is gone closes ``tab_gone``.
SendRecordAttentionReason = Literal[
    "typed_not_sent", "queued_too_long", "writer_stopped", "writer_interrupted", "writer_failed", "writer_limited",
    "turn_error", "writer_ended",
]

#: The reasons a ``removed`` write gives.
_REMOVED_REASONS: frozenset[SendRecordReason] = frozenset(
    {"removed_by_user", "restarted", "switched_accounts", "not_delivered"},
)

#: The ``detail`` codes of the send-record routes' refusals, which also go
#: in ``ERROR_CODE_HEADER``. ``not_found`` is 404: a record id desktop main
#: couldn't have made, a session the owner doesn't hold, a write other than
#: ``queued`` on a record that doesn't exist, or a take of a record the owner
#: doesn't hold. ``send_record_closed`` is 409: a write on a record that is
#: no longer queued and doesn't repeat its final state.
#: ``send_record_queued`` is 409: a take of a record that is still
#: ``queued``, which desktop main may still type. ``invalid_argument`` and
#: ``harness_not_supported`` are 422. ``send_record_not_open`` is 409: a
#: Resolve of a record outside ``SEND_RECORD_RETRY_STATES``.
SendRecordRefusal = Literal[
    "not_found", "send_record_closed", "invalid_argument", "harness_not_supported", "send_record_queued",
    "send_record_not_open",
]

#: The most characters a text send carries: ``TRAY_TYPED_MAX_CHARS``, the
#: typing module's cap. Mirrored in cowork's src/shared/factory-contract.ts.
SEND_RECORD_TEXT_MAX_CHARS = TRAY_TYPED_MAX_CHARS

#: A send record id as desktop main makes it. Mirrored in cowork's
#: src/shared/factory-contract.ts.
SEND_RECORD_ID_PATTERN = r"^rec_[0-9a-f]{32}$"


class KeptAskAgain(BaseModel):
    """A kept card's Ask again."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["ask_again"]


class KeptAnswerLine(BaseModel):
    """A kept question's answer: one item per answered question, as ``ask_answers.QuestionAnswer`` takes them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["answer"]
    answers: list[AnswerItem] = Field(min_length=1)


#: The click a ``kept_ask`` record carries. Mirrored in cowork's src/shared/factory-contract.ts (KeptLine).
KeptLine = Annotated[KeptAskAgain | KeptAnswerLine, Field(discriminator="decision")]


class SendRecordWrite(BaseModel):
    """Desktop main's write of a text send. Each field below comes with the
    states it names and with no other, so a write that mixes two states up
    is refused as ``invalid_argument``."""

    model_config = ConfigDict(extra="forbid")

    #: A ``queued`` write with ``retry`` on a record in
    #: ``SEND_RECORD_RETRY_STATES`` is the user's Retry or Ask again, and must
    #: carry the record's text.
    state: SendRecordWriteState
    #: The hosted tab the text goes to. It must stay the record's session
    #: after the first write.
    session_id: str = Field(min_length=1)
    #: It must stay the record's box after the first write.
    box: SendBox
    mail_batch_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    #: The answered sign-off whose line a ``sign_off_delivery`` record types, the answered plan whose line a
    #: ``plan_delivery`` record types, or the kept card whose line a ``kept_ask`` record types: required with a queued
    #: write of those boxes, and refused otherwise.
    ask_id: str | None = Field(default=None, min_length=1, max_length=ASK_ID_MAX_CHARS)
    #: The kept card's click whose line a ``kept_ask`` record types: required with a queued write of that box, and
    #: refused otherwise. The sidecar reads it only on the write that creates the record.
    kept: KeptLine | None = None
    #: The work item or to-do whose short id a ``COORDINATOR_LINE_BOXES`` record's fixed line names, as a canonical
    #: UUID: required with a queued write of those boxes, and refused otherwise.
    work_item_id: str | None = None
    #: The text to type, required with ``queued`` and refused otherwise. A write of a ``SIDECAR_LINE_BOXES`` box
    #: carries none, since the sidecar builds that line.
    text: str | None = Field(default=None, min_length=1, max_length=SEND_RECORD_TEXT_MAX_CHARS)
    #: Why desktop main took the record out of its queue: required with
    #: ``removed``, and refused otherwise.
    reason: SendRecordReason | None = None
    #: The writer's screen just before the write; only with ``queued``.
    screen: TrayScreenRead | None = None
    #: With ``queued``, the user's Send now or Send anyway asks for a
    #: send-now answer; with ``written``, a Send now counts one ``redirect`` on the record's first move to
    #: ``written``, whatever the writer's turn. Refused with any other state.
    send_now: bool = False
    #: When desktop main pressed Cowork's Enter on the text: required with
    #: ``written``, and refused otherwise.
    entered_at: AwareDatetime | None = None
    #: ``working`` when desktop main typed the text into a turn that its
    #: agent list or its screen read runs, while the sidecar's answer said
    #: idle: the record keeps it as the state it was typed at. Left out
    #: otherwise. Allowed only with ``written``.
    writer_state: Literal["working"] | None = None
    #: The user's Retry or Ask again, only with ``queued``. Desktop main's
    #: release check writes ``queued`` again each second for an item still in
    #: its queue, so without it a ``queued`` write on a record in
    #: ``SEND_RECORD_RETRY_STATES`` answers the record as it stands, and a
    #: record the 10-minute check flagged stays flagged.
    retry: bool = False

    @field_validator("text")
    @classmethod
    def _encodable(cls, value: str | None) -> str | None:
        if value is not None:
            value.encode("utf-8")
        return value

    @model_validator(mode="after")
    def _fields_match_the_state(self) -> Self:
        if self.mail_batch_id is not None and (self.state, self.box) != ("queued", "mail_delivery"):
            raise ValueError("a mail batch identifies a queued mail delivery")
        if (self.state == "queued" and self.box not in SIDECAR_LINE_BOXES) != (self.text is not None):
            raise ValueError("text comes with a queued write of a box whose line desktop main has, and only with it")
        if self.box == "mail_delivery" and self.state == "queued" and self.text != FACTORY_MAIL_DELIVERY_TEXT:
            raise ValueError("manual mail delivery requires its fixed text")
        if (self.ask_id is not None) != (self.state == "queued" and self.box in _ASK_LINE_BOXES):
            raise ValueError("an ask comes with a queued sign-off, plan or kept line, and only with it")
        if (self.kept is not None) != ((self.state, self.box) == ("queued", "kept_ask")):
            raise ValueError("a kept card's click comes with a queued kept line, and only with it")
        if self.box == "sign_off_delivery" and self.state == "queued" and self.text not in (SIGN_OFF_LINE, SKILL_STEP_LINE):
            raise ValueError("a sign-off delivery requires its fixed line")
        if self.box == "plan_delivery" and self.state == "queued" and self.text not in PLAN_LINES.values():
            raise ValueError("a plan delivery requires one of its fixed lines")
        coordinator_line_write = self.state == "queued" and self.box in COORDINATOR_LINE_BOXES
        if (self.work_item_id is not None) != coordinator_line_write:
            raise ValueError("a work item comes with a queued coordinator line, and only with it")
        if coordinator_line_write:
            assert self.work_item_id is not None
            if canonical_work_item_id(work_item_id=self.work_item_id) is None:
                raise ValueError("a coordinator line names its work item by its full id")
            if self.text != coordinator_line(box=self.box, work_item_id=self.work_item_id):
                raise ValueError("a coordinator line requires its fixed line for its work item")
        if (self.state == "removed") != (self.reason is not None):
            raise ValueError("a reason comes with a removed write, and only with it")
        if self.reason is not None and self.reason not in _REMOVED_REASONS:
            raise ValueError("a removed write gives why desktop main took the record out of its queue")
        if self.screen is not None and self.state != "queued":
            raise ValueError("a screen read comes only with a queued write")
        if self.send_now and self.state not in ("queued", "written"):
            raise ValueError("send_now comes only with a queued or written write")
        if self.writer_state is not None and self.state != "written":
            raise ValueError("a writer state comes only with a written write")
        if self.retry and self.state != "queued":
            raise ValueError("retry comes only with a queued write")
        if (self.state == "written") != (self.entered_at is not None):
            raise ValueError("Cowork's Enter comes with a written write, and only with it")
        return self


class SendRecordRow(BaseModel):
    """One text send as the sidecar keeps it."""

    record_id: str
    session_id: str
    agent_name: str
    box: SendBox
    state: SendRecordState
    reason: SendRecordReason | None
    #: The text: in ``SEND_RECORD_TEXT_STATES``, and on a record that closed
    #: ``tab_gone`` or ``removed`` until a box takes it back (``taken_at``).
    text: str | None
    created_at: AwareDatetime
    updated_at: AwareDatetime
    #: When desktop main pressed Cowork's Enter on the text.
    written_at: AwareDatetime | None
    #: When a box took back the words of a record that closed unsent.
    taken_at: AwareDatetime | None
    #: When a prompt of the writer's held the text, when its turn answered,
    #: and when the user resolved the record.
    read_at: AwareDatetime | None = None
    answered_at: AwareDatetime | None = None
    resolved_at: AwareDatetime | None = None


class SendRecordAnswer(BaseModel):
    """The sidecar's answer to a write. A ``queued`` write that leaves the
    record queued answers ``queued`` with the writer's hold in the record's
    ``reason``, or ``to_type`` with the writer's state; every other write,
    and a queued write the writer's gone terminal closed, answers None."""

    record: SendRecordRow
    delivered: Literal["to_type", "queued"] | None = None
    harness: Literal["claude_code", "codex_tab"]
    #: Set with ``to_type``: ``working`` makes the typed text ``next_step``.
    writer_state: Literal["idle", "working"] | None = None
    #: Read only for ``to_type``, as ``TraySendAnswer`` carries them.
    asked_since_prompt: bool = False
    recent_prompts: list[TrayPrompt] = Field(default_factory=list, max_length=TRAY_RECENT_PROMPTS)


class SendRecordList(BaseModel):
    records: list[SendRecordRow]


class QueuedSends(BaseModel):
    """The start read of desktop main, at the first sidecar ready of an app
    run for each store: every one of the owner's sends that waits in its
    queue and the words it owes a box, each list oldest first."""

    #: The ``queued`` tray sends, with their notes.
    tray: list[TraySendRow]
    #: The ``queued`` send records that no prompt took as typed, with their text.
    records: list[SendRecordRow]
    #: The send records that closed ``tab_gone`` or ``removed`` with their
    #: text, whose words no box took back yet (``taken_at`` None).
    returned: list[SendRecordRow]
