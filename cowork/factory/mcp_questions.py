"""The life of one Factory MCP question, across concurrent socket requests and a sidecar restart."""

import asyncio
import logging
import hashlib
import json
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import Lock, Timer
from typing import Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlmodel import Session, col, select
from starlette.responses import JSONResponse

from cowork.capability_tokens import SessionScope
from cowork.factory.ask_answers import AskError, QuestionAnswer, WindowAnswer, prepare_opening
from cowork.factory.ask_broker import (
    AGENT_DISCONNECTED, COWORK_RESTARTED, AskHold, HoldLost, ask_holders, get_ask_broker, hold_ends_at,
)
from cowork.factory.ask_records import Ask, AskOption, AskQuestion, ask_row
from cowork.factory.contract import ASK_USER_TIMEOUT_SECONDS, COWORK_TOOL_TIMEOUT_SECONDS
from cowork.factory.dialect import json_seq
from cowork.factory.kept_asks import kept_card_opened
from cowork.factory.mcp_bridge import CONNECT_SECONDS, MAX_MESSAGE_BYTES
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.write_path import read_transaction, writer_lock


# Allow a lost data response and a retried receipt to settle before forgetting the in-memory answer.
RECEIPT_TIMEOUT_SECONDS = 2 * CONNECT_SECONDS + 5


logger = logging.getLogger(__name__)

#: What a restart retry's ask adds to its call's own ask id (``retry_ask_id``).
_RETRY_SUFFIX = "-retry"


def retry_ask_id(*, call_id: str) -> str:
    """The ask a restart retry of the call whose own ask is ``call_id`` opens: startup recovery withdrew the call's
    own ask, and the retry asks again in its place under a new ``opened_seq``."""
    return call_id + _RETRY_SUFFIX


def retried_ask_id(*, ask_id: str) -> str | None:
    """The call's own ask that ``ask_id``, a restart retry's ask (``retry_ask_id``), asks again in place of, or None
    for an ask that is no retry."""
    return ask_id.removesuffix(_RETRY_SUFFIX) if ask_id.endswith(_RETRY_SUFFIX) else None


def call_ask_id(*, prefix: str, scope: SessionScope, session_id: str, client: str, request_id: int | str) -> str:
    """The ask of one held MCP call: ``ask_user``'s question, or a Codex tab's ``permission_request``
    (``cowork.factory.codex_permission_asks``)."""
    # JSON preserves integer versus string request IDs. The bridge's client ID changes on
    # each stdio launch, where a new MCP client can legitimately reuse the same request ID.
    key = [scope.user_id, scope.project_id, session_id, scope.launch_seq, client, request_id]
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode("ascii")).hexdigest()
    return f"{prefix}-{digest}"


class RecentCancellations:
    """The held calls whose cancellation came first. A notification uses its own socket and can
    reach the listener before the call it cancels, which then opens no card. Each stays 30
    seconds, and the oldest goes first past 1024. The broker's writer lock guards it."""

    def __init__(self) -> None:
        self._until: OrderedDict[str, float] = OrderedDict()

    def add(self, call_id: str) -> None:
        now = time.monotonic()
        while self._until and (len(self._until) >= 1024 or next(iter(self._until.values())) <= now):
            self._until.popitem(last=False)
        self._until[call_id] = now + 30
        self._until.move_to_end(call_id)

    def __contains__(self, call_id: str) -> bool:
        return self._until.get(call_id, 0) > time.monotonic()


class QuestionError(Exception):
    """A public MCP tool refusal."""


#: What an ``ask_user`` call whose question reached its deadline returns, once the deadline kept the question as a
#: card on the agent's page (``cowork.factory.kept_asks``). The user's answer from that card reaches the agent later
#: as a line Cowork types.
ASK_USER_TIMEOUT_TEXT = (
    "no_answer: the user didn't answer in time. The question stays on your page in Cowork, and the user's"
    " answer may come later as a message from Cowork. Don't ask the same question again."
)


class QuestionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(min_length=1, description="The decision the user needs to make.")
    options: list[str] = Field(default_factory=list, description="Choices the user can select. Omit for a typed answer.")
    files: list[str] = Field(default_factory=list, description="Files in this session's worktrees with conflicts to show.")
    suggested: str | None = Field(
        default=None,
        description="The one of options you would pick. The user sees it marked, and on a work item in Auto Cowork answers with it.",
    )

    @field_validator("files")
    @classmethod
    def _distinct_files(cls, files: list[str]) -> list[str]:
        return list(dict.fromkeys(files))

    @model_validator(mode="after")
    def _valid_display(self) -> Self:
        for text in (self.question, *self.options, *self.files):
            if not text.strip() or "\x00" in text:
                raise ValueError("Question, choices, and files must contain text")
            text.encode("utf-8")
        if len(set(self.options)) != len(self.options):
            raise ValueError("Choices must be distinct")
        if self.suggested is not None and self.suggested not in self.options:
            raise ValueError("The suggested choice must be one of the choices")
        return self

    def card_question(self) -> AskQuestion:
        """The question as its card shows it."""
        return AskQuestion(text=self.question, options=[AskOption(label=option) for option in self.options],
                           suggested=self.suggested)


@dataclass
class QuestionRequest:
    client: str
    request_id: int | str
    retry: bool
    started_at: float | None = None
    receipt: str | None = None
    #: The tool timeout the launch gave its harness, which its bridge declares (``contract.COWORK_TOOL_TIMEOUT_ENV``).
    #: None for a tab that an older Cowork launched, whose harness gives up at its earlier limit.
    tool_timeout: int | None = None

    def ask_id(self, *, scope: SessionScope, session_id: str) -> str:
        return call_ask_id(prefix="mcp-question", scope=scope, session_id=session_id, client=self.client,
                           request_id=self.request_id)

    def deadline(self, *, now: datetime, scope: SessionScope) -> datetime:
        budget = float(ASK_USER_TIMEOUT_SECONDS)
        if scope.harness in ("codex_tab", "codex_engine"):
            # Codex starts tool_timeout_sec before stdio dispatch. Reserve a second to commit
            # expiry and send no_answer back before the client abandons the call.
            budget -= min(1.0, budget / 2)
            if self.started_at is not None:
                budget -= max(0, now.timestamp() - self.started_at)
        return now + timedelta(seconds=max(0, budget))

    def waits_held(self, *, scope: SessionScope) -> bool:
        """Whether the harness waits long enough for the question's ten minutes to start only once no older ask holds
        it. This process builds each Codex engine's configuration itself, so an engine declares nothing."""
        return scope.harness == "codex_engine" or (
            self.tool_timeout is not None and self.tool_timeout >= COWORK_TOOL_TIMEOUT_SECONDS)


class Delivered(NamedTuple):
    """The answer a held ``ask_user`` call returns: its text, and whether the user or Auto gave it."""

    text: str
    answered_in: Literal["inbox", "auto"]


@dataclass(frozen=True)
class QuestionWait:
    ask_id: str
    answer: Future[Delivered | None]
    receipt: str
    #: When the call ends however long an older ask holds the question, or None for a harness that waits only the ten
    #: minutes (``QuestionRequest.waits_held``).
    limit: datetime | None


class QuestionHold(AskHold):
    """The raw answer lives only in the future that returns this tool result."""

    def __init__(self, *, ask_id: str, request_id: int | str, limit: datetime | None,
                 on_release: Callable[[], None], on_unconfirmed: Callable[[], None]) -> None:
        self.wait = QuestionWait(ask_id, Future(), uuid.uuid4().hex, limit)
        self.request_id = request_id
        self._receipt_timer = Timer(RECEIPT_TIMEOUT_SECONDS, on_unconfirmed)
        self._receipt_timer.daemon = True
        self._on_release = on_release

    def reconnect(self) -> QuestionWait:
        # A retry may reach this process after the original connection died. Only the new
        # transport may receive the user's text, even if the first handler is still alive.
        if not self.wait.answer.done():
            self.wait.answer.set_result(None)
            self.wait = QuestionWait(self.wait.ask_id, Future(), self.wait.receipt, self.wait.limit)
        return self.wait

    @staticmethod
    def _value(answer: WindowAnswer) -> str:
        assert isinstance(answer, QuestionAnswer)
        item, = answer.answers
        return item.text if item.text is not None else item.values[0]

    def check(self, *, answer: WindowAnswer) -> None:
        """Refuse an answer too large for the bridge before the broker reserves it."""
        # Match the nested tool text and the UTF-8 JSON-RPC response sent to the bridge.
        value = self._value(answer)
        text = json.dumps({"answer": "", "answered_in": "inbox"})
        result = {"content": [{"type": "text", "text": text}], "isError": False}
        size = len(JSONResponse({"jsonrpc": "2.0", "id": self.request_id, "result": result}).body)
        # Count the two levels of escaping in bounded chunks; a rejected paste should
        # never allocate the entire escaped response. String contents compose across chunks.
        for start in range(0, len(value), 8192):
            escaped = json.dumps(value[start:start + 8192])[1:-1]
            size += len(JSONResponse(escaped).body) - 2
            if size > MAX_MESSAGE_BYTES:
                raise AskError(status_code=413, body={"detail": "Answer is too large to deliver"})

    def deliver(self, *, answer: WindowAnswer) -> None:
        try:
            self._receipt_timer.start()
        except RuntimeError as error:
            # The broker withdraws the reservation if the adapter cannot supervise delivery.
            raise HoldLost from error
        assert isinstance(answer, QuestionAnswer)
        self.wait.answer.set_result(Delivered(self._value(answer), "auto" if answer.by_auto else "inbox"))

    def release(self) -> None:
        self._receipt_timer.cancel()
        if not self.wait.answer.done():
            self.wait.answer.set_result(None)
        self._on_release()


class QuestionCalls:
    """The broker writer lock serializes admission, retries, and cancellation with answers."""

    def __init__(self, *, db_uri: str):
        self.db_uri = db_uri
        self.broker = get_ask_broker(db_uri=db_uri)
        self._live: dict[str, QuestionHold] = {}
        self._cancelled = RecentCancellations()

    def confirm(self, *, call_id: str, receipt: str) -> None:
        with writer_lock(db_uri=self.db_uri):
            hold = self._live.get(retry_ask_id(call_id=call_id)) or self._live.get(call_id)
            if hold is not None and hold.wait.receipt == receipt and hold.wait.answer.done():
                self.broker.confirm(ask_id=hold.wait.ask_id)

    def _unconfirmed(self, ask_id: str) -> None:
        with writer_lock(db_uri=self.db_uri):
            if ask_id in self._live:
                self.broker.withdraw(ask_id=ask_id, reason="Answer delivery was not confirmed")

    def cancel(self, *, call_id: str, disconnected: bool = False) -> None:
        with writer_lock(db_uri=self.db_uri):
            hold = self._live.get(retry_ask_id(call_id=call_id)) or self._live.get(call_id)
            if hold is not None:
                if disconnected:
                    self.broker.withdraw(ask_id=hold.wait.ask_id, reason=AGENT_DISCONNECTED)
                else:
                    self.broker.answered_in_tab(ask_id=hold.wait.ask_id, source="mcp")
            else:
                self._cancelled.add(call_id)

    def _project_engine_asks(self, *, session_id: str) -> None:
        """Store the approvals Code recorded for the engine so far, since one that opened just before the question
        holds it."""
        from cowork.factory.engine_events import drain_engine_events

        try:
            drain_engine_events(db_uri=self.db_uri, session_id=session_id)
        except Exception:
            logger.exception("Could not replay a Codex engine session before its question opened", extra={
                "event": "operation_failed", "operation": "open_engine_question", "session_id": session_id,
            })

    def _held(self, *, db: Session, ask: Ask, scope: SessionScope) -> bool:
        """Whether an older ask of the agent would hold ``ask`` in the Inbox as it opens (``ask_holders``)."""
        opening = ask_row(ask=ask, user_id=scope.user_id, project_id=scope.project_id, source="mcp")
        older = db.exec(select(AskRow).where(
            AskRow.session_id == ask.session_id, AskRow.user_id == scope.user_id,
            AskRow.project_id == scope.project_id, AskRow.state == "open",
        ).order_by(AskRow.opened_at, AskRow.opened_seq, AskRow.ask_id)).all()
        return ask.ask_id in ask_holders(
            rows=[*older, opening], stopped_waiting=lambda ask_id: self.broker.stopped_waiting(ask_id=ask_id),
        )

    def open(self, *, session_id: str, scope: SessionScope, request: QuestionRequest, args: QuestionInput) -> QuestionWait:
        call_id = request.ask_id(scope=scope, session_id=session_id)
        with writer_lock(db_uri=self.db_uri):
            if call_id in self._cancelled:
                raise QuestionError("no_answer")
            now = datetime.now(UTC)
            expires_at = request.deadline(now=now, scope=scope)
            clock_started = False
            ask_id = call_id
            waits_held = request.waits_held(scope=scope)
            limit = hold_ends_at(opened_at=now) if waits_held else None
            with read_transaction(db_uri=self.db_uri) as db:
                original = db.get(AskRow, call_id)
                if original is not None:
                    # Compare the questions as models, so a stored row that leaves a
                    # defaulted field out of its JSON still matches the same question.
                    if original.source != "mcp" or original.kind != "question" or list(dict.fromkeys(original.files)) != args.files or (
                        [AskQuestion.model_validate(item) for item in original.questions]
                        != [args.card_question()]
                    ):
                        raise QuestionError("question_request_conflict")
                    live = self._live.get(retry_ask_id(call_id=call_id)) or self._live.get(call_id)
                    if live is not None:
                        if not request.retry:
                            raise QuestionError("question_in_progress")
                        return live.reconnect()
                    if not request.retry or original.state != "withdrawn":
                        raise QuestionError("question_already_closed")
                    # A relaunch, interruption or session end can also withdraw an ask. Only startup
                    # recovery authorizes a new card for a dispatched call whose response was lost.
                    restarted = db.exec(select(FactoryEventRow.seq).where(
                        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "ask.withdrawn",
                        FactoryEventRow.source == "sidecar", FactoryEventRow.seq > original.opened_seq,
                        json_seq(col(FactoryEventRow.data)["opened_seq"]) == original.opened_seq,
                        col(FactoryEventRow.data)["reason"].as_string() == COWORK_RESTARTED,
                    ).limit(1)).first()
                    ask_id = retry_ask_id(call_id=call_id)
                    if restarted is None or db.get(AskRow, ask_id) is not None:
                        raise QuestionError("question_already_closed")
                    if db.exec(select(AskRow.ask_id).where(AskRow.kept_from == call_id)).first() is not None:
                        # The restart kept the question as a card, which stands in for it.
                        raise QuestionError("question_already_closed")
                    if limit is not None:
                        limit = hold_ends_at(opened_at=original.opened_at)
                    if original.expires_at is not None:
                        expires_at, clock_started = original.expires_at, True
                    elif limit is None:
                        raise QuestionError("no_answer")
                    else:
                        # An older ask held the original, so its ten minutes never started.
                        expires_at = min(now + timedelta(seconds=ASK_USER_TIMEOUT_SECONDS), limit)
                elif request.retry:
                    raise QuestionError("question_retry_unknown")

            if expires_at <= now:
                raise QuestionError("no_answer")
            ask = Ask(ask_id=ask_id, kind="question", session_id=session_id, harness=scope.harness,
                      work_item_id=scope.work_item_id, summary=args.question, files=args.files,
                      questions=[args.card_question()], answerable_in=["inbox", "tab"],
                      opened_at=now, expires_at=expires_at, expiry_effect="no_answer")
            safe = prepare_opening(ask=ask)
            if "inbox" not in safe.answerable_in or safe.files != ask.files:
                raise QuestionError("invalid_argument")
            if waits_held and not clock_started:
                if scope.harness == "codex_engine":
                    self._project_engine_asks(session_id=session_id)
                with read_transaction(db_uri=self.db_uri) as db:
                    held = self._held(db=db, ask=safe, scope=scope)
                if held:
                    # Its ten minutes start once no older ask holds it (``ask_broker.start_clocks_in_transaction``).
                    ask = ask.model_copy(update={"expires_at": None})
            hold = QuestionHold(ask_id=ask_id, request_id=request.request_id, limit=limit,
                                on_release=lambda: self._live.pop(ask_id, None), on_unconfirmed=lambda: self._unconfirmed(ask_id))
            admitted = self.broker.open(ask=ask, user_id=scope.user_id, project_id=scope.project_id, source="mcp",
                                        launch_seq=scope.launch_seq, hold=hold, tool_name="ask_user")
            if admitted is None:
                raise QuestionError("unknown_session")
            self._live[ask_id] = hold
            return hold.wait

    def _kept_at_deadline(self, *, ask_id: str) -> bool:
        """Whether the deadline expired the call's question and kept it as a card on the agent's page. Either clock
        may fire first: the call's own timer, or a snapshot's ``settle_deadlines`` on the wall clock."""
        with read_transaction(db_uri=self.db_uri) as db:
            row = db.get(AskRow, ask_id)
            expired = row is not None and row.state == "expired"
        return expired and kept_card_opened(db_uri=self.db_uri, original_ask_id=ask_id)

    def _next_check(self, *, wait: QuestionWait) -> datetime | None:
        """When the call checks its question's deadline next: at the stored deadline, or one full ten minutes from
        now while an older ask holds the question, since a clock that starts in between ends later than that. Never
        past the call's own limit. None once the question closed or its answer is on the way."""
        with read_transaction(db_uri=self.db_uri) as db:
            row = db.get(AskRow, wait.ask_id)
            if row is None or row.state != "open" or row.sent_at is not None:
                return None
            check = row.expires_at or datetime.now(UTC) + timedelta(seconds=ASK_USER_TIMEOUT_SECONDS)
        return check if wait.limit is None else min(check, wait.limit)

    async def _answer(self, *, wait: QuestionWait) -> Delivered | None:
        """Wait for the question's answer, and settle its deadline when the time comes. An older ask that closes, or
        that stops holding the question, moves the deadline while the call waits, so each check reads it again."""
        result = asyncio.wrap_future(wait.answer)
        while (check := await asyncio.to_thread(self._next_check, wait=wait)) is not None:
            remaining = max(0.0, (check - datetime.now(UTC)).total_seconds())
            try:
                return await asyncio.wait_for(asyncio.shield(result), timeout=remaining)
            except TimeoutError:
                # The writer lock chooses the winner even if the window reserved an answer exactly
                # when the timer fired. Expiry also runs when nobody has a Factory view open.
                await asyncio.to_thread(self.broker.settle_deadlines, ask_ids=[wait.ask_id], now=check)
        return await result

    async def ask(self, *, session_id: str, scope: SessionScope, request: QuestionRequest, args: QuestionInput) -> dict:
        if scope.work_item_id is None and scope.flow_agent != "coordinator":
            raise QuestionError("not_your_work_item")
        hold = await asyncio.to_thread(self.open, session_id=session_id, scope=scope, request=request, args=args)
        answer = await self._answer(wait=hold)
        if answer is None:
            # A quit or a restart that kept the question returns plain no_answer: only the deadline's card tells the
            # agent that its question waits in the Inbox.
            if await asyncio.to_thread(self._kept_at_deadline, ask_id=hold.ask_id):
                raise QuestionError(ASK_USER_TIMEOUT_TEXT)
            raise QuestionError("no_answer")
        request.receipt = hold.receipt
        return {"answer": answer.text, "answered_in": answer.answered_in}


_stores: dict[str, QuestionCalls] = {}
_stores_lock = Lock()


def question_calls(*, db_uri: str) -> QuestionCalls:
    with _stores_lock:
        if db_uri not in _stores:
            _stores[db_uri] = QuestionCalls(db_uri=db_uri)
        return _stores[db_uri]
