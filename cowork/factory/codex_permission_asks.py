"""A hosted Codex tab's permission asks.

Codex's PermissionRequest hook calls ``permission_request`` on ``cowork-mcp hooks``,
which relays the call to ``MCP_HOOKS_PATH`` (``cowork.factory.mcp_hooks``). The
call's result text is the hook's output: an allow, a deny, or empty, which decides
nothing, so Codex shows its own prompt in the tab.
"""

from __future__ import annotations

import asyncio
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
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.redaction import sanitize
from cowork.factory.ask_answers import PermissionAnswer, WindowAnswer, invalid_answer
from cowork.factory.ask_broker import AskHold, HoldLost, get_ask_broker
from cowork.factory.ask_records import Ask, HookMatch
from cowork.factory.claude_permission_asks import _digest, _release
from cowork.factory.claude_permission_grants import permission_grant
from cowork.factory.codex_hook_inputs import permission_match_key
from cowork.factory.contract import CODEX_PERMISSION_HOLD_SECONDS, CODEX_TAB_INBOX_ANSWERS_VERSION, CodexConversationIdText
from cowork.factory.hook_inputs import PermissionRequest
from cowork.factory.mcp_questions import RECEIPT_TIMEOUT_SECONDS
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction, writer_lock

#: What Codex shows in the tab under a tool call the Inbox denied.
DENIED_MESSAGE = "Denied in Cowork"


class PermissionArguments(BaseModel):
    """The ``permission_request`` arguments of Codex 0.173.0's PermissionRequest hook. Other keys are ignored."""

    model_config = ConfigDict(extra="ignore", strict=True)

    #: The Codex conversation that asked.
    session_id: CodexConversationIdText
    tool_name: str = Field(min_length=1)
    tool_input: dict[str, JsonValue]

    @field_validator("tool_input", mode="before")
    @classmethod
    def _parsed(cls, value: object) -> object:
        """Codex can pass the tool's input as JSON text, which must hold an object."""
        if isinstance(value, str):
            try:
                return json.loads(value)
            except RecursionError:
                raise ValueError("The tool input nests too deeply") from None
        return value


class CallMeta(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    #: The Codex thread that made the call.
    thread_id: CodexConversationIdText | None = Field(default=None, alias="threadId")


class PermissionCall(BaseModel):
    """The params of a ``tools/call`` of ``permission_request``."""

    model_config = ConfigDict(extra="ignore", strict=True)

    name: Literal["permission_request"]
    arguments: PermissionArguments
    meta: CallMeta | None = Field(default=None, alias="_meta")


def inbox_answers(harness_version: str | None) -> bool:
    """Whether the Inbox answers this Codex release's permission asks.

    The desktop records the bare release, such as "0.173.0". A missing or other
    reading keeps the ask in the tab."""
    release, floor = _release(harness_version), _release(CODEX_TAB_INBOX_ANSWERS_VERSION)
    return release is not None and floor is not None and release >= floor


def permission_ask_id(*, scope: SessionScope, session_id: str, client: str, request_id: int | str) -> str:
    """The ask of one call. The bridge's client id changes on each start, where Codex can reuse a request id."""
    key = [scope.user_id, scope.project_id, session_id, scope.launch_seq, client, request_id]
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode("ascii")).hexdigest()
    return f"codex-permission-{digest}"


def codex_decision(*, answer: PermissionAnswer) -> str:
    """The ``permission_request`` result text for the Inbox's answer: the hook output Codex 0.173.0 reads."""
    decision = {"behavior": "deny", "message": DENIED_MESSAGE} if answer.decision == "deny" else {"behavior": "allow"}
    return json.dumps({"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": decision}})


@dataclass(frozen=True)
class PermissionWait:
    ask_id: str
    expires_at: datetime
    #: The call's result text, or None when the hold ends with no answer.
    decision: Future[str | None]
    receipt: str


class PermissionOutcome(BaseModel):
    """The call's result text, and the receipt the bridge echoes once it wrote a decision."""

    text: str
    receipt: str | None = None


class CodexPermissionHold(AskHold):
    """The Inbox's answer to one held call. Only the call's own HTTP request awaits it."""

    def __init__(self, *, ask_id: str, expires_at: datetime,
                 on_release: Callable[[], None], on_unconfirmed: Callable[[], None]) -> None:
        self.wait = PermissionWait(ask_id, expires_at, Future(), uuid.uuid4().hex)
        self._receipt_timer = Timer(RECEIPT_TIMEOUT_SECONDS, on_unconfirmed)
        self._receipt_timer.daemon = True
        self._on_release = on_release

    def check(self, *, answer: WindowAnswer) -> None:
        # Codex keeps no rule from a hook's allow.
        if not isinstance(answer, PermissionAnswer) or answer.decision == "allow_rule":
            raise invalid_answer()

    def deliver(self, *, answer: WindowAnswer) -> None:
        assert isinstance(answer, PermissionAnswer)
        if self.wait.decision.done():
            raise HoldLost
        try:
            self._receipt_timer.start()
        except RuntimeError as error:
            # The broker withdraws the reservation if the adapter cannot supervise delivery.
            raise HoldLost from error
        self.wait.decision.set_result(codex_decision(answer=answer))

    def release(self) -> None:
        self._receipt_timer.cancel()
        if not self.wait.decision.done():
            self.wait.decision.set_result(None)
        self._on_release()


class CodexPermissions:
    """The held calls of one store's Codex tabs. The broker's writer lock orders a call's opening, its
    cancellation, its receipt and the Inbox's answer."""

    def __init__(self, *, db_uri: str) -> None:
        self.db_uri = db_uri
        self.broker = get_ask_broker(db_uri=db_uri)
        self._live: dict[str, CodexPermissionHold] = {}
        # A cancellation uses its own socket and can reach the listener before the call it cancels.
        self._cancelled: OrderedDict[str, float] = OrderedDict()

    def open(self, *, capability: CapabilityRecord, call: PermissionCall, ask_id: str) -> PermissionWait | None:
        """Open the call's ask, and return the wait for the Inbox's answer. None when the call decides nothing at
        once: the launch is stale, runs the trust step or has exited, the call was canceled or repeated, or the
        ask opened for the tab alone, below ``CODEX_TAB_INBOX_ANSWERS_VERSION`` or with a grant the card can't
        state."""
        from cowork.factory.codex_hook_adapter import _launch

        scope = capability.scope
        assert scope is not None and scope.launch_seq is not None
        arguments = call.arguments
        name = arguments.tool_name
        tool = name if name.isprintable() and name == sanitize(name) else None
        grant = permission_grant(PermissionRequest(
            session_id=arguments.session_id, hook_event_name="PermissionRequest", tool_name=name,
            tool_input=arguments.tool_input,
        ))
        thread = call.meta.thread_id if call.meta is not None else None
        # A thread other than the conversation's own is a subagent's.
        agent = thread is not None and thread != arguments.session_id
        mark = HookMatch(
            launch=scope.launch_seq, conversation=_digest(arguments.session_id),
            input=permission_match_key(tool_name=name, tool_input=arguments.tool_input),
            origin="PermissionRequest", tool=tool, agent=agent, agent_id=_digest(thread) if agent else None,
        )
        with writer_lock(db_uri=self.db_uri):
            if self._cancelled.get(ask_id, 0) > time.monotonic():
                return None
            with read_transaction(db_uri=self.db_uri) as db:
                launch = _launch(db=db, capability=capability)
                if launch is None or db.get(AskRow, ask_id) is not None:
                    return None
            now = datetime.now(UTC)
            held = tool is not None and grant is not None and inbox_answers(launch.data.get("harness_version"))
            expires_at = now + timedelta(seconds=CODEX_PERMISSION_HOLD_SECONDS)
            ask = Ask(
                ask_id=ask_id, kind="permission", session_id=capability.session_id, harness="codex_tab",
                work_item_id=scope.work_item_id, summary=tool or "Permission", grant=grant, opened_at=now,
                # While the call waits, Codex shows no prompt, so only the Inbox can answer.
                answerable_in=["inbox"] if held else ["tab"],
                expires_at=expires_at if held else None, expiry_effect="tab_dialog" if held else None,
            )
            hold = None
            if held:
                hold = CodexPermissionHold(
                    ask_id=ask_id, expires_at=expires_at, on_release=lambda: self._live.pop(ask_id, None),
                    on_unconfirmed=lambda: self._unconfirmed(ask_id),
                )
            admitted = self.broker.open(
                ask=ask, user_id=scope.user_id, project_id=scope.project_id, source="hook", hold=hold, tool_name=tool,
                launch_seq=scope.launch_seq, hook_match=mark.model_dump(mode="json"),
            )
            # The broker releases a hold it didn't attach.
            if hold is None or admitted is None or "inbox" not in admitted.answerable_in:
                return None
            self._live[ask_id] = hold
            return hold.wait

    async def ask(self, *, capability: CapabilityRecord, call: PermissionCall, ask_id: str) -> PermissionOutcome:
        wait = await asyncio.to_thread(self.open, capability=capability, call=call, ask_id=ask_id)
        if wait is None:
            return PermissionOutcome(text="")
        decision = asyncio.wrap_future(wait.decision)
        remaining = max(0.0, (wait.expires_at - datetime.now(UTC)).total_seconds())
        try:
            text = await asyncio.wait_for(asyncio.shield(decision), timeout=remaining)
        except TimeoutError:
            # The writer lock picks the winner when the Inbox's answer lands as the hold ends. The ask turns
            # tab-only, which releases the hold, even when no Factory view is open.
            await asyncio.to_thread(self.broker.settle_deadlines, ask_ids=[wait.ask_id], now=wait.expires_at)
            text = await decision
        if text is None:
            return PermissionOutcome(text="")
        return PermissionOutcome(text=text, receipt=wait.receipt)

    def confirm(self, *, ask_id: str, receipt: str) -> None:
        """The bridge wrote the Inbox's answer to Codex, which closes the ask as answered."""
        with writer_lock(db_uri=self.db_uri):
            hold = self._live.get(ask_id)
            if hold is not None and hold.wait.receipt == receipt and hold.wait.decision.done():
                self.broker.confirm(ask_id=ask_id)

    def release(self, *, ask_id: str) -> None:
        """Codex canceled the call, or its bridge went away. The ask turns tab-only, since Codex shows its own
        prompt, and the call returns no decision."""
        with writer_lock(db_uri=self.db_uri):
            if ask_id in self._live:
                self.broker.release(ask_id=ask_id)
                return
            now = time.monotonic()
            while self._cancelled and (len(self._cancelled) >= 1024 or next(iter(self._cancelled.values())) <= now):
                self._cancelled.popitem(last=False)
            self._cancelled[ask_id] = now + 30
            self._cancelled.move_to_end(ask_id)

    def _unconfirmed(self, ask_id: str) -> None:
        # The bridge never wrote the answer, so Codex's call failed and Codex shows its own prompt.
        with writer_lock(db_uri=self.db_uri):
            if ask_id in self._live:
                self.broker.release(ask_id=ask_id)


_stores: dict[str, CodexPermissions] = {}
_stores_lock = Lock()


def codex_permissions(*, db_uri: str) -> CodexPermissions:
    with _stores_lock:
        if db_uri not in _stores:
            _stores[db_uri] = CodexPermissions(db_uri=db_uri)
        return _stores[db_uri]
