"""A hosted Codex tab's permission asks.

Codex's PermissionRequest hook calls ``permission_request`` on ``cowork-mcp hooks``,
which relays the call to ``MCP_HOOKS_PATH`` (``cowork.factory.mcp_hooks``). The
call's result text is the hook's output: an allow, a deny, or empty, which decides
nothing, so Codex shows its own prompt in the tab.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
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
from cowork.factory.claude_hook_decisions import HookAnswer, PermissionDecision
from cowork.factory.claude_permission_asks import id_digest
from cowork.factory.claude_permission_grants import patch_grant, permission_grant
from cowork.factory.codex_hook_adapter import tab_launch
from cowork.factory.codex_hook_inputs import permission_match_key
from cowork.factory.contract import (
    CODEX_PERMISSION_HOLD_SECONDS, CODEX_TAB_INBOX_ANSWERS_VERSION, CodexConversationIdText, parse_release,
)
from cowork.factory.draft_prs import DRAFT_PR_HOOK_TOOL, check_draft_hook
from cowork.factory.events import SessionLaunchingData
from cowork.factory.hook_inputs import PermissionRequest
from cowork.factory.mcp_questions import RECEIPT_TIMEOUT_SECONDS, RecentCancellations, call_ask_id
from cowork.factory.linear_permission_hooks import LINEAR_HOOK_TOOLS, LinearHookWait
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction, writer_lock

#: What Codex shows in the tab, and tells the agent, under a tool call the Inbox denied with no note. A note takes
#: its place. Codex cuts a message at about 900 tokens, so a note near ``PLAN_NOTE_MAX_CHARS`` can lose its end.
DENIED_MESSAGE = "Denied in Cowork"

#: A Codex release as the desktop records it: the release Codex printed, with any prerelease suffix.
_CODEX_RELEASE = re.compile(r"([0-9]+)\.([0-9]+)\.([0-9]+)(-[0-9A-Za-z.-]+)?")

#: The ``description`` Codex 0.173.0 gives a network-access ask, which its managed network proxy raises when a
#: sandboxed command reaches a host the proxy doesn't allow.
_NETWORK_ACCESS = re.compile(r"network-access (https?|socks5-tcp|socks5-udp)://\S+:\d+")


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
    """The params of a ``tools/call`` of ``permission_request`` (``mcp_bridge.HOOKS_PERMISSION_TOOL``)."""

    model_config = ConfigDict(extra="ignore", strict=True)

    name: Literal["permission_request"]
    arguments: PermissionArguments
    meta: CallMeta | None = Field(default=None, alias="_meta")


def inbox_answers(harness_version: str | None) -> bool:
    """Whether the Inbox answers this Codex release's permission asks.

    The desktop records the release Codex printed, with any prerelease suffix, such as "0.173.0" or
    "0.174.0-alpha.1". A prerelease comes before its own release, as the desktop's ``isOlderVersion`` reads it, so
    "0.173.0-alpha.1" is below ``CODEX_TAB_INBOX_ANSWERS_VERSION``. A missing or other reading keeps the ask in the
    tab."""
    parts, floor = _CODEX_RELEASE.fullmatch(harness_version or ""), parse_release(CODEX_TAB_INBOX_ANSWERS_VERSION)
    if parts is None or floor is None:
        return False
    core = (int(parts[1]), int(parts[2]), int(parts[3]))
    return core > floor or (core == floor and parts[4] is None)


def _network_access(*, tool_name: str, tool_input: dict[str, JsonValue]) -> bool:
    """Whether the ask is Codex's network-access ask: a Bash ask whose ``description`` is ``network-access
    <protocol>://<host>:<port>``. Its Allow lets the still sandboxed process reach that host, which only Codex's own
    prompt names, and a process running in the background can raise it while its thread samples."""
    description = tool_input.get("description")
    return tool_name == "Bash" and isinstance(description, str) and _NETWORK_ACCESS.fullmatch(description) is not None


def permission_ask_id(*, scope: SessionScope, session_id: str, client: str, request_id: int | str) -> str:
    """The ask of one call. The bridge's client id changes on each start, where Codex can reuse a request id."""
    return call_ask_id(prefix="codex-permission", scope=scope, session_id=session_id, client=client,
                       request_id=request_id)


def codex_decision(*, answer: PermissionAnswer) -> str:
    """The ``permission_request`` result text for the Inbox's answer: the hook output Codex 0.173.0 reads."""
    if answer.decision == "deny":
        decision = PermissionDecision(behavior="deny", message=answer.note or DENIED_MESSAGE)
    else:
        decision = PermissionDecision(behavior="allow")
    return HookAnswer.of(decision).model_dump_json(by_alias=True, exclude_none=True)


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
        # Codex keeps nothing from a hook's allow, so its card offers only Allow once and Deny.
        if not isinstance(answer, PermissionAnswer) or answer.decision not in ("allow_once", "deny"):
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
        self._linear: dict[str, LinearHookWait] = {}
        self._cancelled = RecentCancellations()

    def open(self, *, capability: CapabilityRecord, call: PermissionCall, ask_id: str) -> PermissionWait | None:
        """Open the call's ask, and return the wait for the Inbox's answer. None when the call decides nothing at
        once: it asks for ``pr_create_draft``, whose call opens its own ask (``_draft_pr_refusal`` answers one that no
        answer could let push), the launch is stale, runs the trust step
        or has exited, the call was canceled or repeated, or the ask opened for the tab alone, below
        ``CODEX_TAB_INBOX_ANSWERS_VERSION`` or with a grant the card can't state."""
        scope = capability.scope
        assert scope is not None and scope.launch_seq is not None
        arguments = call.arguments
        name = arguments.tool_name
        tool = name if name.isprintable() and name == sanitize(name) else None
        network = _network_access(tool_name=name, tool_input=arguments.tool_input)
        # A ``pr_create_draft`` call opens its own draft PR ask, the one Inbox ask for it, which only the window
        # answers. A card here would be a second ask for the same call, so the hook decides nothing and Codex's own
        # prompt stays in the Terminal, unless ``_draft_pr_refusal`` already denied the call.
        if name == DRAFT_PR_HOOK_TOOL:
            return None
        grant = None
        # A card can't show the host a network-access Allow lets through, which Codex's own prompt names.
        if name == "apply_patch":
            grant = patch_grant(arguments.tool_input.get("command"))
        elif not network:
            grant = permission_grant(PermissionRequest(
                session_id=arguments.session_id, hook_event_name="PermissionRequest", tool_name=name,
                tool_input=arguments.tool_input,
            ))
        thread = call.meta.thread_id if call.meta is not None else None
        # A thread other than the conversation's own is a subagent's.
        agent = thread is not None and thread != arguments.session_id
        mark = HookMatch(
            launch=scope.launch_seq, conversation=id_digest(arguments.session_id),
            input=permission_match_key(tool_name=name, tool_input=arguments.tool_input),
            origin="PermissionRequest", tool=tool, agent=agent, agent_id=id_digest(thread) if agent else None,
            # No call of the thread waits on a network-access ask from a process in the background.
            thread=None if network else id_digest(thread),
        )
        with writer_lock(db_uri=self.db_uri):
            if ask_id in self._cancelled:
                return None
            with read_transaction(db_uri=self.db_uri) as db:
                launch = tab_launch(db=db, capability=capability)
                if launch is None or db.get(AskRow, ask_id) is not None:
                    return None
            now = datetime.now(UTC)
            version = SessionLaunchingData.model_validate(launch.data).harness_version
            held = tool is not None and grant is not None and inbox_answers(version)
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

    def _linear_wait(self, *, capability: CapabilityRecord, call: PermissionCall, ask_id: str) -> LinearHookWait | None:
        scope = capability.scope
        assert scope is not None
        with writer_lock(db_uri=self.db_uri):
            if ask_id in self._cancelled or ask_id in self._linear:
                return None
            with read_transaction(db_uri=self.db_uri) as db:
                launch = tab_launch(db=db, capability=capability)
                if launch is None or not inbox_answers(SessionLaunchingData.model_validate(launch.data).harness_version):
                    return None
            wait = LinearHookWait(scope=scope, session_id=capability.session_id,
                                  tool_name=LINEAR_HOOK_TOOLS[call.arguments.tool_name],
                                  arguments=call.arguments.tool_input, request_id=ask_id,
                                  timeout_seconds=CODEX_PERMISSION_HOLD_SECONDS)
            self._linear[ask_id] = wait
            return wait

    def _linear_finished(self, *, ask_id: str) -> None:
        with writer_lock(db_uri=self.db_uri):
            self._linear.pop(ask_id, None)
            self._cancelled.add(ask_id)

    def _draft_pr_refusal(self, *, capability: CapabilityRecord, call: PermissionCall) -> str:
        """The deny for a ``pr_create_draft`` call that no answer could let push, as a Claude Code tab's hook gives it
        (``check_draft_hook``), so Codex's own prompt doesn't ask first; "" for any other call."""
        scope = capability.scope
        assert scope is not None
        with read_transaction(db_uri=self.db_uri) as db:
            launch = tab_launch(db=db, capability=capability)
            version = SessionLaunchingData.model_validate(launch.data).harness_version if launch is not None else None
        if launch is None or not inbox_answers(version):
            return ""
        refused = check_draft_hook(session_id=capability.session_id, scope=scope, fields=call.arguments.tool_input).refused
        return refused.model_dump_json(by_alias=True, exclude_none=True) if refused is not None else ""

    async def ask(self, *, capability: CapabilityRecord, call: PermissionCall, ask_id: str) -> PermissionOutcome:
        if call.arguments.tool_name == DRAFT_PR_HOOK_TOOL:
            text = await asyncio.to_thread(self._draft_pr_refusal, capability=capability, call=call)
            if text:
                return PermissionOutcome(text=text)
        if call.arguments.tool_name in LINEAR_HOOK_TOOLS:
            wait = await asyncio.to_thread(self._linear_wait, capability=capability, call=call, ask_id=ask_id)
            if wait is None:
                return PermissionOutcome(text="")
            try:
                answer = await wait.wait()
            except asyncio.CancelledError:
                # The bridge went away mid-call, or the sidecar stops, so Codex shows its own prompt.
                await asyncio.to_thread(wait.to_tab)
                raise
            finally:
                await asyncio.to_thread(self._linear_finished, ask_id=ask_id)
            # The shared window decision is durable. The tool checks and consumes it when the native call arrives.
            return PermissionOutcome(text=answer.model_dump_json(by_alias=True, exclude_none=True) if answer else "")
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
            if linear := self._linear.pop(ask_id, None):
                self._cancelled.add(ask_id)
                linear.to_tab()
                return
            if ask_id in self._live:
                self.broker.release(ask_id=ask_id)
                return
            self._cancelled.add(ask_id)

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
