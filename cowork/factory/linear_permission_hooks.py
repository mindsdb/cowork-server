"""A tab's permission hook waits for the same durable decision as the Linear tool.

Each part can arrive through a separate hook. Waiting on the row lets all of
them read the grouped approval without replacing another caller's hold. A hook
that ends first leaves its card open, with the person's edits in it, for the
tool call that the tab's own prompt may still let through. While that prompt
asks, only the tab answers the card, so a click in the window never lands
where nothing waits for it. The turn's end closes a card that no call took
over (``event_stream``).
"""

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from threading import Event
from time import monotonic

from pydantic import JsonValue
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.factory.ask_broker import tab_only_in_transaction
from cowork.factory.claude_hook_decisions import HookAnswer, PermissionDecision
from cowork.factory.contract import COWORK_MCP_SERVER, LINEAR_WRITE_TOOLS
from cowork.factory.linear_contracts import LINEAR_DECISIONS, LinearBinding, LinearRefusal
from cowork.factory.models import AskRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock


LINEAR_HOOK_TOOLS = {f"mcp__{COWORK_MCP_SERVER}__{tool}": tool for tool in LINEAR_WRITE_TOOLS}
#: How many hooks of each session wait for a Linear card now, from before the card opens. Only the event loop writes it.
_waiting: Counter[tuple[str, str]] = Counter()


def shows_linear_prompt(*, db: Session, db_uri: str, session_id: str) -> bool:
    """Whether the dialog on the session's screen is a Linear write's, which its Linear card already shows or is about
    to show, so no other card opens for it: a hook of the session waits for a Linear card, or a card a hook opened
    waits for the tab's own prompt, as no tool call took it over yet. A card a tool call holds names its call
    (``LinearBinding.call_id``), and the call holds no prompt on the screen, so a dialog beside it gets its own card."""
    if _waiting[db_uri, session_id] > 0:
        return True
    cards = db.exec(select(AskRow.linear_binding).where(
        AskRow.session_id == session_id, AskRow.state == "open", AskRow.source == "mcp",
        col(AskRow.linear_write).is_not(None), col(AskRow.linear_binding).is_not(None),
    )).all()
    return any(LinearBinding.model_validate(binding).call_id is None for binding in cards)


def _deny(reason: str) -> HookAnswer:
    return HookAnswer.of(PermissionDecision(behavior="deny", message=reason))


@dataclass
class LinearHookWait:
    scope: SessionScope
    session_id: str
    tool_name: str
    arguments: dict[str, JsonValue]
    request_id: str
    #: How long the harness lets this hook hold, or None when it waits as long as the person takes.
    timeout_seconds: float | None = None
    _cancelled: Event = field(default_factory=Event, init=False)
    _ask_id: str | None = field(default=None, init=False)

    def _open(self) -> None:
        from cowork.factory.linear_writes import prepare_hook, preview_write
        from cowork.factory.mcp_tools import ToolRefusal, _require_vault_scope, caller_for

        try:
            _require_vault_scope(caller_for(session_id=self.session_id, scope=self.scope))
        except ToolRefusal as error:
            raise LinearRefusal(str(error)) from None

        # What the card reads from Linear comes before SQLite's writer.
        preview = preview_write(session_id=self.session_id, scope=self.scope, tool_name=self.tool_name,
                                arguments=self.arguments)
        with writer_lock(db_uri=self.scope.db_uri):
            if self._cancelled.is_set():
                return
            with write_transaction(db_uri=self.scope.db_uri) as db:
                ask = prepare_hook(db=db, session_id=self.session_id, scope=self.scope, tool_name=self.tool_name,
                                   arguments=self.arguments, ask_id=self.request_id, preview=preview)
            self._ask_id = ask.ask_id
        # A hook that takes over a card the tab's prompt held makes it the window's again, which no event carries.
        notifier_for(db_uri=self.scope.db_uri).publish_state_change()

    def _decision(self, ask_id: str) -> HookAnswer | None:
        with read_transaction(db_uri=self.scope.db_uri) as db:
            row = db.get(AskRow, ask_id)
            if row is None or row.state in {"expired", "withdrawn", "answered_in_tab"}:
                return _deny("no_answer")
            if row.state != "answered":
                return None
            if (row.answered_in == "inbox" and row.linear_write
                    and row.decision == LINEAR_DECISIONS[row.linear_write["kind"]]):
                # Only the native call is admitted. The tool consumes the stored window-approved payload.
                return HookAnswer.of(PermissionDecision(behavior="allow"))
            return _deny("no_ticket" if row.decision == "no_ticket" else "ask_denied")

    def _card_to_tab(self, ask_id: str) -> None:
        """The harness's own prompt now asks whether to let the call through, as after its hold ran out, so nothing
        waits on a click in the window. A card this hook opened stays open for that prompt alone, with the person's
        edits in it, until the call the prompt lets through takes it over for the window again
        (``linear_writes._open``)."""
        with writer_lock(db_uri=self.scope.db_uri):
            with write_transaction(db_uri=self.scope.db_uri) as db:
                row = db.get(AskRow, ask_id)
                if row is None or row.state != "open" or not row.linear_binding:
                    return
                binding = LinearBinding.model_validate(row.linear_binding)
                # The sub-issues card waits for every part's call, and a call's own card has its call.
                if not binding.hook or binding.call_id is not None or binding.abandoned:
                    return
                tab_only_in_transaction(session=db, row=row)
        notifier_for(db_uri=self.scope.db_uri).publish_state_change()

    async def wait(self) -> HookAnswer | None:
        key = self.scope.db_uri, self.session_id
        _waiting[key] += 1
        try:
            return await self._wait()
        finally:
            _waiting[key] -= 1
            if not _waiting[key]:
                del _waiting[key]

    async def _wait(self) -> HookAnswer | None:
        deadline = None if self.timeout_seconds is None else monotonic() + self.timeout_seconds
        try:
            await asyncio.to_thread(self._open)
        except LinearRefusal as error:
            return _deny(str(error))
        ask_id = self._ask_id
        if ask_id is None:
            return None
        async with notifier_for(db_uri=self.scope.db_uri).subscribe() as wake:
            while not self._cancelled.is_set():
                wake.clear()
                if (answer := await asyncio.to_thread(self._decision, ask_id)) is not None:
                    return answer
                remaining = None if deadline is None else deadline - monotonic()
                if (remaining is not None and remaining <= 0) or not await wake.wait(timeout=remaining):
                    # The writer lock picks the winner when the window's answer lands as the hold ends.
                    await asyncio.to_thread(self._card_to_tab, ask_id)
                    return await asyncio.to_thread(self._decision, ask_id)
        # The tab may now show its prompt. An allow there still goes through the tool's own ask, which is this card.
        return None

    def cancel(self) -> None:
        """Stop waiting. A card that is open stays, since the call may still come."""
        with writer_lock(db_uri=self.scope.db_uri):
            self._cancelled.set()
        notifier_for(db_uri=self.scope.db_uri).publish()

    def to_tab(self) -> None:
        """Stop waiting because the harness took the call back and shows its own prompt, as Codex does when it cancels
        the hook's call or its bridge goes away. ``_open`` sets the card under the writer lock that ``cancel`` takes,
        so the card is known once ``cancel`` returns."""
        self.cancel()
        if self._ask_id is not None:
            self._card_to_tab(self._ask_id)

    async def disconnect(self) -> None:
        await asyncio.to_thread(self.cancel)
