"""A tab's permission hook waits for the same durable decision as the Linear tool.

Each part can arrive through a separate hook. Waiting on the row lets all of
them read the grouped approval without replacing another caller's hold.
"""

import asyncio
from dataclasses import dataclass, field
from threading import Event
from time import monotonic

from pydantic import JsonValue

from cowork.capability_tokens import SessionScope
from cowork.factory.claude_hook_decisions import HookAnswer, PermissionDecision
from cowork.factory.contract import COWORK_MCP_SERVER, LINEAR_WRITE_TOOLS
from cowork.factory.models import AskRow
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock


LINEAR_HOOK_TOOLS = {f"mcp__{COWORK_MCP_SERVER}__{tool}": tool for tool in LINEAR_WRITE_TOOLS}
_ALLOWED = {"ticket": "create_ticket", "sub_issues": "create_sub_issues", "update": "update_issue"}


def _deny(reason: str) -> HookAnswer:
    return HookAnswer.of(PermissionDecision(behavior="deny", message=reason))


@dataclass
class LinearHookWait:
    scope: SessionScope
    session_id: str
    tool_name: str
    arguments: dict[str, JsonValue]
    request_id: str
    timeout_seconds: float
    _cancelled: Event = field(default_factory=Event, init=False)
    _ask_id: str | None = field(default=None, init=False)

    def _open(self) -> None:
        from cowork.factory.linear_writes import LinearRefusal, prepare_hook, preview_hook
        from cowork.factory.mcp_tools import ToolRefusal, _require_vault_scope, caller_for

        try:
            _require_vault_scope(caller_for(session_id=self.session_id, scope=self.scope))
        except ToolRefusal as error:
            raise LinearRefusal(str(error)) from None

        # The provider read for an update runs before taking SQLite's writer.
        preview = preview_hook(session_id=self.session_id, scope=self.scope, tool_name=self.tool_name,
                               arguments=self.arguments)
        with writer_lock(db_uri=self.scope.db_uri):
            if self._cancelled.is_set():
                return
            with write_transaction(db_uri=self.scope.db_uri) as db:
                ask = prepare_hook(db=db, session_id=self.session_id, scope=self.scope, tool_name=self.tool_name,
                                   arguments=self.arguments, ask_id=self.request_id, preview=preview)
            self._ask_id = ask.ask_id
        notifier_for(db_uri=self.scope.db_uri).publish()

    def _decision(self, ask_id: str) -> HookAnswer | None:
        with read_transaction(db_uri=self.scope.db_uri) as db:
            row = db.get(AskRow, ask_id)
            if row is None or row.state in {"expired", "withdrawn", "answered_in_tab"}:
                return _deny("no_answer")
            if row.state != "answered":
                return None
            expected = _ALLOWED.get((row.linear_write or {}).get("kind"))
            if row.answered_in == "inbox" and expected is not None and row.decision == expected:
                # Only the native call is admitted. The tool consumes the stored window-approved payload.
                return HookAnswer.of(PermissionDecision(behavior="allow"))
            return _deny("ask_denied")

    async def wait(self) -> HookAnswer | None:
        from cowork.factory.linear_writes import LinearRefusal

        deadline = monotonic() + self.timeout_seconds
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
                remaining = deadline - monotonic()
                if remaining <= 0 or not await wake.wait(timeout=remaining):
                    break
        await self.disconnect()
        # The tab may now show its prompt. An allow there still has to go through the tool's own ask.
        return None

    def cancel(self) -> None:
        from cowork.factory.linear_writes import abandon_hook

        self._cancelled.set()
        with writer_lock(db_uri=self.scope.db_uri):
            if self._ask_id is not None:
                abandon_hook(db_uri=self.scope.db_uri, ask_id=self._ask_id, session_id=self.session_id)
                self._ask_id = None
        notifier_for(db_uri=self.scope.db_uri).publish()

    async def disconnect(self) -> None:
        await asyncio.to_thread(self.cancel)
