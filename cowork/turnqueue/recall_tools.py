"""`recall_history` for a remote (pod) turn, run on this server.

Once a conversation is compacted, its earlier turns live only in this server's
database, which the pod can't read. The pod forwards each call
(turnqueue/host_tools.py) and this server searches the archive with the
desktop tool's own handler (harnesses/anton_harness/tools.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID

from cowork.db.units import run_db
from cowork.harnesses.anton_harness.tools import _cowork_recall_history, remote_recall_history_spec
from cowork.services.conversations import ConversationService
from cowork.turnqueue.host_tools import EmitStep, HostCall, HostToolOutcome, HostToolRunner

if TYPE_CHECKING:
    import redis.asyncio as aioredis

    from cowork.db.scoped import ScopedSession, TenantScope

__all__ = ["RemoteRecallTool", "start_remote_recall_tool"]


@dataclass
class RemoteRecallTool:
    runner: HostToolRunner
    specs: list[dict[str, Any]]
    names: frozenset[str]


def _archived_messages(session: ScopedSession, *, conversation_id: UUID) -> list[dict]:
    return ConversationService(session).archived_messages(conversation_id)


def start_remote_recall_tool(
    *, scope: TenantScope, correlation_id: str, conversation_id: UUID, r: aioredis.Redis | None = None,
) -> RemoteRecallTool:
    async def load_archive() -> list[dict]:
        # Read per call, as on the desktop: most turns never search.
        return await run_db(partial(_archived_messages, conversation_id=conversation_id), scope=scope)

    async def execute(call: HostCall, _emit_step: EmitStep) -> HostToolOutcome:
        return HostToolOutcome(await _cowork_recall_history(load_archive, call.input))

    specs = [remote_recall_history_spec()]
    runner = HostToolRunner(
        correlation_id=correlation_id,
        timeouts={spec["name"]: spec["timeout_s"] for spec in specs},
        execute=execute,
        r=r,
    )
    return RemoteRecallTool(runner=runner, specs=specs, names=frozenset(spec["name"] for spec in specs))
